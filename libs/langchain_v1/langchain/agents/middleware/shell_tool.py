"""에이전트에 영구 셸 도구를 노출하는 미들웨어."""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
import typing
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from langchain_core.messages import ToolMessage
from langchain_core.tools.base import BaseTool, ToolException
from langgraph.channels.untracked_value import UntrackedValue
from pydantic import BaseModel, model_validator
from typing_extensions import NotRequired

from langchain.agents.middleware._execution import (
    SHELL_TEMP_PREFIX,
    BaseExecutionPolicy,
    CodexSandboxExecutionPolicy,
    DockerExecutionPolicy,
    HostExecutionPolicy,
)
from langchain.agents.middleware._redaction import (
    PIIDetectionError,
    PIIMatch,
    RedactionRule,
    ResolvedRedactionRule,
)
from langchain.agents.middleware.types import AgentMiddleware, AgentState, PrivateStateAttr

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from langgraph.runtime import Runtime
    from langgraph.types import Command

    from langchain.tools.tool_node import ToolCallRequest

LOGGER = logging.getLogger(__name__)
_DONE_MARKER_PREFIX = "__LC_SHELL_DONE__"

DEFAULT_TOOL_DESCRIPTION = (
    "영구 세션 내부에서 셸 명령을 실행합니다. 명령을 실행하기 전에 "
    "작업 디렉토리가 올바른지 확인하고(예: `ls` 또는 `pwd`로 검사) "
    "상위 디렉토리가 존재하는지 확인하세요. 절대 경로를 선호하고 공백이 포함된 경로는 따옴표로 묶으세요. "
    '예: `cd "/path/with spaces"`. 줄바꿈을 삽입하는 대신 `&&` 또는 `;`로 여러 명령을 연결하세요. '
    "명시적으로 필요하지 않은 한 불필요한 `cd` 사용을 피하여 "
    "세션을 안정적으로 유지하세요. 출력이 매우 커지면 잘릴 수 있으며, 장기 실행 "
    "명령은 구성된 시간 제한이 경과하면 종료됩니다."
)


def _cleanup_resources(
    session: ShellSession, tempdir: tempfile.TemporaryDirectory[str] | None, timeout: float
) -> None:
    with contextlib.suppress(Exception):
        session.stop(timeout)
    if tempdir is not None:
        with contextlib.suppress(Exception):
            tempdir.cleanup()


@dataclass
class _SessionResources:
    """실행당 셸 리소스를 위한 컨테이너."""

    session: ShellSession
    tempdir: tempfile.TemporaryDirectory[str] | None
    policy: BaseExecutionPolicy
    _finalizer: weakref.finalize = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._finalizer = weakref.finalize(
            self,
            _cleanup_resources,
            self.session,
            self.tempdir,
            self.policy.termination_timeout,
        )


class ShellToolState(AgentState):
    """셸 세션 리소스 추적을 위한 에이전트 상태 확장."""

    shell_session_resources: NotRequired[
        Annotated[_SessionResources | None, UntrackedValue, PrivateStateAttr]
    ]


@dataclass(frozen=True)
class CommandExecutionResult:
    """명령 실행 결과를 구조화한 결과."""

    output: str
    exit_code: int | None
    timed_out: bool
    truncated_by_lines: bool
    truncated_by_bytes: bool
    total_lines: int
    total_bytes: int


class ShellSession:
    """순차적 명령 실행을 지원하는 영구 셸 세션."""

    def __init__(
        self,
        workspace: Path,
        policy: BaseExecutionPolicy,
        command: tuple[str, ...],
        environment: Mapping[str, str],
    ) -> None:
        self._workspace = workspace
        self._policy = policy
        self._command = command
        self._environment = dict(environment)
        self._process: subprocess.Popen[str] | None = None
        self._stdin: Any = None
        self._queue: queue.Queue[tuple[str, str | None]] = queue.Queue()
        self._lock = threading.Lock()
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._terminated = False

    def start(self) -> None:
        """셸 서브프로세스와 리더 스레드를 시작합니다."""
        if self._process and self._process.poll() is None:
            return

        self._process = self._policy.spawn(
            workspace=self._workspace,
            env=self._environment,
            command=self._command,
        )
        if (
            self._process.stdin is None
            or self._process.stdout is None
            or self._process.stderr is None
        ):
            msg = "셸 세션 파이프 초기화에 실패했습니다."
            raise RuntimeError(msg)

        self._stdin = self._process.stdin
        self._terminated = False
        self._queue = queue.Queue()

        self._stdout_thread = threading.Thread(
            target=self._enqueue_stream,
            args=(self._process.stdout, "stdout"),
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._enqueue_stream,
            args=(self._process.stderr, "stderr"),
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def restart(self) -> None:
        """셸 프로세스를 재시작합니다."""
        self.stop(self._policy.termination_timeout)
        self.start()

    def stop(self, timeout: float) -> None:
        """셸 서브프로세스를 중지합니다."""
        if not self._process:
            return

        if self._process.poll() is None and not self._terminated:
            try:
                self._stdin.write("exit\n")
                self._stdin.flush()
            except (BrokenPipeError, OSError):
                LOGGER.debug(
                    "종료 명령 작성에 실패했습니다. 셸 세션을 종료합니다.",
                    exc_info=True,
                )

        try:
            if self._process.wait(timeout=timeout) is None:
                self._kill_process()
        except subprocess.TimeoutExpired:
            self._kill_process()
        finally:
            self._terminated = True
            with contextlib.suppress(Exception):
                self._stdin.close()
            self._process = None

    def execute(self, command: str, *, timeout: float) -> CommandExecutionResult:
        """영구 셸에서 명령을 실행합니다."""
        if not self._process or self._process.poll() is not None:
            msg = "셸 세션이 실행 중이 아닙니다."
            raise RuntimeError(msg)

        marker = f"{_DONE_MARKER_PREFIX}{uuid.uuid4().hex}"
        deadline = time.monotonic() + timeout

        with self._lock:
            self._drain_queue()
            payload = command if command.endswith("\n") else f"{command}\n"
            self._stdin.write(payload)
            self._stdin.write(f"printf '{marker} %s\\n' $?\n")
            self._stdin.flush()

            return self._collect_output(marker, deadline, timeout)

    def _collect_output(
        self,
        marker: str,
        deadline: float,
        timeout: float,
    ) -> CommandExecutionResult:
        collected: list[str] = []
        total_lines = 0
        total_bytes = 0
        truncated_by_lines = False
        truncated_by_bytes = False
        exit_code: int | None = None
        timed_out = False

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                source, data = self._queue.get(timeout=remaining)
            except queue.Empty:
                timed_out = True
                break

            if data is None:
                continue

            if source == "stdout" and data.startswith(marker):
                _, _, status = data.partition(" ")
                exit_code = self._safe_int(status.strip())
                break

            total_lines += 1
            encoded = data.encode("utf-8", "replace")
            total_bytes += len(encoded)

            if total_lines > self._policy.max_output_lines:
                truncated_by_lines = True
                continue

            if (
                self._policy.max_output_bytes is not None
                and total_bytes > self._policy.max_output_bytes
            ):
                truncated_by_bytes = True
                continue

            if source == "stderr":
                stripped = data.rstrip("\n")
                collected.append(f"[stderr] {stripped}")
                if data.endswith("\n"):
                    collected.append("\n")
            else:
                collected.append(data)

        if timed_out:
            LOGGER.warning(
                "명령이 %.2f초 후 시간 초과되었습니다. 셸 세션을 재시작합니다.",
                timeout,
            )
            self.restart()
            return CommandExecutionResult(
                output="",
                exit_code=None,
                timed_out=True,
                truncated_by_lines=truncated_by_lines,
                truncated_by_bytes=truncated_by_bytes,
                total_lines=total_lines,
                total_bytes=total_bytes,
            )

        output = "".join(collected)
        return CommandExecutionResult(
            output=output,
            exit_code=exit_code,
            timed_out=False,
            truncated_by_lines=truncated_by_lines,
            truncated_by_bytes=truncated_by_bytes,
            total_lines=total_lines,
            total_bytes=total_bytes,
        )

    def _kill_process(self) -> None:
        if not self._process:
            return

        if hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(self._process.pid), signal.SIGKILL)
        else:  # pragma: no cover
            with contextlib.suppress(ProcessLookupError):
                self._process.kill()

    def _enqueue_stream(self, stream: Any, label: str) -> None:
        for line in iter(stream.readline, ""):
            self._queue.put((label, line))
        self._queue.put((label, None))

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    @staticmethod
    def _safe_int(value: str) -> int | None:
        with contextlib.suppress(ValueError):
            return int(value)
        return None


class _ShellToolInput(BaseModel):
    """영구 셸 도구의 입력 스키마."""

    command: str | None = None
    restart: bool | None = None

    @model_validator(mode="after")
    def validate_payload(self) -> _ShellToolInput:
        if self.command is None and not self.restart:
            msg = "셸 도구는 'command' 또는 'restart' 중 하나가 필요합니다."
            raise ValueError(msg)
        if self.command is not None and self.restart:
            msg = "'command' 또는 'restart' 중 하나만 지정하세요."
            raise ValueError(msg)
        return self


class _PersistentShellTool(BaseTool):
    """실행을 위해 미들웨어 가로채기에 의존하는 도구 래퍼."""

    name: str = "shell"
    description: str = DEFAULT_TOOL_DESCRIPTION
    args_schema: type[BaseModel] = _ShellToolInput

    def __init__(self, middleware: ShellToolMiddleware, description: str | None = None) -> None:
        super().__init__()
        self._middleware = middleware
        if description is not None:
            self.description = description

    def _run(self, **_: Any) -> Any:  # pragma: no cover - executed via middleware wrapper
        msg = "영구 셸 도구 실행은 미들웨어 래퍼를 통해 가로채져야 합니다."
        raise RuntimeError(msg)


class ShellToolMiddleware(AgentMiddleware[ShellToolState, Any]):
    """에이전트에 영구 셸 도구를 등록하는 미들웨어.

    미들웨어는 단일 장기 실행 셸 세션을 노출합니다. 실행 정책을 사용하여
    배포의 보안 태세에 맞추세요:

    * ``HostExecutionPolicy`` - 전체 호스트 액세스; 에이전트가 이미
      격리를 제공하는 컨테이너 또는 VM 내부에서 실행되는 신뢰할 수 있는 환경에 가장 적합합니다.
    * ``CodexSandboxExecutionPolicy`` - CLI를 사용할 수 있을 때 추가
      시스콜/파일시스템 제한을 위해 Codex CLI 샌드박스를 재사용합니다.
    * ``DockerExecutionPolicy`` - 각 에이전트 실행마다 별도의 Docker 컨테이너를 시작하여
      더 강력한 격리, 선택적 읽기 전용 루트 파일시스템 및 사용자 재매핑을 제공합니다.

    정책이 제공되지 않으면 미들웨어는 기본적으로 ``HostExecutionPolicy``를 사용합니다.
    """

    state_schema = ShellToolState

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        *,
        startup_commands: tuple[str, ...] | list[str] | str | None = None,
        shutdown_commands: tuple[str, ...] | list[str] | str | None = None,
        execution_policy: BaseExecutionPolicy | None = None,
        redaction_rules: tuple[RedactionRule, ...] | list[RedactionRule] | None = None,
        tool_description: str | None = None,
        shell_command: Sequence[str] | str | None = None,
        env: Mapping[str, Any] | None = None,
    ) -> None:
        """미들웨어를 초기화합니다.

        Args:
            workspace_root: 셸 세션의 기본 디렉토리. 생략하면 에이전트가 시작할 때 임시
                디렉토리가 생성되고 종료할 때 제거됩니다.
            startup_commands: 세션이 시작된 후 순차적으로 실행되는 선택적 명령.
            shutdown_commands: 세션이 종료되기 전에 실행되는 선택적 명령.
            execution_policy: 시간 제한, 출력 제한 및 리소스
                구성을 제어하는 실행 정책. 기본적으로 네이티브 실행을 위해 :class:`HostExecutionPolicy`를 사용합니다.
            redaction_rules: 모델에 반환하기 전에 명령 출력을 살균하는 선택적 편집 규칙.
            tool_description: 등록된 셸 도구 설명에 대한 선택적 재정의.
            shell_command: 영구 세션을 시작하는 데 사용되는 선택적 셸 실행 파일(문자열) 또는 인수 시퀀스.
                기본적으로 구현에 정의된 bash 명령을 사용합니다.
            env: 셸 세션에 제공할 선택적 환경 변수. 값은
                명령 실행 전에 문자열로 강제 변환됩니다. 생략하면 세션은
                상위 프로세스 환경을 상속합니다.
        """
        super().__init__()
        self._workspace_root = Path(workspace_root) if workspace_root else None
        self._shell_command = self._normalize_shell_command(shell_command)
        self._environment = self._normalize_env(env)
        if execution_policy is not None:
            self._execution_policy = execution_policy
        else:
            self._execution_policy = HostExecutionPolicy()
        rules = redaction_rules or ()
        self._redaction_rules: tuple[ResolvedRedactionRule, ...] = tuple(
            rule.resolve() for rule in rules
        )
        self._startup_commands = self._normalize_commands(startup_commands)
        self._shutdown_commands = self._normalize_commands(shutdown_commands)

        description = tool_description or DEFAULT_TOOL_DESCRIPTION
        self._tool = _PersistentShellTool(self, description=description)
        self.tools = [self._tool]

    @staticmethod
    def _normalize_commands(
        commands: tuple[str, ...] | list[str] | str | None,
    ) -> tuple[str, ...]:
        if commands is None:
            return ()
        if isinstance(commands, str):
            return (commands,)
        return tuple(commands)

    @staticmethod
    def _normalize_shell_command(
        shell_command: Sequence[str] | str | None,
    ) -> tuple[str, ...]:
        if shell_command is None:
            return ("/bin/bash",)
        normalized = (shell_command,) if isinstance(shell_command, str) else tuple(shell_command)
        if not normalized:
            msg = "셸 명령은 최소한 하나의 인수를 포함해야 합니다."
            raise ValueError(msg)
        return normalized

    @staticmethod
    def _normalize_env(env: Mapping[str, Any] | None) -> dict[str, str] | None:
        if env is None:
            return None
        normalized: dict[str, str] = {}
        for key, value in env.items():
            if not isinstance(key, str):
                msg = "환경 변수 이름은 문자열이어야 합니다."
                raise TypeError(msg)
            normalized[key] = str(value)
        return normalized

    def before_agent(self, state: ShellToolState, runtime: Runtime) -> dict[str, Any] | None:  # noqa: ARG002
        """셸 세션을 시작하고 시작 명령을 실행합니다."""
        resources = self._create_resources()
        return {"shell_session_resources": resources}

    async def abefore_agent(self, state: ShellToolState, runtime: Runtime) -> dict[str, Any] | None:
        """`before_agent`의 비동기 대응 메서드."""
        return self.before_agent(state, runtime)

    def after_agent(self, state: ShellToolState, runtime: Runtime) -> None:  # noqa: ARG002
        """에이전트가 완료되면 종료 명령을 실행하고 리소스를 해제합니다."""
        resources = self._ensure_resources(state)
        try:
            self._run_shutdown_commands(resources.session)
        finally:
            resources._finalizer()

    async def aafter_agent(self, state: ShellToolState, runtime: Runtime) -> None:
        """`after_agent`의 비동기 대응 메서드."""
        return self.after_agent(state, runtime)

    def _ensure_resources(self, state: ShellToolState) -> _SessionResources:
        resources = state.get("shell_session_resources")
        if resources is not None and not isinstance(resources, _SessionResources):
            resources = None
        if resources is None:
            msg = (
                "셸 세션 리소스를 사용할 수 없습니다. 셸 도구를 호출하기 전에 "
                "`before_agent`가 성공적으로 실행되었는지 확인하세요."
            )
            raise ToolException(msg)
        return resources

    def _create_resources(self) -> _SessionResources:
        workspace = self._workspace_root
        tempdir: tempfile.TemporaryDirectory[str] | None = None
        if workspace is None:
            tempdir = tempfile.TemporaryDirectory(prefix=SHELL_TEMP_PREFIX)
            workspace_path = Path(tempdir.name)
        else:
            workspace_path = workspace
            workspace_path.mkdir(parents=True, exist_ok=True)

        session = ShellSession(
            workspace_path,
            self._execution_policy,
            self._shell_command,
            self._environment or {},
        )
        try:
            session.start()
            LOGGER.info("%s에서 셸 세션을 시작했습니다.", workspace_path)
            self._run_startup_commands(session)
        except BaseException:
            LOGGER.exception("셸 세션 시작에 실패했습니다. 리소스를 정리합니다.")
            session.stop(self._execution_policy.termination_timeout)
            if tempdir is not None:
                tempdir.cleanup()
            raise

        return _SessionResources(session=session, tempdir=tempdir, policy=self._execution_policy)

    def _run_startup_commands(self, session: ShellSession) -> None:
        if not self._startup_commands:
            return
        for command in self._startup_commands:
            result = session.execute(command, timeout=self._execution_policy.startup_timeout)
            if result.timed_out or (result.exit_code not in (0, None)):
                msg = f"시작 명령 '{command}'이(가) 종료 코드 {result.exit_code}(으)로 실패했습니다."
                raise RuntimeError(msg)

    def _run_shutdown_commands(self, session: ShellSession) -> None:
        if not self._shutdown_commands:
            return
        for command in self._shutdown_commands:
            try:
                result = session.execute(command, timeout=self._execution_policy.command_timeout)
                if result.timed_out:
                    LOGGER.warning("종료 명령 '%s'이(가) 시간 초과되었습니다.", command)
                elif result.exit_code not in (0, None):
                    LOGGER.warning(
                        "종료 명령 '%s'이(가) %s(으)로 종료되었습니다.", command, result.exit_code
                    )
            except (RuntimeError, ToolException, OSError) as exc:
                LOGGER.warning(
                    "종료 명령 '%s' 실행에 실패했습니다: %s", command, exc, exc_info=True
                )

    def _apply_redactions(self, content: str) -> tuple[str, dict[str, list[PIIMatch]]]:
        """명령 출력에 구성된 편집 규칙을 적용합니다."""
        matches_by_type: dict[str, list[PIIMatch]] = {}
        updated = content
        for rule in self._redaction_rules:
            updated, matches = rule.apply(updated)
            if matches:
                matches_by_type.setdefault(rule.pii_type, []).extend(matches)
        return updated, matches_by_type

    def _run_shell_tool(
        self,
        resources: _SessionResources,
        payload: dict[str, Any],
        *,
        tool_call_id: str | None,
    ) -> Any:
        session = resources.session

        if payload.get("restart"):
            LOGGER.info("요청에 따라 셸 세션을 재시작합니다.")
            try:
                session.restart()
                self._run_startup_commands(session)
            except BaseException as err:
                LOGGER.exception("셸 세션 재시작에 실패했습니다. 세션은 계속 사용할 수 없습니다.")
                msg = "셸 세션 재시작에 실패했습니다."
                raise ToolException(msg) from err
            message = "셸 세션이 재시작되었습니다."
            return self._format_tool_message(message, tool_call_id, status="success")

        command = payload.get("command")
        if not command or not isinstance(command, str):
            msg = "셸 도구는 재시작이 요청되지 않은 경우 'command' 문자열을 예상합니다."
            raise ToolException(msg)

        LOGGER.info("셸 명령을 실행합니다: %s", command)
        result = session.execute(command, timeout=self._execution_policy.command_timeout)

        if result.timed_out:
            timeout_seconds = self._execution_policy.command_timeout
            message = f"오류: 명령이 {timeout_seconds:.1f}초 후 시간 초과되었습니다."
            return self._format_tool_message(
                message,
                tool_call_id,
                status="error",
                artifact={
                    "timed_out": True,
                    "exit_code": None,
                },
            )

        try:
            sanitized_output, matches = self._apply_redactions(result.output)
        except PIIDetectionError as error:
            LOGGER.warning("감지된 %s(으)로 인해 명령 출력을 차단합니다.", error.pii_type)
            message = f"출력 차단됨: {error.pii_type}이(가) 감지되었습니다."
            return self._format_tool_message(
                message,
                tool_call_id,
                status="error",
                artifact={
                    "timed_out": False,
                    "exit_code": result.exit_code,
                    "matches": {error.pii_type: error.matches},
                },
            )

        sanitized_output = sanitized_output or "<출력 없음>"
        if result.truncated_by_lines:
            sanitized_output = (
                f"{sanitized_output.rstrip()}\n\n"
                f"... 출력이 {self._execution_policy.max_output_lines}줄에서 잘렸습니다 "
                f"(관찰됨: {result.total_lines}줄)."
            )
        if result.truncated_by_bytes and self._execution_policy.max_output_bytes is not None:
            sanitized_output = (
                f"{sanitized_output.rstrip()}\n\n"
                f"... 출력이 {self._execution_policy.max_output_bytes}바이트에서 잘렸습니다 "
                f"(관찰됨: {result.total_bytes}바이트)."
            )

        if result.exit_code not in (0, None):
            sanitized_output = f"{sanitized_output.rstrip()}\n\n종료 코드: {result.exit_code}"
            final_status: Literal["success", "error"] = "error"
        else:
            final_status = "success"

        artifact = {
            "timed_out": False,
            "exit_code": result.exit_code,
            "truncated_by_lines": result.truncated_by_lines,
            "truncated_by_bytes": result.truncated_by_bytes,
            "total_lines": result.total_lines,
            "total_bytes": result.total_bytes,
            "redaction_matches": matches,
        }

        return self._format_tool_message(
            sanitized_output,
            tool_call_id,
            status=final_status,
            artifact=artifact,
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: typing.Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """로컬 셸 도구 호출을 가로채고 관리되는 세션을 통해 실행합니다."""
        if isinstance(request.tool, _PersistentShellTool):
            resources = self._ensure_resources(request.state)
            return self._run_shell_tool(
                resources,
                request.tool_call["args"],
                tool_call_id=request.tool_call.get("id"),
            )
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: typing.Callable[[ToolCallRequest], typing.Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """동기 도구 핸들러를 미러링하는 비동기 가로채기."""
        if isinstance(request.tool, _PersistentShellTool):
            resources = self._ensure_resources(request.state)
            return self._run_shell_tool(
                resources,
                request.tool_call["args"],
                tool_call_id=request.tool_call.get("id"),
            )
        return await handler(request)

    def _format_tool_message(
        self,
        content: str,
        tool_call_id: str | None,
        *,
        status: Literal["success", "error"],
        artifact: dict[str, Any] | None = None,
    ) -> ToolMessage | str:
        artifact = artifact or {}
        if tool_call_id is None:
            return content
        return ToolMessage(
            content=content,
            tool_call_id=tool_call_id,
            name=self._tool.name,
            status=status,
            artifact=artifact,
        )


__all__ = [
    "CodexSandboxExecutionPolicy",
    "DockerExecutionPolicy",
    "HostExecutionPolicy",
    "RedactionRule",
    "ShellToolMiddleware",
]
