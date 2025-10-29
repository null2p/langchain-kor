"""지속적 셸 미들웨어를 위한 실행 정책입니다."""

from __future__ import annotations

import abc
import json
import os
import shutil
import subprocess
import sys
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

try:  # pragma: no cover - optional dependency on POSIX platforms
    import resource
except ImportError:  # pragma: no cover - non-POSIX systems
    resource = None  # type: ignore[assignment]


SHELL_TEMP_PREFIX = "langchain-shell-"


def _launch_subprocess(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    preexec_fn: typing.Callable[[], None] | None,
    start_new_session: bool,
) -> subprocess.Popen[str]:
    return subprocess.Popen(  # noqa: S603
        list(command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        preexec_fn=preexec_fn,  # noqa: PLW1509
        start_new_session=start_new_session,
    )


if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


@dataclass
class BaseExecutionPolicy(abc.ABC):
    """지속적 셸 세션을 위한 구성 계약입니다.

    구체적인 하위 클래스는 셸 프로세스가 실행되고 제한되는 방식을 캡슐화합니다.
    각 정책은 보안 보장사항과 적절한 운영 환경을 문서화합니다. 신뢰할 수 있는
    동일 호스트 실행에는 :class:`HostExecutionPolicy`를 사용하고, Codex CLI 샌드박스가
    사용 가능하고 추가 시스템 호출 제한이 필요한 경우 :class:`CodexSandboxExecutionPolicy`를
    사용하며, Docker를 사용한 컨테이너 수준 격리에는 :class:`DockerExecutionPolicy`를
    사용하세요.
    """

    command_timeout: float = 30.0
    startup_timeout: float = 30.0
    termination_timeout: float = 10.0
    max_output_lines: int = 100
    max_output_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.max_output_lines <= 0:
            msg = "max_output_lines는 양수여야 합니다."
            raise ValueError(msg)

    @abc.abstractmethod
    def spawn(
        self,
        *,
        workspace: Path,
        env: Mapping[str, str],
        command: Sequence[str],
    ) -> subprocess.Popen[str]:
        """지속적 셸 프로세스를 실행합니다."""


@dataclass
class HostExecutionPolicy(BaseExecutionPolicy):
    """호스트 프로세스에서 직접 셸을 실행합니다.

    이 정책은 에이전트가 추가 격리 없이 호스트 파일시스템 및 도구에 액세스해야 하는
    신뢰할 수 있는 환경 또는 단일 테넌트 환경(CI 작업, 개발자 워크스테이션, 사전 샌드박스
    컨테이너)에 가장 적합합니다. 폭주하는 명령을 방지하기 위해 선택적 CPU 및 메모리
    제한을 적용하지만 파일시스템 또는 네트워크 샌드박싱은 **제공하지 않습니다**.
    명령은 프로세스 사용자가 도달할 수 있는 모든 것을 수정할 수 있습니다.

    Linux 플랫폼에서는 셸이 시작된 후 ``resource.prlimit``으로 리소스 제한이 적용됩니다.
    ``prlimit``을 사용할 수 없는 macOS에서는 ``exec`` 전에 ``preexec_fn``에서 제한이
    설정됩니다. 두 경우 모두 셸은 자체 프로세스 그룹에서 실행되므로 시간 초과 시
    전체 하위 트리를 종료할 수 있습니다.
    """

    cpu_time_seconds: int | None = None
    memory_bytes: int | None = None
    create_process_group: bool = True

    _limits_requested: bool = field(init=False, repr=False, default=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.cpu_time_seconds is not None and self.cpu_time_seconds <= 0:
            msg = "cpu_time_seconds는 제공되는 경우 양수여야 합니다."
            raise ValueError(msg)
        if self.memory_bytes is not None and self.memory_bytes <= 0:
            msg = "memory_bytes는 제공되는 경우 양수여야 합니다."
            raise ValueError(msg)
        self._limits_requested = any(
            value is not None for value in (self.cpu_time_seconds, self.memory_bytes)
        )
        if self._limits_requested and resource is None:
            msg = (
                "HostExecutionPolicy CPU/메모리 제한은 Python 'resource' 모듈이 필요합니다. "
                "제한을 제거하거나 POSIX 플랫폼에서 실행하세요."
            )
            raise RuntimeError(msg)

    def spawn(
        self,
        *,
        workspace: Path,
        env: Mapping[str, str],
        command: Sequence[str],
    ) -> subprocess.Popen[str]:
        process = _launch_subprocess(
            list(command),
            env=env,
            cwd=workspace,
            preexec_fn=self._create_preexec_fn(),
            start_new_session=self.create_process_group,
        )
        self._apply_post_spawn_limits(process)
        return process

    def _create_preexec_fn(self) -> typing.Callable[[], None] | None:
        if not self._limits_requested or self._can_use_prlimit():
            return None

        def _configure() -> None:  # pragma: no cover - depends on OS
            if self.cpu_time_seconds is not None:
                limit = (self.cpu_time_seconds, self.cpu_time_seconds)
                resource.setrlimit(resource.RLIMIT_CPU, limit)
            if self.memory_bytes is not None:
                limit = (self.memory_bytes, self.memory_bytes)
                if hasattr(resource, "RLIMIT_AS"):
                    resource.setrlimit(resource.RLIMIT_AS, limit)
                elif hasattr(resource, "RLIMIT_DATA"):
                    resource.setrlimit(resource.RLIMIT_DATA, limit)

        return _configure

    def _apply_post_spawn_limits(self, process: subprocess.Popen[str]) -> None:
        if not self._limits_requested or not self._can_use_prlimit():
            return
        if resource is None:  # pragma: no cover - defensive
            return
        pid = process.pid
        if pid is None:
            return
        try:
            prlimit = typing.cast("typing.Any", resource).prlimit
            if self.cpu_time_seconds is not None:
                prlimit(pid, resource.RLIMIT_CPU, (self.cpu_time_seconds, self.cpu_time_seconds))
            if self.memory_bytes is not None:
                limit = (self.memory_bytes, self.memory_bytes)
                if hasattr(resource, "RLIMIT_AS"):
                    prlimit(pid, resource.RLIMIT_AS, limit)
                elif hasattr(resource, "RLIMIT_DATA"):
                    prlimit(pid, resource.RLIMIT_DATA, limit)
        except OSError as exc:  # pragma: no cover - depends on platform support
            msg = "prlimit을 통한 리소스 제한 적용에 실패했습니다."
            raise RuntimeError(msg) from exc

    @staticmethod
    def _can_use_prlimit() -> bool:
        return (
            resource is not None
            and hasattr(resource, "prlimit")
            and sys.platform.startswith("linux")
        )


@dataclass
class CodexSandboxExecutionPolicy(BaseExecutionPolicy):
    """Codex CLI 샌드박스를 통해 셸을 실행합니다.

    Codex CLI가 설치되어 있고 Anthropic의 Seatbelt(macOS) 또는 Landlock/seccomp(Linux)
    프로필에서 제공하는 추가 시스템 호출 및 파일시스템 제한이 필요한 경우 이상적입니다.
    명령은 여전히 호스트에서 실행되지만 CLI에서 요청한 샌드박스 내에서 실행됩니다.
    Codex 바이너리를 사용할 수 없거나 런타임에 필요한 커널 기능이 없는 경우(예: 일부
    컨테이너 내부의 Landlock), 프로세스 시작이 :class:`RuntimeError`와 함께 실패합니다.

    Codex CLI 프로필과 정렬하려면 ``config_overrides``를 통해 샌드박스 동작을 구성하세요.
    이 정책은 자체 리소스 제한을 추가하지 않으므로 필요에 따라 호스트 수준
    보호(cgroups, 컨테이너 리소스 제한)와 결합하세요.
    """

    binary: str = "codex"
    platform: typing.Literal["auto", "macos", "linux"] = "auto"
    config_overrides: Mapping[str, typing.Any] = field(default_factory=dict)

    def spawn(
        self,
        *,
        workspace: Path,
        env: Mapping[str, str],
        command: Sequence[str],
    ) -> subprocess.Popen[str]:
        full_command = self._build_command(command)
        return _launch_subprocess(
            full_command,
            env=env,
            cwd=workspace,
            preexec_fn=None,
            start_new_session=False,
        )

    def _build_command(self, command: Sequence[str]) -> list[str]:
        binary = self._resolve_binary()
        platform_arg = self._determine_platform()
        full_command: list[str] = [binary, "sandbox", platform_arg]
        for key, value in sorted(dict(self.config_overrides).items()):
            full_command.extend(["-c", f"{key}={self._format_override(value)}"])
        full_command.append("--")
        full_command.extend(command)
        return full_command

    def _resolve_binary(self) -> str:
        path = shutil.which(self.binary)
        if path is None:
            msg = (
                "Codex 샌드박스 정책은 '%s' CLI가 설치되어 있고 PATH에서 사용 가능해야 합니다."
            )
            raise RuntimeError(msg % self.binary)
        return path

    def _determine_platform(self) -> str:
        if self.platform != "auto":
            return self.platform
        if sys.platform.startswith("linux"):
            return "linux"
        if sys.platform == "darwin":
            return "macos"
        msg = (
            "Codex 샌드박스 정책이 지원되는 플랫폼을 확인할 수 없습니다; "
            "'platform'을 명시적으로 설정하세요."
        )
        raise RuntimeError(msg)

    @staticmethod
    def _format_override(value: typing.Any) -> str:
        try:
            return json.dumps(value)
        except TypeError:
            return str(value)


@dataclass
class DockerExecutionPolicy(BaseExecutionPolicy):
    """전용 Docker 컨테이너 내부에서 셸을 실행합니다.

    신뢰할 수 없는 사용자로부터 명령이 발생하거나 세션 간 강력한 격리가 필요한 경우
    이 정책을 선택하세요. 기본적으로 작업 공간은 기존의 임시가 아닌 디렉터리를
    참조하는 경우에만 바인드 마운트됩니다. 임시 세션은 호스트 노출을 최소화하기 위해
    마운트 없이 실행됩니다. 컨테이너의 네트워크 네임스페이스는 기본적으로 비활성화되며
    (``--network none``) ``read_only_rootfs`` 및 ``user``를 통해 추가 강화를 활성화할
    수 있습니다.

    보안 보장은 Docker 데몬 구성에 따라 다릅니다. Docker가 잠긴 호스트(rootless 모드,
    AppArmor/SELinux 등)에서 에이전트를 실행하고 ``extra_run_args``를 통해 전달되는
    추가 볼륨이나 기능을 검토하세요. 기본 이미지는 ``python:3.12-alpine3.19``이며,
    사전 설치된 도구가 필요한 경우 사용자 정의 이미지를 제공하세요.
    """

    binary: str = "docker"
    image: str = "python:3.12-alpine3.19"
    remove_container_on_exit: bool = True
    network_enabled: bool = False
    extra_run_args: Sequence[str] | None = None
    memory_bytes: int | None = None
    cpu_time_seconds: typing.Any | None = None
    cpus: str | None = None
    read_only_rootfs: bool = False
    user: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.memory_bytes is not None and self.memory_bytes <= 0:
            msg = "memory_bytes는 제공되는 경우 양수여야 합니다."
            raise ValueError(msg)
        if self.cpu_time_seconds is not None:
            msg = (
                "DockerExecutionPolicy는 cpu_time_seconds를 지원하지 않습니다; '--cpus'와 같은 "
                "Docker 실행 옵션을 사용하여 CPU 제한을 구성하세요."
            )
            raise RuntimeError(msg)
        if self.cpus is not None and not self.cpus.strip():
            msg = "cpus는 제공되는 경우 비어 있지 않은 문자열이어야 합니다."
            raise ValueError(msg)
        if self.user is not None and not self.user.strip():
            msg = "user는 제공되는 경우 비어 있지 않은 문자열이어야 합니다."
            raise ValueError(msg)
        self.extra_run_args = tuple(self.extra_run_args or ())

    def spawn(
        self,
        *,
        workspace: Path,
        env: Mapping[str, str],
        command: Sequence[str],
    ) -> subprocess.Popen[str]:
        full_command = self._build_command(workspace, env, command)
        host_env = os.environ.copy()
        return _launch_subprocess(
            full_command,
            env=host_env,
            cwd=workspace,
            preexec_fn=None,
            start_new_session=False,
        )

    def _build_command(
        self,
        workspace: Path,
        env: Mapping[str, str],
        command: Sequence[str],
    ) -> list[str]:
        binary = self._resolve_binary()
        full_command: list[str] = [binary, "run", "-i"]
        if self.remove_container_on_exit:
            full_command.append("--rm")
        if not self.network_enabled:
            full_command.extend(["--network", "none"])
        if self.memory_bytes is not None:
            full_command.extend(["--memory", str(self.memory_bytes)])
        if self._should_mount_workspace(workspace):
            host_path = str(workspace)
            full_command.extend(["-v", f"{host_path}:{host_path}"])
            full_command.extend(["-w", host_path])
        else:
            full_command.extend(["-w", "/"])
        if self.read_only_rootfs:
            full_command.append("--read-only")
        for key, value in env.items():
            full_command.extend(["-e", f"{key}={value}"])
        if self.cpus is not None:
            full_command.extend(["--cpus", self.cpus])
        if self.user is not None:
            full_command.extend(["--user", self.user])
        if self.extra_run_args:
            full_command.extend(self.extra_run_args)
        full_command.append(self.image)
        full_command.extend(command)
        return full_command

    @staticmethod
    def _should_mount_workspace(workspace: Path) -> bool:
        return not workspace.name.startswith(SHELL_TEMP_PREFIX)

    def _resolve_binary(self) -> str:
        path = shutil.which(self.binary)
        if path is None:
            msg = (
                "Docker 실행 정책은 '%s' CLI가 설치되어 있고"
                " PATH에서 사용 가능해야 합니다."
            )
            raise RuntimeError(msg % self.binary)
        return path


__all__ = [
    "BaseExecutionPolicy",
    "CodexSandboxExecutionPolicy",
    "DockerExecutionPolicy",
    "HostExecutionPolicy",
]
