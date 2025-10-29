"""Anthropic 텍스트 에디터 및 메모리 도구 미들웨어.

이 모듈은 스키마 없는 도구 정의와 도구 호출 인터셉션을 사용하여
Anthropic의 텍스트 에디터와 메모리 도구의 클라이언트 측 구현을 제공합니다.
"""

from __future__ import annotations

import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from typing_extensions import NotRequired, TypedDict

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from langchain.tools.tool_node import ToolCallRequest

# Tool type constants
TEXT_EDITOR_TOOL_TYPE = "text_editor_20250728"
TEXT_EDITOR_TOOL_NAME = "str_replace_based_edit_tool"
MEMORY_TOOL_TYPE = "memory_20250818"
MEMORY_TOOL_NAME = "memory"

MEMORY_SYSTEM_PROMPT = """IMPORTANT: ALWAYS VIEW YOUR MEMORY DIRECTORY BEFORE \
DOING ANYTHING ELSE.
MEMORY PROTOCOL:
1. Use the `view` command of your `memory` tool to check for earlier progress.
2. ... (work on the task) ...
   - As you make progress, record status / progress / thoughts etc in your memory.
ASSUME INTERRUPTION: Your context window might be reset at any moment, so you risk \
losing any progress that is not recorded in your memory directory."""


class FileData(TypedDict):
    """파일 내용을 저장하기 위한 데이터 구조."""

    content: list[str]
    """파일의 줄 목록."""

    created_at: str
    """파일 생성 시각의 ISO 8601 타임스탬프."""

    modified_at: str
    """마지막 수정 시각의 ISO 8601 타임스탬프."""


def files_reducer(
    left: dict[str, FileData] | None, right: dict[str, FileData | None]
) -> dict[str, FileData]:
    """파일 업데이트를 병합하는 커스텀 리듀서.

    Args:
        left: 기존 파일 딕셔너리.
        right: 병합할 새 파일 딕셔너리 (None 값은 파일 삭제).

    Returns:
        일치하는 키에 대해 right가 left를 덮어쓰는 병합된 딕셔너리.
    """
    if left is None:
        # 초기화 시 None 값 필터링
        return {k: v for k, v in right.items() if v is not None}

    # None 값(삭제)을 필터링하며 병합
    result = {**left}
    for k, v in right.items():
        if v is None:
            result.pop(k, None)
        else:
            result[k] = v
    return result


class AnthropicToolsState(AgentState):
    """Anthropic 텍스트 에디터 및 메모리 도구를 위한 상태 스키마."""

    text_editor_files: NotRequired[Annotated[dict[str, FileData], files_reducer]]
    """텍스트 에디터 도구용 가상 파일 시스템."""

    memory_files: NotRequired[Annotated[dict[str, FileData], files_reducer]]
    """메모리 도구용 가상 파일 시스템."""


def _validate_path(path: str, *, allowed_prefixes: Sequence[str] | None = None) -> str:
    """보안을 위해 파일 경로를 검증하고 정규화합니다.

    Args:
        path: 검증할 경로.
        allowed_prefixes: 허용된 경로 접두사 목록(선택사항).

    Returns:
        정규화된 표준 경로.

    Raises:
        ValueError: 경로에 순회 시퀀스가 포함되어 있거나 접두사 규칙을 위반하는 경우.
    """
    # 순회 시도가 있는 경로 거부
    if ".." in path or path.startswith("~"):
        msg = f"Path traversal not allowed: {path}"
        raise ValueError(msg)

    # 경로 정규화 (., // 등 해결)
    normalized = os.path.normpath(path)

    # 일관성을 위해 슬래시를 정방향으로 변환
    normalized = normalized.replace("\\", "/")

    # 경로가 /로 시작하도록 보장
    if not normalized.startswith("/"):
        normalized = f"/{normalized}"

    # 지정된 경우 허용된 접두사 확인
    if allowed_prefixes is not None and not any(
        normalized.startswith(prefix) for prefix in allowed_prefixes
    ):
        msg = f"Path must start with one of {allowed_prefixes}: {path}"
        raise ValueError(msg)

    return normalized


def _list_directory(files: dict[str, FileData], path: str) -> list[str]:
    """디렉토리의 파일 목록을 반환합니다.

    Args:
        files: 파일 딕셔너리.
        path: 정규화된 디렉토리 경로.

    Returns:
        디렉토리의 파일 경로를 정렬된 목록.
    """
    # 디렉토리 매칭을 위해 경로가 /로 끝나도록 보장
    dir_path = path if path.endswith("/") else f"{path}/"

    matching_files = []
    for file_path in files:
        if file_path.startswith(dir_path):
            # 디렉토리로부터의 상대 경로 가져오기
            relative = file_path[len(dir_path) :]
            # 직접 자식만 포함 (하위 디렉토리 제외)
            if "/" not in relative:
                matching_files.append(file_path)

    return sorted(matching_files)


class _StateClaudeFileToolMiddleware(AgentMiddleware):
    """상태 기반 파일 도구 미들웨어의 기본 클래스 (내부용)."""

    state_schema = AnthropicToolsState

    def __init__(
        self,
        *,
        tool_type: str,
        tool_name: str,
        state_key: str,
        allowed_path_prefixes: Sequence[str] | None = None,
        system_prompt: str | None = None,
    ) -> None:
        """미들웨어를 초기화합니다.

        Args:
            tool_type: 도구 타입 식별자.
            tool_name: 도구 이름.
            state_key: 파일 저장을 위한 상태 키.
            allowed_path_prefixes: 허용된 경로 접두사 목록(선택사항).
            system_prompt: 주입할 시스템 프롬프트(선택사항).
        """
        self.tool_type = tool_type
        self.tool_name = tool_name
        self.state_key = state_key
        self.allowed_prefixes = allowed_path_prefixes
        self.system_prompt = system_prompt

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """도구와 선택적 시스템 프롬프트를 주입합니다."""
        # 도구 추가
        tools = list(request.tools or [])
        tools.append(
            {
                "type": self.tool_type,
                "name": self.tool_name,
            }
        )
        request.tools = tools

        # 제공된 경우 시스템 프롬프트 주입
        if self.system_prompt:
            request.system_prompt = (
                request.system_prompt + "\n\n" + self.system_prompt
                if request.system_prompt
                else self.system_prompt
            )

        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """도구와 선택적 시스템 프롬프트를 주입합니다 (비동기 버전)."""
        # 도구 추가
        tools = list(request.tools or [])
        tools.append(
            {
                "type": self.tool_type,
                "name": self.tool_name,
            }
        )
        request.tools = tools

        # 제공된 경우 시스템 프롬프트 주입
        if self.system_prompt:
            request.system_prompt = (
                request.system_prompt + "\n\n" + self.system_prompt
                if request.system_prompt
                else self.system_prompt
            )

        return await handler(request)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """도구 호출을 가로챕니다."""
        tool_call = request.tool_call
        tool_name = tool_call.get("name")

        if tool_name != self.tool_name:
            return handler(request)

        # 도구 호출 처리
        try:
            args = tool_call.get("args", {})
            command = args.get("command")
            state = request.state

            if command == "view":
                return self._handle_view(args, state, tool_call["id"])
            if command == "create":
                return self._handle_create(args, state, tool_call["id"])
            if command == "str_replace":
                return self._handle_str_replace(args, state, tool_call["id"])
            if command == "insert":
                return self._handle_insert(args, state, tool_call["id"])
            if command == "delete":
                return self._handle_delete(args, state, tool_call["id"])
            if command == "rename":
                return self._handle_rename(args, state, tool_call["id"])

            msg = f"Unknown command: {command}"
            return ToolMessage(
                content=msg,
                tool_call_id=tool_call["id"],
                name=tool_name,
                status="error",
            )
        except (ValueError, FileNotFoundError) as e:
            return ToolMessage(
                content=str(e),
                tool_call_id=tool_call["id"],
                name=tool_name,
                status="error",
            )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """도구 호출을 가로챕니다 (비동기 버전)."""
        tool_call = request.tool_call
        tool_name = tool_call.get("name")

        if tool_name != self.tool_name:
            return await handler(request)

        # 도구 호출 처리
        try:
            args = tool_call.get("args", {})
            command = args.get("command")
            state = request.state

            if command == "view":
                return self._handle_view(args, state, tool_call["id"])
            if command == "create":
                return self._handle_create(args, state, tool_call["id"])
            if command == "str_replace":
                return self._handle_str_replace(args, state, tool_call["id"])
            if command == "insert":
                return self._handle_insert(args, state, tool_call["id"])
            if command == "delete":
                return self._handle_delete(args, state, tool_call["id"])
            if command == "rename":
                return self._handle_rename(args, state, tool_call["id"])

            msg = f"Unknown command: {command}"
            return ToolMessage(
                content=msg,
                tool_call_id=tool_call["id"],
                name=tool_name,
                status="error",
            )
        except (ValueError, FileNotFoundError) as e:
            return ToolMessage(
                content=str(e),
                tool_call_id=tool_call["id"],
                name=tool_name,
                status="error",
            )

    def _handle_view(
        self, args: dict, state: AnthropicToolsState, tool_call_id: str | None
    ) -> Command:
        """view 명령을 처리합니다."""
        path = args["path"]
        normalized_path = _validate_path(path, allowed_prefixes=self.allowed_prefixes)

        files = cast("dict[str, Any]", state.get(self.state_key, {}))
        file_data = files.get(normalized_path)

        if file_data is None:
            # 디렉토리 목록 시도
            matching = _list_directory(files, normalized_path)

            if matching:
                content = "\n".join(matching)
                return Command(
                    update={
                        "messages": [
                            ToolMessage(
                                content=content,
                                tool_call_id=tool_call_id,
                                name=self.tool_name,
                            )
                        ]
                    }
                )

            msg = f"File not found: {path}"
            raise FileNotFoundError(msg)

        # 줄 번호와 함께 파일 내용 포맷
        lines_content = file_data["content"]
        formatted_lines = [f"{i + 1}|{line}" for i, line in enumerate(lines_content)]
        content = "\n".join(formatted_lines)

        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=content,
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ]
            }
        )

    def _handle_create(
        self, args: dict, state: AnthropicToolsState, tool_call_id: str | None
    ) -> Command:
        """create 명령을 처리합니다."""
        path = args["path"]
        file_text = args["file_text"]

        normalized_path = _validate_path(path, allowed_prefixes=self.allowed_prefixes)

        # 기존 파일 가져오기
        files = cast("dict[str, Any]", state.get(self.state_key, {}))
        existing = files.get(normalized_path)

        # 파일 데이터 생성
        now = datetime.now(timezone.utc).isoformat()
        created_at = existing["created_at"] if existing else now

        content_lines = file_text.split("\n")

        return Command(
            update={
                self.state_key: {
                    normalized_path: {
                        "content": content_lines,
                        "created_at": created_at,
                        "modified_at": now,
                    }
                },
                "messages": [
                    ToolMessage(
                        content=f"File created: {path}",
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ],
            }
        )

    def _handle_str_replace(
        self, args: dict, state: AnthropicToolsState, tool_call_id: str | None
    ) -> Command:
        """str_replace 명령을 처리합니다."""
        path = args["path"]
        old_str = args["old_str"]
        new_str = args.get("new_str", "")

        normalized_path = _validate_path(path, allowed_prefixes=self.allowed_prefixes)

        # 파일 읽기
        files = cast("dict[str, Any]", state.get(self.state_key, {}))
        file_data = files.get(normalized_path)
        if file_data is None:
            msg = f"File not found: {path}"
            raise FileNotFoundError(msg)

        lines_content = file_data["content"]
        content = "\n".join(lines_content)

        # 문자열 교체
        if old_str not in content:
            msg = f"String not found in file: {old_str}"
            raise ValueError(msg)

        new_content = content.replace(old_str, new_str, 1)
        new_lines = new_content.split("\n")

        # 파일 업데이트
        now = datetime.now(timezone.utc).isoformat()

        return Command(
            update={
                self.state_key: {
                    normalized_path: {
                        "content": new_lines,
                        "created_at": file_data["created_at"],
                        "modified_at": now,
                    }
                },
                "messages": [
                    ToolMessage(
                        content=f"String replaced in {path}",
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ],
            }
        )

    def _handle_insert(
        self, args: dict, state: AnthropicToolsState, tool_call_id: str | None
    ) -> Command:
        """insert 명령을 처리합니다."""
        path = args["path"]
        insert_line = args["insert_line"]
        text_to_insert = args["new_str"]

        normalized_path = _validate_path(path, allowed_prefixes=self.allowed_prefixes)

        # 파일 읽기
        files = cast("dict[str, Any]", state.get(self.state_key, {}))
        file_data = files.get(normalized_path)
        if file_data is None:
            msg = f"File not found: {path}"
            raise FileNotFoundError(msg)

        lines_content = file_data["content"]
        new_lines = text_to_insert.split("\n")

        # insert_line 이후에 삽입 (0-인덱스)
        updated_lines = (
            lines_content[:insert_line] + new_lines + lines_content[insert_line:]
        )

        # 파일 업데이트
        now = datetime.now(timezone.utc).isoformat()

        return Command(
            update={
                self.state_key: {
                    normalized_path: {
                        "content": updated_lines,
                        "created_at": file_data["created_at"],
                        "modified_at": now,
                    }
                },
                "messages": [
                    ToolMessage(
                        content=f"Text inserted in {path}",
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ],
            }
        )

    def _handle_delete(
        self,
        args: dict,
        state: AnthropicToolsState,
        tool_call_id: str | None,
    ) -> Command:
        """delete 명령을 처리합니다."""
        path = args["path"]

        normalized_path = _validate_path(path, allowed_prefixes=self.allowed_prefixes)

        return Command(
            update={
                self.state_key: {normalized_path: None},
                "messages": [
                    ToolMessage(
                        content=f"File deleted: {path}",
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ],
            }
        )

    def _handle_rename(
        self, args: dict, state: AnthropicToolsState, tool_call_id: str | None
    ) -> Command:
        """rename 명령을 처리합니다."""
        old_path = args["old_path"]
        new_path = args["new_path"]

        normalized_old = _validate_path(
            old_path, allowed_prefixes=self.allowed_prefixes
        )
        normalized_new = _validate_path(
            new_path, allowed_prefixes=self.allowed_prefixes
        )

        # 파일 읽기
        files = cast("dict[str, Any]", state.get(self.state_key, {}))
        file_data = files.get(normalized_old)
        if file_data is None:
            msg = f"File not found: {old_path}"
            raise ValueError(msg)

        # 타임스탬프 업데이트
        now = datetime.now(timezone.utc).isoformat()
        file_data_copy = file_data.copy()
        file_data_copy["modified_at"] = now

        return Command(
            update={
                self.state_key: {
                    normalized_old: None,
                    normalized_new: file_data_copy,
                },
                "messages": [
                    ToolMessage(
                        content=f"File renamed: {old_path} -> {new_path}",
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ],
            }
        )


class StateClaudeTextEditorMiddleware(_StateClaudeFileToolMiddleware):
    """상태 기반 텍스트 에디터 도구 미들웨어.

    LangGraph 상태를 사용하여 Anthropic의 text_editor 도구를 제공합니다.
    파일은 대화 스레드 동안 유지됩니다.

    Example:
        ```python
        from langchain.agents import create_agent
        from langchain.agents.middleware import StateTextEditorToolMiddleware

        agent = create_agent(
            model=model,
            tools=[],
            middleware=[StateTextEditorToolMiddleware()],
        )
        ```
    """

    def __init__(
        self,
        *,
        allowed_path_prefixes: Sequence[str] | None = None,
    ) -> None:
        """텍스트 에디터 미들웨어를 초기화합니다.

        Args:
            allowed_path_prefixes: 허용된 경로 접두사 목록(선택사항).
                지정된 경우 이 접두사로 시작하는 경로만 허용됩니다.
        """
        super().__init__(
            tool_type=TEXT_EDITOR_TOOL_TYPE,
            tool_name=TEXT_EDITOR_TOOL_NAME,
            state_key="text_editor_files",
            allowed_path_prefixes=allowed_path_prefixes,
        )


class StateClaudeMemoryMiddleware(_StateClaudeFileToolMiddleware):
    """상태 기반 메모리 도구 미들웨어.

    LangGraph 상태를 사용하여 Anthropic의 메모리 도구를 제공합니다.
    파일은 대화 스레드 동안 유지됩니다. /memories 접두사를 강제하고
    Anthropic이 권장하는 시스템 프롬프트를 주입합니다.

    Example:
        ```python
        from langchain.agents import create_agent
        from langchain.agents.middleware import StateMemoryToolMiddleware

        agent = create_agent(
            model=model,
            tools=[],
            middleware=[StateMemoryToolMiddleware()],
        )
        ```
    """

    def __init__(
        self,
        *,
        allowed_path_prefixes: Sequence[str] | None = None,
        system_prompt: str = MEMORY_SYSTEM_PROMPT,
    ) -> None:
        """메모리 미들웨어를 초기화합니다.

        Args:
            allowed_path_prefixes: 허용된 경로 접두사 목록(선택사항).
                기본값은 ["/memories"]입니다.
            system_prompt: 주입할 시스템 프롬프트. 기본값은 Anthropic이
                권장하는 메모리 프롬프트입니다.
        """
        super().__init__(
            tool_type=MEMORY_TOOL_TYPE,
            tool_name=MEMORY_TOOL_NAME,
            state_key="memory_files",
            allowed_path_prefixes=allowed_path_prefixes or ["/memories"],
            system_prompt=system_prompt,
        )


class _FilesystemClaudeFileToolMiddleware(AgentMiddleware):
    """파일시스템 기반 파일 도구 미들웨어의 기본 클래스 (내부용)."""

    def __init__(
        self,
        *,
        tool_type: str,
        tool_name: str,
        root_path: str,
        allowed_prefixes: list[str] | None = None,
        max_file_size_mb: int = 10,
        system_prompt: str | None = None,
    ) -> None:
        """미들웨어를 초기화합니다.

        Args:
            tool_type: 도구 타입 식별자.
            tool_name: 도구 이름.
            root_path: 파일 작업을 위한 루트 디렉토리.
            allowed_prefixes: 허용된 가상 경로 접두사 목록(선택사항).
            max_file_size_mb: 최대 파일 크기(MB 단위).
            system_prompt: 주입할 시스템 프롬프트(선택사항).
        """
        self.tool_type = tool_type
        self.tool_name = tool_name
        self.root_path = Path(root_path).resolve()
        self.allowed_prefixes = allowed_prefixes or ["/"]
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self.system_prompt = system_prompt

        # 루트 디렉토리가 없으면 생성
        self.root_path.mkdir(parents=True, exist_ok=True)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """도구와 선택적 시스템 프롬프트를 주입합니다."""
        # 도구 추가
        tools = list(request.tools or [])
        tools.append(
            {
                "type": self.tool_type,
                "name": self.tool_name,
            }
        )
        request.tools = tools

        # 제공된 경우 시스템 프롬프트 주입
        if self.system_prompt:
            request.system_prompt = (
                request.system_prompt + "\n\n" + self.system_prompt
                if request.system_prompt
                else self.system_prompt
            )
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """도구와 선택적 시스템 프롬프트를 주입합니다 (비동기 버전)."""
        # 도구 추가
        tools = list(request.tools or [])
        tools.append(
            {
                "type": self.tool_type,
                "name": self.tool_name,
            }
        )
        request.tools = tools

        # 제공된 경우 시스템 프롬프트 주입
        if self.system_prompt:
            request.system_prompt = (
                request.system_prompt + "\n\n" + self.system_prompt
                if request.system_prompt
                else self.system_prompt
            )

        return await handler(request)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """도구 호출을 가로챕니다."""
        tool_call = request.tool_call
        tool_name = tool_call.get("name")

        if tool_name != self.tool_name:
            return handler(request)

        # 도구 호출 처리
        try:
            args = tool_call.get("args", {})
            command = args.get("command")

            if command == "view":
                return self._handle_view(args, tool_call["id"])
            if command == "create":
                return self._handle_create(args, tool_call["id"])
            if command == "str_replace":
                return self._handle_str_replace(args, tool_call["id"])
            if command == "insert":
                return self._handle_insert(args, tool_call["id"])
            if command == "delete":
                return self._handle_delete(args, tool_call["id"])
            if command == "rename":
                return self._handle_rename(args, tool_call["id"])

            msg = f"Unknown command: {command}"
            return ToolMessage(
                content=msg,
                tool_call_id=tool_call["id"],
                name=tool_name,
                status="error",
            )
        except (ValueError, FileNotFoundError) as e:
            return ToolMessage(
                content=str(e),
                tool_call_id=tool_call["id"],
                name=tool_name,
                status="error",
            )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """도구 호출을 가로챕니다 (비동기 버전)."""
        tool_call = request.tool_call
        tool_name = tool_call.get("name")

        if tool_name != self.tool_name:
            return await handler(request)

        # 도구 호출 처리
        try:
            args = tool_call.get("args", {})
            command = args.get("command")

            if command == "view":
                return self._handle_view(args, tool_call["id"])
            if command == "create":
                return self._handle_create(args, tool_call["id"])
            if command == "str_replace":
                return self._handle_str_replace(args, tool_call["id"])
            if command == "insert":
                return self._handle_insert(args, tool_call["id"])
            if command == "delete":
                return self._handle_delete(args, tool_call["id"])
            if command == "rename":
                return self._handle_rename(args, tool_call["id"])

            msg = f"Unknown command: {command}"
            return ToolMessage(
                content=msg,
                tool_call_id=tool_call["id"],
                name=tool_name,
                status="error",
            )
        except (ValueError, FileNotFoundError) as e:
            return ToolMessage(
                content=str(e),
                tool_call_id=tool_call["id"],
                name=tool_name,
                status="error",
            )

    def _validate_and_resolve_path(self, path: str) -> Path:
        """가상 경로를 파일시스템 경로로 검증하고 해석합니다.

        Args:
            path: 가상 경로 (예: /file.txt 또는 /src/main.py).

        Returns:
            root_path 내의 해석된 절대 파일시스템 경로.

        Raises:
            ValueError: 경로에 순회 시도가 포함되어 있거나, 루트 디렉토리를 벗어나거나,
                allowed_prefixes 제한을 위반하는 경우.
        """
        # 경로 정규화
        if not path.startswith("/"):
            path = "/" + path

        # 경로 순회 확인
        if ".." in path or "~" in path:
            msg = "Path traversal not allowed"
            raise ValueError(msg)

        # 가상 경로를 파일시스템 경로로 변환
        # 선행 /를 제거하고 루트에 대해 상대적으로 해석
        relative = path.lstrip("/")
        full_path = (self.root_path / relative).resolve()

        # 경로가 루트 내에 있는지 확인
        try:
            full_path.relative_to(self.root_path)
        except ValueError:
            msg = f"Path outside root directory: {path}"
            raise ValueError(msg) from None

        # 허용된 접두사 확인
        virtual_path = "/" + str(full_path.relative_to(self.root_path))
        if self.allowed_prefixes:
            allowed = any(
                virtual_path.startswith(prefix) or virtual_path == prefix.rstrip("/")
                for prefix in self.allowed_prefixes
            )
            if not allowed:
                msg = f"Path must start with one of: {self.allowed_prefixes}"
                raise ValueError(msg)

        return full_path

    def _handle_view(self, args: dict, tool_call_id: str | None) -> Command:
        """view 명령을 처리합니다."""
        path = args["path"]
        full_path = self._validate_and_resolve_path(path)

        if not full_path.exists() or not full_path.is_file():
            msg = f"File not found: {path}"
            raise FileNotFoundError(msg)

        # 파일 크기 확인
        if full_path.stat().st_size > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes / 1024 / 1024
            msg = f"File too large: {path} exceeds {max_mb}MB"
            raise ValueError(msg)

        # 파일 읽기
        try:
            content = full_path.read_text()
        except UnicodeDecodeError as e:
            msg = f"Cannot decode file {path}: {e}"
            raise ValueError(msg) from e

        # 줄 번호와 함께 포맷
        lines = content.split("\n")
        # 존재하는 경우 후행 개행문자의 빈 문자열 제거
        if lines and lines[-1] == "":
            lines = lines[:-1]
        formatted_lines = [f"{i + 1}|{line}" for i, line in enumerate(lines)]
        formatted_content = "\n".join(formatted_lines)

        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=formatted_content,
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ]
            }
        )

    def _handle_create(self, args: dict, tool_call_id: str | None) -> Command:
        """create 명령을 처리합니다."""
        path = args["path"]
        file_text = args["file_text"]

        full_path = self._validate_and_resolve_path(path)

        # 부모 디렉토리 생성
        full_path.parent.mkdir(parents=True, exist_ok=True)

        # 파일 쓰기
        full_path.write_text(file_text + "\n")

        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"File created: {path}",
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ]
            }
        )

    def _handle_str_replace(self, args: dict, tool_call_id: str | None) -> Command:
        """str_replace 명령을 처리합니다."""
        path = args["path"]
        old_str = args["old_str"]
        new_str = args.get("new_str", "")

        full_path = self._validate_and_resolve_path(path)

        if not full_path.exists():
            msg = f"File not found: {path}"
            raise FileNotFoundError(msg)

        # 파일 읽기
        content = full_path.read_text()

        # 문자열 교체
        if old_str not in content:
            msg = f"String not found in file: {old_str}"
            raise ValueError(msg)

        new_content = content.replace(old_str, new_str, 1)

        # 다시 쓰기
        full_path.write_text(new_content)

        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"String replaced in {path}",
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ]
            }
        )

    def _handle_insert(self, args: dict, tool_call_id: str | None) -> Command:
        """insert 명령을 처리합니다."""
        path = args["path"]
        insert_line = args["insert_line"]
        text_to_insert = args["new_str"]

        full_path = self._validate_and_resolve_path(path)

        if not full_path.exists():
            msg = f"File not found: {path}"
            raise FileNotFoundError(msg)

        # 파일 읽기
        content = full_path.read_text()
        lines = content.split("\n")
        # 후행 개행문자 처리
        if lines and lines[-1] == "":
            lines = lines[:-1]
            had_trailing_newline = True
        else:
            had_trailing_newline = False

        new_lines = text_to_insert.split("\n")

        # insert_line 이후에 삽입 (0-인덱스)
        updated_lines = lines[:insert_line] + new_lines + lines[insert_line:]

        # 다시 쓰기
        new_content = "\n".join(updated_lines)
        if had_trailing_newline:
            new_content += "\n"
        full_path.write_text(new_content)

        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"Text inserted in {path}",
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ]
            }
        )

    def _handle_delete(self, args: dict, tool_call_id: str | None) -> Command:
        """삭제 명령을 처리합니다."""
        path = args["path"]
        full_path = self._validate_and_resolve_path(path)

        if full_path.is_file():
            full_path.unlink()
        elif full_path.is_dir():
            shutil.rmtree(full_path)
        # 존재하지 않으면 조용히 성공

        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"File deleted: {path}",
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ]
            }
        )

    def _handle_rename(self, args: dict, tool_call_id: str | None) -> Command:
        """이름 변경 명령을 처리합니다."""
        old_path = args["old_path"]
        new_path = args["new_path"]

        old_full = self._validate_and_resolve_path(old_path)
        new_full = self._validate_and_resolve_path(new_path)

        if not old_full.exists():
            msg = f"File not found: {old_path}"
            raise ValueError(msg)

        # 새 경로의 부모 디렉토리 생성
        new_full.parent.mkdir(parents=True, exist_ok=True)

        # 이름 변경
        old_full.rename(new_full)

        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"File renamed: {old_path} -> {new_path}",
                        tool_call_id=tool_call_id,
                        name=self.tool_name,
                    )
                ]
            }
        )


class FilesystemClaudeTextEditorMiddleware(_FilesystemClaudeFileToolMiddleware):
    """파일시스템 기반 텍스트 에디터 도구 미들웨어.

    로컬 파일시스템을 사용하여 Anthropic의 text_editor 도구를 제공합니다.
    사용자는 볼륨, git 또는 기타 메커니즘을 통해 영속성을 처리합니다.

    Example:
        ```python
        from langchain.agents import create_agent
        from langchain.agents.middleware import FilesystemTextEditorToolMiddleware

        agent = create_agent(
            model=model,
            tools=[],
            middleware=[FilesystemTextEditorToolMiddleware(root_path="/workspace")],
        )
        ```
    """

    def __init__(
        self,
        *,
        root_path: str,
        allowed_prefixes: list[str] | None = None,
        max_file_size_mb: int = 10,
    ) -> None:
        """텍스트 에디터 미들웨어를 초기화합니다.

        Args:
            root_path: 파일 작업을 위한 루트 디렉토리.
            allowed_prefixes: 허용된 가상 경로 접두사 목록(선택사항,
                기본값: ["/"]).
            max_file_size_mb: 최대 파일 크기(MB 단위, 기본값: 10).
        """
        super().__init__(
            tool_type=TEXT_EDITOR_TOOL_TYPE,
            tool_name=TEXT_EDITOR_TOOL_NAME,
            root_path=root_path,
            allowed_prefixes=allowed_prefixes,
            max_file_size_mb=max_file_size_mb,
        )


class FilesystemClaudeMemoryMiddleware(_FilesystemClaudeFileToolMiddleware):
    """파일시스템 기반 메모리 도구 미들웨어.

    로컬 파일시스템을 사용하여 Anthropic의 메모리 도구를 제공합니다.
    사용자는 볼륨, git 또는 기타 메커니즘을 통해 영속성을 처리합니다.
    /memories 접두사를 강제하고 Anthropic이 권장하는 시스템 프롬프트를 주입합니다.

    Example:
        ```python
        from langchain.agents import create_agent
        from langchain.agents.middleware import FilesystemMemoryToolMiddleware

        agent = create_agent(
            model=model,
            tools=[],
            middleware=[FilesystemMemoryToolMiddleware(root_path="/workspace")],
        )
        ```
    """

    def __init__(
        self,
        *,
        root_path: str,
        allowed_prefixes: list[str] | None = None,
        max_file_size_mb: int = 10,
        system_prompt: str = MEMORY_SYSTEM_PROMPT,
    ) -> None:
        """메모리 미들웨어를 초기화합니다.

        Args:
            root_path: 파일 작업을 위한 루트 디렉토리.
            allowed_prefixes: 허용된 가상 경로 접두사 목록(선택사항).
                기본값은 ["/memories"]입니다.
            max_file_size_mb: 최대 파일 크기(MB 단위, 기본값: 10).
            system_prompt: 주입할 시스템 프롬프트. 기본값은 Anthropic이
                권장하는 메모리 프롬프트입니다.
        """
        super().__init__(
            tool_type=MEMORY_TOOL_TYPE,
            tool_name=MEMORY_TOOL_NAME,
            root_path=root_path,
            allowed_prefixes=allowed_prefixes or ["/memories"],
            max_file_size_mb=max_file_size_mb,
            system_prompt=system_prompt,
        )


__all__ = [
    "AnthropicToolsState",
    "FileData",
    "FilesystemClaudeMemoryMiddleware",
    "FilesystemClaudeTextEditorMiddleware",
    "StateClaudeMemoryMiddleware",
    "StateClaudeTextEditorMiddleware",
]
