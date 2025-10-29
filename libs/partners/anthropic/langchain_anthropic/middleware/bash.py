"""Claude bash 도구를 위한 Anthropic 전용 미들웨어."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain.agents.middleware.shell_tool import ShellToolMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

_CLAUDE_BASH_DESCRIPTOR = {"type": "bash_20250124", "name": "bash"}


class ClaudeBashToolMiddleware(ShellToolMiddleware):
    """Anthropic의 네이티브 bash 도구를 모델에 노출하는 미들웨어."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """클라이언트 측 도구를 등록하지 않고 미들웨어를 초기화합니다."""
        kwargs["shell_command"] = ("/bin/bash",)
        super().__init__(*args, **kwargs)
        # Claude의 네이티브 디스크립터만 유일한 항목이 되도록 기본 도구를 제거합니다.
        self._tool = None  # type: ignore[assignment]
        self.tools = []

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Claude bash 디스크립터가 모델에서 사용 가능하도록 보장합니다."""
        tools = request.tools
        if all(tool is not _CLAUDE_BASH_DESCRIPTOR for tool in tools):
            tools = [*tools, _CLAUDE_BASH_DESCRIPTOR]
            request = request.override(tools=tools)
        return handler(request)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Command | ToolMessage],
    ) -> Command | ToolMessage:
        """Claude bash 도구 호출을 가로채서 로컬에서 실행합니다."""
        tool_call = request.tool_call
        if tool_call.get("name") != "bash":
            return handler(request)
        resources = self._ensure_resources(request.state)
        return self._run_shell_tool(
            resources,
            tool_call["args"],
            tool_call_id=tool_call.get("id"),
        )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[Command | ToolMessage]],
    ) -> Command | ToolMessage:
        """동기 구현을 미러링하는 비동기 인터셉션."""
        tool_call = request.tool_call
        if tool_call.get("name") != "bash":
            return await handler(request)
        resources = self._ensure_resources(request.state)
        return self._run_shell_tool(
            resources,
            tool_call["args"],
            tool_call_id=tool_call.get("id"),
        )

    def _format_tool_message(
        self,
        content: str,
        tool_call_id: str | None,
        *,
        status: Literal["success", "error"],
        artifact: dict[str, Any] | None = None,
    ) -> ToolMessage | str:
        """Claude의 bash 디스크립터를 사용하여 도구 응답을 포맷합니다."""
        if tool_call_id is None:
            return content
        return ToolMessage(
            content=content,
            tool_call_id=tool_call_id,
            name=_CLAUDE_BASH_DESCRIPTOR["name"],
            status=status,
            artifact=artifact or {},
        )


__all__ = ["ClaudeBashToolMiddleware"]
