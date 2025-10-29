"""컨텍스트 편집 미들웨어.

이 미들웨어는 대화가 구성 가능한 토큰 임계값을 초과하면 오래된 도구 결과를
지워서 Anthropic의 컨텍스트 편집 기능을 반영합니다. 구현은 의도적으로
모델에 구애받지 않으므로 모든 LangChain 채팅 모델과 함께 사용할 수 있습니다.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately
from typing_extensions import Protocol

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelCallResult,
    ModelRequest,
    ModelResponse,
)

DEFAULT_TOOL_PLACEHOLDER = "[cleared]"


TokenCounter = Callable[
    [Sequence[BaseMessage]],
    int,
]


class ContextEdit(Protocol):
    """컨텍스트 편집 전략을 설명하는 프로토콜."""

    def apply(
        self,
        messages: list[AnyMessage],
        *,
        count_tokens: TokenCounter,
    ) -> None:
        """메시지 목록에 제자리에서 편집을 적용합니다.

        Args:
            messages: 편집할 메시지 목록.
            count_tokens: 메시지 시퀀스의 토큰 수를 계산하는 함수.
        """
        ...


@dataclass(slots=True)
class ClearToolUsesEdit(ContextEdit):
    """토큰 제한이 초과될 때 도구 출력을 지우기 위한 구성."""

    trigger: int = 100_000
    """편집을 트리거하는 토큰 수."""

    clear_at_least: int = 0
    """편집이 실행될 때 회수할 최소 토큰 수."""

    keep: int = 3
    """보존해야 하는 가장 최근 도구 결과의 수."""

    clear_tool_inputs: bool = False
    """AI 메시지에서 원본 도구 호출 매개변수를 지울지 여부."""

    exclude_tools: Sequence[str] = ()
    """지우기에서 제외할 도구 이름 목록."""

    placeholder: str = DEFAULT_TOOL_PLACEHOLDER
    """지워진 도구 출력에 대해 삽입되는 플레이스홀더 텍스트."""

    def apply(
        self,
        messages: list[AnyMessage],
        *,
        count_tokens: TokenCounter,
    ) -> None:
        """clear-tool-uses 전략을 적용합니다.

        Args:
            messages: 편집할 메시지 목록.
            count_tokens: 메시지 시퀀스의 토큰 수를 계산하는 함수.
        """
        tokens = count_tokens(messages)

        if tokens <= self.trigger:
            return

        candidates = [
            (idx, msg) for idx, msg in enumerate(messages) if isinstance(msg, ToolMessage)
        ]

        if self.keep >= len(candidates):
            candidates = []
        elif self.keep:
            candidates = candidates[: -self.keep]

        cleared_tokens = 0
        excluded_tools = set(self.exclude_tools)

        for idx, tool_message in candidates:
            if tool_message.response_metadata.get("context_editing", {}).get("cleared"):
                continue

            ai_message = next(
                (m for m in reversed(messages[:idx]) if isinstance(m, AIMessage)), None
            )

            if ai_message is None:
                continue

            tool_call = next(
                (
                    call
                    for call in ai_message.tool_calls
                    if call.get("id") == tool_message.tool_call_id
                ),
                None,
            )

            if tool_call is None:
                continue

            if (tool_message.name or tool_call["name"]) in excluded_tools:
                continue

            messages[idx] = tool_message.model_copy(
                update={
                    "artifact": None,
                    "content": self.placeholder,
                    "response_metadata": {
                        **tool_message.response_metadata,
                        "context_editing": {
                            "cleared": True,
                            "strategy": "clear_tool_uses",
                        },
                    },
                }
            )

            if self.clear_tool_inputs:
                messages[messages.index(ai_message)] = self._build_cleared_tool_input_message(
                    ai_message,
                    tool_message.tool_call_id,
                )

            if self.clear_at_least > 0:
                new_token_count = count_tokens(messages)
                cleared_tokens = max(0, tokens - new_token_count)
                if cleared_tokens >= self.clear_at_least:
                    break

        return

    def _build_cleared_tool_input_message(
        self,
        message: AIMessage,
        tool_call_id: str,
    ) -> AIMessage:
        updated_tool_calls = []
        cleared_any = False
        for tool_call in message.tool_calls:
            updated_call = dict(tool_call)
            if updated_call.get("id") == tool_call_id:
                updated_call["args"] = {}
                cleared_any = True
            updated_tool_calls.append(updated_call)

        metadata = dict(getattr(message, "response_metadata", {}))
        context_entry = dict(metadata.get("context_editing", {}))
        if cleared_any:
            cleared_ids = set(context_entry.get("cleared_tool_inputs", []))
            cleared_ids.add(tool_call_id)
            context_entry["cleared_tool_inputs"] = sorted(cleared_ids)
            metadata["context_editing"] = context_entry

        return message.model_copy(
            update={
                "tool_calls": updated_tool_calls,
                "response_metadata": metadata,
            }
        )


class ContextEditingMiddleware(AgentMiddleware):
    """컨텍스트 크기를 관리하기 위해 자동으로 도구 결과를 정리하는 미들웨어.

    총 입력 토큰 수가 구성된 임계값을 초과하면 미들웨어가 일련의 편집을
    적용합니다. 현재 `ClearToolUsesEdit` 전략이 지원되며, Anthropic의
    `clear_tool_uses_20250919` 동작과 일치합니다.
    """

    edits: list[ContextEdit]
    token_count_method: Literal["approximate", "model"]

    def __init__(
        self,
        *,
        edits: Iterable[ContextEdit] | None = None,
        token_count_method: Literal["approximate", "model"] = "approximate",  # noqa: S107
    ) -> None:
        """컨텍스트 편집 미들웨어 인스턴스를 초기화합니다.

        Args:
            edits: 적용할 편집 전략 시퀀스. 기본값은 Anthropic 기본값을
                반영하는 단일 `ClearToolUsesEdit`입니다.
            token_count_method: 근사 토큰 카운팅(더 빠르지만 덜 정확함)을 사용할지
                아니면 채팅 모델에 의해 구현된 정확한 카운팅(잠재적으로 더 느리지만
                더 정확함)을 사용할지 여부.
        """
        super().__init__()
        self.edits = list(edits or (ClearToolUsesEdit(),))
        self.token_count_method = token_count_method

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """핸들러를 통해 모델을 호출하기 전에 컨텍스트 편집을 적용합니다.

        Args:
            request: 모델 요청 객체.
            handler: 실제 모델 호출을 수행하는 핸들러 함수.

        Returns:
            핸들러의 모델 호출 결과.
        """
        if not request.messages:
            return handler(request)

        if self.token_count_method == "approximate":  # noqa: S105

            def count_tokens(messages: Sequence[BaseMessage]) -> int:
                return count_tokens_approximately(messages)
        else:
            system_msg = (
                [SystemMessage(content=request.system_prompt)] if request.system_prompt else []
            )

            def count_tokens(messages: Sequence[BaseMessage]) -> int:
                return request.model.get_num_tokens_from_messages(
                    system_msg + list(messages), request.tools
                )

        for edit in self.edits:
            edit.apply(request.messages, count_tokens=count_tokens)

        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """핸들러를 통해 모델을 호출하기 전에 컨텍스트 편집을 적용합니다 (비동기 버전).

        Args:
            request: 모델 요청 객체.
            handler: 실제 모델 호출을 수행하는 비동기 핸들러 함수.

        Returns:
            핸들러의 모델 호출 결과.
        """
        if not request.messages:
            return await handler(request)

        if self.token_count_method == "approximate":  # noqa: S105

            def count_tokens(messages: Sequence[BaseMessage]) -> int:
                return count_tokens_approximately(messages)
        else:
            system_msg = (
                [SystemMessage(content=request.system_prompt)] if request.system_prompt else []
            )

            def count_tokens(messages: Sequence[BaseMessage]) -> int:
                return request.model.get_num_tokens_from_messages(
                    system_msg + list(messages), request.tools
                )

        for edit in self.edits:
            edit.apply(request.messages, count_tokens=count_tokens)

        return await handler(request)


__all__ = [
    "ClearToolUsesEdit",
    "ContextEditingMiddleware",
]
