"""요약 미들웨어."""

import uuid
from collections.abc import Callable, Iterable
from typing import Any, cast

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    MessageLikeRepresentation,
    RemoveMessage,
    ToolMessage,
)
from langchain_core.messages.human import HumanMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langgraph.graph.message import (
    REMOVE_ALL_MESSAGES,
)
from langgraph.runtime import Runtime

from langchain.agents.middleware.types import AgentMiddleware, AgentState
from langchain.chat_models import BaseChatModel, init_chat_model

TokenCounter = Callable[[Iterable[MessageLikeRepresentation]], int]

DEFAULT_SUMMARY_PROMPT = """<role>
컨텍스트 추출 어시스턴트
</role>

<primary_objective>
이 작업의 유일한 목표는 아래 대화 기록에서 가장 높은 품질/가장 관련성 높은 컨텍스트를 추출하는 것입니다.
</primary_objective>

<objective_information>
허용할 수 있는 총 입력 토큰 수에 거의 도달했으므로, 대화 기록에서 가장 높은 품질/가장 관련성 높은 정보를 추출해야 합니다.
이 컨텍스트는 아래에 제시된 대화 기록을 덮어씁니다. 따라서 추출하는 컨텍스트가 전체 목표에 가장 중요한 정보만 포함하도록 해야 합니다.
</objective_information>

<instructions>
아래의 대화 기록은 이 단계에서 추출한 컨텍스트로 대체됩니다. 따라서 대화 기록에서 가장 중요한 모든 컨텍스트를 추출하고 기록하기 위해 최선을 다해야 합니다.
이미 완료한 작업을 반복하지 않도록 해야 하므로, 대화 기록에서 추출하는 컨텍스트는 전체 목표에 가장 중요한 정보에 초점을 맞춰야 합니다.
</instructions>

사용자가 추출할 전체 메시지 기록을 메시지로 보낼 것이며, 이를 대체할 것입니다. 모든 내용을 주의 깊게 읽고, 저장해야 할 전체 목표에 가장 중요한 정보가 무엇인지 깊이 생각하세요:

이 모든 것을 염두에 두고, 전체 대화 기록을 주의 깊게 읽고, 대화 기록의 공간을 확보할 수 있도록 가장 중요하고 관련성 높은 컨텍스트를 추출하여 대체하세요.
추출된 컨텍스트만 응답하세요. 추출된 컨텍스트 전후에 추가 정보나 텍스트를 포함하지 마세요.

<messages>
요약할 메시지:
{messages}
</messages>"""  # noqa: E501

SUMMARY_PREFIX = "## 이전 대화 요약:"

_DEFAULT_MESSAGES_TO_KEEP = 20
_DEFAULT_TRIM_TOKEN_LIMIT = 4000
_DEFAULT_FALLBACK_MESSAGE_COUNT = 15
_SEARCH_RANGE_FOR_TOOL_PAIRS = 5


class SummarizationMiddleware(AgentMiddleware):
    """토큰 제한에 도달하면 대화 기록을 요약하는 미들웨어.

    이 미들웨어는 메시지 토큰 수를 모니터링하고 임계값에 도달하면 자동으로
    오래된 메시지를 요약하며, 최근 메시지를 보존하고 AI/도구 메시지 쌍이
    함께 유지되도록 하여 컨텍스트 연속성을 유지합니다.
    """

    def __init__(
        self,
        model: str | BaseChatModel,
        max_tokens_before_summary: int | None = None,
        messages_to_keep: int = _DEFAULT_MESSAGES_TO_KEEP,
        token_counter: TokenCounter = count_tokens_approximately,
        summary_prompt: str = DEFAULT_SUMMARY_PROMPT,
        summary_prefix: str = SUMMARY_PREFIX,
    ) -> None:
        """요약 미들웨어를 초기화합니다.

        Args:
            model: 요약을 생성하는 데 사용할 언어 모델.
            max_tokens_before_summary: 요약을 트리거하는 토큰 임계값.
                `None`이면 요약이 비활성화됩니다.
            messages_to_keep: 요약 후 보존할 최근 메시지 수.
            token_counter: 메시지에서 토큰을 카운트하는 함수.
            summary_prompt: 요약을 생성하기 위한 프롬프트 템플릿.
            summary_prefix: 요약을 포함할 때 시스템 메시지에 추가되는 접두사.
        """
        super().__init__()

        if isinstance(model, str):
            model = init_chat_model(model)

        self.model = model
        self.max_tokens_before_summary = max_tokens_before_summary
        self.messages_to_keep = messages_to_keep
        self.token_counter = token_counter
        self.summary_prompt = summary_prompt
        self.summary_prefix = summary_prefix

    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:  # noqa: ARG002
        """모델 호출 전에 메시지를 처리하고, 필요한 경우 요약을 트리거합니다."""
        messages = state["messages"]
        self._ensure_message_ids(messages)

        total_tokens = self.token_counter(messages)
        if (
            self.max_tokens_before_summary is not None
            and total_tokens < self.max_tokens_before_summary
        ):
            return None

        cutoff_index = self._find_safe_cutoff(messages)

        if cutoff_index <= 0:
            return None

        messages_to_summarize, preserved_messages = self._partition_messages(messages, cutoff_index)

        summary = self._create_summary(messages_to_summarize)
        new_messages = self._build_new_messages(summary)

        return {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *new_messages,
                *preserved_messages,
            ]
        }

    def _build_new_messages(self, summary: str) -> list[HumanMessage]:
        return [
            HumanMessage(content=f"현재까지의 대화 요약입니다:\n\n{summary}")
        ]

    def _ensure_message_ids(self, messages: list[AnyMessage]) -> None:
        """add_messages reducer를 위해 모든 메시지에 고유 ID가 있는지 확인합니다."""
        for msg in messages:
            if msg.id is None:
                msg.id = str(uuid.uuid4())

    def _partition_messages(
        self,
        conversation_messages: list[AnyMessage],
        cutoff_index: int,
    ) -> tuple[list[AnyMessage], list[AnyMessage]]:
        """메시지를 요약할 메시지와 보존할 메시지로 분할합니다."""
        messages_to_summarize = conversation_messages[:cutoff_index]
        preserved_messages = conversation_messages[cutoff_index:]

        return messages_to_summarize, preserved_messages

    def _find_safe_cutoff(self, messages: list[AnyMessage]) -> int:
        """AI/도구 메시지 쌍을 보존하는 안전한 절단점을 찾습니다.

        관련된 AI와 도구 메시지를 분리하지 않고 메시지를 안전하게 자를 수 있는
        인덱스를 반환합니다. 안전한 절단점을 찾지 못하면 0을 반환합니다.
        """
        if len(messages) <= self.messages_to_keep:
            return 0

        target_cutoff = len(messages) - self.messages_to_keep

        for i in range(target_cutoff, -1, -1):
            if self._is_safe_cutoff_point(messages, i):
                return i

        return 0

    def _is_safe_cutoff_point(self, messages: list[AnyMessage], cutoff_index: int) -> bool:
        """인덱스에서 자르면 AI/도구 메시지 쌍을 분리하는지 확인합니다."""
        if cutoff_index >= len(messages):
            return True

        search_start = max(0, cutoff_index - _SEARCH_RANGE_FOR_TOOL_PAIRS)
        search_end = min(len(messages), cutoff_index + _SEARCH_RANGE_FOR_TOOL_PAIRS)

        for i in range(search_start, search_end):
            if not self._has_tool_calls(messages[i]):
                continue

            tool_call_ids = self._extract_tool_call_ids(cast("AIMessage", messages[i]))
            if self._cutoff_separates_tool_pair(messages, i, cutoff_index, tool_call_ids):
                return False

        return True

    def _has_tool_calls(self, message: AnyMessage) -> bool:
        """메시지가 도구 호출이 있는 AI 메시지인지 확인합니다."""
        return (
            isinstance(message, AIMessage) and hasattr(message, "tool_calls") and message.tool_calls  # type: ignore[return-value]
        )

    def _extract_tool_call_ids(self, ai_message: AIMessage) -> set[str]:
        """AI 메시지에서 도구 호출 ID를 추출합니다."""
        tool_call_ids = set()
        for tc in ai_message.tool_calls:
            call_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            if call_id is not None:
                tool_call_ids.add(call_id)
        return tool_call_ids

    def _cutoff_separates_tool_pair(
        self,
        messages: list[AnyMessage],
        ai_message_index: int,
        cutoff_index: int,
        tool_call_ids: set[str],
    ) -> bool:
        """절단점이 AI 메시지를 해당 도구 메시지와 분리하는지 확인합니다."""
        for j in range(ai_message_index + 1, len(messages)):
            message = messages[j]
            if isinstance(message, ToolMessage) and message.tool_call_id in tool_call_ids:
                ai_before_cutoff = ai_message_index < cutoff_index
                tool_before_cutoff = j < cutoff_index
                if ai_before_cutoff != tool_before_cutoff:
                    return True
        return False

    def _create_summary(self, messages_to_summarize: list[AnyMessage]) -> str:
        """주어진 메시지에 대한 요약을 생성합니다."""
        if not messages_to_summarize:
            return "이전 대화 기록이 없습니다."

        trimmed_messages = self._trim_messages_for_summary(messages_to_summarize)
        if not trimmed_messages:
            return "이전 대화가 너무 길어서 요약할 수 없습니다."

        try:
            response = self.model.invoke(self.summary_prompt.format(messages=trimmed_messages))
            return cast("str", response.content).strip()
        except Exception as e:  # noqa: BLE001
            return f"요약 생성 중 오류 발생: {e!s}"

    def _trim_messages_for_summary(self, messages: list[AnyMessage]) -> list[AnyMessage]:
        """요약 생성 제한에 맞게 메시지를 트리밍합니다."""
        try:
            return trim_messages(
                messages,
                max_tokens=_DEFAULT_TRIM_TOKEN_LIMIT,
                token_counter=self.token_counter,
                start_on="human",
                strategy="last",
                allow_partial=True,
                include_system=True,
            )
        except Exception:  # noqa: BLE001
            return messages[-_DEFAULT_FALLBACK_MESSAGE_COUNT:]
