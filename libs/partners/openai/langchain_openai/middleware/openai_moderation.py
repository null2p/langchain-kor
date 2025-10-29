"""OpenAI의 검열 엔드포인트를 통합하는 에이전트 미들웨어."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from langchain.agents.middleware.types import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from openai import AsyncOpenAI, OpenAI
from openai.types import Moderation, ModerationModel

if TYPE_CHECKING:  # pragma: no cover
    from langgraph.runtime import Runtime

ViolationStage = Literal["input", "output", "tool"]

DEFAULT_VIOLATION_TEMPLATE = (
    "I'm sorry, but I can't comply with that request. It was flagged for {categories}."
)


class OpenAIModerationError(RuntimeError):
    """OpenAI가 콘텐츠를 플래그하고 `exit_behavior`가 ``"error"``로 설정된 경우 발생합니다."""

    def __init__(
        self,
        *,
        content: str,
        stage: ViolationStage,
        result: Moderation,
        message: str,
    ) -> None:
        """위반 세부 정보로 오류를 초기화합니다.

        Args:
            content: 플래그된 콘텐츠.
            stage: 위반이 발생한 단계.
            result: OpenAI의 검열 결과.
            message: 오류 메시지.
        """
        super().__init__(message)
        self.content = content
        self.stage = stage
        self.result = result


class OpenAIModerationMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """OpenAI의 검열 엔드포인트를 사용하여 에이전트 트래픽을 검열합니다."""

    def __init__(
        self,
        *,
        model: ModerationModel = "omni-moderation-latest",
        check_input: bool = True,
        check_output: bool = True,
        check_tool_results: bool = False,
        exit_behavior: Literal["error", "end", "replace"] = "end",
        violation_message: str | None = None,
        client: OpenAI | None = None,
        async_client: AsyncOpenAI | None = None,
    ) -> None:
        """미들웨어 인스턴스를 생성합니다.

        Args:
            model: 사용할 OpenAI 검열 모델.
            check_input: 사용자 입력 메시지를 확인할지 여부.
            check_output: 모델 출력 메시지를 확인할지 여부.
            check_tool_results: 도구 결과 메시지를 확인할지 여부.
            exit_behavior: 위반을 처리하는 방법 (`'error'`, `'end'` 또는 `'replace'`).
            violation_message: 위반 메시지에 대한 사용자 정의 템플릿.
            client: 재사용할 사전 구성된 OpenAI 클라이언트 (선택 사항).
                제공되지 않으면 새 클라이언트가 생성됩니다.
            async_client: 재사용할 사전 구성된 AsyncOpenAI 클라이언트 (선택 사항).
                제공되지 않으면 새 비동기 클라이언트가 생성됩니다.
        """
        super().__init__()
        self.model = model
        self.check_input = check_input
        self.check_output = check_output
        self.check_tool_results = check_tool_results
        self.exit_behavior = exit_behavior
        self.violation_message = violation_message

        self._client = client
        self._async_client = async_client

    @hook_config(can_jump_to=["end"])
    def before_model(
        self, state: AgentState[Any], runtime: Runtime[Any]
    ) -> dict[str, Any] | None:  # type: ignore[override]
        """모델이 호출되기 전에 사용자 입력과 도구 결과를 검열합니다.

        Args:
            state: 메시지를 포함하는 현재 에이전트 상태.
            runtime: 에이전트 런타임 컨텍스트.

        Returns:
            검열된 메시지가 포함된 업데이트된 상태, 변경 사항이 없으면 `None`.
        """
        if not self.check_input and not self.check_tool_results:
            return None

        messages = list(state.get("messages", []))
        if not messages:
            return None

        return self._moderate_inputs(messages)

    @hook_config(can_jump_to=["end"])
    def after_model(
        self, state: AgentState[Any], runtime: Runtime[Any]
    ) -> dict[str, Any] | None:  # type: ignore[override]
        """모델이 호출된 후 모델 출력을 검열합니다.

        Args:
            state: 메시지를 포함하는 현재 에이전트 상태.
            runtime: 에이전트 런타임 컨텍스트.

        Returns:
            검열된 메시지가 포함된 업데이트된 상태, 변경 사항이 없으면 `None`.
        """
        if not self.check_output:
            return None

        messages = list(state.get("messages", []))
        if not messages:
            return None

        return self._moderate_output(messages)

    @hook_config(can_jump_to=["end"])
    async def abefore_model(
        self, state: AgentState[Any], runtime: Runtime[Any]
    ) -> dict[str, Any] | None:  # type: ignore[override]
        """before_model의 비동기 버전.

        Args:
            state: 메시지를 포함하는 현재 에이전트 상태.
            runtime: 에이전트 런타임 컨텍스트.

        Returns:
            검열된 메시지가 포함된 업데이트된 상태, 변경 사항이 없으면 `None`.
        """
        if not self.check_input and not self.check_tool_results:
            return None

        messages = list(state.get("messages", []))
        if not messages:
            return None

        return await self._amoderate_inputs(messages)

    @hook_config(can_jump_to=["end"])
    async def aafter_model(
        self, state: AgentState[Any], runtime: Runtime[Any]
    ) -> dict[str, Any] | None:  # type: ignore[override]
        """after_model의 비동기 버전.

        Args:
            state: 메시지를 포함하는 현재 에이전트 상태.
            runtime: 에이전트 런타임 컨텍스트.

        Returns:
            검열된 메시지가 포함된 업데이트된 상태, 변경 사항이 없으면 `None`.
        """
        if not self.check_output:
            return None

        messages = list(state.get("messages", []))
        if not messages:
            return None

        return await self._amoderate_output(messages)

    def _moderate_inputs(
        self, messages: Sequence[BaseMessage]
    ) -> dict[str, Any] | None:
        working = list(messages)
        modified = False

        if self.check_tool_results:
            action = self._moderate_tool_messages(working)
            if action:
                if "jump_to" in action:
                    return action
                working = cast("list[BaseMessage]", action["messages"])
                modified = True

        if self.check_input:
            action = self._moderate_user_message(working)
            if action:
                if "jump_to" in action:
                    return action
                working = cast("list[BaseMessage]", action["messages"])
                modified = True

        if modified:
            return {"messages": working}

        return None

    async def _amoderate_inputs(
        self, messages: Sequence[BaseMessage]
    ) -> dict[str, Any] | None:
        working = list(messages)
        modified = False

        if self.check_tool_results:
            action = await self._amoderate_tool_messages(working)
            if action:
                if "jump_to" in action:
                    return action
                working = cast("list[BaseMessage]", action["messages"])
                modified = True

        if self.check_input:
            action = await self._amoderate_user_message(working)
            if action:
                if "jump_to" in action:
                    return action
                working = cast("list[BaseMessage]", action["messages"])
                modified = True

        if modified:
            return {"messages": working}

        return None

    def _moderate_output(
        self, messages: Sequence[BaseMessage]
    ) -> dict[str, Any] | None:
        last_ai_idx = self._find_last_index(messages, AIMessage)
        if last_ai_idx is None:
            return None

        ai_message = messages[last_ai_idx]
        text = self._extract_text(ai_message)
        if not text:
            return None

        result = self._moderate(text)
        if not result.flagged:
            return None

        return self._apply_violation(
            messages, index=last_ai_idx, stage="output", content=text, result=result
        )

    async def _amoderate_output(
        self, messages: Sequence[BaseMessage]
    ) -> dict[str, Any] | None:
        last_ai_idx = self._find_last_index(messages, AIMessage)
        if last_ai_idx is None:
            return None

        ai_message = messages[last_ai_idx]
        text = self._extract_text(ai_message)
        if not text:
            return None

        result = await self._amoderate(text)
        if not result.flagged:
            return None

        return self._apply_violation(
            messages, index=last_ai_idx, stage="output", content=text, result=result
        )

    def _moderate_tool_messages(
        self, messages: Sequence[BaseMessage]
    ) -> dict[str, Any] | None:
        last_ai_idx = self._find_last_index(messages, AIMessage)
        if last_ai_idx is None:
            return None

        working = list(messages)
        modified = False

        for idx in range(last_ai_idx + 1, len(working)):
            msg = working[idx]
            if not isinstance(msg, ToolMessage):
                continue

            text = self._extract_text(msg)
            if not text:
                continue

            result = self._moderate(text)
            if not result.flagged:
                continue

            action = self._apply_violation(
                working, index=idx, stage="tool", content=text, result=result
            )
            if action:
                if "jump_to" in action:
                    return action
                working = cast("list[BaseMessage]", action["messages"])
                modified = True

        if modified:
            return {"messages": working}

        return None

    async def _amoderate_tool_messages(
        self, messages: Sequence[BaseMessage]
    ) -> dict[str, Any] | None:
        last_ai_idx = self._find_last_index(messages, AIMessage)
        if last_ai_idx is None:
            return None

        working = list(messages)
        modified = False

        for idx in range(last_ai_idx + 1, len(working)):
            msg = working[idx]
            if not isinstance(msg, ToolMessage):
                continue

            text = self._extract_text(msg)
            if not text:
                continue

            result = await self._amoderate(text)
            if not result.flagged:
                continue

            action = self._apply_violation(
                working, index=idx, stage="tool", content=text, result=result
            )
            if action:
                if "jump_to" in action:
                    return action
                working = cast("list[BaseMessage]", action["messages"])
                modified = True

        if modified:
            return {"messages": working}

        return None

    def _moderate_user_message(
        self, messages: Sequence[BaseMessage]
    ) -> dict[str, Any] | None:
        idx = self._find_last_index(messages, HumanMessage)
        if idx is None:
            return None

        message = messages[idx]
        text = self._extract_text(message)
        if not text:
            return None

        result = self._moderate(text)
        if not result.flagged:
            return None

        return self._apply_violation(
            messages, index=idx, stage="input", content=text, result=result
        )

    async def _amoderate_user_message(
        self, messages: Sequence[BaseMessage]
    ) -> dict[str, Any] | None:
        idx = self._find_last_index(messages, HumanMessage)
        if idx is None:
            return None

        message = messages[idx]
        text = self._extract_text(message)
        if not text:
            return None

        result = await self._amoderate(text)
        if not result.flagged:
            return None

        return self._apply_violation(
            messages, index=idx, stage="input", content=text, result=result
        )

    def _apply_violation(
        self,
        messages: Sequence[BaseMessage],
        *,
        index: int | None,
        stage: ViolationStage,
        content: str,
        result: Moderation,
    ) -> dict[str, Any] | None:
        violation_text = self._format_violation_message(content, result)

        if self.exit_behavior == "error":
            raise OpenAIModerationError(
                content=content,
                stage=stage,
                result=result,
                message=violation_text,
            )

        if self.exit_behavior == "end":
            return {"jump_to": "end", "messages": [AIMessage(content=violation_text)]}

        if index is None:
            return None

        new_messages = list(messages)
        original = new_messages[index]
        new_messages[index] = cast(
            BaseMessage, original.model_copy(update={"content": violation_text})
        )
        return {"messages": new_messages}

    def _moderate(self, text: str) -> Moderation:
        if self._client is None:
            self._client = self._build_client()
        response = self._client.moderations.create(model=self.model, input=text)
        return response.results[0]

    async def _amoderate(self, text: str) -> Moderation:
        if self._async_client is None:
            self._async_client = self._build_async_client()
        response = await self._async_client.moderations.create(
            model=self.model, input=text
        )
        return response.results[0]

    def _build_client(self) -> OpenAI:
        self._client = OpenAI()
        return self._client

    def _build_async_client(self) -> AsyncOpenAI:
        self._async_client = AsyncOpenAI()
        return self._async_client

    def _format_violation_message(self, content: str, result: Moderation) -> str:
        # 카테고리를 dict로 변환하고 플래그된 항목을 필터링합니다
        categories_dict = result.categories.model_dump()
        categories = [
            name.replace("_", " ")
            for name, flagged in categories_dict.items()
            if flagged
        ]
        category_label = (
            ", ".join(categories) if categories else "OpenAI's safety policies"
        )
        template = self.violation_message or DEFAULT_VIOLATION_TEMPLATE
        scores_json = json.dumps(result.category_scores.model_dump(), sort_keys=True)
        try:
            message = template.format(
                categories=category_label,
                category_scores=scores_json,
                original_content=content,
            )
        except KeyError:
            message = template
        return message

    def _find_last_index(
        self, messages: Sequence[BaseMessage], message_type: type[BaseMessage]
    ) -> int | None:
        for idx in range(len(messages) - 1, -1, -1):
            if isinstance(messages[idx], message_type):
                return idx
        return None

    def _extract_text(self, message: BaseMessage) -> str | None:
        if message.content is None:
            return None
        text_accessor = getattr(message, "text", None)
        if text_accessor is None:
            return str(message.content)
        text = str(text_accessor)
        return text if text else None


__all__ = [
    "OpenAIModerationError",
    "OpenAIModerationMiddleware",
]
