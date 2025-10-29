"""LLM 기반 도구 선택기 미들웨어."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, Union

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.tools import BaseTool

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import Field, TypeAdapter
from typing_extensions import TypedDict

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelCallResult,
    ModelRequest,
    ModelResponse,
)
from langchain.chat_models.base import init_chat_model

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "사용자의 질문에 답하기 위해 가장 관련성 높은 도구들을 선택하는 것이 목표입니다."
)


@dataclass
class _SelectionRequest:
    """도구 선택을 위한 준비된 입력."""

    available_tools: list[BaseTool]
    system_message: str
    last_user_message: HumanMessage
    model: BaseChatModel
    valid_tool_names: list[str]


def _create_tool_selection_response(tools: list[BaseTool]) -> TypeAdapter:
    """도구 선택을 위한 구조화된 출력 스키마를 생성합니다.

    Args:
        tools: 스키마에 포함할 사용 가능한 도구들.

    Returns:
        각 도구 이름이 설명과 함께 Literal인 스키마에 대한 TypeAdapter.
    """
    if not tools:
        msg = "잘못된 사용: 도구는 비어 있지 않아야 합니다"
        raise AssertionError(msg)

    # Create a Union of Annotated Literal types for each tool name with description
    # Example: Union[Annotated[Literal["tool1"], Field(description="...")], ...] noqa: ERA001
    literals = [
        Annotated[Literal[tool.name], Field(description=tool.description)] for tool in tools
    ]
    selected_tool_type = Union[tuple(literals)]  # type: ignore[valid-type]  # noqa: UP007

    description = "사용할 도구들. 가장 관련성 높은 도구를 먼저 배치하세요."

    class ToolSelectionResponse(TypedDict):
        """관련 도구를 선택하는 데 사용합니다."""

        tools: Annotated[list[selected_tool_type], Field(description=description)]  # type: ignore[valid-type]

    return TypeAdapter(ToolSelectionResponse)


def _render_tool_list(tools: list[BaseTool]) -> str:
    """도구들을 마크다운 목록으로 포맷합니다.

    Args:
        tools: 포맷할 도구들.

    Returns:
        각 도구가 새 줄에 있는 마크다운 문자열.
    """
    return "\n".join(f"- {tool.name}: {tool.description}" for tool in tools)


class LLMToolSelectorMiddleware(AgentMiddleware):
    """메인 모델을 호출하기 전에 LLM을 사용하여 관련 도구들을 선택합니다.

    에이전트에 많은 도구가 사용 가능할 때, 이 미들웨어는 사용자의 질문에 가장 관련성 높은
    도구들만으로 필터링합니다. 이는 토큰 사용량을 줄이고 메인 모델이 올바른 도구에
    집중하도록 도와줍니다.

    Examples:
        3개의 도구로 제한:
        ```python
        from langchain.agents.middleware import LLMToolSelectorMiddleware

        middleware = LLMToolSelectorMiddleware(max_tools=3)

        agent = create_agent(
            model="openai:gpt-4o",
            tools=[tool1, tool2, tool3, tool4, tool5],
            middleware=[middleware],
        )
        ```

        선택을 위해 더 작은 모델 사용:
        ```python
        middleware = LLMToolSelectorMiddleware(model="openai:gpt-4o-mini", max_tools=2)
        ```
    """

    def __init__(
        self,
        *,
        model: str | BaseChatModel | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tools: int | None = None,
        always_include: list[str] | None = None,
    ) -> None:
        """도구 선택기를 초기화합니다.

        Args:
            model: 선택에 사용할 모델. 제공되지 않으면 에이전트의 메인 모델을 사용합니다.
                모델 식별자 문자열 또는 BaseChatModel 인스턴스가 될 수 있습니다.
            system_prompt: 선택 모델에 대한 지시사항.
            max_tools: 선택할 최대 도구 수. 모델이 더 많이 선택하면,
                처음 max_tools개만 사용됩니다. 지정하지 않으면 제한이 없습니다.
            always_include: 선택과 관계없이 항상 포함할 도구 이름들.
                이들은 max_tools 제한에 포함되지 않습니다.
        """
        super().__init__()
        self.system_prompt = system_prompt
        self.max_tools = max_tools
        self.always_include = always_include or []

        if isinstance(model, (BaseChatModel, type(None))):
            self.model: BaseChatModel | None = model
        else:
            self.model = init_chat_model(model)

    def _prepare_selection_request(self, request: ModelRequest) -> _SelectionRequest | None:
        """도구 선택을 위한 입력을 준비합니다.

        Returns:
            준비된 입력이 있는 SelectionRequest, 또는 선택이 필요하지 않으면 None.
        """
        # If no tools available, return None
        if not request.tools or len(request.tools) == 0:
            return None

        # Filter to only BaseTool instances (exclude provider-specific tool dicts)
        base_tools = [tool for tool in request.tools if not isinstance(tool, dict)]

        # Validate that always_include tools exist
        if self.always_include:
            available_tool_names = {tool.name for tool in base_tools}
            missing_tools = [
                name for name in self.always_include if name not in available_tool_names
            ]
            if missing_tools:
                msg = (
                    f"always_include의 도구들이 요청에서 찾을 수 없습니다: {missing_tools}. "
                    f"사용 가능한 도구들: {sorted(available_tool_names)}"
                )
                raise ValueError(msg)

        # Separate tools that are always included from those available for selection
        available_tools = [tool for tool in base_tools if tool.name not in self.always_include]

        # If no tools available for selection, return None
        if not available_tools:
            return None

        system_message = self.system_prompt
        # If there's a max_tools limit, append instructions to the system prompt
        if self.max_tools is not None:
            system_message += (
                f"\n중요: 도구 이름들을 관련성 순서로 나열하되, "
                f"가장 관련성 높은 것을 먼저 나열하세요. "
                f"최대 도구 수를 초과하면, "
                f"처음 {self.max_tools}개만 사용됩니다."
            )

        # Get the last user message from the conversation history
        last_user_message: HumanMessage
        for message in reversed(request.messages):
            if isinstance(message, HumanMessage):
                last_user_message = message
                break
        else:
            msg = "요청 메시지에서 사용자 메시지를 찾을 수 없습니다"
            raise AssertionError(msg)

        model = self.model or request.model
        valid_tool_names = [tool.name for tool in available_tools]

        return _SelectionRequest(
            available_tools=available_tools,
            system_message=system_message,
            last_user_message=last_user_message,
            model=model,
            valid_tool_names=valid_tool_names,
        )

    def _process_selection_response(
        self,
        response: dict,
        available_tools: list[BaseTool],
        valid_tool_names: list[str],
        request: ModelRequest,
    ) -> ModelRequest:
        """선택 응답을 처리하고 필터링된 ModelRequest를 반환합니다."""
        selected_tool_names: list[str] = []
        invalid_tool_selections = []

        for tool_name in response["tools"]:
            if tool_name not in valid_tool_names:
                invalid_tool_selections.append(tool_name)
                continue

            # Only add if not already selected and within max_tools limit
            if tool_name not in selected_tool_names and (
                self.max_tools is None or len(selected_tool_names) < self.max_tools
            ):
                selected_tool_names.append(tool_name)

        if invalid_tool_selections:
            msg = f"모델이 유효하지 않은 도구를 선택했습니다: {invalid_tool_selections}"
            raise ValueError(msg)

        # Filter tools based on selection and append always-included tools
        selected_tools: list[BaseTool] = [
            tool for tool in available_tools if tool.name in selected_tool_names
        ]
        always_included_tools: list[BaseTool] = [
            tool
            for tool in request.tools
            if not isinstance(tool, dict) and tool.name in self.always_include
        ]
        selected_tools.extend(always_included_tools)

        # Also preserve any provider-specific tool dicts from the original request
        provider_tools = [tool for tool in request.tools if isinstance(tool, dict)]

        request.tools = [*selected_tools, *provider_tools]
        return request

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """핸들러를 통해 모델을 호출하기 전에 LLM 선택을 기반으로 도구를 필터링합니다."""
        selection_request = self._prepare_selection_request(request)
        if selection_request is None:
            return handler(request)

        # Create dynamic response model with Literal enum of available tool names
        type_adapter = _create_tool_selection_response(selection_request.available_tools)
        schema = type_adapter.json_schema()
        structured_model = selection_request.model.with_structured_output(schema)

        response = structured_model.invoke(
            [
                {"role": "system", "content": selection_request.system_message},
                selection_request.last_user_message,
            ]
        )

        # Response should be a dict since we're passing a schema (not a Pydantic model class)
        if not isinstance(response, dict):
            msg = f"dict 응답을 예상했지만, {type(response)}를 받았습니다"
            raise AssertionError(msg)
        modified_request = self._process_selection_response(
            response, selection_request.available_tools, selection_request.valid_tool_names, request
        )
        return handler(modified_request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """핸들러를 통해 모델을 호출하기 전에 LLM 선택을 기반으로 도구를 필터링합니다."""
        selection_request = self._prepare_selection_request(request)
        if selection_request is None:
            return await handler(request)

        # Create dynamic response model with Literal enum of available tool names
        type_adapter = _create_tool_selection_response(selection_request.available_tools)
        schema = type_adapter.json_schema()
        structured_model = selection_request.model.with_structured_output(schema)

        response = await structured_model.ainvoke(
            [
                {"role": "system", "content": selection_request.system_message},
                selection_request.last_user_message,
            ]
        )

        # Response should be a dict since we're passing a schema (not a Pydantic model class)
        if not isinstance(response, dict):
            msg = f"dict 응답을 예상했지만, {type(response)}를 받았습니다"
            raise AssertionError(msg)
        modified_request = self._process_selection_response(
            response, selection_request.available_tools, selection_request.valid_tool_names, request
        )
        return await handler(modified_request)
