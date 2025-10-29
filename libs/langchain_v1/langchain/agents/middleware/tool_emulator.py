"""테스트를 위한 도구 에뮬레이터 미들웨어."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage

from langchain.agents.middleware.types import AgentMiddleware
from langchain.chat_models.base import init_chat_model

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langgraph.types import Command

    from langchain.tools import BaseTool
    from langchain.tools.tool_node import ToolCallRequest


class LLMToolEmulator(AgentMiddleware):
    """실제로 실행하는 대신 LLM을 사용하여 지정된 도구를 에뮬레이트하는 미들웨어.

    이 미들웨어는 테스트 목적으로 도구의 선택적 에뮬레이션을 허용합니다.
    기본적으로 (tools=None일 때) 모든 도구가 에뮬레이트됩니다. 도구 이름 목록이나
    BaseTool 인스턴스를 전달하여 에뮬레이트할 도구를 지정할 수 있습니다.

    Examples:
        모든 도구 에뮬레이트 (기본 동작):
        ```python
        from langchain.agents.middleware import LLMToolEmulator

        middleware = LLMToolEmulator()

        agent = create_agent(
            model="openai:gpt-4o",
            tools=[get_weather, get_user_location, calculator],
            middleware=[middleware],
        )
        ```

        이름으로 특정 도구 에뮬레이트:
        ```python
        middleware = LLMToolEmulator(tools=["get_weather", "get_user_location"])
        ```

        에뮬레이션에 사용자 정의 모델 사용:
        ```python
        middleware = LLMToolEmulator(
            tools=["get_weather"], model="anthropic:claude-3-5-sonnet-latest"
        )
        ```

        도구 인스턴스를 전달하여 특정 도구 에뮬레이트:
        ```python
        middleware = LLMToolEmulator(tools=[get_weather, get_user_location])
        ```
    """

    def __init__(
        self,
        *,
        tools: list[str | BaseTool] | None = None,
        model: str | BaseChatModel | None = None,
    ) -> None:
        """도구 에뮬레이터를 초기화합니다.

        Args:
            tools: 에뮬레이트할 도구 이름 (str) 또는 BaseTool 인스턴스의 목록.
                None (기본값)이면 모든 도구가 에뮬레이트됩니다.
                빈 리스트면 어떤 도구도 에뮬레이트되지 않습니다.
            model: 에뮬레이션에 사용할 모델.
                기본값은 "anthropic:claude-3-5-sonnet-latest"입니다.
                모델 식별자 문자열 또는 BaseChatModel 인스턴스일 수 있습니다.
        """
        super().__init__()

        # tools에서 도구 이름 추출
        # None은 모든 도구 에뮬레이트를 의미함
        self.emulate_all = tools is None
        self.tools_to_emulate: set[str] = set()

        if not self.emulate_all and tools is not None:
            for tool in tools:
                if isinstance(tool, str):
                    self.tools_to_emulate.add(tool)
                else:
                    # .name 속성을 가진 BaseTool로 가정
                    self.tools_to_emulate.add(tool.name)

        # 에뮬레이터 모델 초기화
        if model is None:
            self.model = init_chat_model("anthropic:claude-3-5-sonnet-latest", temperature=1)
        elif isinstance(model, BaseChatModel):
            self.model = model
        else:
            self.model = init_chat_model(model, temperature=1)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """도구가 에뮬레이트되어야 하는 경우 LLM을 사용하여 도구 실행을 에뮬레이트합니다.

        Args:
            request: 잠재적으로 에뮬레이트할 도구 호출 요청.
            handler: 도구를 실행할 콜백 (여러 번 호출될 수 있음).

        Returns:
            도구가 에뮬레이트되어야 하는 경우 에뮬레이트된 응답이 포함된 ToolMessage,
            그렇지 않으면 정상 실행을 위해 handler를 호출합니다.
        """
        tool_name = request.tool_call["name"]

        # 이 도구가 에뮬레이트되어야 하는지 확인
        should_emulate = self.emulate_all or tool_name in self.tools_to_emulate

        if not should_emulate:
            # handler를 호출하여 정상적으로 실행되도록 함
            return handler(request)

        # 에뮬레이션을 위한 도구 정보 추출
        tool_args = request.tool_call["args"]
        tool_description = request.tool.description if request.tool else "설명이 제공되지 않음"

        # 에뮬레이터 LLM을 위한 프롬프트 구축
        prompt = (
            f"테스트 목적으로 도구 호출을 에뮬레이트하고 있습니다.\n\n"
            f"도구: {tool_name}\n"
            f"설명: {tool_description}\n"
            f"인자: {tool_args}\n\n"
            f"이러한 인자가 주어졌을 때 이 도구가 반환할 현실적인 응답을 생성하세요.\n"
            f"설명이나 서문 없이 도구의 출력만 반환하세요. "
            f"응답에 변화를 도입하세요."
        )

        # LLM에서 에뮬레이트된 응답 가져오기
        response = self.model.invoke([HumanMessage(prompt)])

        # 단락: 실제 도구를 실행하지 않고 에뮬레이트된 결과 반환
        return ToolMessage(
            content=response.content,
            tool_call_id=request.tool_call["id"],
            name=tool_name,
        )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """wrap_tool_call의 비동기 버전.

        도구가 에뮬레이트되어야 하는 경우 LLM을 사용하여 도구 실행을 에뮬레이트합니다.

        Args:
            request: 잠재적으로 에뮬레이트할 도구 호출 요청.
            handler: 도구를 실행할 비동기 콜백 (여러 번 호출될 수 있음).

        Returns:
            도구가 에뮬레이트되어야 하는 경우 에뮬레이트된 응답이 포함된 ToolMessage,
            그렇지 않으면 정상 실행을 위해 handler를 호출합니다.
        """
        tool_name = request.tool_call["name"]

        # 이 도구가 에뮬레이트되어야 하는지 확인
        should_emulate = self.emulate_all or tool_name in self.tools_to_emulate

        if not should_emulate:
            # handler를 호출하여 정상적으로 실행되도록 함
            return await handler(request)

        # 에뮬레이션을 위한 도구 정보 추출
        tool_args = request.tool_call["args"]
        tool_description = request.tool.description if request.tool else "설명이 제공되지 않음"

        # 에뮬레이터 LLM을 위한 프롬프트 구축
        prompt = (
            f"테스트 목적으로 도구 호출을 에뮬레이트하고 있습니다.\n\n"
            f"도구: {tool_name}\n"
            f"설명: {tool_description}\n"
            f"인자: {tool_args}\n\n"
            f"이러한 인자가 주어졌을 때 이 도구가 반환할 현실적인 응답을 생성하세요.\n"
            f"설명이나 서문 없이 도구의 출력만 반환하세요. "
            f"응답에 변화를 도입하세요."
        )

        # LLM에서 에뮬레이트된 응답 가져오기 (비동기 invoke 사용)
        response = await self.model.ainvoke([HumanMessage(prompt)])

        # 단락: 실제 도구를 실행하지 않고 에뮬레이트된 결과 반환
        return ToolMessage(
            content=response.content,
            tool_call_id=request.tool_call["id"],
            name=tool_name,
        )
