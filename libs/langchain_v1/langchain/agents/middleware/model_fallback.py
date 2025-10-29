"""에이전트를 위한 모델 대체 미들웨어."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelCallResult,
    ModelRequest,
    ModelResponse,
)
from langchain.chat_models import init_chat_model

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain_core.language_models.chat_models import BaseChatModel


class ModelFallbackMiddleware(AgentMiddleware):
    """오류 발생 시 대체 모델로 자동 대체합니다.

    성공하거나 모든 모델이 소진될 때까지 대체 모델로 실패한 모델 호출을
    순서대로 재시도합니다. 기본 모델은 create_agent()에서 지정됩니다.

    Example:
        ```python
        from langchain.agents.middleware.model_fallback import ModelFallbackMiddleware
        from langchain.agents import create_agent

        fallback = ModelFallbackMiddleware(
            "openai:gpt-4o-mini",  # 오류 시 먼저 시도
            "anthropic:claude-3-5-sonnet-20241022",  # 그 다음 이것
        )

        agent = create_agent(
            model="openai:gpt-4o",  # 기본 모델
            middleware=[fallback],
        )

        # 기본 실패 시: gpt-4o-mini 시도, 그 다음 claude-3-5-sonnet
        result = await agent.invoke({"messages": [HumanMessage("Hello")]})
        ```
    """

    def __init__(
        self,
        first_model: str | BaseChatModel,
        *additional_models: str | BaseChatModel,
    ) -> None:
        """모델 대체 미들웨어를 초기화합니다.

        Args:
            first_model: 첫 번째 대체 모델 (문자열 이름 또는 인스턴스).
            *additional_models: 순서대로 추가 대체 모델.
        """
        super().__init__()

        # 모든 대체 모델을 초기화합니다
        all_models = (first_model, *additional_models)
        self.models: list[BaseChatModel] = []
        for model in all_models:
            if isinstance(model, str):
                self.models.append(init_chat_model(model))
            else:
                self.models.append(model)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """오류 발생 시 대체 모델을 순서대로 시도합니다.

        Args:
            request: 초기 모델 요청.
            handler: 모델을 실행하는 콜백.

        Returns:
            성공한 모델 호출의 AIMessage.

        Raises:
            Exception: 모든 모델이 실패하면 마지막 예외를 다시 발생시킵니다.
        """
        # 먼저 기본 모델을 시도합니다
        last_exception: Exception
        try:
            return handler(request)
        except Exception as e:  # noqa: BLE001
            last_exception = e

        # 대체 모델들을 시도합니다
        for fallback_model in self.models:
            request.model = fallback_model
            try:
                return handler(request)
            except Exception as e:  # noqa: BLE001
                last_exception = e
                continue

        raise last_exception

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """오류 발생 시 대체 모델을 순서대로 시도합니다 (비동기 버전).

        Args:
            request: 초기 모델 요청.
            handler: 모델을 실행하는 비동기 콜백.

        Returns:
            성공한 모델 호출의 AIMessage.

        Raises:
            Exception: 모든 모델이 실패하면 마지막 예외를 다시 발생시킵니다.
        """
        # 먼저 기본 모델을 시도합니다
        last_exception: Exception
        try:
            return await handler(request)
        except Exception as e:  # noqa: BLE001
            last_exception = e

        # 대체 모델들을 시도합니다
        for fallback_model in self.models:
            request.model = fallback_model
            try:
                return await handler(request)
            except Exception as e:  # noqa: BLE001
                last_exception = e
                continue

        raise last_exception
