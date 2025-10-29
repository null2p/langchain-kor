"""Anthropic 프롬프트 캐싱 미들웨어.

필요사항:
    - langchain: 에이전트 미들웨어 프레임워크용
    - langchain-anthropic: ChatAnthropic 모델용 (이미 의존성)
"""

from collections.abc import Awaitable, Callable
from typing import Literal
from warnings import warn

from langchain_anthropic.chat_models import ChatAnthropic

try:
    from langchain.agents.middleware.types import (
        AgentMiddleware,
        ModelCallResult,
        ModelRequest,
        ModelResponse,
    )
except ImportError as e:
    msg = (
        "AnthropicPromptCachingMiddleware requires 'langchain' to be installed. "
        "This middleware is designed for use with LangChain agents. "
        "Install it with: pip install langchain"
    )
    raise ImportError(msg) from e


class AnthropicPromptCachingMiddleware(AgentMiddleware):
    """프롬프트 캐싱 미들웨어.

    Anthropic 모델을 위한 대화 접두사를 캐싱하여 API 사용을 최적화합니다.

    'langchain'와 'langchain-anthropic' 패키지가 모두 설치되어 있어야 합니다.

    Anthropic 프롬프트 캐싱에 대한 자세한 내용은
    [여기](https://docs.claude.com/en/docs/build-with-claude/prompt-caching)를 참조하세요.
    """

    def __init__(
        self,
        type: Literal["ephemeral"] = "ephemeral",  # noqa: A002
        ttl: Literal["5m", "1h"] = "5m",
        min_messages_to_cache: int = 0,
        unsupported_model_behavior: Literal["ignore", "warn", "raise"] = "warn",
    ) -> None:
        """캐시 제어 설정으로 미들웨어를 초기화합니다.

        Args:
            type: 사용할 캐시 유형, "ephemeral"만 지원됩니다.
            ttl: 캐시의 수명 시간, "5m"과 "1h"만
                지원됩니다.
            min_messages_to_cache: 캐시가 사용될 때까지의
                최소 메시지 수, 기본값은 0입니다.
            unsupported_model_behavior: 지원되지 않는 모델이
                사용될 때 취할 동작. "ignore"는 지원되지 않는
                모델을 무시하고 캐싱 없이 계속합니다. "warn"은 사용자에게
                경고하고 캐싱 없이 계속합니다. "raise"는 오류를 발생시키고
                에이전트를 중지합니다.
        """
        self.type = type
        self.ttl = ttl
        self.min_messages_to_cache = min_messages_to_cache
        self.unsupported_model_behavior = unsupported_model_behavior

    def _should_apply_caching(self, request: ModelRequest) -> bool:
        """요청에 캐싱을 적용해야 하는지 확인합니다.

        Args:
            request: 확인할 모델 요청.

        Returns:
            캐싱을 적용해야 하면 `True`, 그렇지 않으면 `False`.

        Raises:
            `ValueError`: 모델이 지원되지 않고 동작이 "raise"로 설정된 경우.
        """
        if not isinstance(request.model, ChatAnthropic):
            msg = (
                "AnthropicPromptCachingMiddleware caching middleware only supports "
                f"Anthropic models, not instances of {type(request.model)}"
            )
            if self.unsupported_model_behavior == "raise":
                raise ValueError(msg)
            if self.unsupported_model_behavior == "warn":
                warn(msg, stacklevel=3)
            return False

        messages_count = (
            len(request.messages) + 1
            if request.system_prompt
            else len(request.messages)
        )
        return messages_count >= self.min_messages_to_cache

    def _apply_cache_control(self, request: ModelRequest) -> None:
        """요청에 캐시 제어 설정을 적용합니다.

        Args:
            request: 수정할 모델 요청.
        """
        request.model_settings["cache_control"] = {"type": self.type, "ttl": self.ttl}

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """캐시 제어 블록을 추가하기 위해 모델 요청을 수정합니다.

        Args:
            request: 수정할 수 있는 모델 요청.
            handler: 모델 요청을 실행할 핸들러.

        Returns:
            핸들러의 모델 응답.
        """
        if not self._should_apply_caching(request):
            return handler(request)

        self._apply_cache_control(request)
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """캐시 제어 블록을 추가하기 위해 모델 요청을 수정합니다 (비동기 버전).

        Args:
            request: 수정할 수 있는 모델 요청.
            handler: 모델 요청을 실행할 비동기 핸들러.

        Returns:
            핸들러의 모델 응답.
        """
        if not self._should_apply_caching(request):
            return await handler(request)

        self._apply_cache_control(request)
        return await handler(request)
