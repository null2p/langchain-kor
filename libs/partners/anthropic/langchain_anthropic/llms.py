"""Anthropic LLM 래퍼. 채팅 모델은 chat_models.py에 있습니다."""

from __future__ import annotations

import re
import warnings
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from typing import Any

import anthropic
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import BaseLanguageModel, LangSmithParams
from langchain_core.language_models.llms import LLM
from langchain_core.outputs import GenerationChunk
from langchain_core.prompt_values import PromptValue
from langchain_core.utils import get_pydantic_field_names
from langchain_core.utils.utils import _build_model_kwargs, from_env, secret_from_env
from pydantic import ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Self


class _AnthropicCommon(BaseLanguageModel):
    client: Any = None  #: :meta private:
    async_client: Any = None  #: :meta private:
    model: str = Field(default="claude-3-5-sonnet-latest", alias="model_name")
    """사용할 모델 이름."""

    max_tokens: int = Field(default=1024, alias="max_tokens_to_sample")
    """생성당 예측할 토큰 수를 나타냅니다."""

    temperature: float | None = None
    """생성의 무작위성 정도를 조정하는 음수가 아닌 부동 소수점."""

    top_k: int | None = None
    """각 단계에서 고려할 가장 가능성 높은 토큰의 수."""

    top_p: float | None = None
    """각 단계에서 고려할 토큰의 총 확률 질량."""

    streaming: bool = False
    """결과를 스트리밍할지 여부."""

    default_request_timeout: float | None = None
    """Anthropic Completion API 요청에 대한 타임아웃. 기본값은 600초."""

    max_retries: int = 2
    """Anthropic Completion API로 전송된 요청에 허용되는 재시도 횟수."""

    anthropic_api_url: str | None = Field(
        alias="base_url",
        default_factory=from_env(
            "ANTHROPIC_API_URL",
            default="https://api.anthropic.com",
        ),
    )
    """API 요청의 기본 URL. 프록시 또는 서비스 에뮬레이터를 사용하는 경우에만 지정.

    값이 전달되지 않으면 `ANTHROPIC_API_URL`에서 값을 읽으려고 시도합니다.
    설정되지 않은 경우 기본값 `https://api.anthropic.com`이 사용됩니다.
    """

    anthropic_api_key: SecretStr = Field(
        alias="api_key",
        default_factory=secret_from_env("ANTHROPIC_API_KEY", default=""),
    )
    """제공되지 않은 경우 환경 변수 `ANTHROPIC_API_KEY`에서 자동으로 읽음."""

    HUMAN_PROMPT: str | None = None
    AI_PROMPT: str | None = None
    count_tokens: Callable[[str], int] | None = None
    model_kwargs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def build_extra(cls, values: dict) -> Any:
        all_required_field_names = get_pydantic_field_names(cls)
        return _build_model_kwargs(values, all_required_field_names)

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """환경에 API 키와 Python 패키지가 존재하는지 검증."""
        self.client = anthropic.Anthropic(
            base_url=self.anthropic_api_url,
            api_key=self.anthropic_api_key.get_secret_value(),
            timeout=self.default_request_timeout,
            max_retries=self.max_retries,
        )
        self.async_client = anthropic.AsyncAnthropic(
            base_url=self.anthropic_api_url,
            api_key=self.anthropic_api_key.get_secret_value(),
            timeout=self.default_request_timeout,
            max_retries=self.max_retries,
        )
        # Keep for backward compatibility but not used in Messages API
        self.HUMAN_PROMPT = getattr(anthropic, "HUMAN_PROMPT", None)
        self.AI_PROMPT = getattr(anthropic, "AI_PROMPT", None)
        return self

    @property
    def _default_params(self) -> Mapping[str, Any]:
        """Anthropic API 호출을 위한 기본 매개변수를 가져옴."""
        d = {
            "max_tokens": self.max_tokens,
            "model": self.model,
        }
        if self.temperature is not None:
            d["temperature"] = self.temperature
        if self.top_k is not None:
            d["top_k"] = self.top_k
        if self.top_p is not None:
            d["top_p"] = self.top_p
        return {**d, **self.model_kwargs}

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        """식별 매개변수를 가져옴."""
        return {**self._default_params}

    def _get_anthropic_stop(self, stop: list[str] | None = None) -> list[str]:
        if stop is None:
            stop = []
        return stop


class AnthropicLLM(LLM, _AnthropicCommon):
    """Anthropic 대형 언어 모델.

    사용하려면 환경 변수 `ANTHROPIC_API_KEY`를 API 키로 설정하거나,
    생성자에 명명된 매개변수로 전달해야 합니다.

    Example:
        ```python
        from langchain_anthropic import AnthropicLLM

        model = AnthropicLLM()
        ```
    """

    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
    )

    @model_validator(mode="before")
    @classmethod
    def raise_warning(cls, values: dict) -> Any:
        """이 클래스가 더 이상 사용되지 않는다는 경고를 발생시킵니다."""
        warnings.warn(
            "이 Anthropic LLM은 더 이상 사용되지 않습니다. "
            "대신 `from langchain_anthropic import ChatAnthropic`을 "
            "사용하세요",
            stacklevel=2,
        )
        return values

    @property
    def _llm_type(self) -> str:
        """LLM의 타입을 반환합니다."""
        return "anthropic-llm"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """환경 변수에 대한 비밀 키 매핑을 반환합니다."""
        return {"anthropic_api_key": "ANTHROPIC_API_KEY"}

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스를 langchain으로 직렬화할 수 있는지 여부."""
        return True

    @property
    def _identifying_params(self) -> dict[str, Any]:
        """식별 매개변수를 가져옵니다."""
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "model_kwargs": self.model_kwargs,
            "streaming": self.streaming,
            "default_request_timeout": self.default_request_timeout,
            "max_retries": self.max_retries,
        }

    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        """추적을 위한 표준 매개변수를 가져옵니다."""
        params = super()._get_ls_params(stop=stop, **kwargs)
        identifying_params = self._identifying_params
        if max_tokens := kwargs.get(
            "max_tokens",
            identifying_params.get("max_tokens"),
        ):
            params["ls_max_tokens"] = max_tokens
        return params

    def _format_messages(self, prompt: str) -> list[dict[str, str]]:
        """프롬프트를 Messages API 형식으로 변환합니다."""
        messages = []

        # HUMAN_PROMPT/AI_PROMPT 마커가 있을 수 있는 레거시 프롬프트 처리
        if self.HUMAN_PROMPT and self.HUMAN_PROMPT in prompt:
            # human/assistant 턴으로 분할
            parts = prompt.split(self.HUMAN_PROMPT)

            for _, part in enumerate(parts):
                if not part.strip():
                    continue

                if self.AI_PROMPT and self.AI_PROMPT in part:
                    # human과 assistant 부분 분할
                    human_part, assistant_part = part.split(self.AI_PROMPT, 1)
                    if human_part.strip():
                        messages.append({"role": "user", "content": human_part.strip()})
                    if assistant_part.strip():
                        messages.append(
                            {"role": "assistant", "content": assistant_part.strip()}
                        )
                # human 콘텐츠만 있는 경우
                elif part.strip():
                    messages.append({"role": "user", "content": part.strip()})
        else:
            # 최신 형식 또는 일반 텍스트 처리
            # Messages API를 위한 프롬프트 정리
            content = re.sub(r"^\n*Human:\s*", "", prompt)
            content = re.sub(r"\n*Assistant:\s*.*$", "", content)
            if content.strip():
                messages.append({"role": "user", "content": content.strip()})

        # 최소 하나의 메시지가 있는지 확인
        if not messages:
            messages = [{"role": "user", "content": prompt.strip() or "Hello"}]

        return messages

    def _call(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        r"""Anthropic의 completion 엔드포인트를 호출합니다.

        Args:
            prompt: 모델에 전달할 프롬프트.
            stop: 생성 시 사용할 중지 단어의 선택적 목록.
            run_manager: LLM 실행을 위한 선택적 콜백 매니저.
            kwargs: 모델에 전달할 추가 키워드 인자.

        Returns:
            모델이 생성한 문자열.

        Example:
            ```python
            prompt = "What are the biggest risks facing humanity?"
            prompt = f"\n\nHuman: {prompt}\n\nAssistant:"
            response = model.invoke(prompt)
            ```
        """
        if self.streaming:
            completion = ""
            for chunk in self._stream(
                prompt=prompt,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            ):
                completion += chunk.text
            return completion

        stop = self._get_anthropic_stop(stop)
        params = {**self._default_params, **kwargs}

        # Messages API에서 지원하지 않는 매개변수 제거
        params = {k: v for k, v in params.items() if k != "max_tokens_to_sample"}

        response = self.client.messages.create(
            messages=self._format_messages(prompt),
            stop_sequences=stop if stop else None,
            **params,
        )
        return response.content[0].text

    def convert_prompt(self, prompt: PromptValue) -> str:
        """`PromptValue`를 문자열로 변환합니다."""
        return prompt.to_string()

    async def _acall(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Anthropic의 completion 엔드포인트를 비동기적으로 호출합니다."""
        if self.streaming:
            completion = ""
            async for chunk in self._astream(
                prompt=prompt,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            ):
                completion += chunk.text
            return completion

        stop = self._get_anthropic_stop(stop)
        params = {**self._default_params, **kwargs}

        # Messages API에서 지원하지 않는 매개변수 제거
        params = {k: v for k, v in params.items() if k != "max_tokens_to_sample"}

        response = await self.async_client.messages.create(
            messages=self._format_messages(prompt),
            stop_sequences=stop if stop else None,
            **params,
        )
        return response.content[0].text

    def _stream(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[GenerationChunk]:
        r"""Anthropic completion_stream을 호출하고 결과 생성기를 반환합니다.

        Args:
            prompt: 모델에 전달할 프롬프트.
            stop: 생성 시 사용할 중지 단어의 선택적 목록.
            run_manager: LLM 실행을 위한 선택적 콜백 매니저.
            kwargs: 모델에 전달할 추가 키워드 인자.

        Returns:
            Anthropic의 토큰 스트림을 나타내는 생성기.

        Example:
            ```python
            prompt = "Write a poem about a stream."
            prompt = f"\n\nHuman: {prompt}\n\nAssistant:"
            generator = anthropic.stream(prompt)
            for token in generator:
                yield token
            ```
        """
        stop = self._get_anthropic_stop(stop)
        params = {**self._default_params, **kwargs}

        # Messages API에서 지원하지 않는 매개변수 제거
        params = {k: v for k, v in params.items() if k != "max_tokens_to_sample"}

        with self.client.messages.stream(
            messages=self._format_messages(prompt),
            stop_sequences=stop if stop else None,
            **params,
        ) as stream:
            for event in stream:
                if event.type == "content_block_delta" and hasattr(event.delta, "text"):
                    chunk = GenerationChunk(text=event.delta.text)
                    if run_manager:
                        run_manager.on_llm_new_token(chunk.text, chunk=chunk)
                    yield chunk

    async def _astream(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[GenerationChunk]:
        r"""Anthropic completion_stream을 호출하고 결과 생성기를 반환합니다.

        Args:
            prompt: 모델에 전달할 프롬프트.
            stop: 생성 시 사용할 중지 단어의 선택적 목록.
            run_manager: LLM 실행을 위한 선택적 콜백 매니저.
            kwargs: 모델에 전달할 추가 키워드 인자.

        Returns:
            Anthropic의 토큰 스트림을 나타내는 생성기.

        Example:
            ```python
            prompt = "Write a poem about a stream."
            prompt = f"\n\nHuman: {prompt}\n\nAssistant:"
            generator = anthropic.stream(prompt)
            for token in generator:
                yield token
            ```
        """
        stop = self._get_anthropic_stop(stop)
        params = {**self._default_params, **kwargs}

        # Messages API에서 지원하지 않는 매개변수 제거
        params = {k: v for k, v in params.items() if k != "max_tokens_to_sample"}

        async with self.async_client.messages.stream(
            messages=self._format_messages(prompt),
            stop_sequences=stop if stop else None,
            **params,
        ) as stream:
            async for event in stream:
                if event.type == "content_block_delta" and hasattr(event.delta, "text"):
                    chunk = GenerationChunk(text=event.delta.text)
                    if run_manager:
                        await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
                    yield chunk

    def get_num_tokens(self, text: str) -> int:
        """토큰 수를 계산합니다."""
        msg = (
            "Anthropic의 레거시 count_tokens 메서드는 anthropic 0.39.0 "
            "및 langchain-anthropic 0.3.0에서 제거되었습니다. "
            "대신 ChatAnthropic.get_num_tokens_from_messages를 사용하세요."
        )
        raise NotImplementedError(
            msg,
        )
