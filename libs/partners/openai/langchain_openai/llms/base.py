"""OpenAI 대규모 언어 모델을 위한 기본 클래스. 채팅 모델은 `chat_models/`에 있습니다."""

from __future__ import annotations

import logging
import sys
from collections.abc import AsyncIterator, Callable, Collection, Iterator, Mapping
from typing import Any, Literal

import openai
import tiktoken
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.llms import BaseLLM
from langchain_core.outputs import Generation, GenerationChunk, LLMResult
from langchain_core.utils import get_pydantic_field_names
from langchain_core.utils.utils import _build_model_kwargs, from_env, secret_from_env
from pydantic import ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Self

logger = logging.getLogger(__name__)


def _update_token_usage(
    keys: set[str], response: dict[str, Any], token_usage: dict[str, Any]
) -> None:
    """토큰 사용량을 업데이트합니다."""
    _keys_to_use = keys.intersection(response["usage"])
    for _key in _keys_to_use:
        if _key not in token_usage:
            token_usage[_key] = response["usage"][_key]
        else:
            token_usage[_key] += response["usage"][_key]


def _stream_response_to_generation_chunk(
    stream_response: dict[str, Any],
) -> GenerationChunk:
    """스트림 응답을 생성 청크로 변환합니다."""
    if not stream_response["choices"]:
        return GenerationChunk(text="")
    return GenerationChunk(
        text=stream_response["choices"][0]["text"] or "",
        generation_info={
            "finish_reason": stream_response["choices"][0].get("finish_reason", None),
            "logprobs": stream_response["choices"][0].get("logprobs", None),
        },
    )


class BaseOpenAI(BaseLLM):
    """OpenAI 대규모 언어 모델 기본 클래스.

    설정:
        `langchain-openai`를 설치하고 환경 변수 `OPENAI_API_KEY`를 설정하세요.

        ```bash
        pip install -U langchain-openai
        export OPENAI_API_KEY="your-api-key"
        ```

    주요 초기화 인자 — completion 매개변수:
        model_name:
            사용할 OpenAI 모델의 이름.
        temperature:
            샘플링 온도.
        max_tokens:
            생성할 최대 토큰 수.
        top_p:
            각 단계에서 고려할 토큰의 총 확률 질량.
        frequency_penalty:
            빈도에 따라 반복되는 토큰에 페널티를 부여합니다.
        presence_penalty:
            반복되는 토큰에 페널티를 부여합니다.
        n:
            각 프롬프트에 대해 생성할 completion의 수.
        best_of:
            서버 측에서 best_of개의 completion을 생성하고 "최상의" 것을 반환합니다.
        logit_bias:
            특정 토큰이 생성될 확률을 조정합니다.
        seed:
            생성을 위한 시드.
        logprobs:
            가장 가능성이 높은 출력 토큰에 대한 로그 확률을 포함합니다.
        streaming:
            결과를 스트리밍할지 여부.

    주요 초기화 인자 — 클라이언트 매개변수:
        openai_api_key:
            OpenAI API 키. 전달되지 않으면 환경 변수 `OPENAI_API_KEY`에서 읽습니다.
        openai_api_base:
            API 요청을 위한 기본 URL 경로. 프록시나 서비스 에뮬레이터를 사용하지 않는 경우 비워둡니다.
        openai_organization:
            OpenAI 조직 ID. 전달되지 않으면 환경 변수 `OPENAI_ORG_ID`에서 읽습니다.
        request_timeout:
            OpenAI completion API 요청에 대한 타임아웃.
        max_retries:
            생성 시 수행할 최대 재시도 횟수.
        batch_size:
            생성에 여러 문서를 전달할 때 사용할 배치 크기.

    지원되는 init 인자 및 설명의 전체 목록은 params 섹션을 참조하세요.

    인스턴스화:
        ```python
        from langchain_openai.llms.base import BaseOpenAI

        model = BaseOpenAI(
            model_name="gpt-3.5-turbo-instruct",
            temperature=0.7,
            max_tokens=256,
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0,
            # openai_api_key="...",
            # openai_api_base="...",
            # openai_organization="...",
            # other params...
        )
        ```

    호출:
        ```python
        input_text = "The meaning of life is "
        response = model.invoke(input_text)
        print(response)
        ```

        ```txt
        "a philosophical question that has been debated by thinkers and
        scholars for centuries."
        ```

    스트림:
        ```python
        for chunk in model.stream(input_text):
            print(chunk, end="")
        ```
        ```txt
        a philosophical question that has been debated by thinkers and
        scholars for centuries.
        ```

    비동기:
        ```python
        response = await model.ainvoke(input_text)

        # stream:
        # async for chunk in model.astream(input_text):
        #     print(chunk, end="")

        # batch:
        # await model.abatch([input_text])
        ```
        ```
        "a philosophical question that has been debated by thinkers and
        scholars for centuries."
        ```

    """

    client: Any = Field(default=None, exclude=True)  #: :meta private:
    async_client: Any = Field(default=None, exclude=True)  #: :meta private:
    model_name: str = Field(default="gpt-3.5-turbo-instruct", alias="model")
    """사용할 모델 이름."""
    temperature: float = 0.7
    """사용할 샘플링 온도."""
    max_tokens: int = 256
    """completion에서 생성할 최대 토큰 수.
    -1은 프롬프트와 모델의 최대 컨텍스트 크기를 고려하여 가능한 한 많은 토큰을 반환합니다."""
    top_p: float = 1
    """각 단계에서 고려할 토큰의 총 확률 질량."""
    frequency_penalty: float = 0
    """빈도에 따라 반복되는 토큰에 페널티를 부여합니다."""
    presence_penalty: float = 0
    """반복되는 토큰에 페널티를 부여합니다."""
    n: int = 1
    """각 프롬프트에 대해 생성할 completion의 수."""
    best_of: int = 1
    """서버 측에서 best_of개의 completion을 생성하고 "최상의" 것을 반환합니다."""
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    """명시적으로 지정되지 않은 `create` 호출에 유효한 모든 모델 매개변수를 보유합니다."""
    openai_api_key: SecretStr | None | Callable[[], str] = Field(
        alias="api_key", default_factory=secret_from_env("OPENAI_API_KEY", default=None)
    )
    """제공되지 않으면 환경 변수 `OPENAI_API_KEY`에서 자동으로 추론됩니다."""
    openai_api_base: str | None = Field(
        alias="base_url", default_factory=from_env("OPENAI_API_BASE", default=None)
    )
    """API 요청을 위한 기본 URL 경로. 프록시나 서비스 에뮬레이터를 사용하지 않는 경우 비워둡니다."""
    openai_organization: str | None = Field(
        alias="organization",
        default_factory=from_env(
            ["OPENAI_ORG_ID", "OPENAI_ORGANIZATION"], default=None
        ),
    )
    """제공되지 않으면 환경 변수 `OPENAI_ORG_ID`에서 자동으로 추론됩니다."""
    # OpenAI에 대한 명시적 프록시를 지원하기 위해
    openai_proxy: str | None = Field(
        default_factory=from_env("OPENAI_PROXY", default=None)
    )
    batch_size: int = 20
    """생성에 여러 문서를 전달할 때 사용할 배치 크기."""
    request_timeout: float | tuple[float, float] | Any | None = Field(
        default=None, alias="timeout"
    )
    """OpenAI completion API 요청에 대한 타임아웃. float, `httpx.Timeout` 또는 None일 수 있습니다."""
    logit_bias: dict[str, float] | None = None
    """특정 토큰이 생성될 확률을 조정합니다."""
    max_retries: int = 2
    """생성 시 수행할 최대 재시도 횟수."""
    seed: int | None = None
    """생성을 위한 시드"""
    logprobs: int | None = None
    """선택된 토큰뿐만 아니라 가장 가능성이 높은 출력 토큰에 대한 로그 확률을 포함합니다."""
    streaming: bool = False
    """결과를 스트리밍할지 여부."""
    allowed_special: Literal["all"] | set[str] = set()
    """허용되는 특수 토큰의 집합."""
    disallowed_special: Literal["all"] | Collection[str] = "all"
    """허용되지 않는 특수 토큰의 집합."""
    tiktoken_model_name: str | None = None
    """이 클래스를 사용할 때 tiktoken에 전달할 모델 이름.
    Tiktoken은 문서의 토큰 수를 계산하여 특정 제한 이하로 제한하는 데 사용됩니다.
    기본적으로 None으로 설정되면 임베딩 모델 이름과 동일합니다.
    그러나 tiktoken에서 지원하지 않는 모델 이름으로 이 Embedding 클래스를 사용하려는 경우가 있습니다.
    여기에는 Azure 임베딩을 사용하거나 OpenAI와 유사한 API를 제공하지만 다른 모델을 사용하는
    많은 모델 제공업체 중 하나를 사용하는 경우가 포함될 수 있습니다.
    이러한 경우 tiktoken이 호출될 때 오류가 발생하지 않도록 여기에서 사용할 모델 이름을 지정할 수 있습니다."""
    default_headers: Mapping[str, str] | None = None
    default_query: Mapping[str, object] | None = None
    # 사용자 정의 httpx 클라이언트를 구성합니다. 자세한 내용은
    # [httpx 문서](https://www.python-httpx.org/api/#client)를 참조하세요.
    http_client: Any | None = None
    """선택적 `httpx.Client`. 동기 호출에만 사용됩니다. 비동기 호출을 위한 사용자 정의 클라이언트를
        원하는 경우 `http_async_client`도 지정해야 합니다.
    """
    http_async_client: Any | None = None
    """선택적 `httpx.AsyncClient`. 비동기 호출에만 사용됩니다. 동기 호출을 위한 사용자 정의 클라이언트를 원하는 경우
        `http_client`도 지정해야 합니다."""
    extra_body: Mapping[str, Any] | None = None
    """vLLM과 같은 OpenAI 호환 API에 요청할 때 요청 매개변수에 포함할 선택적 추가 JSON 속성."""

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def build_extra(cls, values: dict[str, Any]) -> Any:
        """전달된 추가 매개변수에서 추가 kwargs를 빌드합니다."""
        all_required_field_names = get_pydantic_field_names(cls)
        return _build_model_kwargs(values, all_required_field_names)

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """환경에 api key와 python 패키지가 존재하는지 검증합니다."""
        if self.n < 1:
            msg = "n must be at least 1."
            raise ValueError(msg)
        if self.streaming and self.n > 1:
            msg = "Cannot stream results when n > 1."
            raise ValueError(msg)
        if self.streaming and self.best_of > 1:
            msg = "Cannot stream results when best_of > 1."
            raise ValueError(msg)

        # SecretStr 또는 Callable에서 API 키를 해결합니다
        api_key_value: str | Callable[[], str] | None = None
        if self.openai_api_key is not None:
            if isinstance(self.openai_api_key, SecretStr):
                api_key_value = self.openai_api_key.get_secret_value()
            elif callable(self.openai_api_key):
                api_key_value = self.openai_api_key

        client_params: dict = {
            "api_key": api_key_value,
            "organization": self.openai_organization,
            "base_url": self.openai_api_base,
            "timeout": self.request_timeout,
            "max_retries": self.max_retries,
            "default_headers": self.default_headers,
            "default_query": self.default_query,
        }
        if not self.client:
            sync_specific = {"http_client": self.http_client}
            self.client = openai.OpenAI(**client_params, **sync_specific).completions  # type: ignore[arg-type]
        if not self.async_client:
            async_specific = {"http_client": self.http_async_client}
            self.async_client = openai.AsyncOpenAI(
                **client_params,
                **async_specific,  # type: ignore[arg-type]
            ).completions

        return self

    @property
    def _default_params(self) -> dict[str, Any]:
        """OpenAI API 호출을 위한 기본 매개변수를 가져옵니다."""
        normal_params: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "n": self.n,
            "seed": self.seed,
            "logprobs": self.logprobs,
        }

        if self.logit_bias is not None:
            normal_params["logit_bias"] = self.logit_bias

        if self.max_tokens is not None:
            normal_params["max_tokens"] = self.max_tokens

        if self.extra_body is not None:
            normal_params["extra_body"] = self.extra_body

        # Azure gpt-35-turbo는 best_of를 지원하지 않습니다
        # best_of가 1인 경우 지정하지 않습니다
        if self.best_of > 1:
            normal_params["best_of"] = self.best_of

        return {**normal_params, **self.model_kwargs}

    def _stream(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[GenerationChunk]:
        params = {**self._invocation_params, **kwargs, "stream": True}
        self.get_sub_prompts(params, [prompt], stop)  # this mutates params
        for stream_resp in self.client.create(prompt=prompt, **params):
            if not isinstance(stream_resp, dict):
                stream_resp = stream_resp.model_dump()
            chunk = _stream_response_to_generation_chunk(stream_resp)

            if run_manager:
                run_manager.on_llm_new_token(
                    chunk.text,
                    chunk=chunk,
                    verbose=self.verbose,
                    logprobs=(
                        chunk.generation_info["logprobs"]
                        if chunk.generation_info
                        else None
                    ),
                )
            yield chunk

    async def _astream(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[GenerationChunk]:
        params = {**self._invocation_params, **kwargs, "stream": True}
        self.get_sub_prompts(params, [prompt], stop)  # this mutates params
        async for stream_resp in await self.async_client.create(
            prompt=prompt, **params
        ):
            if not isinstance(stream_resp, dict):
                stream_resp = stream_resp.model_dump()
            chunk = _stream_response_to_generation_chunk(stream_resp)

            if run_manager:
                await run_manager.on_llm_new_token(
                    chunk.text,
                    chunk=chunk,
                    verbose=self.verbose,
                    logprobs=(
                        chunk.generation_info["logprobs"]
                        if chunk.generation_info
                        else None
                    ),
                )
            yield chunk

    def _generate(
        self,
        prompts: list[str],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """k개의 고유한 프롬프트로 OpenAI의 엔드포인트를 호출합니다.

        Args:
            prompts: 모델에 전달할 프롬프트.
            stop: 생성 시 사용할 선택적 중지 단어 목록.
            run_manager: 호출에 사용할 선택적 콜백 매니저.

        Returns:
            전체 LLM 출력.

        Example:
            ```python
            response = openai.generate(["Tell me a joke."])
            ```
        """
        # TODO: write a unit test for this
        params = self._invocation_params
        params = {**params, **kwargs}
        sub_prompts = self.get_sub_prompts(params, prompts, stop)
        choices = []
        token_usage: dict[str, int] = {}
        # 응답에서 토큰 사용량을 가져옵니다.
        # 프롬프트, completion 및 사용된 총 토큰을 포함합니다.
        _keys = {"completion_tokens", "prompt_tokens", "total_tokens"}
        system_fingerprint: str | None = None
        for _prompts in sub_prompts:
            if self.streaming:
                if len(_prompts) > 1:
                    msg = "Cannot stream results with multiple prompts."
                    raise ValueError(msg)

                generation: GenerationChunk | None = None
                for chunk in self._stream(_prompts[0], stop, run_manager, **kwargs):
                    if generation is None:
                        generation = chunk
                    else:
                        generation += chunk
                if generation is None:
                    msg = "Generation is empty after streaming."
                    raise ValueError(msg)
                choices.append(
                    {
                        "text": generation.text,
                        "finish_reason": (
                            generation.generation_info.get("finish_reason")
                            if generation.generation_info
                            else None
                        ),
                        "logprobs": (
                            generation.generation_info.get("logprobs")
                            if generation.generation_info
                            else None
                        ),
                    }
                )
            else:
                response = self.client.create(prompt=_prompts, **params)
                if not isinstance(response, dict):
                    # V1 클라이언트는 dict 대신 PyDantic 객체로 응답을 반환합니다.
                    # 전환 기간 동안 깊은 변환을 통해 dict로 변환합니다.
                    response = response.model_dump()

                # 때때로 AI 모델 호출이 오류를 발생시키므로 이를 발생시켜야 합니다.
                # 그렇지 않으면 다음 코드 'choices.extend(response["choices"])'가
                # "TypeError: 'NoneType' object is not iterable" 오류를 발생시켜
                # 실제 오류를 가리게 됩니다. 'response["choices"]'가 None이기 때문입니다.
                if response.get("error"):
                    raise ValueError(response.get("error"))

                choices.extend(response["choices"])
                _update_token_usage(_keys, response, token_usage)
                if not system_fingerprint:
                    system_fingerprint = response.get("system_fingerprint")
        return self.create_llm_result(
            choices, prompts, params, token_usage, system_fingerprint=system_fingerprint
        )

    async def _agenerate(
        self,
        prompts: list[str],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """k개의 고유한 프롬프트로 OpenAI의 엔드포인트를 비동기적으로 호출합니다."""
        params = self._invocation_params
        params = {**params, **kwargs}
        sub_prompts = self.get_sub_prompts(params, prompts, stop)
        choices = []
        token_usage: dict[str, int] = {}
        # 응답에서 토큰 사용량을 가져옵니다.
        # 프롬프트, completion 및 사용된 총 토큰을 포함합니다.
        _keys = {"completion_tokens", "prompt_tokens", "total_tokens"}
        system_fingerprint: str | None = None
        for _prompts in sub_prompts:
            if self.streaming:
                if len(_prompts) > 1:
                    msg = "Cannot stream results with multiple prompts."
                    raise ValueError(msg)

                generation: GenerationChunk | None = None
                async for chunk in self._astream(
                    _prompts[0], stop, run_manager, **kwargs
                ):
                    if generation is None:
                        generation = chunk
                    else:
                        generation += chunk
                if generation is None:
                    msg = "Generation is empty after streaming."
                    raise ValueError(msg)
                choices.append(
                    {
                        "text": generation.text,
                        "finish_reason": (
                            generation.generation_info.get("finish_reason")
                            if generation.generation_info
                            else None
                        ),
                        "logprobs": (
                            generation.generation_info.get("logprobs")
                            if generation.generation_info
                            else None
                        ),
                    }
                )
            else:
                response = await self.async_client.create(prompt=_prompts, **params)
                if not isinstance(response, dict):
                    response = response.model_dump()
                choices.extend(response["choices"])
                _update_token_usage(_keys, response, token_usage)
        return self.create_llm_result(
            choices, prompts, params, token_usage, system_fingerprint=system_fingerprint
        )

    def get_sub_prompts(
        self,
        params: dict[str, Any],
        prompts: list[str],
        stop: list[str] | None = None,
    ) -> list[list[str]]:
        """llm 호출을 위한 하위 프롬프트를 가져옵니다."""
        if stop is not None:
            params["stop"] = stop
        if params["max_tokens"] == -1:
            if len(prompts) != 1:
                msg = "max_tokens set to -1 not supported for multiple inputs."
                raise ValueError(msg)
            params["max_tokens"] = self.max_tokens_for_prompt(prompts[0])
        return [
            prompts[i : i + self.batch_size]
            for i in range(0, len(prompts), self.batch_size)
        ]

    def create_llm_result(
        self,
        choices: Any,
        prompts: list[str],
        params: dict[str, Any],
        token_usage: dict[str, int],
        *,
        system_fingerprint: str | None = None,
    ) -> LLMResult:
        """선택지와 프롬프트에서 LLMResult를 생성합니다."""
        generations = []
        n = params.get("n", self.n)
        for i, _ in enumerate(prompts):
            sub_choices = choices[i * n : (i + 1) * n]
            generations.append(
                [
                    Generation(
                        text=choice["text"],
                        generation_info={
                            "finish_reason": choice.get("finish_reason"),
                            "logprobs": choice.get("logprobs"),
                        },
                    )
                    for choice in sub_choices
                ]
            )
        llm_output = {"token_usage": token_usage, "model_name": self.model_name}
        if system_fingerprint:
            llm_output["system_fingerprint"] = system_fingerprint
        return LLMResult(generations=generations, llm_output=llm_output)

    @property
    def _invocation_params(self) -> dict[str, Any]:
        """모델을 호출하는 데 사용되는 매개변수를 가져옵니다."""
        return self._default_params

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        """식별 매개변수를 가져옵니다."""
        return {"model_name": self.model_name, **self._default_params}

    @property
    def _llm_type(self) -> str:
        """llm의 타입을 반환합니다."""
        return "openai"

    def get_token_ids(self, text: str) -> list[int]:
        """tiktoken 패키지를 사용하여 토큰 ID를 가져옵니다."""
        if self.custom_get_token_ids is not None:
            return self.custom_get_token_ids(text)
        # tiktoken은 Python < 3.8에서 지원되지 않습니다
        if sys.version_info[1] < 8:
            return super().get_num_tokens(text)

        model_name = self.tiktoken_model_name or self.model_name
        try:
            enc = tiktoken.encoding_for_model(model_name)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")

        return enc.encode(
            text,
            allowed_special=self.allowed_special,
            disallowed_special=self.disallowed_special,
        )

    @staticmethod
    def modelname_to_contextsize(modelname: str) -> int:
        """모델에 대해 생성 가능한 최대 토큰 수를 계산합니다.

        Args:
            modelname: 컨텍스트 크기를 알고 싶은 모델 이름.

        Returns:
            최대 컨텍스트 크기

        Example:
            ```python
            max_tokens = openai.modelname_to_contextsize("gpt-3.5-turbo-instruct")
            ```
        """
        model_token_mapping = {
            "gpt-4o-mini": 128_000,
            "gpt-4o": 128_000,
            "gpt-4o-2024-05-13": 128_000,
            "gpt-4": 8192,
            "gpt-4-0314": 8192,
            "gpt-4-0613": 8192,
            "gpt-4-32k": 32768,
            "gpt-4-32k-0314": 32768,
            "gpt-4-32k-0613": 32768,
            "gpt-3.5-turbo": 4096,
            "gpt-3.5-turbo-0301": 4096,
            "gpt-3.5-turbo-0613": 4096,
            "gpt-3.5-turbo-16k": 16385,
            "gpt-3.5-turbo-16k-0613": 16385,
            "gpt-3.5-turbo-instruct": 4096,
            "text-ada-001": 2049,
            "ada": 2049,
            "text-babbage-001": 2040,
            "babbage": 2049,
            "text-curie-001": 2049,
            "curie": 2049,
            "davinci": 2049,
            "text-davinci-003": 4097,
            "text-davinci-002": 4097,
            "code-davinci-002": 8001,
            "code-davinci-001": 8001,
            "code-cushman-002": 2048,
            "code-cushman-001": 2048,
        }

        # 파인튜닝된 모델 처리
        if "ft-" in modelname:
            modelname = modelname.split(":")[0]

        context_size = model_token_mapping.get(modelname)

        if context_size is None:
            raise ValueError(
                f"Unknown model: {modelname}. Please provide a valid OpenAI model name."
                "Known models are: " + ", ".join(model_token_mapping.keys())
            )

        return context_size

    @property
    def max_context_size(self) -> int:
        """이 모델의 최대 컨텍스트 크기를 가져옵니다."""
        return self.modelname_to_contextsize(self.model_name)

    def max_tokens_for_prompt(self, prompt: str) -> int:
        """프롬프트에 대해 생성 가능한 최대 토큰 수를 계산합니다.

        Args:
            prompt: 모델에 전달할 프롬프트.

        Returns:
            프롬프트에 대해 생성할 최대 토큰 수.

        Example:
            ```python
            max_tokens = openai.max_tokens_for_prompt("Tell me a joke.")
            ```
        """
        num_tokens = self.get_num_tokens(prompt)
        return self.max_context_size - num_tokens


class OpenAI(BaseOpenAI):
    """OpenAI completion 모델 통합.

    설정:
        `langchain-openai`를 설치하고 환경 변수 `OPENAI_API_KEY`를 설정하세요.

        ```bash
        pip install -U langchain-openai
        export OPENAI_API_KEY="your-api-key"
        ```

    주요 초기화 인자 — completion 매개변수:
        model:
            사용할 OpenAI 모델의 이름.
        temperature:
            샘플링 온도.
        max_tokens:
            생성할 최대 토큰 수.
        logprobs:
            logprobs를 반환할지 여부.
        stream_options:
            스트리밍 시 토큰 사용량 반환 여부 등 스트리밍 출력을 구성합니다 (`{"include_usage": True}`).

    주요 초기화 인자 — 클라이언트 매개변수:
        timeout:
            요청에 대한 타임아웃.
        max_retries:
            최대 재시도 횟수.
        api_key:
            OpenAI API 키. 전달되지 않으면 환경 변수 `OPENAI_API_KEY`에서 읽습니다.
        base_url:
            API 요청을 위한 기본 URL. 프록시나 서비스 에뮬레이터를 사용하는 경우에만 지정합니다.
        organization:
            OpenAI 조직 ID. 전달되지 않으면 환경 변수 `OPENAI_ORG_ID`에서 읽습니다.

    지원되는 init 인자 및 설명의 전체 목록은 params 섹션을 참조하세요.

    인스턴스화:
        ```python
        from langchain_openai import OpenAI

        model = OpenAI(
            model="gpt-3.5-turbo-instruct",
            temperature=0,
            max_retries=2,
            # api_key="...",
            # base_url="...",
            # organization="...",
            # other params...
        )
        ```

    호출:
        ```python
        input_text = "The meaning of life is "
        model.invoke(input_text)
        ```
        ```txt
        "a philosophical question that has been debated by thinkers and scholars for centuries."
        ```

    스트림:
        ```python
        for chunk in model.stream(input_text):
            print(chunk, end="|")
        ```
        ```txt
        a| philosophical| question| that| has| been| debated| by| thinkers| and| scholars| for| centuries|.
        ```

        ```python
        "".join(model.stream(input_text))
        ```
        ```txt
        "a philosophical question that has been debated by thinkers and scholars for centuries."
        ```

    비동기:
        ```python
        await model.ainvoke(input_text)

        # stream:
        # async for chunk in (await model.astream(input_text)):
        #    print(chunk)

        # batch:
        # await model.abatch([input_text])
        ```
        ```txt
        "a philosophical question that has been debated by thinkers and scholars for centuries."
        ```
    """  # noqa: E501

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다."""
        return ["langchain", "llms", "openai"]

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 모델을 LangChain에서 직렬화할 수 있는지 반환합니다."""
        return True

    @property
    def _invocation_params(self) -> dict[str, Any]:
        return {"model": self.model_name, **super()._invocation_params}

    @property
    def lc_secrets(self) -> dict[str, str]:
        """비밀 키의 환경 변수 매핑."""
        return {"openai_api_key": "OPENAI_API_KEY"}

    @property
    def lc_attributes(self) -> dict[str, Any]:
        """이 클래스에 대한 LangChain 속성."""
        attributes: dict[str, Any] = {}
        if self.openai_api_base:
            attributes["openai_api_base"] = self.openai_api_base

        if self.openai_organization:
            attributes["openai_organization"] = self.openai_organization

        if self.openai_proxy:
            attributes["openai_proxy"] = self.openai_proxy

        return attributes
