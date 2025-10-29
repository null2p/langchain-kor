"""Azure OpenAI 채팅 래퍼."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any, Literal, TypeAlias, TypeVar

import openai
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import LangSmithParams
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils import from_env, secret_from_env
from langchain_core.utils.pydantic import is_basemodel_subclass
from pydantic import BaseModel, Field, SecretStr, model_validator
from typing_extensions import Self

from langchain_openai.chat_models.base import BaseChatOpenAI

logger = logging.getLogger(__name__)


_BM = TypeVar("_BM", bound=BaseModel)
_DictOrPydanticClass: TypeAlias = dict[str, Any] | type[_BM] | type
_DictOrPydantic: TypeAlias = dict | _BM


def _is_pydantic_class(obj: Any) -> bool:
    return isinstance(obj, type) and is_basemodel_subclass(obj)


class AzureChatOpenAI(BaseChatOpenAI):
    r"""Azure OpenAI 채팅 모델 통합.

    설정:
        Azure [OpenAI 빠른 시작 가이드](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/chatgpt-quickstart?tabs=keyless%2Ctypescript-keyless%2Cpython-new%2Ccommand-line&pivots=programming-language-python)로
        이동하여 Azure OpenAI 배포를 생성하세요.

        그런 다음 `langchain-openai`를 설치하고 환경 변수
        `AZURE_OPENAI_API_KEY`와 `AZURE_OPENAI_ENDPOINT`를 설정하세요:

        ```bash
        pip install -U langchain-openai

        export AZURE_OPENAI_API_KEY="your-api-key"
        export AZURE_OPENAI_ENDPOINT="https://your-endpoint.openai.azure.com/"
        ```

    주요 초기화 인자 — completion 매개변수:
        azure_deployment:
            사용할 Azure OpenAI 배포의 이름.
        temperature:
            샘플링 온도.
        max_tokens:
            생성할 최대 토큰 수.
        logprobs:
            logprobs를 반환할지 여부.

    주요 초기화 인자 — 클라이언트 매개변수:
        api_version:
            사용할 Azure OpenAI REST API 버전(기본 모델 버전과는 다름).
            [다양한 버전에 대한 자세한 내용.](https://learn.microsoft.com/en-us/azure/ai-services/openai/reference#rest-api-versioning)
        timeout:
            요청 타임아웃.
        max_retries:
            최대 재시도 횟수.
        organization:
            OpenAI 조직 ID. 전달되지 않으면 환경 변수
            `OPENAI_ORG_ID`에서 읽습니다.
        model:
            기본 OpenAI 모델의 이름. 추적 및 토큰
            계산에 사용됩니다. completion에는 영향을 주지 않습니다. 예: `'gpt-4'`, `'gpt-35-turbo'` 등.
        model_version:
            기본 OpenAI 모델의 버전. 추적 및 토큰
            계산에 사용됩니다. completion에는 영향을 주지 않습니다. 예: `'0125'`, `'0125-preview'` 등.

    지원되는 초기화 인자 및 설명의 전체 목록은 params 섹션을 참조하세요.

    인스턴스화:
        ```python
        from langchain_openai import AzureChatOpenAI

        model = AzureChatOpenAI(
            azure_deployment="your-deployment",
            api_version="2024-05-01-preview",
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            # organization="...",
            # model="gpt-35-turbo",
            # model_version="0125",
            # other params...
        )
        ```

    !!! note
        명시적으로 지원되지 않는 모든 매개변수는 모델이 호출될 때마다
        `openai.AzureOpenAI.chat.completions.create(...)` API로 직접 전달됩니다.

        예를 들어:

        ```python
        from langchain_openai import AzureChatOpenAI
        import openai

        AzureChatOpenAI(..., logprobs=True).invoke(...)

        # 다음과 같은 기본 API 호출이 발생합니다:

        openai.AzureOpenAI(..).chat.completions.create(..., logprobs=True)

        # 이는 다음과도 동일합니다:

        AzureChatOpenAI(...).invoke(..., logprobs=True)
        ```

    호출:
        ```python
        messages = [
            (
                "system",
                "You are a helpful translator. Translate the user sentence to French.",
            ),
            ("human", "I love programming."),
        ]
        model.invoke(messages)
        ```

        ```python
        AIMessage(
            content="J'adore programmer.",
            usage_metadata={
                "input_tokens": 28,
                "output_tokens": 6,
                "total_tokens": 34,
            },
            response_metadata={
                "token_usage": {
                    "completion_tokens": 6,
                    "prompt_tokens": 28,
                    "total_tokens": 34,
                },
                "model_name": "gpt-4",
                "system_fingerprint": "fp_7ec89fabc6",
                "prompt_filter_results": [
                    {
                        "prompt_index": 0,
                        "content_filter_results": {
                            "hate": {"filtered": False, "severity": "safe"},
                            "self_harm": {"filtered": False, "severity": "safe"},
                            "sexual": {"filtered": False, "severity": "safe"},
                            "violence": {"filtered": False, "severity": "safe"},
                        },
                    }
                ],
                "finish_reason": "stop",
                "logprobs": None,
                "content_filter_results": {
                    "hate": {"filtered": False, "severity": "safe"},
                    "self_harm": {"filtered": False, "severity": "safe"},
                    "sexual": {"filtered": False, "severity": "safe"},
                    "violence": {"filtered": False, "severity": "safe"},
                },
            },
            id="run-6d7a5282-0de0-4f27-9cc0-82a9db9a3ce9-0",
        )
        ```

    스트림:
        ```python
        for chunk in model.stream(messages):
            print(chunk.text, end="")
        ```

        ```python
        AIMessageChunk(content="", id="run-a6f294d3-0700-4f6a-abc2-c6ef1178c37f")
        AIMessageChunk(content="J", id="run-a6f294d3-0700-4f6a-abc2-c6ef1178c37f")
        AIMessageChunk(content="'", id="run-a6f294d3-0700-4f6a-abc2-c6ef1178c37f")
        AIMessageChunk(content="ad", id="run-a6f294d3-0700-4f6a-abc2-c6ef1178c37f")
        AIMessageChunk(content="ore", id="run-a6f294d3-0700-4f6a-abc2-c6ef1178c37f")
        AIMessageChunk(content=" la", id="run-a6f294d3-0700-4f6a-abc2-c6ef1178c37f")
        AIMessageChunk(
            content=" programm", id="run-a6f294d3-0700-4f6a-abc2-c6ef1178c37f"
        )
        AIMessageChunk(content="ation", id="run-a6f294d3-0700-4f6a-abc2-c6ef1178c37f")
        AIMessageChunk(content=".", id="run-a6f294d3-0700-4f6a-abc2-c6ef1178c37f")
        AIMessageChunk(
            content="",
            response_metadata={
                "finish_reason": "stop",
                "model_name": "gpt-4",
                "system_fingerprint": "fp_811936bd4f",
            },
            id="run-a6f294d3-0700-4f6a-abc2-c6ef1178c37f",
        )
        ```

        ```python
        stream = model.stream(messages)
        full = next(stream)
        for chunk in stream:
            full += chunk
        full
        ```

        ```python
        AIMessageChunk(
            content="J'adore la programmation.",
            response_metadata={
                "finish_reason": "stop",
                "model_name": "gpt-4",
                "system_fingerprint": "fp_811936bd4f",
            },
            id="run-ba60e41c-9258-44b8-8f3a-2f10599643b3",
        )
        ```

    비동기:
        ```python
        await model.ainvoke(messages)

        # 스트림:
        # async for chunk in (await model.astream(messages))

        # 배치:
        # await model.abatch([messages])
        ```

    도구 호출:
        ```python
        from pydantic import BaseModel, Field


        class GetWeather(BaseModel):
            '''Get the current weather in a given location'''

            location: str = Field(
                ..., description="The city and state, e.g. San Francisco, CA"
            )


        class GetPopulation(BaseModel):
            '''Get the current population in a given location'''

            location: str = Field(
                ..., description="The city and state, e.g. San Francisco, CA"
            )


        model_with_tools = model.bind_tools([GetWeather, GetPopulation])
        ai_msg = model_with_tools.invoke(
            "Which city is hotter today and which is bigger: LA or NY?"
        )
        ai_msg.tool_calls
        ```

        ```python
        [
            {
                "name": "GetWeather",
                "args": {"location": "Los Angeles, CA"},
                "id": "call_6XswGD5Pqk8Tt5atYr7tfenU",
            },
            {
                "name": "GetWeather",
                "args": {"location": "New York, NY"},
                "id": "call_ZVL15vA8Y7kXqOy3dtmQgeCi",
            },
            {
                "name": "GetPopulation",
                "args": {"location": "Los Angeles, CA"},
                "id": "call_49CFW8zqC9W7mh7hbMLSIrXw",
            },
            {
                "name": "GetPopulation",
                "args": {"location": "New York, NY"},
                "id": "call_6ghfKxV264jEfe1mRIkS3PE7",
            },
        ]
        ```

    구조화된 출력:
        ```python
        from typing import Optional

        from pydantic import BaseModel, Field


        class Joke(BaseModel):
            '''Joke to tell user.'''

            setup: str = Field(description="The setup of the joke")
            punchline: str = Field(description="The punchline to the joke")
            rating: int | None = Field(
                description="How funny the joke is, from 1 to 10"
            )


        structured_model = model.with_structured_output(Joke)
        structured_model.invoke("Tell me a joke about cats")
        ```

        ```python
        Joke(
            setup="Why was the cat sitting on the computer?",
            punchline="To keep an eye on the mouse!",
            rating=None,
        )
        ```

        자세한 내용은 `AzureChatOpenAI.with_structured_output()`을 참조하세요.

    JSON 모드:
        ```python
        json_model = model.bind(response_format={"type": "json_object"})
        ai_msg = json_model.invoke(
            "Return a JSON object with key 'random_ints' and a value of 10 random ints in [0-99]"
        )
        ai_msg.content
        ```

        ```python
        '\\n{\\n  "random_ints": [23, 87, 45, 12, 78, 34, 56, 90, 11, 67]\\n}'
        ```

    이미지 입력:
        ```python
        import base64
        import httpx
        from langchain_core.messages import HumanMessage

        image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
        image_data = base64.b64encode(httpx.get(image_url).content).decode("utf-8")
        message = HumanMessage(
            content=[
                {"type": "text", "text": "describe the weather in this image"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                },
            ]
        )
        ai_msg = model.invoke([message])
        ai_msg.content
        ```

        ```python
        "The weather in the image appears to be quite pleasant. The sky is mostly clear"
        ```

    토큰 사용량:
        ```python
        ai_msg = model.invoke(messages)
        ai_msg.usage_metadata
        ```

        ```python
        {"input_tokens": 28, "output_tokens": 5, "total_tokens": 33}
        ```
    로그 확률(Logprobs):
        ```python
        logprobs_model = model.bind(logprobs=True)
        ai_msg = logprobs_model.invoke(messages)
        ai_msg.response_metadata["logprobs"]
        ```

        ```python
        {
            "content": [
                {
                    "token": "J",
                    "bytes": [74],
                    "logprob": -4.9617593e-06,
                    "top_logprobs": [],
                },
                {
                    "token": "'adore",
                    "bytes": [39, 97, 100, 111, 114, 101],
                    "logprob": -0.25202933,
                    "top_logprobs": [],
                },
                {
                    "token": " la",
                    "bytes": [32, 108, 97],
                    "logprob": -0.20141791,
                    "top_logprobs": [],
                },
                {
                    "token": " programmation",
                    "bytes": [
                        32,
                        112,
                        114,
                        111,
                        103,
                        114,
                        97,
                        109,
                        109,
                        97,
                        116,
                        105,
                        111,
                        110,
                    ],
                    "logprob": -1.9361265e-07,
                    "top_logprobs": [],
                },
                {
                    "token": ".",
                    "bytes": [46],
                    "logprob": -1.2233183e-05,
                    "top_logprobs": [],
                },
            ]
        }
        ```

    응답 메타데이터
        ```python
        ai_msg = model.invoke(messages)
        ai_msg.response_metadata
        ```

        ```python
        {
            "token_usage": {
                "completion_tokens": 6,
                "prompt_tokens": 28,
                "total_tokens": 34,
            },
            "model_name": "gpt-35-turbo",
            "system_fingerprint": None,
            "prompt_filter_results": [
                {
                    "prompt_index": 0,
                    "content_filter_results": {
                        "hate": {"filtered": False, "severity": "safe"},
                        "self_harm": {"filtered": False, "severity": "safe"},
                        "sexual": {"filtered": False, "severity": "safe"},
                        "violence": {"filtered": False, "severity": "safe"},
                    },
                }
            ],
            "finish_reason": "stop",
            "logprobs": None,
            "content_filter_results": {
                "hate": {"filtered": False, "severity": "safe"},
                "self_harm": {"filtered": False, "severity": "safe"},
                "sexual": {"filtered": False, "severity": "safe"},
                "violence": {"filtered": False, "severity": "safe"},
            },
        }
        ```
    """  # noqa: E501

    azure_endpoint: str | None = Field(
        default_factory=from_env("AZURE_OPENAI_ENDPOINT", default=None)
    )
    """리소스를 포함한 Azure 엔드포인트.

        제공되지 않으면 환경 변수 `AZURE_OPENAI_ENDPOINT`에서 자동으로 추론됩니다.

        예시: `https://example-resource.azure.openai.com/`
    """
    deployment_name: str | None = Field(default=None, alias="azure_deployment")
    """모델 배포.

        제공되면 기본 클라이언트 URL을 `/deployments/{azure_deployment}`를 포함하도록 설정합니다

        !!! note
            이는 배포가 아닌 엔드포인트를 사용할 수 없음을 의미합니다.
    """
    openai_api_version: str | None = Field(
        alias="api_version",
        default_factory=from_env("OPENAI_API_VERSION", default=None),
    )
    """제공되지 않으면 환경 변수 `OPENAI_API_VERSION`에서 자동으로 추론됩니다."""
    # 하위 호환성을 위해 OPENAI_API_KEY 확인.
    # TODO: Azure 자격 증명의 다른 형식을 사용할 때 발생할 수 있는 충돌을 피하기 위해
    # OPENAI_API_KEY 지원을 제거합니다.
    openai_api_key: SecretStr | None = Field(
        alias="api_key",
        default_factory=secret_from_env(
            ["AZURE_OPENAI_API_KEY", "OPENAI_API_KEY"], default=None
        ),
    )
    """제공되지 않으면 환경 변수 `AZURE_OPENAI_API_KEY`에서 자동으로 추론됩니다."""
    azure_ad_token: SecretStr | None = Field(
        default_factory=secret_from_env("AZURE_OPENAI_AD_TOKEN", default=None)
    )
    """Azure Active Directory 토큰.

        제공되지 않으면 환경 변수 `AZURE_OPENAI_AD_TOKEN`에서 자동으로 추론됩니다.

        자세한 내용은 [이 페이지](https://www.microsoft.com/en-us/security/business/identity-access/microsoft-entra-id)를 참조하세요.
    """
    azure_ad_token_provider: Callable[[], str] | None = None
    """Azure Active Directory 토큰을 반환하는 함수.

        모든 동기 요청에서 호출됩니다. 비동기 요청의 경우,
        `azure_ad_async_token_provider`가 제공되지 않으면 호출됩니다.
    """

    azure_ad_async_token_provider: Callable[[], Awaitable[str]] | None = None
    """Azure Active Directory 토큰을 반환하는 함수.

        모든 비동기 요청에서 호출됩니다.
    """

    model_version: str = ""
    """모델의 버전 (예: `'gpt-3.5-0125'`의 경우 `'0125'`).

    Azure OpenAI는 기본적으로 응답과 함께 모델 버전을 반환하지 않으므로
    비용 계산 등 다운스트림에서 이 정보를 사용하려면 수동으로 지정해야 합니다.

    버전을 지정하면 응답의 모델 이름에 추가됩니다. 올바른 버전을 설정하면
    비용을 올바르게 계산하는 데 도움이 됩니다.
    모델 버전은 검증되지 않으므로 올바른 비용을 얻으려면 정확하게 설정해야 합니다.
    """

    openai_api_type: str | None = Field(
        default_factory=from_env("OPENAI_API_TYPE", default="azure")
    )
    """레거시, `openai<1.0.0` 지원용."""

    validate_base_url: bool = True
    """레거시 인자 `openai_api_base`가 전달되면 `base_url` 또는 `azure_endpoint`인지
        추론하고 그에 따라 클라이언트 매개변수를 업데이트합니다.
    """

    model_name: str | None = Field(default=None, alias="model")  # type: ignore[assignment]
    """배포된 OpenAI 모델의 이름, 예: `'gpt-4o'`, `'gpt-35-turbo'` 등.

    Azure 사용자가 설정하는 Azure 배포 이름과는 다릅니다.
    추적 및 토큰 계산에 사용됩니다.

    !!! warning
        completion에는 영향을 주지 않습니다.
    """

    disabled_params: dict[str, Any] | None = Field(default=None)
    """주어진 모델에 대해 비활성화되어야 하는 OpenAI 클라이언트 또는 chat.completions 엔드포인트의 매개변수.

    `{"param": None | ['val1', 'val2']}`로 지정되어야 하며, 여기서 키는
    매개변수이고 값은 None(해당 매개변수를 절대 사용하지 않음을 의미) 또는
    매개변수에 대한 비활성화된 값의 목록입니다.

    예를 들어, 오래된 모델은 `'parallel_tool_calls'` 매개변수를 전혀
    지원하지 않을 수 있으며, 이 경우 `disabled_params={"parallel_tool_calls: None}`을 전달할 수 있습니다.

    매개변수가 비활성화되면 기본적으로 어떤 메서드에서도 사용되지 않습니다. 예를 들어
    `langchain_openai.chat_models.azure.AzureChatOpenAI.with_structured_output`에서.
    그러나 이것이 사용자가 호출 중에 직접 매개변수를 전달하는 것을 막지는 않습니다.

    기본적으로 `model_name="gpt-4o"`가 지정되지 않은 한
    `'parallel_tools_calls'`가 비활성화됩니다.
    """

    max_tokens: int | None = Field(default=None, alias="max_completion_tokens")  # type: ignore[assignment]
    """생성할 최대 토큰 수."""

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다."""
        return ["langchain", "chat_models", "azure_openai"]

    @property
    def lc_secrets(self) -> dict[str, str]:
        """비밀 환경 변수의 매핑을 가져옵니다."""
        return {
            "openai_api_key": "AZURE_OPENAI_API_KEY",
            "azure_ad_token": "AZURE_OPENAI_AD_TOKEN",
        }

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """클래스가 langchain에서 직렬화 가능한지 확인합니다."""
        return True

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """API 키와 Python 패키지가 환경에 존재하는지 검증합니다."""
        if self.n is not None and self.n < 1:
            msg = "n must be at least 1."
            raise ValueError(msg)
        if self.n is not None and self.n > 1 and self.streaming:
            msg = "n must be 1 when streaming."
            raise ValueError(msg)

        if self.disabled_params is None:
            # 2024-09-17 기준 'parallel_tool_calls' 매개변수는 gpt-4o에만 지원됩니다.
            if self.model_name and self.model_name == "gpt-4o":
                pass
            else:
                self.disabled_params = {"parallel_tool_calls": None}

        # 하위 호환성을 위해 OPENAI_ORGANIZATION 확인.
        self.openai_organization = (
            self.openai_organization
            or os.getenv("OPENAI_ORG_ID")
            or os.getenv("OPENAI_ORGANIZATION")
        )

        # 기본 base URL 및 클라이언트를 사용하는 경우 기본적으로 stream_usage 활성화
        if all(
            getattr(self, key, None) is None
            for key in (
                "stream_usage",
                "openai_proxy",
                "openai_api_base",
                "base_url",
                "client",
                "root_client",
                "async_client",
                "root_async_client",
                "http_client",
                "http_async_client",
            )
        ):
            self.stream_usage = True

        # 하위 호환성을 위해. openai v1 이전에는 azure_endpoint와
        # base_url(openai_api_base) 간에 구분이 없었습니다.
        openai_api_base = self.openai_api_base
        if openai_api_base and self.validate_base_url:
            if "/openai" not in openai_api_base:
                msg = (
                    "As of openai>=1.0.0, Azure endpoints should be specified via "
                    "the `azure_endpoint` param not `openai_api_base` "
                    "(or alias `base_url`)."
                )
                raise ValueError(msg)
            if self.deployment_name:
                msg = (
                    "As of openai>=1.0.0, if `azure_deployment` (or alias "
                    "`deployment_name`) is specified then "
                    "`base_url` (or alias `openai_api_base`) should not be. "
                    "If specifying `azure_deployment`/`deployment_name` then use "
                    "`azure_endpoint` instead of `base_url`.\n\n"
                    "For example, you could specify:\n\n"
                    'azure_endpoint="https://xxx.openai.azure.com/", '
                    'azure_deployment="my-deployment"\n\n'
                    "Or you can equivalently specify:\n\n"
                    'base_url="https://xxx.openai.azure.com/openai/deployments/my-deployment"'
                )
                raise ValueError(msg)
        client_params: dict = {
            "api_version": self.openai_api_version,
            "azure_endpoint": self.azure_endpoint,
            "azure_deployment": self.deployment_name,
            "api_key": (
                self.openai_api_key.get_secret_value() if self.openai_api_key else None
            ),
            "azure_ad_token": (
                self.azure_ad_token.get_secret_value() if self.azure_ad_token else None
            ),
            "azure_ad_token_provider": self.azure_ad_token_provider,
            "organization": self.openai_organization,
            "base_url": self.openai_api_base,
            "timeout": self.request_timeout,
            "default_headers": {
                **(self.default_headers or {}),
                "User-Agent": "langchain-partner-python-azure-openai",
            },
            "default_query": self.default_query,
        }
        if self.max_retries is not None:
            client_params["max_retries"] = self.max_retries

        if not self.client:
            sync_specific = {"http_client": self.http_client}
            self.root_client = openai.AzureOpenAI(**client_params, **sync_specific)  # type: ignore[arg-type]
            self.client = self.root_client.chat.completions
        if not self.async_client:
            async_specific = {"http_client": self.http_async_client}

            if self.azure_ad_async_token_provider:
                client_params["azure_ad_token_provider"] = (
                    self.azure_ad_async_token_provider
                )

            self.root_async_client = openai.AsyncAzureOpenAI(
                **client_params,
                **async_specific,  # type: ignore[arg-type]
            )
            self.async_client = self.root_async_client.chat.completions
        return self

    @property
    def _identifying_params(self) -> dict[str, Any]:
        """Get the identifying parameters."""
        return {
            "azure_deployment": self.deployment_name,
            **super()._identifying_params,
        }

    @property
    def _llm_type(self) -> str:
        return "azure-openai-chat"

    @property
    def lc_attributes(self) -> dict[str, Any]:
        """추적과 관련된 속성을 가져옵니다."""
        return {
            "openai_api_type": self.openai_api_type,
            "openai_api_version": self.openai_api_version,
        }

    @property
    def _default_params(self) -> dict[str, Any]:
        """Azure OpenAI API 호출을 위한 기본 매개변수를 가져옵니다."""
        params = super()._default_params
        if "max_tokens" in params:
            params["max_completion_tokens"] = params.pop("max_tokens")

        return params

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> LangSmithParams:
        """모델 호출에 사용되는 매개변수를 가져옵니다."""
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "azure"
        if self.model_name:
            if self.model_version and self.model_version not in self.model_name:
                params["ls_model_name"] = (
                    self.model_name + "-" + self.model_version.lstrip("-")
                )
            else:
                params["ls_model_name"] = self.model_name
        elif self.deployment_name:
            params["ls_model_name"] = self.deployment_name
        return params

    def _create_chat_result(
        self,
        response: dict | openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        chat_result = super()._create_chat_result(response, generation_info)

        if not isinstance(response, dict):
            response = response.model_dump()
        for res in response["choices"]:
            if res.get("finish_reason", None) == "content_filter":
                msg = (
                    "Azure has not provided the response due to a content filter "
                    "being triggered"
                )
                raise ValueError(msg)

        if "model" in response:
            model = response["model"]
            if self.model_version:
                model = f"{model}-{self.model_version}"

            chat_result.llm_output = chat_result.llm_output or {}
            chat_result.llm_output["model_name"] = model
        if "prompt_filter_results" in response:
            chat_result.llm_output = chat_result.llm_output or {}
            chat_result.llm_output["prompt_filter_results"] = response[
                "prompt_filter_results"
            ]
        for chat_gen, response_choice in zip(
            chat_result.generations, response["choices"], strict=False
        ):
            chat_gen.generation_info = chat_gen.generation_info or {}
            chat_gen.generation_info["content_filter_results"] = response_choice.get(
                "content_filter_results", {}
            )

        return chat_result

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        """Get the request payload, using deployment name for Azure Responses API."""
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)

        # For Azure Responses API, use deployment name instead of model name
        if (
            self._use_responses_api(payload)
            and not payload.get("model")
            and self.deployment_name
        ):
            payload["model"] = self.deployment_name

        return payload

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        """Route to Chat Completions or Responses API."""
        if self._use_responses_api({**kwargs, **self.model_kwargs}):
            return super()._stream_responses(*args, **kwargs)
        return super()._stream(*args, **kwargs)

    async def _astream(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Route to Chat Completions or Responses API."""
        if self._use_responses_api({**kwargs, **self.model_kwargs}):
            async for chunk in super()._astream_responses(*args, **kwargs):
                yield chunk
        else:
            async for chunk in super()._astream(*args, **kwargs):
                yield chunk

    def with_structured_output(
        self,
        schema: _DictOrPydanticClass | None = None,
        *,
        method: Literal["function_calling", "json_mode", "json_schema"] = "json_schema",
        include_raw: bool = False,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, _DictOrPydantic]:
        r"""주어진 스키마와 일치하도록 포맷된 출력을 반환하는 모델 래퍼.

        Args:
            schema: 출력 스키마. 다음 중 하나로 전달 가능합니다:

                - JSON 스키마,
                - `TypedDict` 클래스,
                - Pydantic 클래스,
                - 또는 OpenAI function/tool 스키마.

                `schema`가 Pydantic 클래스인 경우, 모델 출력은 해당 클래스의
                Pydantic 인스턴스가 되며, 모델이 생성한 필드는
                Pydantic 클래스에 의해 검증됩니다. 그렇지 않으면 모델 출력은
                dict가 되며 검증되지 않습니다.

                Pydantic 또는 `TypedDict` 클래스를 지정할 때 스키마 필드의
                타입과 설명을 올바르게 지정하는 방법에 대한 자세한 내용은
                `langchain_core.utils.function_calling.convert_to_openai_tool`을 참조하세요.

            method: 모델 생성을 제어하는 방법, 다음 중 하나:

                - `'json_schema'`:
                    OpenAI의 [Structured Output API](https://platform.openai.com/docs/guides/structured-outputs)를 사용합니다.
                    `'gpt-4o-mini'`, `'gpt-4o-2024-08-06'`, `'o1'` 및 이후
                    모델에서 지원됩니다.
                - `'function_calling'`:
                    OpenAI의 tool-calling(이전에는 function calling이라고 불림)
                    [API](https://platform.openai.com/docs/guides/function-calling)를 사용합니다
                - `'json_mode'`:
                    OpenAI의 [JSON mode](https://platform.openai.com/docs/guides/structured-outputs/json-mode)를 사용합니다.
                    JSON 모드를 사용하는 경우 출력을 원하는 스키마로 포맷하기 위한
                    지침을 모델 호출에 포함해야 합니다

                메서드 간의 차이점과 어떤 모델이 어떤 메서드를 지원하는지에 대한 자세한 내용은
                [여기](https://platform.openai.com/docs/guides/structured-outputs/function-calling-vs-response-format)를 참조하세요.

            include_raw:
                `False`인 경우 파싱된 구조화된 출력만 반환됩니다. 모델 출력
                파싱 중 오류가 발생하면 예외가 발생합니다. `True`인 경우
                원시 모델 응답(`BaseMessage`)과 파싱된 모델 응답이 모두 반환됩니다.
                출력 파싱 중 오류가 발생하면 캡처되어 함께 반환됩니다.

                최종 출력은 항상 `'raw'`, `'parsed'`, `'parsing_error'` 키를 가진
                `dict`입니다.
            strict:

                - True:
                    모델 출력이 스키마와 정확히 일치하도록 보장됩니다.
                    입력 스키마도 [지원되는 스키마](https://platform.openai.com/docs/guides/structured-outputs/supported-schemas?api-mode=responses#supported-schemas)에 따라 검증됩니다.
                - False:
                    입력 스키마가 검증되지 않으며 모델 출력도 검증되지
                    않습니다.
                - None:
                    `strict` 인자가 모델에 전달되지 않습니다.

                TypedDict 또는 JSON 스키마를 통해 스키마를 지정한 경우, `strict`는
                기본적으로 활성화되지 않습니다. 활성화하려면 `strict=True`를 전달하세요.

                !!! note
                    `strict`는 `method`가 `'json_schema'` 또는
                    `'function_calling'`인 경우에만 null이 아닐 수 있습니다.
            tools:
                채팅 모델에 바인딩할 도구 유사 객체의 목록. 다음이 필요합니다:

                - `method`가 `'json_schema'` (기본값).
                - `strict=True`
                - `include_raw=True`

                모델이 도구를 호출하도록 선택하면
                `'raw'`의 결과 `AIMessage`에 도구 호출이 포함됩니다.

                ??? example

                    ```python
                    from langchain.chat_models import init_chat_model
                    from pydantic import BaseModel


                    class ResponseSchema(BaseModel):
                        response: str


                    def get_weather(location: str) -> str:
                        \"\"\"Get weather at a location.\"\"\"
                        pass

                    model = init_chat_model("openai:gpt-4o-mini")

                    structured_model = model.with_structured_output(
                        ResponseSchema,
                        tools=[get_weather],
                        strict=True,
                        include_raw=True,
                    )

                    structured_model.invoke("What's the weather in Boston?")
                    ```

                    ```python
                    {
                        "raw": AIMessage(content="", tool_calls=[...], ...),
                        "parsing_error": None,
                        "parsed": None,
                    }
                    ```

            kwargs: 모델에 전달할 추가 키워드 인자.

        Returns:
            `langchain_core.language_models.chat.BaseChatModel`과 동일한 입력을 받는
                `Runnable`. `include_raw`가 `False`이고 `schema`가 Pydantic 클래스인 경우,
                `Runnable`은 `schema`의 인스턴스(즉, Pydantic 객체)를 출력합니다.
                그렇지 않고 `include_raw`가 `False`인 경우 `Runnable`은 `dict`를 출력합니다.

                `include_raw`가 `True`인 경우, `Runnable`은 다음 키를 가진 `dict`를 출력합니다:

                - `'raw'`: `BaseMessage`
                - `'parsed'`: 파싱 오류가 있었다면 `None`, 그렇지 않으면 위에서 설명한 대로
                    `schema`에 따라 타입이 결정됩니다.
                - `'parsing_error'`: `BaseException | None`

        !!! warning "0.3.0에서 동작 변경"
            `method` 기본값이 "function_calling"에서 "json_schema"로 변경되었습니다.

        !!! warning "0.3.12에서 동작 변경"
            `tools` 지원이 추가되었습니다.

        !!! warning "0.3.21에서 동작 변경"
            `kwargs`가 모델에 전달됩니다.

        ??? note "예시: `schema=Pydantic` 클래스, `method='json_schema'`, `include_raw=False`, `strict=True`"

            참고로, OpenAI는 `strict` = True인 경우 제공할 수 있는 스키마 타입에
            여러 제한 사항이 있습니다. Pydantic을 사용할 때 모델은
            Field 메타데이터(min/max 제약 조건 등)를 지정할 수 없으며 필드에
            기본값을 가질 수 없습니다.

            모든 제약 조건은 [여기](https://platform.openai.com/docs/guides/structured-outputs/supported-schemas)를 참조하세요.

            ```python
            from typing import Optional

            from langchain_openai import AzureChatOpenAI
            from pydantic import BaseModel, Field


            class AnswerWithJustification(BaseModel):
                '''An answer to the user question along with justification for the answer.'''

                answer: str
                justification: str | None = Field(
                    default=..., description="A justification for the answer."
                )


            model = AzureChatOpenAI(
                azure_deployment="...", model="gpt-4o", temperature=0
            )
            structured_model = model.with_structured_output(AnswerWithJustification)

            structured_model.invoke(
                "What weighs more a pound of bricks or a pound of feathers"
            )

            # -> AnswerWithJustification(
            #     answer='They weigh the same',
            #     justification='Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ.'
            # )
            ```

        ??? note "Example: `schema=Pydantic` class, `method='function_calling'`, `include_raw=False`, `strict=False`"

            ```python
            from typing import Optional

            from langchain_openai import AzureChatOpenAI
            from pydantic import BaseModel, Field


            class AnswerWithJustification(BaseModel):
                '''An answer to the user question along with justification for the answer.'''

                answer: str
                justification: str | None = Field(
                    default=..., description="A justification for the answer."
                )


            model = AzureChatOpenAI(
                azure_deployment="...", model="gpt-4o", temperature=0
            )
            structured_model = model.with_structured_output(
                AnswerWithJustification, method="function_calling"
            )

            structured_model.invoke(
                "What weighs more a pound of bricks or a pound of feathers"
            )

            # -> AnswerWithJustification(
            #     answer='They weigh the same',
            #     justification='Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ.'
            # )
            ```

        ??? note "Example: `schema=Pydantic` class, `method='json_schema'`, `include_raw=True`"

            ```python
            from langchain_openai import AzureChatOpenAI
            from pydantic import BaseModel


            class AnswerWithJustification(BaseModel):
                '''An answer to the user question along with justification for the answer.'''

                answer: str
                justification: str


            model = AzureChatOpenAI(
                azure_deployment="...", model="gpt-4o", temperature=0
            )
            structured_model = model.with_structured_output(
                AnswerWithJustification, include_raw=True
            )

            structured_model.invoke(
                "What weighs more a pound of bricks or a pound of feathers"
            )
            # -> {
            #     'raw': AIMessage(content='', additional_kwargs={'tool_calls': [{'id': 'call_Ao02pnFYXD6GN1yzc0uXPsvF', 'function': {'arguments': '{"answer":"They weigh the same.","justification":"Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ."}', 'name': 'AnswerWithJustification'}, 'type': 'function'}]}),
            #     'parsed': AnswerWithJustification(answer='They weigh the same.', justification='Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ.'),
            #     'parsing_error': None
            # }
            ```

        ??? note "Example: `schema=TypedDict` class, `method='json_schema'`, `include_raw=False`, `strict=False`"

            ```python
            from typing_extensions import Annotated, TypedDict

            from langchain_openai import AzureChatOpenAI


            class AnswerWithJustification(TypedDict):
                '''An answer to the user question along with justification for the answer.'''

                answer: str
                justification: Annotated[
                    str | None, None, "A justification for the answer."
                ]


            model = AzureChatOpenAI(
                azure_deployment="...", model="gpt-4o", temperature=0
            )
            structured_model = model.with_structured_output(AnswerWithJustification)

            structured_model.invoke(
                "What weighs more a pound of bricks or a pound of feathers"
            )
            # -> {
            #     'answer': 'They weigh the same',
            #     'justification': 'Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume and density of the two substances differ.'
            # }
            ```

        ??? note "Example: `schema=OpenAI` function schema, `method='json_schema'`, `include_raw=False`"

            ```python
            from langchain_openai import AzureChatOpenAI

            oai_schema = {
                'name': 'AnswerWithJustification',
                'description': 'An answer to the user question along with justification for the answer.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'answer': {'type': 'string'},
                        'justification': {'description': 'A justification for the answer.', 'type': 'string'}
                    },
                    'required': ['answer']
                }

                model = AzureChatOpenAI(
                    azure_deployment="...",
                    model="gpt-4o",
                    temperature=0,
                )
                structured_model = model.with_structured_output(oai_schema)

                structured_model.invoke(
                    "What weighs more a pound of bricks or a pound of feathers"
                )
                # -> {
                #     'answer': 'They weigh the same',
                #     'justification': 'Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume and density of the two substances differ.'
                # }
            ```

        ??? note "Example: `schema=Pydantic` class, `method='json_mode'`, `include_raw=True`"

            ```python
            from langchain_openai import AzureChatOpenAI
            from pydantic import BaseModel


            class AnswerWithJustification(BaseModel):
                answer: str
                justification: str


            model = AzureChatOpenAI(
                azure_deployment="...",
                model="gpt-4o",
                temperature=0,
            )
            structured_model = model.with_structured_output(
                AnswerWithJustification, method="json_mode", include_raw=True
            )

            structured_model.invoke(
                "Answer the following question. "
                "Make sure to return a JSON blob with keys 'answer' and 'justification'.\\n\\n"
                "What's heavier a pound of bricks or a pound of feathers?"
            )
            # -> {
            #     'raw': AIMessage(content='{\\n    "answer": "They are both the same weight.",\\n    "justification": "Both a pound of bricks and a pound of feathers weigh one pound. The difference lies in the volume and density of the materials, not the weight." \\n}'),
            #     'parsed': AnswerWithJustification(answer='They are both the same weight.', justification='Both a pound of bricks and a pound of feathers weigh one pound. The difference lies in the volume and density of the materials, not the weight.'),
            #     'parsing_error': None
            # }
            ```

        ??? note "Example: `schema=None`, `method='json_mode'`, `include_raw=True`"

            ```python
            structured_model = model.with_structured_output(
                method="json_mode", include_raw=True
            )

            structured_model.invoke(
                "Answer the following question. "
                "Make sure to return a JSON blob with keys 'answer' and 'justification'.\\n\\n"
                "What's heavier a pound of bricks or a pound of feathers?"
            )
            # -> {
            #     'raw': AIMessage(content='{\\n    "answer": "They are both the same weight.",\\n    "justification": "Both a pound of bricks and a pound of feathers weigh one pound. The difference lies in the volume and density of the materials, not the weight." \\n}'),
            #     'parsed': {
            #         'answer': 'They are both the same weight.',
            #         'justification': 'Both a pound of bricks and a pound of feathers weigh one pound. The difference lies in the volume and density of the materials, not the weight.'
            #     },
            #     'parsing_error': None
            # }
            ```

        """  # noqa: E501
        return super().with_structured_output(
            schema, method=method, include_raw=include_raw, strict=strict, **kwargs
        )
