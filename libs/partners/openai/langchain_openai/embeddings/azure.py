"""Azure OpenAI 임베딩 래퍼."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import cast

import openai
from langchain_core.utils import from_env, secret_from_env
from pydantic import Field, SecretStr, model_validator
from typing_extensions import Self

from langchain_openai.embeddings.base import OpenAIEmbeddings


class AzureOpenAIEmbeddings(OpenAIEmbeddings):  # type: ignore[override]
    """AzureOpenAI 임베딩 모델 통합.

    설정:
        AzureOpenAI 임베딩 모델에 액세스하려면 Azure 계정을 만들고,
        API 키를 받고, `langchain-openai` 통합 패키지를 설치해야 합니다.

        Azure OpenAI 인스턴스가 배포되어 있어야 합니다.
        이 [가이드](https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/create-resource?pivots=web-portal)를
        따라 Azure Portal에서 버전을 배포할 수 있습니다.

        인스턴스가 실행되면 인스턴스의 이름과 키를 가지고 있는지 확인하세요.
        키는 Azure Portal의 인스턴스 "Keys and Endpoint" 섹션에서 찾을 수 있습니다.

        ```bash
        pip install -U langchain_openai

        # 환경 변수 설정 (또는 모델에 직접 전달)
        export AZURE_OPENAI_API_KEY="your-api-key"
        export AZURE_OPENAI_ENDPOINT="https://<your-endpoint>.openai.azure.com/"
        export AZURE_OPENAI_API_VERSION="2024-02-01"
        ```

    주요 초기화 인자 — completion 매개변수:
        model:
            사용할 `AzureOpenAI` 모델의 이름.
        dimensions:
            임베딩의 차원 수. 기본 모델이 지원하는 경우에만 지정할 수 있습니다.

    지원되는 init 인자 및 설명의 전체 목록은 params 섹션을 참조하세요.

    인스턴스화:
        ```python
        from langchain_openai import AzureOpenAIEmbeddings

        embeddings = AzureOpenAIEmbeddings(
            model="text-embedding-3-large"
            # dimensions: int | None = None, # 새로운 text-embedding-3 모델로 차원 지정 가능
            # azure_endpoint="https://<your-endpoint>.openai.azure.com/", 제공되지 않으면 환경 변수 AZURE_OPENAI_ENDPOINT를 읽습니다
            # api_key=... # API 키를 직접 제공 가능. 없으면 환경 변수 AZURE_OPENAI_API_KEY를 읽습니다
            # openai_api_version=..., # 제공되지 않으면 환경 변수 AZURE_OPENAI_API_VERSION을 읽습니다
        )
        ```

    단일 텍스트 임베드:
        ```python
        input_text = "The meaning of life is 42"
        vector = embed.embed_query(input_text)
        print(vector[:3])
        ```
        ```python
        [-0.024603435769677162, -0.007543657906353474, 0.0039630369283258915]
        ```

    여러 텍스트 임베드:
        ```python
        input_texts = ["Document 1...", "Document 2..."]
        vectors = embed.embed_documents(input_texts)
        print(len(vectors))
        # 첫 번째 벡터의 처음 3개 좌표
        print(vectors[0][:3])
        ```
        ```python
        2
        [-0.024603435769677162, -0.007543657906353474, 0.0039630369283258915]
        ```

    비동기:
        ```python
        vector = await embed.aembed_query(input_text)
        print(vector[:3])

        # 여러 개:
        # await embed.aembed_documents(input_texts)
        ```
        ```python
        [-0.009100092574954033, 0.005071679595857859, -0.0029193938244134188]
        ```
    """  # noqa: E501

    azure_endpoint: str | None = Field(
        default_factory=from_env("AZURE_OPENAI_ENDPOINT", default=None)
    )
    """리소스를 포함한 Azure 엔드포인트.

        제공되지 않으면 환경 변수 `AZURE_OPENAI_ENDPOINT`에서 자동으로 추론됩니다.

        예시: `https://example-resource.azure.openai.com/`
    """
    deployment: str | None = Field(default=None, alias="azure_deployment")
    """모델 배포.

        제공되면 기본 클라이언트 URL을 `/deployments/{azure_deployment}`를 포함하도록 설정합니다.

        !!! note
            이는 배포가 아닌 엔드포인트를 사용할 수 없음을 의미합니다.

    """
    # 하위 호환성을 위해 OPENAI_KEY를 확인합니다.
    # TODO: Azure 자격 증명의 다른 형식을 사용할 때 발생할 수 있는 충돌을 피하기 위해
    # OPENAI_API_KEY 지원을 제거합니다.
    openai_api_key: SecretStr | None = Field(
        alias="api_key",
        default_factory=secret_from_env(
            ["AZURE_OPENAI_API_KEY", "OPENAI_API_KEY"], default=None
        ),
    )
    """제공되지 않으면 환경 변수 `AZURE_OPENAI_API_KEY`에서 자동으로 추론됩니다."""
    openai_api_version: str | None = Field(
        default_factory=from_env("OPENAI_API_VERSION", default="2023-05-15"),
        alias="api_version",
    )
    """제공되지 않으면 환경 변수 `OPENAI_API_VERSION`에서 자동으로 추론됩니다.

    환경 변수 `OPENAI_API_VERSION`이 설정되지 않은 경우 기본적으로 `'2023-05-15'`로 설정됩니다.
    """
    azure_ad_token: SecretStr | None = Field(
        default_factory=secret_from_env("AZURE_OPENAI_AD_TOKEN", default=None)
    )
    """Azure Active Directory 토큰.

        제공되지 않으면 환경 변수 `AZURE_OPENAI_AD_TOKEN`에서 자동으로 추론됩니다.

        [자세한 내용은 이 페이지를 참조하세요.](https://www.microsoft.com/en-us/security/business/identity-access/microsoft-entra-id)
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
    openai_api_type: str | None = Field(
        default_factory=from_env("OPENAI_API_TYPE", default="azure")
    )
    validate_base_url: bool = True
    chunk_size: int = 2048
    """각 배치에서 임베드할 텍스트의 최대 수"""

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """환경에 api key와 python 패키지가 존재하는지 검증합니다."""
        # 하위 호환성을 위해. openai v1 이전에는
        # azure_endpoint와 base_url (openai_api_base) 간에 구분이 없었습니다.
        openai_api_base = self.openai_api_base
        if openai_api_base and self.validate_base_url:
            # azure_endpoint가 제공되지 않은 경우에만 openai_api_base를 검증합니다
            if not self.azure_endpoint and "/openai" not in openai_api_base:
                self.openai_api_base = cast(str, self.openai_api_base) + "/openai"
                msg = (
                    "As of openai>=1.0.0, Azure endpoints should be specified via "
                    "the `azure_endpoint` param not `openai_api_base` "
                    "(or alias `base_url`). "
                )
                raise ValueError(msg)
            if self.deployment:
                msg = (
                    "As of openai>=1.0.0, if `deployment` (or alias "
                    "`azure_deployment`) is specified then "
                    "`openai_api_base` (or alias `base_url`) should not be. "
                    "Instead use `deployment` (or alias `azure_deployment`) "
                    "and `azure_endpoint`."
                )
                raise ValueError(msg)
        client_params: dict = {
            "api_version": self.openai_api_version,
            "azure_endpoint": self.azure_endpoint,
            "azure_deployment": self.deployment,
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
            "max_retries": self.max_retries,
            "default_headers": {
                **(self.default_headers or {}),
                "User-Agent": "langchain-partner-python-azure-openai",
            },
            "default_query": self.default_query,
        }
        if not self.client:
            sync_specific: dict = {"http_client": self.http_client}
            self.client = openai.AzureOpenAI(
                **client_params,  # type: ignore[arg-type]
                **sync_specific,
            ).embeddings
        if not self.async_client:
            async_specific: dict = {"http_client": self.http_async_client}

            if self.azure_ad_async_token_provider:
                client_params["azure_ad_token_provider"] = (
                    self.azure_ad_async_token_provider
                )

            self.async_client = openai.AsyncAzureOpenAI(
                **client_params,  # type: ignore[arg-type]
                **async_specific,
            ).embeddings
        return self

    @property
    def _llm_type(self) -> str:
        return "azure-openai-chat"
