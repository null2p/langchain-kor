"""Azure OpenAI 대규모 언어 모델. 채팅 모델과 혼동하지 마세요."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

import openai
from langchain_core.language_models import LangSmithParams
from langchain_core.utils import from_env, secret_from_env
from pydantic import Field, SecretStr, model_validator
from typing_extensions import Self

from langchain_openai.llms.base import BaseOpenAI

logger = logging.getLogger(__name__)


class AzureOpenAI(BaseOpenAI):
    """Azure 전용 OpenAI 대규모 언어 모델.

    사용하려면 `openai` 파이썬 패키지가 설치되어 있어야 하며,
    환경 변수 `OPENAI_API_KEY`에 API 키가 설정되어 있어야 합니다.

    openai.create 호출에 전달할 수 있는 모든 매개변수는 이 클래스에 명시적으로
    저장되지 않더라도 전달할 수 있습니다.

    Example:
        ```python
        from langchain_openai import AzureOpenAI

        openai = AzureOpenAI(model_name="gpt-3.5-turbo-instruct")
        ```
    """

    azure_endpoint: str | None = Field(
        default_factory=from_env("AZURE_OPENAI_ENDPOINT", default=None)
    )
    """리소스를 포함한 Azure 엔드포인트.

        제공되지 않으면 환경 변수 `AZURE_OPENAI_ENDPOINT`에서 자동으로 추론됩니다.

        Example: `'https://example-resource.azure.openai.com/'`
    """
    deployment_name: str | None = Field(default=None, alias="azure_deployment")
    """모델 배포.

        제공되면 기본 클라이언트 URL에 `/deployments/{azure_deployment}`를 포함하도록 설정됩니다.

        !!! note
            이는 배포가 아닌 엔드포인트를 사용할 수 없음을 의미합니다.

    """
    openai_api_version: str | None = Field(
        alias="api_version",
        default_factory=from_env("OPENAI_API_VERSION", default=None),
    )
    """제공되지 않으면 환경 변수 `OPENAI_API_VERSION`에서 자동으로 추론됩니다."""
    # 하위 호환성을 위해 OPENAI_KEY를 확인합니다.
    # TODO: Azure 자격 증명의 다른 형식을 사용할 때 발생할 수 있는 충돌을 피하기 위해
    # OPENAI_API_KEY 지원을 제거합니다.
    openai_api_key: SecretStr | None = Field(
        alias="api_key",
        default_factory=secret_from_env(
            ["AZURE_OPENAI_API_KEY", "OPENAI_API_KEY"], default=None
        ),
    )
    azure_ad_token: SecretStr | None = Field(
        default_factory=secret_from_env("AZURE_OPENAI_AD_TOKEN", default=None)
    )
    """Azure Active Directory 토큰.

        제공되지 않으면 환경 변수 `AZURE_OPENAI_AD_TOKEN`에서 자동으로 추론됩니다.

        `자세한 내용은 이 페이지를 참조하세요 <https://www.microsoft.com/en-us/security/business/identity-access/microsoft-entra-id>.`__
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
    """레거시, `openai<1.0.0` 지원용."""
    validate_base_url: bool = True
    """하위 호환성을 위해. 레거시 값 openai_api_base가 전달된 경우, base_url인지
        azure_endpoint인지 추론하고 그에 따라 업데이트를 시도합니다.
    """

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다."""
        return ["langchain", "llms", "openai"]

    @property
    def lc_secrets(self) -> dict[str, str]:
        """비밀 키의 환경 변수 매핑."""
        return {
            "openai_api_key": "AZURE_OPENAI_API_KEY",
            "azure_ad_token": "AZURE_OPENAI_AD_TOKEN",
        }

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 모델을 LangChain에서 직렬화할 수 있는지 반환합니다."""
        return True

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
        # 하위 호환성을 위해. openai v1 이전에는 azure_endpoint와
        # base_url (openai_api_base) 간에 구분이 없었습니다.
        openai_api_base = self.openai_api_base
        if openai_api_base and self.validate_base_url:
            if "/openai" not in openai_api_base:
                self.openai_api_base = (
                    cast(str, self.openai_api_base).rstrip("/") + "/openai"
                )
                msg = (
                    "As of openai>=1.0.0, Azure endpoints should be specified via "
                    "the `azure_endpoint` param not `openai_api_base` "
                    "(or alias `base_url`)."
                )
                raise ValueError(msg)
            if self.deployment_name:
                msg = (
                    "As of openai>=1.0.0, if `deployment_name` (or alias "
                    "`azure_deployment`) is specified then "
                    "`openai_api_base` (or alias `base_url`) should not be. "
                    "Instead use `deployment_name` (or alias `azure_deployment`) "
                    "and `azure_endpoint`."
                )
                raise ValueError(msg)
                self.deployment_name = None
        client_params: dict = {
            "api_version": self.openai_api_version,
            "azure_endpoint": self.azure_endpoint,
            "azure_deployment": self.deployment_name,
            "api_key": self.openai_api_key.get_secret_value()
            if self.openai_api_key
            else None,
            "azure_ad_token": self.azure_ad_token.get_secret_value()
            if self.azure_ad_token
            else None,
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
            sync_specific = {"http_client": self.http_client}
            self.client = openai.AzureOpenAI(
                **client_params,
                **sync_specific,  # type: ignore[arg-type]
            ).completions
        if not self.async_client:
            async_specific = {"http_client": self.http_async_client}

            if self.azure_ad_async_token_provider:
                client_params["azure_ad_token_provider"] = (
                    self.azure_ad_async_token_provider
                )

            self.async_client = openai.AsyncAzureOpenAI(
                **client_params,
                **async_specific,  # type: ignore[arg-type]
            ).completions

        return self

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {
            "deployment_name": self.deployment_name,
            **super()._identifying_params,
        }

    @property
    def _invocation_params(self) -> dict[str, Any]:
        openai_params = {"model": self.deployment_name}
        return {**openai_params, **super()._invocation_params}

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> LangSmithParams:
        """추적을 위한 표준 매개변수를 가져옵니다."""
        params = super()._get_ls_params(stop=stop, **kwargs)
        invocation_params = self._invocation_params
        params["ls_provider"] = "azure"
        if model_name := invocation_params.get("model"):
            params["ls_model_name"] = model_name
        return params

    @property
    def _llm_type(self) -> str:
        """llm의 타입을 반환합니다."""
        return "azure"

    @property
    def lc_attributes(self) -> dict[str, Any]:
        """추적과 관련된 속성."""
        return {
            "openai_api_type": self.openai_api_type,
            "openai_api_version": self.openai_api_version,
        }
