"""임베딩을 위한 팩토리 함수입니다."""

import functools
from importlib import util
from typing import Any

from langchain_core.embeddings import Embeddings

_SUPPORTED_PROVIDERS = {
    "azure_openai": "langchain_openai",
    "bedrock": "langchain_aws",
    "cohere": "langchain_cohere",
    "google_vertexai": "langchain_google_vertexai",
    "huggingface": "langchain_huggingface",
    "mistralai": "langchain_mistralai",
    "ollama": "langchain_ollama",
    "openai": "langchain_openai",
}


def _get_provider_list() -> str:
    """제공자와 해당 패키지의 형식화된 목록을 가져옵니다."""
    return "\n".join(f"  - {p}: {pkg.replace('_', '-')}" for p, pkg in _SUPPORTED_PROVIDERS.items())


def _parse_model_string(model_name: str) -> tuple[str, str]:
    """모델 문자열을 제공자와 모델 이름 구성 요소로 파싱합니다.

    모델 문자열은 'provider:model-name' 형식이어야 하며, provider는
    지원되는 제공자 중 하나여야 합니다.

    Args:
        model_name: 'provider:model-name' 형식의 모델 문자열

    Returns:
        (provider, model_name)의 튜플

    ```python
    _parse_model_string("openai:text-embedding-3-small")
    # Returns: ("openai", "text-embedding-3-small")

    _parse_model_string("bedrock:amazon.titan-embed-text-v1")
    # Returns: ("bedrock", "amazon.titan-embed-text-v1")
    ```

    Raises:
        ValueError: 모델 문자열이 올바른 형식이 아니거나
            제공자가 지원되지 않는 경우

    """
    if ":" not in model_name:
        providers = _SUPPORTED_PROVIDERS
        msg = (
            f"잘못된 모델 형식 '{model_name}'.\n"
            f"모델 이름은 'provider:model-name' 형식이어야 합니다\n"
            f"유효한 모델 문자열의 예:\n"
            f"  - openai:text-embedding-3-small\n"
            f"  - bedrock:amazon.titan-embed-text-v1\n"
            f"  - cohere:embed-english-v3.0\n"
            f"지원되는 제공자: {providers}"
        )
        raise ValueError(msg)

    provider, model = model_name.split(":", 1)
    provider = provider.lower().strip()
    model = model.strip()

    if provider not in _SUPPORTED_PROVIDERS:
        msg = (
            f"제공자 '{provider}'는 지원되지 않습니다.\n"
            f"지원되는 제공자 및 필요한 패키지:\n"
            f"{_get_provider_list()}"
        )
        raise ValueError(msg)
    if not model:
        msg = "모델 이름은 비어 있을 수 없습니다"
        raise ValueError(msg)
    return provider, model


def _infer_model_and_provider(
    model: str,
    *,
    provider: str | None = None,
) -> tuple[str, str]:
    if not model.strip():
        msg = "모델 이름은 비어 있을 수 없습니다"
        raise ValueError(msg)
    if provider is None and ":" in model:
        provider, model_name = _parse_model_string(model)
    else:
        model_name = model

    if not provider:
        providers = _SUPPORTED_PROVIDERS
        msg = (
            "다음 중 하나를 지정해야 합니다:\n"
            "1. 'provider:model-name' 형식의 모델 문자열\n"
            "   예: 'openai:text-embedding-3-small'\n"
            "2. 또는 다음 중에서 명시적으로 provider를 설정: "
            f"{providers}"
        )
        raise ValueError(msg)

    if provider not in _SUPPORTED_PROVIDERS:
        msg = (
            f"제공자 '{provider}'는 지원되지 않습니다.\n"
            f"지원되는 제공자 및 필요한 패키지:\n"
            f"{_get_provider_list()}"
        )
        raise ValueError(msg)
    return provider, model_name


@functools.lru_cache(maxsize=len(_SUPPORTED_PROVIDERS))
def _check_pkg(pkg: str) -> None:
    """패키지가 설치되어 있는지 확인합니다."""
    if not util.find_spec(pkg):
        msg = f"{pkg} 파이썬 패키지를 임포트할 수 없습니다. `pip install {pkg}`를 사용하여 설치해주세요"
        raise ImportError(msg)


def init_embeddings(
    model: str,
    *,
    provider: str | None = None,
    **kwargs: Any,
) -> Embeddings:
    """모델 이름과 선택적 제공자로부터 임베딩 모델을 초기화합니다.

    !!! note
        모델 제공자에 대한 통합 패키지가 설치되어 있어야 합니다.

    Args:
        model: 사용할 모델의 이름입니다.

            다음 중 하나일 수 있습니다:

            - `"openai:text-embedding-3-small"`과 같은 모델 문자열
            - 제공자가 별도로 지정되거나 추론될 수 있는 경우 모델 이름만

            `provider` 인자 설명에서 지원되는 제공자를 참조하세요.
        provider: 선택적 명시적 제공자 이름입니다. 지정하지 않으면 `model` 인자의
            모델 문자열에서 파싱을 시도합니다.

            지원되는 제공자:

            - `openai`                  -> [`langchain-openai`](https://docs.langchain.com/oss/python/integrations/providers/openai)
            - `azure_openai`            -> [`langchain-openai`](https://docs.langchain.com/oss/python/integrations/providers/openai)
            - `bedrock`                 -> [`langchain-aws`](https://docs.langchain.com/oss/python/integrations/providers/aws)
            - `cohere`                  -> [`langchain-cohere`](https://docs.langchain.com/oss/python/integrations/providers/cohere)
            - `google_vertexai`         -> [`langchain-google-vertexai`](https://docs.langchain.com/oss/python/integrations/providers/google)
            - `huggingface`             -> [`langchain-huggingface`](https://docs.langchain.com/oss/python/integrations/providers/huggingface)
            - `mistraiai`               -> [`langchain-mistralai`](https://docs.langchain.com/oss/python/integrations/providers/mistralai)
            - `ollama`                  -> [`langchain-ollama`](https://docs.langchain.com/oss/python/integrations/providers/ollama)

        **kwargs: 임베딩 모델에 전달되는 추가 모델별 매개변수입니다.
            이는 제공자마다 다르며, 자세한 내용은 제공자별 문서를 참조하세요.

    Returns:
        텍스트에 대한 임베딩을 생성할 수 있는 `Embeddings` 인스턴스입니다.

    Raises:
        ValueError: 모델 제공자가 지원되지 않거나 확인할 수 없는 경우
        ImportError: 필요한 제공자 패키지가 설치되지 않은 경우

    ???+ note "사용 예시"

        ```python
        # 모델 문자열 사용
        model = init_embeddings("openai:text-embedding-3-small")
        model.embed_query("Hello, world!")

        # 명시적 제공자 사용
        model = init_embeddings(model="text-embedding-3-small", provider="openai")
        model.embed_documents(["Hello, world!", "Goodbye, world!"])

        # 추가 매개변수 사용
        model = init_embeddings("openai:text-embedding-3-small", api_key="sk-...")
        ```

    !!! version-added "버전 0.3.9에서 추가됨"

    """
    if not model:
        providers = _SUPPORTED_PROVIDERS.keys()
        msg = f"모델 이름을 지정해야 합니다. 지원되는 제공자는: {', '.join(providers)}"
        raise ValueError(msg)

    provider, model_name = _infer_model_and_provider(model, provider=provider)
    pkg = _SUPPORTED_PROVIDERS[provider]
    _check_pkg(pkg)

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model_name, **kwargs)
    if provider == "azure_openai":
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(model=model_name, **kwargs)
    if provider == "google_vertexai":
        from langchain_google_vertexai import VertexAIEmbeddings

        return VertexAIEmbeddings(model=model_name, **kwargs)
    if provider == "bedrock":
        from langchain_aws import BedrockEmbeddings

        return BedrockEmbeddings(model_id=model_name, **kwargs)
    if provider == "cohere":
        from langchain_cohere import CohereEmbeddings

        return CohereEmbeddings(model=model_name, **kwargs)
    if provider == "mistralai":
        from langchain_mistralai import MistralAIEmbeddings

        return MistralAIEmbeddings(model=model_name, **kwargs)
    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=model_name, **kwargs)
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=model_name, **kwargs)
    msg = (
        f"제공자 '{provider}'는 지원되지 않습니다.\n"
        f"지원되는 제공자 및 필요한 패키지:\n"
        f"{_get_provider_list()}"
    )
    raise ValueError(msg)


__all__ = [
    "Embeddings",  # 이전 버전과의 호환성을 위함
    "init_embeddings",
]
