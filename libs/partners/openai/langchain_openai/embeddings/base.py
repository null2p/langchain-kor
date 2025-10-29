"""OpenAI 임베딩을 위한 기본 클래스."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any, Literal, cast

import openai
import tiktoken
from langchain_core.embeddings import Embeddings
from langchain_core.runnables.config import run_in_executor
from langchain_core.utils import from_env, get_pydantic_field_names, secret_from_env
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Self

from langchain_openai.chat_models._client_utils import _resolve_sync_and_async_api_keys

logger = logging.getLogger(__name__)


def _process_batched_chunked_embeddings(
    num_texts: int,
    tokens: list[list[int] | str],
    batched_embeddings: list[list[float]],
    indices: list[int],
    skip_empty: bool,
) -> list[list[float] | None]:
    # for each text, this is the list of embeddings (list of list of floats)
    # corresponding to the chunks of the text
    results: list[list[list[float]]] = [[] for _ in range(num_texts)]

    # for each text, this is the token length of each chunk
    # for transformers tokenization, this is the string length
    # for tiktoken, this is the number of tokens
    num_tokens_in_batch: list[list[int]] = [[] for _ in range(num_texts)]

    for i in range(len(indices)):
        if skip_empty and len(batched_embeddings[i]) == 1:
            continue
        results[indices[i]].append(batched_embeddings[i])
        num_tokens_in_batch[indices[i]].append(len(tokens[i]))

    # for each text, this is the final embedding
    embeddings: list[list[float] | None] = []
    for i in range(num_texts):
        # an embedding for each chunk
        _result: list[list[float]] = results[i]

        if len(_result) == 0:
            # this will be populated with the embedding of an empty string
            # in the sync or async code calling this
            embeddings.append(None)
            continue

        if len(_result) == 1:
            # if only one embedding was produced, use it
            embeddings.append(_result[0])
            continue

        # else we need to weighted average
        # should be same as
        # average = np.average(_result, axis=0, weights=num_tokens_in_batch[i])
        total_weight = sum(num_tokens_in_batch[i])
        average = [
            sum(
                val * weight
                for val, weight in zip(embedding, num_tokens_in_batch[i], strict=False)
            )
            / total_weight
            for embedding in zip(*_result, strict=False)
        ]

        # should be same as
        # embeddings.append((average / np.linalg.norm(average)).tolist())
        magnitude = sum(val**2 for val in average) ** 0.5
        embeddings.append([val / magnitude for val in average])

    return embeddings


class OpenAIEmbeddings(BaseModel, Embeddings):
    """OpenAI 임베딩 모델 통합.

    설정:
        `langchain_openai`를 설치하고 환경 변수 `OPENAI_API_KEY`를 설정하세요.

        ```bash
        pip install -U langchain_openai
        export OPENAI_API_KEY="your-api-key"
        ```

    주요 초기화 인자 — 임베딩 매개변수:
        model:
            사용할 OpenAI 모델의 이름.
        dimensions:
            결과 출력 임베딩이 가져야 하는 차원 수.
            `'text-embedding-3'` 및 이후 모델에서만 지원됩니다.

    주요 초기화 인자 — 클라이언트 매개변수:
        api_key:
            OpenAI API 키.
        organization:
            OpenAI 조직 ID. 전달되지 않으면 환경 변수
            `OPENAI_ORG_ID`에서 읽습니다.
        max_retries:
            생성 시 수행할 최대 재시도 횟수.
        request_timeout:
            OpenAI completion API 요청에 대한 타임아웃

    지원되는 init 인자 및 설명의 전체 목록은 params 섹션을 참조하세요.

    인스턴스화:
        ```python
        from langchain_openai import OpenAIEmbeddings

        embed = OpenAIEmbeddings(
            model="text-embedding-3-large"
            # `text-embedding-3` 클래스의
            # 모델을 사용하면 반환받을
            # 임베딩의 크기를 지정할 수 있습니다.
            # dimensions=1024
        )
        ```

    단일 텍스트 임베드:
        ```python
        input_text = "The meaning of life is 42"
        vector = embeddings.embed_query("hello")
        print(vector[:3])
        ```
        ```python
        [-0.024603435769677162, -0.007543657906353474, 0.0039630369283258915]
        ```

    여러 텍스트 임베드:
        ```python
        vectors = embeddings.embed_documents(["hello", "goodbye"])
        # 처음 3개 좌표만 표시
        print(len(vectors))
        print(vectors[0][:3])
        ```
        ```python
        2
        [-0.024603435769677162, -0.007543657906353474, 0.0039630369283258915]
        ```

    비동기:
        ```python
        await embed.aembed_query(input_text)
        print(vector[:3])

        # 여러 개:
        # await embed.aembed_documents(input_texts)
        ```
        ```python
        [-0.009100092574954033, 0.005071679595857859, -0.0029193938244134188]
        ```
    """

    client: Any = Field(default=None, exclude=True)  #: :meta private:
    async_client: Any = Field(default=None, exclude=True)  #: :meta private:
    model: str = "text-embedding-ada-002"
    dimensions: int | None = None
    """결과 출력 임베딩이 가져야 하는 차원 수.

    `text-embedding-3` 및 이후 모델에서만 지원됩니다.
    """
    # Azure OpenAI Service 사용자 정의 배포 이름을 지원하기 위해
    deployment: str | None = model
    # TODO: AzureOpenAIEmbeddings로 이동.
    openai_api_version: str | None = Field(
        default_factory=from_env("OPENAI_API_VERSION", default=None),
        alias="api_version",
    )
    """제공되지 않으면 환경 변수 `OPENAI_API_VERSION`에서 자동으로 추론됩니다."""
    # Azure OpenAI Service 사용자 정의 엔드포인트를 지원하기 위해
    openai_api_base: str | None = Field(
        alias="base_url", default_factory=from_env("OPENAI_API_BASE", default=None)
    )
    """API 요청을 위한 기본 URL 경로입니다. 프록시나 서비스 에뮬레이터를 사용하지 않는 경우
        비워두세요."""
    # Azure OpenAI Service 사용자 정의 엔드포인트를 지원하기 위해
    openai_api_type: str | None = Field(
        default_factory=from_env("OPENAI_API_TYPE", default=None)
    )
    # OpenAI를 위한 명시적 프록시를 지원하기 위해
    openai_proxy: str | None = Field(
        default_factory=from_env("OPENAI_PROXY", default=None)
    )
    embedding_ctx_length: int = 8191
    """한 번에 임베드할 최대 토큰 수."""
    openai_api_key: (
        SecretStr | None | Callable[[], str] | Callable[[], Awaitable[str]]
    ) = Field(
        alias="api_key", default_factory=secret_from_env("OPENAI_API_KEY", default=None)
    )
    """제공되지 않으면 환경 변수 `OPENAI_API_KEY`에서 자동으로 추론됩니다."""
    openai_organization: str | None = Field(
        alias="organization",
        default_factory=from_env(
            ["OPENAI_ORG_ID", "OPENAI_ORGANIZATION"], default=None
        ),
    )
    """제공되지 않으면 환경 변수 `OPENAI_ORG_ID`에서 자동으로 추론됩니다."""
    allowed_special: Literal["all"] | set[str] | None = None
    disallowed_special: Literal["all"] | set[str] | Sequence[str] | None = None
    chunk_size: int = 1000
    """각 배치에서 임베드할 텍스트의 최대 수"""
    max_retries: int = 2
    """생성 시 수행할 최대 재시도 횟수."""
    request_timeout: float | tuple[float, float] | Any | None = Field(
        default=None, alias="timeout"
    )
    """OpenAI completion API 요청에 대한 타임아웃. float, `httpx.Timeout` 또는
    None이 될 수 있습니다."""
    headers: Any = None
    tiktoken_enabled: bool = True
    """비 OpenAI 구현 임베딩 API의 경우 이를 False로 설정하세요, 예:
    `text-generation-webui`용 `--extensions openai` 확장"""
    tiktoken_model_name: str | None = None
    """이 클래스를 사용할 때 tiktoken에 전달할 모델 이름.
    Tiktoken은 문서의 토큰 수를 세어 특정 한도 이하로 제한하는 데 사용됩니다.
    기본적으로 None으로 설정되면 임베딩 모델 이름과 동일합니다. 그러나
    tiktoken이 지원하지 않는 모델 이름으로 이 Embedding 클래스를 사용하려는
    경우가 있을 수 있습니다. 여기에는 Azure 임베딩을 사용하거나 OpenAI와 유사한
    API를 제공하지만 다른 모델을 사용하는 많은 모델 제공자 중 하나를 사용할 때가
    포함됩니다. 이러한 경우 tiktoken이 호출될 때 오류가 발생하지 않도록 여기에서
    사용할 모델 이름을 지정할 수 있습니다."""
    show_progress_bar: bool = False
    """임베딩 시 진행률 표시줄을 표시할지 여부."""
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    """명시적으로 지정되지 않은 `create` 호출에 유효한 모든 모델 매개변수를 보유합니다."""
    skip_empty: bool = False
    """임베딩 시 빈 문자열을 건너뛸지 아니면 오류를 발생시킬지 여부."""
    default_headers: Mapping[str, str] | None = None
    default_query: Mapping[str, object] | None = None
    # 사용자 정의 httpx 클라이언트를 구성합니다. 자세한 내용은
    # [httpx 문서](https://www.python-httpx.org/api/#client)를 참조하세요.
    retry_min_seconds: int = 4
    """재시도 간 대기할 최소 초 수"""
    retry_max_seconds: int = 20
    """재시도 간 대기할 최대 초 수"""
    http_client: Any | None = None
    """선택적 `httpx.Client`. 동기 호출에만 사용됩니다. 비동기 호출을 위한
        사용자 정의 클라이언트를 원하는 경우 `http_async_client`도 지정해야 합니다.
    """
    http_async_client: Any | None = None
    """선택적 `httpx.AsyncClient`. 비동기 호출에만 사용됩니다. 동기 호출을 위한
        사용자 정의 클라이언트를 원하는 경우 `http_client`도 지정해야 합니다."""
    check_embedding_ctx_length: bool = True
    """입력의 토큰 길이를 확인하고 embedding_ctx_length보다 긴 입력을 자동으로
        분할할지 여부."""

    model_config = ConfigDict(
        extra="forbid", populate_by_name=True, protected_namespaces=()
    )

    @model_validator(mode="before")
    @classmethod
    def build_extra(cls, values: dict[str, Any]) -> Any:
        """전달된 추가 매개변수에서 추가 kwargs를 빌드합니다."""
        all_required_field_names = get_pydantic_field_names(cls)
        extra = values.get("model_kwargs", {})
        for field_name in list(values):
            if field_name in extra:
                msg = f"Found {field_name} supplied twice."
                raise ValueError(msg)
            if field_name not in all_required_field_names:
                warnings.warn(
                    f"""WARNING! {field_name} is not default parameter.
                    {field_name} was transferred to model_kwargs.
                    Please confirm that {field_name} is what you intended."""
                )
                extra[field_name] = values.pop(field_name)

        invalid_model_kwargs = all_required_field_names.intersection(extra.keys())
        if invalid_model_kwargs:
            msg = (
                f"Parameters {invalid_model_kwargs} should be specified explicitly. "
                f"Instead they were passed in as part of `model_kwargs` parameter."
            )
            raise ValueError(msg)

        values["model_kwargs"] = extra
        return values

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """환경에 api key와 python 패키지가 존재하는지 검증합니다."""
        if self.openai_api_type in ("azure", "azure_ad", "azuread"):
            msg = (
                "Azure를 사용하는 경우 `AzureOpenAIEmbeddings` 클래스를 사용하세요."
            )
            raise ValueError(msg)

        # SecretStr 또는 Callable에서 API 키 해석
        sync_api_key_value: str | Callable[[], str] | None = None
        async_api_key_value: str | Callable[[], Awaitable[str]] | None = None

        if self.openai_api_key is not None:
            # OpenAI 및 AsyncOpenAI 클라이언트가 API 키에 대해 동기 또는 비동기
            # 호출 가능 객체를 지원하므로 여기에서 별도의 값을 해석해야 합니다.
            sync_api_key_value, async_api_key_value = _resolve_sync_and_async_api_keys(
                self.openai_api_key
            )

        client_params: dict = {
            "organization": self.openai_organization,
            "base_url": self.openai_api_base,
            "timeout": self.request_timeout,
            "max_retries": self.max_retries,
            "default_headers": self.default_headers,
            "default_query": self.default_query,
        }

        if self.openai_proxy and (self.http_client or self.http_async_client):
            openai_proxy = self.openai_proxy
            http_client = self.http_client
            http_async_client = self.http_async_client
            msg = (
                "Cannot specify 'openai_proxy' if one of "
                "'http_client'/'http_async_client' is already specified. Received:\n"
                f"{openai_proxy=}\n{http_client=}\n{http_async_client=}"
            )
            raise ValueError(msg)
        if not self.client:
            if sync_api_key_value is None:
                # 유효한 동기 API 키가 없으며, 클라이언트를 None으로 두고 호출 시
                # 정보성 오류를 발생시킵니다.
                self.client = None
            else:
                if self.openai_proxy and not self.http_client:
                    try:
                        import httpx
                    except ImportError as e:
                        msg = (
                            "Could not import httpx python package. "
                            "Please install it with `pip install httpx`."
                        )
                        raise ImportError(msg) from e
                    self.http_client = httpx.Client(proxy=self.openai_proxy)
                sync_specific = {
                    "http_client": self.http_client,
                    "api_key": sync_api_key_value,
                }
                self.client = openai.OpenAI(**client_params, **sync_specific).embeddings  # type: ignore[arg-type]
        if not self.async_client:
            if self.openai_proxy and not self.http_async_client:
                try:
                    import httpx
                except ImportError as e:
                    msg = (
                        "Could not import httpx python package. "
                        "Please install it with `pip install httpx`."
                    )
                    raise ImportError(msg) from e
                self.http_async_client = httpx.AsyncClient(proxy=self.openai_proxy)
            async_specific = {
                "http_client": self.http_async_client,
                "api_key": async_api_key_value,
            }
            self.async_client = openai.AsyncOpenAI(
                **client_params,
                **async_specific,  # type: ignore[arg-type]
            ).embeddings
        return self

    @property
    def _invocation_params(self) -> dict[str, Any]:
        params: dict = {"model": self.model, **self.model_kwargs}
        if self.dimensions is not None:
            params["dimensions"] = self.dimensions
        return params

    def _ensure_sync_client_available(self) -> None:
        """동기 클라이언트가 사용 가능한지 확인하고, 그렇지 않으면 오류를 발생시킵니다."""
        if self.client is None:
            msg = (
                "Sync client is not available. This happens when an async callable "
                "was provided for the API key. Use async methods (ainvoke, astream) "
                "instead, or provide a string or sync callable for the API key."
            )
            raise ValueError(msg)

    def _tokenize(
        self, texts: list[str], chunk_size: int
    ) -> tuple[Iterable[int], list[list[int] | str], list[int]]:
        """입력 `texts`와 `chunk_size`를 받아 3개의 iterable을 튜플로 반환합니다.

        `batches`가 있으며, 여기서 batches는 openai api로부터 응답을 원하는
        개별 텍스트의 집합입니다. 단일 배치의 길이는 `chunk_size` 텍스트입니다.

        각 개별 텍스트도 `embedding_ctx_length` 매개변수(토큰 수 기반)를 기반으로
        여러 텍스트로 분할됩니다.

        이 함수는 다음의 3-튜플을 반환합니다:

        _iter: 각 *배치*에 대한 `tokens`의 시작 인덱스의 iterable
        tokens: 토큰화된 텍스트 목록, 여기서 각 텍스트는 이미 `embedding_ctx_length`
            매개변수를 기반으로 하위 텍스트로 분할되었습니다. tiktoken의 경우
            이것은 토큰 배열의 목록입니다. HuggingFace transformers의 경우
            이것은 문자열 목록입니다.
        indices: `tokens`와 같은 길이의 iterable로, 각 토큰 배열을 `texts`의
            원본 텍스트 인덱스에 매핑합니다.
        """
        tokens: list[list[int] | str] = []
        indices: list[int] = []
        model_name = self.tiktoken_model_name or self.model

        # tiktoken 플래그가 False로 설정된 경우
        if not self.tiktoken_enabled:
            try:
                from transformers import AutoTokenizer
            except ImportError:
                msg = (
                    "Could not import transformers python package. "
                    "This is needed for OpenAIEmbeddings to work without "
                    "`tiktoken`. Please install it with `pip install transformers`. "
                )
                raise ValueError(msg)

            tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path=model_name
            )
            for i, text in enumerate(texts):
                # HuggingFace transformers를 사용하여 텍스트를 토큰화
                tokenized: list[int] = tokenizer.encode(text, add_special_tokens=False)

                # embedding_ctx_length를 존중하여 토큰을 청크로 분할
                for j in range(0, len(tokenized), self.embedding_ctx_length):
                    token_chunk: list[int] = tokenized[
                        j : j + self.embedding_ctx_length
                    ]

                    # 토큰 ID를 문자열로 다시 변환
                    chunk_text: str = tokenizer.decode(token_chunk)
                    tokens.append(chunk_text)
                    indices.append(i)
        else:
            try:
                encoding = tiktoken.encoding_for_model(model_name)
            except KeyError:
                encoding = tiktoken.get_encoding("cl100k_base")
            encoder_kwargs: dict[str, Any] = {
                k: v
                for k, v in {
                    "allowed_special": self.allowed_special,
                    "disallowed_special": self.disallowed_special,
                }.items()
                if v is not None
            }
            for i, text in enumerate(texts):
                if self.model.endswith("001"):
                    # 참조: https://github.com/openai/openai-python/
                    #      issues/418#issuecomment-1525939500
                    # 성능에 부정적인 영향을 줄 수 있는 개행 문자를 교체합니다.
                    text = text.replace("\n", " ")

                if encoder_kwargs:
                    token = encoding.encode(text, **encoder_kwargs)
                else:
                    token = encoding.encode_ordinary(text)

                # embedding_ctx_length를 존중하여 토큰을 청크로 분할
                for j in range(0, len(token), self.embedding_ctx_length):
                    tokens.append(token[j : j + self.embedding_ctx_length])
                    indices.append(i)

        if self.show_progress_bar:
            try:
                from tqdm.auto import tqdm

                _iter: Iterable = tqdm(range(0, len(tokens), chunk_size))
            except ImportError:
                _iter = range(0, len(tokens), chunk_size)
        else:
            _iter = range(0, len(tokens), chunk_size)
        return _iter, tokens, indices

    # 다음을 참조하세요:
    # https://github.com/openai/openai-cookbook/blob/main/examples/Embedding_long_inputs.ipynb
    def _get_len_safe_embeddings(
        self,
        texts: list[str],
        *,
        engine: str,
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """텍스트 목록에 대한 길이 안전 임베딩을 생성합니다.

        이 메서드는 설정된 임베딩 컨텍스트 길이와 청크 크기를 존중하여
        토큰화 및 임베딩 생성을 처리합니다. tiktoken_enabled 플래그에 따라
        tiktoken과 HuggingFace tokenizer를 모두 지원합니다.

        Args:
            texts (List[str]): 임베드할 텍스트 목록.
            engine (str): 임베딩에 사용할 엔진 또는 모델.
            chunk_size (int | None): 임베딩 처리를 위한 청크 크기.

        Returns:
            List[List[float]]: 각 입력 텍스트에 대한 임베딩 목록.
        """
        _chunk_size = chunk_size or self.chunk_size
        client_kwargs = {**self._invocation_params, **kwargs}
        _iter, tokens, indices = self._tokenize(texts, _chunk_size)
        batched_embeddings: list[list[float]] = []
        for i in _iter:
            response = self.client.create(
                input=tokens[i : i + _chunk_size], **client_kwargs
            )
            if not isinstance(response, dict):
                response = response.model_dump()
            batched_embeddings.extend(r["embedding"] for r in response["data"])

        embeddings = _process_batched_chunked_embeddings(
            len(texts), tokens, batched_embeddings, indices, self.skip_empty
        )
        _cached_empty_embedding: list[float] | None = None

        def empty_embedding() -> list[float]:
            nonlocal _cached_empty_embedding
            if _cached_empty_embedding is None:
                average_embedded = self.client.create(input="", **client_kwargs)
                if not isinstance(average_embedded, dict):
                    average_embedded = average_embedded.model_dump()
                _cached_empty_embedding = average_embedded["data"][0]["embedding"]
            return _cached_empty_embedding

        return [e if e is not None else empty_embedding() for e in embeddings]

    # 다음을 참조하세요:
    # https://github.com/openai/openai-cookbook/blob/main/examples/Embedding_long_inputs.ipynb
    async def _aget_len_safe_embeddings(
        self,
        texts: list[str],
        *,
        engine: str,
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """텍스트 목록에 대한 길이 안전 임베딩을 비동기적으로 생성합니다.

        이 메서드는 설정된 임베딩 컨텍스트 길이와 청크 크기를 존중하여
        토큰화 및 비동기 임베딩 생성을 처리합니다. tiktoken_enabled 플래그에 따라
        `tiktoken`과 HuggingFace `tokenizer`를 모두 지원합니다.

        Args:
            texts (List[str]): 임베드할 텍스트 목록.
            engine (str): 임베딩에 사용할 엔진 또는 모델.
            chunk_size (int | None): 임베딩 처리를 위한 청크 크기.

        Returns:
            List[List[float]]: 각 입력 텍스트에 대한 임베딩 목록.
        """
        _chunk_size = chunk_size or self.chunk_size
        client_kwargs = {**self._invocation_params, **kwargs}
        _iter, tokens, indices = await run_in_executor(
            None, self._tokenize, texts, _chunk_size
        )
        batched_embeddings: list[list[float]] = []
        for i in range(0, len(tokens), _chunk_size):
            response = await self.async_client.create(
                input=tokens[i : i + _chunk_size], **client_kwargs
            )

            if not isinstance(response, dict):
                response = response.model_dump()
            batched_embeddings.extend(r["embedding"] for r in response["data"])

        embeddings = _process_batched_chunked_embeddings(
            len(texts), tokens, batched_embeddings, indices, self.skip_empty
        )
        _cached_empty_embedding: list[float] | None = None

        async def empty_embedding() -> list[float]:
            nonlocal _cached_empty_embedding
            if _cached_empty_embedding is None:
                average_embedded = await self.async_client.create(
                    input="", **client_kwargs
                )
                if not isinstance(average_embedded, dict):
                    average_embedded = average_embedded.model_dump()
                _cached_empty_embedding = average_embedded["data"][0]["embedding"]
            return _cached_empty_embedding

        return [e if e is not None else await empty_embedding() for e in embeddings]

    def embed_documents(
        self, texts: list[str], chunk_size: int | None = None, **kwargs: Any
    ) -> list[list[float]]:
        """검색 문서 임베딩을 위해 OpenAI의 embedding 엔드포인트를 호출합니다.

        Args:
            texts: 임베드할 텍스트 목록.
            chunk_size: 임베딩의 청크 크기. `None`이면 클래스에서 지정한
                청크 크기를 사용합니다.
            kwargs: embedding API에 전달할 추가 키워드 인자.

        Returns:
            각 텍스트에 대한 임베딩 목록.
        """
        self._ensure_sync_client_available()
        chunk_size_ = chunk_size or self.chunk_size
        client_kwargs = {**self._invocation_params, **kwargs}
        if not self.check_embedding_ctx_length:
            embeddings: list[list[float]] = []
            for i in range(0, len(texts), chunk_size_):
                response = self.client.create(
                    input=texts[i : i + chunk_size_], **client_kwargs
                )
                if not isinstance(response, dict):
                    response = response.model_dump()
                embeddings.extend(r["embedding"] for r in response["data"])
            return embeddings

        # 참고: 간단하게 유지하기 위해 목록에 최대 컨텍스트보다 긴 텍스트가
        #       포함될 수 있다고 가정하고 길이 안전 임베딩 함수를 사용합니다.
        engine = cast(str, self.deployment)
        return self._get_len_safe_embeddings(
            texts, engine=engine, chunk_size=chunk_size, **kwargs
        )

    async def aembed_documents(
        self, texts: list[str], chunk_size: int | None = None, **kwargs: Any
    ) -> list[list[float]]:
        """검색 문서 임베딩을 위해 OpenAI의 embedding 엔드포인트를 비동기적으로 호출합니다.

        Args:
            texts: 임베드할 텍스트 목록.
            chunk_size: 임베딩의 청크 크기. `None`이면 클래스에서 지정한
                청크 크기를 사용합니다.
            kwargs: embedding API에 전달할 추가 키워드 인자.

        Returns:
            각 텍스트에 대한 임베딩 목록.
        """
        chunk_size_ = chunk_size or self.chunk_size
        client_kwargs = {**self._invocation_params, **kwargs}
        if not self.check_embedding_ctx_length:
            embeddings: list[list[float]] = []
            for i in range(0, len(texts), chunk_size_):
                response = await self.async_client.create(
                    input=texts[i : i + chunk_size_], **client_kwargs
                )
                if not isinstance(response, dict):
                    response = response.model_dump()
                embeddings.extend(r["embedding"] for r in response["data"])
            return embeddings

        # 참고: 간단하게 유지하기 위해 목록에 최대 컨텍스트보다 긴 텍스트가
        #       포함될 수 있다고 가정하고 길이 안전 임베딩 함수를 사용합니다.
        engine = cast(str, self.deployment)
        return await self._aget_len_safe_embeddings(
            texts, engine=engine, chunk_size=chunk_size, **kwargs
        )

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """쿼리 텍스트 임베딩을 위해 OpenAI의 embedding 엔드포인트를 호출합니다.

        Args:
            text: 임베드할 텍스트.
            kwargs: embedding API에 전달할 추가 키워드 인자.

        Returns:
            텍스트에 대한 임베딩.
        """
        self._ensure_sync_client_available()
        return self.embed_documents([text], **kwargs)[0]

    async def aembed_query(self, text: str, **kwargs: Any) -> list[float]:
        """쿼리 텍스트 임베딩을 위해 OpenAI의 embedding 엔드포인트를 비동기적으로 호출합니다.

        Args:
            text: 임베드할 텍스트.
            kwargs: embedding API에 전달할 추가 키워드 인자.

        Returns:
            텍스트에 대한 임베딩.
        """
        embeddings = await self.aembed_documents([text], **kwargs)
        return embeddings[0]
