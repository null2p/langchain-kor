"""의미적 유사도를 기반으로 예제를 선택하는 예제 선택기."""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from langchain_core.example_selectors.base import BaseExampleSelector
from langchain_core.vectorstores import VectorStore

if TYPE_CHECKING:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings


def sorted_values(values: dict[str, str]) -> list[Any]:
    """키로 정렬된 딕셔너리의 값 목록을 반환합니다.

    Args:
        values: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.

    Returns:
        키로 정렬된 딕셔너리의 값 목록.
    """
    return [values[val] for val in sorted(values)]


class _VectorStoreExampleSelector(BaseExampleSelector, BaseModel, ABC):
    """의미적 유사도를 기반으로 예제를 선택하는 예제 선택기."""

    vectorstore: VectorStore
    """예제에 대한 정보를 포함하는 VectorStore."""
    k: int = 4
    """선택할 예제의 수."""
    example_keys: list[str] | None = None
    """예제를 필터링할 선택적 키."""
    input_keys: list[str] | None = None
    """입력을 필터링할 선택적 키. 제공되면 모든 변수 대신 입력 변수를 기반으로 검색이 수행됩니다."""
    vectorstore_kwargs: dict[str, Any] | None = None
    """vectorstore의 similarity_search 함수에 전달되는 추가 인자."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    @staticmethod
    def _example_to_text(example: dict[str, str], input_keys: list[str] | None) -> str:
        if input_keys:
            return " ".join(sorted_values({key: example[key] for key in input_keys}))
        return " ".join(sorted_values(example))

    def _documents_to_examples(self, documents: list[Document]) -> list[dict]:
        # Get the examples from the metadata.
        # This assumes that examples are stored in metadata.
        examples = [dict(e.metadata) for e in documents]
        # If example keys are provided, filter examples to those keys.
        if self.example_keys:
            examples = [{k: eg[k] for k in self.example_keys} for eg in examples]
        return examples

    def add_example(self, example: dict[str, str]) -> str:
        """vectorstore에 새로운 예제를 추가합니다.

        Args:
            example: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.

        Returns:
            추가된 예제의 ID.
        """
        ids = self.vectorstore.add_texts(
            [self._example_to_text(example, self.input_keys)], metadatas=[example]
        )
        return ids[0]

    async def aadd_example(self, example: dict[str, str]) -> str:
        """vectorstore에 새로운 예제를 비동기로 추가합니다.

        Args:
            example: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.

        Returns:
            추가된 예제의 ID.
        """
        ids = await self.vectorstore.aadd_texts(
            [self._example_to_text(example, self.input_keys)], metadatas=[example]
        )
        return ids[0]


class SemanticSimilarityExampleSelector(_VectorStoreExampleSelector):
    """의미적 유사도를 기반으로 예제를 선택합니다."""

    def select_examples(self, input_variables: dict[str, str]) -> list[dict]:
        """의미적 유사도를 기반으로 예제를 선택합니다.

        Args:
            input_variables: 검색에 사용할 입력 변수.

        Returns:
            선택된 예제.
        """
        # Get the docs with the highest similarity.
        vectorstore_kwargs = self.vectorstore_kwargs or {}
        example_docs = self.vectorstore.similarity_search(
            self._example_to_text(input_variables, self.input_keys),
            k=self.k,
            **vectorstore_kwargs,
        )
        return self._documents_to_examples(example_docs)

    async def aselect_examples(self, input_variables: dict[str, str]) -> list[dict]:
        """의미적 유사도를 기반으로 예제를 비동기로 선택합니다.

        Args:
            input_variables: 검색에 사용할 입력 변수.

        Returns:
            선택된 예제.
        """
        # Get the docs with the highest similarity.
        vectorstore_kwargs = self.vectorstore_kwargs or {}
        example_docs = await self.vectorstore.asimilarity_search(
            self._example_to_text(input_variables, self.input_keys),
            k=self.k,
            **vectorstore_kwargs,
        )
        return self._documents_to_examples(example_docs)

    @classmethod
    def from_examples(
        cls,
        examples: list[dict],
        embeddings: Embeddings,
        vectorstore_cls: type[VectorStore],
        k: int = 4,
        input_keys: list[str] | None = None,
        *,
        example_keys: list[str] | None = None,
        vectorstore_kwargs: dict | None = None,
        **vectorstore_cls_kwargs: Any,
    ) -> SemanticSimilarityExampleSelector:
        """예제 목록과 임베딩을 사용하여 k-shot 예제 선택기를 생성합니다.

        쿼리 유사도를 기반으로 예제를 동적으로 재정렬합니다.

        Args:
            examples: 프롬프트에 사용할 예제 목록.
            embeddings: 초기화된 임베딩 API 인터페이스 (예: OpenAIEmbeddings()).
            vectorstore_cls: 벡터 스토어 DB 인터페이스 클래스 (예: FAISS).
            k: 선택할 예제의 수.
            input_keys: 제공되면 모든 변수 대신 입력 변수를 기반으로 검색이 수행됩니다.
            example_keys: 제공되면 예제를 필터링할 키.
            vectorstore_kwargs: vectorstore의 similarity_search 함수에 전달되는 추가 인자.
            vectorstore_cls_kwargs: 벡터 스토어의 URL을 포함하는 선택적 kwargs.

        Returns:
            벡터 스토어로 백업된 인스턴스화된 ExampleSelector.
        """
        string_examples = [cls._example_to_text(eg, input_keys) for eg in examples]
        vectorstore = vectorstore_cls.from_texts(
            string_examples, embeddings, metadatas=examples, **vectorstore_cls_kwargs
        )
        return cls(
            vectorstore=vectorstore,
            k=k,
            input_keys=input_keys,
            example_keys=example_keys,
            vectorstore_kwargs=vectorstore_kwargs,
        )

    @classmethod
    async def afrom_examples(
        cls,
        examples: list[dict],
        embeddings: Embeddings,
        vectorstore_cls: type[VectorStore],
        k: int = 4,
        input_keys: list[str] | None = None,
        *,
        example_keys: list[str] | None = None,
        vectorstore_kwargs: dict | None = None,
        **vectorstore_cls_kwargs: Any,
    ) -> SemanticSimilarityExampleSelector:
        """예제 목록과 임베딩을 사용하여 k-shot 예제 선택기를 비동기로 생성합니다.

        쿼리 유사도를 기반으로 예제를 동적으로 재정렬합니다.

        Args:
            examples: 프롬프트에 사용할 예제 목록.
            embeddings: 초기화된 임베딩 API 인터페이스 (예: OpenAIEmbeddings()).
            vectorstore_cls: 벡터 스토어 DB 인터페이스 클래스 (예: FAISS).
            k: 선택할 예제의 수.
            input_keys: 제공되면 모든 변수 대신 입력 변수를 기반으로 검색이 수행됩니다.
            example_keys: 제공되면 예제를 필터링할 키.
            vectorstore_kwargs: vectorstore의 similarity_search 함수에 전달되는 추가 인자.
            vectorstore_cls_kwargs: 벡터 스토어의 URL을 포함하는 선택적 kwargs.

        Returns:
            벡터 스토어로 백업된 인스턴스화된 ExampleSelector.
        """
        string_examples = [cls._example_to_text(eg, input_keys) for eg in examples]
        vectorstore = await vectorstore_cls.afrom_texts(
            string_examples, embeddings, metadatas=examples, **vectorstore_cls_kwargs
        )
        return cls(
            vectorstore=vectorstore,
            k=k,
            input_keys=input_keys,
            example_keys=example_keys,
            vectorstore_kwargs=vectorstore_kwargs,
        )


class MaxMarginalRelevanceExampleSelector(_VectorStoreExampleSelector):
    """최대 한계 관련성(Max Marginal Relevance)을 기반으로 예제를 선택합니다.

    이 방법은 다음 논문에서 성능 향상을 보였습니다:
    https://arxiv.org/pdf/2211.13892.pdf
    """

    fetch_k: int = 20
    """재정렬을 위해 가져올 예제의 수."""

    def select_examples(self, input_variables: dict[str, str]) -> list[dict]:
        """최대 한계 관련성을 기반으로 예제를 선택합니다.

        Args:
            input_variables: 검색에 사용할 입력 변수.

        Returns:
            선택된 예제.
        """
        example_docs = self.vectorstore.max_marginal_relevance_search(
            self._example_to_text(input_variables, self.input_keys),
            k=self.k,
            fetch_k=self.fetch_k,
        )
        return self._documents_to_examples(example_docs)

    async def aselect_examples(self, input_variables: dict[str, str]) -> list[dict]:
        """최대 한계 관련성을 기반으로 예제를 비동기로 선택합니다.

        Args:
            input_variables: 검색에 사용할 입력 변수.

        Returns:
            선택된 예제.
        """
        example_docs = await self.vectorstore.amax_marginal_relevance_search(
            self._example_to_text(input_variables, self.input_keys),
            k=self.k,
            fetch_k=self.fetch_k,
        )
        return self._documents_to_examples(example_docs)

    @classmethod
    def from_examples(
        cls,
        examples: list[dict],
        embeddings: Embeddings,
        vectorstore_cls: type[VectorStore],
        k: int = 4,
        input_keys: list[str] | None = None,
        fetch_k: int = 20,
        example_keys: list[str] | None = None,
        vectorstore_kwargs: dict | None = None,
        **vectorstore_cls_kwargs: Any,
    ) -> MaxMarginalRelevanceExampleSelector:
        """예제 목록과 임베딩을 사용하여 k-shot 예제 선택기를 생성합니다.

        최대 한계 관련성을 기반으로 예제를 동적으로 재정렬합니다.

        Args:
            examples: 프롬프트에 사용할 예제 목록.
            embeddings: 초기화된 임베딩 API 인터페이스 (예: OpenAIEmbeddings()).
            vectorstore_cls: 벡터 스토어 DB 인터페이스 클래스 (예: FAISS).
            k: 선택할 예제의 수.
            fetch_k: MMR 알고리즘에 전달할 문서의 수.
            input_keys: 제공되면 모든 변수 대신 입력 변수를 기반으로 검색이 수행됩니다.
            example_keys: 제공되면 예제를 필터링할 키.
            vectorstore_kwargs: vectorstore의 similarity_search 함수에 전달되는 추가 인자.
            vectorstore_cls_kwargs: 벡터 스토어의 URL을 포함하는 선택적 kwargs.

        Returns:
            벡터 스토어로 백업된 인스턴스화된 ExampleSelector.
        """
        string_examples = [cls._example_to_text(eg, input_keys) for eg in examples]
        vectorstore = vectorstore_cls.from_texts(
            string_examples, embeddings, metadatas=examples, **vectorstore_cls_kwargs
        )
        return cls(
            vectorstore=vectorstore,
            k=k,
            fetch_k=fetch_k,
            input_keys=input_keys,
            example_keys=example_keys,
            vectorstore_kwargs=vectorstore_kwargs,
        )

    @classmethod
    async def afrom_examples(
        cls,
        examples: list[dict],
        embeddings: Embeddings,
        vectorstore_cls: type[VectorStore],
        *,
        k: int = 4,
        input_keys: list[str] | None = None,
        fetch_k: int = 20,
        example_keys: list[str] | None = None,
        vectorstore_kwargs: dict | None = None,
        **vectorstore_cls_kwargs: Any,
    ) -> MaxMarginalRelevanceExampleSelector:
        """예제 목록과 임베딩을 사용하여 k-shot 예제 선택기를 생성합니다.

        최대 한계 관련성을 기반으로 예제를 동적으로 재정렬합니다.

        Args:
            examples: 프롬프트에 사용할 예제 목록.
            embeddings: 초기화된 임베딩 API 인터페이스 (예: OpenAIEmbeddings()).
            vectorstore_cls: 벡터 스토어 DB 인터페이스 클래스 (예: FAISS).
            k: 선택할 예제의 수.
            fetch_k: MMR 알고리즘에 전달할 문서의 수.
            input_keys: 제공되면 모든 변수 대신 입력 변수를 기반으로 검색이 수행됩니다.
            example_keys: 제공되면 예제를 필터링할 키.
            vectorstore_kwargs: vectorstore의 similarity_search 함수에 전달되는 추가 인자.
            vectorstore_cls_kwargs: 벡터 스토어의 URL을 포함하는 선택적 kwargs.

        Returns:
            벡터 스토어로 백업된 인스턴스화된 ExampleSelector.
        """
        string_examples = [cls._example_to_text(eg, input_keys) for eg in examples]
        vectorstore = await vectorstore_cls.afrom_texts(
            string_examples, embeddings, metadatas=examples, **vectorstore_cls_kwargs
        )
        return cls(
            vectorstore=vectorstore,
            k=k,
            fetch_k=fetch_k,
            input_keys=input_keys,
            example_keys=example_keys,
            vectorstore_kwargs=vectorstore_kwargs,
        )
