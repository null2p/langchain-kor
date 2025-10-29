"""**벡터 스토어**는 임베딩된 데이터를 저장하고 벡터 검색을 수행합니다.

비정형 데이터를 저장하고 검색하는 가장 일반적인 방법 중 하나는
데이터를 임베딩하여 결과 임베딩 벡터를 저장한 다음, 스토어를 쿼리하여
임베딩된 쿼리와 '가장 유사한' 데이터를 검색하는 것입니다.
"""

from __future__ import annotations

import logging
import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from itertools import cycle
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    TypeVar,
)

from pydantic import ConfigDict, Field, model_validator
from typing_extensions import Self, override

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever, LangSmithRetrieverParams
from langchain_core.runnables.config import run_in_executor

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Sequence

    from langchain_core.callbacks.manager import (
        AsyncCallbackManagerForRetrieverRun,
        CallbackManagerForRetrieverRun,
    )

logger = logging.getLogger(__name__)

VST = TypeVar("VST", bound="VectorStore")


class VectorStore(ABC):
    """벡터 스토어 인터페이스."""

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """텍스트들을 임베딩하여 `VectorStore`에 추가합니다.

        Args:
            texts: `VectorStore`에 추가할 문자열의 반복 가능 객체.
            metadatas: 텍스트와 연결된 메타데이터의 선택적 리스트.
            ids: 텍스트와 연결된 ID의 선택적 리스트.
            **kwargs: 벡터스토어별 매개변수.
                kwargs 중 하나는 텍스트와 연결된 ID 리스트인 `ids`여야 합니다.

        Returns:
            `VectorStore`에 텍스트를 추가한 후 반환된 ID 리스트.

        Raises:
            ValueError: 메타데이터의 개수가 텍스트의 개수와 일치하지 않는 경우.
            ValueError: ID의 개수가 텍스트의 개수와 일치하지 않는 경우.
        """
        if type(self).add_documents != VectorStore.add_documents:
            # 서브클래스가 upsert 메서드의 구현을 제공한 경우
            # 이 조건이 트리거됩니다.
            # 기존 add_texts
            texts_: Sequence[str] = (
                texts if isinstance(texts, (list, tuple)) else list(texts)
            )
            if metadatas and len(metadatas) != len(texts_):
                msg = (
                    "The number of metadatas must match the number of texts."
                    f"Got {len(metadatas)} metadatas and {len(texts_)} texts."
                )
                raise ValueError(msg)
            metadatas_ = iter(metadatas) if metadatas else cycle([{}])
            ids_: Iterator[str | None] = iter(ids) if ids else cycle([None])
            docs = [
                Document(id=id_, page_content=text, metadata=metadata_)
                for text, metadata_, id_ in zip(texts, metadatas_, ids_, strict=False)
            ]
            if ids is not None:
                # 하위 호환성을 위해
                kwargs["ids"] = ids

            return self.add_documents(docs, **kwargs)
        msg = f"`add_texts` has not been implemented for {self.__class__.__name__} "
        raise NotImplementedError(msg)

    @property
    def embeddings(self) -> Embeddings | None:
        """가능한 경우 쿼리 임베딩 객체에 접근합니다."""
        logger.debug(
            "%s에 대해 embeddings 속성이 구현되지 않았습니다",
            self.__class__.__name__,
        )
        return None

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool | None:
        """벡터 ID 또는 다른 기준으로 삭제합니다.

        Args:
            ids: 삭제할 ID 리스트. `None`인 경우 모두 삭제합니다.
            **kwargs: 서브클래스가 사용할 수 있는 기타 키워드 인수.

        Returns:
            삭제가 성공하면 True, 그렇지 않으면 False, 구현되지 않은 경우 None.
        """
        msg = "delete method must be implemented by subclass."
        raise NotImplementedError(msg)

    def get_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        """ID로 문서를 가져옵니다.

        반환된 문서는 벡터 스토어의 문서 ID로 ID 필드가 설정되어 있어야 합니다.

        일부 ID를 찾을 수 없거나 중복된 ID가 있는 경우
        요청한 것보다 적은 수의 문서가 반환될 수 있습니다.

        사용자는 반환된 문서의 순서가 입력 ID의 순서와 일치한다고
        가정해서는 안 됩니다. 대신 반환된 문서의 ID 필드에 의존해야 합니다.

        이 메서드는 일부 ID에 대한 문서를 찾지 못한 경우에도
        예외를 발생시키지 **않아야** 합니다.

        Args:
            ids: 검색할 ID 리스트.

        Returns:
            Document 리스트.
        """
        msg = f"{self.__class__.__name__} does not yet support get_by_ids."
        raise NotImplementedError(msg)

    # 구현은 이 메서드를 재정의하여 비동기 네이티브 버전을 제공해야 합니다.
    async def aget_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        """ID로 문서를 비동기적으로 가져옵니다.

        반환된 문서는 벡터 스토어의 문서 ID로 ID 필드가 설정되어 있어야 합니다.

        일부 ID를 찾을 수 없거나 중복된 ID가 있는 경우
        요청한 것보다 적은 수의 문서가 반환될 수 있습니다.

        사용자는 반환된 문서의 순서가 입력 ID의 순서와 일치한다고
        가정해서는 안 됩니다. 대신 반환된 문서의 ID 필드에 의존해야 합니다.

        이 메서드는 일부 ID에 대한 문서를 찾지 못한 경우에도
        예외를 발생시키지 **않아야** 합니다.

        Args:
            ids: 검색할 ID 리스트.

        Returns:
            Document 리스트.
        """
        return await run_in_executor(None, self.get_by_ids, ids)

    # 구현은 이 메서드를 재정의하여 비동기 네이티브 버전을 제공해야 합니다.
    async def adelete(self, ids: list[str] | None = None, **kwargs: Any) -> bool | None:
        """벡터 ID 또는 다른 기준으로 비동기적으로 삭제합니다.

        Args:
            ids: 삭제할 ID 리스트. `None`인 경우 모두 삭제합니다.
            **kwargs: 서브클래스가 사용할 수 있는 기타 키워드 인수.

        Returns:
            삭제가 성공하면 True, 그렇지 않으면 False, 구현되지 않은 경우 None.
        """
        return await run_in_executor(None, self.delete, ids, **kwargs)

    async def aadd_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """텍스트들을 임베딩하여 `VectorStore`에 비동기적으로 추가합니다.

        Args:
            texts: `VectorStore`에 추가할 문자열의 반복 가능 객체.
            metadatas: 텍스트와 연결된 메타데이터의 선택적 리스트.
            ids: 선택적 리스트
            **kwargs: 벡터스토어별 매개변수.

        Returns:
            `VectorStore`에 텍스트를 추가한 후 반환된 ID 리스트.

        Raises:
            ValueError: 메타데이터의 개수가 텍스트의 개수와 일치하지 않는 경우.
            ValueError: ID의 개수가 텍스트의 개수와 일치하지 않는 경우.
        """
        if ids is not None:
            # 하위 호환성을 위해
            kwargs["ids"] = ids
        if type(self).aadd_documents != VectorStore.aadd_documents:
            # 서브클래스가 upsert 메서드의 구현을 제공한 경우
            # 이 조건이 트리거됩니다.
            # 기존 add_texts
            texts_: Sequence[str] = (
                texts if isinstance(texts, (list, tuple)) else list(texts)
            )
            if metadatas and len(metadatas) != len(texts_):
                msg = (
                    "The number of metadatas must match the number of texts."
                    f"Got {len(metadatas)} metadatas and {len(texts_)} texts."
                )
                raise ValueError(msg)
            metadatas_ = iter(metadatas) if metadatas else cycle([{}])
            ids_: Iterator[str | None] = iter(ids) if ids else cycle([None])

            docs = [
                Document(id=id_, page_content=text, metadata=metadata_)
                for text, metadata_, id_ in zip(texts, metadatas_, ids_, strict=False)
            ]
            return await self.aadd_documents(docs, **kwargs)
        return await run_in_executor(None, self.add_texts, texts, metadatas, **kwargs)

    def add_documents(self, documents: list[Document], **kwargs: Any) -> list[str]:
        """벡터스토어에 문서를 추가하거나 업데이트합니다.

        Args:
            documents: `VectorStore`에 추가할 Document 객체들.
            **kwargs: 추가 키워드 인수.
                kwargs에 ids가 포함되어 있고 documents에도 ids가 포함되어 있는 경우,
                kwargs의 ids가 우선합니다.

        Returns:
            추가된 텍스트의 ID 리스트.
        """
        if type(self).add_texts != VectorStore.add_texts:
            if "ids" not in kwargs:
                ids = [doc.id for doc in documents]

                # 유효한 ID가 하나라도 있으면 ID를
                # 사용해야 한다고 가정합니다.
                if any(ids):
                    kwargs["ids"] = ids

            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            return self.add_texts(texts, metadatas, **kwargs)
        msg = (
            f"`add_documents` and `add_texts` has not been implemented "
            f"for {self.__class__.__name__} "
        )
        raise NotImplementedError(msg)

    async def aadd_documents(
        self, documents: list[Document], **kwargs: Any
    ) -> list[str]:
        """문서들을 임베딩하여 `VectorStore`에 비동기적으로 추가합니다.

        Args:
            documents: `VectorStore`에 추가할 Document 객체들.
            **kwargs: 추가 키워드 인수.

        Returns:
            추가된 텍스트의 ID 리스트.
        """
        # 비동기 메서드가 재정의된 경우 이를 사용합니다.
        if type(self).aadd_texts != VectorStore.aadd_texts:
            if "ids" not in kwargs:
                ids = [doc.id for doc in documents]

                # 유효한 ID가 하나라도 있으면 ID를
                # 사용해야 한다고 가정합니다.
                if any(ids):
                    kwargs["ids"] = ids

            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            return await self.aadd_texts(texts, metadatas, **kwargs)

        return await run_in_executor(None, self.add_documents, documents, **kwargs)

    def search(self, query: str, search_type: str, **kwargs: Any) -> list[Document]:
        """지정된 검색 유형을 사용하여 쿼리와 가장 유사한 문서를 반환합니다.

        Args:
            query: 입력 텍스트
            search_type: 수행할 검색 유형. "similarity",
                "mmr" 또는 "similarity_score_threshold"일 수 있습니다.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            쿼리와 가장 유사한 `Document` 객체 리스트.

        Raises:
            ValueError: search_type이 "similarity",
                "mmr" 또는 "similarity_score_threshold" 중 하나가 아닌 경우.
        """
        if search_type == "similarity":
            return self.similarity_search(query, **kwargs)
        if search_type == "similarity_score_threshold":
            docs_and_similarities = self.similarity_search_with_relevance_scores(
                query, **kwargs
            )
            return [doc for doc, _ in docs_and_similarities]
        if search_type == "mmr":
            return self.max_marginal_relevance_search(query, **kwargs)
        msg = (
            f"search_type of {search_type} not allowed. Expected "
            "search_type to be 'similarity', 'similarity_score_threshold'"
            " or 'mmr'."
        )
        raise ValueError(msg)

    async def asearch(
        self, query: str, search_type: str, **kwargs: Any
    ) -> list[Document]:
        """지정된 검색 유형을 사용하여 쿼리와 가장 유사한 문서를 비동기적으로 반환합니다.

        Args:
            query: 입력 텍스트.
            search_type: 수행할 검색 유형. "similarity",
                "mmr" 또는 "similarity_score_threshold"일 수 있습니다.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            쿼리와 가장 유사한 `Document` 객체 리스트.

        Raises:
            ValueError: search_type이 "similarity",
                "mmr" 또는 "similarity_score_threshold" 중 하나가 아닌 경우.
        """
        if search_type == "similarity":
            return await self.asimilarity_search(query, **kwargs)
        if search_type == "similarity_score_threshold":
            docs_and_similarities = await self.asimilarity_search_with_relevance_scores(
                query, **kwargs
            )
            return [doc for doc, _ in docs_and_similarities]
        if search_type == "mmr":
            return await self.amax_marginal_relevance_search(query, **kwargs)
        msg = (
            f"search_type of {search_type} not allowed. Expected "
            "search_type to be 'similarity', 'similarity_score_threshold' or 'mmr'."
        )
        raise ValueError(msg)

    @abstractmethod
    def similarity_search(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> list[Document]:
        """쿼리와 가장 유사한 문서를 반환합니다.

        Args:
            query: 입력 텍스트.
            k: 반환할 Document 개수.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            쿼리와 가장 유사한 `Document` 객체 리스트.
        """

    @staticmethod
    def _euclidean_relevance_score_fn(distance: float) -> float:
        """[0, 1] 범위의 유사도 점수를 반환합니다."""
        # '올바른' 관련성 함수는 다음을 포함한 몇 가지 요인에 따라
        # 달라질 수 있습니다:
        # - VectorStore가 사용하는 거리 / 유사도 메트릭
        # - 임베딩의 스케일 (OpenAI의 임베딩은 단위 정규화됨. 다른 많은 것들은 그렇지 않음!)
        # - 임베딩 차원
        # - 기타
        # 이 함수는 정규화된 임베딩의 유클리드 노름
        # (0이 가장 유사, sqrt(2)가 가장 비유사)을
        # 유사도 함수(0에서 1)로 변환합니다
        return 1.0 - distance / math.sqrt(2)

    @staticmethod
    def _cosine_relevance_score_fn(distance: float) -> float:
        """거리를 [0, 1] 범위의 점수로 정규화합니다."""
        return 1.0 - distance

    @staticmethod
    def _max_inner_product_relevance_score_fn(distance: float) -> float:
        """거리를 [0, 1] 범위의 점수로 정규화합니다."""
        if distance > 0:
            return 1.0 - distance

        return -1.0 * distance

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        """'올바른' 관련성 함수.

        다음을 포함한 여러 요인에 따라 달라질 수 있습니다:

        - VectorStore가 사용하는 거리 / 유사도 메트릭
        - 임베딩의 스케일 (OpenAI의 임베딩은 단위 정규화됨. 다른 많은 것들은 그렇지 않음!)
        - 임베딩 차원
        - 기타

        벡터스토어는 자체 선택 기반 관련성 메서드를 정의해야 합니다.
        """
        raise NotImplementedError

    def similarity_search_with_score(
        self, *args: Any, **kwargs: Any
    ) -> list[tuple[Document, float]]:
        """거리를 포함한 유사도 검색을 실행합니다.

        Args:
            *args: 검색 메서드에 전달할 인수.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            `(doc, similarity_score)` 튜플의 리스트.
        """
        raise NotImplementedError

    async def asimilarity_search_with_score(
        self, *args: Any, **kwargs: Any
    ) -> list[tuple[Document, float]]:
        """거리를 포함한 유사도 검색을 비동기적으로 실행합니다.

        Args:
            *args: 검색 메서드에 전달할 인수.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            `(doc, similarity_score)` 튜플의 리스트.
        """
        # 이것은 유사도 검색을 비동기로 만들기 위한 임시 해결책입니다.
        # 적절한 해결책은 벡터 스토어 구현에서 유사도 검색을
        # 비동기로 만드는 것입니다.
        return await run_in_executor(
            None, self.similarity_search_with_score, *args, **kwargs
        )

    def _similarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        """관련성 점수를 포함한 기본 유사도 검색.

        필요한 경우 서브클래스에서 수정합니다.
        `[0, 1]` 범위의 문서와 관련성 점수를 반환합니다.

        `0`은 유사하지 않음, `1`은 가장 유사함.

        Args:
            query: 입력 텍스트.
            k: 반환할 Document 개수.
            **kwargs: 유사도 검색에 전달될 kwargs. 검색된 문서 집합을 필터링하기 위한
                `0`에서 `1` 사이의 선택적 부동 소수점 값인 `score_threshold`를
                포함해야 합니다.

        Returns:
            `(doc, similarity_score)` 튜플의 리스트
        """
        relevance_score_fn = self._select_relevance_score_fn()
        docs_and_scores = self.similarity_search_with_score(query, k, **kwargs)
        return [(doc, relevance_score_fn(score)) for doc, score in docs_and_scores]

    async def _asimilarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        """관련성 점수를 포함한 기본 유사도 검색.

        필요한 경우 서브클래스에서 수정합니다.
        `[0, 1]` 범위의 문서와 관련성 점수를 반환합니다.

        `0`은 유사하지 않음, `1`은 가장 유사함.

        Args:
            query: 입력 텍스트.
            k: 반환할 Document 개수.
            **kwargs: 유사도 검색에 전달될 kwargs. 검색된 문서 집합을 필터링하기 위한
                `0`에서 `1` 사이의 선택적 부동 소수점 값인 `score_threshold`를
                포함해야 합니다.

        Returns:
            `(doc, similarity_score)` 튜플의 리스트
        """
        relevance_score_fn = self._select_relevance_score_fn()
        docs_and_scores = await self.asimilarity_search_with_score(query, k, **kwargs)
        return [(doc, relevance_score_fn(score)) for doc, score in docs_and_scores]

    def similarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        """`[0, 1]` 범위의 문서와 관련성 점수를 반환합니다.

        `0`은 유사하지 않음, `1`은 가장 유사함.

        Args:
            query: 입력 텍스트.
            k: 반환할 Document 개수.
            **kwargs: 유사도 검색에 전달될 kwargs. 검색된 문서 집합을 필터링하기 위한
                `0`에서 `1` 사이의 선택적 부동 소수점 값인 `score_threshold`를
                포함해야 합니다.

        Returns:
            `(doc, similarity_score)` 튜플의 리스트.
        """
        score_threshold = kwargs.pop("score_threshold", None)

        docs_and_similarities = self._similarity_search_with_relevance_scores(
            query, k=k, **kwargs
        )
        if any(
            similarity < 0.0 or similarity > 1.0
            for _, similarity in docs_and_similarities
        ):
            warnings.warn(
                "Relevance scores must be between"
                f" 0 and 1, got {docs_and_similarities}",
                stacklevel=2,
            )

        if score_threshold is not None:
            docs_and_similarities = [
                (doc, similarity)
                for doc, similarity in docs_and_similarities
                if similarity >= score_threshold
            ]
            if len(docs_and_similarities) == 0:
                logger.warning(
                    "관련성 점수 임계값 %s를 사용하여 관련 문서를 검색하지 못했습니다",
                    score_threshold,
                )
        return docs_and_similarities

    async def asimilarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        """`[0, 1]` 범위의 문서와 관련성 점수를 비동기적으로 반환합니다.

        `0`은 유사하지 않음, `1`은 가장 유사함.

        Args:
            query: 입력 텍스트.
            k: 반환할 Document 개수.
            **kwargs: 유사도 검색에 전달될 kwargs. 검색된 문서 집합을 필터링하기 위한
                `0`에서 `1` 사이의 선택적 부동 소수점 값인 `score_threshold`를
                포함해야 합니다.

        Returns:
            `(doc, similarity_score)` 튜플의 리스트
        """
        score_threshold = kwargs.pop("score_threshold", None)

        docs_and_similarities = await self._asimilarity_search_with_relevance_scores(
            query, k=k, **kwargs
        )
        if any(
            similarity < 0.0 or similarity > 1.0
            for _, similarity in docs_and_similarities
        ):
            warnings.warn(
                "Relevance scores must be between"
                f" 0 and 1, got {docs_and_similarities}",
                stacklevel=2,
            )

        if score_threshold is not None:
            docs_and_similarities = [
                (doc, similarity)
                for doc, similarity in docs_and_similarities
                if similarity >= score_threshold
            ]
            if len(docs_and_similarities) == 0:
                logger.warning(
                    "관련성 점수 임계값 %s를 사용하여 관련 문서를 검색하지 못했습니다",
                    score_threshold,
                )
        return docs_and_similarities

    async def asimilarity_search(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> list[Document]:
        """쿼리와 가장 유사한 문서를 비동기적으로 반환합니다.

        Args:
            query: 입력 텍스트.
            k: 반환할 Document 개수.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            쿼리와 가장 유사한 `Document` 객체 리스트.
        """
        # 이것은 유사도 검색을 비동기로 만들기 위한 임시 해결책입니다.
        # 적절한 해결책은 벡터 스토어 구현에서 유사도 검색을
        # 비동기로 만드는 것입니다.
        return await run_in_executor(None, self.similarity_search, query, k=k, **kwargs)

    def similarity_search_by_vector(
        self, embedding: list[float], k: int = 4, **kwargs: Any
    ) -> list[Document]:
        """임베딩 벡터와 가장 유사한 문서를 반환합니다.

        Args:
            embedding: 유사한 문서를 찾을 임베딩.
            k: 반환할 Document 개수.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            쿼리 벡터와 가장 유사한 `Document` 객체 리스트.
        """
        raise NotImplementedError

    async def asimilarity_search_by_vector(
        self, embedding: list[float], k: int = 4, **kwargs: Any
    ) -> list[Document]:
        """임베딩 벡터와 가장 유사한 문서를 비동기적으로 반환합니다.

        Args:
            embedding: 유사한 문서를 찾을 임베딩.
            k: 반환할 Document 개수.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            쿼리 벡터와 가장 유사한 `Document` 객체 리스트.
        """
        # 이것은 유사도 검색을 비동기로 만들기 위한 임시 해결책입니다.
        # 적절한 해결책은 벡터 스토어 구현에서 유사도 검색을
        # 비동기로 만드는 것입니다.
        return await run_in_executor(
            None, self.similarity_search_by_vector, embedding, k=k, **kwargs
        )

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        **kwargs: Any,
    ) -> list[Document]:
        """최대 한계 관련성을 사용하여 선택된 문서를 반환합니다.

        최대 한계 관련성은 쿼리와의 유사성과 선택된 문서 간의 다양성을
        동시에 최적화합니다.

        Args:
            query: 유사한 문서를 찾을 텍스트.
            k: 반환할 Document 개수.
            fetch_k: MMR 알고리즘에 전달하기 위해 가져올 Document 개수.
            lambda_mult: 0과 1 사이의 숫자로 결과 간 다양성 정도를 결정하며,
                0은 최대 다양성, 1은 최소 다양성에 해당합니다.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            최대 한계 관련성으로 선택된 `Document` 객체 리스트.
        """
        raise NotImplementedError

    async def amax_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        **kwargs: Any,
    ) -> list[Document]:
        """최대 한계 관련성을 사용하여 선택된 문서를 비동기적으로 반환합니다.

        최대 한계 관련성은 쿼리와의 유사성과 선택된 문서 간의 다양성을
        동시에 최적화합니다.

        Args:
            query: 유사한 문서를 찾을 텍스트.
            k: 반환할 Document 개수.
            fetch_k: MMR 알고리즘에 전달하기 위해 가져올 Document 개수.
            lambda_mult: 0과 1 사이의 숫자로 결과 간 다양성 정도를 결정하며,
                0은 최대 다양성, 1은 최소 다양성에 해당합니다.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            최대 한계 관련성으로 선택된 `Document` 객체 리스트.
        """
        # 이것은 유사도 검색을 비동기로 만들기 위한 임시 해결책입니다.
        # 적절한 해결책은 벡터 스토어 구현에서 유사도 검색을
        # 비동기로 만드는 것입니다.
        return await run_in_executor(
            None,
            self.max_marginal_relevance_search,
            query,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            **kwargs,
        )

    def max_marginal_relevance_search_by_vector(
        self,
        embedding: list[float],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        **kwargs: Any,
    ) -> list[Document]:
        """최대 한계 관련성을 사용하여 선택된 문서를 반환합니다.

        최대 한계 관련성은 쿼리와의 유사성과 선택된 문서 간의 다양성을
        동시에 최적화합니다.

        Args:
            embedding: 유사한 문서를 찾을 임베딩.
            k: 반환할 Document 개수.
            fetch_k: MMR 알고리즘에 전달하기 위해 가져올 Document 개수.
            lambda_mult: 0과 1 사이의 숫자로 결과 간 다양성 정도를 결정하며,
                0은 최대 다양성, 1은 최소 다양성에 해당합니다.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            최대 한계 관련성으로 선택된 `Document` 객체 리스트.
        """
        raise NotImplementedError

    async def amax_marginal_relevance_search_by_vector(
        self,
        embedding: list[float],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        **kwargs: Any,
    ) -> list[Document]:
        """최대 한계 관련성을 사용하여 선택된 문서를 비동기적으로 반환합니다.

        최대 한계 관련성은 쿼리와의 유사성과 선택된 문서 간의 다양성을
        동시에 최적화합니다.

        Args:
            embedding: 유사한 문서를 찾을 임베딩.
            k: 반환할 Document 개수.
            fetch_k: MMR 알고리즘에 전달하기 위해 가져올 Document 개수.
            lambda_mult: 0과 1 사이의 숫자로 결과 간 다양성 정도를 결정하며,
                0은 최대 다양성, 1은 최소 다양성에 해당합니다.
            **kwargs: 검색 메서드에 전달할 인수.

        Returns:
            최대 한계 관련성으로 선택된 `Document` 객체 리스트.
        """
        return await run_in_executor(
            None,
            self.max_marginal_relevance_search_by_vector,
            embedding,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            **kwargs,
        )

    @classmethod
    def from_documents(
        cls,
        documents: list[Document],
        embedding: Embeddings,
        **kwargs: Any,
    ) -> Self:
        """문서와 임베딩으로 초기화된 `VectorStore`를 반환합니다.

        Args:
            documents: `VectorStore`에 추가할 `Document` 객체 리스트.
            embedding: 사용할 임베딩 함수.
            **kwargs: 추가 키워드 인수.

        Returns:
            문서와 임베딩으로 초기화된 `VectorStore`.
        """
        texts = [d.page_content for d in documents]
        metadatas = [d.metadata for d in documents]

        if "ids" not in kwargs:
            ids = [doc.id for doc in documents]

            # 유효한 ID가 하나라도 있으면 ID를
            # 사용해야 한다고 가정합니다.
            if any(ids):
                kwargs["ids"] = ids

        return cls.from_texts(texts, embedding, metadatas=metadatas, **kwargs)

    @classmethod
    async def afrom_documents(
        cls,
        documents: list[Document],
        embedding: Embeddings,
        **kwargs: Any,
    ) -> Self:
        """문서와 임베딩으로 초기화된 `VectorStore`를 비동기적으로 반환합니다.

        Args:
            documents: `VectorStore`에 추가할 `Document` 객체 리스트.
            embedding: 사용할 임베딩 함수.
            **kwargs: 추가 키워드 인수.

        Returns:
            문서와 임베딩으로 초기화된 `VectorStore`.
        """
        texts = [d.page_content for d in documents]
        metadatas = [d.metadata for d in documents]

        if "ids" not in kwargs:
            ids = [doc.id for doc in documents]

            # 유효한 ID가 하나라도 있으면 ID를
            # 사용해야 한다고 가정합니다.
            if any(ids):
                kwargs["ids"] = ids

        return await cls.afrom_texts(texts, embedding, metadatas=metadatas, **kwargs)

    @classmethod
    @abstractmethod
    def from_texts(
        cls: type[VST],
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> VST:
        """텍스트와 임베딩으로 초기화된 VectorStore를 반환합니다.

        Args:
            texts: `VectorStore`에 추가할 텍스트.
            embedding: 사용할 임베딩 함수.
            metadatas: 텍스트와 연결된 메타데이터의 선택적 리스트.
            ids: 텍스트와 연결된 ID의 선택적 리스트.
            **kwargs: 추가 키워드 인수.

        Returns:
            텍스트와 임베딩으로 초기화된 VectorStore.
        """

    @classmethod
    async def afrom_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> Self:
        """텍스트와 임베딩으로 초기화된 VectorStore를 비동기적으로 반환합니다.

        Args:
            texts: `VectorStore`에 추가할 텍스트.
            embedding: 사용할 임베딩 함수.
            metadatas: 텍스트와 연결된 메타데이터의 선택적 리스트.
            ids: 텍스트와 연결된 ID의 선택적 리스트.
            **kwargs: 추가 키워드 인수.

        Returns:
            텍스트와 임베딩으로 초기화된 VectorStore.
        """
        if ids is not None:
            kwargs["ids"] = ids
        return await run_in_executor(
            None, cls.from_texts, texts, embedding, metadatas, **kwargs
        )

    def _get_retriever_tags(self) -> list[str]:
        """리트리버를 위한 태그를 가져옵니다."""
        tags = [self.__class__.__name__]
        if self.embeddings:
            tags.append(self.embeddings.__class__.__name__)
        return tags

    def as_retriever(self, **kwargs: Any) -> VectorStoreRetriever:
        """이 `VectorStore`에서 초기화된 `VectorStoreRetriever`를 반환합니다.

        Args:
            **kwargs: 검색 함수에 전달할 키워드 인수.
                다음을 포함할 수 있습니다:
                search_type: 리트리버가 수행할 검색 유형을 정의합니다.
                    "similarity" (기본값), "mmr" 또는
                    "similarity_score_threshold"일 수 있습니다.
                search_kwargs: 검색 함수에 전달할 키워드 인수.
                    다음과 같은 것들을 포함할 수 있습니다:
                        k: 반환할 문서 수 (기본값: 4)
                        score_threshold: similarity_score_threshold를 위한
                            최소 관련성 임계값
                        fetch_k: MMR 알고리즘에 전달할 문서 수
                            (기본값: 20)
                        lambda_mult: MMR이 반환하는 결과의 다양성;
                            1은 최소 다양성, 0은 최대 다양성 (기본값: 0.5)
                        filter: 문서 메타데이터로 필터링

        Returns:
            `VectorStore`를 위한 Retriever 클래스.

        Examples:
        ```python
        # 더 높은 다양성으로 더 많은 문서 검색
        # 데이터셋에 유사한 문서가 많을 때 유용
        docsearch.as_retriever(
            search_type="mmr", search_kwargs={"k": 6, "lambda_mult": 0.25}
        )

        # MMR 알고리즘이 고려할 더 많은 문서 가져오기
        # 하지만 상위 5개만 반환
        docsearch.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 50})

        # 특정 임계값 이상의 관련성 점수를 가진
        # 문서만 검색
        docsearch.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": 0.8},
        )

        # 데이터셋에서 가장 유사한 단일 문서만 가져오기
        docsearch.as_retriever(search_kwargs={"k": 1})

        # 특정 논문의 문서만 검색하기 위해 필터 사용
        docsearch.as_retriever(
            search_kwargs={"filter": {"paper_title": "GPT-4 Technical Report"}}
        )
        ```
        """
        tags = kwargs.pop("tags", None) or [*self._get_retriever_tags()]
        return VectorStoreRetriever(vectorstore=self, tags=tags, **kwargs)


class VectorStoreRetriever(BaseRetriever):
    """VectorStore를 위한 기본 Retriever 클래스."""

    vectorstore: VectorStore
    """검색에 사용할 VectorStore."""
    search_type: str = "similarity"
    """수행할 검색 유형. 기본값은 "similarity"."""
    search_kwargs: dict = Field(default_factory=dict)
    """검색 함수에 전달할 키워드 인수."""
    allowed_search_types: ClassVar[Collection[str]] = (
        "similarity",
        "similarity_score_threshold",
        "mmr",
    )

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @model_validator(mode="before")
    @classmethod
    def validate_search_type(cls, values: dict) -> Any:
        """검색 유형을 검증합니다.

        Args:
            values: 검증할 값.

        Returns:
            검증된 값.

        Raises:
            ValueError: search_type이 허용된 검색 유형 중 하나가 아닌 경우.
            ValueError: score_threshold가 부동 소수점 값(0~1)으로 지정되지 않은 경우
        """
        search_type = values.get("search_type", "similarity")
        if search_type not in cls.allowed_search_types:
            msg = (
                f"search_type of {search_type} not allowed. Valid values are: "
                f"{cls.allowed_search_types}"
            )
            raise ValueError(msg)
        if search_type == "similarity_score_threshold":
            score_threshold = values.get("search_kwargs", {}).get("score_threshold")
            if (score_threshold is None) or (not isinstance(score_threshold, float)):
                msg = (
                    "`score_threshold` is not specified with a float value(0~1) "
                    "in `search_kwargs`."
                )
                raise ValueError(msg)
        return values

    def _get_ls_params(self, **kwargs: Any) -> LangSmithRetrieverParams:
        """트레이싱을 위한 표준 매개변수를 가져옵니다."""
        kwargs_ = self.search_kwargs | kwargs

        ls_params = super()._get_ls_params(**kwargs_)
        ls_params["ls_vector_store_provider"] = self.vectorstore.__class__.__name__

        if self.vectorstore.embeddings:
            ls_params["ls_embedding_provider"] = (
                self.vectorstore.embeddings.__class__.__name__
            )
        elif hasattr(self.vectorstore, "embedding") and isinstance(
            self.vectorstore.embedding, Embeddings
        ):
            ls_params["ls_embedding_provider"] = (
                self.vectorstore.embedding.__class__.__name__
            )

        return ls_params

    @override
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun, **kwargs: Any
    ) -> list[Document]:
        kwargs_ = self.search_kwargs | kwargs
        if self.search_type == "similarity":
            docs = self.vectorstore.similarity_search(query, **kwargs_)
        elif self.search_type == "similarity_score_threshold":
            docs_and_similarities = (
                self.vectorstore.similarity_search_with_relevance_scores(
                    query, **kwargs_
                )
            )
            docs = [doc for doc, _ in docs_and_similarities]
        elif self.search_type == "mmr":
            docs = self.vectorstore.max_marginal_relevance_search(query, **kwargs_)
        else:
            msg = f"search_type of {self.search_type} not allowed."
            raise ValueError(msg)
        return docs

    @override
    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        kwargs_ = self.search_kwargs | kwargs
        if self.search_type == "similarity":
            docs = await self.vectorstore.asimilarity_search(query, **kwargs_)
        elif self.search_type == "similarity_score_threshold":
            docs_and_similarities = (
                await self.vectorstore.asimilarity_search_with_relevance_scores(
                    query, **kwargs_
                )
            )
            docs = [doc for doc, _ in docs_and_similarities]
        elif self.search_type == "mmr":
            docs = await self.vectorstore.amax_marginal_relevance_search(
                query, **kwargs_
            )
        else:
            msg = f"search_type of {self.search_type} not allowed."
            raise ValueError(msg)
        return docs

    def add_documents(self, documents: list[Document], **kwargs: Any) -> list[str]:
        """`VectorStore`에 문서를 추가합니다.

        Args:
            documents: `VectorStore`에 추가할 문서.
            **kwargs: 서브클래스가 사용할 수 있는 기타 키워드 인수.

        Returns:
            추가된 텍스트의 ID 리스트.
        """
        return self.vectorstore.add_documents(documents, **kwargs)

    async def aadd_documents(
        self, documents: list[Document], **kwargs: Any
    ) -> list[str]:
        """`VectorStore`에 문서를 비동기적으로 추가합니다.

        Args:
            documents: `VectorStore`에 추가할 문서.
            **kwargs: 서브클래스가 사용할 수 있는 기타 키워드 인수.

        Returns:
            추가된 텍스트의 ID 리스트.
        """
        return await self.vectorstore.aadd_documents(documents, **kwargs)
