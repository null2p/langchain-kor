"""**임베딩** 인터페이스."""

from abc import ABC, abstractmethod

from langchain_core.runnables.config import run_in_executor


class Embeddings(ABC):
    """임베딩 모델을 위한 인터페이스입니다.

    이것은 텍스트 임베딩 모델을 구현하기 위한 인터페이스입니다.

    텍스트 임베딩 모델은 텍스트를 벡터(n차원 공간의 점)로 매핑하는 데 사용됩니다.

    유사한 텍스트는 일반적으로 이 공간에서 서로 가까운 점으로 매핑됩니다. "유사한" 것으로
    간주되는 것과 이 공간에서 "거리"를 측정하는 방법의 정확한 세부 사항은
    특정 임베딩 모델에 따라 다릅니다.

    이 추상화에는 문서 목록을 임베딩하는 메서드와 쿼리 텍스트를 임베딩하는 메서드가 포함되어 있습니다.
    쿼리 텍스트의 임베딩은 단일 벡터가 될 것으로 예상되는 반면,
    문서 목록의 임베딩은 벡터 목록이 될 것으로 예상됩니다.

    일반적으로 쿼리 임베딩은 문서 임베딩과 동일하지만,
    추상화는 이들을 독립적으로 처리할 수 있도록 합니다.

    동기 메서드 외에도 이 인터페이스는 비동기 버전의 메서드도 제공합니다.

    기본적으로 비동기 메서드는 동기 메서드를 사용하여 구현됩니다.
    그러나 구현은 성능상의 이유로 비동기 메서드를 네이티브 비동기 구현으로 재정의하도록 선택할 수 있습니다.
    """

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """검색 문서를 임베딩합니다.

        Args:
            texts: 임베딩할 텍스트 목록.

        Returns:
            임베딩 목록.
        """

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """쿼리 텍스트를 임베딩합니다.

        Args:
            text: 임베딩할 텍스트.

        Returns:
            임베딩.
        """

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """검색 문서를 비동기적으로 임베딩합니다.

        Args:
            texts: 임베딩할 텍스트 목록.

        Returns:
            임베딩 목록.
        """
        return await run_in_executor(None, self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        """쿼리 텍스트를 비동기적으로 임베딩합니다.

        Args:
            text: 임베딩할 텍스트.

        Returns:
            임베딩.
        """
        return await run_in_executor(None, self.embed_query, text)
