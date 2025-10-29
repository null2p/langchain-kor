"""문서 압축기."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from pydantic import BaseModel

from langchain_core.runnables import run_in_executor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.callbacks import Callbacks
    from langchain_core.documents import Document


class BaseDocumentCompressor(BaseModel, ABC):
    """문서 압축기의 기본 클래스입니다.

    이 추상화는 주로 검색된 문서의 후처리에 사용됩니다.

    주어진 쿼리와 일치하는 문서가 먼저 검색됩니다.

    그런 다음 문서 목록을 추가로 처리할 수 있습니다.

    예를 들어, LLM을 사용하여 검색된 문서의 순위를 재조정할 수 있습니다.

    !!! note
        사용자는 이 인터페이스를 서브클래싱하는 대신 RunnableLambda를 사용하는 것이 좋습니다.

    """

    @abstractmethod
    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        """쿼리 컨텍스트가 주어진 경우 검색된 문서를 압축합니다.

        Args:
            documents: 검색된 문서.
            query: 쿼리 컨텍스트.
            callbacks: 압축 중에 실행할 선택적 콜백.

        Returns:
            압축된 문서.

        """

    async def acompress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        """쿼리 컨텍스트가 주어진 경우 검색된 문서를 비동기적으로 압축합니다.

        Args:
            documents: 검색된 문서.
            query: 쿼리 컨텍스트.
            callbacks: 압축 중에 실행할 선택적 콜백.

        Returns:
            압축된 문서.

        """
        return await run_in_executor(
            None, self.compress_documents, documents, query, callbacks
        )
