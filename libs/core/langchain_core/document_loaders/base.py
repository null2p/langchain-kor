"""문서 로더 구현을 위한 추상 인터페이스."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from langchain_core.runnables import run_in_executor

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from langchain_text_splitters import TextSplitter

    from langchain_core.documents import Document
    from langchain_core.documents.base import Blob

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    _HAS_TEXT_SPLITTERS = True
except ImportError:
    _HAS_TEXT_SPLITTERS = False


class BaseLoader(ABC):  # noqa: B024
    """문서 로더를 위한 인터페이스.

    구현체는 모든 문서를 한 번에 메모리에 로드하지 않도록 제너레이터를 사용하여
    지연 로딩 메서드를 구현해야 합니다.

    `load`는 사용자 편의를 위해 제공되며 재정의해서는 안 됩니다.
    """

    # Sub-classes should not implement this method directly. Instead, they
    # should implement the lazy load method.
    def load(self) -> list[Document]:
        """데이터를 `Document` 객체로 로드합니다.

        Returns:
            문서 목록.
        """
        return list(self.lazy_load())

    async def aload(self) -> list[Document]:
        """데이터를 `Document` 객체로 로드합니다.

        Returns:
            문서 목록.
        """
        return [document async for document in self.alazy_load()]

    def load_and_split(
        self, text_splitter: TextSplitter | None = None
    ) -> list[Document]:
        """문서를 로드하고 청크로 분할합니다. 청크는 `Document`로 반환됩니다.

        이 메서드를 재정의하지 마세요. 이 메서드는 더 이상 사용되지 않는 것으로 간주되어야 합니다!

        Args:
            text_splitter: 문서 분할에 사용할 `TextSplitter` 인스턴스.
                기본값은 `RecursiveCharacterTextSplitter`입니다.

        Raises:
            ImportError: `langchain-text-splitters`가 설치되지 않았고
                `text_splitter`가 제공되지 않은 경우.

        Returns:
            `Document` 목록.
        """
        if text_splitter is None:
            if not _HAS_TEXT_SPLITTERS:
                msg = (
                    "Unable to import from langchain_text_splitters. Please specify "
                    "text_splitter or install langchain_text_splitters with "
                    "`pip install -U langchain-text-splitters`."
                )
                raise ImportError(msg)

            text_splitter_: TextSplitter = RecursiveCharacterTextSplitter()
        else:
            text_splitter_ = text_splitter
        docs = self.load()
        return text_splitter_.split_documents(docs)

    # Attention: This method will be upgraded into an abstractmethod once it's
    #            implemented in all the existing subclasses.
    def lazy_load(self) -> Iterator[Document]:
        """`Document`를 위한 지연 로더입니다.

        Yields:
            `Document` 객체들.
        """
        if type(self).load != BaseLoader.load:
            return iter(self.load())
        msg = f"{self.__class__.__name__} does not implement lazy_load()"
        raise NotImplementedError(msg)

    async def alazy_load(self) -> AsyncIterator[Document]:
        """`Document`를 위한 지연 로더입니다.

        Yields:
            `Document` 객체들.
        """
        iterator = await run_in_executor(None, self.lazy_load)
        done = object()
        while True:
            doc = await run_in_executor(None, next, iterator, done)
            if doc is done:
                break
            yield doc  # type: ignore[misc]


class BaseBlobParser(ABC):
    """Blob 파서를 위한 추상 인터페이스.

    Blob 파서는 Blob에 저장된 원시 데이터를 하나 이상의 `Document` 객체로
    파싱하는 방법을 제공합니다.

    파서는 Blob 로더와 결합될 수 있어, Blob가 원래 어떻게 로드되었는지와
    무관하게 파서를 쉽게 재사용할 수 있습니다.
    """

    @abstractmethod
    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        """지연 파싱 인터페이스.

        하위 클래스는 이 메서드를 구현해야 합니다.

        Args:
            blob: `Blob` 인스턴스

        Returns:
            `Document` 객체의 제너레이터
        """

    def parse(self, blob: Blob) -> list[Document]:
        """Blob를 즉시 파싱하여 `Document` 또는 `Document` 객체들로 변환합니다.

        이것은 대화형 개발 환경을 위한 편의 메서드입니다.

        프로덕션 애플리케이션에서는 대신 `lazy_parse` 메서드를 사용하는 것이 좋습니다.

        하위 클래스는 일반적으로 이 parse 메서드를 재정의해서는 안 됩니다.

        Args:
            blob: `Blob` 인스턴스

        Returns:
            `Document` 객체의 목록
        """
        return list(self.lazy_parse(blob))
