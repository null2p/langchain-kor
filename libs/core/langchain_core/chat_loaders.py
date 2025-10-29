"""채팅 로더입니다."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

from langchain_core.chat_sessions import ChatSession


class BaseChatLoader(ABC):
    """채팅 로더의 기본 클래스입니다."""

    @abstractmethod
    def lazy_load(self) -> Iterator[ChatSession]:
        """채팅 세션을 지연 로드합니다.

        Returns:
            채팅 세션의 반복자입니다.
        """

    def load(self) -> list[ChatSession]:
        """채팅 세션을 메모리에 즉시 로드합니다.

        Returns:
            채팅 세션의 리스트입니다.
        """
        return list(self.lazy_load())
