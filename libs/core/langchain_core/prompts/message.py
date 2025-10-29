"""메시지 프롬프트 템플릿."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from langchain_core.load import Serializable
from langchain_core.messages import BaseMessage
from langchain_core.utils.interactive_env import is_interactive_env

if TYPE_CHECKING:
    from langchain_core.prompts.chat import ChatPromptTemplate


class BaseMessagePromptTemplate(Serializable, ABC):
    """메시지 프롬프트 템플릿의 기본 클래스."""

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스가 직렬화 가능하므로 True를 반환합니다."""
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "prompts", "chat"]`
        """
        return ["langchain", "prompts", "chat"]

    @abstractmethod
    def format_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs에서 메시지를 형식화합니다. BaseMessage 리스트를 반환해야 합니다.

        Args:
            **kwargs: 형식화에 사용할 키워드 인자.

        Returns:
            BaseMessage 리스트.
        """

    async def aformat_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs에서 메시지를 비동기적으로 형식화합니다.

        Args:
            **kwargs: 형식화에 사용할 키워드 인자.

        Returns:
            BaseMessage 리스트.
        """
        return self.format_messages(**kwargs)

    @property
    @abstractmethod
    def input_variables(self) -> list[str]:
        """이 프롬프트 템플릿의 입력 변수.

        Returns:
            입력 변수 리스트.
        """

    def pretty_repr(
        self,
        html: bool = False,  # noqa: FBT001,FBT002
    ) -> str:
        """사람이 읽을 수 있는 표현.

        Args:
            html: HTML로 형식화할지 여부.

        Returns:
            사람이 읽을 수 있는 표현.
        """
        raise NotImplementedError

    def pretty_print(self) -> None:
        """사람이 읽을 수 있는 표현을 출력합니다."""
        print(self.pretty_repr(html=is_interactive_env()))  # noqa: T201

    def __add__(self, other: Any) -> ChatPromptTemplate:
        """두 프롬프트 템플릿을 결합합니다.

        Args:
            other: 다른 프롬프트 템플릿.

        Returns:
            결합된 프롬프트 템플릿.
        """
        # Import locally to avoid circular import.
        from langchain_core.prompts.chat import ChatPromptTemplate  # noqa: PLC0415

        prompt = ChatPromptTemplate(messages=[self])
        return prompt + other
