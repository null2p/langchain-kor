"""**채팅 메시지 기록**은 채팅에서의 메시지 상호작용 기록을 저장합니다."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    get_buffer_string,
)
from langchain_core.runnables.config import run_in_executor

if TYPE_CHECKING:
    from collections.abc import Sequence


class BaseChatMessageHistory(ABC):
    """채팅 메시지 기록을 저장하기 위한 추상 기본 클래스.

    구현 가이드라인:

    구현체는 다음 메서드의 전부 또는 일부를 재정의해야 합니다:

    * add_messages: 메시지 일괄 추가를 위한 동기 변형
    * aadd_messages: 메시지 일괄 추가를 위한 비동기 변형
    * messages: 메시지 가져오기를 위한 동기 변형
    * aget_messages: 메시지 가져오기를 위한 비동기 변형
    * clear: 메시지 지우기를 위한 동기 변형
    * aclear: 메시지 지우기를 위한 비동기 변형

    add_messages는 시퀀스의 각 메시지에 대해 add_message를 호출하는 기본 구현을 포함합니다.
    이는 add_message만 있던 기존 구현과의 하위 호환성을 위해 제공됩니다.

    비동기 변형은 모두 동기 변형을 호출하는 기본 구현을 가지고 있습니다.
    구현자는 진정한 비동기 구현을 제공하기 위해 비동기 구현을 재정의할 수 있습니다.

    사용 가이드라인:

    기록을 업데이트할 때 사용자는 기본 영속성 계층에 대한 불필요한 왕복을 피하기 위해
    `add_message` 또는 `add_user_message` 및 `add_ai_message`와 같은 다른 변형보다
    `add_messages` 사용을 선호해야 합니다.

    Example: 기본 구현을 보여줍니다.

        ```python
        import json
        import os
        from langchain_core.messages import messages_from_dict, message_to_dict


        class FileChatMessageHistory(BaseChatMessageHistory):
            storage_path: str
            session_id: str

            @property
            def messages(self) -> list[BaseMessage]:
                try:
                    with open(
                        os.path.join(self.storage_path, self.session_id),
                        "r",
                        encoding="utf-8",
                    ) as f:
                        messages_data = json.load(f)
                    return messages_from_dict(messages_data)
                except FileNotFoundError:
                    return []

            def add_messages(self, messages: Sequence[BaseMessage]) -> None:
                all_messages = list(self.messages)  # Existing messages
                all_messages.extend(messages)  # Add new messages

                serialized = [message_to_dict(message) for message in all_messages]
                file_path = os.path.join(self.storage_path, self.session_id)
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                with open(file_path, "w", encoding="utf-8") as f:
                    json.dump(serialized, f)

            def clear(self) -> None:
                file_path = os.path.join(self.storage_path, self.session_id)
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                with open(file_path, "w", encoding="utf-8") as f:
                    json.dump([], f)
        ```
    """

    messages: list[BaseMessage]
    """메시지 목록을 반환하는 속성 또는 어트리뷰트.

    일반적으로 메시지를 가져오는 것은 기본 영속성 계층에 대한 IO를 포함할 수 있으므로
    이 작업은 어느 정도의 지연이 발생할 것으로 예상됩니다.
    """

    async def aget_messages(self) -> list[BaseMessage]:
        """메시지 가져오기의 비동기 버전.

        효율적인 비동기 구현을 제공하기 위해 이 메서드를 재정의할 수 있습니다.

        일반적으로 메시지를 가져오는 것은 기본 영속성 계층에 대한 IO를 포함할 수 있습니다.

        Returns:
            메시지.
        """
        return await run_in_executor(None, lambda: self.messages)

    def add_user_message(self, message: HumanMessage | str) -> None:
        """사람 메시지 문자열을 저장소에 추가하는 편의 메서드.

        !!! note
            이것은 편의 메서드입니다. 코드는 영속성 계층에 대한 왕복을 절약하기 위해
            일괄 `add_messages` 인터페이스를 선호해야 합니다.

        이 메서드는 향후 릴리스에서 더 이상 사용되지 않을 수 있습니다.

        Args:
            message: 저장소에 추가할 사람 메시지.
        """
        if isinstance(message, HumanMessage):
            self.add_message(message)
        else:
            self.add_message(HumanMessage(content=message))

    def add_ai_message(self, message: AIMessage | str) -> None:
        """AI 메시지 문자열을 저장소에 추가하는 편의 메서드.

        !!! note
            이것은 편의 메서드입니다. 코드는 영속성 계층에 대한 왕복을 절약하기 위해
            일괄 `add_messages` 인터페이스를 선호해야 합니다.

        이 메서드는 향후 릴리스에서 더 이상 사용되지 않을 수 있습니다.

        Args:
            message: 추가할 AI 메시지.
        """
        if isinstance(message, AIMessage):
            self.add_message(message)
        else:
            self.add_message(AIMessage(content=message))

    def add_message(self, message: BaseMessage) -> None:
        """Message 객체를 저장소에 추가합니다.

        Args:
            message: 저장할 BaseMessage 객체.

        Raises:
            NotImplementedError: 하위 클래스가 효율적인 `add_messages` 메서드를 구현하지 않은 경우.
        """
        if type(self).add_messages != BaseChatMessageHistory.add_messages:
            # 이것은 하위 클래스가 효율적인 add_messages
            # 메서드를 구현했음을 의미하므로, 이를 사용해야 합니다.
            self.add_messages([message])
        else:
            msg = (
                "add_message is not implemented for this class. "
                "Please implement add_message or add_messages."
            )
            raise NotImplementedError(msg)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        """메시지 목록을 추가합니다.

        구현체는 기본 저장소에 대한 불필요한 왕복을 피하기 위해 효율적인 방식으로
        메시지 일괄 추가를 처리하도록 이 메서드를 재정의해야 합니다.

        Args:
            messages: 저장할 BaseMessage 객체 시퀀스.
        """
        for message in messages:
            self.add_message(message)

    async def aadd_messages(self, messages: Sequence[BaseMessage]) -> None:
        """메시지 목록을 비동기로 추가합니다.

        Args:
            messages: 저장할 BaseMessage 객체 시퀀스.
        """
        await run_in_executor(None, self.add_messages, messages)

    @abstractmethod
    def clear(self) -> None:
        """저장소에서 모든 메시지를 제거합니다."""

    async def aclear(self) -> None:
        """저장소에서 모든 메시지를 비동기로 제거합니다."""
        await run_in_executor(None, self.clear)

    def __str__(self) -> str:
        """채팅 기록의 문자열 표현을 반환합니다."""
        return get_buffer_string(self.messages)


class InMemoryChatMessageHistory(BaseChatMessageHistory, BaseModel):
    """채팅 메시지 기록의 인메모리 구현.

    메시지를 메모리 목록에 저장합니다.
    """

    messages: list[BaseMessage] = Field(default_factory=list)
    """메모리에 저장된 메시지 목록."""

    async def aget_messages(self) -> list[BaseMessage]:
        """메시지 가져오기의 비동기 버전.

        효율적인 비동기 구현을 제공하기 위해 이 메서드를 재정의할 수 있습니다.
        일반적으로 메시지를 가져오는 것은 기본 영속성 계층에 대한 IO를 포함할 수 있습니다.

        Returns:
            메시지 목록.
        """
        return self.messages

    def add_message(self, message: BaseMessage) -> None:
        """자체 생성된 메시지를 저장소에 추가합니다.

        Args:
            message: 추가할 메시지.
        """
        self.messages.append(message)

    async def aadd_messages(self, messages: Sequence[BaseMessage]) -> None:
        """메시지를 저장소에 비동기로 추가합니다.

        Args:
            messages: 추가할 메시지.
        """
        self.add_messages(messages)

    def clear(self) -> None:
        """저장소에서 모든 메시지를 지웁니다."""
        self.messages = []

    async def aclear(self) -> None:
        """저장소에서 모든 메시지를 비동기로 지웁니다."""
        self.clear()
