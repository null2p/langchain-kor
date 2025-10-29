"""언어 모델 프롬프트를 위한 **프롬프트 값**.

프롬프트 값은 프롬프트의 다양한 부분을 나타내는 데 사용됩니다.
텍스트, 이미지 또는 채팅 메시지 부분을 나타내는 데 사용할 수 있습니다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Literal, cast

from typing_extensions import TypedDict

from langchain_core.load.serializable import Serializable
from langchain_core.messages import (
    AnyMessage,
    BaseMessage,
    HumanMessage,
    get_buffer_string,
)


class PromptValue(Serializable, ABC):
    """모든 언어 모델 입력을 위한 기본 추상 클래스.

    `PromptValues`는 LLM(순수 텍스트 생성) 입력과 채팅 모델 입력 모두로 변환될 수 있습니다.
    """

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스가 직렬화 가능하므로 True를 반환합니다."""
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        직렬화할 때 객체의 네임스페이스를 결정하는 데 사용됩니다.

        Returns:
            `["langchain", "schema", "prompt"]`
        """
        return ["langchain", "schema", "prompt"]

    @abstractmethod
    def to_string(self) -> str:
        """프롬프트 값을 문자열로 반환합니다."""

    @abstractmethod
    def to_messages(self) -> list[BaseMessage]:
        """프롬프트를 메시지 목록으로 반환합니다."""


class StringPromptValue(PromptValue):
    """문자열 프롬프트 값."""

    text: str
    """프롬프트 텍스트."""
    type: Literal["StringPromptValue"] = "StringPromptValue"

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        직렬화할 때 객체의 네임스페이스를 결정하는 데 사용됩니다.

        Returns:
            `["langchain", "prompts", "base"]`
        """
        return ["langchain", "prompts", "base"]

    def to_string(self) -> str:
        """프롬프트를 문자열로 반환합니다."""
        return self.text

    def to_messages(self) -> list[BaseMessage]:
        """프롬프트를 메시지로 반환합니다."""
        return [HumanMessage(content=self.text)]


class ChatPromptValue(PromptValue):
    """채팅 프롬프트 값.

    메시지로 구성된 프롬프트 값의 유형입니다.
    """

    messages: Sequence[BaseMessage]
    """메시지 목록."""

    def to_string(self) -> str:
        """프롬프트를 문자열로 반환합니다."""
        return get_buffer_string(self.messages)

    def to_messages(self) -> list[BaseMessage]:
        """프롬프트를 메시지 목록으로 반환합니다."""
        return list(self.messages)

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        직렬화할 때 객체의 네임스페이스를 결정하는 데 사용됩니다.

        Returns:
            `["langchain", "prompts", "chat"]`
        """
        return ["langchain", "prompts", "chat"]


class ImageURL(TypedDict, total=False):
    """이미지 URL."""

    detail: Literal["auto", "low", "high"]
    """이미지의 세부 수준을 지정합니다.

    `'auto'`, `'low'` 또는 `'high'`일 수 있습니다.

    이는 OpenAI의 Chat Completion API 이미지 URL 형식을 따릅니다.
    """

    url: str
    """이미지의 URL 또는 base64로 인코딩된 이미지 데이터."""


class ImagePromptValue(PromptValue):
    """이미지 프롬프트 값."""

    image_url: ImageURL
    """이미지 URL."""
    type: Literal["ImagePromptValue"] = "ImagePromptValue"

    def to_string(self) -> str:
        """프롬프트(이미지 URL)를 문자열로 반환합니다."""
        return self.image_url.get("url", "")

    def to_messages(self) -> list[BaseMessage]:
        """프롬프트(이미지 URL)를 메시지로 반환합니다."""
        return [HumanMessage(content=[cast("dict", self.image_url)])]


class ChatPromptValueConcrete(ChatPromptValue):
    """허용하는 메시지 유형을 명시적으로 나열하는 채팅 프롬프트 값.

    외부 스키마에서 사용하기 위한 것입니다.
    """

    messages: Sequence[AnyMessage]
    """메시지 시퀀스."""

    type: Literal["ChatPromptValueConcrete"] = "ChatPromptValueConcrete"
