"""채팅 생성 출력 클래스입니다."""

from __future__ import annotations

from typing import Literal

from pydantic import model_validator
from typing_extensions import Self

from langchain_core.messages import BaseMessage, BaseMessageChunk
from langchain_core.outputs.generation import Generation
from langchain_core.utils._merge import merge_dicts


class ChatGeneration(Generation):
    """단일 채팅 생성 출력입니다.

    채팅 메시지를 생성하는 채팅 모델의 응답을 나타내는 `Generation`의 하위 클래스입니다.

    `message` 속성은 채팅 메시지의 구조화된 표현입니다.
    대부분의 경우 메시지는 `AIMessage` 타입입니다.

    채팅 모델을 사용하는 사용자는 일반적으로 `AIMessage`(실행 가능한 인터페이스에서 반환됨) 또는
    `LLMResult`(콜백을 통해 사용 가능)를 통해 정보에 접근합니다.
    """

    text: str = ""
    """출력 메시지의 텍스트 내용입니다.

    !!! warning
        직접 설정해서는 안 됩니다!

    """
    message: BaseMessage
    """채팅 모델이 출력한 메시지입니다."""
    # Override type to be ChatGeneration, ignore mypy error as this is intentional
    type: Literal["ChatGeneration"] = "ChatGeneration"  # type: ignore[assignment]
    """타입은 직렬화 목적으로만 사용됩니다."""

    @model_validator(mode="after")
    def set_text(self) -> Self:
        """text 속성을 메시지의 내용으로 설정합니다.

        Args:
            values: 객체의 값입니다.

        Returns:
            text 속성이 설정된 객체의 값입니다.

        Raises:
            ValueError: 메시지가 문자열이나 리스트가 아닌 경우 발생합니다.
        """
        text = ""
        if isinstance(self.message.content, str):
            text = self.message.content
        # Assumes text in content blocks in OpenAI format.
        # Uses first text block.
        elif isinstance(self.message.content, list):
            for block in self.message.content:
                if isinstance(block, str):
                    text = block
                    break
                if isinstance(block, dict) and "text" in block:
                    text = block["text"]
                    break
        self.text = text
        return self


class ChatGenerationChunk(ChatGeneration):
    """`ChatGeneration` 청크입니다.

    `ChatGeneration` 청크는 다른 `ChatGeneration` 청크와 연결될 수 있습니다.
    """

    message: BaseMessageChunk
    """채팅 모델이 출력한 메시지 청크입니다."""
    # Override type to be ChatGeneration, ignore mypy error as this is intentional
    type: Literal["ChatGenerationChunk"] = "ChatGenerationChunk"  # type: ignore[assignment]
    """타입은 직렬화 목적으로만 사용됩니다."""

    def __add__(
        self, other: ChatGenerationChunk | list[ChatGenerationChunk]
    ) -> ChatGenerationChunk:
        """두 개의 `ChatGenerationChunk`를 연결합니다.

        Args:
            other: 연결할 다른 `ChatGenerationChunk` 또는 `ChatGenerationChunk`의 리스트입니다.

        Raises:
            TypeError: other가 `ChatGenerationChunk` 또는 `ChatGenerationChunk`의
                리스트가 아닌 경우 발생합니다.

        Returns:
            self와 other로부터 연결된 새로운 `ChatGenerationChunk`입니다.
        """
        if isinstance(other, ChatGenerationChunk):
            generation_info = merge_dicts(
                self.generation_info or {},
                other.generation_info or {},
            )
            return ChatGenerationChunk(
                message=self.message + other.message,
                generation_info=generation_info or None,
            )
        if isinstance(other, list) and all(
            isinstance(x, ChatGenerationChunk) for x in other
        ):
            generation_info = merge_dicts(
                self.generation_info or {},
                *[chunk.generation_info for chunk in other if chunk.generation_info],
            )
            return ChatGenerationChunk(
                message=self.message + [chunk.message for chunk in other],
                generation_info=generation_info or None,
            )
        msg = f"unsupported operand type(s) for +: '{type(self)}' and '{type(other)}'"
        raise TypeError(msg)


def merge_chat_generation_chunks(
    chunks: list[ChatGenerationChunk],
) -> ChatGenerationChunk | None:
    """`ChatGenerationChunk`의 리스트를 단일 `ChatGenerationChunk`로 병합합니다.

    Args:
        chunks: 병합할 `ChatGenerationChunk`의 리스트입니다.

    Returns:
        병합된 `ChatGenerationChunk`입니다. 입력 리스트가 비어있으면 None을 반환합니다.
    """
    if not chunks:
        return None

    if len(chunks) == 1:
        return chunks[0]

    return chunks[0] + chunks[1:]
