"""함수 메시지."""

from typing import Any, Literal

from typing_extensions import override

from langchain_core.messages.base import (
    BaseMessage,
    BaseMessageChunk,
    merge_content,
)
from langchain_core.utils._merge import merge_dicts


class FunctionMessage(BaseMessage):
    """도구 실행 결과를 모델에 다시 전달하기 위한 메시지입니다.

    `FunctionMessage`는 `ToolMessage` 스키마의 이전 버전이며,
    `tool_call_id` 필드를 포함하지 않습니다.

    `tool_call_id` 필드는 도구 호출 요청과 도구 호출 응답을 연결하는 데 사용됩니다.
    채팅 모델이 여러 도구 호출을 병렬로 요청할 수 있는 상황에서 유용합니다.

    """

    name: str
    """실행된 함수의 이름입니다."""

    type: Literal["function"] = "function"
    """메시지의 타입입니다 (직렬화에 사용됨)."""


class FunctionMessageChunk(FunctionMessage, BaseMessageChunk):
    """함수 메시지 청크입니다."""

    # Ignoring mypy re-assignment here since we're overriding the value
    # to make sure that the chunk variant can be discriminated from the
    # non-chunk variant.
    type: Literal["FunctionMessageChunk"] = "FunctionMessageChunk"  # type: ignore[assignment]
    """메시지의 타입입니다 (직렬화에 사용됨)."""

    @override
    def __add__(self, other: Any) -> BaseMessageChunk:  # type: ignore[override]
        if isinstance(other, FunctionMessageChunk):
            if self.name != other.name:
                msg = "Cannot concatenate FunctionMessageChunks with different names."
                raise ValueError(msg)

            return self.__class__(
                name=self.name,
                content=merge_content(self.content, other.content),
                additional_kwargs=merge_dicts(
                    self.additional_kwargs, other.additional_kwargs
                ),
                response_metadata=merge_dicts(
                    self.response_metadata, other.response_metadata
                ),
                id=self.id,
            )

        return super().__add__(other)
