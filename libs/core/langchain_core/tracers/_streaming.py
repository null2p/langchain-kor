"""stream_log 및 astream events 구현에 사용되는 내부 tracer입니다."""

import typing
from collections.abc import AsyncIterator, Iterator
from uuid import UUID

T = typing.TypeVar("T")


# THIS IS USED IN LANGGRAPH.
@typing.runtime_checkable
class _StreamingCallbackHandler(typing.Protocol[T]):
    """스트리밍 콜백 핸들러를 위한 타입입니다.

    이것은 astream events와 astream log의 콜백 핸들러가
    모두 상속하는 공통 믹스인입니다.

    `tap_output_aiter` 메서드는 중간 결과에 대한 콜백을 생성하기 위해
    일부 컨텍스트에서 호출됩니다.
    """

    def tap_output_aiter(
        self, run_id: UUID, output: AsyncIterator[T]
    ) -> AsyncIterator[T]:
        """내부 astream_log 및 astream events 구현에 사용됩니다."""

    def tap_output_iter(self, run_id: UUID, output: Iterator[T]) -> Iterator[T]:
        """내부 astream_log 및 astream events 구현에 사용됩니다."""


__all__ = [
    "_StreamingCallbackHandler",
]
