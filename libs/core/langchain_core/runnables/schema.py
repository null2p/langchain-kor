"""`Runnable` 객체와 함께 사용되는 타입 정의를 포함하는 모듈입니다."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from typing_extensions import NotRequired, TypedDict

if TYPE_CHECKING:
    from collections.abc import Sequence


class EventData(TypedDict, total=False):
    """스트리밍 이벤트와 연관된 데이터입니다."""

    input: Any
    """이벤트를 생성한 `Runnable`에 전달된 입력입니다.

    입력은 때때로 `Runnable`의 *시작* 시점에 사용 가능하고,
    때때로 `Runnable`의 *종료* 시점에 사용 가능합니다.

    `Runnable`이 입력을 스트리밍할 수 있는 경우, 정의상 입력은
    입력 스트리밍을 완료한 `Runnable`의 *종료* 시점까지 알 수 없습니다.
    """
    error: NotRequired[BaseException]
    """`Runnable` 실행 중 발생한 오류입니다.

    이 필드는 `Runnable`이 예외를 발생시킨 경우에만 사용 가능합니다.

    !!! version-added "Added in version 1.0.0"
    """
    output: Any
    """이벤트를 생성한 `Runnable`의 출력입니다.

    출력은 `Runnable`의 *종료* 시점에만 사용 가능합니다.

    대부분의 `Runnable` 객체의 경우, 이 필드는 `chunk` 필드에서 유추할 수 있지만,
    채팅 모델과 같은 특수한 경우의 `Runnable`에 대해서는 더 많은 정보를 반환할 수 있는
    예외가 있을 수 있습니다.
    """
    chunk: Any
    """이벤트를 생성한 출력의 스트리밍 청크입니다.

    청크는 일반적으로 덧셈을 지원하며, 청크를 더하면
    이벤트를 생성한 `Runnable`의 출력이 됩니다.
    """


class BaseStreamEvent(TypedDict):
    """스트리밍 이벤트입니다.

    `astream_events` 메서드에서 생성되는 스트리밍 이벤트의 스키마입니다.

    Example:
        ```python
        from langchain_core.runnables import RunnableLambda


        async def reverse(s: str) -> str:
            return s[::-1]


        chain = RunnableLambda(func=reverse)

        events = [event async for event in chain.astream_events("hello")]

        # Will produce the following events
        # (where some fields have been omitted for brevity):
        [
            {
                "data": {"input": "hello"},
                "event": "on_chain_start",
                "metadata": {},
                "name": "reverse",
                "tags": [],
            },
            {
                "data": {"chunk": "olleh"},
                "event": "on_chain_stream",
                "metadata": {},
                "name": "reverse",
                "tags": [],
            },
            {
                "data": {"output": "olleh"},
                "event": "on_chain_end",
                "metadata": {},
                "name": "reverse",
                "tags": [],
            },
        ]
        ```
    """

    event: str
    """이벤트 이름은 `on_[runnable_type]_(start|stream|end)` 형식입니다.

    Runnable 타입은 다음 중 하나입니다:

    - **llm** - 비채팅 모델에서 사용됩니다
    - **chat_model** - 채팅 모델에서 사용됩니다
    - **prompt** --  예: `ChatPromptTemplate`
    - **tool** -- `@tool` 데코레이터를 통해 정의되거나 `Tool`/`BaseTool`을 상속한 도구입니다
    - **chain** - 대부분의 `Runnable` 객체가 이 타입입니다

    또한 이벤트는 다음 중 하나로 분류됩니다:

    - **start** - `Runnable`이 시작될 때
    - **stream** - `Runnable`이 스트리밍 중일 때
    - **end* - `Runnable`이 종료될 때

    start, stream, end는 약간 다른 `data` 페이로드와 연관되어 있습니다.

    자세한 내용은 `EventData`에 대한 문서를 참조하세요.
    """
    run_id: str
    """주어진 `Runnable`의 실행을 추적하기 위해 무작위로 생성된 ID입니다.

    상위 `Runnable`의 실행 일부로 호출되는 각 하위 `Runnable`에는
    고유한 ID가 할당됩니다.
    """
    tags: NotRequired[list[str]]
    """이 이벤트를 생성한 `Runnable`과 연관된 태그입니다.

    태그는 항상 상위 `Runnable` 객체로부터 상속됩니다.

    태그는 `.with_config({"tags":  ["hello"]})`를 사용하여 `Runnable`에 바인딩하거나
    `.astream_events(..., {"tags": ["hello"]})`를 사용하여 런타임에 전달할 수 있습니다.
    """
    metadata: NotRequired[dict[str, Any]]
    """이 이벤트를 생성한 `Runnable`과 연관된 메타데이터입니다.

    메타데이터는 다음을 사용하여 `Runnable`에 바인딩할 수 있습니다:

        `.with_config({"metadata": { "foo": "bar" }})`

    또는 런타임에 다음을 사용하여 전달할 수 있습니다:

        `.astream_events(..., {"metadata": {"foo": "bar"}})`.
    """

    parent_ids: Sequence[str]
    """이 이벤트와 연관된 상위 ID의 리스트입니다.

    루트 이벤트는 빈 리스트를 가집니다.

    예를 들어, `Runnable` A가 `Runnable` B를 호출하는 경우, `Runnable` B가 생성한
    이벤트는 `parent_ids` 필드에 `Runnable` A의 ID를 가집니다.

    상위 ID의 순서는 루트 상위에서 직계 상위까지입니다.

    astream events API의 v2부터만 지원됩니다. v1은 빈 리스트를 반환합니다.
    """


class StandardStreamEvent(BaseStreamEvent):
    """이벤트 데이터에 대한 LangChain 규칙을 따르는 표준 스트림 이벤트입니다."""

    data: EventData
    """이벤트 데이터입니다.

    이벤트 데이터의 내용은 이벤트 타입에 따라 다릅니다.
    """
    name: str
    """이벤트를 생성한 `Runnable`의 이름입니다."""


class CustomStreamEvent(BaseStreamEvent):
    """사용자가 생성한 커스텀 스트림 이벤트입니다."""

    # Overwrite the event field to be more specific.
    event: Literal["on_custom_event"]  # type: ignore[misc]
    """이벤트 타입입니다."""
    name: str
    """이벤트에 대한 사용자 정의 이름입니다."""
    data: Any
    """이벤트와 연관된 데이터입니다. 자유 형식이며 무엇이든 될 수 있습니다."""


StreamEvent = StandardStreamEvent | CustomStreamEvent
