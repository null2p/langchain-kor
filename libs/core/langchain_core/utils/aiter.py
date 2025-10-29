"""비동기 이터레이터 유틸리티.

다음 소스에서 수정함:
https://github.com/maxfischer2781/asyncstdlib/blob/master/asyncstdlib/itertools.py
MIT 라이센스.
"""

from collections import deque
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterator,
)
from contextlib import AbstractAsyncContextManager
from types import TracebackType
from typing import (
    Any,
    Generic,
    TypeVar,
    cast,
    overload,
)

from typing_extensions import override

T = TypeVar("T")

_no_default = object()


# https://github.com/python/cpython/blob/main/Lib/test/test_asyncgen.py#L54
# before 3.10, the builtin anext() was not available
def py_anext(
    iterator: AsyncIterator[T], default: T | Any = _no_default
) -> Awaitable[T | Any | None]:
    """테스트 목적의 순수 Python anext() 구현.

    내장 anext() C 구현과 매우 유사합니다.
    내부 코루틴 메커니즘의 내장 구현을 __anext__() 및 send() 또는
    throw()의 C 구현과 비교하는 데 사용할 수 있습니다.

    Args:
        iterator: 진행할 비동기 이터레이터.
        default: 이터레이터가 소진되었을 때 반환할 값.
            제공되지 않으면 StopAsyncIteration 예외가 발생합니다.

    Returns:
        이터레이터의 다음 값 또는 이터레이터가 소진된 경우 기본값.

    Raises:
        TypeError: 이터레이터가 비동기 이터레이터가 아닌 경우.
    """
    try:
        __anext__ = cast(
            "Callable[[AsyncIterator[T]], Awaitable[T]]", type(iterator).__anext__
        )
    except AttributeError as e:
        msg = f"{iterator!r} is not an async iterator"
        raise TypeError(msg) from e

    if default is _no_default:
        return __anext__(iterator)

    async def anext_impl() -> T | Any:
        try:
            # The C code is way more low-level than this, as it implements
            # all methods of the iterator protocol. In this implementation
            # we're relying on higher-level coroutine concepts, but that's
            # exactly what we want -- crosstest pure-Python high-level
            # implementation and low-level C anext() iterators.
            return await __anext__(iterator)
        except StopAsyncIteration:
            return default

    return anext_impl()


class NoLock:
    """적절한 인터페이스를 제공하지만 보호 기능이 없는 더미 락."""

    async def __aenter__(self) -> None:
        """아무 작업도 수행하지 않습니다."""

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        """False를 반환하며, 예외를 억제하지 않습니다."""
        return False


async def tee_peer(
    iterator: AsyncIterator[T],
    # the buffer specific to this peer
    buffer: deque[T],
    # the buffers of all peers, including our own
    peers: list[deque[T]],
    lock: AbstractAsyncContextManager[Any],
) -> AsyncGenerator[T, None]:
    """`tee`의 개별 이터레이터.

    이 함수는 공유 이터레이터 `iterator`로부터 항목을 생성하는 제너레이터입니다.
    가장 덜 진행된 이터레이터가 해당 항목을 생성할 때까지 항목을 버퍼링합니다.
    버퍼는 모든 다른 피어와 공유됩니다.

    Args:
        iterator: 공유 이터레이터.
        buffer: 이 피어를 위한 버퍼.
        peers: 모든 피어의 버퍼.
        lock: 공유 버퍼에 대한 접근을 동기화하기 위한 락.

    Yields:
        공유 이터레이터의 다음 항목.
    """
    try:
        while True:
            if not buffer:
                async with lock:
                    # Another peer produced an item while we were waiting for the lock.
                    # Proceed with the next loop iteration to yield the item.
                    if buffer:
                        continue
                    try:
                        item = await iterator.__anext__()
                    except StopAsyncIteration:
                        break
                    else:
                        # Append to all buffers, including our own. We'll fetch our
                        # item from the buffer again, instead of yielding it directly.
                        # This ensures the proper item ordering if any of our peers
                        # are fetching items concurrently. They may have buffered their
                        # item already.
                        for peer_buffer in peers:
                            peer_buffer.append(item)
            yield buffer.popleft()
    finally:
        async with lock:
            # this peer is done - remove its buffer
            for idx, peer_buffer in enumerate(peers):  # pragma: no branch
                if peer_buffer is buffer:
                    peers.pop(idx)
                    break
            # if we are the last peer, try and close the iterator
            if not peers and hasattr(iterator, "aclose"):
                await iterator.aclose()


class Tee(Generic[T]):
    """`iterable`에 대해 `n`개의 독립적인 비동기 이터레이터를 생성합니다.

    단일 `iterable`을 여러 이터레이터로 분할하며, 각각은 동일한 순서로
    동일한 항목을 제공합니다.
    모든 자식 이터레이터는 개별적으로 진행될 수 있지만 `iterable`의 동일한
    항목을 공유합니다 -- 가장 진행된 이터레이터가 항목을 검색하면,
    가장 덜 진행된 이터레이터도 해당 항목을 생성할 때까지 버퍼링됩니다.
    `tee`는 지연 방식으로 작동하며, 모든 이터레이터가 진행되는 한
    무한 `iterable`을 처리할 수 있습니다.

    ```python
    async def derivative(sensor_data):
        previous, current = a.tee(sensor_data, n=2)
        await a.anext(previous)  # advance one iterator
        return a.map(operator.sub, previous, current)
    ```

    `itertools.tee`와 달리 `.tee`는 :py`tuple` 대신 커스텀 타입을 반환합니다.
    튜플처럼 인덱싱, 반복 및 언패킹하여 자식 이터레이터를 가져올 수 있습니다.
    또한 `.tee.aclose` 메서드는 모든 자식을 즉시 닫으며,
    동일한 효과를 위해 `async with` 컨텍스트에서 사용할 수 있습니다.

    `iterable`이 이터레이터이고 다른 곳에서 읽히는 경우, `tee`는 해당 항목을
    제공하지 *않습니다*. 또한 `tee`는 마지막 이터레이터가 항목을 생성할 때까지
    각 항목을 내부적으로 버퍼링해야 합니다. 가장 진행된 이터레이터와
    가장 덜 진행된 이터레이터의 차이가 큰 경우, :py`list`를 사용하는 것이
    더 효율적입니다(하지만 지연 방식은 아닙니다).

    기본 iterable이 동시성 안전(`anext`를 동시에 await 가능)한 경우,
    결과 이터레이터도 동시성 안전합니다. 그렇지 않으면, 단 하나의
    "가장 진행된" 이터레이터만 있는 경우 이터레이터가 안전합니다.
    `anext`의 순차적 사용을 강제하려면 `lock`을 제공하세요
    - 예: :py:mod:`asyncio` 애플리케이션의 :py`asyncio.Lock` 인스턴스 -
    그러면 접근이 자동으로 동기화됩니다.

    """

    def __init__(
        self,
        iterable: AsyncIterator[T],
        n: int = 2,
        *,
        lock: AbstractAsyncContextManager[Any] | None = None,
    ):
        """`tee`를 생성합니다.

        Args:
            iterable: 분할할 iterable.
            n: 생성할 이터레이터의 개수.
            lock: 공유 버퍼에 대한 접근을 동기화하기 위한 락.

        """
        self._iterator = iterable.__aiter__()  # before 3.10 aiter() doesn't exist
        self._buffers: list[deque[T]] = [deque() for _ in range(n)]
        self._children = tuple(
            tee_peer(
                iterator=self._iterator,
                buffer=buffer,
                peers=self._buffers,
                lock=lock if lock is not None else NoLock(),
            )
            for buffer in self._buffers
        )

    def __len__(self) -> int:
        """자식 이터레이터의 개수를 반환합니다."""
        return len(self._children)

    @overload
    def __getitem__(self, item: int) -> AsyncIterator[T]: ...

    @overload
    def __getitem__(self, item: slice) -> tuple[AsyncIterator[T], ...]: ...

    def __getitem__(
        self, item: int | slice
    ) -> AsyncIterator[T] | tuple[AsyncIterator[T], ...]:
        """주어진 인덱스 또는 슬라이스에 대한 자식 이터레이터를 반환합니다."""
        return self._children[item]

    def __iter__(self) -> Iterator[AsyncIterator[T]]:
        """자식 이터레이터를 반복합니다.

        Yields:
            자식 이터레이터.
        """
        yield from self._children

    async def __aenter__(self) -> "Tee[T]":
        """tee 인스턴스를 반환합니다."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        """모든 자식 이터레이터를 닫습니다.

        Returns:
            False, 예외를 억제하지 않습니다.
        """
        await self.aclose()
        return False

    async def aclose(self) -> None:
        """모든 자식 이터레이터를 비동기로 닫습니다."""
        for child in self._children:
            await child.aclose()


atee = Tee


class aclosing(AbstractAsyncContextManager):  # noqa: N801
    """`aclose()` 메서드가 있는 AsyncGenerator를 래핑하는 비동기 컨텍스트 매니저.

    다음과 같은 코드:

    ```python
    async with aclosing(<module>.fetch(<arguments>)) as agen:
        <block>
    ```

    는 다음과 동일합니다:

    ```python
    agen = <module>.fetch(<arguments>)
    try:
        <block>
    finally:
        await agen.aclose()

    ```
    """

    def __init__(self, thing: AsyncGenerator[Any, Any] | AsyncIterator[Any]) -> None:
        """컨텍스트 매니저를 생성합니다.

        Args:
            thing: 래핑할 리소스.
        """
        self.thing = thing

    @override
    async def __aenter__(self) -> AsyncGenerator[Any, Any] | AsyncIterator[Any]:
        return self.thing

    @override
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if hasattr(self.thing, "aclose"):
            await self.thing.aclose()


async def abatch_iterate(
    size: int, iterable: AsyncIterable[T]
) -> AsyncIterator[list[T]]:
    """비동기 iterable을 위한 배치 처리 유틸리티 함수.

    Args:
        size: 배치의 크기.
        iterable: 배치 처리할 비동기 iterable.

    Yields:
        배치.
    """
    batch: list[T] = []
    async for element in iterable:
        if len(batch) < size:
            batch.append(element)

        if len(batch) >= size:
            yield batch
            batch = []

    if batch:
        yield batch
