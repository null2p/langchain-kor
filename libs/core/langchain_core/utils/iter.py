"""반복자 작업을 위한 유틸리티."""

from collections import deque
from collections.abc import Generator, Iterable, Iterator
from contextlib import AbstractContextManager
from itertools import islice
from types import TracebackType
from typing import (
    Any,
    Generic,
    Literal,
    TypeVar,
    overload,
)

T = TypeVar("T")


class NoLock:
    """적절한 인터페이스를 제공하지만 보호 기능은 없는 더미 락입니다."""

    def __enter__(self) -> None:
        """아무것도 하지 않습니다."""

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        """False를 반환합니다 (예외가 억제되지 않음)."""
        return False


def tee_peer(
    iterator: Iterator[T],
    # the buffer specific to this peer
    buffer: deque[T],
    # the buffers of all peers, including our own
    peers: list[deque[T]],
    lock: AbstractContextManager[Any],
) -> Generator[T, None, None]:
    """`.tee`의 개별 반복자입니다.

    이 함수는 공유 반복자 `iterator`에서 항목을 생성하는 제너레이터입니다.
    가장 뒤처진 반복자도 항목을 생성할 때까지 항목을 버퍼링합니다.
    버퍼는 모든 다른 피어와 공유됩니다.

    Args:
        iterator: 공유 반복자.
        buffer: 이 피어의 버퍼.
        peers: 모든 피어의 버퍼.
        lock: 공유 버퍼에 대한 접근을 동기화하는 락.

    Yields:
        공유 반복자의 다음 항목.
    """
    try:
        while True:
            if not buffer:
                with lock:
                    # Another peer produced an item while we were waiting for the lock.
                    # Proceed with the next loop iteration to yield the item.
                    if buffer:
                        continue
                    try:
                        item = next(iterator)
                    except StopIteration:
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
        with lock:
            # this peer is done - remove its buffer
            for idx, peer_buffer in enumerate(peers):  # pragma: no branch
                if peer_buffer is buffer:
                    peers.pop(idx)
                    break
            # if we are the last peer, try and close the iterator
            if not peers and hasattr(iterator, "close"):
                iterator.close()


class Tee(Generic[T]):
    """`iterable`에 대해 `n`개의 개별 비동기 반복자를 생성합니다.

    단일 `iterable`을 여러 반복자로 분할하며, 각 반복자는 동일한 순서로 동일한 항목을 제공합니다.
    모든 자식 반복자는 개별적으로 진행될 수 있지만 `iterable`의 동일한 항목을 공유합니다.
    가장 앞선 반복자가 항목을 검색하면, 가장 뒤처진 반복자도 해당 항목을 생성할 때까지 버퍼링됩니다.
    `tee`는 지연 방식으로 작동하며, 모든 반복자가 진행되는 한 무한 `iterable`을 처리할 수 있습니다.

    ```python
    async def derivative(sensor_data):
        previous, current = a.tee(sensor_data, n=2)
        await a.anext(previous)  # advance one iterator
        return a.map(operator.sub, previous, current)
    ```

    `itertools.tee`와 달리, `.tee`는 :py`tuple` 대신 사용자 정의 타입을 반환합니다.
    튜플처럼 인덱싱, 반복 및 언팩하여 자식 반복자를 가져올 수 있습니다.
    또한 `.tee.aclose` 메서드는 모든 자식을 즉시 닫으며,
    동일한 효과를 위해 `async with` 컨텍스트에서 사용할 수 있습니다.

    `iterable`이 반복자이고 다른 곳에서 읽는 경우, `tee`는 이러한 항목을 제공하지 *않습니다*.
    또한 `tee`는 마지막 반복자가 항목을 생성할 때까지 각 항목을 내부적으로 버퍼링해야 합니다.
    가장 앞선 반복자와 가장 뒤처진 반복자가 대부분의 데이터로 차이가 나는 경우,
    :py`list`를 사용하는 것이 더 효율적입니다(하지만 지연 방식은 아님).

    기본 iterable이 동시성 안전(`anext`가 동시에 대기될 수 있음)한 경우,
    결과 반복자도 동시성 안전합니다. 그렇지 않으면, 단 하나의 "가장 앞선" 반복자만 있는 경우에만 반복자가 안전합니다.
    `anext`의 순차적 사용을 강제하려면 `lock`을 제공하십시오.
    예를 들어 :py:mod:`asyncio` 애플리케이션의 :py`asyncio.Lock` 인스턴스를 사용하면
    액세스가 자동으로 동기화됩니다.

    """

    def __init__(
        self,
        iterable: Iterator[T],
        n: int = 2,
        *,
        lock: AbstractContextManager[Any] | None = None,
    ):
        """`tee`를 생성합니다.

        Args:
            iterable: 분할할 iterable.
            n: 생성할 반복자의 수.
            lock: 공유 버퍼에 대한 접근을 동기화하는 락.

        """
        self._iterator = iter(iterable)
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
        """자식 반복자의 수를 반환합니다."""
        return len(self._children)

    @overload
    def __getitem__(self, item: int) -> Iterator[T]: ...

    @overload
    def __getitem__(self, item: slice) -> tuple[Iterator[T], ...]: ...

    def __getitem__(self, item: int | slice) -> Iterator[T] | tuple[Iterator[T], ...]:
        """주어진 인덱스 또는 슬라이스의 자식 반복자를 반환합니다."""
        return self._children[item]

    def __iter__(self) -> Iterator[Iterator[T]]:
        """자식 반복자에 대한 반복자를 반환합니다.

        Yields:
            자식 반복자들.
        """
        yield from self._children

    def __enter__(self) -> "Tee[T]":
        """Tee 인스턴스를 반환합니다."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        """모든 자식 반복자를 닫습니다.

        Returns:
            False (예외가 억제되지 않음).
        """
        self.close()
        return False

    def close(self) -> None:
        """모든 자식 반복자를 닫습니다."""
        for child in self._children:
            child.close()


# Why this is needed https://stackoverflow.com/a/44638570
safetee = Tee


def batch_iterate(size: int | None, iterable: Iterable[T]) -> Iterator[list[T]]:
    """배치 처리 유틸리티 함수입니다.

    Args:
        size: 배치의 크기. `None`인 경우 단일 배치를 반환합니다.
        iterable: 배치 처리할 iterable.

    Yields:
        iterable의 배치들.
    """
    it = iter(iterable)
    while True:
        chunk = list(islice(it, size))
        if not chunk:
            return
        yield chunk
