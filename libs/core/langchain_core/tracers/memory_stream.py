"""두 코루틴 간의 통신을 위한 메모리 스트림을 구현하는 모듈.

이 모듈은 메모리 채널을 사용하여 두 코루틴 간에 통신하는 방법을 제공합니다.
작성자와 리더는 동일한 이벤트 루프에 있거나 다른 이벤트 루프에 있을 수 있습니다.
다른 이벤트 루프에 있는 경우 다른 스레드에도 있게 됩니다.

코드에서 동기 및 비동기가 혼합되어 사용되는 상황에서 유용합니다.
"""

import asyncio
from asyncio import AbstractEventLoop, Queue
from collections.abc import AsyncIterator
from typing import Generic, TypeVar

T = TypeVar("T")


class _SendStream(Generic[T]):
    def __init__(
        self, reader_loop: AbstractEventLoop, queue: Queue, done: object
    ) -> None:
        """큐와 done 객체를 위한 작성자를 생성합니다.

        Args:
            reader_loop: 작성자에 사용할 이벤트 루프. 이 루프는 큐에 대한 쓰기를
                         예약하는 데 사용됩니다.
            queue: 쓸 큐. 이것은 asyncio 큐입니다.
            done: 작성자가 완료되었음을 나타내는 특수 센티넬 객체.
        """
        self._reader_loop = reader_loop
        self._queue = queue
        self._done = done

    async def send(self, item: T) -> None:
        """원래 루프를 사용하여 큐에 쓸 항목을 예약합니다.

        이것은 await할 수 있는 코루틴입니다.

        Args:
            item: 큐에 쓸 항목.
        """
        return self.send_nowait(item)

    def send_nowait(self, item: T) -> None:
        """원래 루프를 사용하여 큐에 쓸 항목을 예약합니다.

        이것은 논블로킹 호출입니다.

        Args:
            item: 큐에 쓸 항목.

        Raises:
            RuntimeError: 큐에 쓰려고 할 때 이벤트 루프가 이미 닫힌 경우.
        """
        try:
            self._reader_loop.call_soon_threadsafe(self._queue.put_nowait, item)
        except RuntimeError:
            if not self._reader_loop.is_closed():
                raise  # Raise the exception if the loop is not closed

    async def aclose(self) -> None:
        """원래 루프를 사용하여 큐에 done 객체를 쓰도록 비동기로 예약합니다."""
        return self.close()

    def close(self) -> None:
        """원래 루프를 사용하여 큐에 done 객체를 쓰도록 예약합니다.

        이것은 논블로킹 호출입니다.

        Raises:
            RuntimeError: 큐에 쓰려고 할 때 이벤트 루프가 이미 닫힌 경우.
        """
        try:
            self._reader_loop.call_soon_threadsafe(self._queue.put_nowait, self._done)
        except RuntimeError:
            if not self._reader_loop.is_closed():
                raise  # Raise the exception if the loop is not closed


class _ReceiveStream(Generic[T]):
    def __init__(self, queue: Queue, done: object) -> None:
        """큐와 done 객체를 위한 리더를 생성합니다.

        이 리더는 채널에 전달된 루프와 동일한 루프에서 사용되어야 합니다.
        """
        self._queue = queue
        self._done = done
        self._is_closed = False

    async def __aiter__(self) -> AsyncIterator[T]:
        while True:
            item = await self._queue.get()
            if item is self._done:
                self._is_closed = True
                break
            yield item


class _MemoryStream(Generic[T]):
    """다른 스레드에 있더라도 작성자에서 리더로 데이터를 스트리밍합니다.

    두 코루틴 간의 통신에 asyncio 큐를 사용합니다. 이 구현은
    작성자와 리더 코루틴이 두 개의 다른 이벤트 루프에 속하더라도 작동해야 합니다
    (예: 메인 스레드의 이벤트 루프에서 실행되는 것과
    백그라운드 스레드의 이벤트 루프에서 실행되는 것).

    이 구현은 단일 작성자와 단일 리더와 함께 사용하도록 되어 있습니다.

    이것은 LangChain의 내부 구현입니다. 직접 사용하지 마세요.
    """

    def __init__(self, loop: AbstractEventLoop) -> None:
        """주어진 루프에 대한 채널을 생성합니다.

        Args:
            loop: 채널에 사용할 이벤트 루프. 리더는 이 생성자에 전달된 것과
                  동일한 루프에서 실행되는 것으로 가정됩니다.
                  이것은 런타임에 검증되지 않습니다.
        """
        self._loop = loop
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=0)
        self._done = object()

    def get_send_stream(self) -> _SendStream[T]:
        """채널을 위한 작성자를 가져옵니다.

        Returns:
            채널을 위한 작성자.
        """
        return _SendStream[T](
            reader_loop=self._loop, queue=self._queue, done=self._done
        )

    def get_receive_stream(self) -> _ReceiveStream[T]:
        """채널을 위한 리더를 가져옵니다.

        Returns:
            채널을 위한 리더.
        """
        return _ReceiveStream[T](queue=self._queue, done=self._done)
