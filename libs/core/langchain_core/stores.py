"""**Store**는 key-value 저장소 및 스토리지 헬퍼를 구현합니다.

이 모듈은 간단한 key-value 인터페이스를 준수하는 다양한
key-value 저장소의 구현을 제공합니다.

이러한 저장소의 주요 목표는 캐싱 구현을 지원하는 것입니다.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import (
    Any,
    Generic,
    TypeVar,
)

from typing_extensions import override

from langchain_core.exceptions import LangChainException
from langchain_core.runnables import run_in_executor

K = TypeVar("K")
V = TypeVar("V")


class BaseStore(ABC, Generic[K, V]):
    """key-value 저장소를 위한 추상 인터페이스입니다.

    이는 다른 key-value 저장소의 세부 사항을 추상화하기 위한 인터페이스입니다.
    key-value 쌍을 가져오기, 설정, 삭제하기 위한 간단한 인터페이스를 제공합니다.

    기본 메서드는 여러 key-value 쌍을 한 번에 가져오기, 설정, 삭제하기 위한
    `mget`, `mset`, `mdelete`입니다. `yield_keys` 메서드는 주어진 접두사와 일치하는
    키를 반복하는 데 사용됩니다.

    이러한 메서드의 비동기 버전도 제공되며, 비동기 컨텍스트에서 사용하도록
    의도되었습니다. 비동기 메서드는 `a` 접두사로 명명됩니다.
    예: `amget`, `amset`, `amdelete`, `ayield_keys`.

    기본적으로 `amget`, `amset`, `amdelete`, `ayield_keys` 메서드는
    동기 메서드를 사용하여 구현됩니다. 저장소가 비동기 작업을 기본적으로 지원할 수 있다면
    이러한 메서드를 오버라이드해야 합니다.

    설계상 메서드는 단일 키나 값이 아닌 키와 값의 배치만 허용합니다.
    이는 저장소로의 왕복을 절약함으로써 일반적으로 더 효율적인 배치 작업을
    하도록 사용자 코드를 강제하기 위해 수행됩니다.

    Examples:
        ```python
        from langchain.storage import BaseStore


        class MyInMemoryStore(BaseStore[str, int]):
            def __init__(self) -> None:
                self.store: dict[str, int] = {}

            def mget(self, keys: Sequence[str]) -> list[int | None]:
                return [self.store.get(key) for key in keys]

            def mset(self, key_value_pairs: Sequence[tuple[str, int]]) -> None:
                for key, value in key_value_pairs:
                    self.store[key] = value

            def mdelete(self, keys: Sequence[str]) -> None:
                for key in keys:
                    if key in self.store:
                        del self.store[key]

            def yield_keys(self, prefix: str | None = None) -> Iterator[str]:
                if prefix is None:
                    yield from self.store.keys()
                else:
                    for key in self.store.keys():
                        if key.startswith(prefix):
                            yield key
        ```
    """

    @abstractmethod
    def mget(self, keys: Sequence[K]) -> list[V | None]:
        """주어진 키와 연결된 값을 가져옵니다.

        Args:
            keys: 키의 시퀀스

        Returns:
            키와 연결된 선택적 값의 시퀀스.
            키를 찾을 수 없으면 해당 값은 `None`이 됩니다.
        """

    async def amget(self, keys: Sequence[K]) -> list[V | None]:
        """주어진 키와 연결된 값을 비동기적으로 가져옵니다.

        Args:
            keys: 키의 시퀀스

        Returns:
            키와 연결된 선택적 값의 시퀀스.
            키를 찾을 수 없으면 해당 값은 `None`이 됩니다.
        """
        return await run_in_executor(None, self.mget, keys)

    @abstractmethod
    def mset(self, key_value_pairs: Sequence[tuple[K, V]]) -> None:
        """주어진 키에 대한 값을 설정합니다.

        Args:
            key_value_pairs: key-value 쌍의 시퀀스
        """

    async def amset(self, key_value_pairs: Sequence[tuple[K, V]]) -> None:
        """주어진 키에 대한 값을 비동기적으로 설정합니다.

        Args:
            key_value_pairs: key-value 쌍의 시퀀스
        """
        return await run_in_executor(None, self.mset, key_value_pairs)

    @abstractmethod
    def mdelete(self, keys: Sequence[K]) -> None:
        """주어진 키와 연결된 값을 삭제합니다.

        Args:
            keys: 삭제할 키의 시퀀스
        """

    async def amdelete(self, keys: Sequence[K]) -> None:
        """주어진 키와 연결된 값을 비동기적으로 삭제합니다.

        Args:
            keys: 삭제할 키의 시퀀스
        """
        return await run_in_executor(None, self.mdelete, keys)

    @abstractmethod
    def yield_keys(self, *, prefix: str | None = None) -> Iterator[K] | Iterator[str]:
        """주어진 접두사와 일치하는 키에 대한 이터레이터를 가져옵니다.

        Args:
            prefix: 일치시킬 접두사

        Yields:
            주어진 접두사와 일치하는 키에 대한 이터레이터.
            이 메서드는 주어진 저장소에 더 적합한 타입(K 또는 str)의
            이터레이터를 반환할 수 있습니다.
        """

    async def ayield_keys(
        self, *, prefix: str | None = None
    ) -> AsyncIterator[K] | AsyncIterator[str]:
        """주어진 접두사와 일치하는 키에 대한 이터레이터를 비동기적으로 가져옵니다.

        Args:
            prefix: 일치시킬 접두사

        Yields:
            주어진 접두사와 일치하는 키.
            이 메서드는 주어진 저장소에 더 적합한 타입(K 또는 str)의
            이터레이터를 반환할 수 있습니다.
        """
        iterator = await run_in_executor(None, self.yield_keys, prefix=prefix)
        done = object()
        while True:
            item = await run_in_executor(None, lambda it: next(it, done), iterator)
            if item is done:
                break
            yield item  # type: ignore[misc]


ByteStore = BaseStore[str, bytes]


class InMemoryBaseStore(BaseStore[str, V], Generic[V]):
    """딕셔너리를 사용한 BaseStore의 인메모리 구현입니다."""

    def __init__(self) -> None:
        """빈 저장소로 초기화합니다."""
        self.store: dict[str, V] = {}

    @override
    def mget(self, keys: Sequence[str]) -> list[V | None]:
        return [self.store.get(key) for key in keys]

    @override
    async def amget(self, keys: Sequence[str]) -> list[V | None]:
        return self.mget(keys)

    @override
    def mset(self, key_value_pairs: Sequence[tuple[str, V]]) -> None:
        for key, value in key_value_pairs:
            self.store[key] = value

    @override
    async def amset(self, key_value_pairs: Sequence[tuple[str, V]]) -> None:
        return self.mset(key_value_pairs)

    @override
    def mdelete(self, keys: Sequence[str]) -> None:
        for key in keys:
            if key in self.store:
                del self.store[key]

    @override
    async def amdelete(self, keys: Sequence[str]) -> None:
        self.mdelete(keys)

    def yield_keys(self, prefix: str | None = None) -> Iterator[str]:
        """주어진 접두사와 일치하는 키에 대한 이터레이터를 가져옵니다.

        Args:
            prefix: 일치시킬 접두사

        Yields:
            주어진 접두사와 일치하는 키
        """
        if prefix is None:
            yield from self.store.keys()
        else:
            for key in self.store:
                if key.startswith(prefix):
                    yield key

    async def ayield_keys(self, prefix: str | None = None) -> AsyncIterator[str]:
        """주어진 접두사와 일치하는 키에 대한 비동기 이터레이터를 비동기적으로 가져옵니다.

        Args:
            prefix: 일치시킬 접두사

        Yields:
            주어진 접두사와 일치하는 키
        """
        if prefix is None:
            for key in self.store:
                yield key
        else:
            for key in self.store:
                if key.startswith(prefix):
                    yield key


class InMemoryStore(InMemoryBaseStore[Any]):
    """모든 타입의 데이터를 위한 인메모리 저장소입니다.

    Attributes:
        store: key-value 쌍을 저장하는 기본 딕셔너리

    Examples:
        ```python
        from langchain.storage import InMemoryStore

        store = InMemoryStore()
        store.mset([("key1", "value1"), ("key2", "value2")])
        store.mget(["key1", "key2"])
        # ['value1', 'value2']
        store.mdelete(["key1"])
        list(store.yield_keys())
        # ['key2']
        list(store.yield_keys(prefix="k"))
        # ['key2']
        ```
    """


class InMemoryByteStore(InMemoryBaseStore[bytes]):
    """바이트를 위한 인메모리 저장소입니다.

    Attributes:
        store: key-value 쌍을 저장하는 기본 딕셔너리

    Examples:
        ```python
        from langchain.storage import InMemoryByteStore

        store = InMemoryByteStore()
        store.mset([("key1", b"value1"), ("key2", b"value2")])
        store.mget(["key1", "key2"])
        # [b'value1', b'value2']
        store.mdelete(["key1"])
        list(store.yield_keys())
        # ['key2']
        list(store.yield_keys(prefix="k"))
        # ['key2']
        ```
    """


class InvalidKeyException(LangChainException):
    """키가 유효하지 않을 때 발생합니다 (예: 잘못된 문자를 사용하는 경우)."""
