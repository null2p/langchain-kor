"""속도 제한기 인터페이스와 인메모리 속도 제한기."""

from __future__ import annotations

import abc
import asyncio
import threading
import time


class BaseRateLimiter(abc.ABC):
    """속도 제한기를 위한 기본 클래스.

    기본 제한기는 동기 또는 비동기 컨텍스트에서 실행되는지에 따라 acquire 및 aacquire 메서드를 통해 사용됩니다.

    구현체는 블로킹 호출을 사용할 때 필요한 토큰을 획득하기 위한 타임아웃을 사용자가 지정할 수 있도록
    초기화 메서드에 timeout 매개변수를 자유롭게 추가할 수 있습니다.

    현재 제한사항:

    - 속도 제한 정보가 추적이나 콜백에 표시되지 않습니다. 즉, 채팅 모델을 호출하는 데 걸리는 총 시간에는
        토큰을 기다리는 시간과 요청을 수행하는 시간이 모두 포함됩니다.
    """

    @abc.abstractmethod
    def acquire(self, *, blocking: bool = True) -> bool:
        """속도 제한기에 필요한 토큰을 획득하려고 시도합니다.

        `blocking`이 `True`로 설정되면 이 메서드는 필요한 토큰이 사용 가능해질 때까지 차단됩니다.

        `blocking`이 `False`로 설정되면 메서드는 토큰 획득 시도의 결과를 즉시 반환합니다.

        Args:
            blocking: `True`인 경우 토큰이 사용 가능해질 때까지 메서드가 차단됩니다.
                `False`인 경우 시도 결과와 함께 즉시 반환됩니다.

        Returns:
            토큰이 성공적으로 획득되면 `True`, 그렇지 않으면 `False`.
        """

    @abc.abstractmethod
    async def aacquire(self, *, blocking: bool = True) -> bool:
        """속도 제한기에 필요한 토큰을 획득하려고 시도합니다.

        `blocking`이 `True`로 설정되면 이 메서드는 필요한 토큰이 사용 가능해질 때까지 차단됩니다.

        `blocking`이 `False`로 설정되면 메서드는 토큰 획득 시도의 결과를 즉시 반환합니다.

        Args:
            blocking: `True`인 경우 토큰이 사용 가능해질 때까지 메서드가 차단됩니다.
                `False`인 경우 시도 결과와 함께 즉시 반환됩니다.

        Returns:
            토큰이 성공적으로 획득되면 `True`, 그렇지 않으면 `False`.
        """


class InMemoryRateLimiter(BaseRateLimiter):
    """토큰 버킷 알고리즘 기반의 인메모리 속도 제한기.

    인메모리 속도 제한기이므로 서로 다른 프로세스 간에 속도 제한을 수행할 수 없습니다.

    속도 제한기는 시간 기반 속도 제한만 허용하며 입력 또는 출력에 대한 정보를 고려하지 않으므로
    요청 크기를 기반으로 속도 제한을 수행하는 데 사용할 수 없습니다.

    스레드 세이프하며 동기 또는 비동기 컨텍스트에서 모두 사용할 수 있습니다.

    인메모리 속도 제한기는 토큰 버킷을 기반으로 합니다. 버킷은 주어진 속도로 토큰으로 채워집니다.
    각 요청은 토큰을 소비합니다. 버킷에 충분한 토큰이 없으면 충분한 토큰이 생길 때까지 요청이 차단됩니다.

    이러한 토큰은 LLM 토큰과 아무 관련이 없습니다. 단지 주어진 시간에 수행할 수 있는 요청 수를
    추적하는 방법일 뿐입니다.

    현재 제한사항:

    - 속도 제한기는 서로 다른 프로세스 간에 작동하도록 설계되지 않았습니다.
        인메모리 속도 제한기이지만 스레드 세이프합니다.
    - 속도 제한기는 시간 기반 속도 제한만 지원합니다. 요청 크기나 기타 요인을 고려하지 않습니다.

    Example:
        ```python
        import time

        from langchain_core.rate_limiters import InMemoryRateLimiter

        rate_limiter = InMemoryRateLimiter(
            requests_per_second=0.1,  # <-- Can only make a request once every 10 seconds!!
            check_every_n_seconds=0.1,  # Wake up every 100 ms to check whether allowed to make a request,
            max_bucket_size=10,  # Controls the maximum burst size.
        )

        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(model_name="claude-sonnet-4-5", rate_limiter=rate_limiter)

        for _ in range(5):
            tic = time.time()
            model.invoke("hello")
            toc = time.time()
            print(toc - tic)
        ```
    """  # noqa: E501

    def __init__(
        self,
        *,
        requests_per_second: float = 1,
        check_every_n_seconds: float = 0.1,
        max_bucket_size: float = 1,
    ) -> None:
        """토큰 버킷 기반의 속도 제한기.

        이러한 토큰은 LLM 토큰과 아무 관련이 없습니다. 단지 주어진 시간에 수행할 수 있는 요청 수를
        추적하는 방법일 뿐입니다.

        이 속도 제한기는 스레드 환경에서 작동하도록 설계되었습니다.

        주어진 속도로 버킷을 토큰으로 채워 작동합니다. 각 요청은 주어진 수의 토큰을 소비합니다.
        버킷에 충분한 토큰이 없으면 충분한 토큰이 생길 때까지 요청이 차단됩니다.

        Args:
            requests_per_second: 초당 버킷에 추가할 토큰 수.
                토큰은 요청을 수행하는 데 사용할 수 있는 "크레딧"을 나타냅니다.
            check_every_n_seconds: 토큰이 사용 가능한지 확인하는 주기(초).
                소수점을 사용하여 초의 분수를 나타낼 수 있습니다.
            max_bucket_size: 버킷에 있을 수 있는 최대 토큰 수.
                최소 `1`이어야 합니다. 요청의 버스트를 방지하는 데 사용됩니다.
        """
        # Number of requests that we can make per second.
        self.requests_per_second = requests_per_second
        # Number of tokens in the bucket.
        self.available_tokens = 0.0
        self.max_bucket_size = max_bucket_size
        # A lock to ensure that tokens can only be consumed by one thread
        # at a given time.
        self._consume_lock = threading.Lock()
        # The last time we tried to consume tokens.
        self.last: float | None = None
        self.check_every_n_seconds = check_every_n_seconds

    def _consume(self) -> bool:
        """토큰을 소비하려고 시도합니다.

        Returns:
            True는 토큰이 소비되었으며 호출자가 요청을 진행할 수 있음을 의미합니다.
            False는 토큰이 소비되지 않았으며 호출자가 나중에 다시 시도해야 함을 의미합니다.
        """
        with self._consume_lock:
            now = time.monotonic()

            # initialize on first call to avoid a burst
            if self.last is None:
                self.last = now

            elapsed = now - self.last

            if elapsed * self.requests_per_second >= 1:
                self.available_tokens += elapsed * self.requests_per_second
                self.last = now

            # Make sure that we don't exceed the bucket size.
            # This is used to prevent bursts of requests.
            self.available_tokens = min(self.available_tokens, self.max_bucket_size)

            # As long as we have at least one token, we can proceed.
            if self.available_tokens >= 1:
                self.available_tokens -= 1
                return True

            return False

    def acquire(self, *, blocking: bool = True) -> bool:
        """속도 제한기에서 토큰을 획득하려고 시도합니다.

        `blocking`이 `True`로 설정되면 이 메서드는 필요한 토큰이 사용 가능해질 때까지 차단됩니다.

        `blocking`이 `False`로 설정되면 메서드는 토큰 획득 시도의 결과를 즉시 반환합니다.

        Args:
            blocking: `True`인 경우 토큰이 사용 가능해질 때까지 메서드가 차단됩니다.
                `False`인 경우 시도 결과와 함께 즉시 반환됩니다.

        Returns:
            토큰이 성공적으로 획득되면 `True`, 그렇지 않으면 `False`.
        """
        if not blocking:
            return self._consume()

        while not self._consume():
            time.sleep(self.check_every_n_seconds)
        return True

    async def aacquire(self, *, blocking: bool = True) -> bool:
        """속도 제한기에서 토큰을 획득하려고 시도합니다. 비동기 버전.

        `blocking`이 `True`로 설정되면 이 메서드는 필요한 토큰이 사용 가능해질 때까지 차단됩니다.

        `blocking`이 `False`로 설정되면 메서드는 토큰 획득 시도의 결과를 즉시 반환합니다.

        Args:
            blocking: `True`인 경우 토큰이 사용 가능해질 때까지 메서드가 차단됩니다.
                `False`인 경우 시도 결과와 함께 즉시 반환됩니다.

        Returns:
            토큰이 성공적으로 획득되면 `True`, 그렇지 않으면 `False`.
        """
        if not blocking:
            return self._consume()

        while not self._consume():  # noqa: ASYNC110
            # This code ignores the ASYNC110 warning which is a false positive in this
            # case.
            # There is no external actor that can mark that the Event is done
            # since the tokens are managed by the rate limiter itself.
            # It needs to wake up to re-fill the tokens.
            # https://docs.astral.sh/ruff/rules/async-busy-wait/
            await asyncio.sleep(self.check_every_n_seconds)
        return True


__all__ = [
    "BaseRateLimiter",
    "InMemoryRateLimiter",
]
