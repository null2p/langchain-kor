"""에이전트를 위한 도구 재시도 미들웨어."""

from __future__ import annotations

import asyncio
import random
import time
from typing import TYPE_CHECKING, Literal

from langchain_core.messages import ToolMessage

from langchain.agents.middleware.types import AgentMiddleware

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langgraph.types import Command

    from langchain.tools import BaseTool
    from langchain.tools.tool_node import ToolCallRequest


class ToolRetryMiddleware(AgentMiddleware):
    """구성 가능한 백오프로 실패한 도구 호출을 자동으로 재시도하는 미들웨어.

    특정 예외에 대한 재시도 및 지수 백오프를 지원합니다.

    Examples:
        기본 설정으로 기본 사용법 (2번 재시도, 지수 백오프):
        ```python
        from langchain.agents import create_agent
        from langchain.agents.middleware import ToolRetryMiddleware

        agent = create_agent(model, tools=[search_tool], middleware=[ToolRetryMiddleware()])
        ```

        특정 예외만 재시도:
        ```python
        from requests.exceptions import RequestException, Timeout

        retry = ToolRetryMiddleware(
            max_retries=4,
            retry_on=(RequestException, Timeout),
            backoff_factor=1.5,
        )
        ```

        커스텀 예외 필터링:
        ```python
        from requests.exceptions import HTTPError


        def should_retry(exc: Exception) -> bool:
            # 5xx 에러에만 재시도
            if isinstance(exc, HTTPError):
                return 500 <= exc.status_code < 600
            return False


        retry = ToolRetryMiddleware(
            max_retries=3,
            retry_on=should_retry,
        )
        ```

        커스텀 에러 처리와 함께 특정 도구에 적용:
        ```python
        def format_error(exc: Exception) -> str:
            return "데이터베이스를 일시적으로 사용할 수 없습니다. 나중에 다시 시도하세요."


        retry = ToolRetryMiddleware(
            max_retries=4,
            tools=["search_database"],
            on_failure=format_error,
        )
        ```

        BaseTool 인스턴스를 사용하여 특정 도구에 적용:
        ```python
        from langchain_core.tools import tool


        @tool
        def search_database(query: str) -> str:
            '''데이터베이스를 검색합니다.'''
            return results


        retry = ToolRetryMiddleware(
            max_retries=4,
            tools=[search_database],  # BaseTool 인스턴스 전달
        )
        ```

        일정한 백오프 (지수 증가 없음):
        ```python
        retry = ToolRetryMiddleware(
            max_retries=5,
            backoff_factor=0.0,  # 지수 증가 없음
            initial_delay=2.0,  # 항상 2초 대기
        )
        ```

        실패 시 예외 발생:
        ```python
        retry = ToolRetryMiddleware(
            max_retries=2,
            on_failure="raise",  # 메시지 반환 대신 예외를 다시 발생
        )
        ```
    """

    def __init__(
        self,
        *,
        max_retries: int = 2,
        tools: list[BaseTool | str] | None = None,
        retry_on: tuple[type[Exception], ...] | Callable[[Exception], bool] = (Exception,),
        on_failure: (
            Literal["raise", "return_message"] | Callable[[Exception], str]
        ) = "return_message",
        backoff_factor: float = 2.0,
        initial_delay: float = 1.0,
        max_delay: float = 60.0,
        jitter: bool = True,
    ) -> None:
        """ToolRetryMiddleware를 초기화합니다.

        Args:
            max_retries: 초기 호출 후 최대 재시도 횟수.
                기본값은 2번 재시도 (총 3번 시도). 0 이상이어야 합니다.
            tools: 재시도 로직을 적용할 도구 또는 도구 이름의 선택적 목록.
                `BaseTool` 인스턴스 또는 도구 이름 문자열의 목록일 수 있습니다.
                `None`이면 모든 도구에 적용됩니다. 기본값은 `None`.
            retry_on: 재시도할 예외 타입의 튜플이거나, 예외를 받아
                재시도해야 하는 경우 `True`를 반환하는 callable.
                기본값은 모든 예외에 대해 재시도합니다.
            on_failure: 모든 재시도가 소진되었을 때의 동작. 옵션:
                - `"return_message"` (기본값): 에러 세부 정보가 포함된 ToolMessage를 반환하여,
                  LLM이 실패를 처리하고 잠재적으로 복구할 수 있도록 합니다.
                - `"raise"`: 예외를 다시 발생시켜 에이전트 실행을 중지합니다.
                - 커스텀 callable: 예외를 받아 ToolMessage 콘텐츠에 대한 문자열을
                  반환하는 함수로, 커스텀 에러 형식을 허용합니다.
            backoff_factor: 지수 백오프의 배율. 각 재시도는
                `initial_delay * (backoff_factor ** retry_number)` 초를 대기합니다.
                일정한 지연을 위해 0.0으로 설정합니다. 기본값은 2.0.
            initial_delay: 첫 번째 재시도 전 초기 지연 시간(초). 기본값은 1.0.
            max_delay: 재시도 간 최대 지연 시간(초). 지수 백오프
                증가를 제한합니다. 기본값은 60.0.
            jitter: 썬더링 허드를 피하기 위해 지연에 랜덤 지터(±25%)를 추가할지 여부.
                기본값은 `True`.

        Raises:
            ValueError: max_retries < 0이거나 지연이 음수인 경우.
        """
        super().__init__()

        # 매개변수 검증
        if max_retries < 0:
            msg = "max_retries는 0 이상이어야 합니다"
            raise ValueError(msg)
        if initial_delay < 0:
            msg = "initial_delay는 0 이상이어야 합니다"
            raise ValueError(msg)
        if max_delay < 0:
            msg = "max_delay는 0 이상이어야 합니다"
            raise ValueError(msg)
        if backoff_factor < 0:
            msg = "backoff_factor는 0 이상이어야 합니다"
            raise ValueError(msg)

        self.max_retries = max_retries

        # BaseTool 인스턴스 또는 문자열에서 도구 이름 추출
        self._tool_filter: list[str] | None
        if tools is not None:
            self._tool_filter = [tool.name if not isinstance(tool, str) else tool for tool in tools]
        else:
            self._tool_filter = None

        self.tools = []  # 이 미들웨어가 등록하는 추가 도구 없음
        self.retry_on = retry_on
        self.on_failure = on_failure
        self.backoff_factor = backoff_factor
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.jitter = jitter

    def _should_retry_tool(self, tool_name: str) -> bool:
        """재시도 로직이 이 도구에 적용되어야 하는지 확인합니다.

        Args:
            tool_name: 호출되는 도구의 이름.

        Returns:
            재시도 로직이 적용되어야 하면 `True`, 그렇지 않으면 `False`.
        """
        if self._tool_filter is None:
            return True
        return tool_name in self._tool_filter

    def _should_retry_exception(self, exc: Exception) -> bool:
        """예외가 재시도를 트리거해야 하는지 확인합니다.

        Args:
            exc: 발생한 예외.

        Returns:
            예외를 재시도해야 하면 `True`, 그렇지 않으면 `False`.
        """
        if callable(self.retry_on):
            return self.retry_on(exc)
        return isinstance(exc, self.retry_on)

    def _calculate_delay(self, retry_number: int) -> float:
        """주어진 재시도 시도에 대한 지연 시간을 계산합니다.

        Args:
            retry_number: 재시도 시도 번호 (0부터 시작).

        Returns:
            다음 재시도 전 지연 시간(초).
        """
        if self.backoff_factor == 0.0:
            delay = self.initial_delay
        else:
            delay = self.initial_delay * (self.backoff_factor**retry_number)

        # max_delay로 제한
        delay = min(delay, self.max_delay)

        if self.jitter and delay > 0:
            jitter_amount = delay * 0.25
            delay = delay + random.uniform(-jitter_amount, jitter_amount)  # noqa: S311
            # 지터 후 지연이 음수가 되지 않도록 보장
            delay = max(0, delay)

        return delay

    def _format_failure_message(self, tool_name: str, exc: Exception, attempts_made: int) -> str:
        """재시도가 모두 소진되었을 때 실패 메시지를 형식화합니다.

        Args:
            tool_name: 실패한 도구의 이름.
            exc: 실패를 발생시킨 예외.
            attempts_made: 실제로 수행된 시도 횟수.

        Returns:
            형식화된 에러 메시지 문자열.
        """
        exc_type = type(exc).__name__
        attempt_word = "번 시도" if attempts_made == 1 else "번 시도"
        return f"도구 '{tool_name}'이(가) {attempts_made}{attempt_word} 후 {exc_type}로 실패했습니다"

    def _handle_failure(
        self, tool_name: str, tool_call_id: str | None, exc: Exception, attempts_made: int
    ) -> ToolMessage:
        """모든 재시도가 소진되었을 때 실패를 처리합니다.

        Args:
            tool_name: 실패한 도구의 이름.
            tool_call_id: 도구 호출의 ID (None일 수 있음).
            exc: 실패를 발생시킨 예외.
            attempts_made: 실제로 수행된 시도 횟수.

        Returns:
            에러 세부 정보가 포함된 ToolMessage.

        Raises:
            Exception: on_failure가 "raise"인 경우 예외를 다시 발생시킴.
        """
        if self.on_failure == "raise":
            raise exc

        if callable(self.on_failure):
            content = self.on_failure(exc)
        else:
            content = self._format_failure_message(tool_name, exc, attempts_made)

        return ToolMessage(
            content=content,
            tool_call_id=tool_call_id,
            name=tool_name,
            status="error",
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """도구 실행을 가로채고 실패 시 재시도합니다.

        Args:
            request: call dict, BaseTool, state, runtime이 포함된 도구 호출 요청.
            handler: 도구를 실행하는 Callable (여러 번 호출될 수 있음).

        Returns:
            ToolMessage 또는 Command (최종 결과).
        """
        tool_name = request.tool.name if request.tool else request.tool_call["name"]

        # 재시도가 이 도구에 적용되어야 하는지 확인
        if not self._should_retry_tool(tool_name):
            return handler(request)

        tool_call_id = request.tool_call["id"]

        # 초기 시도 + 재시도
        for attempt in range(self.max_retries + 1):
            try:
                return handler(request)
            except Exception as exc:  # noqa: BLE001
                attempts_made = attempt + 1  # attempt는 0부터 시작

                # 이 예외를 재시도해야 하는지 확인
                if not self._should_retry_exception(exc):
                    # 예외를 재시도할 수 없으므로 즉시 실패 처리
                    return self._handle_failure(tool_name, tool_call_id, exc, attempts_made)

                # 남은 재시도가 있는지 확인
                if attempt < self.max_retries:
                    # 백오프 지연 계산 및 적용
                    delay = self._calculate_delay(attempt)
                    if delay > 0:
                        time.sleep(delay)
                    # 다음 재시도로 계속
                else:
                    # 재시도가 더 없으므로 실패 처리
                    return self._handle_failure(tool_name, tool_call_id, exc, attempts_made)

        # 도달 불가능: 루프는 항상 handler 성공 또는 _handle_failure를 통해 반환됨
        msg = "예상치 못함: 재시도 루프가 반환 없이 완료됨"
        raise RuntimeError(msg)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """재시도 로직으로 비동기 도구 실행을 가로채고 제어합니다.

        Args:
            request: call dict, BaseTool, state, runtime이 포함된 도구 호출 요청.
            handler: 도구를 실행하고 ToolMessage 또는 Command를 반환하는 비동기 callable.

        Returns:
            ToolMessage 또는 Command (최종 결과).
        """
        tool_name = request.tool.name if request.tool else request.tool_call["name"]

        # 재시도가 이 도구에 적용되어야 하는지 확인
        if not self._should_retry_tool(tool_name):
            return await handler(request)

        tool_call_id = request.tool_call["id"]

        # 초기 시도 + 재시도
        for attempt in range(self.max_retries + 1):
            try:
                return await handler(request)
            except Exception as exc:  # noqa: BLE001
                attempts_made = attempt + 1  # attempt는 0부터 시작

                # 이 예외를 재시도해야 하는지 확인
                if not self._should_retry_exception(exc):
                    # 예외를 재시도할 수 없으므로 즉시 실패 처리
                    return self._handle_failure(tool_name, tool_call_id, exc, attempts_made)

                # 남은 재시도가 있는지 확인
                if attempt < self.max_retries:
                    # 백오프 지연 계산 및 적용
                    delay = self._calculate_delay(attempt)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    # 다음 재시도로 계속
                else:
                    # 재시도가 더 없으므로 실패 처리
                    return self._handle_failure(tool_name, tool_call_id, exc, attempts_made)

        # 도달 불가능: 루프는 항상 handler 성공 또는 _handle_failure를 통해 반환됨
        msg = "예상치 못함: 재시도 루프가 반환 없이 완료됨"
        raise RuntimeError(msg)
