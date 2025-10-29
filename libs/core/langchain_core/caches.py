"""언어 모델을 위한 선택적 캐싱 레이어입니다.

제공자 기반 [프롬프트 캐싱](https://docs.langchain.com/oss/python/langchain/models#prompt-caching)과는 구별됩니다.

!!! warning
    베타 기능입니다! 적절한 예방 조치를 취하지 않은 경우
    실험적인 코드를 프로덕션에 배포하는 것을 주의하세요.

캐시는 두 가지 이유로 유용합니다:

1. 동일한 완성을 여러 번 요청하는 경우 LLM 제공자에 대한 API 호출 수를
    줄여서 비용을 절감할 수 있습니다.
2. LLM 제공자에 대한 API 호출 수를 줄여서 애플리케이션 속도를
    높일 수 있습니다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from typing_extensions import override

from langchain_core.outputs import Generation
from langchain_core.runnables import run_in_executor

RETURN_VAL_TYPE = Sequence[Generation]


class BaseCache(ABC):
    """LLM 및 채팅 모델을 위한 캐싱 레이어 인터페이스입니다.

    캐시 인터페이스는 다음 메서드로 구성됩니다:

    - lookup: 프롬프트와 `llm_string`을 기반으로 값을 조회합니다.
    - update: 프롬프트와 `llm_string`을 기반으로 캐시를 업데이트합니다.
    - clear: 캐시를 지웁니다.

    또한 캐시 인터페이스는 각 메서드의 비동기 버전을 제공합니다.

    비동기 메서드의 기본 구현은 실행기에서 동기 메서드를 실행하는 것입니다.
    불필요한 오버헤드를 피하기 위해 비동기 메서드를 오버라이드하고
    비동기 구현을 제공하는 것이 권장됩니다.
    """

    @abstractmethod
    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        """`prompt`와 `llm_string`을 기반으로 조회합니다.

        캐시 구현은 prompt와 llm_string의 2-튜플로부터 키를 생성할 것으로
        예상됩니다 (예: 구분자로 연결).

        Args:
            prompt: 프롬프트의 문자열 표현.
                채팅 모델의 경우, 프롬프트는 언어 모델로 프롬프트를
                직렬화한 중요한 형태입니다.
            llm_string: LLM 구성의 문자열 표현.
                이는 LLM의 호출 매개변수
                (예: 모델 이름, temperature, stop 토큰, max 토큰 등)를
                캡처하는 데 사용됩니다.
                이러한 호출 매개변수는 문자열 표현으로 직렬화됩니다.

        Returns:
            캐시 미스 시 `None`을 반환합니다. 캐시 히트 시 캐시된 값을 반환합니다.
            캐시된 값은 `Generation`(또는 서브클래스)의 리스트입니다.
        """

    @abstractmethod
    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        """`prompt`와 `llm_string`을 기반으로 캐시를 업데이트합니다.

        prompt와 llm_string은 캐시의 키를 생성하는 데 사용됩니다.
        키는 lookup 메서드의 키와 일치해야 합니다.

        Args:
            prompt: 프롬프트의 문자열 표현.
                채팅 모델의 경우, 프롬프트는 언어 모델로 프롬프트를
                직렬화한 중요한 형태입니다.
            llm_string: LLM 구성의 문자열 표현.
                이는 LLM의 호출 매개변수
                (예: 모델 이름, temperature, stop 토큰, max 토큰 등)를
                캡처하는 데 사용됩니다.
                이러한 호출 매개변수는 문자열 표현으로 직렬화됩니다.
            return_val: 캐시될 값. 값은 `Generation`(또는 서브클래스)의 리스트입니다.
        """

    @abstractmethod
    def clear(self, **kwargs: Any) -> None:
        """추가 키워드 인자를 받을 수 있는 캐시를 지웁니다."""

    async def alookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        """`prompt`와 `llm_string`을 기반으로 비동기적으로 조회합니다.

        캐시 구현은 prompt와 llm_string의 2-튜플로부터 키를 생성할 것으로
        예상됩니다 (예: 구분자로 연결).

        Args:
            prompt: 프롬프트의 문자열 표현.
                채팅 모델의 경우, 프롬프트는 언어 모델로 프롬프트를
                직렬화한 중요한 형태입니다.
            llm_string: LLM 구성의 문자열 표현.
                이는 LLM의 호출 매개변수
                (예: 모델 이름, temperature, stop 토큰, max 토큰 등)를
                캡처하는 데 사용됩니다.
                이러한 호출 매개변수는 문자열 표현으로 직렬화됩니다.

        Returns:
            캐시 미스 시 `None`을 반환합니다. 캐시 히트 시 캐시된 값을 반환합니다.
            캐시된 값은 `Generation`(또는 서브클래스)의 리스트입니다.
        """
        return await run_in_executor(None, self.lookup, prompt, llm_string)

    async def aupdate(
        self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE
    ) -> None:
        """`prompt`와 `llm_string`을 기반으로 비동기적으로 캐시를 업데이트합니다.

        prompt와 llm_string은 캐시의 키를 생성하는 데 사용됩니다.
        키는 lookup 메서드의 키와 일치해야 합니다.

        Args:
            prompt: 프롬프트의 문자열 표현.
                채팅 모델의 경우, 프롬프트는 언어 모델로 프롬프트를
                직렬화한 중요한 형태입니다.
            llm_string: LLM 구성의 문자열 표현.
                이는 LLM의 호출 매개변수
                (예: 모델 이름, temperature, stop 토큰, max 토큰 등)를
                캡처하는 데 사용됩니다.
                이러한 호출 매개변수는 문자열 표현으로 직렬화됩니다.
            return_val: 캐시될 값. 값은 `Generation`(또는 서브클래스)의 리스트입니다.
        """
        return await run_in_executor(None, self.update, prompt, llm_string, return_val)

    async def aclear(self, **kwargs: Any) -> None:
        """추가 키워드 인자를 받을 수 있는 캐시를 비동기적으로 지웁니다."""
        return await run_in_executor(None, self.clear, **kwargs)


class InMemoryCache(BaseCache):
    """메모리에 항목을 저장하는 캐시입니다."""

    def __init__(self, *, maxsize: int | None = None) -> None:
        """빈 캐시로 초기화합니다.

        Args:
            maxsize: 캐시에 저장할 최대 항목 수.
                `None`이면 캐시는 최대 크기가 없습니다.
                캐시가 최대 크기를 초과하면 가장 오래된 항목이 제거됩니다.

        Raises:
            ValueError: `maxsize`가 `0` 이하인 경우
        """
        self._cache: dict[tuple[str, str], RETURN_VAL_TYPE] = {}
        if maxsize is not None and maxsize <= 0:
            msg = "maxsize must be greater than 0"
            raise ValueError(msg)
        self._maxsize = maxsize

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        """`prompt`와 `llm_string`을 기반으로 조회합니다.

        Args:
            prompt: 프롬프트의 문자열 표현.
                채팅 모델의 경우, 프롬프트는 언어 모델로 프롬프트를
                직렬화한 중요한 형태입니다.
            llm_string: LLM 구성의 문자열 표현.

        Returns:
            캐시 미스 시 `None`을 반환합니다. 캐시 히트 시 캐시된 값을 반환합니다.
        """
        return self._cache.get((prompt, llm_string), None)

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        """`prompt`와 `llm_string`을 기반으로 캐시를 업데이트합니다.

        Args:
            prompt: 프롬프트의 문자열 표현.
                채팅 모델의 경우, 프롬프트는 언어 모델로 프롬프트를
                직렬화한 중요한 형태입니다.
            llm_string: LLM 구성의 문자열 표현.
            return_val: 캐시될 값. 값은 `Generation`(또는 서브클래스)의 리스트입니다.
        """
        if self._maxsize is not None and len(self._cache) == self._maxsize:
            del self._cache[next(iter(self._cache))]
        self._cache[prompt, llm_string] = return_val

    @override
    def clear(self, **kwargs: Any) -> None:
        """캐시를 지웁니다."""
        self._cache = {}

    async def alookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        """`prompt`와 `llm_string`을 기반으로 비동기적으로 조회합니다.

        Args:
            prompt: 프롬프트의 문자열 표현.
                채팅 모델의 경우, 프롬프트는 언어 모델로 프롬프트를
                직렬화한 중요한 형태입니다.
            llm_string: LLM 구성의 문자열 표현.

        Returns:
            캐시 미스 시 `None`을 반환합니다. 캐시 히트 시 캐시된 값을 반환합니다.
        """
        return self.lookup(prompt, llm_string)

    async def aupdate(
        self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE
    ) -> None:
        """`prompt`와 `llm_string`을 기반으로 비동기적으로 캐시를 업데이트합니다.

        Args:
            prompt: 프롬프트의 문자열 표현.
                채팅 모델의 경우, 프롬프트는 언어 모델로 프롬프트를
                직렬화한 중요한 형태입니다.
            llm_string: LLM 구성의 문자열 표현.
            return_val: 캐시될 값. 값은 `Generation`(또는 서브클래스)의 리스트입니다.
        """
        self.update(prompt, llm_string, return_val)

    @override
    async def aclear(self, **kwargs: Any) -> None:
        """비동기적으로 캐시를 지웁니다."""
        self.clear()
