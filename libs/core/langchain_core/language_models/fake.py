"""테스트 목적의 가짜 LLM."""

import asyncio
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

from typing_extensions import override

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.llms import LLM
from langchain_core.runnables import RunnableConfig


class FakeListLLM(LLM):
    """테스트 목적의 가짜 LLM."""

    responses: list[str]
    """순서대로 반환할 응답 목록입니다."""
    # This parameter should be removed from FakeListLLM since
    # it's only used by sub-classes.
    sleep: float | None = None
    """응답 간 대기 시간(초)입니다.

    FakeListLLM에서는 무시되지만 하위 클래스에서 사용됩니다.
    """
    i: int = 0
    """모든 모델 호출 후 내부적으로 증가합니다.

    주로 테스트 목적으로 유용합니다.
    """

    @property
    @override
    def _llm_type(self) -> str:
        """LLM 타입을 반환합니다."""
        return "fake-list"

    @override
    def _call(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        """다음 응답을 반환합니다."""
        response = self.responses[self.i]
        if self.i < len(self.responses) - 1:
            self.i += 1
        else:
            self.i = 0
        return response

    @override
    async def _acall(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        """다음 응답을 반환합니다."""
        response = self.responses[self.i]
        if self.i < len(self.responses) - 1:
            self.i += 1
        else:
            self.i = 0
        return response

    @property
    @override
    def _identifying_params(self) -> Mapping[str, Any]:
        return {"responses": self.responses}


class FakeListLLMError(Exception):
    """테스트 목적의 가짜 오류."""


class FakeStreamingListLLM(FakeListLLM):
    """테스트 목적의 가짜 스트리밍 리스트 LLM.

    목록에서 순서대로 응답을 반환하는 LLM입니다.

    이 모델은 스트리밍 구현에서 연속된 청크 사이에 선택적으로 대기하는 것을 지원합니다.
    """

    error_on_chunk_number: int | None = None
    """설정된 경우, 지정된 청크 번호에서 예외를 발생시킵니다."""

    @override
    def stream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        result = self.invoke(input, config)
        for i_c, c in enumerate(result):
            if self.sleep is not None:
                time.sleep(self.sleep)

            if (
                self.error_on_chunk_number is not None
                and i_c == self.error_on_chunk_number
            ):
                raise FakeListLLMError
            yield c

    @override
    async def astream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        result = await self.ainvoke(input, config)
        for i_c, c in enumerate(result):
            if self.sleep is not None:
                await asyncio.sleep(self.sleep)

            if (
                self.error_on_chunk_number is not None
                and i_c == self.error_on_chunk_number
            ):
                raise FakeListLLMError
            yield c
