"""BaseCache 추상화를 위한 표준 테스트.

현재 외부에서 관리되는 BaseCache 추상화를 구현하는 것은 권장하지 않습니다.
"""

from abc import abstractmethod

import pytest
from langchain_core.caches import BaseCache
from langchain_core.outputs import Generation

from langchain_tests.base import BaseStandardTests


class SyncCacheTestSuite(BaseStandardTests):
    """LLM용 캐싱 계층의 BaseCache API를 확인하기 위한 테스트 스위트.

    이 테스트 스위트는 LLM용 캐싱 계층의 기본 캐싱 API를 검증합니다.

    이 테스트 스위트는 동기 캐싱 계층을 위해 설계되었습니다.

    구현자는 이 테스트 스위트를 서브클래싱하고 각 테스트에 대해 빈 캐시를
    반환하는 픽스처를 제공해야 합니다.
    """

    @abstractmethod
    @pytest.fixture
    def cache(self) -> BaseCache:
        """테스트할 캐시 클래스를 가져옵니다.

        반환된 캐시는 비어 있어야 합니다.
        """

    def get_sample_prompt(self) -> str:
        """테스트용 샘플 프롬프트를 반환합니다."""
        return "Sample prompt for testing."

    def get_sample_llm_string(self) -> str:
        """테스트용 샘플 LLM 문자열을 반환합니다."""
        return "Sample LLM string configuration."

    def get_sample_generation(self) -> Generation:
        """테스트용 샘플 Generation 객체를 반환합니다."""
        return Generation(
            text="Sample generated text.",
            generation_info={"reason": "test"},
        )

    def test_cache_is_empty(self, cache: BaseCache) -> None:
        """캐시가 비어 있는지 테스트합니다."""
        assert (
            cache.lookup(self.get_sample_prompt(), self.get_sample_llm_string()) is None
        )

    def test_update_cache(self, cache: BaseCache) -> None:
        """캐시를 업데이트하는 것을 테스트합니다."""
        prompt = self.get_sample_prompt()
        llm_string = self.get_sample_llm_string()
        generation = self.get_sample_generation()
        cache.update(prompt, llm_string, [generation])
        assert cache.lookup(prompt, llm_string) == [generation]

    def test_cache_still_empty(self, cache: BaseCache) -> None:
        """캐시가 여전히 비어 있는지 테스트합니다.

        이 테스트는 캐시를 업데이트하는 테스트 다음에 와야 합니다.

        이는 각 테스트 후에 픽스처가 비어 있도록 올바르게 설정되었는지만 확인합니다.
        """
        assert (
            cache.lookup(self.get_sample_prompt(), self.get_sample_llm_string()) is None
        )

    def test_clear_cache(self, cache: BaseCache) -> None:
        """캐시를 지우는 것을 테스트합니다."""
        prompt = self.get_sample_prompt()
        llm_string = self.get_sample_llm_string()
        generation = self.get_sample_generation()
        cache.update(prompt, llm_string, [generation])
        cache.clear()
        assert cache.lookup(prompt, llm_string) is None

    def test_cache_miss(self, cache: BaseCache) -> None:
        """캐시 미스를 테스트합니다."""
        assert cache.lookup("Nonexistent prompt", self.get_sample_llm_string()) is None

    def test_cache_hit(self, cache: BaseCache) -> None:
        """캐시 히트를 테스트합니다."""
        prompt = self.get_sample_prompt()
        llm_string = self.get_sample_llm_string()
        generation = self.get_sample_generation()
        cache.update(prompt, llm_string, [generation])
        assert cache.lookup(prompt, llm_string) == [generation]

    def test_update_cache_with_multiple_generations(self, cache: BaseCache) -> None:
        """여러 Generation 객체로 캐시를 업데이트하는 것을 테스트합니다."""
        prompt = self.get_sample_prompt()
        llm_string = self.get_sample_llm_string()
        generations = [
            self.get_sample_generation(),
            Generation(text="Another generated text."),
        ]
        cache.update(prompt, llm_string, generations)
        assert cache.lookup(prompt, llm_string) == generations


class AsyncCacheTestSuite(BaseStandardTests):
    """LLM용 캐싱 계층의 BaseCache API를 확인하기 위한 테스트 스위트.

    이 테스트 스위트는 LLM용 캐싱 계층의 기본 캐싱 API를 검증합니다.

    이 테스트 스위트는 비동기 캐싱 계층을 위해 설계되었습니다.

    구현자는 이 테스트 스위트를 서브클래싱하고 각 테스트에 대해 빈 캐시를
    반환하는 픽스처를 제공해야 합니다.
    """

    @abstractmethod
    @pytest.fixture
    async def cache(self) -> BaseCache:
        """테스트할 캐시 클래스를 가져옵니다.

        반환된 캐시는 비어 있어야 합니다.
        """

    def get_sample_prompt(self) -> str:
        """테스트용 샘플 프롬프트를 반환합니다."""
        return "Sample prompt for testing."

    def get_sample_llm_string(self) -> str:
        """테스트용 샘플 LLM 문자열을 반환합니다."""
        return "Sample LLM string configuration."

    def get_sample_generation(self) -> Generation:
        """테스트용 샘플 Generation 객체를 반환합니다."""
        return Generation(
            text="Sample generated text.",
            generation_info={"reason": "test"},
        )

    async def test_cache_is_empty(self, cache: BaseCache) -> None:
        """캐시가 비어 있는지 테스트합니다."""
        assert (
            await cache.alookup(self.get_sample_prompt(), self.get_sample_llm_string())
            is None
        )

    async def test_update_cache(self, cache: BaseCache) -> None:
        """캐시를 업데이트하는 것을 테스트합니다."""
        prompt = self.get_sample_prompt()
        llm_string = self.get_sample_llm_string()
        generation = self.get_sample_generation()
        await cache.aupdate(prompt, llm_string, [generation])
        assert await cache.alookup(prompt, llm_string) == [generation]

    async def test_cache_still_empty(self, cache: BaseCache) -> None:
        """캐시가 여전히 비어 있는지 테스트합니다.

        이 테스트는 캐시를 업데이트하는 테스트 다음에 와야 합니다.

        이는 각 테스트 후에 픽스처가 비어 있도록 올바르게 설정되었는지만 확인합니다.
        """
        assert (
            await cache.alookup(self.get_sample_prompt(), self.get_sample_llm_string())
            is None
        )

    async def test_clear_cache(self, cache: BaseCache) -> None:
        """캐시를 지우는 것을 테스트합니다."""
        prompt = self.get_sample_prompt()
        llm_string = self.get_sample_llm_string()
        generation = self.get_sample_generation()
        await cache.aupdate(prompt, llm_string, [generation])
        await cache.aclear()
        assert await cache.alookup(prompt, llm_string) is None

    async def test_cache_miss(self, cache: BaseCache) -> None:
        """캐시 미스를 테스트합니다."""
        assert (
            await cache.alookup("Nonexistent prompt", self.get_sample_llm_string())
            is None
        )

    async def test_cache_hit(self, cache: BaseCache) -> None:
        """캐시 히트를 테스트합니다."""
        prompt = self.get_sample_prompt()
        llm_string = self.get_sample_llm_string()
        generation = self.get_sample_generation()
        await cache.aupdate(prompt, llm_string, [generation])
        assert await cache.alookup(prompt, llm_string) == [generation]

    async def test_update_cache_with_multiple_generations(
        self,
        cache: BaseCache,
    ) -> None:
        """여러 Generation 객체로 캐시를 업데이트하는 것을 테스트합니다."""
        prompt = self.get_sample_prompt()
        llm_string = self.get_sample_llm_string()
        generations = [
            self.get_sample_generation(),
            Generation(text="Another generated text."),
        ]
        await cache.aupdate(prompt, llm_string, generations)
        assert await cache.alookup(prompt, llm_string) == generations
