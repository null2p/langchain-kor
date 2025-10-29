"""속도 제한기의 기본 추상화 및 인메모리 구현입니다.

이 속도 제한기는 API에 대한 요청 속도를 제한하는 데 사용할 수 있습니다.

속도 제한기는 `BaseChatModel`과 함께 사용할 수 있습니다.
"""

from langchain_core.rate_limiters import BaseRateLimiter, InMemoryRateLimiter

__all__ = [
    "BaseRateLimiter",
    "InMemoryRateLimiter",
]
