"""LangChain 전체에 적용되는 전역 값과 설정입니다."""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from langchain_core.caches import BaseCache


# DO NOT USE THESE VALUES DIRECTLY!
# Use them only via `get_<X>()` and `set_<X>()` below,
# or else your code may behave unexpectedly with other uses of these global settings:
# https://github.com/langchain-ai/langchain/pull/11311#issuecomment-1743780004
_verbose: bool = False
_debug: bool = False
_llm_cache: Optional["BaseCache"] = None


def set_verbose(value: bool) -> None:  # noqa: FBT001
    """`verbose` 전역 설정의 새 값을 설정합니다.

    Args:
        value: `verbose` 전역 설정의 새 값
    """
    global _verbose  # noqa: PLW0603
    _verbose = value


def get_verbose() -> bool:
    """`verbose` 전역 설정의 값을 가져옵니다.

    Returns:
        `verbose` 전역 설정의 값
    """
    return _verbose


def set_debug(value: bool) -> None:  # noqa: FBT001
    """`debug` 전역 설정의 새 값을 설정합니다.

    Args:
        value: `debug` 전역 설정의 새 값
    """
    global _debug  # noqa: PLW0603
    _debug = value


def get_debug() -> bool:
    """`debug` 전역 설정의 값을 가져옵니다.

    Returns:
        `debug` 전역 설정의 값
    """
    return _debug


def set_llm_cache(value: Optional["BaseCache"]) -> None:
    """새 LLM 캐시를 설정하여 이전 값을 덮어씁니다.

    Args:
        value: 사용할 새 LLM 캐시. `None`이면 LLM 캐시가 비활성화됩니다.
    """
    global _llm_cache  # noqa: PLW0603
    _llm_cache = value


def get_llm_cache() -> Optional["BaseCache"]:
    """`llm_cache` 전역 설정의 값을 가져옵니다.

    Returns:
        `llm_cache` 전역 설정의 값
    """
    return _llm_cache
