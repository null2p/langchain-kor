"""런타임 환경에 대한 정보를 가져오는 유틸리티입니다."""

import platform
from functools import lru_cache

from langchain_core import __version__


@lru_cache(maxsize=1)
def get_runtime_environment() -> dict:
    """LangChain 런타임 환경에 대한 정보를 가져옵니다.

    Returns:
        런타임 환경에 대한 정보를 담은 딕셔너리입니다.
    """
    return {
        "library_version": __version__,
        "library": "langchain-core",
        "platform": platform.platform(),
        "runtime": "python",
        "runtime_version": platform.python_version(),
    }
