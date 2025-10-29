"""대화형 환경 작업을 위한 유틸리티."""

import sys


def is_interactive_env() -> bool:
    """IPython 또는 Jupyter 내에서 실행 중인지 확인합니다.

    Returns:
        대화형 환경에서 실행 중인 경우 True, 그렇지 않으면 `False`.
    """
    return hasattr(sys, "ps2")
