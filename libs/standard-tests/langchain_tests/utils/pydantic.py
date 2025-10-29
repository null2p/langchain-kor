"""Pydantic 모델 작업을 위한 유틸리티."""


def get_pydantic_major_version() -> int:
    """Pydantic의 메이저 버전을 가져옵니다."""
    try:
        import pydantic  # noqa: PLC0415

        return int(pydantic.__version__.split(".")[0])
    except ImportError:
        return 0


PYDANTIC_MAJOR_VERSION = get_pydantic_major_version()
