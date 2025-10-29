"""문자열 유틸리티."""

from typing import Any


def stringify_value(val: Any) -> str:
    """값을 문자열로 변환합니다.

    Args:
        val: 문자열로 변환할 값.

    Returns:
        문자열로 변환된 값.
    """
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return "\n" + stringify_dict(val)
    if isinstance(val, list):
        return "\n".join(stringify_value(v) for v in val)
    return str(val)


def stringify_dict(data: dict) -> str:
    """딕셔너리를 문자열로 변환합니다.

    Args:
        data: 문자열로 변환할 딕셔너리.

    Returns:
        문자열로 변환된 딕셔너리.
    """
    text = ""
    for key, value in data.items():
        text += key + ": " + stringify_value(value) + "\n"
    return text


def comma_list(items: list[Any]) -> str:
    """리스트를 쉼표로 구분된 문자열로 변환합니다.

    Args:
        items: 변환할 리스트.

    Returns:
        쉼표로 구분된 문자열.
    """
    return ", ".join(str(item) for item in items)


def sanitize_for_postgres(text: str, replacement: str = "") -> str:
    r"""PostgreSQL과 호환되지 않는 NUL 바이트를 제거하여 텍스트를 정리합니다.

    PostgreSQL 텍스트 필드는 NUL (0x00) 바이트를 포함할 수 없으며,
    문서 삽입 시 psycopg.DataError를 발생시킬 수 있습니다. 이 함수는
    호환성을 보장하기 위해 이러한 문자를 제거하거나 대체합니다.

    Args:
        text: 정리할 텍스트.
        replacement: NUL 바이트를 대체할 문자열.

    Returns:
        NUL 바이트가 제거되거나 대체된 정리된 텍스트.

    Example:
        >>> sanitize_for_postgres("Hello\\x00world")
        'Helloworld'
        >>> sanitize_for_postgres("Hello\\x00world", " ")
        'Hello world'
    """
    return text.replace("\x00", replacement)
