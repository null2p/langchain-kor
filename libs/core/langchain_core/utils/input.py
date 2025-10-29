"""체인된 입력을 처리합니다."""

from typing import TextIO

_TEXT_COLOR_MAPPING = {
    "blue": "36;1",
    "yellow": "33;1",
    "pink": "38;5;200",
    "green": "32;1",
    "red": "31;1",
}


def get_color_mapping(
    items: list[str], excluded_colors: list | None = None
) -> dict[str, str]:
    """항목을 지원되는 색상으로 매핑합니다.

    Args:
        items: 색상으로 매핑할 항목들.
        excluded_colors: 제외할 색상들.

    Returns:
        항목에서 색상으로의 매핑.
    """
    colors = list(_TEXT_COLOR_MAPPING.keys())
    if excluded_colors is not None:
        colors = [c for c in colors if c not in excluded_colors]
    return {item: colors[i % len(colors)] for i, item in enumerate(items)}


def get_colored_text(text: str, color: str) -> str:
    """색상이 적용된 텍스트를 가져옵니다.

    Args:
        text: 색상을 적용할 텍스트.
        color: 사용할 색상.

    Returns:
        색상이 적용된 텍스트.
    """
    color_str = _TEXT_COLOR_MAPPING[color]
    return f"\u001b[{color_str}m\033[1;3m{text}\u001b[0m"


def get_bolded_text(text: str) -> str:
    """굵게 표시된 텍스트를 가져옵니다.

    Args:
        text: 굵게 표시할 텍스트.

    Returns:
        굵게 표시된 텍스트.
    """
    return f"\033[1m{text}\033[0m"


def print_text(
    text: str, color: str | None = None, end: str = "", file: TextIO | None = None
) -> None:
    """강조 표시와 함께 텍스트를 출력하며, 끝 문자를 추가하지 않습니다.

    색상이 제공되면 해당 색상으로 텍스트가 출력됩니다.
    파일이 제공되면 텍스트가 해당 파일에 기록됩니다.

    Args:
        text: 출력할 텍스트.
        color: 사용할 색상.
        end: 사용할 끝 문자.
        file: 기록할 파일.
    """
    text_to_print = get_colored_text(text, color) if color else text
    print(text_to_print, end=end, file=file)
    if file:
        file.flush()  # ensure all printed content are written to file
