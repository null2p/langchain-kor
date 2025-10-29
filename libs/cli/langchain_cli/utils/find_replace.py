"""파일에서 텍스트를 찾아 바꿉니다."""

from pathlib import Path


def find_and_replace(source: str, replacements: dict[str, str]) -> str:
    """문자열에서 텍스트를 찾아 바꿉니다.

    Args:
        source: 원본 문자열.
        replacements: `{find: replace}` 쌍의 딕셔너리.

    Returns:
        수정된 문자열.
    """
    rtn = source

    # replace keys in deterministic alphabetical order
    finds = sorted(replacements.keys())
    for find in finds:
        replace = replacements[find]
        rtn = rtn.replace(find, replace)
    return rtn


def replace_file(source: Path, replacements: dict[str, str]) -> None:
    """파일에서 텍스트를 바꿉니다."""
    try:
        content = source.read_text()
    except UnicodeDecodeError:
        # binary file
        return
    new_content = find_and_replace(content, replacements)
    if new_content != content:
        source.write_text(new_content)


def replace_glob(parent: Path, glob: str, replacements: dict[str, str]) -> None:
    """glob 패턴과 일치하는 파일에서 텍스트를 바꿉니다."""
    for file in parent.glob(glob):
        if not file.is_file():
            continue
        replace_file(file, replacements)
