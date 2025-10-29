import os
from pathlib import Path

HERE = Path(__file__).parent

# Get directory of langchain package
PACKAGE_DIR = HERE.parent
SEPARATOR = os.sep


def get_relative_path(file: Path | str, *, relative_to: Path = PACKAGE_DIR) -> str:
    """파일의 경로를 패키지 디렉토리에 대한 상대 경로로 가져옵니다.

    Args:
        file: 변환할 파일 경로입니다.
        relative_to: 파일 경로를 상대적으로 만들 기준 경로입니다.

    Returns:
        문자열로 된 상대 경로입니다.
    """
    if isinstance(file, str):
        file = Path(file)
    return str(file.relative_to(relative_to))


def as_import_path(
    file: Path | str,
    *,
    suffix: str | None = None,
    relative_to: Path = PACKAGE_DIR,
) -> str:
    """파일의 경로를 langchain 최상위 네임스페이스를 제외한 LangChain import로 표현합니다.

    Args:
        file: 변환할 파일 경로입니다.
        suffix: import 경로에 추가할 선택적 접미사입니다.
        relative_to: 파일 경로를 상대적으로 만들 기준 경로입니다.

    Returns:
        문자열로 된 import 경로입니다.
    """
    if isinstance(file, str):
        file = Path(file)
    path = get_relative_path(file, relative_to=relative_to)
    if file.is_file():
        path = path[: -len(file.suffix)]
    import_path = path.replace(SEPARATOR, ".")
    if suffix:
        import_path += "." + suffix
    return import_path
