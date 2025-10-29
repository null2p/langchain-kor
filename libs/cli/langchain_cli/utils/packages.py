"""패키지 유틸리티."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict, cast

from tomlkit import load


def get_package_root(cwd: Path | None = None) -> Path:
    """패키지 루트 디렉토리를 가져옵니다.

    Args:
        cwd: 검색을 시작할 현재 작업 디렉토리.
            `None`인 경우, 프로세스의 현재 작업 디렉토리를 사용합니다.

    Returns:
        패키지 루트 디렉토리의 경로.

    Raises:
        FileNotFoundError: 디렉토리 계층 구조에서 `pyproject.toml` 파일을 찾을 수
            없는 경우.
    """
    # traverse path for routes to host (any directory holding a pyproject.toml file)
    package_root = Path.cwd() if cwd is None else cwd
    visited: set[Path] = set()
    while package_root not in visited:
        visited.add(package_root)

        pyproject_path = package_root / "pyproject.toml"
        if pyproject_path.exists():
            return package_root
        package_root = package_root.parent
    msg = "No pyproject.toml found"
    raise FileNotFoundError(msg)


class LangServeExport(TypedDict):
    """LangServe와 관련된 `pyproject.toml`의 필드.

    Attributes:
        module: import할 모듈, `tool.langserve.export_module`
        attr: 모듈에서 import할 속성, `tool.langserve.export_attr`
        package_name: 패키지의 이름, `tool.poetry.name`
    """

    module: str
    attr: str
    package_name: str


def get_langserve_export(filepath: Path) -> LangServeExport:
    """`pyproject.toml` 파일에서 LangServe export 정보를 가져옵니다.

    Args:
        filepath: `pyproject.toml` 파일의 경로.

    Returns:
        LangServeExport 정보.

    Raises:
        KeyError: `pyproject.toml` 파일에 필수 필드가 누락된 경우.
    """
    with filepath.open() as f:
        # tomlkit types aren't amazing - treat as Dict instead
        data = cast("dict[str, Any]", load(f))
    try:
        module = str(data["tool"]["langserve"]["export_module"])
        attr = str(data["tool"]["langserve"]["export_attr"])
        package_name = str(data["tool"]["poetry"]["name"])
    except KeyError as e:
        msg = "Invalid LangServe PyProject.toml"
        raise KeyError(msg) from e
    return LangServeExport(module=module, attr=attr, package_name=package_name)
