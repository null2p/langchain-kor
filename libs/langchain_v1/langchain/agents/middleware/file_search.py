"""Anthropic 텍스트 편집기 및 메모리 도구를 위한 파일 검색 미들웨어.

이 모듈은 상태 또는 파일 시스템에 저장된 파일에서 작동하는 Glob 및 Grep
검색 도구를 제공합니다.
"""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

from langchain.agents.middleware.types import AgentMiddleware


def _expand_include_patterns(pattern: str) -> list[str] | None:
    """Expand brace patterns like ``*.{py,pyi}`` into a list of globs."""
    if "}" in pattern and "{" not in pattern:
        return None

    expanded: list[str] = []

    def _expand(current: str) -> None:
        start = current.find("{")
        if start == -1:
            expanded.append(current)
            return

        end = current.find("}", start)
        if end == -1:
            raise ValueError

        prefix = current[:start]
        suffix = current[end + 1 :]
        inner = current[start + 1 : end]
        if not inner:
            raise ValueError

        for option in inner.split(","):
            _expand(prefix + option + suffix)

    try:
        _expand(pattern)
    except ValueError:
        return None

    return expanded


def _is_valid_include_pattern(pattern: str) -> bool:
    """Validate glob pattern used for include filters."""
    if not pattern:
        return False

    if any(char in pattern for char in ("\x00", "\n", "\r")):
        return False

    expanded = _expand_include_patterns(pattern)
    if expanded is None:
        return False

    try:
        for candidate in expanded:
            re.compile(fnmatch.translate(candidate))
    except re.error:
        return False

    return True


def _match_include_pattern(basename: str, pattern: str) -> bool:
    """Return True if the basename matches the include pattern."""
    expanded = _expand_include_patterns(pattern)
    if not expanded:
        return False

    return any(fnmatch.fnmatch(basename, candidate) for candidate in expanded)


class FilesystemFileSearchMiddleware(AgentMiddleware):
    """파일 시스템 파일에 대한 Glob 및 Grep 검색을 제공합니다.

    이 미들웨어는 로컬 파일 시스템을 검색하는 두 가지 도구를 추가합니다:
    - Glob: 파일 경로로 빠른 파일 패턴 매칭
    - Grep: ripgrep 또는 Python 대체를 사용한 빠른 콘텐츠 검색

    Example:
        ```python
        from langchain.agents import create_agent
        from langchain.agents.middleware import (
            FilesystemFileSearchMiddleware,
        )

        agent = create_agent(
            model=model,
            tools=[],
            middleware=[
                FilesystemFileSearchMiddleware(root_path="/workspace"),
            ],
        )
        ```
    """

    def __init__(
        self,
        *,
        root_path: str,
        use_ripgrep: bool = True,
        max_file_size_mb: int = 10,
    ) -> None:
        """검색 미들웨어를 초기화합니다.

        Args:
            root_path: 검색할 루트 디렉터리.
            use_ripgrep: 검색에 ripgrep을 사용할지 여부 (기본값: True).
                ripgrep을 사용할 수 없으면 Python으로 대체됩니다.
            max_file_size_mb: 검색할 최대 파일 크기 (MB) (기본값: 10).
        """
        self.root_path = Path(root_path).resolve()
        self.use_ripgrep = use_ripgrep
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024

        # self를 캡처하는 클로저로 도구 인스턴스를 생성합니다
        @tool
        def glob_search(pattern: str, path: str = "/") -> str:
            """모든 크기의 코드베이스에서 작동하는 빠른 파일 패턴 매칭 도구입니다.

            **/*.js 또는 src/**/*.ts와 같은 glob 패턴을 지원합니다.
            수정 시간별로 정렬된 일치하는 파일 경로를 반환합니다.
            이름 패턴으로 파일을 찾아야 할 때 이 도구를 사용하세요.

            Args:
                pattern: 파일과 매칭할 glob 패턴입니다.
                path: 검색할 디렉터리입니다. 지정하지 않으면 루트부터 검색합니다.

            Returns:
                수정 시간별로 정렬된 일치하는 파일 경로의 줄바꿈으로 구분된 목록입니다
                (가장 최근에 수정된 것이 먼저). 일치하는 항목이 없으면 "No files found"를
                반환합니다.
            """
            try:
                base_full = self._validate_and_resolve_path(path)
            except ValueError:
                return "No files found"

            if not base_full.exists() or not base_full.is_dir():
                return "No files found"

            # pathlib glob을 사용합니다
            matching: list[tuple[str, str]] = []
            for match in base_full.glob(pattern):
                if match.is_file():
                    # 가상 경로로 변환합니다
                    virtual_path = "/" + str(match.relative_to(self.root_path))
                    stat = match.stat()
                    modified_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
                    matching.append((virtual_path, modified_at))

            if not matching:
                return "No files found"

            file_paths = [p for p, _ in matching]
            return "\n".join(file_paths)

        @tool
        def grep_search(
            pattern: str,
            path: str = "/",
            include: str | None = None,
            output_mode: Literal["files_with_matches", "content", "count"] = "files_with_matches",
        ) -> str:
            """모든 크기의 코드베이스에서 작동하는 빠른 콘텐츠 검색 도구입니다.

            정규 표현식을 사용하여 파일 콘텐츠를 검색합니다. 전체 정규식 구문을
            지원하며 include 매개변수로 패턴별로 파일을 필터링합니다.

            Args:
                pattern: 파일 콘텐츠에서 검색할 정규 표현식 패턴입니다.
                path: 검색할 디렉터리입니다. 지정하지 않으면 루트부터 검색합니다.
                include: 필터링할 파일 패턴입니다 (예: "*.js", "*.{ts,tsx}").
                output_mode: 출력 형식:
                    - "files_with_matches": 일치 항목이 포함된 파일 경로만 (기본값)
                    - "content": file:line:content 형식의 일치하는 줄
                    - "count": 파일당 일치 항목 수

            Returns:
                output_mode에 따라 형식화된 검색 결과입니다. 결과가 없으면
                "No matches found"를 반환합니다.
            """
            # 정규식 패턴을 컴파일합니다 (검증용)
            try:
                re.compile(pattern)
            except re.error as e:
                return f"Invalid regex pattern: {e}"

            if include and not _is_valid_include_pattern(include):
                return "Invalid include pattern"

            # 활성화되어 있으면 먼저 ripgrep을 시도합니다
            results = None
            if self.use_ripgrep:
                with suppress(
                    FileNotFoundError,
                    subprocess.CalledProcessError,
                    subprocess.TimeoutExpired,
                ):
                    results = self._ripgrep_search(pattern, path, include)

            # ripgrep이 실패하거나 비활성화된 경우 Python으로 대체합니다
            if results is None:
                results = self._python_search(pattern, path, include)

            if not results:
                return "No matches found"

            # 모드에 따라 출력 형식을 지정합니다
            return self._format_grep_results(results, output_mode)

        self.glob_search = glob_search
        self.grep_search = grep_search
        self.tools = [glob_search, grep_search]

    def _validate_and_resolve_path(self, path: str) -> Path:
        """가상 경로를 검증하고 파일시스템 경로로 해석합니다."""
        # 경로를 정규화합니다
        if not path.startswith("/"):
            path = "/" + path

        # 경로 탐색을 확인합니다
        if ".." in path or "~" in path:
            msg = "Path traversal not allowed"
            raise ValueError(msg)

        # 가상 경로를 파일시스템 경로로 변환합니다
        relative = path.lstrip("/")
        full_path = (self.root_path / relative).resolve()

        # 경로가 루트 내에 있는지 확인합니다
        try:
            full_path.relative_to(self.root_path)
        except ValueError:
            msg = f"Path outside root directory: {path}"
            raise ValueError(msg) from None

        return full_path

    def _ripgrep_search(
        self, pattern: str, base_path: str, include: str | None
    ) -> dict[str, list[tuple[int, str]]]:
        """ripgrep 서브프로세스를 사용하여 검색합니다."""
        try:
            base_full = self._validate_and_resolve_path(base_path)
        except ValueError:
            return {}

        if not base_full.exists():
            return {}

        # ripgrep 명령을 구성합니다
        cmd = ["rg", "--json"]

        if include:
            # glob 패턴을 ripgrep glob으로 변환합니다
            cmd.extend(["--glob", include])

        cmd.extend(["--", pattern, str(base_full)])

        try:
            result = subprocess.run(  # noqa: S603
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            # ripgrep을 사용할 수 없거나 시간 초과되면 Python 검색으로 대체합니다
            return self._python_search(pattern, base_path, include)

        # ripgrep JSON 출력을 파싱합니다
        results: dict[str, list[tuple[int, str]]] = {}
        for line in result.stdout.splitlines():
            try:
                data = json.loads(line)
                if data["type"] == "match":
                    path = data["data"]["path"]["text"]
                    # 가상 경로로 변환합니다
                    virtual_path = "/" + str(Path(path).relative_to(self.root_path))
                    line_num = data["data"]["line_number"]
                    line_text = data["data"]["lines"]["text"].rstrip("\n")

                    if virtual_path not in results:
                        results[virtual_path] = []
                    results[virtual_path].append((line_num, line_text))
            except (json.JSONDecodeError, KeyError):
                continue

        return results

    def _python_search(
        self, pattern: str, base_path: str, include: str | None
    ) -> dict[str, list[tuple[int, str]]]:
        """Python 정규식을 사용하여 검색합니다 (대체)."""
        try:
            base_full = self._validate_and_resolve_path(base_path)
        except ValueError:
            return {}

        if not base_full.exists():
            return {}

        regex = re.compile(pattern)
        results: dict[str, list[tuple[int, str]]] = {}

        # 디렉터리 트리를 탐색합니다
        for file_path in base_full.rglob("*"):
            if not file_path.is_file():
                continue

            # include 필터를 확인합니다
            if include and not _match_include_pattern(file_path.name, include):
                continue

            # 너무 큰 파일은 건너뜁니다
            if file_path.stat().st_size > self.max_file_size_bytes:
                continue

            try:
                content = file_path.read_text()
            except (UnicodeDecodeError, PermissionError):
                continue

            # 콘텐츠를 검색합니다
            for line_num, line in enumerate(content.splitlines(), 1):
                if regex.search(line):
                    virtual_path = "/" + str(file_path.relative_to(self.root_path))
                    if virtual_path not in results:
                        results[virtual_path] = []
                    results[virtual_path].append((line_num, line))

        return results

    def _format_grep_results(
        self,
        results: dict[str, list[tuple[int, str]]],
        output_mode: str,
    ) -> str:
        """출력 모드에 따라 grep 결과를 형식화합니다."""
        if output_mode == "files_with_matches":
            # 파일 경로만 반환합니다
            return "\n".join(sorted(results.keys()))

        if output_mode == "content":
            # file:line:content 형식을 반환합니다
            lines = []
            for file_path in sorted(results.keys()):
                for line_num, line in results[file_path]:
                    lines.append(f"{file_path}:{line_num}:{line}")
            return "\n".join(lines)

        if output_mode == "count":
            # file:count 형식을 반환합니다
            lines = []
            for file_path in sorted(results.keys()):
                count = len(results[file_path])
                lines.append(f"{file_path}:{count}")
            return "\n".join(lines)

        # 기본값으로 files_with_matches를 사용합니다
        return "\n".join(sorted(results.keys()))


__all__ = [
    "FilesystemFileSearchMiddleware",
]
