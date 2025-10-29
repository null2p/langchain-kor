"""Anthropic 텍스트 에디터 및 메모리 도구를 위한 파일 검색 미들웨어.

이 모듈은 상태 또는 파일시스템에 저장된 파일에 대해 작동하는
Glob 및 Grep 검색 도구를 제공합니다.
"""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal, cast

if TYPE_CHECKING:
    from typing import Any

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.tools import InjectedToolArg, tool

from langchain_anthropic.middleware.anthropic_tools import AnthropicToolsState


def _expand_include_patterns(pattern: str) -> list[str] | None:
    """``*.{py,pyi}``와 같은 중괄호 패턴을 glob 목록으로 확장합니다."""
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
    """include 필터에 사용되는 glob 패턴을 검증합니다."""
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
    """basename이 include 패턴과 일치하면 True를 반환합니다."""
    expanded = _expand_include_patterns(pattern)
    if not expanded:
        return False

    return any(fnmatch.fnmatch(basename, candidate) for candidate in expanded)


class StateFileSearchMiddleware(AgentMiddleware):
    """상태 기반 파일에 대한 Glob 및 Grep 검색을 제공합니다.

    이 미들웨어는 상태의 가상 파일을 검색하는 두 가지 도구를 추가합니다:
    - Glob: 파일 경로별 빠른 파일 패턴 매칭
    - Grep: 정규 표현식을 사용한 빠른 내용 검색

    Example:
        ```python
        from langchain.agents import create_agent
        from langchain.agents.middleware import (
            StateTextEditorToolMiddleware,
            StateFileSearchMiddleware,
        )

        agent = create_agent(
            model=model,
            tools=[],
            middleware=[
                StateTextEditorToolMiddleware(),
                StateFileSearchMiddleware(),
            ],
        )
        ```
    """

    state_schema = AnthropicToolsState

    def __init__(
        self,
        *,
        state_key: str = "text_editor_files",
    ) -> None:
        """검색 미들웨어를 초기화합니다.

        Args:
            state_key: 검색할 상태 키 (기본값: "text_editor_files").
                메모리 도구 파일을 검색하려면 "memory_files"를 사용하세요.
        """
        self.state_key = state_key

        # 도구 인스턴스 생성
        @tool
        def glob_search(  # noqa: D417
            pattern: str,
            path: str = "/",
            state: Annotated[AnthropicToolsState, InjectedToolArg] = None,  # type: ignore[assignment]
        ) -> str:
            """모든 코드베이스 크기에서 작동하는 빠른 파일 패턴 매칭 도구.

            **/*.js 또는 src/**/*.ts와 같은 glob 패턴을 지원합니다.
            수정 시간으로 정렬된 일치하는 파일 경로를 반환합니다.
            이름 패턴으로 파일을 찾아야 할 때 이 도구를 사용하세요.

            Args:
                pattern: 파일을 매치할 glob 패턴.
                path: 검색할 디렉토리. 지정하지 않으면 루트부터 검색합니다.

            Returns:
                수정 시간으로 정렬된 일치하는 파일 경로의 줄바꿈 구분 목록
                (가장 최근에 수정된 것이 먼저). 일치하는 항목이 없으면
                "No files found"를 반환합니다.
            """
            # 기본 경로 정규화
            base_path = path if path.startswith("/") else "/" + path

            # 상태에서 파일 가져오기
            files = cast("dict[str, Any]", state.get(self.state_key, {}))

            # 파일 매칭
            matches = []
            for file_path, file_data in files.items():
                if file_path.startswith(base_path):
                    # 기본 경로로부터 상대 경로 가져오기
                    if base_path == "/":
                        relative = file_path[1:]  # 선행 / 제거
                    elif file_path == base_path:
                        relative = Path(file_path).name
                    elif file_path.startswith(base_path + "/"):
                        relative = file_path[len(base_path) + 1 :]
                    else:
                        continue

                    # 패턴에 대해 매칭
                    # ** 패턴 처리 (특별한 주의 필요)
                    # PurePosixPath.match는 **/pattern에 대해
                    # 단일 레벨 경로를 매칭하지 않음
                    is_match = PurePosixPath(relative).match(pattern)
                    if not is_match and pattern.startswith("**/"):
                        # 기본 디렉토리의 파일에 대해 **/ 접두사 없이도 매칭 시도
                        is_match = PurePosixPath(relative).match(pattern[3:])

                    if is_match:
                        matches.append((file_path, file_data["modified_at"]))

            if not matches:
                return "No files found"

            # 수정 시간으로 정렬
            matches.sort(key=lambda x: x[1], reverse=True)
            file_paths = [path for path, _ in matches]

            return "\n".join(file_paths)

        @tool
        def grep_search(  # noqa: D417
            pattern: str,
            path: str = "/",
            include: str | None = None,
            output_mode: Literal[
                "files_with_matches", "content", "count"
            ] = "files_with_matches",
            state: Annotated[AnthropicToolsState, InjectedToolArg] = None,  # type: ignore[assignment]
        ) -> str:
            """모든 코드베이스 크기에서 작동하는 빠른 내용 검색 도구.

            정규 표현식을 사용하여 파일 내용을 검색합니다. 전체 정규식
            구문을 지원하며 include 매개변수로 파일을 패턴별로 필터링합니다.

            Args:
                pattern: 파일 내용에서 검색할 정규 표현식 패턴.
                path: 검색할 디렉토리. 지정하지 않으면 루트부터 검색합니다.
                include: 필터링할 파일 패턴 (예: "*.js", "*.{ts,tsx}").
                output_mode: 출력 형식:
                    - "files_with_matches": 일치하는 항목을 포함한 파일 경로만 (기본값)
                    - "content": 파일:줄:내용 형식의 일치하는 줄
                    - "count": 파일당 일치 항목 수

            Returns:
                output_mode에 따라 포맷된 검색 결과. 결과가 없으면
                "No matches found"를 반환합니다.
            """
            # 기본 경로 정규화
            base_path = path if path.startswith("/") else "/" + path

            # 정규식 패턴 컴파일 (검증용)
            try:
                regex = re.compile(pattern)
            except re.error as e:
                return f"Invalid regex pattern: {e}"

            if include and not _is_valid_include_pattern(include):
                return "Invalid include pattern"

            # 파일 검색
            files = cast("dict[str, Any]", state.get(self.state_key, {}))
            results: dict[str, list[tuple[int, str]]] = {}

            for file_path, file_data in files.items():
                if not file_path.startswith(base_path):
                    continue

                # include 필터 확인
                if include:
                    basename = Path(file_path).name
                    if not _match_include_pattern(basename, include):
                        continue

                # 파일 내용 검색
                for line_num, line in enumerate(file_data["content"], 1):
                    if regex.search(line):
                        if file_path not in results:
                            results[file_path] = []
                        results[file_path].append((line_num, line))

            if not results:
                return "No matches found"

            # 모드에 따라 출력 포맷
            return self._format_grep_results(results, output_mode)

        self.glob_search = glob_search
        self.grep_search = grep_search
        self.tools = [glob_search, grep_search]

    def _format_grep_results(
        self,
        results: dict[str, list[tuple[int, str]]],
        output_mode: str,
    ) -> str:
        """출력 모드에 따라 grep 결과를 포맷합니다."""
        if output_mode == "files_with_matches":
            # 파일 경로만 반환
            return "\n".join(sorted(results.keys()))

        if output_mode == "content":
            # 파일:줄:내용 형식으로 반환
            lines = []
            for file_path in sorted(results.keys()):
                for line_num, line in results[file_path]:
                    lines.append(f"{file_path}:{line_num}:{line}")
            return "\n".join(lines)

        if output_mode == "count":
            # 파일:개수 형식으로 반환
            lines = []
            for file_path in sorted(results.keys()):
                count = len(results[file_path])
                lines.append(f"{file_path}:{count}")
            return "\n".join(lines)

        # 기본값은 files_with_matches
        return "\n".join(sorted(results.keys()))


__all__ = [
    "StateFileSearchMiddleware",
]
