"""JavaScript 프레임워크 텍스트 분할기."""

import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter


class JSFrameworkTextSplitter(RecursiveCharacterTextSplitter):
    """React (JSX), Vue 및 Svelte 코드를 처리하는 텍스트 분할기.

    이 분할기는 RecursiveCharacterTextSplitter를 확장하여
    다음과 같은 방법으로 React (JSX), Vue 및 Svelte 코드를 처리합니다:

    1. 텍스트에서 사용자 정의 컴포넌트 태그 감지 및 추출
    2. 표준 JS 구문과 함께 해당 태그를 추가 구분자로 사용

    분할기는 다음을 결합합니다:

    * 구분자로서의 사용자 정의 컴포넌트 태그 (예: <Component, <div)
    * JavaScript 구문 요소 (function, const, if 등)
    * 줄 바꿈 기준 표준 텍스트 분할

    이를 통해 React, Vue 및 Svelte 컴포넌트 코드에서
    자연스러운 경계에서 청크를 나눌 수 있습니다.
    """

    def __init__(
        self,
        separators: list[str] | None = None,
        chunk_size: int = 2000,
        chunk_overlap: int = 0,
        **kwargs: Any,
    ) -> None:
        """JS Framework 텍스트 분할기를 초기화합니다.

        Args:
            separators: 사용할 사용자 정의 구분자 문자열의 선택적 목록
            chunk_size: 반환할 청크의 최대 크기
            chunk_overlap: 청크 간 중복되는 문자 수
            **kwargs: 부모 클래스에 전달할 추가 인수
        """
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs)
        self._separators = separators or []

    def split_text(self, text: str) -> list[str]:
        """텍스트를 청크로 분할합니다.

        이 메서드는 다음과 같은 방법으로 텍스트를 청크로 분할합니다:

        * 정규식을 사용하여 고유한 여는 컴포넌트 태그 추출
        * 추출된 태그와 JS 구분자로 구분자 목록 생성
        * 부모 클래스 메서드를 호출하여 구분자를 사용해 텍스트 분할

        Args:
            text: 분할할 코드가 포함된 문자열

        Returns:
            컴포넌트 및 JS 경계에서 분할된 텍스트 청크 목록
        """
        # Extract unique opening component tags using regex
        # Regex to match opening tags, excluding self-closing tags
        opening_tags = re.findall(r"<\s*([a-zA-Z0-9]+)[^>]*>", text)

        component_tags = []
        for tag in opening_tags:
            if tag not in component_tags:
                component_tags.append(tag)
        component_separators = [f"<{tag}" for tag in component_tags]

        js_separators = [
            "\nexport ",
            " export ",
            "\nfunction ",
            "\nasync function ",
            " async function ",
            "\nconst ",
            "\nlet ",
            "\nvar ",
            "\nclass ",
            " class ",
            "\nif ",
            " if ",
            "\nfor ",
            " for ",
            "\nwhile ",
            " while ",
            "\nswitch ",
            " switch ",
            "\ncase ",
            " case ",
            "\ndefault ",
            " default ",
        ]
        separators = (
            self._separators
            + js_separators
            + component_separators
            + ["<>", "\n\n", "&&\n", "||\n"]
        )
        self._separators = separators
        return super().split_text(text)
