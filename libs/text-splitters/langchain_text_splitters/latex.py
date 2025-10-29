"""LaTeX 텍스트 분할기."""

from __future__ import annotations

from typing import Any

from langchain_text_splitters.base import Language
from langchain_text_splitters.character import RecursiveCharacterTextSplitter


class LatexTextSplitter(RecursiveCharacterTextSplitter):
    """LaTeX 형식의 레이아웃 요소를 따라 텍스트를 분할하려고 시도합니다."""

    def __init__(self, **kwargs: Any) -> None:
        """LatexTextSplitter를 초기화합니다."""
        separators = self.get_separators_for_language(Language.LATEX)
        super().__init__(separators=separators, **kwargs)
