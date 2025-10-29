"""Python 코드 텍스트 분할기."""

from __future__ import annotations

from typing import Any

from langchain_text_splitters.base import Language
from langchain_text_splitters.character import RecursiveCharacterTextSplitter


class PythonCodeTextSplitter(RecursiveCharacterTextSplitter):
    """Python 구문을 따라 텍스트를 분할하려고 시도합니다."""

    def __init__(self, **kwargs: Any) -> None:
        """PythonCodeTextSplitter를 초기화합니다."""
        separators = self.get_separators_for_language(Language.PYTHON)
        super().__init__(separators=separators, **kwargs)
