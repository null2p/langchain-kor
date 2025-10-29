"""KoNLPy 텍스트 분할기."""

from __future__ import annotations

from typing import Any

from langchain_text_splitters.base import TextSplitter

try:
    import konlpy

    _HAS_KONLPY = True
except ImportError:
    _HAS_KONLPY = False


class KonlpyTextSplitter(TextSplitter):
    """KoNLPy 패키지를 사용하여 텍스트를 분할합니다.

    한국어 텍스트 분할에 적합합니다.
    """

    def __init__(
        self,
        separator: str = "\n\n",
        **kwargs: Any,
    ) -> None:
        """KoNLPy 텍스트 분할기를 초기화합니다."""
        super().__init__(**kwargs)
        self._separator = separator
        if not _HAS_KONLPY:
            msg = """
                Konlpy is not installed, please install it with
                `pip install konlpy`
                """
            raise ImportError(msg)
        self.kkma = konlpy.tag.Kkma()

    def split_text(self, text: str) -> list[str]:
        """입력 텍스트를 분할하고 청크를 반환합니다."""
        splits = self.kkma.sentences(text)
        return self._merge_splits(splits, self._separator)
