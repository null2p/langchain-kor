"""spaCy 텍스트 분할기."""

from __future__ import annotations

from typing import Any

from langchain_text_splitters.base import TextSplitter

try:
    # Type ignores needed as long as spacy doesn't support Python 3.14.
    import spacy  # type: ignore[import-not-found, unused-ignore]
    from spacy.lang.en import English  # type: ignore[import-not-found, unused-ignore]
    from spacy.language import Language  # type: ignore[import-not-found, unused-ignore]

    _HAS_SPACY = True
except ImportError:
    _HAS_SPACY = False


class SpacyTextSplitter(TextSplitter):
    """spaCy 패키지를 사용하여 텍스트를 분할합니다.

    기본적으로 spaCy의 `en_core_web_sm` 모델이 사용되며
    기본 max_length는 1000000입니다(이 모델이 처리할 수 있는 최대 문자 길이이며
    대용량 파일의 경우 증가시킬 수 있습니다). 더 빠르지만 정확도가 낮을 수 있는 분할을 위해
    `pipeline='sentencizer'`를 사용할 수 있습니다.
    """

    def __init__(
        self,
        separator: str = "\n\n",
        pipeline: str = "en_core_web_sm",
        max_length: int = 1_000_000,
        *,
        strip_whitespace: bool = True,
        **kwargs: Any,
    ) -> None:
        """spaCy 텍스트 분할기를 초기화합니다."""
        super().__init__(**kwargs)
        self._tokenizer = _make_spacy_pipeline_for_splitting(
            pipeline, max_length=max_length
        )
        self._separator = separator
        self._strip_whitespace = strip_whitespace

    def split_text(self, text: str) -> list[str]:
        """입력 텍스트를 분할하고 청크를 반환합니다."""
        splits = (
            s.text if self._strip_whitespace else s.text_with_ws
            for s in self._tokenizer(text).sents
        )
        return self._merge_splits(splits, self._separator)


def _make_spacy_pipeline_for_splitting(
    pipeline: str, *, max_length: int = 1_000_000
) -> Language:
    if not _HAS_SPACY:
        msg = "Spacy is not installed, please install it with `pip install spacy`."
        raise ImportError(msg)
    if pipeline == "sentencizer":
        sentencizer: Language = English()
        sentencizer.add_pipe("sentencizer")
    else:
        sentencizer = spacy.load(pipeline, exclude=["ner", "tagger"])
        sentencizer.max_length = max_length
    return sentencizer
