"""문장 트랜스포머 텍스트 분할기."""

from __future__ import annotations

from typing import Any, cast

from langchain_text_splitters.base import TextSplitter, Tokenizer, split_text_on_tokens

try:
    # Type ignores needed as long as sentence-transformers doesn't support Python 3.14.
    from sentence_transformers import (  # type: ignore[import-not-found, unused-ignore]
        SentenceTransformer,
    )

    _HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    _HAS_SENTENCE_TRANSFORMERS = False


class SentenceTransformersTokenTextSplitter(TextSplitter):
    """문장 모델 토크나이저를 사용하여 텍스트를 토큰으로 분할합니다."""

    def __init__(
        self,
        chunk_overlap: int = 50,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        tokens_per_chunk: int | None = None,
        **kwargs: Any,
    ) -> None:
        """새로운 TextSplitter를 생성합니다."""
        super().__init__(**kwargs, chunk_overlap=chunk_overlap)

        if not _HAS_SENTENCE_TRANSFORMERS:
            msg = (
                "Could not import sentence_transformers python package. "
                "This is needed in order to use SentenceTransformersTokenTextSplitter. "
                "Please install it with `pip install sentence-transformers`."
            )
            raise ImportError(msg)

        self.model_name = model_name
        self._model = SentenceTransformer(self.model_name)
        self.tokenizer = self._model.tokenizer
        self._initialize_chunk_configuration(tokens_per_chunk=tokens_per_chunk)

    def _initialize_chunk_configuration(self, *, tokens_per_chunk: int | None) -> None:
        self.maximum_tokens_per_chunk = self._model.max_seq_length

        if tokens_per_chunk is None:
            self.tokens_per_chunk = self.maximum_tokens_per_chunk
        else:
            self.tokens_per_chunk = tokens_per_chunk

        if self.tokens_per_chunk > self.maximum_tokens_per_chunk:
            msg = (
                f"The token limit of the models '{self.model_name}'"
                f" is: {self.maximum_tokens_per_chunk}."
                f" Argument tokens_per_chunk={self.tokens_per_chunk}"
                f" > maximum token limit."
            )
            raise ValueError(msg)

    def split_text(self, text: str) -> list[str]:
        """토큰을 기준으로 텍스트를 분할하여 입력 텍스트를 더 작은 구성 요소로 분할합니다.

        이 메서드는 비공개 `_encode` 메서드를 사용하여 입력 텍스트를 인코딩한 다음
        인코딩된 결과에서 시작 및 종료 토큰 ID를 제거합니다. 처리된 세그먼트를
        문자열 목록으로 반환합니다.

        Args:
            text: 분할할 입력 텍스트.

        Returns:
            인코딩 및 처리 후 입력 텍스트에서 파생된 문자열 구성 요소 목록.
        """

        def encode_strip_start_and_stop_token_ids(text: str) -> list[int]:
            return self._encode(text)[1:-1]

        tokenizer = Tokenizer(
            chunk_overlap=self._chunk_overlap,
            tokens_per_chunk=self.tokens_per_chunk,
            decode=self.tokenizer.decode,
            encode=encode_strip_start_and_stop_token_ids,
        )

        return split_text_on_tokens(text=text, tokenizer=tokenizer)

    def count_tokens(self, *, text: str) -> int:
        """주어진 텍스트의 토큰 수를 계산합니다.

        이 메서드는 비공개 `_encode` 메서드를 사용하여 입력 텍스트를 인코딩하고
        인코딩된 결과의 총 토큰 수를 계산합니다.

        Args:
            text: 토큰 수를 계산할 입력 텍스트.

        Returns:
            인코딩된 텍스트의 토큰 수.
        """
        return len(self._encode(text))

    _max_length_equal_32_bit_integer: int = 2**32

    def _encode(self, text: str) -> list[int]:
        token_ids_with_start_and_end_token_ids = self.tokenizer.encode(
            text,
            max_length=self._max_length_equal_32_bit_integer,
            truncation="do_not_truncate",
        )
        return cast("list[int]", token_ids_with_start_and_end_token_ids)
