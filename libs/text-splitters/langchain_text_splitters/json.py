"""JSON 텍스트 분할기."""

from __future__ import annotations

import copy
import json
from typing import Any

from langchain_core.documents import Document


class RecursiveJsonSplitter:
    """계층 구조를 보존하면서 JSON 데이터를 더 작고 구조화된 청크로 분할합니다.

    이 클래스는 구성 가능한 최대 및 최소 청크 크기를 기반으로 JSON 데이터를
    더 작은 딕셔너리 또는 JSON 형식 문자열로 분할하는 메서드를 제공합니다.
    중첩된 JSON 구조를 지원하고, 더 나은 청킹을 위해 선택적으로 리스트를 딕셔너리로 변환하며,
    추가 사용을 위한 문서 객체 생성을 허용합니다.
    """

    max_chunk_size: int = 2000
    """각 청크의 최대 크기."""
    min_chunk_size: int = 1800
    """각 청크의 최소 크기. 명시적으로 제공되지 않으면
    `max_chunk_size`에서 파생됩니다."""

    def __init__(
        self, max_chunk_size: int = 2000, min_chunk_size: int | None = None
    ) -> None:
        """텍스트 처리를 위한 청크 크기 구성을 초기화합니다.

        이 생성자는 최대 및 최소 청크 크기를 설정하며,
        명시적으로 제공되지 않은 경우 `min_chunk_size`가 `max_chunk_size`보다
        약간 작은 값으로 기본 설정되도록 합니다.

        Args:
            max_chunk_size: 청크의 최대 크기.
            min_chunk_size: 청크의 최소 크기. `None`인 경우
                최대 청크 크기에서 200을 뺀 값으로 기본 설정되며 하한은 50입니다.
        """
        super().__init__()
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = (
            min_chunk_size
            if min_chunk_size is not None
            else max(max_chunk_size - 200, 50)
        )

    @staticmethod
    def _json_size(data: dict[str, Any]) -> int:
        """직렬화된 JSON 객체의 크기를 계산합니다."""
        return len(json.dumps(data))

    @staticmethod
    def _set_nested_dict(
        d: dict[str, Any],
        path: list[str],
        value: Any,  # noqa: ANN401
    ) -> None:
        """주어진 경로를 기반으로 중첩된 딕셔너리에 값을 설정합니다."""
        for key in path[:-1]:
            d = d.setdefault(key, {})
        d[path[-1]] = value

    def _list_to_dict_preprocessing(
        self,
        data: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        if isinstance(data, dict):
            # Process each key-value pair in the dictionary
            return {k: self._list_to_dict_preprocessing(v) for k, v in data.items()}
        if isinstance(data, list):
            # Convert the list to a dictionary with index-based keys
            return {
                str(i): self._list_to_dict_preprocessing(item)
                for i, item in enumerate(data)
            }
        # Base case: the item is neither a dict nor a list, so return it unchanged
        return data

    def _json_split(
        self,
        data: Any,  # noqa: ANN401
        current_path: list[str] | None = None,
        chunks: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """구조를 보존하면서 json을 최대 크기의 딕셔너리로 분할합니다."""
        current_path = current_path or []
        chunks = chunks if chunks is not None else [{}]
        if isinstance(data, dict):
            for key, value in data.items():
                new_path = [*current_path, key]
                chunk_size = self._json_size(chunks[-1])
                size = self._json_size({key: value})
                remaining = self.max_chunk_size - chunk_size

                if size < remaining:
                    # Add item to current chunk
                    self._set_nested_dict(chunks[-1], new_path, value)
                else:
                    if chunk_size >= self.min_chunk_size:
                        # Chunk is big enough, start a new chunk
                        chunks.append({})

                    # Iterate
                    self._json_split(value, new_path, chunks)
        else:
            # handle single item
            self._set_nested_dict(chunks[-1], current_path, data)
        return chunks

    def split_json(
        self,
        json_data: dict[str, Any],
        convert_lists: bool = False,  # noqa: FBT001,FBT002
    ) -> list[dict[str, Any]]:
        """JSON을 JSON 청크 목록으로 분할합니다."""
        if convert_lists:
            chunks = self._json_split(self._list_to_dict_preprocessing(json_data))
        else:
            chunks = self._json_split(json_data)

        # Remove the last chunk if it's empty
        if not chunks[-1]:
            chunks.pop()
        return chunks

    def split_text(
        self,
        json_data: dict[str, Any],
        convert_lists: bool = False,  # noqa: FBT001,FBT002
        ensure_ascii: bool = True,  # noqa: FBT001,FBT002
    ) -> list[str]:
        """JSON을 JSON 형식 문자열 목록으로 분할합니다."""
        chunks = self.split_json(json_data=json_data, convert_lists=convert_lists)

        # Convert to string
        return [json.dumps(chunk, ensure_ascii=ensure_ascii) for chunk in chunks]

    def create_documents(
        self,
        texts: list[dict[str, Any]],
        convert_lists: bool = False,  # noqa: FBT001,FBT002
        ensure_ascii: bool = True,  # noqa: FBT001,FBT002
        metadatas: list[dict[Any, Any]] | None = None,
    ) -> list[Document]:
        """json 객체(`dict`) 목록에서 `Document` 객체 목록을 생성합니다."""
        metadatas_ = metadatas or [{}] * len(texts)
        documents = []
        for i, text in enumerate(texts):
            for chunk in self.split_text(
                json_data=text, convert_lists=convert_lists, ensure_ascii=ensure_ascii
            ):
                metadata = copy.deepcopy(metadatas_[i])
                new_doc = Document(page_content=chunk, metadata=metadata)
                documents.append(new_doc)
        return documents
