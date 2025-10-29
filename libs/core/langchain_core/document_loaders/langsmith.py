"""LangSmith 문서 로더."""

import datetime
import json
import uuid
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from langsmith import Client as LangSmithClient
from typing_extensions import override

from langchain_core.document_loaders.base import BaseLoader
from langchain_core.documents import Document


class LangSmithLoader(BaseLoader):
    """LangSmith 데이터셋 예제를 문서로 로드합니다.

    예제 입력을 Document 페이지 콘텐츠로 로드하고 전체 예제를
    Document 메타데이터에 배치합니다. 이를 통해 로드된 문서에서
    퓨샷 예제 검색기를 쉽게 생성할 수 있습니다.

    ??? note "지연 로드"

        ```python
        from langchain_core.document_loaders import LangSmithLoader

        loader = LangSmithLoader(dataset_id="...", limit=100)
        docs = []
        for doc in loader.lazy_load():
            docs.append(doc)
        ```

        ```python
        # -> [Document("...", metadata={"inputs": {...}, "outputs": {...}, ...}), ...]
        ```
    """

    def __init__(
        self,
        *,
        dataset_id: uuid.UUID | str | None = None,
        dataset_name: str | None = None,
        example_ids: Sequence[uuid.UUID | str] | None = None,
        as_of: datetime.datetime | str | None = None,
        splits: Sequence[str] | None = None,
        inline_s3_urls: bool = True,
        offset: int = 0,
        limit: int | None = None,
        metadata: dict | None = None,
        filter: str | None = None,  # noqa: A002
        content_key: str = "",
        format_content: Callable[..., str] | None = None,
        client: LangSmithClient | None = None,
        **client_kwargs: Any,
    ) -> None:
        """LangSmith 로더를 생성합니다.

        Args:
            dataset_id: 필터링할 데이터셋의 ID.
            dataset_name: 필터링할 데이터셋의 이름.
            content_key: Document 페이지 콘텐츠로 설정할 입력 키. `'.'` 문자는
                중첩된 키로 해석됩니다. 예를 들어 `content_key="first.second"`는
                `Document(page_content=format_content(example.inputs["first"]["second"]))`를
                생성합니다.
            format_content: 예제 입력에서 추출된 콘텐츠를 문자열로 변환하는 함수.
                기본값은 콘텐츠를 JSON 인코딩합니다.
            example_ids: 필터링할 예제의 ID들.
            as_of: 데이터셋 버전 태그 또는
                예제를 검색할 시점의 타임스탬프.
                응답 예제는 태그가 지정된(또는 타임스탬프가 찍힌) 버전 시점에
                존재했던 것만 포함됩니다.
            splits: 데이터셋 분할 목록으로, 'train', 'test' 또는 'validation'과 같은
                데이터셋의 구분입니다.
                지정된 분할의 예제만 반환합니다.
            inline_s3_urls: S3 URL을 인라인으로 처리할지 여부.
            offset: 시작할 오프셋.
            limit: 반환할 최대 예제 수.
            metadata: 필터링할 메타데이터.
            filter: 예제에 적용할 구조화된 필터 문자열.
            client: LangSmith Client. 제공되지 않으면 아래 인자에서 초기화됩니다.
            client_kwargs: LangSmith 클라이언트 초기화에 전달할 키워드 인자.
                `client`가 제공되지 않은 경우에만 지정해야 합니다.

        Raises:
            ValueError: `client`와 `client_kwargs`가 모두 제공된 경우.
        """  # noqa: E501
        if client and client_kwargs:
            raise ValueError
        self._client = client or LangSmithClient(**client_kwargs)
        self.content_key = list(content_key.split(".")) if content_key else []
        self.format_content = format_content or _stringify
        self.dataset_id = dataset_id
        self.dataset_name = dataset_name
        self.example_ids = example_ids
        self.as_of = as_of
        self.splits = splits
        self.inline_s3_urls = inline_s3_urls
        self.offset = offset
        self.limit = limit
        self.metadata = metadata
        self.filter = filter

    @override
    def lazy_load(self) -> Iterator[Document]:
        for example in self._client.list_examples(
            dataset_id=self.dataset_id,
            dataset_name=self.dataset_name,
            example_ids=self.example_ids,
            as_of=self.as_of,
            splits=self.splits,
            inline_s3_urls=self.inline_s3_urls,
            offset=self.offset,
            limit=self.limit,
            metadata=self.metadata,
            filter=self.filter,
        ):
            content: Any = example.inputs
            for key in self.content_key:
                content = content[key]
            content_str = self.format_content(content)
            metadata = example.dict()
            # Stringify datetime and UUID types.
            for k in ("dataset_id", "created_at", "modified_at", "source_run_id", "id"):
                metadata[k] = str(metadata[k]) if metadata[k] else metadata[k]
            yield Document(content_str, metadata=metadata)


def _stringify(x: str | dict) -> str:
    if isinstance(x, str):
        return x
    try:
        return json.dumps(x, indent=2)
    except Exception:
        return str(x)
