"""인메모리 문서 인덱스입니다."""

import operator
import uuid
from collections.abc import Sequence
from typing import Any, cast

from pydantic import Field
from typing_extensions import override

from langchain_core._api import beta
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.indexing import UpsertResponse
from langchain_core.indexing.base import DeleteResponse, DocumentIndex


@beta(message="버전 0.2.29에 도입되었습니다. 기본 추상화는 변경될 수 있습니다.")
class InMemoryDocumentIndex(DocumentIndex):
    """인메모리 문서 인덱스입니다.

    딕셔너리에 문서를 저장하는 인메모리 문서 인덱스입니다.

    주어진 쿼리가 문서에 나타나는 횟수를 기준으로 문서를 반환하는
    간단한 검색 API를 제공합니다.
    """

    store: dict[str, Document] = Field(default_factory=dict)
    top_k: int = 4

    @override
    def upsert(self, items: Sequence[Document], /, **kwargs: Any) -> UpsertResponse:
        """인덱스에 문서를 업서트합니다.

        Args:
            items: 인덱스에 추가할 문서 시퀀스입니다.
            **kwargs: 추가 키워드 인수입니다.

        Returns:
            인덱스에 성공적으로 추가되거나 업데이트된 ID 목록과
            추가되거나 업데이트에 실패한 ID 목록을 포함하는 응답 객체입니다.
        """
        ok_ids = []

        for item in items:
            if item.id is None:
                id_ = str(uuid.uuid4())
                item_ = item.model_copy()
                item_.id = id_
            else:
                item_ = item
                id_ = item.id

            self.store[id_] = item_
            ok_ids.append(cast("str", item_.id))

        return UpsertResponse(succeeded=ok_ids, failed=[])

    @override
    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> DeleteResponse:
        """ID로 삭제합니다.

        Args:
            ids: 삭제할 ID 목록입니다.

        Raises:
            ValueError: ids가 None인 경우 발생합니다.

        Returns:
            성공적으로 삭제된 ID 목록과 삭제에 실패한 ID 목록을 포함하는
            응답 객체입니다.
        """
        if ids is None:
            msg = "IDs must be provided for deletion"
            raise ValueError(msg)

        ok_ids = []

        for id_ in ids:
            if id_ in self.store:
                del self.store[id_]
                ok_ids.append(id_)

        return DeleteResponse(
            succeeded=ok_ids, num_deleted=len(ok_ids), num_failed=0, failed=[]
        )

    @override
    def get(self, ids: Sequence[str], /, **kwargs: Any) -> list[Document]:
        return [self.store[id_] for id_ in ids if id_ in self.store]

    @override
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        counts_by_doc = []

        for document in self.store.values():
            count = document.page_content.count(query)
            counts_by_doc.append((document, count))

        counts_by_doc.sort(key=operator.itemgetter(1), reverse=True)
        return [doc.model_copy() for doc, count in counts_by_doc[: self.top_k]]
