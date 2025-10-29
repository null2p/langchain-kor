"""벡터 스토어에 문서를 인덱싱하는 로직을 포함하는 모듈입니다."""

from __future__ import annotations

import hashlib
import json
import uuid
import warnings
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Callable,
    Iterable,
    Iterator,
    Sequence,
)
from itertools import islice
from typing import (
    Any,
    Literal,
    TypedDict,
    TypeVar,
    cast,
)

from langchain_core.document_loaders.base import BaseLoader
from langchain_core.documents import Document
from langchain_core.exceptions import LangChainException
from langchain_core.indexing.base import DocumentIndex, RecordManager
from langchain_core.vectorstores import VectorStore

# Magic UUID to use as a namespace for hashing.
# Used to try and generate a unique UUID for each document
# from hashing the document content and metadata.
NAMESPACE_UUID = uuid.UUID(int=1984)


T = TypeVar("T")


def _hash_string_to_uuid(input_string: str) -> str:
    """문자열을 해시하고 해당하는 UUID를 반환합니다."""
    hash_value = hashlib.sha1(
        input_string.encode("utf-8"), usedforsecurity=False
    ).hexdigest()
    return str(uuid.uuid5(NAMESPACE_UUID, hash_value))


_WARNED_ABOUT_SHA1: bool = False


def _warn_about_sha1() -> None:
    """SHA-1 충돌 취약성에 대한 일회성 경고를 발생시킵니다."""
    # Global variable OK in this case
    global _WARNED_ABOUT_SHA1  # noqa: PLW0603
    if not _WARNED_ABOUT_SHA1:
        warnings.warn(
            "Using SHA-1 for document hashing. SHA-1 is *not* "
            "collision-resistant; a motivated attacker can construct distinct inputs "
            "that map to the same fingerprint. If this matters in your "
            "threat model, switch to a stronger algorithm such "
            "as 'blake2b', 'sha256', or 'sha512' by specifying "
            " `key_encoder` parameter in the `index` or `aindex` function. ",
            category=UserWarning,
            stacklevel=2,
        )
        _WARNED_ABOUT_SHA1 = True


def _hash_string(
    input_string: str, *, algorithm: Literal["sha1", "sha256", "sha512", "blake2b"]
) -> uuid.UUID:
    """설정된 알고리즘을 사용하여 *input_string*을 결정론적 UUID로 해시합니다."""
    if algorithm == "sha1":
        _warn_about_sha1()
    hash_value = _calculate_hash(input_string, algorithm)
    return uuid.uuid5(NAMESPACE_UUID, hash_value)


def _hash_nested_dict(
    data: dict[Any, Any], *, algorithm: Literal["sha1", "sha256", "sha512", "blake2b"]
) -> uuid.UUID:
    """설정된 알고리즘을 사용하여 중첩된 딕셔너리를 UUID로 해시합니다."""
    serialized_data = json.dumps(data, sort_keys=True)
    return _hash_string(serialized_data, algorithm=algorithm)


def _batch(size: int, iterable: Iterable[T]) -> Iterator[list[T]]:
    """유틸리티 배치 함수입니다."""
    it = iter(iterable)
    while True:
        chunk = list(islice(it, size))
        if not chunk:
            return
        yield chunk


async def _abatch(size: int, iterable: AsyncIterable[T]) -> AsyncIterator[list[T]]:
    """유틸리티 배치 함수입니다."""
    batch: list[T] = []
    async for element in iterable:
        if len(batch) < size:
            batch.append(element)

        if len(batch) >= size:
            yield batch
            batch = []

    if batch:
        yield batch


def _get_source_id_assigner(
    source_id_key: str | Callable[[Document], str] | None,
) -> Callable[[Document], str | None]:
    """문서에서 소스 ID를 가져옵니다."""
    if source_id_key is None:
        return lambda _doc: None
    if isinstance(source_id_key, str):
        return lambda doc: doc.metadata[source_id_key]
    if callable(source_id_key):
        return source_id_key
    msg = (
        f"source_id_key should be either None, a string or a callable. "
        f"Got {source_id_key} of type {type(source_id_key)}."
    )
    raise ValueError(msg)


def _deduplicate_in_order(
    hashed_documents: Iterable[Document],
) -> Iterator[Document]:
    """순서를 유지하면서 해시된 문서 목록에서 중복을 제거합니다."""
    seen: set[str] = set()

    for hashed_doc in hashed_documents:
        if hashed_doc.id not in seen:
            # At this stage, the id is guaranteed to be a string.
            # Avoiding unnecessary run time checks.
            seen.add(cast("str", hashed_doc.id))
            yield hashed_doc


class IndexingException(LangChainException):
    """인덱싱 작업이 실패했을 때 발생합니다."""


def _calculate_hash(
    text: str, algorithm: Literal["sha1", "sha256", "sha512", "blake2b"]
) -> str:
    """*algorithm*을 사용하여 *text*의 16진수 다이제스트를 반환합니다."""
    if algorithm == "sha1":
        # Calculate the SHA-1 hash and return it as a UUID.
        digest = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()
        return str(uuid.uuid5(NAMESPACE_UUID, digest))
    if algorithm == "blake2b":
        return hashlib.blake2b(text.encode("utf-8")).hexdigest()
    if algorithm == "sha256":
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    if algorithm == "sha512":
        return hashlib.sha512(text.encode("utf-8")).hexdigest()
    msg = f"Unsupported hashing algorithm: {algorithm}"
    raise ValueError(msg)


def _get_document_with_hash(
    document: Document,
    *,
    key_encoder: Callable[[Document], str]
    | Literal["sha1", "sha256", "sha512", "blake2b"],
) -> Document:
    """문서의 해시를 계산하고 uid에 할당합니다.

    사전 정의된 해싱 알고리즘 중 하나를 사용할 때, 해시는 문서의
    콘텐츠와 메타데이터를 해싱하여 계산됩니다.

    Args:
        document: 해시할 문서입니다.
        key_encoder: 문서를 해싱하는 데 사용할 해싱 알고리즘입니다.
            제공되지 않으면 SHA-1을 사용하는 기본 인코더가 사용됩니다.
            SHA-1은 충돌에 강하지 않으며, 악의적인 공격자가
            동일한 캐시 키로 해시되는 두 개의 다른 텍스트를
            만들 수 있습니다.

            새 애플리케이션은 이러한 위험을 피하기 위해 대체 인코더 중 하나를
            사용하거나 사용자 정의 강력한 키 인코더 함수를 제공해야 합니다.

            키 인코더를 변경할 때 캐시에서 중복 문서를 피하기 위해
            인덱스도 변경해야 합니다.

    Raises:
        ValueError: 메타데이터를 json으로 직렬화할 수 없는 경우 발생합니다.

    Returns:
        콘텐츠와 메타데이터의 해시를 기반으로 한 고유 식별자가 있는 문서입니다.
    """
    metadata: dict[str, Any] = dict(document.metadata or {})

    if callable(key_encoder):
        # If key_encoder is a callable, we use it to generate the hash.
        hash_ = key_encoder(document)
    else:
        # The hashes are calculated separate for the content and the metadata.
        content_hash = _calculate_hash(document.page_content, algorithm=key_encoder)
        try:
            serialized_meta = json.dumps(metadata, sort_keys=True)
        except Exception as e:
            msg = (
                f"Failed to hash metadata: {e}. "
                f"Please use a dict that can be serialized using json."
            )
            raise ValueError(msg) from e
        metadata_hash = _calculate_hash(serialized_meta, algorithm=key_encoder)
        hash_ = _calculate_hash(content_hash + metadata_hash, algorithm=key_encoder)

    return Document(
        # Assign a unique identifier based on the hash.
        id=hash_,
        page_content=document.page_content,
        metadata=document.metadata,
    )


# This internal abstraction was imported by the langchain package internally, so
# we keep it here for backwards compatibility.
class _HashedDocument:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """이 클래스가 인스턴스화되면 오류를 발생시킵니다."""
        msg = (
            "_HashedDocument is an internal abstraction that was deprecated in "
            " langchain-core 0.3.63. This abstraction is marked as private and "
            " should not have been used directly. If you are seeing this error, please "
            " update your code appropriately."
        )
        raise NotImplementedError(msg)


def _delete(
    vector_store: VectorStore | DocumentIndex,
    ids: list[str],
) -> None:
    if isinstance(vector_store, VectorStore):
        delete_ok = vector_store.delete(ids)
        if delete_ok is not None and delete_ok is False:
            msg = "The delete operation to VectorStore failed."
            raise IndexingException(msg)
    elif isinstance(vector_store, DocumentIndex):
        delete_response = vector_store.delete(ids)
        if "num_failed" in delete_response and delete_response["num_failed"] > 0:
            msg = "The delete operation to DocumentIndex failed."
            raise IndexingException(msg)
    else:
        msg = (
            f"Vectorstore should be either a VectorStore or a DocumentIndex. "
            f"Got {type(vector_store)}."
        )
        raise TypeError(msg)


# PUBLIC API


class IndexingResult(TypedDict):
    """인덱싱 작업 결과에 대한 상세한 분석을 반환합니다."""

    num_added: int
    """추가된 문서의 수입니다."""
    num_updated: int
    """최신 상태가 아니어서 업데이트된 문서의 수입니다."""
    num_deleted: int
    """삭제된 문서의 수입니다."""
    num_skipped: int
    """이미 최신 상태여서 건너뛴 문서의 수입니다."""


def index(
    docs_source: BaseLoader | Iterable[Document],
    record_manager: RecordManager,
    vector_store: VectorStore | DocumentIndex,
    *,
    batch_size: int = 100,
    cleanup: Literal["incremental", "full", "scoped_full"] | None = None,
    source_id_key: str | Callable[[Document], str] | None = None,
    cleanup_batch_size: int = 1_000,
    force_update: bool = False,
    key_encoder: Literal["sha1", "sha256", "sha512", "blake2b"]
    | Callable[[Document], str] = "sha1",
    upsert_kwargs: dict[str, Any] | None = None,
) -> IndexingResult:
    """로더에서 벡터 스토어로 데이터를 인덱싱합니다.

    인덱싱 기능은 관리자를 사용하여 벡터 스토어에 있는 문서를
    추적합니다.

    이를 통해 어떤 문서가 업데이트되었는지, 어떤 문서가 삭제되었는지,
    어떤 문서를 건너뛰어야 하는지 추적할 수 있습니다.

    현재로서는 문서가 해시를 사용하여 인덱싱되며, 사용자는
    문서의 uid를 지정할 수 없습니다.

    !!! warning "0.3.25에서 동작 변경됨"
        `scoped_full` 정리 모드가 추가되었습니다.

    !!! warning

        * full 모드에서는 로더가 데이터셋의 일부가 아닌
          전체 데이터셋을 반환해야 합니다.
          그렇지 않으면 auto_cleanup이 삭제하지 말아야 할 문서를
          제거하게 됩니다.
        * incremental 모드에서는 특정 소스 ID와 연결된 문서가
          여러 배치에 나타나는 경우 인덱싱 API가 일부 중복 작업을 수행합니다.
          이것은 여전히 인덱스의 올바른 최종 상태를 만들지만,
          안타깝게도 100% 효율적이지는 않습니다. 예를 들어, 주어진 문서가
          15개의 청크로 분할되고 배치 크기 5로 인덱싱하면 동일한 소스 ID를 가진
          3개의 배치가 생깁니다. 일반적으로 너무 많은 중복 작업을 피하려면
          가능한 한 큰 배치 크기를 선택하십시오.
        * `scoped_full` 모드는 적절한 배치 크기를 결정하기 어렵거나
          데이터 로더가 전체 데이터셋을 한 번에 반환할 수 없는 경우에 적합합니다.
          이 모드는 메모리에서 소스 ID를 추적하며, 대부분의 사용 사례에는 문제가 없습니다.
          데이터셋이 큰 경우(10M+ 문서), 어쨌든 인덱싱 프로세스를
          병렬화해야 할 것입니다.

    Args:
        docs_source: 인덱싱할 문서의 데이터 로더 또는 이터러블입니다.
        record_manager: 어떤 문서가 업데이트되었는지 추적하기 위한
            타임스탬프 세트입니다.
        vector_store: 문서를 인덱싱할 VectorStore 또는 DocumentIndex입니다.
        batch_size: 인덱싱 시 사용할 배치 크기입니다.
        cleanup: 문서 정리 처리 방법입니다.

            - incremental: 업데이트되지 않았고 인덱싱 중 확인된
              소스 ID와 연결된 모든 문서를 정리합니다.
              정리는 인덱싱 중에 지속적으로 수행되어 사용자가 중복 콘텐츠를
              볼 가능성을 최소화합니다.
            - full: 이번 인덱싱 실행에서 로더가 반환하지 않은 모든 문서를
              삭제합니다.
              정리는 모든 문서가 인덱싱된 후 실행됩니다.
              즉, 사용자가 인덱싱 중에 중복 콘텐츠를 볼 수 있습니다.
            - scoped_full: Full과 유사하지만, 업데이트되지 않았고
              인덱싱 중 확인된 소스 ID와 연결된 모든 문서만 삭제합니다.
            - None: 어떤 문서도 삭제하지 않습니다.
        source_id_key: 문서의 원본 소스를 식별하는 데 도움이 되는
            선택적 키입니다.
        cleanup_batch_size: 문서를 정리할 때 사용할 배치 크기입니다.
        force_update: 레코드 관리자에 있는 경우에도 문서를 강제로 업데이트합니다.
            업데이트된 임베딩으로 재인덱싱하는 경우 유용합니다.
        key_encoder: 문서 콘텐츠와 메타데이터를 해싱하는 데 사용할 해싱 알고리즘입니다.
            옵션에는 "blake2b", "sha256", "sha512"가 포함됩니다.

            !!! version-added "버전 0.3.66에 추가됨"

        key_encoder: 문서를 해싱하는 데 사용할 해싱 알고리즘입니다.
            제공되지 않으면 SHA-1을 사용하는 기본 인코더가 사용됩니다.
            SHA-1은 충돌에 강하지 않으며, 악의적인 공격자가
            동일한 캐시 키로 해시되는 두 개의 다른 텍스트를
            만들 수 있습니다.

            새 애플리케이션은 이러한 위험을 피하기 위해 대체 인코더 중 하나를
            사용하거나 사용자 정의 강력한 키 인코더 함수를 제공해야 합니다.

            키 인코더를 변경할 때 캐시에서 중복 문서를 피하기 위해
            인덱스도 변경해야 합니다.
        upsert_kwargs: VectorStore의 add_documents 메서드 또는
            DocumentIndex의 upsert 메서드에 전달할 추가 키워드 인수입니다.
            예를 들어, 사용자 정의 vector_field를 지정하는 데 사용할 수 있습니다:
            upsert_kwargs={"vector_field": "embedding"}
            !!! version-added "버전 0.3.10에 추가됨"

    Returns:
        추가, 업데이트, 삭제 또는 건너뛴 문서 수에 대한 정보를 포함하는
        인덱싱 결과입니다.

    Raises:
        ValueError: cleanup 모드가 'incremental', 'full' 또는 None 중 하나가 아닌 경우 발생합니다.
        ValueError: cleanup 모드가 incremental이고 source_id_key가 None인 경우 발생합니다.
        ValueError: vectorstore에 필수 메서드인 "delete" 및
            "add_documents"가 없는 경우 발생합니다.
        ValueError: source_id_key가 None이 아니지만 문자열 또는 호출 가능하지 않은 경우 발생합니다.
        TypeError: `vectorstore`가 VectorStore 또는 DocumentIndex가 아닌 경우 발생합니다.
        AssertionError: cleanup 모드가 incremental일 때 `source_id`가 None인 경우 발생합니다.
            (도달할 수 없는 코드여야 합니다).
    """
    # Behavior is deprecated, but we keep it for backwards compatibility.
    # # Warn only once per process.
    if key_encoder == "sha1":
        _warn_about_sha1()

    if cleanup not in {"incremental", "full", "scoped_full", None}:
        msg = (
            f"cleanup should be one of 'incremental', 'full', 'scoped_full' or None. "
            f"Got {cleanup}."
        )
        raise ValueError(msg)

    if (cleanup in {"incremental", "scoped_full"}) and source_id_key is None:
        msg = (
            "Source id key is required when cleanup mode is incremental or scoped_full."
        )
        raise ValueError(msg)

    destination = vector_store  # Renaming internally for clarity

    # If it's a vectorstore, let's check if it has the required methods.
    if isinstance(destination, VectorStore):
        # Check that the Vectorstore has required methods implemented
        methods = ["delete", "add_documents"]

        for method in methods:
            if not hasattr(destination, method):
                msg = (
                    f"Vectorstore {destination} does not have required method {method}"
                )
                raise ValueError(msg)

        if type(destination).delete == VectorStore.delete:
            # Checking if the vectorstore has overridden the default delete method
            # implementation which just raises a NotImplementedError
            msg = "Vectorstore has not implemented the delete method"
            raise ValueError(msg)
    elif isinstance(destination, DocumentIndex):
        pass
    else:
        msg = (
            f"Vectorstore should be either a VectorStore or a DocumentIndex. "
            f"Got {type(destination)}."
        )
        raise TypeError(msg)

    if isinstance(docs_source, BaseLoader):
        try:
            doc_iterator = docs_source.lazy_load()
        except NotImplementedError:
            doc_iterator = iter(docs_source.load())
    else:
        doc_iterator = iter(docs_source)

    source_id_assigner = _get_source_id_assigner(source_id_key)

    # Mark when the update started.
    index_start_dt = record_manager.get_time()
    num_added = 0
    num_skipped = 0
    num_updated = 0
    num_deleted = 0
    scoped_full_cleanup_source_ids: set[str] = set()

    for doc_batch in _batch(batch_size, doc_iterator):
        # Track original batch size before deduplication
        original_batch_size = len(doc_batch)

        hashed_docs = list(
            _deduplicate_in_order(
                [
                    _get_document_with_hash(doc, key_encoder=key_encoder)
                    for doc in doc_batch
                ]
            )
        )
        # Count documents removed by within-batch deduplication
        num_skipped += original_batch_size - len(hashed_docs)

        source_ids: Sequence[str | None] = [
            source_id_assigner(hashed_doc) for hashed_doc in hashed_docs
        ]

        if cleanup in {"incremental", "scoped_full"}:
            # source ids are required.
            for source_id, hashed_doc in zip(source_ids, hashed_docs, strict=False):
                if source_id is None:
                    msg = (
                        f"Source ids are required when cleanup mode is "
                        f"incremental or scoped_full. "
                        f"Document that starts with "
                        f"content: {hashed_doc.page_content[:100]} "
                        f"was not assigned as source id."
                    )
                    raise ValueError(msg)
                if cleanup == "scoped_full":
                    scoped_full_cleanup_source_ids.add(source_id)
            # source ids cannot be None after for loop above.
            source_ids = cast("Sequence[str]", source_ids)

        exists_batch = record_manager.exists(
            cast("Sequence[str]", [doc.id for doc in hashed_docs])
        )

        # Filter out documents that already exist in the record store.
        uids = []
        docs_to_index = []
        uids_to_refresh = []
        seen_docs: set[str] = set()
        for hashed_doc, doc_exists in zip(hashed_docs, exists_batch, strict=False):
            hashed_id = cast("str", hashed_doc.id)
            if doc_exists:
                if force_update:
                    seen_docs.add(hashed_id)
                else:
                    uids_to_refresh.append(hashed_id)
                    continue
            uids.append(hashed_id)
            docs_to_index.append(hashed_doc)

        # Update refresh timestamp
        if uids_to_refresh:
            record_manager.update(uids_to_refresh, time_at_least=index_start_dt)
            num_skipped += len(uids_to_refresh)

        # Be pessimistic and assume that all vector store write will fail.
        # First write to vector store
        if docs_to_index:
            if isinstance(destination, VectorStore):
                destination.add_documents(
                    docs_to_index,
                    ids=uids,
                    batch_size=batch_size,
                    **(upsert_kwargs or {}),
                )
            elif isinstance(destination, DocumentIndex):
                destination.upsert(
                    docs_to_index,
                    **(upsert_kwargs or {}),
                )

            num_added += len(docs_to_index) - len(seen_docs)
            num_updated += len(seen_docs)

        # And only then update the record store.
        # Update ALL records, even if they already exist since we want to refresh
        # their timestamp.
        record_manager.update(
            cast("Sequence[str]", [doc.id for doc in hashed_docs]),
            group_ids=source_ids,
            time_at_least=index_start_dt,
        )

        # If source IDs are provided, we can do the deletion incrementally!
        if cleanup == "incremental":
            # Get the uids of the documents that were not returned by the loader.
            # mypy isn't good enough to determine that source ids cannot be None
            # here due to a check that's happening above, so we check again.
            for source_id in source_ids:
                if source_id is None:
                    msg = (
                        "source_id cannot be None at this point. "
                        "Reached unreachable code."
                    )
                    raise AssertionError(msg)

            source_ids_ = cast("Sequence[str]", source_ids)

            while uids_to_delete := record_manager.list_keys(
                group_ids=source_ids_, before=index_start_dt, limit=cleanup_batch_size
            ):
                # Then delete from vector store.
                _delete(destination, uids_to_delete)
                # First delete from record store.
                record_manager.delete_keys(uids_to_delete)
                num_deleted += len(uids_to_delete)

    if cleanup == "full" or (
        cleanup == "scoped_full" and scoped_full_cleanup_source_ids
    ):
        delete_group_ids: Sequence[str] | None = None
        if cleanup == "scoped_full":
            delete_group_ids = list(scoped_full_cleanup_source_ids)
        while uids_to_delete := record_manager.list_keys(
            group_ids=delete_group_ids, before=index_start_dt, limit=cleanup_batch_size
        ):
            # First delete from record store.
            _delete(destination, uids_to_delete)
            # Then delete from record manager.
            record_manager.delete_keys(uids_to_delete)
            num_deleted += len(uids_to_delete)

    return {
        "num_added": num_added,
        "num_updated": num_updated,
        "num_skipped": num_skipped,
        "num_deleted": num_deleted,
    }


# Define an asynchronous generator function
async def _to_async_iterator(iterator: Iterable[T]) -> AsyncIterator[T]:
    """이터러블을 비동기 이터레이터로 변환합니다."""
    for item in iterator:
        yield item


async def _adelete(
    vector_store: VectorStore | DocumentIndex,
    ids: list[str],
) -> None:
    if isinstance(vector_store, VectorStore):
        delete_ok = await vector_store.adelete(ids)
        if delete_ok is not None and delete_ok is False:
            msg = "The delete operation to VectorStore failed."
            raise IndexingException(msg)
    elif isinstance(vector_store, DocumentIndex):
        delete_response = await vector_store.adelete(ids)
        if "num_failed" in delete_response and delete_response["num_failed"] > 0:
            msg = "The delete operation to DocumentIndex failed."
            raise IndexingException(msg)
    else:
        msg = (
            f"Vectorstore should be either a VectorStore or a DocumentIndex. "
            f"Got {type(vector_store)}."
        )
        raise TypeError(msg)


async def aindex(
    docs_source: BaseLoader | Iterable[Document] | AsyncIterator[Document],
    record_manager: RecordManager,
    vector_store: VectorStore | DocumentIndex,
    *,
    batch_size: int = 100,
    cleanup: Literal["incremental", "full", "scoped_full"] | None = None,
    source_id_key: str | Callable[[Document], str] | None = None,
    cleanup_batch_size: int = 1_000,
    force_update: bool = False,
    key_encoder: Literal["sha1", "sha256", "sha512", "blake2b"]
    | Callable[[Document], str] = "sha1",
    upsert_kwargs: dict[str, Any] | None = None,
) -> IndexingResult:
    """로더에서 벡터 스토어로 데이터를 비동기적으로 인덱싱합니다.

    인덱싱 기능은 관리자를 사용하여 벡터 스토어에 있는 문서를
    추적합니다.

    이를 통해 어떤 문서가 업데이트되었는지, 어떤 문서가 삭제되었는지,
    어떤 문서를 건너뛰어야 하는지 추적할 수 있습니다.

    현재로서는 문서가 해시를 사용하여 인덱싱되며, 사용자는
    문서의 uid를 지정할 수 없습니다.

    !!! warning "0.3.25에서 동작 변경됨"
        `scoped_full` 정리 모드가 추가되었습니다.

    !!! warning

        * full 모드에서는 로더가 데이터셋의 일부가 아닌
          전체 데이터셋을 반환해야 합니다.
          그렇지 않으면 auto_cleanup이 삭제하지 말아야 할 문서를
          제거하게 됩니다.
        * incremental 모드에서는 특정 소스 ID와 연결된 문서가
          여러 배치에 나타나는 경우 인덱싱 API가 일부 중복 작업을 수행합니다.
          이것은 여전히 인덱스의 올바른 최종 상태를 만들지만,
          안타깝게도 100% 효율적이지는 않습니다. 예를 들어, 주어진 문서가
          15개의 청크로 분할되고 배치 크기 5로 인덱싱하면 동일한 소스 ID를 가진
          3개의 배치가 생깁니다. 일반적으로 너무 많은 중복 작업을 피하려면
          가능한 한 큰 배치 크기를 선택하십시오.
        * `scoped_full` 모드는 적절한 배치 크기를 결정하기 어렵거나
          데이터 로더가 전체 데이터셋을 한 번에 반환할 수 없는 경우에 적합합니다.
          이 모드는 메모리에서 소스 ID를 추적하며, 대부분의 사용 사례에는 문제가 없습니다.
          데이터셋이 큰 경우(10M+ 문서), 어쨌든 인덱싱 프로세스를
          병렬화해야 할 것입니다.

    Args:
        docs_source: 인덱싱할 문서의 데이터 로더 또는 이터러블입니다.
        record_manager: 어떤 문서가 업데이트되었는지 추적하기 위한
            타임스탬프 세트입니다.
        vector_store: 문서를 인덱싱할 VectorStore 또는 DocumentIndex입니다.
        batch_size: 인덱싱 시 사용할 배치 크기입니다.
        cleanup: 문서 정리 처리 방법입니다.

            - incremental: 업데이트되지 않았고 인덱싱 중 확인된
              소스 ID와 연결된 모든 문서를 정리합니다.
              정리는 인덱싱 중에 지속적으로 수행되어 사용자가 중복 콘텐츠를
              볼 가능성을 최소화합니다.
            - full: 이번 인덱싱 실행에서 로더가 반환하지 않은 모든 문서를
              삭제합니다.
              정리는 모든 문서가 인덱싱된 후 실행됩니다.
              즉, 사용자가 인덱싱 중에 중복 콘텐츠를 볼 수 있습니다.
            - scoped_full: Full과 유사하지만, 업데이트되지 않았고
              인덱싱 중 확인된 소스 ID와 연결된 모든 문서만 삭제합니다.
            - None: 어떤 문서도 삭제하지 않습니다.
        source_id_key: 문서의 원본 소스를 식별하는 데 도움이 되는
            선택적 키입니다.
        cleanup_batch_size: 문서를 정리할 때 사용할 배치 크기입니다.
        force_update: 레코드 관리자에 있는 경우에도 문서를 강제로 업데이트합니다.
            업데이트된 임베딩으로 재인덱싱하는 경우 유용합니다.
        key_encoder: 문서 콘텐츠와 메타데이터를 해싱하는 데 사용할 해싱 알고리즘입니다.
            옵션에는 "blake2b", "sha256", "sha512"가 포함됩니다.

            !!! version-added "버전 0.3.66에 추가됨"

        key_encoder: 문서를 해싱하는 데 사용할 해싱 알고리즘입니다.
            제공되지 않으면 SHA-1을 사용하는 기본 인코더가 사용됩니다.
            SHA-1은 충돌에 강하지 않으며, 악의적인 공격자가
            동일한 캐시 키로 해시되는 두 개의 다른 텍스트를
            만들 수 있습니다.

            새 애플리케이션은 이러한 위험을 피하기 위해 대체 인코더 중 하나를
            사용하거나 사용자 정의 강력한 키 인코더 함수를 제공해야 합니다.

            키 인코더를 변경할 때 캐시에서 중복 문서를 피하기 위해
            인덱스도 변경해야 합니다.
        upsert_kwargs: VectorStore의 add_documents 메서드 또는
            DocumentIndex의 upsert 메서드에 전달할 추가 키워드 인수입니다.
            예를 들어, 사용자 정의 vector_field를 지정하는 데 사용할 수 있습니다:
            upsert_kwargs={"vector_field": "embedding"}
            !!! version-added "버전 0.3.10에 추가됨"

    Returns:
        추가, 업데이트, 삭제 또는 건너뛴 문서 수에 대한 정보를 포함하는
        인덱싱 결과입니다.

    Raises:
        ValueError: cleanup 모드가 'incremental', 'full' 또는 None 중 하나가 아닌 경우 발생합니다.
        ValueError: cleanup 모드가 incremental이고 source_id_key가 None인 경우 발생합니다.
        ValueError: vectorstore에 필수 메서드인 "adelete" 및
            "aadd_documents"가 없는 경우 발생합니다.
        ValueError: source_id_key가 None이 아니지만 문자열 또는 호출 가능하지 않은 경우 발생합니다.
        TypeError: `vector_store`가 VectorStore 또는 DocumentIndex가 아닌 경우 발생합니다.
        AssertionError: cleanup 모드가 incremental 또는 `scoped_full`일 때
            `source_id_key`가 None인 경우 발생합니다 (도달할 수 없는 코드여야 합니다).
    """
    # Behavior is deprecated, but we keep it for backwards compatibility.
    # # Warn only once per process.
    if key_encoder == "sha1":
        _warn_about_sha1()

    if cleanup not in {"incremental", "full", "scoped_full", None}:
        msg = (
            f"cleanup should be one of 'incremental', 'full', 'scoped_full' or None. "
            f"Got {cleanup}."
        )
        raise ValueError(msg)

    if (cleanup in {"incremental", "scoped_full"}) and source_id_key is None:
        msg = (
            "Source id key is required when cleanup mode is incremental or scoped_full."
        )
        raise ValueError(msg)

    destination = vector_store  # Renaming internally for clarity

    # If it's a vectorstore, let's check if it has the required methods.
    if isinstance(destination, VectorStore):
        # Check that the Vectorstore has required methods implemented
        # Check that the Vectorstore has required methods implemented
        methods = ["adelete", "aadd_documents"]

        for method in methods:
            if not hasattr(destination, method):
                msg = (
                    f"Vectorstore {destination} does not have required method {method}"
                )
                raise ValueError(msg)

        if (
            type(destination).adelete == VectorStore.adelete
            and type(destination).delete == VectorStore.delete
        ):
            # Checking if the vectorstore has overridden the default adelete or delete
            # methods implementation which just raises a NotImplementedError
            msg = "Vectorstore has not implemented the adelete or delete method"
            raise ValueError(msg)
    elif isinstance(destination, DocumentIndex):
        pass
    else:
        msg = (
            f"Vectorstore should be either a VectorStore or a DocumentIndex. "
            f"Got {type(destination)}."
        )
        raise TypeError(msg)
    async_doc_iterator: AsyncIterator[Document]
    if isinstance(docs_source, BaseLoader):
        try:
            async_doc_iterator = docs_source.alazy_load()
        except NotImplementedError:
            # Exception triggered when neither lazy_load nor alazy_load are implemented.
            # * The default implementation of alazy_load uses lazy_load.
            # * The default implementation of lazy_load raises NotImplementedError.
            # In such a case, we use the load method and convert it to an async
            # iterator.
            async_doc_iterator = _to_async_iterator(docs_source.load())
    elif hasattr(docs_source, "__aiter__"):
        async_doc_iterator = docs_source  # type: ignore[assignment]
    else:
        async_doc_iterator = _to_async_iterator(docs_source)

    source_id_assigner = _get_source_id_assigner(source_id_key)

    # Mark when the update started.
    index_start_dt = await record_manager.aget_time()
    num_added = 0
    num_skipped = 0
    num_updated = 0
    num_deleted = 0
    scoped_full_cleanup_source_ids: set[str] = set()

    async for doc_batch in _abatch(batch_size, async_doc_iterator):
        # Track original batch size before deduplication
        original_batch_size = len(doc_batch)

        hashed_docs = list(
            _deduplicate_in_order(
                [
                    _get_document_with_hash(doc, key_encoder=key_encoder)
                    for doc in doc_batch
                ]
            )
        )
        # Count documents removed by within-batch deduplication
        num_skipped += original_batch_size - len(hashed_docs)

        source_ids: Sequence[str | None] = [
            source_id_assigner(doc) for doc in hashed_docs
        ]

        if cleanup in {"incremental", "scoped_full"}:
            # If the cleanup mode is incremental, source ids are required.
            for source_id, hashed_doc in zip(source_ids, hashed_docs, strict=False):
                if source_id is None:
                    msg = (
                        f"Source ids are required when cleanup mode is "
                        f"incremental or scoped_full. "
                        f"Document that starts with "
                        f"content: {hashed_doc.page_content[:100]} "
                        f"was not assigned as source id."
                    )
                    raise ValueError(msg)
                if cleanup == "scoped_full":
                    scoped_full_cleanup_source_ids.add(source_id)
            # source ids cannot be None after for loop above.
            source_ids = cast("Sequence[str]", source_ids)

        exists_batch = await record_manager.aexists(
            cast("Sequence[str]", [doc.id for doc in hashed_docs])
        )

        # Filter out documents that already exist in the record store.
        uids: list[str] = []
        docs_to_index: list[Document] = []
        uids_to_refresh = []
        seen_docs: set[str] = set()
        for hashed_doc, doc_exists in zip(hashed_docs, exists_batch, strict=False):
            hashed_id = cast("str", hashed_doc.id)
            if doc_exists:
                if force_update:
                    seen_docs.add(hashed_id)
                else:
                    uids_to_refresh.append(hashed_id)
                    continue
            uids.append(hashed_id)
            docs_to_index.append(hashed_doc)

        if uids_to_refresh:
            # Must be updated to refresh timestamp.
            await record_manager.aupdate(uids_to_refresh, time_at_least=index_start_dt)
            num_skipped += len(uids_to_refresh)

        # Be pessimistic and assume that all vector store write will fail.
        # First write to vector store
        if docs_to_index:
            if isinstance(destination, VectorStore):
                await destination.aadd_documents(
                    docs_to_index,
                    ids=uids,
                    batch_size=batch_size,
                    **(upsert_kwargs or {}),
                )
            elif isinstance(destination, DocumentIndex):
                await destination.aupsert(
                    docs_to_index,
                    **(upsert_kwargs or {}),
                )
            num_added += len(docs_to_index) - len(seen_docs)
            num_updated += len(seen_docs)

        # And only then update the record store.
        # Update ALL records, even if they already exist since we want to refresh
        # their timestamp.
        await record_manager.aupdate(
            cast("Sequence[str]", [doc.id for doc in hashed_docs]),
            group_ids=source_ids,
            time_at_least=index_start_dt,
        )

        # If source IDs are provided, we can do the deletion incrementally!

        if cleanup == "incremental":
            # Get the uids of the documents that were not returned by the loader.

            # mypy isn't good enough to determine that source ids cannot be None
            # here due to a check that's happening above, so we check again.
            for source_id in source_ids:
                if source_id is None:
                    msg = (
                        "source_id cannot be None at this point. "
                        "Reached unreachable code."
                    )
                    raise AssertionError(msg)

            source_ids_ = cast("Sequence[str]", source_ids)

            while uids_to_delete := await record_manager.alist_keys(
                group_ids=source_ids_, before=index_start_dt, limit=cleanup_batch_size
            ):
                # Then delete from vector store.
                await _adelete(destination, uids_to_delete)
                # First delete from record store.
                await record_manager.adelete_keys(uids_to_delete)
                num_deleted += len(uids_to_delete)

    if cleanup == "full" or (
        cleanup == "scoped_full" and scoped_full_cleanup_source_ids
    ):
        delete_group_ids: Sequence[str] | None = None
        if cleanup == "scoped_full":
            delete_group_ids = list(scoped_full_cleanup_source_ids)
        while uids_to_delete := await record_manager.alist_keys(
            group_ids=delete_group_ids, before=index_start_dt, limit=cleanup_batch_size
        ):
            # First delete from record store.
            await _adelete(destination, uids_to_delete)
            # Then delete from record manager.
            await record_manager.adelete_keys(uids_to_delete)
            num_deleted += len(uids_to_delete)

    return {
        "num_added": num_added,
        "num_updated": num_updated,
        "num_skipped": num_skipped,
        "num_deleted": num_deleted,
    }
