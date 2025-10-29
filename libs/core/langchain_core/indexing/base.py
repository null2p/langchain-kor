"""인덱싱을 위한 기본 클래스입니다."""

from __future__ import annotations

import abc
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, TypedDict

from typing_extensions import override

from langchain_core._api import beta
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import run_in_executor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.documents import Document


class RecordManager(ABC):
    """레코드 관리자의 인터페이스를 나타내는 추상 기본 클래스입니다.

    레코드 관리자 추상화는 langchain 인덱싱 API에서 사용됩니다.

    레코드 관리자는 어떤 문서가 벡터 스토어에 기록되었는지와
    언제 기록되었는지를 추적합니다.

    인덱싱 API는 각 문서에 대한 해시를 계산하고 해시를
    작성 시간 및 소스 ID와 함께 레코드 관리자에 저장합니다.

    후속 인덱싱 실행에서 인덱싱 API는 레코드 관리자를 확인하여
    어떤 문서가 이미 인덱싱되었고 어떤 문서가 인덱싱되지 않았는지 확인할 수 있습니다.

    이를 통해 인덱싱 API는 이미 인덱싱된 문서를 재인덱싱하는 것을 피하고
    새 문서만 인덱싱할 수 있습니다.

    이 추상화의 주요 이점은 여러 벡터 스토어에서 작동한다는 것입니다.
    지원되려면 벡터 스토어가 ID로 문서를 추가하고 삭제하는 기능만
    지원하면 됩니다. 레코드 관리자를 사용하면 인덱싱 API가
    오래된 문서를 삭제하고 이미 인덱싱된 문서의 중복 인덱싱을 피할 수 있습니다.

    이 추상화의 주요 제약 사항은 다음과 같습니다:

    1. 어떤 문서가 인덱싱되었고 어떤 문서가 인덱싱되지 않았는지
       결정하기 위해 타임스탬프에 의존합니다. 즉, 타임스탬프가
       단조 증가해야 합니다. 문제를 최소화하려면 타임스탬프는
       서버에서 측정한 타임스탬프여야 합니다.
    2. 레코드 관리자는 현재 벡터 스토어와 별도로 구현되어 있으므로
       전체 시스템이 분산되고 일관성 문제가 발생할 수 있습니다.
       예를 들어, 레코드 관리자에 쓰기는 성공하지만 해당 벡터 스토어에
       쓰기는 실패할 수 있습니다.
    """

    def __init__(
        self,
        namespace: str,
    ) -> None:
        """레코드 관리자를 초기화합니다.

        Args:
            namespace: 레코드 관리자의 네임스페이스입니다.
        """
        self.namespace = namespace

    @abstractmethod
    def create_schema(self) -> None:
        """레코드 관리자를 위한 데이터베이스 스키마를 생성합니다."""

    @abstractmethod
    async def acreate_schema(self) -> None:
        """레코드 관리자를 위한 데이터베이스 스키마를 비동기적으로 생성합니다."""

    @abstractmethod
    def get_time(self) -> float:
        """현재 서버 시간을 고해상도 타임스탬프로 가져옵니다!

        단조 시계를 보장하기 위해 서버에서 이 값을 가져오는 것이 중요합니다.
        그렇지 않으면 오래된 문서를 정리할 때 데이터 손실이 발생할 수 있습니다!

        Returns:
            float 타임스탬프로 표현된 현재 서버 시간입니다.
        """

    @abstractmethod
    async def aget_time(self) -> float:
        """현재 서버 시간을 고해상도 타임스탬프로 비동기적으로 가져옵니다.

        단조 시계를 보장하기 위해 서버에서 이 값을 가져오는 것이 중요합니다.
        그렇지 않으면 오래된 문서를 정리할 때 데이터 손실이 발생할 수 있습니다!

        Returns:
            float 타임스탬프로 표현된 현재 서버 시간입니다.
        """

    @abstractmethod
    def update(
        self,
        keys: Sequence[str],
        *,
        group_ids: Sequence[str | None] | None = None,
        time_at_least: float | None = None,
    ) -> None:
        """데이터베이스에 레코드를 업서트합니다.

        Args:
            keys: 업서트할 레코드 키 목록입니다.
            group_ids: 키에 해당하는 그룹 ID 목록입니다.
            time_at_least: 선택적 타임스탬프입니다. 구현은 이를 사용하여
                데이터를 저장하는 시스템의 타임스탬프가 적어도 이 시간인지
                선택적으로 확인할 수 있습니다.

                예를 들어, postgres 데이터베이스의 시간이 주어진 타임스탬프보다
                같거나 큰지 확인하고, 그렇지 않으면 오류를 발생시키는 데
                사용합니다.

                이는 시간이 단조 증가하지 않을 수 있으므로 시간 드리프트 문제를
                방지하는 데 도움이 됩니다!

        Raises:
            ValueError: keys의 길이가 group_ids의 길이와 일치하지 않는 경우 발생합니다.
        """

    @abstractmethod
    async def aupdate(
        self,
        keys: Sequence[str],
        *,
        group_ids: Sequence[str | None] | None = None,
        time_at_least: float | None = None,
    ) -> None:
        """데이터베이스에 레코드를 비동기적으로 업서트합니다.

        Args:
            keys: 업서트할 레코드 키 목록입니다.
            group_ids: 키에 해당하는 그룹 ID 목록입니다.
            time_at_least: 선택적 타임스탬프입니다. 구현은 이를 사용하여
                데이터를 저장하는 시스템의 타임스탬프가 적어도 이 시간인지
                선택적으로 확인할 수 있습니다.

                예를 들어, postgres 데이터베이스의 시간이 주어진 타임스탬프보다
                같거나 큰지 확인하고, 그렇지 않으면 오류를 발생시키는 데
                사용합니다.

                이는 시간이 단조 증가하지 않을 수 있으므로 시간 드리프트 문제를
                방지하는 데 도움이 됩니다!

        Raises:
            ValueError: keys의 길이가 group_ids의 길이와 일치하지 않는 경우 발생합니다.
        """

    @abstractmethod
    def exists(self, keys: Sequence[str]) -> list[bool]:
        """제공된 키가 데이터베이스에 존재하는지 확인합니다.

        Args:
            keys: 확인할 키 목록입니다.

        Returns:
            각 키의 존재 여부를 나타내는 불린 값 목록입니다.
        """

    @abstractmethod
    async def aexists(self, keys: Sequence[str]) -> list[bool]:
        """제공된 키가 데이터베이스에 존재하는지 비동기적으로 확인합니다.

        Args:
            keys: 확인할 키 목록입니다.

        Returns:
            각 키의 존재 여부를 나타내는 불린 값 목록입니다.
        """

    @abstractmethod
    def list_keys(
        self,
        *,
        before: float | None = None,
        after: float | None = None,
        group_ids: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[str]:
        """제공된 필터를 기반으로 데이터베이스의 레코드를 나열합니다.

        Args:
            before: 이 시간 이전에 업데이트된 레코드를 나열하는 필터입니다.
            after: 이 시간 이후에 업데이트된 레코드를 나열하는 필터입니다.
            group_ids: 특정 그룹 ID를 가진 레코드를 나열하는 필터입니다.
            limit: 반환할 레코드 수에 대한 선택적 제한입니다.

        Returns:
            일치하는 레코드의 키 목록입니다.
        """

    @abstractmethod
    async def alist_keys(
        self,
        *,
        before: float | None = None,
        after: float | None = None,
        group_ids: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[str]:
        """제공된 필터를 기반으로 데이터베이스의 레코드를 비동기적으로 나열합니다.

        Args:
            before: 이 시간 이전에 업데이트된 레코드를 나열하는 필터입니다.
            after: 이 시간 이후에 업데이트된 레코드를 나열하는 필터입니다.
            group_ids: 특정 그룹 ID를 가진 레코드를 나열하는 필터입니다.
            limit: 반환할 레코드 수에 대한 선택적 제한입니다.

        Returns:
            일치하는 레코드의 키 목록입니다.
        """

    @abstractmethod
    def delete_keys(self, keys: Sequence[str]) -> None:
        """데이터베이스에서 지정된 레코드를 삭제합니다.

        Args:
            keys: 삭제할 키 목록입니다.
        """

    @abstractmethod
    async def adelete_keys(self, keys: Sequence[str]) -> None:
        """데이터베이스에서 지정된 레코드를 비동기적으로 삭제합니다.

        Args:
            keys: 삭제할 키 목록입니다.
        """


class _Record(TypedDict):
    group_id: str | None
    updated_at: float


class InMemoryRecordManager(RecordManager):
    """테스트 목적의 인메모리 레코드 관리자입니다."""

    def __init__(self, namespace: str) -> None:
        """인메모리 레코드 관리자를 초기화합니다.

        Args:
            namespace: 레코드 관리자의 네임스페이스입니다.
        """
        super().__init__(namespace)
        # Each key points to a dictionary
        # of {'group_id': group_id, 'updated_at': timestamp}
        self.records: dict[str, _Record] = {}
        self.namespace = namespace

    def create_schema(self) -> None:
        """인메모리 스키마 생성은 단순히 구조가 초기화되었는지 확인하는 것입니다."""

    async def acreate_schema(self) -> None:
        """인메모리 스키마 생성은 단순히 구조가 초기화되었는지 확인하는 것입니다."""

    @override
    def get_time(self) -> float:
        return time.time()

    @override
    async def aget_time(self) -> float:
        return self.get_time()

    def update(
        self,
        keys: Sequence[str],
        *,
        group_ids: Sequence[str | None] | None = None,
        time_at_least: float | None = None,
    ) -> None:
        """데이터베이스에 레코드를 업서트합니다.

        Args:
            keys: 업서트할 레코드 키 목록입니다.
            group_ids: 키에 해당하는 그룹 ID 목록입니다.

            time_at_least: 선택적 타임스탬프입니다. 구현은 이를 사용하여
                저장하는 시스템의 타임스탬프가 적어도 이 시간인지
                선택적으로 확인할 수 있습니다.
                예를 들어, postgres 데이터베이스의 시간이 주어진 타임스탬프보다
                같거나 큰지 확인하고, 그렇지 않으면 오류를 발생시키는 데
                사용합니다.
                이는 시간이 단조 증가하지 않을 수 있으므로 시간 드리프트 문제를
                방지하는 데 도움이 됩니다!

        Raises:
            ValueError: keys의 길이가 group ids의 길이와 일치하지 않는 경우 발생합니다.
            ValueError: time_at_least가 미래인 경우 발생합니다.
        """
        if group_ids and len(keys) != len(group_ids):
            msg = "Length of keys must match length of group_ids"
            raise ValueError(msg)
        for index, key in enumerate(keys):
            group_id = group_ids[index] if group_ids else None
            if time_at_least and time_at_least > self.get_time():
                msg = "time_at_least must be in the past"
                raise ValueError(msg)
            self.records[key] = {"group_id": group_id, "updated_at": self.get_time()}

    async def aupdate(
        self,
        keys: Sequence[str],
        *,
        group_ids: Sequence[str | None] | None = None,
        time_at_least: float | None = None,
    ) -> None:
        """데이터베이스에 레코드를 비동기적으로 업서트합니다.

        Args:
            keys: 업서트할 레코드 키 목록입니다.
            group_ids: 키에 해당하는 그룹 ID 목록입니다.

            time_at_least: 선택적 타임스탬프입니다. 구현은 이를 사용하여
                저장하는 시스템의 타임스탬프가 적어도 이 시간인지
                선택적으로 확인할 수 있습니다.
                예를 들어, postgres 데이터베이스의 시간이 주어진 타임스탬프보다
                같거나 큰지 확인하고, 그렇지 않으면 오류를 발생시키는 데
                사용합니다.
                이는 시간이 단조 증가하지 않을 수 있으므로 시간 드리프트 문제를
                방지하는 데 도움이 됩니다!
        """
        self.update(keys, group_ids=group_ids, time_at_least=time_at_least)

    def exists(self, keys: Sequence[str]) -> list[bool]:
        """제공된 키가 데이터베이스에 존재하는지 확인합니다.

        Args:
            keys: 확인할 키 목록입니다.

        Returns:
            각 키의 존재 여부를 나타내는 불린 값 목록입니다.
        """
        return [key in self.records for key in keys]

    async def aexists(self, keys: Sequence[str]) -> list[bool]:
        """제공된 키가 데이터베이스에 존재하는지 비동기적으로 확인합니다.

        Args:
            keys: 확인할 키 목록입니다.

        Returns:
            각 키의 존재 여부를 나타내는 불린 값 목록입니다.
        """
        return self.exists(keys)

    def list_keys(
        self,
        *,
        before: float | None = None,
        after: float | None = None,
        group_ids: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[str]:
        """제공된 필터를 기반으로 데이터베이스의 레코드를 나열합니다.

        Args:
            before: 이 시간 이전에 업데이트된 레코드를 나열하는 필터입니다.

            after: 이 시간 이후에 업데이트된 레코드를 나열하는 필터입니다.

            group_ids: 특정 그룹 ID를 가진 레코드를 나열하는 필터입니다.

            limit: 반환할 레코드 수에 대한 선택적 제한입니다.


        Returns:
            일치하는 레코드의 키 목록입니다.
        """
        result = []
        for key, data in self.records.items():
            if before and data["updated_at"] >= before:
                continue
            if after and data["updated_at"] <= after:
                continue
            if group_ids and data["group_id"] not in group_ids:
                continue
            result.append(key)
        if limit:
            return result[:limit]
        return result

    async def alist_keys(
        self,
        *,
        before: float | None = None,
        after: float | None = None,
        group_ids: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[str]:
        """제공된 필터를 기반으로 데이터베이스의 레코드를 비동기적으로 나열합니다.

        Args:
            before: 이 시간 이전에 업데이트된 레코드를 나열하는 필터입니다.

            after: 이 시간 이후에 업데이트된 레코드를 나열하는 필터입니다.

            group_ids: 특정 그룹 ID를 가진 레코드를 나열하는 필터입니다.

            limit: 반환할 레코드 수에 대한 선택적 제한입니다.


        Returns:
            일치하는 레코드의 키 목록입니다.
        """
        return self.list_keys(
            before=before, after=after, group_ids=group_ids, limit=limit
        )

    def delete_keys(self, keys: Sequence[str]) -> None:
        """데이터베이스에서 지정된 레코드를 삭제합니다.

        Args:
            keys: 삭제할 키 목록입니다.
        """
        for key in keys:
            if key in self.records:
                del self.records[key]

    async def adelete_keys(self, keys: Sequence[str]) -> None:
        """데이터베이스에서 지정된 레코드를 비동기적으로 삭제합니다.

        Args:
            keys: 삭제할 키 목록입니다.
        """
        self.delete_keys(keys)


class UpsertResponse(TypedDict):
    """업서트 작업에 대한 일반 응답입니다.

    업서트 응답은 ID로 업서트할 수 있는 콘텐츠에 대한 업서트
    작업을 구현하는 추상화에서 사용됩니다.

    ID가 있는 입력을 받아들이고 내부적으로 ID를 생성하는
    업서트 API는 성공한 ID와 실패한 ID를 포함하는 응답을 반환합니다.

    실패가 없으면 failed 목록은 비어 있으며, succeeded 목록의 ID 순서는
    입력 문서의 순서와 일치합니다.

    실패가 있으면 응답이 명확하지 않게 되며, API 사용자는
    생성된 ID가 어떤 입력 문서에 해당하는지 확인할 수 없습니다.

    이 문제를 피하기 위해 사용자가 인덱싱되는 항목에 ID를
    명시적으로 첨부하는 것이 권장됩니다.
    """

    succeeded: list[str]
    """성공적으로 인덱싱된 ID입니다."""
    failed: list[str]
    """인덱싱에 실패한 ID입니다."""


class DeleteResponse(TypedDict, total=False):
    """삭제 작업에 대한 일반 응답입니다.

    이 응답의 필드는 선택 사항이며 벡터 스토어가
    이를 반환하는지 여부는 구현에 달려 있습니다.
    """

    num_deleted: int
    """성공적으로 삭제된 항목의 수입니다.

    반환되는 경우, 이것은 *실제* 삭제만 포함해야 합니다.

    ID가 애초에 존재하지 않았다면
    이 개수에 포함되어서는 안 됩니다.
    """

    succeeded: Sequence[str]
    """성공적으로 삭제된 ID입니다.

    반환되는 경우, 이것은 *실제* 삭제만 포함해야 합니다.

    ID가 애초에 존재하지 않았다면
    이 목록에 포함되어서는 안 됩니다.
    """

    failed: Sequence[str]
    """삭제에 실패한 ID입니다.

    !!! warning
        존재하지 않는 ID를 삭제하는 것은 실패로 간주되지 **않습니다**.
    """

    num_failed: int
    """삭제에 실패한 항목의 수입니다."""


@beta(message="0.2.29에 추가되었습니다. 추상화는 변경될 수 있습니다.")
class DocumentIndex(BaseRetriever):
    """인덱싱 작업을 지원하는 문서 검색기입니다.

    이 인덱싱 인터페이스는 ID와 메타데이터가 연결된 문서를 저장하고
    쿼리하기 위한 일반 추상화로 설계되었습니다.

    인터페이스는 인덱싱 시스템의 기본 구현에 관계없이 작동하도록
    설계되었습니다.

    인터페이스는 다음 작업을 지원하도록 설계되었습니다:

    1. 인덱스에 문서 저장하기.
    2. ID로 문서 가져오기.
    3. 쿼리를 사용하여 문서 검색하기.
    """

    @abc.abstractmethod
    def upsert(self, items: Sequence[Document], /, **kwargs: Any) -> UpsertResponse:
        """인덱스에 문서를 업서트합니다.

        업서트 기능은 제공된 경우 콘텐츠 객체의 ID 필드를 활용해야 합니다.
        ID가 제공되지 않으면 업서트 메서드는 콘텐츠에 대한 ID를
        자유롭게 생성할 수 있습니다.

        ID가 지정되고 콘텐츠가 벡터 스토어에 이미 존재하는 경우,
        업서트 메서드는 새 데이터로 콘텐츠를 업데이트해야 합니다. 콘텐츠가
        존재하지 않으면 업서트 메서드는 항목을 `VectorStore`에 추가해야 합니다.

        Args:
            items: `VectorStore`에 추가할 문서 시퀀스입니다.
            **kwargs: 추가 키워드 인수입니다.

        Returns:
            벡터 스토어에 성공적으로 추가되거나 업데이트된 ID 목록과
            추가되거나 업데이트에 실패한 ID 목록을 포함하는 응답 객체입니다.
        """

    async def aupsert(
        self, items: Sequence[Document], /, **kwargs: Any
    ) -> UpsertResponse:
        """벡터 스토어에 문서를 추가하거나 업데이트합니다. upsert의 비동기 버전입니다.

        업서트 기능은 제공된 경우 항목의 ID 필드를 활용해야 합니다.
        ID가 제공되지 않으면 업서트 메서드는 항목에 대한 ID를
        자유롭게 생성할 수 있습니다.

        ID가 지정되고 항목이 벡터 스토어에 이미 존재하는 경우,
        업서트 메서드는 새 데이터로 항목을 업데이트해야 합니다. 항목이
        존재하지 않으면 업서트 메서드는 항목을 `VectorStore`에 추가해야 합니다.

        Args:
            items: `VectorStore`에 추가할 문서 시퀀스입니다.
            **kwargs: 추가 키워드 인수입니다.

        Returns:
            벡터 스토어에 성공적으로 추가되거나 업데이트된 ID 목록과
            추가되거나 업데이트에 실패한 ID 목록을 포함하는 응답 객체입니다.
        """
        return await run_in_executor(
            None,
            self.upsert,
            items,
            **kwargs,
        )

    @abc.abstractmethod
    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> DeleteResponse:
        """ID 또는 다른 기준으로 삭제합니다.

        입력 매개변수 없이 delete를 호출하면 ValueError를 발생시켜야 합니다!

        Args:
            ids: 삭제할 ID 목록입니다.
            **kwargs: 추가 키워드 인수입니다. 이는 구현에 달려 있습니다.
                예를 들어, 전체 인덱스를 삭제하는 옵션을 포함하거나
                비차단 삭제를 발행할 수 있습니다.

        Returns:
            성공적으로 삭제된 ID 목록과 삭제에 실패한 ID 목록을 포함하는
            응답 객체입니다.
        """

    async def adelete(
        self, ids: list[str] | None = None, **kwargs: Any
    ) -> DeleteResponse:
        """ID 또는 다른 기준으로 삭제합니다. 비동기 변형입니다.

        입력 매개변수 없이 adelete를 호출하면 ValueError를 발생시켜야 합니다!

        Args:
            ids: 삭제할 ID 목록입니다.
            **kwargs: 추가 키워드 인수입니다. 이는 구현에 달려 있습니다.
                예를 들어, 전체 인덱스를 삭제하는 옵션을 포함할 수 있습니다.

        Returns:
            성공적으로 삭제된 ID 목록과 삭제에 실패한 ID 목록을 포함하는
            응답 객체입니다.
        """
        return await run_in_executor(
            None,
            self.delete,
            ids,
            **kwargs,
        )

    @abc.abstractmethod
    def get(
        self,
        ids: Sequence[str],
        /,
        **kwargs: Any,
    ) -> list[Document]:
        """ID로 문서를 가져옵니다.

        일부 ID를 찾을 수 없거나 중복된 ID가 있는 경우
        요청된 것보다 적은 문서가 반환될 수 있습니다.

        사용자는 반환된 문서의 순서가 입력 ID의 순서와 일치한다고
        가정해서는 안 됩니다. 대신 사용자는 반환된 문서의 ID 필드에
        의존해야 합니다.

        이 메서드는 일부 ID에 대해 문서를 찾을 수 없는 경우
        예외를 발생시키지 **않아야** 합니다.

        Args:
            ids: 가져올 ID 목록입니다.
            **kwargs: 추가 키워드 인수입니다. 이는 구현에 달려 있습니다.

        Returns:
            찾은 문서 목록입니다.
        """

    async def aget(
        self,
        ids: Sequence[str],
        /,
        **kwargs: Any,
    ) -> list[Document]:
        """ID로 문서를 가져옵니다.

        일부 ID를 찾을 수 없거나 중복된 ID가 있는 경우
        요청된 것보다 적은 문서가 반환될 수 있습니다.

        사용자는 반환된 문서의 순서가 입력 ID의 순서와 일치한다고
        가정해서는 안 됩니다. 대신 사용자는 반환된 문서의 ID 필드에
        의존해야 합니다.

        이 메서드는 일부 ID에 대해 문서를 찾을 수 없는 경우
        예외를 발생시키지 **않아야** 합니다.

        Args:
            ids: 가져올 ID 목록입니다.
            **kwargs: 추가 키워드 인수입니다. 이는 구현에 달려 있습니다.

        Returns:
            찾은 문서 목록입니다.
        """
        return await run_in_executor(
            None,
            self.get,
            ids,
            **kwargs,
        )
