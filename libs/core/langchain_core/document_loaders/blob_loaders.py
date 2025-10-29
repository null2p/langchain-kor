"""Blob 및 Blob 로더를 위한 스키마.

목표는 콘텐츠 로딩과 콘텐츠 파싱 코드의 분리를 용이하게 하는 것입니다.

또한 콘텐츠 로딩 코드는 기본적으로 지연 로딩 인터페이스를 제공해야 합니다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

# Re-export Blob and PathLike for backwards compatibility
from langchain_core.documents.base import Blob, PathLike

if TYPE_CHECKING:
    from collections.abc import Iterable


class BlobLoader(ABC):
    """Blob 로더 구현을 위한 추상 인터페이스.

    구현자는 특정 기준에 따라 저장 시스템에서 원시 콘텐츠를 로드하고
    Blob 스트림으로 원시 콘텐츠를 지연 방식으로 반환할 수 있어야 합니다.
    """

    @abstractmethod
    def yield_blobs(
        self,
    ) -> Iterable[Blob]:
        """LangChain의 Blob 객체로 표현되는 원시 데이터를 위한 지연 로더.

        Returns:
            Blob에 대한 제너레이터
        """


# Re-export Blob and Pathlike for backwards compatibility
__all__ = ["Blob", "BlobLoader", "PathLike"]
