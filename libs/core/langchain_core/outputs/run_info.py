"""RunInfo 클래스입니다."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel


class RunInfo(BaseModel):
    """Chain 또는 모델의 단일 실행에 대한 메타데이터를 포함하는 클래스입니다.

    이전 버전의 langchain_core와의 하위 호환성을 위해 정의되었습니다.

    이 모델은 향후 폐기될 가능성이 있습니다.

    사용자는 콜백이나 astream_event API에 있는 run_id 정보를 통해 run_id 정보를
    얻을 수 있습니다(사용 사례에 따라 다름).
    """

    run_id: UUID
    """모델 또는 체인 실행에 대한 고유 식별자입니다."""
