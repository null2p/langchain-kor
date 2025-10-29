"""중첩된 모든 실행을 리스트에 수집하는 tracer입니다."""

from typing import Any
from uuid import UUID

from langchain_core.tracers.base import BaseTracer
from langchain_core.tracers.schemas import Run


class RunCollectorCallbackHandler(BaseTracer):
    """중첩된 모든 실행을 리스트에 수집하는 tracer입니다.

    이 tracer는 검사 및 평가 목적으로 유용합니다.
    """

    name: str = "run-collector_callback_handler"

    def __init__(self, example_id: UUID | str | None = None, **kwargs: Any) -> None:
        """RunCollectorCallbackHandler를 초기화합니다.

        Args:
            example_id: 추적 중인 예제의 ID (기본값: None).
                UUID 또는 문자열일 수 있습니다.
            **kwargs: 추가 키워드 인자.
        """
        super().__init__(**kwargs)
        self.example_id = (
            UUID(example_id) if isinstance(example_id, str) else example_id
        )
        self.traced_runs: list[Run] = []

    def _persist_run(self, run: Run) -> None:
        """traced_runs 리스트에 추가하여 실행을 지속합니다.

        Args:
            run: 지속할 실행.
        """
        run_ = run.copy()
        run_.reference_example_id = self.example_id
        self.traced_runs.append(run_)
