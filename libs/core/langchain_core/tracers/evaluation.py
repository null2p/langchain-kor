"""완료된 실행에 대해 평가자를 실행하는 트레이서."""

from __future__ import annotations

import logging
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

import langsmith
from langsmith.evaluation.evaluator import EvaluationResult, EvaluationResults

from langchain_core.tracers import langchain as langchain_tracer
from langchain_core.tracers.base import BaseTracer
from langchain_core.tracers.context import tracing_v2_enabled
from langchain_core.tracers.langchain import _get_executor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.tracers.schemas import Run

logger = logging.getLogger(__name__)

_TRACERS: weakref.WeakSet[EvaluatorCallbackHandler] = weakref.WeakSet()


def wait_for_all_evaluators() -> None:
    """모든 트레이서가 완료될 때까지 기다립니다."""
    for tracer in list(_TRACERS):
        if tracer is not None:
            tracer.wait_for_futures()


class EvaluatorCallbackHandler(BaseTracer):
    """실행이 영속화될 때마다 실행 평가자를 실행하는 트레이서.

    Attributes:
        client : Client
            실행을 평가하는 데 사용되는 LangSmith 클라이언트 인스턴스.
    """

    name: str = "evaluator_callback_handler"
    example_id: UUID | None = None
    """실행과 연결된 예제 ID."""
    client: langsmith.Client
    """실행을 평가하는 데 사용되는 LangSmith 클라이언트 인스턴스."""
    evaluators: Sequence[langsmith.RunEvaluator] = ()
    """실행될 실행 평가자의 시퀀스."""
    executor: ThreadPoolExecutor | None = None
    """평가자를 실행하는 데 사용되는 스레드 풀 실행자."""
    futures: weakref.WeakSet[Future] = weakref.WeakSet()
    """실행 중인 평가자를 나타내는 futures 집합."""
    skip_unfinished: bool = True
    """완료되지 않았거나 오류가 발생한 실행을 건너뛸지 여부."""
    project_name: str | None = None
    """평가 체인 실행을 구성할 LangSmith 프로젝트 이름."""
    logged_eval_results: dict[tuple[str, str], list[EvaluationResult]]
    lock: threading.Lock

    def __init__(
        self,
        evaluators: Sequence[langsmith.RunEvaluator],
        client: langsmith.Client | None = None,
        example_id: UUID | str | None = None,
        skip_unfinished: bool = True,  # noqa: FBT001,FBT002
        project_name: str | None = "evaluators",
        max_concurrency: int | None = None,
        **kwargs: Any,
    ) -> None:
        """EvaluatorCallbackHandler를 생성합니다.

        Args:
            evaluators : Sequence[RunEvaluator]
                모든 최상위 실행에 적용할 실행 평가자.
            client : LangSmith Client, optional
                실행을 평가하는 데 사용할 LangSmith 클라이언트 인스턴스.
                지정되지 않은 경우 새 인스턴스가 생성됩니다.
            example_id : Union[UUID, str], optional
                실행과 연결될 예제 ID.
            skip_unfinished: bool, optional
                완료되지 않은 실행을 건너뛸지 여부.
            project_name : str, optional
                평가 체인 실행을 구성할 LangSmith 프로젝트 이름.
            max_concurrency : int, optional
                실행할 최대 동시 평가자 수.
        """
        super().__init__(**kwargs)
        self.example_id = (
            UUID(example_id) if isinstance(example_id, str) else example_id
        )
        self.client = client or langchain_tracer.get_client()
        self.evaluators = evaluators
        if max_concurrency is None:
            self.executor = _get_executor()
        elif max_concurrency > 0:
            self.executor = ThreadPoolExecutor(max_workers=max_concurrency)
            weakref.finalize(
                self,
                lambda: cast("ThreadPoolExecutor", self.executor).shutdown(wait=True),
            )
        else:
            self.executor = None
        self.futures = weakref.WeakSet()
        self.skip_unfinished = skip_unfinished
        self.project_name = project_name
        self.logged_eval_results = {}
        self.lock = threading.Lock()
        _TRACERS.add(self)

    def _evaluate_in_project(self, run: Run, evaluator: langsmith.RunEvaluator) -> None:
        """프로젝트에서 실행을 평가합니다.

        Args:
            run: 평가할 실행.
            evaluator: 실행을 평가하는 데 사용할 평가자.
        """
        try:
            if self.project_name is None:
                eval_result = self.client.evaluate_run(run, evaluator)
                eval_results = [eval_result]
            with tracing_v2_enabled(
                project_name=self.project_name, tags=["eval"], client=self.client
            ) as cb:
                reference_example = (
                    self.client.read_example(run.reference_example_id)
                    if run.reference_example_id
                    else None
                )
                evaluation_result = evaluator.evaluate_run(
                    # This is subclass, but getting errors for some reason
                    run,  # type: ignore[arg-type]
                    example=reference_example,
                )
                eval_results = self._log_evaluation_feedback(
                    evaluation_result,
                    run,
                    source_run_id=cb.latest_run.id if cb.latest_run else None,
                )
        except Exception:
            logger.exception(
                "Error evaluating run %s with %s",
                run.id,
                evaluator.__class__.__name__,
            )
            raise
        example_id = str(run.reference_example_id)
        with self.lock:
            for res in eval_results:
                run_id = str(getattr(res, "target_run_id", run.id))
                self.logged_eval_results.setdefault((run_id, example_id), []).append(
                    res
                )

    def _select_eval_results(
        self,
        results: EvaluationResult | EvaluationResults,
    ) -> list[EvaluationResult]:
        if isinstance(results, EvaluationResult):
            results_ = [results]
        elif isinstance(results, dict) and "results" in results:
            results_ = results["results"]
        else:
            msg = (
                f"Invalid evaluation result type {type(results)}."
                " Expected EvaluationResult or EvaluationResults."
            )
            raise TypeError(msg)
        return results_

    def _log_evaluation_feedback(
        self,
        evaluator_response: EvaluationResult | EvaluationResults,
        run: Run,
        source_run_id: UUID | None = None,
    ) -> list[EvaluationResult]:
        results = self._select_eval_results(evaluator_response)
        for res in results:
            source_info_: dict[str, Any] = {}
            if res.evaluator_info:
                source_info_ = {**res.evaluator_info, **source_info_}
            run_id_ = getattr(res, "target_run_id", None)
            if run_id_ is None:
                run_id_ = run.id
            self.client.create_feedback(
                run_id_,
                res.key,
                score=res.score,
                value=res.value,
                comment=res.comment,
                correction=res.correction,
                source_info=source_info_,
                source_run_id=res.source_run_id or source_run_id,
                feedback_source_type=langsmith.schemas.FeedbackSourceType.MODEL,
            )
        return results

    def _persist_run(self, run: Run) -> None:
        """실행에 대해 평가자를 실행합니다.

        Args:
            run: 평가할 실행.
        """
        if self.skip_unfinished and not run.outputs:
            logger.debug("Skipping unfinished run %s", run.id)
            return
        run_ = run.copy()
        run_.reference_example_id = self.example_id
        for evaluator in self.evaluators:
            if self.executor is None:
                self._evaluate_in_project(run_, evaluator)
            else:
                self.futures.add(
                    self.executor.submit(self._evaluate_in_project, run_, evaluator)
                )

    def wait_for_futures(self) -> None:
        """모든 futures가 완료될 때까지 기다립니다."""
        wait(self.futures)
