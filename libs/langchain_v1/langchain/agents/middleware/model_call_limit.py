"""에이전트를 위한 호출 추적 미들웨어."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal

from langchain_core.messages import AIMessage
from langgraph.channels.untracked_value import UntrackedValue
from typing_extensions import NotRequired

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    PrivateStateAttr,
    hook_config,
)

if TYPE_CHECKING:
    from langgraph.runtime import Runtime


class ModelCallLimitState(AgentState):
    """ModelCallLimitMiddleware의 상태 스키마.

    모델 호출 추적 필드로 AgentState를 확장합니다.
    """

    thread_model_call_count: NotRequired[Annotated[int, PrivateStateAttr]]
    run_model_call_count: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]


def _build_limit_exceeded_message(
    thread_count: int,
    run_count: int,
    thread_limit: int | None,
    run_limit: int | None,
) -> str:
    """어떤 제한이 초과되었는지 나타내는 메시지를 생성합니다.

    Args:
        thread_count: 현재 스레드 모델 호출 횟수.
        run_count: 현재 실행 모델 호출 횟수.
        thread_limit: 스레드 모델 호출 제한 (설정된 경우).
        run_limit: 실행 모델 호출 제한 (설정된 경우).

    Returns:
        어떤 제한이 초과되었는지 설명하는 포맷된 메시지.
    """
    exceeded_limits = []
    if thread_limit is not None and thread_count >= thread_limit:
        exceeded_limits.append(f"스레드 제한 ({thread_count}/{thread_limit})")
    if run_limit is not None and run_count >= run_limit:
        exceeded_limits.append(f"실행 제한 ({run_count}/{run_limit})")

    return f"모델 호출 제한 초과: {', '.join(exceeded_limits)}"


class ModelCallLimitExceededError(Exception):
    """모델 호출 제한이 초과될 때 발생하는 예외.

    이 예외는 구성된 종료 동작이 'error'이고
    스레드 또는 실행 모델 호출 제한이 초과되었을 때 발생합니다.
    """

    def __init__(
        self,
        thread_count: int,
        run_count: int,
        thread_limit: int | None,
        run_limit: int | None,
    ) -> None:
        """호출 횟수 정보로 예외를 초기화합니다.

        Args:
            thread_count: 현재 스레드 모델 호출 횟수.
            run_count: 현재 실행 모델 호출 횟수.
            thread_limit: 스레드 모델 호출 제한 (설정된 경우).
            run_limit: 실행 모델 호출 제한 (설정된 경우).
        """
        self.thread_count = thread_count
        self.run_count = run_count
        self.thread_limit = thread_limit
        self.run_limit = run_limit

        msg = _build_limit_exceeded_message(thread_count, run_count, thread_limit, run_limit)
        super().__init__(msg)


class ModelCallLimitMiddleware(AgentMiddleware[ModelCallLimitState, Any]):
    """모델 호출 횟수를 추적하고 제한을 적용하는 미들웨어.

    이 미들웨어는 에이전트 실행 중 수행된 모델 호출 횟수를 모니터링하고
    지정된 제한에 도달하면 에이전트를 종료할 수 있습니다. 구성 가능한 종료 동작과 함께
    스레드 수준 및 실행 수준 호출 카운팅을 모두 지원합니다.

    스레드 수준: 미들웨어는 모델 호출 횟수를 추적하고
    에이전트의 여러 실행(호출)에 걸쳐 호출 횟수를 유지합니다.

    실행 수준: 미들웨어는 에이전트의 단일
    실행(호출) 중 수행된 모델 호출 횟수를 추적합니다.

    Example:
        ```python
        from langchain.agents.middleware.call_tracking import ModelCallLimitMiddleware
        from langchain.agents import create_agent

        # 제한이 있는 미들웨어 생성
        call_tracker = ModelCallLimitMiddleware(thread_limit=10, run_limit=5, exit_behavior="end")

        agent = create_agent("openai:gpt-4o", middleware=[call_tracker])

        # 제한이 초과되면 에이전트가 자동으로 종료로 이동합니다
        result = await agent.invoke({"messages": [HumanMessage("Help me with a task")]})
        ```
    """

    state_schema = ModelCallLimitState

    def __init__(
        self,
        *,
        thread_limit: int | None = None,
        run_limit: int | None = None,
        exit_behavior: Literal["end", "error"] = "end",
    ) -> None:
        """호출 추적 미들웨어를 초기화합니다.

        Args:
            thread_limit: 스레드당 허용되는 최대 모델 호출 횟수.
                None은 제한 없음을 의미합니다.
            run_limit: 실행당 허용되는 최대 모델 호출 횟수.
                None은 제한 없음을 의미합니다.
            exit_behavior: 제한이 초과되었을 때 수행할 작업.
                - "end": 에이전트 실행의 끝으로 이동하고
                    제한이 초과되었음을 나타내는 인공 AI 메시지를 주입합니다.
                - "error": `ModelCallLimitExceededError`를 발생시킵니다

        Raises:
            ValueError: 두 제한이 모두 `None`이거나 `exit_behavior`가 유효하지 않은 경우.
        """
        super().__init__()

        if thread_limit is None and run_limit is None:
            msg = "최소 하나의 제한을 지정해야 합니다 (thread_limit 또는 run_limit)"
            raise ValueError(msg)

        if exit_behavior not in ("end", "error"):
            msg = f"잘못된 exit_behavior: {exit_behavior}. 'end' 또는 'error'이어야 합니다"
            raise ValueError(msg)

        self.thread_limit = thread_limit
        self.run_limit = run_limit
        self.exit_behavior = exit_behavior

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: ModelCallLimitState, runtime: Runtime) -> dict[str, Any] | None:  # noqa: ARG002
        """모델 호출 전에 모델 호출 제한을 확인합니다.

        Args:
            state: 호출 횟수를 포함하는 현재 에이전트 상태.
            runtime: langgraph 런타임.

        Returns:
            제한이 초과되고 exit_behavior가 "end"인 경우,
            제한 초과 메시지와 함께 종료로 이동하는 Command를 반환합니다. 그렇지 않으면 None을 반환합니다.

        Raises:
            ModelCallLimitExceededError: 제한이 초과되고 exit_behavior가
                "error"인 경우.
        """
        thread_count = state.get("thread_model_call_count", 0)
        run_count = state.get("run_model_call_count", 0)

        # 다음 호출 후 제한이 초과될지 확인합니다
        thread_limit_exceeded = self.thread_limit is not None and thread_count >= self.thread_limit
        run_limit_exceeded = self.run_limit is not None and run_count >= self.run_limit

        if thread_limit_exceeded or run_limit_exceeded:
            if self.exit_behavior == "error":
                raise ModelCallLimitExceededError(
                    thread_count=thread_count,
                    run_count=run_count,
                    thread_limit=self.thread_limit,
                    run_limit=self.run_limit,
                )
            if self.exit_behavior == "end":
                # 제한이 초과되었음을 나타내는 메시지를 생성합니다
                limit_message = _build_limit_exceeded_message(
                    thread_count, run_count, self.thread_limit, self.run_limit
                )
                limit_ai_message = AIMessage(content=limit_message)

                return {"jump_to": "end", "messages": [limit_ai_message]}

        return None

    def after_model(self, state: ModelCallLimitState, runtime: Runtime) -> dict[str, Any] | None:  # noqa: ARG002
        """모델 호출 후 모델 호출 횟수를 증가시킵니다.

        Args:
            state: 현재 에이전트 상태.
            runtime: langgraph 런타임.

        Returns:
            증가된 호출 횟수를 포함하는 상태 업데이트.
        """
        return {
            "thread_model_call_count": state.get("thread_model_call_count", 0) + 1,
            "run_model_call_count": state.get("run_model_call_count", 0) + 1,
        }
