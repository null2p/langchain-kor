"""에이전트를 위한 도구 호출 제한 미들웨어."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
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


class ToolCallLimitState(AgentState):
    """ToolCallLimitMiddleware를 위한 상태 스키마.

    도구 호출 추적 필드로 AgentState를 확장합니다.

    카운트 필드는 도구 이름을 실행 카운트에 매핑하는 딕셔너리입니다.
    이를 통해 여러 미들웨어 인스턴스가 서로 다른 도구를 독립적으로 추적할 수 있습니다.
    특수 키 "__all__"은 모든 도구 호출을 전역적으로 추적하는 데 사용됩니다.
    """

    thread_tool_call_count: NotRequired[Annotated[dict[str, int], PrivateStateAttr]]
    run_tool_call_count: NotRequired[Annotated[dict[str, int], UntrackedValue, PrivateStateAttr]]


def _count_tool_calls_in_messages(messages: list[AnyMessage], tool_name: str | None = None) -> int:
    """메시지 목록에서 도구 호출 수를 카운트합니다.

    Args:
        messages: 도구 호출을 카운트할 메시지 목록.
        tool_name: 지정된 경우, 이 특정 도구에 대한 호출만 카운트합니다.
            `None`인 경우, 모든 도구 호출을 카운트합니다.

    Returns:
        도구 호출의 총 개수 (선택적으로 tool_name으로 필터링됨).
    """
    count = 0
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            if tool_name is None:
                # 모든 도구 호출 카운트
                count += len(message.tool_calls)
            else:
                # 지정된 도구에 대한 호출만 카운트
                count += sum(1 for tc in message.tool_calls if tc["name"] == tool_name)
    return count


def _get_run_messages(messages: list[AnyMessage]) -> list[AnyMessage]:
    """현재 실행에서 메시지를 가져옵니다 (마지막 HumanMessage 이후).

    Args:
        messages: 전체 메시지 목록.

    Returns:
        현재 실행의 메시지 (마지막 HumanMessage 이후).
    """
    # 마지막 HumanMessage 찾기
    last_human_index = -1
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            last_human_index = i
            break

    # HumanMessage를 찾지 못한 경우, 모든 메시지 반환
    if last_human_index == -1:
        return messages

    # 마지막 HumanMessage 이후의 메시지 반환
    return messages[last_human_index + 1 :]


def _build_tool_limit_exceeded_message(
    thread_count: int,
    run_count: int,
    thread_limit: int | None,
    run_limit: int | None,
    tool_name: str | None,
) -> str:
    """어떤 도구 호출 제한이 초과되었는지 나타내는 메시지를 구성합니다.

    Args:
        thread_count: 현재 스레드 도구 호출 카운트.
        run_count: 현재 실행 도구 호출 카운트.
        thread_limit: 스레드 도구 호출 제한 (설정된 경우).
        run_limit: 실행 도구 호출 제한 (설정된 경우).
        tool_name: 제한되는 도구 이름 (특정 도구인 경우), 또는 모든 도구에 대해 None.

    Returns:
        어떤 제한이 초과되었는지 설명하는 포맷된 메시지.
    """
    tool_desc = f"'{tool_name}' 도구 호출" if tool_name else "도구 호출"
    exceeded_limits = []
    if thread_limit is not None and thread_count >= thread_limit:
        exceeded_limits.append(f"스레드 제한 ({thread_count}/{thread_limit})")
    if run_limit is not None and run_count >= run_limit:
        exceeded_limits.append(f"실행 제한 ({run_count}/{run_limit})")

    return f"{tool_desc} 제한 초과: {', '.join(exceeded_limits)}"


class ToolCallLimitExceededError(Exception):
    """도구 호출 제한이 초과되었을 때 발생하는 예외.

    이 예외는 구성된 종료 동작이 'error'이고
    스레드 또는 실행 도구 호출 제한이 초과되었을 때 발생합니다.
    """

    def __init__(
        self,
        thread_count: int,
        run_count: int,
        thread_limit: int | None,
        run_limit: int | None,
        tool_name: str | None = None,
    ) -> None:
        """호출 카운트 정보로 예외를 초기화합니다.

        Args:
            thread_count: 현재 스레드 도구 호출 카운트.
            run_count: 현재 실행 도구 호출 카운트.
            thread_limit: 스레드 도구 호출 제한 (설정된 경우).
            run_limit: 실행 도구 호출 제한 (설정된 경우).
            tool_name: 제한되는 도구 이름 (특정 도구인 경우), 또는 모든 도구에 대해 None.
        """
        self.thread_count = thread_count
        self.run_count = run_count
        self.thread_limit = thread_limit
        self.run_limit = run_limit
        self.tool_name = tool_name

        msg = _build_tool_limit_exceeded_message(
            thread_count, run_count, thread_limit, run_limit, tool_name
        )
        super().__init__(msg)


class ToolCallLimitMiddleware(AgentMiddleware[ToolCallLimitState, Any]):
    """도구 호출 카운트를 추적하고 제한을 적용하는 미들웨어.

    이 미들웨어는 에이전트 실행 중 수행된 도구 호출 수를 모니터링하고
    지정된 제한에 도달하면 에이전트를 종료할 수 있습니다. 구성 가능한 종료 동작과 함께
    스레드 수준 및 실행 수준 호출 카운팅을 모두 지원합니다.

    스레드 수준: 미들웨어는 도구 호출의 총 개수를 추적하고
    에이전트의 여러 실행(호출) 간에 호출 카운트를 유지합니다.

    실행 수준: 미들웨어는 에이전트의 단일 실행(호출) 중에
    수행된 도구 호출 수를 추적합니다.

    Example:
        ```python
        from langchain.agents.middleware.tool_call_limit import ToolCallLimitMiddleware
        from langchain.agents import create_agent

        # 모든 도구 호출을 전역적으로 제한
        global_limiter = ToolCallLimitMiddleware(thread_limit=20, run_limit=10, exit_behavior="end")

        # 특정 도구 제한
        search_limiter = ToolCallLimitMiddleware(
            tool_name="search", thread_limit=5, run_limit=3, exit_behavior="end"
        )

        # 동일한 에이전트에서 둘 다 사용
        agent = create_agent("openai:gpt-4o", middleware=[global_limiter, search_limiter])

        result = await agent.invoke({"messages": [HumanMessage("Help me with a task")]})
        ```
    """

    state_schema = ToolCallLimitState

    def __init__(
        self,
        *,
        tool_name: str | None = None,
        thread_limit: int | None = None,
        run_limit: int | None = None,
        exit_behavior: Literal["end", "error"] = "end",
    ) -> None:
        """도구 호출 제한 미들웨어를 초기화합니다.

        Args:
            tool_name: 제한할 특정 도구의 이름. `None`인 경우, 제한이 모든 도구에 적용됩니다.
                기본값은 `None`입니다.
            thread_limit: 스레드당 허용되는 최대 도구 호출 수.
                None은 제한이 없음을 의미합니다. 기본값은 `None`입니다.
            run_limit: 실행당 허용되는 최대 도구 호출 수.
                None은 제한이 없음을 의미합니다. 기본값은 `None`입니다.
            exit_behavior: 제한이 초과되었을 때 수행할 작업.
                - "end": 에이전트 실행의 끝으로 점프하고
                    제한이 초과되었음을 나타내는 인공 AI 메시지를 삽입합니다.
                - "error": ToolCallLimitExceededError를 발생시킵니다
                기본값은 "end"입니다.

        Raises:
            ValueError: 두 제한이 모두 `None`이거나 `exit_behavior`가 유효하지 않은 경우.
        """
        super().__init__()

        if thread_limit is None and run_limit is None:
            msg = "최소 하나의 제한을 지정해야 합니다 (thread_limit 또는 run_limit)"
            raise ValueError(msg)

        if exit_behavior not in ("end", "error"):
            msg = f"유효하지 않은 exit_behavior: {exit_behavior}. 'end' 또는 'error'여야 합니다"
            raise ValueError(msg)

        self.tool_name = tool_name
        self.thread_limit = thread_limit
        self.run_limit = run_limit
        self.exit_behavior = exit_behavior

    @property
    def name(self) -> str:
        """미들웨어 인스턴스의 이름.

        서로 다른 도구 이름을 가진 이 미들웨어의 여러 인스턴스를 허용하기 위해
        지정된 경우 도구 이름을 포함합니다.
        """
        base_name = self.__class__.__name__
        if self.tool_name:
            return f"{base_name}[{self.tool_name}]"
        return base_name

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: ToolCallLimitState, runtime: Runtime) -> dict[str, Any] | None:  # noqa: ARG002
        """모델 호출을 수행하기 전에 도구 호출 제한을 확인합니다.

        Args:
            state: 도구 호출 카운트를 포함하는 현재 에이전트 상태.
            runtime: langgraph 런타임.

        Returns:
            제한이 초과되고 exit_behavior가 "end"인 경우,
            제한 초과 메시지와 함께 끝으로 점프하는 Command를 반환합니다. 그렇지 않으면 None을 반환합니다.

        Raises:
            ToolCallLimitExceededError: 제한이 초과되고 exit_behavior가 "error"인 경우.
        """
        # 이 미들웨어 인스턴스의 카운트 키 가져오기
        count_key = self.tool_name if self.tool_name else "__all__"

        thread_counts = state.get("thread_tool_call_count", {})
        run_counts = state.get("run_tool_call_count", {})

        thread_count = thread_counts.get(count_key, 0)
        run_count = run_counts.get(count_key, 0)

        # 제한이 초과되었는지 확인
        thread_limit_exceeded = self.thread_limit is not None and thread_count >= self.thread_limit
        run_limit_exceeded = self.run_limit is not None and run_count >= self.run_limit

        if thread_limit_exceeded or run_limit_exceeded:
            if self.exit_behavior == "error":
                raise ToolCallLimitExceededError(
                    thread_count=thread_count,
                    run_count=run_count,
                    thread_limit=self.thread_limit,
                    run_limit=self.run_limit,
                    tool_name=self.tool_name,
                )
            if self.exit_behavior == "end":
                # 제한이 초과되었음을 나타내는 메시지 생성
                limit_message = _build_tool_limit_exceeded_message(
                    thread_count, run_count, self.thread_limit, self.run_limit, self.tool_name
                )
                limit_ai_message = AIMessage(content=limit_message)

                return {"jump_to": "end", "messages": [limit_ai_message]}

        return None

    def after_model(self, state: ToolCallLimitState, runtime: Runtime) -> dict[str, Any] | None:  # noqa: ARG002
        """모델 호출 후 도구 호출 카운트를 증가시킵니다 (도구 호출이 수행된 경우).

        Args:
            state: 현재 에이전트 상태.
            runtime: langgraph 런타임.

        Returns:
            도구 호출이 수행된 경우 증가된 도구 호출 카운트로 상태 업데이트.
        """
        # 도구 호출을 확인하기 위해 마지막 AIMessage 가져오기
        messages = state.get("messages", [])
        if not messages:
            return None

        # 마지막 AIMessage 찾기
        last_ai_message = None
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                last_ai_message = message
                break

        if not last_ai_message or not last_ai_message.tool_calls:
            return None

        # 관련 도구 호출 카운트 (tool_name이 지정된 경우 필터링)
        tool_call_count = 0
        for tool_call in last_ai_message.tool_calls:
            if self.tool_name is None or tool_call["name"] == self.tool_name:
                tool_call_count += 1

        if tool_call_count == 0:
            return None

        # 이 미들웨어 인스턴스의 카운트 키 가져오기
        count_key = self.tool_name if self.tool_name else "__all__"

        # 현재 카운트 가져오기
        thread_counts = state.get("thread_tool_call_count", {}).copy()
        run_counts = state.get("run_tool_call_count", {}).copy()

        # 이 키에 대한 카운트 증가
        thread_counts[count_key] = thread_counts.get(count_key, 0) + tool_call_count
        run_counts[count_key] = run_counts.get(count_key, 0) + tool_call_count

        return {
            "thread_tool_call_count": thread_counts,
            "run_tool_call_count": run_counts,
        }
