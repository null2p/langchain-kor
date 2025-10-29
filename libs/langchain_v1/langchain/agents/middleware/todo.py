"""에이전트를 위한 계획 및 작업 관리 미들웨어."""
# ruff: noqa: E501

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command
from typing_extensions import NotRequired, TypedDict

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ModelCallResult,
    ModelRequest,
    ModelResponse,
)
from langchain.tools import InjectedToolCallId


class Todo(TypedDict):
    """콘텐츠와 상태가 있는 단일 할 일 항목."""

    content: str
    """할 일 항목의 콘텐츠/설명."""

    status: Literal["pending", "in_progress", "completed"]
    """할 일 항목의 현재 상태."""


class PlanningState(AgentState):
    """할 일 미들웨어를 위한 상태 스키마."""

    todos: NotRequired[list[Todo]]
    """작업 진행 상황 추적을 위한 할 일 항목 목록."""


WRITE_TODOS_TOOL_DESCRIPTION = """이 도구를 사용하여 현재 작업 세션을 위한 구조화된 작업 목록을 생성하고 관리하세요. 이는 진행 상황을 추적하고, 복잡한 작업을 정리하며, 사용자에게 철저함을 보여주는 데 도움이 됩니다.

정리하는 데 도움이 될 것이라고 생각되는 경우에만 이 도구를 사용하세요. 사용자의 요청이 사소하고 3단계 미만이 소요되는 경우, 이 도구를 사용하지 않고 작업을 직접 수행하는 것이 좋습니다.

## 이 도구를 사용해야 하는 경우
다음 시나리오에서 이 도구를 사용하세요:

1. 복잡한 다단계 작업 - 작업에 3개 이상의 구별되는 단계 또는 작업이 필요한 경우
2. 사소하지 않고 복잡한 작업 - 신중한 계획이나 여러 작업이 필요한 작업
3. 사용자가 명시적으로 할 일 목록 요청 - 사용자가 할 일 목록을 사용하도록 직접 요청한 경우
4. 사용자가 여러 작업 제공 - 사용자가 수행해야 할 작업 목록을 제공한 경우 (번호가 매겨지거나 쉼표로 구분됨)
5. 계획이 처음 몇 단계의 결과를 기반으로 향후 수정 또는 업데이트가 필요할 수 있는 경우

## 이 도구 사용 방법
1. 작업을 시작할 때 - 작업을 시작하기 전에 in_progress로 표시하세요.
2. 작업을 완료한 후 - 완료됨으로 표시하고 구현 중 발견된 새로운 후속 작업을 추가하세요.
3. 더 이상 필요하지 않은 경우 삭제하거나 필요한 새 작업을 추가하는 등 향후 작업을 업데이트할 수도 있습니다. 이전에 완료된 작업은 변경하지 마세요.
4. 한 번에 할 일 목록을 여러 번 업데이트할 수 있습니다. 예를 들어, 작업을 완료할 때 시작해야 하는 다음 작업을 in_progress로 표시할 수 있습니다.

## 이 도구를 사용하지 말아야 하는 경우
다음과 같은 경우 이 도구 사용을 건너뛰는 것이 중요합니다:
1. 단일하고 간단한 작업만 있는 경우
2. 작업이 사소하고 추적해도 이점이 없는 경우
3. 3개 미만의 사소한 단계로 작업을 완료할 수 있는 경우
4. 작업이 순전히 대화적이거나 정보 제공적인 경우

## 작업 상태 및 관리

1. **작업 상태**: 진행 상황을 추적하기 위해 다음 상태를 사용하세요:
   - pending: 아직 시작되지 않은 작업
   - in_progress: 현재 작업 중 (서로 관련이 없고 병렬로 실행할 수 있는 경우 동시에 여러 작업을 in_progress로 가질 수 있습니다)
   - completed: 성공적으로 완료된 작업

2. **작업 관리**:
   - 작업하는 동안 실시간으로 작업 상태를 업데이트하세요
   - 완료 후 즉시 작업을 완료로 표시하세요 (완료를 일괄 처리하지 마세요)
   - 새 작업을 시작하기 전에 현재 작업을 완료하세요
   - 더 이상 관련이 없는 작업은 목록에서 완전히 제거하세요
   - 중요: 이 할 일 목록을 작성할 때 첫 번째 작업(또는 작업들)을 즉시 in_progress로 표시해야 합니다!
   - 중요: 모든 작업이 완료되지 않는 한, 사용자에게 무언가를 작업하고 있음을 보여주기 위해 항상 최소한 하나의 작업은 in_progress 상태여야 합니다.

3. **작업 완료 요구사항**:
   - 완전히 달성한 경우에만 작업을 완료로 표시하세요
   - 오류, 장애물이 발생하거나 완료할 수 없는 경우 작업을 in_progress로 유지하세요
   - 차단된 경우, 해결해야 할 사항을 설명하는 새 작업을 생성하세요
   - 다음과 같은 경우 작업을 완료로 표시하지 마세요:
     - 해결되지 않은 문제나 오류가 있는 경우
     - 작업이 부분적이거나 불완전한 경우
     - 완료를 방해하는 장애물이 발생한 경우
     - 필요한 리소스나 종속성을 찾을 수 없는 경우
     - 품질 기준이 충족되지 않은 경우

4. **작업 세분화**:
   - 구체적이고 실행 가능한 항목을 만드세요
   - 복잡한 작업을 더 작고 관리 가능한 단계로 나누세요
   - 명확하고 설명적인 작업 이름을 사용하세요

작업 관리에 적극적으로 임하면 세심함을 보여주고 모든 요구 사항을 성공적으로 완료할 수 있습니다
기억하세요: 작업을 완료하기 위해 몇 가지 도구 호출만 필요하고 무엇을 해야 하는지 명확한 경우, 이 도구를 전혀 호출하지 않고 작업을 직접 수행하는 것이 좋습니다."""

WRITE_TODOS_SYSTEM_PROMPT = """## `write_todos`

복잡한 목표를 관리하고 계획하는 데 도움이 되는 `write_todos` 도구에 액세스할 수 있습니다.
필요한 각 단계를 추적하고 사용자에게 진행 상황을 알려주기 위해 복잡한 목표에 이 도구를 사용하세요.
이 도구는 복잡한 목표를 계획하고 이러한 더 큰 복잡한 목표를 더 작은 단계로 나누는 데 매우 유용합니다.

단계를 완료하자마자 할 일을 완료로 표시하는 것이 중요합니다. 완료로 표시하기 전에 여러 단계를 일괄 처리하지 마세요.
몇 단계만 필요한 간단한 목표의 경우 이 도구를 사용하지 않고 목표를 직접 완료하는 것이 좋습니다.
할 일 작성에는 시간과 토큰이 소요되므로, 복잡한 다단계 문제를 관리하는 데 도움이 될 때 사용하세요! 하지만 간단한 몇 단계 요청에는 사용하지 마세요.

## 기억해야 할 중요한 할 일 목록 사용 참고사항
- `write_todos` 도구는 병렬로 여러 번 호출되어서는 안 됩니다.
- 진행하면서 할 일 목록을 수정하는 것을 두려워하지 마세요. 새로운 정보는 수행해야 할 새로운 작업이나 관련이 없는 오래된 작업을 드러낼 수 있습니다."""


@tool(description=WRITE_TODOS_TOOL_DESCRIPTION)
def write_todos(todos: list[Todo], tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
    """현재 작업 세션을 위한 구조화된 작업 목록을 생성하고 관리합니다."""
    return Command(
        update={
            "todos": todos,
            "messages": [ToolMessage(f"Updated todo list to {todos}", tool_call_id=tool_call_id)],
        }
    )


class TodoListMiddleware(AgentMiddleware):
    """에이전트에게 할 일 목록 관리 기능을 제공하는 미들웨어.

    이 미들웨어는 에이전트가 복잡한 다단계 작업을 위해 구조화된 작업 목록을 생성하고
    관리할 수 있도록 하는 `write_todos` 도구를 추가합니다. 에이전트가 진행 상황을
    추적하고, 복잡한 작업을 정리하며, 사용자에게 작업 완료 상태에 대한 가시성을
    제공하는 데 도움이 되도록 설계되었습니다.

    미들웨어는 할 일 기능을 효과적으로 사용하는 시기와 방법에 대해 에이전트를
    안내하는 시스템 프롬프트를 자동으로 주입합니다.

    Example:
        ```python
        from langchain.agents.middleware.todo import TodoListMiddleware
        from langchain.agents import create_agent

        agent = create_agent("openai:gpt-4o", middleware=[TodoListMiddleware()])

        # 에이전트는 이제 write_todos 도구와 할 일 상태 추적에 액세스할 수 있습니다
        result = await agent.invoke({"messages": [HumanMessage("코드베이스 리팩터링을 도와주세요")]})

        print(result["todos"])  # 상태 추적이 포함된 할 일 항목 배열
        ```

    Args:
        system_prompt: 할 일 도구 사용에 대해 에이전트를 안내하는 사용자 정의 시스템 프롬프트.
            제공되지 않으면 기본 `WRITE_TODOS_SYSTEM_PROMPT`를 사용합니다.
        tool_description: write_todos 도구에 대한 사용자 정의 설명.
            제공되지 않으면 기본 `WRITE_TODOS_TOOL_DESCRIPTION`을 사용합니다.
    """

    state_schema = PlanningState

    def __init__(
        self,
        *,
        system_prompt: str = WRITE_TODOS_SYSTEM_PROMPT,
        tool_description: str = WRITE_TODOS_TOOL_DESCRIPTION,
    ) -> None:
        """선택적 사용자 정의 프롬프트로 TodoListMiddleware를 초기화합니다.

        Args:
            system_prompt: 할 일 도구 사용에 대해 에이전트를 안내하는 사용자 정의 시스템 프롬프트.
            tool_description: write_todos 도구에 대한 사용자 정의 설명.
        """
        super().__init__()
        self.system_prompt = system_prompt
        self.tool_description = tool_description

        # 사용자 정의 설명으로 write_todos 도구를 동적으로 생성합니다
        @tool(description=self.tool_description)
        def write_todos(
            todos: list[Todo], tool_call_id: Annotated[str, InjectedToolCallId]
        ) -> Command:
            """현재 작업 세션을 위한 구조화된 작업 목록을 생성하고 관리합니다."""
            return Command(
                update={
                    "todos": todos,
                    "messages": [
                        ToolMessage(f"Updated todo list to {todos}", tool_call_id=tool_call_id)
                    ],
                }
            )

        self.tools = [write_todos]

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """할 일 시스템 프롬프트를 포함하도록 시스템 프롬프트를 업데이트합니다."""
        request.system_prompt = (
            request.system_prompt + "\n\n" + self.system_prompt
            if request.system_prompt
            else self.system_prompt
        )
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """할 일 시스템 프롬프트를 포함하도록 시스템 프롬프트를 업데이트합니다 (비동기 버전)."""
        request.system_prompt = (
            request.system_prompt + "\n\n" + self.system_prompt
            if request.system_prompt
            else self.system_prompt
        )
        return await handler(request)
