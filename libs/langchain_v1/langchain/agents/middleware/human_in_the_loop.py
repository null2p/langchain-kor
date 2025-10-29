"""인간 개입 루프 미들웨어."""

from typing import Any, Literal, Protocol

from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from typing_extensions import NotRequired, TypedDict

from langchain.agents.middleware.types import AgentMiddleware, AgentState


class Action(TypedDict):
    """이름과 인자를 가진 액션을 나타냅니다."""

    name: str
    """요청되는 액션의 유형 또는 이름 (예: "add_numbers")."""

    args: dict[str, Any]
    """액션에 필요한 인자의 키-값 쌍 (예: {"a": 1, "b": 2})."""


class ActionRequest(TypedDict):
    """이름, 인자 및 설명을 가진 액션 요청을 나타냅니다."""

    name: str
    """요청되는 액션의 이름."""

    args: dict[str, Any]
    """액션에 필요한 인자의 키-값 쌍 (예: {"a": 1, "b": 2})."""

    description: NotRequired[str]
    """검토할 액션의 설명."""


DecisionType = Literal["approve", "edit", "reject"]


class ReviewConfig(TypedDict):
    """HITL 요청을 검토하기 위한 정책."""

    action_name: str
    """이 검토 구성과 연관된 액션의 이름."""

    allowed_decisions: list[DecisionType]
    """이 요청에 허용되는 결정들."""

    args_schema: NotRequired[dict[str, Any]]
    """편집이 허용되는 경우 액션과 연관된 인자에 대한 JSON 스키마."""


class HITLRequest(TypedDict):
    """모델이 요청한 일련의 액션에 대한 인간 피드백 요청."""

    action_requests: list[ActionRequest]
    """인간 검토를 위한 에이전트 액션 목록."""

    review_configs: list[ReviewConfig]
    """가능한 모든 액션에 대한 검토 구성."""


class ApproveDecision(TypedDict):
    """인간이 액션을 승인할 때의 응답."""

    type: Literal["approve"]
    """인간이 액션을 승인할 때의 응답 유형."""


class EditDecision(TypedDict):
    """인간이 액션을 편집할 때의 응답."""

    type: Literal["edit"]
    """인간이 액션을 편집할 때의 응답 유형."""

    edited_action: Action
    """에이전트가 수행할 편집된 액션.

    예: 도구 호출의 경우, 인간 검토자가 도구 이름과 인자를 편집할 수 있습니다.
    """


class RejectDecision(TypedDict):
    """인간이 액션을 거부할 때의 응답."""

    type: Literal["reject"]
    """인간이 액션을 거부할 때의 응답 유형."""

    message: NotRequired[str]
    """액션이 거부된 이유를 설명하는 모델에 전송되는 메시지."""


Decision = ApproveDecision | EditDecision | RejectDecision


class HITLResponse(TypedDict):
    """HITLRequest에 대한 응답 페이로드."""

    decisions: list[Decision]
    """인간이 내린 결정들."""


class _DescriptionFactory(Protocol):
    """도구 호출에 대한 설명을 생성하는 호출 가능 객체."""

    def __call__(self, tool_call: ToolCall, state: AgentState, runtime: Runtime) -> str:
        """도구 호출에 대한 설명을 생성합니다."""
        ...


class InterruptOnConfig(TypedDict):
    """인간 개입 루프가 필요한 액션에 대한 구성.

    `HumanInTheLoopMiddleware.__init__` 메서드에서 사용되는 구성 형식입니다.
    """

    allowed_decisions: list[DecisionType]
    """이 액션에 허용되는 결정들."""

    description: NotRequired[str | _DescriptionFactory]
    """인간 입력 요청에 첨부되는 설명.

    다음 중 하나일 수 있습니다:

    - 승인 요청을 설명하는 정적 문자열
    - 에이전트 상태, 런타임 및 도구 호출 정보를 기반으로 설명을 동적으로 생성하는 호출 가능 객체

    예시:
        ```python
        # 정적 문자열 설명
        config = ToolConfig(
            allowed_decisions=["approve", "reject"],
            description="이 도구 실행을 검토해주세요"
        )

        # 동적 호출 가능 설명
        def format_tool_description(
            tool_call: ToolCall,
            state: AgentState,
            runtime: Runtime
        ) -> str:
            import json
            return (
                f"도구: {tool_call['name']}\\n"
                f"인자:\\n{json.dumps(tool_call['args'], indent=2)}"
            )

        config = InterruptOnConfig(
            allowed_decisions=["approve", "edit", "reject"],
            description=format_tool_description
        )
        ```
    """
    args_schema: NotRequired[dict[str, Any]]
    """편집이 허용되는 경우 액션과 연관된 인자에 대한 JSON 스키마."""


class HumanInTheLoopMiddleware(AgentMiddleware):
    """인간 개입 루프 미들웨어."""

    def __init__(
        self,
        interrupt_on: dict[str, bool | InterruptOnConfig],
        *,
        description_prefix: str = "Tool execution requires approval",
    ) -> None:
        """인간 개입 루프 미들웨어를 초기화합니다.

        Args:
            interrupt_on: 도구 이름과 허용된 액션의 매핑.
                도구에 항목이 없으면 기본적으로 자동 승인됩니다.

                * `True`는 모든 결정이 허용됨을 나타냅니다: 승인, 편집, 거부.
                * `False`는 도구가 자동 승인됨을 나타냅니다.
                * `InterruptOnConfig`는 이 도구에 허용되는 특정 결정을 나타냅니다.
                    InterruptOnConfig는 중단 설명의 사용자 지정 형식을 위해
                    `description` 필드 (`str` 또는 `Callable`)를 포함할 수 있습니다.
            description_prefix: 액션 요청을 구성할 때 사용할 접두사.
                이는 도구 호출 및 요청되는 액션에 대한 컨텍스트를 제공하는 데
                사용됩니다. 도구가 `InterruptOnConfig`에 `description`을 가지고 있으면
                사용되지 않습니다.
        """
        super().__init__()
        resolved_configs: dict[str, InterruptOnConfig] = {}
        for tool_name, tool_config in interrupt_on.items():
            if isinstance(tool_config, bool):
                if tool_config is True:
                    resolved_configs[tool_name] = InterruptOnConfig(
                        allowed_decisions=["approve", "edit", "reject"]
                    )
            elif tool_config.get("allowed_decisions"):
                resolved_configs[tool_name] = tool_config
        self.interrupt_on = resolved_configs
        self.description_prefix = description_prefix

    def _create_action_and_config(
        self,
        tool_call: ToolCall,
        config: InterruptOnConfig,
        state: AgentState,
        runtime: Runtime,
    ) -> tuple[ActionRequest, ReviewConfig]:
        """도구 호출에 대한 ActionRequest와 ReviewConfig를 생성합니다."""
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        # description 필드(str 또는 callable)를 사용하여 설명 생성
        description_value = config.get("description")
        if callable(description_value):
            description = description_value(tool_call, state, runtime)
        elif description_value is not None:
            description = description_value
        else:
            description = f"{self.description_prefix}\n\n도구: {tool_name}\n인자: {tool_args}"

        # 설명과 함께 ActionRequest 생성
        action_request = ActionRequest(
            name=tool_name,
            args=tool_args,
            description=description,
        )

        # ReviewConfig 생성
        # 최종적으로 도구 정보를 가져와서 args_schema를 채울 수 있음
        review_config = ReviewConfig(
            action_name=tool_name,
            allowed_decisions=config["allowed_decisions"],
        )

        return action_request, review_config

    def _process_decision(
        self,
        decision: Decision,
        tool_call: ToolCall,
        config: InterruptOnConfig,
    ) -> tuple[ToolCall | None, ToolMessage | None]:
        """단일 결정을 처리하고 수정된 도구 호출과 선택적 도구 메시지를 반환합니다."""
        allowed_decisions = config["allowed_decisions"]

        if decision["type"] == "approve" and "approve" in allowed_decisions:
            return tool_call, None
        if decision["type"] == "edit" and "edit" in allowed_decisions:
            edited_action = decision["edited_action"]
            return (
                ToolCall(
                    type="tool_call",
                    name=edited_action["name"],
                    args=edited_action["args"],
                    id=tool_call["id"],
                ),
                None,
            )
        if decision["type"] == "reject" and "reject" in allowed_decisions:
            # 인간의 텍스트 응답으로 도구 메시지 생성
            content = decision.get("message") or (
                f"사용자가 `{tool_call['name']}` 도구 호출을 거부했습니다 (id: {tool_call['id']})"
            )
            tool_message = ToolMessage(
                content=content,
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
                status="error",
            )
            return tool_call, tool_message
        msg = (
            f"예상치 못한 인간 결정: {decision}. "
            f"결정 유형 '{decision.get('type')}'은(는) "
            f"도구 '{tool_call['name']}'에 허용되지 않습니다. "
            f"도구의 구성에 따라 {allowed_decisions} 중 하나가 예상됩니다."
        )
        raise ValueError(msg)

    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """`AIMessage` 이후 관련 도구 호출에 대한 중단 플로우를 트리거합니다."""
        messages = state["messages"]
        if not messages:
            return None

        last_ai_msg = next((msg for msg in reversed(messages) if isinstance(msg, AIMessage)), None)
        if not last_ai_msg or not last_ai_msg.tool_calls:
            return None

        # 중단이 필요한 도구 호출과 그렇지 않은 도구 호출 분리
        interrupt_tool_calls: list[ToolCall] = []
        auto_approved_tool_calls = []

        for tool_call in last_ai_msg.tool_calls:
            interrupt_tool_calls.append(tool_call) if tool_call[
                "name"
            ] in self.interrupt_on else auto_approved_tool_calls.append(tool_call)

        # 중단이 필요하지 않으면 조기 반환
        if not interrupt_tool_calls:
            return None

        # 중단이 필요한 모든 도구 호출 처리
        revised_tool_calls: list[ToolCall] = auto_approved_tool_calls.copy()
        artificial_tool_messages: list[ToolMessage] = []

        # 승인이 필요한 모든 도구에 대한 액션 요청 및 검토 구성 생성
        action_requests: list[ActionRequest] = []
        review_configs: list[ReviewConfig] = []

        for tool_call in interrupt_tool_calls:
            config = self.interrupt_on[tool_call["name"]]

            # 헬퍼 메서드를 사용하여 ActionRequest와 ReviewConfig 생성
            action_request, review_config = self._create_action_and_config(
                tool_call, config, state, runtime
            )
            action_requests.append(action_request)
            review_configs.append(review_config)

        # 모든 액션과 구성이 포함된 단일 HITLRequest 생성
        hitl_request = HITLRequest(
            action_requests=action_requests,
            review_configs=review_configs,
        )

        # 중단 전송 및 응답 가져오기
        hitl_response: HITLResponse = interrupt(hitl_request)
        decisions = hitl_response["decisions"]

        # 결정 수가 중단 도구 호출 수와 일치하는지 검증
        if (decisions_len := len(decisions)) != (
            interrupt_tool_calls_len := len(interrupt_tool_calls)
        ):
            msg = (
                f"인간 결정의 수({decisions_len})가 "
                f"대기 중인 도구 호출의 수({interrupt_tool_calls_len})와 일치하지 않습니다."
            )
            raise ValueError(msg)

        # 헬퍼 메서드를 사용하여 각 결정 처리
        for i, decision in enumerate(decisions):
            tool_call = interrupt_tool_calls[i]
            config = self.interrupt_on[tool_call["name"]]

            revised_tool_call, tool_message = self._process_decision(decision, tool_call, config)
            if revised_tool_call:
                revised_tool_calls.append(revised_tool_call)
            if tool_message:
                artificial_tool_messages.append(tool_message)

        # AI 메시지를 승인된 도구 호출만 포함하도록 업데이트
        last_ai_msg.tool_calls = revised_tool_calls

        return {"messages": [last_ai_msg, *artificial_tool_messages]}
