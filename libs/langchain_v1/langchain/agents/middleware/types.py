"""미들웨어 및 에이전트를 위한 타입."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from inspect import iscoroutinefunction
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Generic,
    Literal,
    Protocol,
    cast,
    overload,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from langchain.tools.tool_node import ToolCallRequest

# Needed as top level import for Pydantic schema generation on AgentState
from typing import TypeAlias

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, ToolMessage  # noqa: TC002
from langgraph.channels.ephemeral_value import EphemeralValue
from langgraph.graph.message import add_messages
from langgraph.types import Command  # noqa: TC002
from langgraph.typing import ContextT
from typing_extensions import NotRequired, Required, TypedDict, TypeVar, Unpack

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.tools import BaseTool
    from langgraph.runtime import Runtime

    from langchain.agents.structured_output import ResponseFormat

__all__ = [
    "AgentMiddleware",
    "AgentState",
    "ContextT",
    "ModelRequest",
    "ModelResponse",
    "OmitFromSchema",
    "after_agent",
    "after_model",
    "before_agent",
    "before_model",
    "dynamic_prompt",
    "hook_config",
    "wrap_tool_call",
]

JumpTo = Literal["tools", "model", "end"]
"""미들웨어 노드가 반환할 때 점프할 대상."""

ResponseT = TypeVar("ResponseT")


class _ModelRequestOverrides(TypedDict, total=False):
    """ModelRequest.override() 메서드에 대한 가능한 오버라이드."""

    model: BaseChatModel
    system_prompt: str | None
    messages: list[AnyMessage]
    tool_choice: Any | None
    tools: list[BaseTool | dict]
    response_format: ResponseFormat | None
    model_settings: dict[str, Any]


@dataclass
class ModelRequest:
    """에이전트를 위한 모델 요청 정보."""

    model: BaseChatModel
    system_prompt: str | None
    messages: list[AnyMessage]  # 시스템 프롬프트 제외
    tool_choice: Any | None
    tools: list[BaseTool | dict]
    response_format: ResponseFormat | None
    state: AgentState
    runtime: Runtime[ContextT]  # type: ignore[valid-type]
    model_settings: dict[str, Any] = field(default_factory=dict)

    def override(self, **overrides: Unpack[_ModelRequestOverrides]) -> ModelRequest:
        """주어진 오버라이드로 요청을 새 요청으로 대체합니다.

        지정된 속성이 교체된 새 `ModelRequest` 인스턴스를 반환합니다.
        이는 불변 패턴을 따르며 원본 요청은 변경되지 않습니다.

        Args:
            **overrides: 오버라이드할 속성의 키워드 인자. 지원되는 키:
                - model: BaseChatModel 인스턴스
                - system_prompt: 선택적 시스템 프롬프트 문자열
                - messages: 메시지 목록
                - tool_choice: 도구 선택 구성
                - tools: 사용 가능한 도구 목록
                - response_format: 응답 형식 사양
                - model_settings: 추가 모델 설정

        Returns:
            지정된 오버라이드가 적용된 새 ModelRequest 인스턴스.

        Examples:
            ```python
            # 다른 모델로 새 요청 생성
            new_request = request.override(model=different_model)

            # 여러 속성 오버라이드
            new_request = request.override(system_prompt="New instructions", tool_choice="auto")
            ```
        """
        return replace(self, **overrides)


@dataclass
class ModelResponse:
    """메시지와 선택적 구조화된 출력을 포함한 모델 실행의 응답.

    결과는 일반적으로 단일 AIMessage를 포함하지만, 모델이 구조화된 출력을 위해
    도구를 사용한 경우 추가 ToolMessage를 포함할 수 있습니다.
    """

    result: list[BaseMessage]
    """모델 실행의 메시지 목록."""

    structured_response: Any = None
    """response_format이 지정된 경우 파싱된 구조화된 출력, 그렇지 않으면 None."""


# 미들웨어 반환 타입의 타입 별칭 - 전체 응답 또는 AIMessage만 반환 가능
ModelCallResult: TypeAlias = "ModelResponse | AIMessage"
"""모델 호출 핸들러 반환값의 타입 별칭.

미들웨어는 다음 중 하나를 반환할 수 있습니다:
- ModelResponse: 메시지와 선택적 구조화된 출력을 포함한 전체 응답
- AIMessage: 단순한 사용 사례를 위한 간소화된 반환
"""


@dataclass
class OmitFromSchema:
    """입력 또는 출력 스키마에서 상태 속성을 생략하는 것으로 표시하는 데 사용되는 어노테이션."""

    input: bool = True
    """입력 스키마에서 속성을 생략할지 여부."""

    output: bool = True
    """출력 스키마에서 속성을 생략할지 여부."""


OmitFromInput = OmitFromSchema(input=True, output=False)
"""입력 스키마에서 상태 속성을 생략하는 것으로 표시하는 데 사용되는 어노테이션."""

OmitFromOutput = OmitFromSchema(input=False, output=True)
"""출력 스키마에서 상태 속성을 생략하는 것으로 표시하는 데 사용되는 어노테이션."""

PrivateStateAttr = OmitFromSchema(input=True, output=True)
"""주어진 미들웨어에 대해 순수하게 내부용으로 상태 속성을 표시하는 데 사용되는 어노테이션."""


class AgentState(TypedDict, Generic[ResponseT]):
    """에이전트를 위한 상태 스키마."""

    messages: Required[Annotated[list[AnyMessage], add_messages]]
    jump_to: NotRequired[Annotated[JumpTo | None, EphemeralValue, PrivateStateAttr]]
    structured_response: NotRequired[Annotated[ResponseT, OmitFromInput]]


class _InputAgentState(TypedDict):  # noqa: PYI049
    """에이전트를 위한 입력 상태 스키마."""

    messages: Required[Annotated[list[AnyMessage | dict], add_messages]]


class _OutputAgentState(TypedDict, Generic[ResponseT]):  # noqa: PYI049
    """에이전트를 위한 출력 상태 스키마."""

    messages: Required[Annotated[list[AnyMessage], add_messages]]
    structured_response: NotRequired[ResponseT]


StateT = TypeVar("StateT", bound=AgentState, default=AgentState)
StateT_contra = TypeVar("StateT_contra", bound=AgentState, contravariant=True)


class AgentMiddleware(Generic[StateT, ContextT]):
    """에이전트를 위한 기본 미들웨어 클래스.

    이를 서브클래스화하고 정의된 메서드 중 하나를 구현하여 주요 에이전트 루프의
    단계 사이에서 에이전트 동작을 커스터마이즈합니다.
    """

    state_schema: type[StateT] = cast("type[StateT]", AgentState)
    """미들웨어 노드에 전달되는 상태의 스키마."""

    tools: list[BaseTool]
    """미들웨어에 의해 등록된 추가 도구."""

    @property
    def name(self) -> str:
        """미들웨어 인스턴스의 이름.

        기본적으로 클래스 이름이지만, 커스텀 이름 지정을 위해 오버라이드할 수 있습니다.
        """
        return self.__class__.__name__

    def before_agent(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        """에이전트 실행이 시작되기 전에 실행할 로직."""

    async def abefore_agent(
        self, state: StateT, runtime: Runtime[ContextT]
    ) -> dict[str, Any] | None:
        """에이전트 실행이 시작되기 전에 실행할 비동기 로직."""

    def before_model(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        """모델이 호출되기 전에 실행할 로직."""

    async def abefore_model(
        self, state: StateT, runtime: Runtime[ContextT]
    ) -> dict[str, Any] | None:
        """모델이 호출되기 전에 실행할 비동기 로직."""

    def after_model(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        """모델이 호출된 후 실행할 로직."""

    async def aafter_model(
        self, state: StateT, runtime: Runtime[ContextT]
    ) -> dict[str, Any] | None:
        """모델이 호출된 후 실행할 비동기 로직."""

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """핸들러 콜백을 통해 모델 실행을 가로채고 제어합니다.

        핸들러 콜백은 모델 요청을 실행하고 `ModelResponse`를 반환합니다.
        미들웨어는 재시도 로직을 위해 핸들러를 여러 번 호출하거나, 단락(short-circuit)하기 위해
        호출을 건너뛰거나, 요청/응답을 수정할 수 있습니다. 여러 미들웨어는
        목록의 첫 번째가 가장 바깥쪽 레이어로 구성됩니다.

        Args:
            request: 실행할 모델 요청 (상태와 런타임 포함).
            handler: 모델 요청을 실행하고 `ModelResponse`를 반환하는 콜백.
                모델을 실행하려면 이것을 호출합니다. 재시도 로직을 위해 여러 번
                호출할 수 있습니다. 단락하려면 호출을 건너뛸 수 있습니다.

        Returns:
            `ModelCallResult`

        Examples:
            오류 시 재시도:
            ```python
            def wrap_model_call(self, request, handler):
                for attempt in range(3):
                    try:
                        return handler(request)
                    except Exception:
                        if attempt == 2:
                            raise
            ```

            응답 재작성:
            ```python
            def wrap_model_call(self, request, handler):
                response = handler(request)
                ai_msg = response.result[0]
                return ModelResponse(
                    result=[AIMessage(content=f"[{ai_msg.content}]")],
                    structured_response=response.structured_response,
                )
            ```

            오류 시 폴백:
            ```python
            def wrap_model_call(self, request, handler):
                try:
                    return handler(request)
                except Exception:
                    return ModelResponse(result=[AIMessage(content="Service unavailable")])
            ```

            캐시/단락:
            ```python
            def wrap_model_call(self, request, handler):
                if cached := get_cache(request):
                    return cached  # 캐시된 결과로 단락
                response = handler(request)
                save_cache(request, response)
                return response
            ```

            간단한 AIMessage 반환 (자동 변환):
            ```python
            def wrap_model_call(self, request, handler):
                response = handler(request)
                # 간단한 경우 AIMessage를 직접 반환할 수 있습니다
                return AIMessage(content="Simplified response")
            ```
        """
        msg = (
            "wrap_model_call의 동기 구현을 사용할 수 없습니다. "
            "비동기 버전(awrap_model_call)만 정의하고 동기 컨텍스트에서 "
            "에이전트를 호출했기 때문에 이 오류가 발생한 것 같습니다 "
            "(예: `stream()` 또는 `invoke()` 사용). "
            "이를 해결하려면 다음 중 하나를 수행하세요: "
            "(1) AgentMiddleware를 서브클래스화하고 동기 wrap_model_call 메서드를 구현하거나, "
            "(2) 독립 실행형 동기 함수에 @wrap_model_call 데코레이터를 사용하거나, "
            "(3) `astream()` 또는 `ainvoke()`를 사용하여 에이전트를 비동기적으로 호출하세요."
        )
        raise NotImplementedError(msg)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """핸들러 콜백을 통해 비동기 모델 실행을 가로채고 제어합니다.

        핸들러 콜백은 모델 요청을 실행하고 `ModelResponse`를 반환합니다.
        미들웨어는 재시도 로직을 위해 핸들러를 여러 번 호출하거나, 단락하기 위해
        호출을 건너뛰거나, 요청/응답을 수정할 수 있습니다. 여러 미들웨어는
        목록의 첫 번째가 가장 바깥쪽 레이어로 구성됩니다.

        Args:
            request: 실행할 모델 요청 (상태와 런타임 포함).
            handler: 모델 요청을 실행하고 `ModelResponse`를 반환하는 비동기 콜백.
                모델을 실행하려면 이것을 호출합니다. 재시도 로직을 위해 여러 번
                호출할 수 있습니다. 단락하려면 호출을 건너뛸 수 있습니다.

        Returns:
            ModelCallResult

        Examples:
            오류 시 재시도:
            ```python
            async def awrap_model_call(self, request, handler):
                for attempt in range(3):
                    try:
                        return await handler(request)
                    except Exception:
                        if attempt == 2:
                            raise
            ```
        """
        msg = (
            "awrap_model_call의 비동기 구현을 사용할 수 없습니다. "
            "동기 버전(wrap_model_call)만 정의하고 비동기 컨텍스트에서 "
            "에이전트를 호출했기 때문에 이 오류가 발생한 것 같습니다 "
            "(예: `astream()` 또는 `ainvoke()` 사용). "
            "이를 해결하려면 다음 중 하나를 수행하세요: "
            "(1) AgentMiddleware를 서브클래스화하고 비동기 awrap_model_call 메서드를 구현하거나, "
            "(2) 독립 실행형 비동기 함수에 @wrap_model_call 데코레이터를 사용하거나, "
            "(3) `stream()` 또는 `invoke()`를 사용하여 에이전트를 동기적으로 호출하세요."
        )
        raise NotImplementedError(msg)

    def after_agent(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        """에이전트 실행이 완료된 후 실행할 로직."""

    async def aafter_agent(
        self, state: StateT, runtime: Runtime[ContextT]
    ) -> dict[str, Any] | None:
        """에이전트 실행이 완료된 후 실행할 비동기 로직."""

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """재시도, 모니터링 또는 수정을 위해 도구 실행을 가로챕니다.

        여러 미들웨어는 자동으로 구성됩니다 (첫 번째 정의 = 가장 바깥쪽).
        예외는 `ToolNode`에 `handle_tool_errors`가 구성되지 않는 한 전파됩니다.

        Args:
            request: 호출 `dict`, `BaseTool`, 상태 및 런타임이 포함된 도구 호출 요청.
                `request.state`를 통해 상태에 액세스하고 `request.runtime`을 통해 런타임에 액세스합니다.
            handler: 도구를 실행하는 호출 가능 객체 (여러 번 호출할 수 있음).

        Returns:
            `ToolMessage` 또는 `Command` (최종 결과).

        핸들러 호출 가능 객체는 재시도 로직을 위해 여러 번 호출할 수 있습니다.
        핸들러에 대한 각 호출은 독립적이고 상태 비저장입니다.

        Examples:
            실행 전 요청 수정:

            ```python
            def wrap_tool_call(self, request, handler):
                request.tool_call["args"]["value"] *= 2
                return handler(request)
            ```

            오류 시 재시도 (핸들러를 여러 번 호출):

            ```python
            def wrap_tool_call(self, request, handler):
                for attempt in range(3):
                    try:
                        result = handler(request)
                        if is_valid(result):
                            return result
                    except Exception:
                        if attempt == 2:
                            raise
                return result
            ```

            응답 기반 조건부 재시도:

            ```python
            def wrap_tool_call(self, request, handler):
                for attempt in range(3):
                    result = handler(request)
                    if isinstance(result, ToolMessage) and result.status != "error":
                        return result
                    if attempt < 2:
                        continue
                    return result
            ```
        """
        msg = (
            "wrap_tool_call의 동기 구현을 사용할 수 없습니다. "
            "비동기 버전(awrap_tool_call)만 정의하고 동기 컨텍스트에서 "
            "에이전트를 호출했기 때문에 이 오류가 발생한 것 같습니다 "
            "(예: `stream()` 또는 `invoke()` 사용). "
            "이를 해결하려면 다음 중 하나를 수행하세요: "
            "(1) AgentMiddleware를 서브클래스화하고 동기 wrap_tool_call 메서드를 구현하거나, "
            "(2) 독립 실행형 동기 함수에 @wrap_tool_call 데코레이터를 사용하거나, "
            "(3) `astream()` 또는 `ainvoke()`를 사용하여 에이전트를 비동기적으로 호출하세요."
        )
        raise NotImplementedError(msg)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """핸들러 콜백을 통해 비동기 도구 실행을 가로채고 제어합니다.

        핸들러 콜백은 도구 호출을 실행하고 `ToolMessage` 또는 `Command`를 반환합니다.
        미들웨어는 재시도 로직을 위해 핸들러를 여러 번 호출하거나, 단락하기 위해
        호출을 건너뛰거나, 요청/응답을 수정할 수 있습니다. 여러 미들웨어는
        목록의 첫 번째가 가장 바깥쪽 레이어로 구성됩니다.

        Args:
            request: 호출 `dict`, `BaseTool`, 상태 및 런타임이 포함된 도구 호출 요청.
                `request.state`를 통해 상태에 액세스하고 `request.runtime`을 통해 런타임에 액세스합니다.
            handler: 도구를 실행하고 `ToolMessage` 또는 `Command`를 반환하는 비동기 호출 가능 객체.
                도구를 실행하려면 이것을 호출합니다. 재시도 로직을 위해 여러 번
                호출할 수 있습니다. 단락하려면 호출을 건너뛸 수 있습니다.

        Returns:
            `ToolMessage` 또는 `Command` (최종 결과).

        핸들러 호출 가능 객체는 재시도 로직을 위해 여러 번 호출할 수 있습니다.
        핸들러에 대한 각 호출은 독립적이고 상태 비저장입니다.

        Examples:
            오류 시 비동기 재시도:
            ```python
            async def awrap_tool_call(self, request, handler):
                for attempt in range(3):
                    try:
                        result = await handler(request)
                        if is_valid(result):
                            return result
                    except Exception:
                        if attempt == 2:
                            raise
                return result
            ```

            ```python
            async def awrap_tool_call(self, request, handler):
                if cached := await get_cache_async(request):
                    return ToolMessage(content=cached, tool_call_id=request.tool_call["id"])
                result = await handler(request)
                await save_cache_async(request, result)
                return result
            ```
        """
        msg = (
            "awrap_tool_call의 비동기 구현을 사용할 수 없습니다. "
            "동기 버전(wrap_tool_call)만 정의하고 비동기 컨텍스트에서 "
            "에이전트를 호출했기 때문에 이 오류가 발생한 것 같습니다 "
            "(예: `astream()` 또는 `ainvoke()` 사용). "
            "이를 해결하려면 다음 중 하나를 수행하세요: "
            "(1) AgentMiddleware를 서브클래스화하고 비동기 awrap_tool_call 메서드를 구현하거나, "
            "(2) 독립 실행형 비동기 함수에 @wrap_tool_call 데코레이터를 사용하거나, "
            "(3) `stream()` 또는 `invoke()`를 사용하여 에이전트를 동기적으로 호출하세요."
        )
        raise NotImplementedError(msg)


class _CallableWithStateAndRuntime(Protocol[StateT_contra, ContextT]):
    """`AgentState`와 `Runtime`을 인자로 받는 호출 가능 객체."""

    def __call__(
        self, state: StateT_contra, runtime: Runtime[ContextT]
    ) -> dict[str, Any] | Command | None | Awaitable[dict[str, Any] | Command | None]:
        """상태와 런타임으로 일부 로직을 수행합니다."""
        ...


class _CallableReturningPromptString(Protocol[StateT_contra, ContextT]):  # type: ignore[misc]
    """`ModelRequest`(상태와 런타임 포함)가 주어지면 프롬프트 문자열을 반환하는 호출 가능 객체."""

    def __call__(self, request: ModelRequest) -> str | Awaitable[str]:
        """요청을 기반으로 시스템 프롬프트 문자열을 생성합니다."""
        ...


class _CallableReturningModelResponse(Protocol[StateT_contra, ContextT]):  # type: ignore[misc]
    """핸들러 콜백을 사용한 모델 호출 가로채기를 위한 호출 가능 객체.

    모델을 실행하기 위한 핸들러 콜백을 받고 `ModelResponse` 또는
    `AIMessage`를 반환합니다.
    """

    def __call__(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """핸들러 콜백을 통해 모델 실행을 가로챕니다."""
        ...


class _CallableReturningToolResponse(Protocol):
    """핸들러 콜백을 사용한 도구 호출 가로채기를 위한 호출 가능 객체.

    도구를 실행하기 위한 핸들러 콜백을 받고 최종 `ToolMessage` 또는
    `Command`를 반환합니다.
    """

    def __call__(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """핸들러 콜백을 통해 도구 실행을 가로챕니다."""
        ...


CallableT = TypeVar("CallableT", bound=Callable[..., Any])


def hook_config(
    *,
    can_jump_to: list[JumpTo] | None = None,
) -> Callable[[CallableT], CallableT]:
    """미들웨어 메서드에서 훅 동작을 구성하는 데코레이터.

    미들웨어 클래스의 `before_model` 또는 `after_model` 메서드에 이 데코레이터를 사용하여
    동작을 구성합니다. 현재 에이전트 그래프에서 조건부 엣지를 설정하는
    점프할 수 있는 대상을 지정할 수 있습니다.

    Args:
        can_jump_to: 유효한 점프 대상의 선택적 목록. 다음이 가능합니다:
            - "tools": 도구 노드로 점프
            - "model": 모델 노드로 다시 점프
            - "end": 그래프의 끝으로 점프

    Returns:
        구성 메타데이터로 메서드를 표시하는 데코레이터 함수.

    Examples:
        클래스 메서드에 데코레이터 사용:
        ```python
        class MyMiddleware(AgentMiddleware):
            @hook_config(can_jump_to=["end", "model"])
            def before_model(self, state: AgentState) -> dict[str, Any] | None:
                if some_condition(state):
                    return {"jump_to": "end"}
                return None
        ```

        대안: `before_model`/`after_model` 데코레이터에서 `can_jump_to` 매개변수 사용:
        ```python
        @before_model(can_jump_to=["end"])
        def conditional_middleware(state: AgentState) -> dict[str, Any] | None:
            if should_exit(state):
                return {"jump_to": "end"}
            return None
        ```
    """

    def decorator(func: CallableT) -> CallableT:
        if can_jump_to is not None:
            func.__can_jump_to__ = can_jump_to  # type: ignore[attr-defined]
        return func

    return decorator


@overload
def before_model(
    func: _CallableWithStateAndRuntime[StateT, ContextT],
) -> AgentMiddleware[StateT, ContextT]: ...


@overload
def before_model(
    func: None = None,
    *,
    state_schema: type[StateT] | None = None,
    tools: list[BaseTool] | None = None,
    can_jump_to: list[JumpTo] | None = None,
    name: str | None = None,
) -> Callable[
    [_CallableWithStateAndRuntime[StateT, ContextT]], AgentMiddleware[StateT, ContextT]
]: ...


def before_model(
    func: _CallableWithStateAndRuntime[StateT, ContextT] | None = None,
    *,
    state_schema: type[StateT] | None = None,
    tools: list[BaseTool] | None = None,
    can_jump_to: list[JumpTo] | None = None,
    name: str | None = None,
) -> (
    Callable[[_CallableWithStateAndRuntime[StateT, ContextT]], AgentMiddleware[StateT, ContextT]]
    | AgentMiddleware[StateT, ContextT]
):
    """`before_model` 훅을 사용하여 미들웨어를 동적으로 생성하는 데 사용되는 데코레이터.

    Args:
        func: 데코레이트할 함수. 다음을 받아야 합니다:
            `state: StateT, runtime: Runtime[ContextT]` - 상태와 런타임 컨텍스트
        state_schema: 선택적 커스텀 상태 스키마 타입. 제공되지 않으면 기본
            `AgentState` 스키마를 사용합니다.
        tools: 이 미들웨어에 등록할 추가 도구의 선택적 목록.
        can_jump_to: 조건부 엣지를 위한 유효한 점프 대상의 선택적 목록.
            유효한 값: `"tools"`, `"model"`, `"end"`
        name: 생성된 미들웨어 클래스의 선택적 이름. 제공되지 않으면
            데코레이트된 함수의 이름을 사용합니다.

    Returns:
        `AgentMiddleware` 인스턴스 (func가 직접 제공된 경우) 또는
        래핑하는 함수에 적용할 수 있는 데코레이터 함수.

    데코레이트된 함수는 다음을 반환해야 합니다:
        - `dict[str, Any]` - 에이전트 상태에 병합할 상태 업데이트
        - `Command` - 흐름을 제어하는 명령 (예: 다른 노드로 점프)
        - `None` - 상태 업데이트 또는 흐름 제어 없음

    Examples:
        기본 사용법:
        ```python
        @before_model
        def log_before_model(state: AgentState, runtime: Runtime) -> None:
            print(f"About to call model with {len(state['messages'])} messages")
        ```

        조건부 점프와 함께:
        ```python
        @before_model(can_jump_to=["end"])
        def conditional_before_model(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
            if some_condition(state):
                return {"jump_to": "end"}
            return None
        ```

        커스텀 상태 스키마와 함께:
        ```python
        @before_model(state_schema=MyCustomState)
        def custom_before_model(state: MyCustomState, runtime: Runtime) -> dict[str, Any]:
            return {"custom_field": "updated_value"}
        ```
    """

    def decorator(
        func: _CallableWithStateAndRuntime[StateT, ContextT],
    ) -> AgentMiddleware[StateT, ContextT]:
        is_async = iscoroutinefunction(func)

        func_can_jump_to = (
            can_jump_to if can_jump_to is not None else getattr(func, "__can_jump_to__", [])
        )

        if is_async:

            async def async_wrapped(
                self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
                state: StateT,
                runtime: Runtime[ContextT],
            ) -> dict[str, Any] | Command | None:
                return await func(state, runtime)  # type: ignore[misc]

            # Preserve can_jump_to metadata on the wrapped function
            if func_can_jump_to:
                async_wrapped.__can_jump_to__ = func_can_jump_to  # type: ignore[attr-defined]

            middleware_name = name or cast(
                "str", getattr(func, "__name__", "BeforeModelMiddleware")
            )

            return type(
                middleware_name,
                (AgentMiddleware,),
                {
                    "state_schema": state_schema or AgentState,
                    "tools": tools or [],
                    "abefore_model": async_wrapped,
                },
            )()

        def wrapped(
            self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
            state: StateT,
            runtime: Runtime[ContextT],
        ) -> dict[str, Any] | Command | None:
            return func(state, runtime)  # type: ignore[return-value]

        # Preserve can_jump_to metadata on the wrapped function
        if func_can_jump_to:
            wrapped.__can_jump_to__ = func_can_jump_to  # type: ignore[attr-defined]

        # Use function name as default if no name provided
        middleware_name = name or cast("str", getattr(func, "__name__", "BeforeModelMiddleware"))

        return type(
            middleware_name,
            (AgentMiddleware,),
            {
                "state_schema": state_schema or AgentState,
                "tools": tools or [],
                "before_model": wrapped,
            },
        )()

    if func is not None:
        return decorator(func)
    return decorator


@overload
def after_model(
    func: _CallableWithStateAndRuntime[StateT, ContextT],
) -> AgentMiddleware[StateT, ContextT]: ...


@overload
def after_model(
    func: None = None,
    *,
    state_schema: type[StateT] | None = None,
    tools: list[BaseTool] | None = None,
    can_jump_to: list[JumpTo] | None = None,
    name: str | None = None,
) -> Callable[
    [_CallableWithStateAndRuntime[StateT, ContextT]], AgentMiddleware[StateT, ContextT]
]: ...


def after_model(
    func: _CallableWithStateAndRuntime[StateT, ContextT] | None = None,
    *,
    state_schema: type[StateT] | None = None,
    tools: list[BaseTool] | None = None,
    can_jump_to: list[JumpTo] | None = None,
    name: str | None = None,
) -> (
    Callable[[_CallableWithStateAndRuntime[StateT, ContextT]], AgentMiddleware[StateT, ContextT]]
    | AgentMiddleware[StateT, ContextT]
):
    """`after_model` 훅을 사용하여 미들웨어를 동적으로 생성하는 데 사용되는 데코레이터.

    Args:
        func: 데코레이트할 함수. 다음을 받아야 합니다:
            `state: StateT, runtime: Runtime[ContextT]` - 상태와 런타임 컨텍스트
        state_schema: 선택적 커스텀 상태 스키마 타입. 제공되지 않으면
            기본 `AgentState` 스키마를 사용합니다.
        tools: 이 미들웨어에 등록할 추가 도구의 선택적 목록.
        can_jump_to: 조건부 엣지를 위한 유효한 점프 대상의 선택적 목록.
            유효한 값: `"tools"`, `"model"`, `"end"`
        name: 생성된 미들웨어 클래스의 선택적 이름. 제공되지 않으면
            데코레이트된 함수의 이름을 사용합니다.

    Returns:
        `AgentMiddleware` 인스턴스 (func가 제공된 경우) 또는
        함수에 적용할 수 있는 데코레이터 함수.

    데코레이트된 함수는 다음을 반환해야 합니다:
        - `dict[str, Any]` - 에이전트 상태에 병합할 상태 업데이트
        - `Command` - 흐름을 제어하는 명령 (예: 다른 노드로 점프)
        - `None` - 상태 업데이트 또는 흐름 제어 없음

    Examples:
        모델 응답 로깅을 위한 기본 사용법:
        ```python
        @after_model
        def log_latest_message(state: AgentState, runtime: Runtime) -> None:
            print(state["messages"][-1].content)
        ```

        커스텀 상태 스키마와 함께:
        ```python
        @after_model(state_schema=MyCustomState, name="MyAfterModelMiddleware")
        def custom_after_model(state: MyCustomState, runtime: Runtime) -> dict[str, Any]:
            return {"custom_field": "updated_after_model"}
        ```
    """

    def decorator(
        func: _CallableWithStateAndRuntime[StateT, ContextT],
    ) -> AgentMiddleware[StateT, ContextT]:
        is_async = iscoroutinefunction(func)
        # Extract can_jump_to from decorator parameter or from function metadata
        func_can_jump_to = (
            can_jump_to if can_jump_to is not None else getattr(func, "__can_jump_to__", [])
        )

        if is_async:

            async def async_wrapped(
                self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
                state: StateT,
                runtime: Runtime[ContextT],
            ) -> dict[str, Any] | Command | None:
                return await func(state, runtime)  # type: ignore[misc]

            # Preserve can_jump_to metadata on the wrapped function
            if func_can_jump_to:
                async_wrapped.__can_jump_to__ = func_can_jump_to  # type: ignore[attr-defined]

            middleware_name = name or cast("str", getattr(func, "__name__", "AfterModelMiddleware"))

            return type(
                middleware_name,
                (AgentMiddleware,),
                {
                    "state_schema": state_schema or AgentState,
                    "tools": tools or [],
                    "aafter_model": async_wrapped,
                },
            )()

        def wrapped(
            self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
            state: StateT,
            runtime: Runtime[ContextT],
        ) -> dict[str, Any] | Command | None:
            return func(state, runtime)  # type: ignore[return-value]

        # Preserve can_jump_to metadata on the wrapped function
        if func_can_jump_to:
            wrapped.__can_jump_to__ = func_can_jump_to  # type: ignore[attr-defined]

        # Use function name as default if no name provided
        middleware_name = name or cast("str", getattr(func, "__name__", "AfterModelMiddleware"))

        return type(
            middleware_name,
            (AgentMiddleware,),
            {
                "state_schema": state_schema or AgentState,
                "tools": tools or [],
                "after_model": wrapped,
            },
        )()

    if func is not None:
        return decorator(func)
    return decorator


@overload
def before_agent(
    func: _CallableWithStateAndRuntime[StateT, ContextT],
) -> AgentMiddleware[StateT, ContextT]: ...


@overload
def before_agent(
    func: None = None,
    *,
    state_schema: type[StateT] | None = None,
    tools: list[BaseTool] | None = None,
    can_jump_to: list[JumpTo] | None = None,
    name: str | None = None,
) -> Callable[
    [_CallableWithStateAndRuntime[StateT, ContextT]], AgentMiddleware[StateT, ContextT]
]: ...


def before_agent(
    func: _CallableWithStateAndRuntime[StateT, ContextT] | None = None,
    *,
    state_schema: type[StateT] | None = None,
    tools: list[BaseTool] | None = None,
    can_jump_to: list[JumpTo] | None = None,
    name: str | None = None,
) -> (
    Callable[[_CallableWithStateAndRuntime[StateT, ContextT]], AgentMiddleware[StateT, ContextT]]
    | AgentMiddleware[StateT, ContextT]
):
    """`before_agent` 훅을 사용하여 미들웨어를 동적으로 생성하는 데 사용되는 데코레이터.

    Args:
        func: 데코레이트할 함수. 다음을 받아야 합니다:
            `state: StateT, runtime: Runtime[ContextT]` - 상태와 런타임 컨텍스트
        state_schema: 선택적 커스텀 상태 스키마 타입. 제공되지 않으면
            기본 `AgentState` 스키마를 사용합니다.
        tools: 이 미들웨어에 등록할 추가 도구의 선택적 목록.
        can_jump_to: 조건부 엣지를 위한 유효한 점프 대상의 선택적 목록.
            유효한 값: `"tools"`, `"model"`, `"end"`
        name: 생성된 미들웨어 클래스의 선택적 이름. 제공되지 않으면
            데코레이트된 함수의 이름을 사용합니다.

    Returns:
        `AgentMiddleware` 인스턴스 (func가 직접 제공된 경우) 또는
        래핑하는 함수에 적용할 수 있는 데코레이터 함수.

    데코레이트된 함수는 다음을 반환해야 합니다:
        - `dict[str, Any]` - 에이전트 상태에 병합할 상태 업데이트
        - `Command` - 흐름을 제어하는 명령 (예: 다른 노드로 점프)
        - `None` - 상태 업데이트 또는 흐름 제어 없음

    Examples:
        기본 사용법:
        ```python
        @before_agent
        def log_before_agent(state: AgentState, runtime: Runtime) -> None:
            print(f"Starting agent with {len(state['messages'])} messages")
        ```

        조건부 점프와 함께:
        ```python
        @before_agent(can_jump_to=["end"])
        def conditional_before_agent(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
            if some_condition(state):
                return {"jump_to": "end"}
            return None
        ```

        커스텀 상태 스키마와 함께:
        ```python
        @before_agent(state_schema=MyCustomState)
        def custom_before_agent(state: MyCustomState, runtime: Runtime) -> dict[str, Any]:
            return {"custom_field": "initialized_value"}
        ```
    """

    def decorator(
        func: _CallableWithStateAndRuntime[StateT, ContextT],
    ) -> AgentMiddleware[StateT, ContextT]:
        is_async = iscoroutinefunction(func)

        func_can_jump_to = (
            can_jump_to if can_jump_to is not None else getattr(func, "__can_jump_to__", [])
        )

        if is_async:

            async def async_wrapped(
                self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
                state: StateT,
                runtime: Runtime[ContextT],
            ) -> dict[str, Any] | Command | None:
                return await func(state, runtime)  # type: ignore[misc]

            # Preserve can_jump_to metadata on the wrapped function
            if func_can_jump_to:
                async_wrapped.__can_jump_to__ = func_can_jump_to  # type: ignore[attr-defined]

            middleware_name = name or cast(
                "str", getattr(func, "__name__", "BeforeAgentMiddleware")
            )

            return type(
                middleware_name,
                (AgentMiddleware,),
                {
                    "state_schema": state_schema or AgentState,
                    "tools": tools or [],
                    "abefore_agent": async_wrapped,
                },
            )()

        def wrapped(
            self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
            state: StateT,
            runtime: Runtime[ContextT],
        ) -> dict[str, Any] | Command | None:
            return func(state, runtime)  # type: ignore[return-value]

        # Preserve can_jump_to metadata on the wrapped function
        if func_can_jump_to:
            wrapped.__can_jump_to__ = func_can_jump_to  # type: ignore[attr-defined]

        # Use function name as default if no name provided
        middleware_name = name or cast("str", getattr(func, "__name__", "BeforeAgentMiddleware"))

        return type(
            middleware_name,
            (AgentMiddleware,),
            {
                "state_schema": state_schema or AgentState,
                "tools": tools or [],
                "before_agent": wrapped,
            },
        )()

    if func is not None:
        return decorator(func)
    return decorator


@overload
def after_agent(
    func: _CallableWithStateAndRuntime[StateT, ContextT],
) -> AgentMiddleware[StateT, ContextT]: ...


@overload
def after_agent(
    func: None = None,
    *,
    state_schema: type[StateT] | None = None,
    tools: list[BaseTool] | None = None,
    can_jump_to: list[JumpTo] | None = None,
    name: str | None = None,
) -> Callable[
    [_CallableWithStateAndRuntime[StateT, ContextT]], AgentMiddleware[StateT, ContextT]
]: ...


def after_agent(
    func: _CallableWithStateAndRuntime[StateT, ContextT] | None = None,
    *,
    state_schema: type[StateT] | None = None,
    tools: list[BaseTool] | None = None,
    can_jump_to: list[JumpTo] | None = None,
    name: str | None = None,
) -> (
    Callable[[_CallableWithStateAndRuntime[StateT, ContextT]], AgentMiddleware[StateT, ContextT]]
    | AgentMiddleware[StateT, ContextT]
):
    """`after_agent` 훅을 사용하여 미들웨어를 동적으로 생성하는 데 사용되는 데코레이터.

    Args:
        func: 데코레이트할 함수. 다음을 받아야 합니다:
            `state: StateT, runtime: Runtime[ContextT]` - 상태와 런타임 컨텍스트
        state_schema: 선택적 커스텀 상태 스키마 타입. 제공되지 않으면
            기본 `AgentState` 스키마를 사용합니다.
        tools: 이 미들웨어에 등록할 추가 도구의 선택적 목록.
        can_jump_to: 조건부 엣지를 위한 유효한 점프 대상의 선택적 목록.
            유효한 값: `"tools"`, `"model"`, `"end"`
        name: 생성된 미들웨어 클래스의 선택적 이름. 제공되지 않으면
            데코레이트된 함수의 이름을 사용합니다.

    Returns:
        `AgentMiddleware` 인스턴스 (func가 제공된 경우) 또는
        함수에 적용할 수 있는 데코레이터 함수.

    데코레이트된 함수는 다음을 반환해야 합니다:
        - `dict[str, Any]` - 에이전트 상태에 병합할 상태 업데이트
        - `Command` - 흐름을 제어하는 명령 (예: 다른 노드로 점프)
        - `None` - 상태 업데이트 또는 흐름 제어 없음

    Examples:
        에이전트 완료 로깅을 위한 기본 사용법:
        ```python
        @after_agent
        def log_completion(state: AgentState, runtime: Runtime) -> None:
            print(f"Agent completed with {len(state['messages'])} messages")
        ```

        커스텀 상태 스키마와 함께:
        ```python
        @after_agent(state_schema=MyCustomState, name="MyAfterAgentMiddleware")
        def custom_after_agent(state: MyCustomState, runtime: Runtime) -> dict[str, Any]:
            return {"custom_field": "finalized_value"}
        ```
    """

    def decorator(
        func: _CallableWithStateAndRuntime[StateT, ContextT],
    ) -> AgentMiddleware[StateT, ContextT]:
        is_async = iscoroutinefunction(func)
        # Extract can_jump_to from decorator parameter or from function metadata
        func_can_jump_to = (
            can_jump_to if can_jump_to is not None else getattr(func, "__can_jump_to__", [])
        )

        if is_async:

            async def async_wrapped(
                self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
                state: StateT,
                runtime: Runtime[ContextT],
            ) -> dict[str, Any] | Command | None:
                return await func(state, runtime)  # type: ignore[misc]

            # Preserve can_jump_to metadata on the wrapped function
            if func_can_jump_to:
                async_wrapped.__can_jump_to__ = func_can_jump_to  # type: ignore[attr-defined]

            middleware_name = name or cast("str", getattr(func, "__name__", "AfterAgentMiddleware"))

            return type(
                middleware_name,
                (AgentMiddleware,),
                {
                    "state_schema": state_schema or AgentState,
                    "tools": tools or [],
                    "aafter_agent": async_wrapped,
                },
            )()

        def wrapped(
            self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
            state: StateT,
            runtime: Runtime[ContextT],
        ) -> dict[str, Any] | Command | None:
            return func(state, runtime)  # type: ignore[return-value]

        # Preserve can_jump_to metadata on the wrapped function
        if func_can_jump_to:
            wrapped.__can_jump_to__ = func_can_jump_to  # type: ignore[attr-defined]

        # Use function name as default if no name provided
        middleware_name = name or cast("str", getattr(func, "__name__", "AfterAgentMiddleware"))

        return type(
            middleware_name,
            (AgentMiddleware,),
            {
                "state_schema": state_schema or AgentState,
                "tools": tools or [],
                "after_agent": wrapped,
            },
        )()

    if func is not None:
        return decorator(func)
    return decorator


@overload
def dynamic_prompt(
    func: _CallableReturningPromptString[StateT, ContextT],
) -> AgentMiddleware[StateT, ContextT]: ...


@overload
def dynamic_prompt(
    func: None = None,
) -> Callable[
    [_CallableReturningPromptString[StateT, ContextT]],
    AgentMiddleware[StateT, ContextT],
]: ...


def dynamic_prompt(
    func: _CallableReturningPromptString[StateT, ContextT] | None = None,
) -> (
    Callable[
        [_CallableReturningPromptString[StateT, ContextT]],
        AgentMiddleware[StateT, ContextT],
    ]
    | AgentMiddleware[StateT, ContextT]
):
    """모델을 위한 시스템 프롬프트를 동적으로 생성하는 데 사용되는 데코레이터.

    이것은 특별히 동적 프롬프트 생성을 위해 `wrap_model_call`을 사용하여
    미들웨어를 생성하는 편의 데코레이터입니다. 데코레이트된 함수는
    모델 요청의 시스템 프롬프트로 설정될 문자열을 반환해야 합니다.

    Args:
        func: 데코레이트할 함수. 다음을 받아야 합니다:
            `request: ModelRequest` - 모델 요청 (상태와 런타임 포함)

    Returns:
        AgentMiddleware 인스턴스 (func가 제공된 경우) 또는
        함수에 적용할 수 있는 데코레이터 함수.

    데코레이트된 함수는 다음을 반환해야 합니다:
        - `str` - 모델 요청에 사용할 시스템 프롬프트

    Examples:
        동적 콘텐츠를 사용한 기본 사용법:
        ```python
        @dynamic_prompt
        def my_prompt(request: ModelRequest) -> str:
            user_name = request.runtime.context.get("user_name", "User")
            return f"You are a helpful assistant helping {user_name}."
        ```

        프롬프트 커스터마이즈에 상태 사용:
        ```python
        @dynamic_prompt
        def context_aware_prompt(request: ModelRequest) -> str:
            msg_count = len(request.state["messages"])
            if msg_count > 10:
                return "You are in a long conversation. Be concise."
            return "You are a helpful assistant."
        ```

        에이전트와 함께 사용:
        ```python
        agent = create_agent(model, middleware=[my_prompt])
        ```
    """

    def decorator(
        func: _CallableReturningPromptString[StateT, ContextT],
    ) -> AgentMiddleware[StateT, ContextT]:
        is_async = iscoroutinefunction(func)

        if is_async:

            async def async_wrapped(
                self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
                request: ModelRequest,
                handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
            ) -> ModelCallResult:
                prompt = await func(request)  # type: ignore[misc]
                request.system_prompt = prompt
                return await handler(request)

            middleware_name = cast("str", getattr(func, "__name__", "DynamicPromptMiddleware"))

            return type(
                middleware_name,
                (AgentMiddleware,),
                {
                    "state_schema": AgentState,
                    "tools": [],
                    "awrap_model_call": async_wrapped,
                },
            )()

        def wrapped(
            self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
            request: ModelRequest,
            handler: Callable[[ModelRequest], ModelResponse],
        ) -> ModelCallResult:
            prompt = cast("str", func(request))
            request.system_prompt = prompt
            return handler(request)

        async def async_wrapped_from_sync(
            self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
            request: ModelRequest,
            handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
        ) -> ModelCallResult:
            # Delegate to sync function
            prompt = cast("str", func(request))
            request.system_prompt = prompt
            return await handler(request)

        middleware_name = cast("str", getattr(func, "__name__", "DynamicPromptMiddleware"))

        return type(
            middleware_name,
            (AgentMiddleware,),
            {
                "state_schema": AgentState,
                "tools": [],
                "wrap_model_call": wrapped,
                "awrap_model_call": async_wrapped_from_sync,
            },
        )()

    if func is not None:
        return decorator(func)
    return decorator


@overload
def wrap_model_call(
    func: _CallableReturningModelResponse[StateT, ContextT],
) -> AgentMiddleware[StateT, ContextT]: ...


@overload
def wrap_model_call(
    func: None = None,
    *,
    state_schema: type[StateT] | None = None,
    tools: list[BaseTool] | None = None,
    name: str | None = None,
) -> Callable[
    [_CallableReturningModelResponse[StateT, ContextT]],
    AgentMiddleware[StateT, ContextT],
]: ...


def wrap_model_call(
    func: _CallableReturningModelResponse[StateT, ContextT] | None = None,
    *,
    state_schema: type[StateT] | None = None,
    tools: list[BaseTool] | None = None,
    name: str | None = None,
) -> (
    Callable[
        [_CallableReturningModelResponse[StateT, ContextT]],
        AgentMiddleware[StateT, ContextT],
    ]
    | AgentMiddleware[StateT, ContextT]
):
    """함수로부터 `wrap_model_call` 훅을 사용하여 미들웨어를 생성합니다.

    핸들러 콜백이 있는 함수를 모델 호출을 가로채고, 재시도 로직을 구현하고,
    오류를 처리하고, 응답을 재작성할 수 있는 미들웨어로 변환합니다.

    Args:
        func: handler(request)를 호출하여 모델을 실행하고 `ModelResponse` 또는
            `AIMessage`를 반환하는 (request, handler)를 받는 함수.
            요청에는 상태와 런타임이 포함됩니다.
        state_schema: 커스텀 상태 스키마. 기본값은 `AgentState`.
        tools: 이 미들웨어에 등록할 추가 도구.
        name: 미들웨어 클래스 이름. 기본값은 함수 이름.

    Returns:
        func가 제공되면 `AgentMiddleware` 인스턴스, 그렇지 않으면 데코레이터.

    Examples:
        기본 재시도 로직:
        ```python
        @wrap_model_call
        def retry_on_error(request, handler):
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    return handler(request)
                except Exception:
                    if attempt == max_retries - 1:
                        raise
        ```

        모델 폴백:
        ```python
        @wrap_model_call
        def fallback_model(request, handler):
            # 기본 모델 시도
            try:
                return handler(request)
            except Exception:
                pass

            # 폴백 모델 시도
            request.model = fallback_model_instance
            return handler(request)
        ```

        응답 콘텐츠 재작성 (전체 ModelResponse):
        ```python
        @wrap_model_call
        def uppercase_responses(request, handler):
            response = handler(request)
            ai_msg = response.result[0]
            return ModelResponse(
                result=[AIMessage(content=ai_msg.content.upper())],
                structured_response=response.structured_response,
            )
        ```

        간단한 AIMessage 반환 (자동 변환):
        ```python
        @wrap_model_call
        def simple_response(request, handler):
            # AIMessage는 자동으로 ModelResponse로 변환됩니다
            return AIMessage(content="Simple response")
        ```
    """

    def decorator(
        func: _CallableReturningModelResponse[StateT, ContextT],
    ) -> AgentMiddleware[StateT, ContextT]:
        is_async = iscoroutinefunction(func)

        if is_async:

            async def async_wrapped(
                self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
                request: ModelRequest,
                handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
            ) -> ModelCallResult:
                return await func(request, handler)  # type: ignore[misc, arg-type]

            middleware_name = name or cast(
                "str", getattr(func, "__name__", "WrapModelCallMiddleware")
            )

            return type(
                middleware_name,
                (AgentMiddleware,),
                {
                    "state_schema": state_schema or AgentState,
                    "tools": tools or [],
                    "awrap_model_call": async_wrapped,
                },
            )()

        def wrapped(
            self: AgentMiddleware[StateT, ContextT],  # noqa: ARG001
            request: ModelRequest,
            handler: Callable[[ModelRequest], ModelResponse],
        ) -> ModelCallResult:
            return func(request, handler)

        middleware_name = name or cast("str", getattr(func, "__name__", "WrapModelCallMiddleware"))

        return type(
            middleware_name,
            (AgentMiddleware,),
            {
                "state_schema": state_schema or AgentState,
                "tools": tools or [],
                "wrap_model_call": wrapped,
            },
        )()

    if func is not None:
        return decorator(func)
    return decorator


@overload
def wrap_tool_call(
    func: _CallableReturningToolResponse,
) -> AgentMiddleware: ...


@overload
def wrap_tool_call(
    func: None = None,
    *,
    tools: list[BaseTool] | None = None,
    name: str | None = None,
) -> Callable[
    [_CallableReturningToolResponse],
    AgentMiddleware,
]: ...


def wrap_tool_call(
    func: _CallableReturningToolResponse | None = None,
    *,
    tools: list[BaseTool] | None = None,
    name: str | None = None,
) -> (
    Callable[
        [_CallableReturningToolResponse],
        AgentMiddleware,
    ]
    | AgentMiddleware
):
    """함수로부터 `wrap_tool_call` 훅을 사용하여 미들웨어를 생성합니다.

    핸들러 콜백이 있는 함수를 도구 호출을 가로채고, 재시도 로직을 구현하고,
    실행을 모니터링하고, 응답을 수정할 수 있는 미들웨어로 변환합니다.

    Args:
        func: handler(request)를 호출하여 도구를 실행하고 최종 `ToolMessage` 또는
            `Command`를 반환하는 (request, handler)를 받는 함수.
            동기 또는 비동기일 수 있습니다.
        tools: 이 미들웨어에 등록할 추가 도구.
        name: 미들웨어 클래스 이름. 기본값은 함수 이름.

    Returns:
        func가 제공되면 `AgentMiddleware` 인스턴스, 그렇지 않으면 데코레이터.

    Examples:
        재시도 로직:
        ```python
        @wrap_tool_call
        def retry_on_error(request, handler):
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    return handler(request)
                except Exception:
                    if attempt == max_retries - 1:
                        raise
        ```

        비동기 재시도 로직:
        ```python
        @wrap_tool_call
        async def async_retry(request, handler):
            for attempt in range(3):
                try:
                    return await handler(request)
                except Exception:
                    if attempt == 2:
                        raise
        ```

        요청 수정:
        ```python
        @wrap_tool_call
        def modify_args(request, handler):
            request.tool_call["args"]["value"] *= 2
            return handler(request)
        ```

        캐시된 결과로 단락:
        ```python
        @wrap_tool_call
        def with_cache(request, handler):
            if cached := get_cache(request):
                return ToolMessage(content=cached, tool_call_id=request.tool_call["id"])
            result = handler(request)
            save_cache(request, result)
            return result
        ```
    """

    def decorator(
        func: _CallableReturningToolResponse,
    ) -> AgentMiddleware:
        is_async = iscoroutinefunction(func)

        if is_async:

            async def async_wrapped(
                self: AgentMiddleware,  # noqa: ARG001
                request: ToolCallRequest,
                handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
            ) -> ToolMessage | Command:
                return await func(request, handler)  # type: ignore[arg-type,misc]

            middleware_name = name or cast(
                "str", getattr(func, "__name__", "WrapToolCallMiddleware")
            )

            return type(
                middleware_name,
                (AgentMiddleware,),
                {
                    "state_schema": AgentState,
                    "tools": tools or [],
                    "awrap_tool_call": async_wrapped,
                },
            )()

        def wrapped(
            self: AgentMiddleware,  # noqa: ARG001
            request: ToolCallRequest,
            handler: Callable[[ToolCallRequest], ToolMessage | Command],
        ) -> ToolMessage | Command:
            return func(request, handler)

        middleware_name = name or cast("str", getattr(func, "__name__", "WrapToolCallMiddleware"))

        return type(
            middleware_name,
            (AgentMiddleware,),
            {
                "state_schema": AgentState,
                "tools": tools or [],
                "wrap_tool_call": wrapped,
            },
        )()

    if func is not None:
        return decorator(func)
    return decorator
