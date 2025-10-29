"""미들웨어를 지원하는 에이전트를 생성하기 위한 에이전트 팩토리입니다."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Annotated, Any, cast, get_args, get_origin, get_type_hints

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph._internal._runnable import RunnableCallable
from langgraph.constants import END, START
from langgraph.graph.state import StateGraph
from langgraph.runtime import Runtime  # noqa: TC002
from langgraph.types import Command, Send
from langgraph.typing import ContextT  # noqa: TC002
from typing_extensions import NotRequired, Required, TypedDict, TypeVar

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    JumpTo,
    ModelRequest,
    ModelResponse,
    OmitFromSchema,
    _InputAgentState,
    _OutputAgentState,
)
from langchain.agents.structured_output import (
    AutoStrategy,
    MultipleStructuredOutputsError,
    OutputToolBinding,
    ProviderStrategy,
    ProviderStrategyBinding,
    ResponseFormat,
    StructuredOutputValidationError,
    ToolStrategy,
)
from langchain.chat_models import init_chat_model
from langchain.tools.tool_node import ToolCallWithContext, _ToolNode

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from langchain_core.runnables import Runnable
    from langgraph.cache.base import BaseCache
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.store.base import BaseStore
    from langgraph.types import Checkpointer

    from langchain.tools.tool_node import ToolCallRequest, ToolCallWrapper

STRUCTURED_OUTPUT_ERROR_TEMPLATE = "오류: {error}\n 실수를 수정해주세요."

ResponseT = TypeVar("ResponseT")


def _normalize_to_model_response(result: ModelResponse | AIMessage) -> ModelResponse:
    """미들웨어의 반환 값을 ModelResponse로 정규화합니다."""
    if isinstance(result, AIMessage):
        return ModelResponse(result=[result], structured_response=None)
    return result


def _chain_model_call_handlers(
    handlers: Sequence[
        Callable[
            [ModelRequest, Callable[[ModelRequest], ModelResponse]],
            ModelResponse | AIMessage,
        ]
    ],
) -> (
    Callable[
        [ModelRequest, Callable[[ModelRequest], ModelResponse]],
        ModelResponse,
    ]
    | None
):
    """여러 wrap_model_call 핸들러를 하나의 미들웨어 스택으로 결합합니다.

    핸들러를 결합하여 리스트의 첫 번째가 가장 바깥쪽 레이어가 되도록 합니다. 각 핸들러는
    내부 레이어를 실행하기 위한 핸들러 콜백을 받습니다.

    Args:
        handlers: 핸들러 리스트. 첫 번째 핸들러가 나머지 모든 핸들러를 감쌉니다.

    Returns:
        결합된 핸들러, 또는 handlers가 비어있으면 `None`을 반환합니다.

    Example:
        ```python
        # handlers=[auth, retry]는 auth가 retry를 감싸는 것을 의미합니다
        # 흐름: auth가 retry를 호출하고, retry가 기본 핸들러를 호출합니다
        def auth(req, state, runtime, handler):
            try:
                return handler(req)
            except UnauthorizedError:
                refresh_token()
                return handler(req)


        def retry(req, state, runtime, handler):
            for attempt in range(3):
                try:
                    return handler(req)
                except Exception:
                    if attempt == 2:
                        raise


        handler = _chain_model_call_handlers([auth, retry])
        ```
    """
    if not handlers:
        return None

    if len(handlers) == 1:
        # 단일 핸들러 - 출력을 정규화하기 위해 래핑
        single_handler = handlers[0]

        def normalized_single(
            request: ModelRequest,
            handler: Callable[[ModelRequest], ModelResponse],
        ) -> ModelResponse:
            result = single_handler(request, handler)
            return _normalize_to_model_response(result)

        return normalized_single

    def compose_two(
        outer: Callable[
            [ModelRequest, Callable[[ModelRequest], ModelResponse]],
            ModelResponse | AIMessage,
        ],
        inner: Callable[
            [ModelRequest, Callable[[ModelRequest], ModelResponse]],
            ModelResponse | AIMessage,
        ],
    ) -> Callable[
        [ModelRequest, Callable[[ModelRequest], ModelResponse]],
        ModelResponse,
    ]:
        """outer가 inner를 감싸는 방식으로 두 핸들러를 결합합니다."""

        def composed(
            request: ModelRequest,
            handler: Callable[[ModelRequest], ModelResponse],
        ) -> ModelResponse:
            # 기본 핸들러로 inner를 호출하고 정규화하는 래퍼를 생성합니다
            def inner_handler(req: ModelRequest) -> ModelResponse:
                inner_result = inner(req, handler)
                return _normalize_to_model_response(inner_result)

            # 래핑된 inner를 핸들러로 사용하여 outer를 호출하고 정규화합니다
            outer_result = outer(request, inner_handler)
            return _normalize_to_model_response(outer_result)

        return composed

    # 오른쪽에서 왼쪽으로 결합: outer(inner(innermost(handler)))
    result = handlers[-1]
    for handler in reversed(handlers[:-1]):
        result = compose_two(handler, result)

    # 최종 반환 타입이 정확히 ModelResponse가 되도록 래핑합니다
    def final_normalized(
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        # result는 ModelResponse | AIMessage를 반환하는 것으로 타입이 지정되지만 compose_two가 정규화합니다
        final_result = result(request, handler)
        return _normalize_to_model_response(final_result)

    return final_normalized


def _chain_async_model_call_handlers(
    handlers: Sequence[
        Callable[
            [ModelRequest, Callable[[ModelRequest], Awaitable[ModelResponse]]],
            Awaitable[ModelResponse | AIMessage],
        ]
    ],
) -> (
    Callable[
        [ModelRequest, Callable[[ModelRequest], Awaitable[ModelResponse]]],
        Awaitable[ModelResponse],
    ]
    | None
):
    """여러 비동기 `wrap_model_call` 핸들러를 하나의 미들웨어 스택으로 결합합니다.

    Args:
        handlers: 비동기 핸들러 리스트. 첫 번째 핸들러가 나머지 모든 핸들러를 감쌉니다.

    Returns:
        결합된 비동기 핸들러, 또는 handlers가 비어있으면 `None`을 반환합니다.
    """
    if not handlers:
        return None

    if len(handlers) == 1:
        # 단일 핸들러 - 출력을 정규화하기 위해 래핑
        single_handler = handlers[0]

        async def normalized_single(
            request: ModelRequest,
            handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
        ) -> ModelResponse:
            result = await single_handler(request, handler)
            return _normalize_to_model_response(result)

        return normalized_single

    def compose_two(
        outer: Callable[
            [ModelRequest, Callable[[ModelRequest], Awaitable[ModelResponse]]],
            Awaitable[ModelResponse | AIMessage],
        ],
        inner: Callable[
            [ModelRequest, Callable[[ModelRequest], Awaitable[ModelResponse]]],
            Awaitable[ModelResponse | AIMessage],
        ],
    ) -> Callable[
        [ModelRequest, Callable[[ModelRequest], Awaitable[ModelResponse]]],
        Awaitable[ModelResponse],
    ]:
        """outer가 inner를 감싸는 방식으로 두 비동기 핸들러를 결합합니다."""

        async def composed(
            request: ModelRequest,
            handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
        ) -> ModelResponse:
            # 기본 핸들러로 inner를 호출하고 정규화하는 래퍼를 생성합니다
            async def inner_handler(req: ModelRequest) -> ModelResponse:
                inner_result = await inner(req, handler)
                return _normalize_to_model_response(inner_result)

            # 래핑된 inner를 핸들러로 사용하여 outer를 호출하고 정규화합니다
            outer_result = await outer(request, inner_handler)
            return _normalize_to_model_response(outer_result)

        return composed

    # 오른쪽에서 왼쪽으로 결합: outer(inner(innermost(handler)))
    result = handlers[-1]
    for handler in reversed(handlers[:-1]):
        result = compose_two(handler, result)

    # 최종 반환 타입이 정확히 ModelResponse가 되도록 래핑합니다
    async def final_normalized(
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        # result는 ModelResponse | AIMessage를 반환하는 것으로 타입이 지정되지만 compose_two가 정규화합니다
        final_result = await result(request, handler)
        return _normalize_to_model_response(final_result)

    return final_normalized


def _resolve_schema(schemas: set[type], schema_name: str, omit_flag: str | None = None) -> type:
    """스키마를 병합하고 선택적으로 `OmitFromSchema` 어노테이션을 존중하여 스키마를 해석합니다.

    Args:
        schemas: 병합할 스키마 타입 리스트
        schema_name: 생성될 `TypedDict`의 이름
        omit_flag: 지정된 경우, 이 플래그가 설정된 필드를 생략합니다 (`'input'` 또는
            `'output'`)
    """
    all_annotations = {}

    for schema in schemas:
        hints = get_type_hints(schema, include_extras=True)

        for field_name, field_type in hints.items():
            should_omit = False

            if omit_flag:
                # 어노테이션 메타데이터에서 생략 여부를 확인합니다
                metadata = _extract_metadata(field_type)
                for meta in metadata:
                    if isinstance(meta, OmitFromSchema) and getattr(meta, omit_flag) is True:
                        should_omit = True
                        break

            if not should_omit:
                all_annotations[field_name] = field_type

    return TypedDict(schema_name, all_annotations)  # type: ignore[operator]


def _extract_metadata(type_: type) -> list:
    """Required/NotRequired 및 Annotated 래퍼를 처리하여 필드 타입에서 메타데이터를 추출합니다."""
    # Required[Annotated[...]] 또는 NotRequired[Annotated[...]]를 처리합니다
    if get_origin(type_) in (Required, NotRequired):
        inner_type = get_args(type_)[0]
        if get_origin(inner_type) is Annotated:
            return list(get_args(inner_type)[1:])

    # 직접 Annotated[...]를 처리합니다
    elif get_origin(type_) is Annotated:
        return list(get_args(type_)[1:])

    return []


def _get_can_jump_to(middleware: AgentMiddleware[Any, Any], hook_name: str) -> list[JumpTo]:
    """동기 또는 비동기 훅 메서드로부터 `can_jump_to` 리스트를 가져옵니다.

    Args:
        middleware: 검사할 미들웨어 인스턴스
        hook_name: 훅의 이름 (`'before_model'` 또는 `'after_model'`)

    Returns:
        점프 대상 리스트, 설정되지 않은 경우 빈 리스트를 반환합니다.
    """
    # 비교를 위해 기본 클래스 메서드를 가져옵니다
    base_sync_method = getattr(AgentMiddleware, hook_name, None)
    base_async_method = getattr(AgentMiddleware, f"a{hook_name}", None)

    # 동기 메서드를 먼저 시도합니다 - 기본 클래스에서 재정의된 경우에만
    sync_method = getattr(middleware.__class__, hook_name, None)
    if (
        sync_method
        and sync_method is not base_sync_method
        and hasattr(sync_method, "__can_jump_to__")
    ):
        return sync_method.__can_jump_to__

    # 비동기 메서드를 시도합니다 - 기본 클래스에서 재정의된 경우에만
    async_method = getattr(middleware.__class__, f"a{hook_name}", None)
    if (
        async_method
        and async_method is not base_async_method
        and hasattr(async_method, "__can_jump_to__")
    ):
        return async_method.__can_jump_to__

    return []


def _supports_provider_strategy(model: str | BaseChatModel) -> bool:
    """모델이 제공자별 구조화된 출력을 지원하는지 확인합니다.

    Args:
        model: 모델 이름 문자열 또는 `BaseChatModel` 인스턴스

    Returns:
        모델이 제공자별 구조화된 출력을 지원하면 `True`, 그렇지 않으면 `False`를 반환합니다.
    """
    model_name: str | None = None
    if isinstance(model, str):
        model_name = model
    elif isinstance(model, BaseChatModel):
        model_name = getattr(model, "model_name", None)

    return (
        "grok" in model_name.lower()
        or any(part in model_name for part in ["gpt-5", "gpt-4.1", "gpt-oss", "o3-pro", "o3-mini"])
        if model_name
        else False
    )


def _handle_structured_output_error(
    exception: Exception,
    response_format: ResponseFormat,
) -> tuple[bool, str]:
    """구조화된 출력 오류를 처리합니다. `(should_retry, retry_tool_message)`를 반환합니다."""
    if not isinstance(response_format, ToolStrategy):
        return False, ""

    handle_errors = response_format.handle_errors

    if handle_errors is False:
        return False, ""
    if handle_errors is True:
        return True, STRUCTURED_OUTPUT_ERROR_TEMPLATE.format(error=str(exception))
    if isinstance(handle_errors, str):
        return True, handle_errors
    if isinstance(handle_errors, type) and issubclass(handle_errors, Exception):
        if isinstance(exception, handle_errors):
            return True, STRUCTURED_OUTPUT_ERROR_TEMPLATE.format(error=str(exception))
        return False, ""
    if isinstance(handle_errors, tuple):
        if any(isinstance(exception, exc_type) for exc_type in handle_errors):
            return True, STRUCTURED_OUTPUT_ERROR_TEMPLATE.format(error=str(exception))
        return False, ""
    if callable(handle_errors):
        # type narrowing not working appropriately w/ callable check, can fix later
        return True, handle_errors(exception)  # type: ignore[return-value,call-arg]
    return False, ""


def _chain_tool_call_wrappers(
    wrappers: Sequence[ToolCallWrapper],
) -> ToolCallWrapper | None:
    """래퍼를 미들웨어 스택으로 결합합니다 (첫 번째 = 가장 바깥쪽).

    Args:
        wrappers: 미들웨어 순서대로 정렬된 래퍼

    Returns:
        결합된 래퍼, 또는 비어있으면 `None`을 반환합니다.

    Example:
        wrapper = _chain_tool_call_wrappers([auth, cache, retry])
        # 요청 흐름: auth -> cache -> retry -> tool
        # 응답 흐름: tool -> retry -> cache -> auth
    """
    if not wrappers:
        return None

    if len(wrappers) == 1:
        return wrappers[0]

    def compose_two(outer: ToolCallWrapper, inner: ToolCallWrapper) -> ToolCallWrapper:
        """outer가 inner를 감싸는 방식으로 두 래퍼를 결합합니다."""

        def composed(
            request: ToolCallRequest,
            execute: Callable[[ToolCallRequest], ToolMessage | Command],
        ) -> ToolMessage | Command:
            # 원본 execute로 inner를 호출하는 callable을 생성합니다
            def call_inner(req: ToolCallRequest) -> ToolMessage | Command:
                return inner(req, execute)

            # Outer는 call_inner를 여러 번 호출할 수 있습니다
            return outer(request, call_inner)

        return composed

    # 모든 래퍼를 연결합니다: first -> second -> ... -> last
    result = wrappers[-1]
    for wrapper in reversed(wrappers[:-1]):
        result = compose_two(wrapper, result)

    return result


def _chain_async_tool_call_wrappers(
    wrappers: Sequence[
        Callable[
            [ToolCallRequest, Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]],
            Awaitable[ToolMessage | Command],
        ]
    ],
) -> (
    Callable[
        [ToolCallRequest, Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]],
        Awaitable[ToolMessage | Command],
    ]
    | None
):
    """비동기 래퍼를 미들웨어 스택으로 결합합니다 (첫 번째 = 가장 바깥쪽).

    Args:
        wrappers: 미들웨어 순서대로 정렬된 비동기 래퍼

    Returns:
        결합된 비동기 래퍼, 또는 비어있으면 `None`을 반환합니다.
    """
    if not wrappers:
        return None

    if len(wrappers) == 1:
        return wrappers[0]

    def compose_two(
        outer: Callable[
            [ToolCallRequest, Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]],
            Awaitable[ToolMessage | Command],
        ],
        inner: Callable[
            [ToolCallRequest, Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]],
            Awaitable[ToolMessage | Command],
        ],
    ) -> Callable[
        [ToolCallRequest, Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]],
        Awaitable[ToolMessage | Command],
    ]:
        """outer가 inner를 감싸는 방식으로 두 비동기 래퍼를 결합합니다."""

        async def composed(
            request: ToolCallRequest,
            execute: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
        ) -> ToolMessage | Command:
            # 원본 execute로 inner를 호출하는 비동기 callable을 생성합니다
            async def call_inner(req: ToolCallRequest) -> ToolMessage | Command:
                return await inner(req, execute)

            # Outer는 call_inner를 여러 번 호출할 수 있습니다
            return await outer(request, call_inner)

        return composed

    # 모든 래퍼를 연결합니다: first -> second -> ... -> last
    result = wrappers[-1]
    for wrapper in reversed(wrappers[:-1]):
        result = compose_two(wrapper, result)

    return result


def create_agent(  # noqa: PLR0915
    model: str | BaseChatModel,
    tools: Sequence[BaseTool | Callable | dict[str, Any]] | None = None,
    *,
    system_prompt: str | None = None,
    middleware: Sequence[AgentMiddleware[AgentState[ResponseT], ContextT]] = (),
    response_format: ResponseFormat[ResponseT] | type[ResponseT] | None = None,
    state_schema: type[AgentState[ResponseT]] | None = None,
    context_schema: type[ContextT] | None = None,
    checkpointer: Checkpointer | None = None,
    store: BaseStore | None = None,
    interrupt_before: list[str] | None = None,
    interrupt_after: list[str] | None = None,
    debug: bool = False,
    name: str | None = None,
    cache: BaseCache | None = None,
) -> CompiledStateGraph[
    AgentState[ResponseT], ContextT, _InputAgentState, _OutputAgentState[ResponseT]
]:
    """중단 조건이 충족될 때까지 반복적으로 도구를 호출하는 에이전트 그래프를 생성합니다.

    `create_agent` 사용에 대한 자세한 내용은
    [에이전트](https://docs.langchain.com/oss/python/langchain/agents) 문서를 참조하세요.

    Args:
        model: 에이전트가 사용할 언어 모델. 문자열 식별자
            (예: `"openai:gpt-4"`) 또는 채팅 모델 인스턴스 (예: `ChatOpenAI()`)를 사용할 수 있습니다.
            지원되는 모델 문자열의 전체 목록은
            [`init_chat_model`][langchain.chat_models.init_chat_model(model_provider)]를 참조하세요.
        tools: 도구, `dict`, 또는 `Callable`의 리스트. `None` 또는 빈 리스트인 경우,
            에이전트는 도구 호출 루프 없이 모델 노드로만 구성됩니다.
        system_prompt: LLM을 위한 선택적 시스템 프롬프트. 프롬프트는
            `SystemMessage`로 변환되어 메시지 리스트의 맨 앞에 추가됩니다.
        middleware: 에이전트에 적용할 미들웨어 인스턴스의 시퀀스.
            미들웨어는 다양한 단계에서 에이전트 동작을 가로채고 수정할 수 있습니다.
        response_format: 구조화된 응답을 위한 선택적 설정.
            `ToolStrategy`, `ProviderStrategy`, 또는 Pydantic 모델 클래스를 사용할 수 있습니다.
            제공되면 에이전트는 대화 흐름 중에 구조화된 출력을 처리합니다.
            원시 스키마는 모델 기능에 따라 적절한 전략으로 래핑됩니다.
        state_schema: `AgentState`를 확장하는 선택적 `TypedDict` 스키마.
            제공되면 이 스키마는 미들웨어 상태 스키마와 병합하기 위한 기본
            스키마로 `AgentState` 대신 사용됩니다. 이를 통해 사용자가
            사용자 정의 미들웨어를 만들지 않고도 커스텀 상태 필드를 추가할 수 있습니다.
            일반적으로는 관련 확장을 해당 훅/도구에 한정하기 위해
            미들웨어를 통한 state_schema 확장을 사용하는 것이 권장됩니다.
            스키마는 `AgentState[ResponseT]`의 서브클래스여야 합니다.
        context_schema: 런타임 컨텍스트를 위한 선택적 스키마.
        checkpointer: 선택적 체크포인트 저장 객체. 단일 스레드
            (예: 단일 대화)에 대한 그래프 상태(예: 채팅 메모리)를 유지하는 데 사용됩니다.
        store: 선택적 저장소 객체. 여러 스레드
            (예: 여러 대화/사용자)에 걸쳐 데이터를 유지하는 데 사용됩니다.
        interrupt_before: 중단할 노드 이름의 선택적 리스트 (노드 실행 전).
            작업을 수행하기 전에 사용자 확인이나 기타 중단을 추가하려는 경우 유용합니다.
        interrupt_after: 중단할 노드 이름의 선택적 리스트 (노드 실행 후).
            직접 반환하거나 출력에 대한 추가 처리를 실행하려는 경우 유용합니다.
        debug: 그래프 실행에 대한 상세 로깅을 활성화할지 여부. 활성화되면
            에이전트 런타임 동안 각 노드 실행, 상태 업데이트,
            전환에 대한 세부 정보를 출력합니다. 미들웨어 동작을 디버깅하고
            에이전트 실행 흐름을 이해하는 데 유용합니다.
        name: `CompiledStateGraph`의 선택적 이름.
            이 이름은 에이전트 그래프를 다른 그래프에 서브그래프 노드로 추가할 때
            자동으로 사용됩니다 - 멀티 에이전트 시스템 구축에 특히 유용합니다.
        cache: 그래프 실행 캐싱을 활성화하기 위한 선택적 `BaseCache` 인스턴스.

    Returns:
        채팅 상호작용에 사용할 수 있는 컴파일된 `StateGraph`.

    에이전트 노드는 메시지 리스트로 언어 모델을 호출합니다 (시스템 프롬프트 적용 후).
    결과 `AIMessage`에 `tool_calls`가 포함되어 있으면 그래프는 도구를 호출합니다.
    도구 노드는 도구를 실행하고 응답을 `ToolMessage` 객체로 메시지 리스트에 추가합니다.
    그런 다음 에이전트 노드는 언어 모델을 다시 호출합니다. 이 프로세스는
    응답에 더 이상 `tool_calls`가 없을 때까지 반복됩니다.
    그런 다음 에이전트는 전체 메시지 리스트를 반환합니다.

    Example:
        ```python
        from langchain.agents import create_agent


        def check_weather(location: str) -> str:
            '''지정된 위치의 날씨 예보를 반환합니다.'''
            return f"{location}은(는) 항상 맑습니다"


        graph = create_agent(
            model="anthropic:claude-sonnet-4-5",
            tools=[check_weather],
            system_prompt="당신은 유용한 어시스턴트입니다",
        )
        inputs = {"messages": [{"role": "user", "content": "샌프란시스코의 날씨는 어때?"}]}
        for chunk in graph.stream(inputs, stream_mode="updates"):
            print(chunk)
        ```
    """
    # 채팅 모델을 초기화합니다
    if isinstance(model, str):
        model = init_chat_model(model)

    # tools가 None이거나 비어있는 경우를 처리합니다
    if tools is None:
        tools = []

    # 응답 형식을 변환하고 구조화된 출력 도구를 설정합니다
    # 원시 스키마는 자동 감지 의도를 보존하기 위해 AutoStrategy로 래핑됩니다.
    # AutoStrategy는 에이전트 생성 중에 도구를 계산하기 위해 미리 ToolStrategy로 변환되지만,
    # 나중에 모델 기능에 따라 ProviderStrategy로 대체될 수 있습니다.
    initial_response_format: ToolStrategy | ProviderStrategy | AutoStrategy | None
    if response_format is None:
        initial_response_format = None
    elif isinstance(response_format, (ToolStrategy, ProviderStrategy)):
        # 명시적으로 요청된 전략을 보존합니다
        initial_response_format = response_format
    elif isinstance(response_format, AutoStrategy):
        # AutoStrategy가 제공됨 - 나중에 자동 감지를 위해 보존합니다
        initial_response_format = response_format
    else:
        # 원시 스키마 - 자동 감지를 활성화하기 위해 AutoStrategy로 래핑합니다
        initial_response_format = AutoStrategy(schema=response_format)

    # AutoStrategy의 경우, 도구를 미리 설정하기 위해 ToolStrategy로 변환합니다
    # (나중에 모델에 따라 ProviderStrategy로 대체될 수 있음)
    tool_strategy_for_setup: ToolStrategy | None = None
    if isinstance(initial_response_format, AutoStrategy):
        tool_strategy_for_setup = ToolStrategy(schema=initial_response_format.schema)
    elif isinstance(initial_response_format, ToolStrategy):
        tool_strategy_for_setup = initial_response_format

    structured_output_tools: dict[str, OutputToolBinding] = {}
    if tool_strategy_for_setup:
        for response_schema in tool_strategy_for_setup.schema_specs:
            structured_tool_info = OutputToolBinding.from_schema_spec(response_schema)
            structured_output_tools[structured_tool_info.tool.name] = structured_tool_info
    middleware_tools = [t for m in middleware for t in getattr(m, "tools", [])]

    # wrap_tool_call 또는 awrap_tool_call 훅이 있는 미들웨어를 수집합니다
    # 미들웨어가 실행 경로를 지원하지 않을 때 NotImplementedError가 발생하도록
    # 두 구현 중 하나라도 있는 미들웨어를 포함합니다
    middleware_w_wrap_tool_call = [
        m
        for m in middleware
        if m.__class__.wrap_tool_call is not AgentMiddleware.wrap_tool_call
        or m.__class__.awrap_tool_call is not AgentMiddleware.awrap_tool_call
    ]

    # 모든 wrap_tool_call 핸들러를 하나의 결합된 핸들러로 연결합니다
    wrap_tool_call_wrapper = None
    if middleware_w_wrap_tool_call:
        wrappers = [m.wrap_tool_call for m in middleware_w_wrap_tool_call]
        wrap_tool_call_wrapper = _chain_tool_call_wrappers(wrappers)

    # awrap_tool_call 또는 wrap_tool_call 훅이 있는 미들웨어를 수집합니다
    # 미들웨어가 실행 경로를 지원하지 않을 때 NotImplementedError가 발생하도록
    # 두 구현 중 하나라도 있는 미들웨어를 포함합니다
    middleware_w_awrap_tool_call = [
        m
        for m in middleware
        if m.__class__.awrap_tool_call is not AgentMiddleware.awrap_tool_call
        or m.__class__.wrap_tool_call is not AgentMiddleware.wrap_tool_call
    ]

    # 모든 awrap_tool_call 핸들러를 하나의 결합된 비동기 핸들러로 연결합니다
    awrap_tool_call_wrapper = None
    if middleware_w_awrap_tool_call:
        async_wrappers = [m.awrap_tool_call for m in middleware_w_awrap_tool_call]
        awrap_tool_call_wrapper = _chain_async_tool_call_wrappers(async_wrappers)

    # 도구를 설정합니다
    tool_node: _ToolNode | None = None
    # 내장 제공자 도구(dict 형식)와 일반 도구(BaseTool/callables)를 추출합니다
    built_in_tools = [t for t in tools if isinstance(t, dict)]
    regular_tools = [t for t in tools if not isinstance(t, dict)]

    # 클라이언트 측에서 실행해야 하는 도구(ToolNode에 있어야 함)
    available_tools = middleware_tools + regular_tools

    # 클라이언트 측 도구가 있는 경우에만 ToolNode를 생성합니다
    tool_node = (
        _ToolNode(
            tools=available_tools,
            wrap_tool_call=wrap_tool_call_wrapper,
            awrap_tool_call=awrap_tool_call_wrapper,
        )
        if available_tools
        else None
    )

    # ModelRequest 초기화를 위한 기본 도구
    # ToolNode에서 변환된 BaseTool 인스턴스를 사용합니다(원시 callables가 아님)
    # 내장 도구와 변환된 도구를 포함합니다(미들웨어에 의해 동적으로 변경될 수 있음)
    # 구조화된 도구는 포함되지 않습니다 - response_format에 따라 동적으로 추가됩니다
    if tool_node:
        default_tools = list(tool_node.tools_by_name.values()) + built_in_tools
    else:
        default_tools = list(built_in_tools)

    # 미들웨어를 검증합니다
    assert len({m.name for m in middleware}) == len(middleware), (  # noqa: S101
        "중복된 미들웨어 인스턴스를 제거해주세요."
    )
    middleware_w_before_agent = [
        m
        for m in middleware
        if m.__class__.before_agent is not AgentMiddleware.before_agent
        or m.__class__.abefore_agent is not AgentMiddleware.abefore_agent
    ]
    middleware_w_before_model = [
        m
        for m in middleware
        if m.__class__.before_model is not AgentMiddleware.before_model
        or m.__class__.abefore_model is not AgentMiddleware.abefore_model
    ]
    middleware_w_after_model = [
        m
        for m in middleware
        if m.__class__.after_model is not AgentMiddleware.after_model
        or m.__class__.aafter_model is not AgentMiddleware.aafter_model
    ]
    middleware_w_after_agent = [
        m
        for m in middleware
        if m.__class__.after_agent is not AgentMiddleware.after_agent
        or m.__class__.aafter_agent is not AgentMiddleware.aafter_agent
    ]
    # wrap_model_call 또는 awrap_model_call 훅이 있는 미들웨어를 수집합니다
    # 미들웨어가 실행 경로를 지원하지 않을 때 NotImplementedError가 발생하도록
    # 두 구현 중 하나라도 있는 미들웨어를 포함합니다
    middleware_w_wrap_model_call = [
        m
        for m in middleware
        if m.__class__.wrap_model_call is not AgentMiddleware.wrap_model_call
        or m.__class__.awrap_model_call is not AgentMiddleware.awrap_model_call
    ]
    # awrap_model_call 또는 wrap_model_call 훅이 있는 미들웨어를 수집합니다
    # 미들웨어가 실행 경로를 지원하지 않을 때 NotImplementedError가 발생하도록
    # 두 구현 중 하나라도 있는 미들웨어를 포함합니다
    middleware_w_awrap_model_call = [
        m
        for m in middleware
        if m.__class__.awrap_model_call is not AgentMiddleware.awrap_model_call
        or m.__class__.wrap_model_call is not AgentMiddleware.wrap_model_call
    ]

    # wrap_model_call 핸들러를 하나의 미들웨어 스택으로 결합합니다 (동기)
    wrap_model_call_handler = None
    if middleware_w_wrap_model_call:
        sync_handlers = [m.wrap_model_call for m in middleware_w_wrap_model_call]
        wrap_model_call_handler = _chain_model_call_handlers(sync_handlers)

    # awrap_model_call 핸들러를 하나의 미들웨어 스택으로 결합합니다 (비동기)
    awrap_model_call_handler = None
    if middleware_w_awrap_model_call:
        async_handlers = [m.awrap_model_call for m in middleware_w_awrap_model_call]
        awrap_model_call_handler = _chain_async_model_call_handlers(async_handlers)

    state_schemas = {m.state_schema for m in middleware}
    # 제공된 state_schema가 있으면 사용하고, 그렇지 않으면 기본 AgentState를 사용합니다
    base_state = state_schema if state_schema is not None else AgentState
    state_schemas.add(base_state)

    resolved_state_schema = _resolve_schema(state_schemas, "StateSchema", None)
    input_schema = _resolve_schema(state_schemas, "InputSchema", "input")
    output_schema = _resolve_schema(state_schemas, "OutputSchema", "output")

    # 그래프를 생성하고 노드를 추가합니다
    graph: StateGraph[
        AgentState[ResponseT], ContextT, _InputAgentState, _OutputAgentState[ResponseT]
    ] = StateGraph(
        state_schema=resolved_state_schema,
        input_schema=input_schema,
        output_schema=output_schema,
        context_schema=context_schema,
    )

    def _handle_model_output(
        output: AIMessage, effective_response_format: ResponseFormat | None
    ) -> dict[str, Any]:
        """구조화된 응답을 포함한 모델 출력을 처리합니다.

        Args:
            output: 모델로부터의 AI 메시지 출력
            effective_response_format: 실제로 사용된 전략
                (자동 감지된 경우 초기 값과 다를 수 있음)
        """
        # 제공자 전략으로 구조화된 출력을 처리합니다
        if isinstance(effective_response_format, ProviderStrategy):
            if not output.tool_calls:
                provider_strategy_binding = ProviderStrategyBinding.from_schema_spec(
                    effective_response_format.schema_spec
                )
                structured_response = provider_strategy_binding.parse(output)
                return {"messages": [output], "structured_response": structured_response}
            return {"messages": [output]}

        # 도구 전략으로 구조화된 출력을 처리합니다
        if (
            isinstance(effective_response_format, ToolStrategy)
            and isinstance(output, AIMessage)
            and output.tool_calls
        ):
            structured_tool_calls = [
                tc for tc in output.tool_calls if tc["name"] in structured_output_tools
            ]

            if structured_tool_calls:
                exception: Exception | None = None
                if len(structured_tool_calls) > 1:
                    # 여러 구조화된 출력 오류를 처리합니다
                    tool_names = [tc["name"] for tc in structured_tool_calls]
                    exception = MultipleStructuredOutputsError(tool_names)
                    should_retry, error_message = _handle_structured_output_error(
                        exception, effective_response_format
                    )
                    if not should_retry:
                        raise exception

                    # 오류 메시지를 추가하고 재시도합니다
                    tool_messages = [
                        ToolMessage(
                            content=error_message,
                            tool_call_id=tc["id"],
                            name=tc["name"],
                        )
                        for tc in structured_tool_calls
                    ]
                    return {"messages": [output, *tool_messages]}

                # 단일 구조화된 출력을 처리합니다
                tool_call = structured_tool_calls[0]
                try:
                    structured_tool_binding = structured_output_tools[tool_call["name"]]
                    structured_response = structured_tool_binding.parse(tool_call["args"])

                    tool_message_content = (
                        effective_response_format.tool_message_content
                        if effective_response_format.tool_message_content
                        else f"구조화된 응답을 반환합니다: {structured_response}"
                    )

                    return {
                        "messages": [
                            output,
                            ToolMessage(
                                content=tool_message_content,
                                tool_call_id=tool_call["id"],
                                name=tool_call["name"],
                            ),
                        ],
                        "structured_response": structured_response,
                    }
                except Exception as exc:  # noqa: BLE001
                    exception = StructuredOutputValidationError(tool_call["name"], exc)
                    should_retry, error_message = _handle_structured_output_error(
                        exception, effective_response_format
                    )
                    if not should_retry:
                        raise exception

                    return {
                        "messages": [
                            output,
                            ToolMessage(
                                content=error_message,
                                tool_call_id=tool_call["id"],
                                name=tool_call["name"],
                            ),
                        ],
                    }

        return {"messages": [output]}

    def _get_bound_model(request: ModelRequest) -> tuple[Runnable, ResponseFormat | None]:
        """적절한 도구 바인딩이 적용된 모델을 가져옵니다.

        필요한 경우 모델 기능에 따라 전략을 자동 감지합니다.

        Args:
            request: 모델, 도구, 응답 형식을 포함하는 모델 요청

        Returns:
            `(bound_model, effective_response_format)` 튜플, 여기서
            `effective_response_format`는 실제로 사용된 전략입니다 (자동 감지된 경우
            초기 값과 다를 수 있음).
        """
        # tool_node에 존재해야 하는 클라이언트 측 도구만 검증합니다
        # ToolNode에서 사용 가능한 클라이언트 측 도구의 맵을 구축합니다
        # (이미 callables를 변환한 상태)
        available_tools_by_name = {}
        if tool_node:
            available_tools_by_name = tool_node.tools_by_name.copy()

        # 요청된 도구 중 알 수 없는 클라이언트 측 도구가 있는지 확인합니다
        unknown_tool_names = []
        for t in request.tools:
            # BaseTool 인스턴스만 검증합니다 (내장 dict 도구는 건너뜁니다)
            if isinstance(t, dict):
                continue
            if isinstance(t, BaseTool) and t.name not in available_tools_by_name:
                unknown_tool_names.append(t.name)

        if unknown_tool_names:
            available_tool_names = sorted(available_tools_by_name.keys())
            msg = (
                f"미들웨어가 알 수 없는 도구 이름을 반환했습니다: {unknown_tool_names}\n\n"
                f"사용 가능한 클라이언트 측 도구: {available_tool_names}\n\n"
                "이 문제를 해결하려면:\n"
                "1. create_agent()의 'tools' 매개변수를 통해 도구가 전달되었는지 확인하세요\n"
                "2. 도구가 있는 사용자 정의 미들웨어를 사용하는 경우, "
                "middleware.tools 속성을 통해 등록되었는지 확인하세요\n"
                "3. ModelRequest.tools의 도구 이름이 "
                "실제 tool.name 값과 일치하는지 확인하세요\n"
                "참고: 내장 제공자 도구(dict 형식)는 동적으로 추가할 수 있습니다."
            )
            raise ValueError(msg)

        # 효과적인 응답 형식을 결정합니다 (필요한 경우 자동 감지)
        effective_response_format: ResponseFormat | None
        if isinstance(request.response_format, AutoStrategy):
            # 사용자가 AutoStrategy를 통해 원시 스키마를 제공 - 모델 기반으로 최상의 전략을 자동 감지
            if _supports_provider_strategy(request.model):
                # 모델이 제공자 전략을 지원함 - 사용
                effective_response_format = ProviderStrategy(schema=request.response_format.schema)
            else:
                # 모델이 제공자 전략을 지원하지 않음 - ToolStrategy 사용
                effective_response_format = ToolStrategy(schema=request.response_format.schema)
        else:
            # 사용자가 명시적으로 전략을 지정 - 보존
            effective_response_format = request.response_format

        # 구조화된 출력 도구를 포함한 최종 도구 리스트를 구축합니다
        # request.tools는 이제 BaseTool 인스턴스(callables에서 변환됨)와
        # dict(내장 도구)만 포함합니다
        final_tools = list(request.tools)
        if isinstance(effective_response_format, ToolStrategy):
            # 최종 도구 리스트에 구조화된 출력 도구를 추가합니다
            structured_tools = [info.tool for info in structured_output_tools.values()]
            final_tools.extend(structured_tools)

        # 효과적인 응답 형식에 따라 모델을 바인딩합니다
        if isinstance(effective_response_format, ProviderStrategy):
            # 제공자별 구조화된 출력을 사용합니다
            kwargs = effective_response_format.to_model_kwargs()
            return (
                request.model.bind_tools(
                    final_tools, strict=True, **kwargs, **request.model_settings
                ),
                effective_response_format,
            )

        if isinstance(effective_response_format, ToolStrategy):
            # 현재 구현에서는 구조화된 출력에 사용되는 도구가
            # 응답 형식의 일부로 에이전트를 생성할 때 미리 선언되어야 합니다.
            # 미들웨어는 ToolStrategy를 사용할 때 응답 형식을 원래 구조화된 도구의
            # 하위 집합으로 변경할 수 있지만,
            # 미리 선언되지 않은 새 구조화된 도구를 추가할 수는 없습니다.
            # 출력 바인딩을 계산합니다
            for tc in effective_response_format.schema_specs:
                if tc.name not in structured_output_tools:
                    msg = (
                        f"ToolStrategy가 도구 '{tc.name}'를 지정하지만 "
                        "에이전트를 생성할 때 원래 응답 형식에서 "
                        "선언되지 않았습니다."
                    )
                    raise ValueError(msg)

            # 구조화된 출력 도구가 있으면 도구 사용을 강제합니다
            tool_choice = "any" if structured_output_tools else request.tool_choice
            return (
                request.model.bind_tools(
                    final_tools, tool_choice=tool_choice, **request.model_settings
                ),
                effective_response_format,
            )

        # 구조화된 출력 없음 - 표준 모델 바인딩
        if final_tools:
            return (
                request.model.bind_tools(
                    final_tools, tool_choice=request.tool_choice, **request.model_settings
                ),
                None,
            )
        return request.model.bind(**request.model_settings), None

    def _execute_model_sync(request: ModelRequest) -> ModelResponse:
        """모델을 실행하고 응답을 반환합니다.

        `wrap_model_call` 핸들러로 래핑된 핵심 모델 실행 로직입니다.
        모델 호출 중 발생하는 모든 예외를 발생시킵니다.
        """
        # 바인딩된 모델을 가져옵니다 (필요한 경우 자동 감지 포함)
        model_, effective_response_format = _get_bound_model(request)
        messages = request.messages
        if request.system_prompt:
            messages = [SystemMessage(request.system_prompt), *messages]

        output = model_.invoke(messages)

        # 모델 출력을 처리하여 messages와 structured_response를 가져옵니다
        handled_output = _handle_model_output(output, effective_response_format)
        messages_list = handled_output["messages"]
        structured_response = handled_output.get("structured_response")

        return ModelResponse(
            result=messages_list,
            structured_response=structured_response,
        )

    def model_node(state: AgentState, runtime: Runtime[ContextT]) -> dict[str, Any]:
        """순차적 미들웨어 처리를 사용하는 동기 모델 요청 핸들러입니다."""
        request = ModelRequest(
            model=model,
            tools=default_tools,
            system_prompt=system_prompt,
            response_format=initial_response_format,
            messages=state["messages"],
            tool_choice=None,
            state=state,
            runtime=runtime,
        )

        if wrap_model_call_handler is None:
            # 핸들러 없음 - 직접 실행
            response = _execute_model_sync(request)
        else:
            # 기본 핸들러로 결합된 핸들러를 호출합니다
            response = wrap_model_call_handler(request, _execute_model_sync)

        # ModelResponse에서 상태 업데이트를 추출합니다
        state_updates = {"messages": response.result}
        if response.structured_response is not None:
            state_updates["structured_response"] = response.structured_response

        return state_updates

    async def _execute_model_async(request: ModelRequest) -> ModelResponse:
        """모델을 비동기적으로 실행하고 응답을 반환합니다.

        `wrap_model_call` 핸들러로 래핑된 핵심 비동기 모델 실행 로직입니다.

        모델 호출 중 발생하는 모든 예외를 발생시킵니다.
        """
        # 바인딩된 모델을 가져옵니다 (필요한 경우 자동 감지 포함)
        model_, effective_response_format = _get_bound_model(request)
        messages = request.messages
        if request.system_prompt:
            messages = [SystemMessage(request.system_prompt), *messages]

        output = await model_.ainvoke(messages)

        # 모델 출력을 처리하여 messages와 structured_response를 가져옵니다
        handled_output = _handle_model_output(output, effective_response_format)
        messages_list = handled_output["messages"]
        structured_response = handled_output.get("structured_response")

        return ModelResponse(
            result=messages_list,
            structured_response=structured_response,
        )

    async def amodel_node(state: AgentState, runtime: Runtime[ContextT]) -> dict[str, Any]:
        """순차적 미들웨어 처리를 사용하는 비동기 모델 요청 핸들러입니다."""
        request = ModelRequest(
            model=model,
            tools=default_tools,
            system_prompt=system_prompt,
            response_format=initial_response_format,
            messages=state["messages"],
            tool_choice=None,
            state=state,
            runtime=runtime,
        )

        if awrap_model_call_handler is None:
            # 비동기 핸들러 없음 - 직접 실행
            response = await _execute_model_async(request)
        else:
            # 기본 핸들러로 결합된 비동기 핸들러를 호출합니다
            response = await awrap_model_call_handler(request, _execute_model_async)

        # ModelResponse에서 상태 업데이트를 추출합니다
        state_updates = {"messages": response.result}
        if response.structured_response is not None:
            state_updates["structured_response"] = response.structured_response

        return state_updates

    # 모델 기능에 따라 동기 또는 비동기를 사용합니다
    graph.add_node("model", RunnableCallable(model_node, amodel_node, trace=False))

    # 도구가 있는 경우에만 tools 노드를 추가합니다
    if tool_node is not None:
        graph.add_node("tools", tool_node)

    # 미들웨어 노드를 추가합니다
    for m in middleware:
        if (
            m.__class__.before_agent is not AgentMiddleware.before_agent
            or m.__class__.abefore_agent is not AgentMiddleware.abefore_agent
        ):
            # 동기와 비동기 모두를 지원하기 위해 RunnableCallable을 사용합니다
            # 시그니처 충돌을 피하기 위해 재정의되지 않은 경우 동기에는 None을 전달합니다
            sync_before_agent = (
                m.before_agent
                if m.__class__.before_agent is not AgentMiddleware.before_agent
                else None
            )
            async_before_agent = (
                m.abefore_agent
                if m.__class__.abefore_agent is not AgentMiddleware.abefore_agent
                else None
            )
            before_agent_node = RunnableCallable(sync_before_agent, async_before_agent, trace=False)
            graph.add_node(
                f"{m.name}.before_agent", before_agent_node, input_schema=resolved_state_schema
            )

        if (
            m.__class__.before_model is not AgentMiddleware.before_model
            or m.__class__.abefore_model is not AgentMiddleware.abefore_model
        ):
            # 동기와 비동기 모두를 지원하기 위해 RunnableCallable을 사용합니다
            # 시그니처 충돌을 피하기 위해 재정의되지 않은 경우 동기에는 None을 전달합니다
            sync_before = (
                m.before_model
                if m.__class__.before_model is not AgentMiddleware.before_model
                else None
            )
            async_before = (
                m.abefore_model
                if m.__class__.abefore_model is not AgentMiddleware.abefore_model
                else None
            )
            before_node = RunnableCallable(sync_before, async_before, trace=False)
            graph.add_node(
                f"{m.name}.before_model", before_node, input_schema=resolved_state_schema
            )

        if (
            m.__class__.after_model is not AgentMiddleware.after_model
            or m.__class__.aafter_model is not AgentMiddleware.aafter_model
        ):
            # 동기와 비동기 모두를 지원하기 위해 RunnableCallable을 사용합니다
            # 시그니처 충돌을 피하기 위해 재정의되지 않은 경우 동기에는 None을 전달합니다
            sync_after = (
                m.after_model
                if m.__class__.after_model is not AgentMiddleware.after_model
                else None
            )
            async_after = (
                m.aafter_model
                if m.__class__.aafter_model is not AgentMiddleware.aafter_model
                else None
            )
            after_node = RunnableCallable(sync_after, async_after, trace=False)
            graph.add_node(f"{m.name}.after_model", after_node, input_schema=resolved_state_schema)

        if (
            m.__class__.after_agent is not AgentMiddleware.after_agent
            or m.__class__.aafter_agent is not AgentMiddleware.aafter_agent
        ):
            # 동기와 비동기 모두를 지원하기 위해 RunnableCallable을 사용합니다
            # 시그니처 충돌을 피하기 위해 재정의되지 않은 경우 동기에는 None을 전달합니다
            sync_after_agent = (
                m.after_agent
                if m.__class__.after_agent is not AgentMiddleware.after_agent
                else None
            )
            async_after_agent = (
                m.aafter_agent
                if m.__class__.aafter_agent is not AgentMiddleware.aafter_agent
                else None
            )
            after_agent_node = RunnableCallable(sync_after_agent, async_after_agent, trace=False)
            graph.add_node(
                f"{m.name}.after_agent", after_agent_node, input_schema=resolved_state_schema
            )

    # 진입 노드를 결정합니다 (시작 시 한 번 실행): before_agent -> before_model -> model
    if middleware_w_before_agent:
        entry_node = f"{middleware_w_before_agent[0].name}.before_agent"
    elif middleware_w_before_model:
        entry_node = f"{middleware_w_before_model[0].name}.before_model"
    else:
        entry_node = "model"

    # 루프 진입 노드를 결정합니다 (에이전트 루프의 시작, before_agent 제외)
    # 도구가 다음 반복을 위해 다시 루프백하는 지점입니다
    if middleware_w_before_model:
        loop_entry_node = f"{middleware_w_before_model[0].name}.before_model"
    else:
        loop_entry_node = "model"

    # 루프 종료 노드를 결정합니다 (각 반복의 끝, 여러 번 실행될 수 있음)
    # after_model 또는 model이지만, after_agent는 아닙니다
    if middleware_w_after_model:
        loop_exit_node = f"{middleware_w_after_model[0].name}.after_model"
    else:
        loop_exit_node = "model"

    # 종료 노드를 결정합니다 (끝에서 한 번 실행): after_agent 또는 END
    if middleware_w_after_agent:
        exit_node = f"{middleware_w_after_agent[-1].name}.after_agent"
    else:
        exit_node = END

    graph.add_edge(START, entry_node)
    # 도구가 존재하는 경우에만 조건부 엣지를 추가합니다
    if tool_node is not None:
        # 도구 중 return_direct=True가 있거나
        # 구조화된 출력 도구가 있는 경우에만 destinations에 exit_node를 포함합니다
        tools_to_model_destinations = [loop_entry_node]
        if (
            any(tool.return_direct for tool in tool_node.tools_by_name.values())
            or structured_output_tools
        ):
            tools_to_model_destinations.append(exit_node)

        graph.add_conditional_edges(
            "tools",
            _make_tools_to_model_edge(
                tool_node=tool_node,
                model_destination=loop_entry_node,
                structured_output_tools=structured_output_tools,
                end_destination=exit_node,
            ),
            tools_to_model_destinations,
        )

        # 기본 destinations는 tools와 exit_node입니다
        # 다음 경우에 edge destinations에 loop_entry 노드를 추가합니다:
        # - after model 훅이 있는 경우 -- jump_to를 모델로 허용하여
        #   인위적으로 주입된 도구 메시지를 처리 (예: HITL)
        # - response format이 있는 경우 -- 구조화된 출력 도구 호출을
        #   재생성하기 위해 모델로 점프할 수 있도록 허용
        model_to_tools_destinations = ["tools", exit_node]
        if response_format or loop_exit_node != "model":
            model_to_tools_destinations.append(loop_entry_node)

        graph.add_conditional_edges(
            loop_exit_node,
            _make_model_to_tools_edge(
                model_destination=loop_entry_node,
                structured_output_tools=structured_output_tools,
                end_destination=exit_node,
            ),
            model_to_tools_destinations,
        )
    elif len(structured_output_tools) > 0:
        graph.add_conditional_edges(
            loop_exit_node,
            _make_model_to_model_edge(
                model_destination=loop_entry_node,
                end_destination=exit_node,
            ),
            [loop_entry_node, exit_node],
        )
    elif loop_exit_node == "model":
        # 도구가 없고 after_model도 없으면 exit_node로 직접 이동합니다
        graph.add_edge(loop_exit_node, exit_node)
    # 도구는 없지만 after_model이 있음 - after_model을 exit_node에 연결합니다
    else:
        _add_middleware_edge(
            graph,
            name=f"{middleware_w_after_model[0].name}.after_model",
            default_destination=exit_node,
            model_destination=loop_entry_node,
            end_destination=exit_node,
            can_jump_to=_get_can_jump_to(middleware_w_after_model[0], "after_model"),
        )

    # before_agent 미들웨어 엣지를 추가합니다
    if middleware_w_before_agent:
        for m1, m2 in itertools.pairwise(middleware_w_before_agent):
            _add_middleware_edge(
                graph,
                name=f"{m1.name}.before_agent",
                default_destination=f"{m2.name}.before_agent",
                model_destination=loop_entry_node,
                end_destination=exit_node,
                can_jump_to=_get_can_jump_to(m1, "before_agent"),
            )
        # 마지막 before_agent를 loop_entry_node에 연결합니다 (before_model 또는 model)
        _add_middleware_edge(
            graph,
            name=f"{middleware_w_before_agent[-1].name}.before_agent",
            default_destination=loop_entry_node,
            model_destination=loop_entry_node,
            end_destination=exit_node,
            can_jump_to=_get_can_jump_to(middleware_w_before_agent[-1], "before_agent"),
        )

    # before_model 미들웨어 엣지를 추가합니다
    if middleware_w_before_model:
        for m1, m2 in itertools.pairwise(middleware_w_before_model):
            _add_middleware_edge(
                graph,
                name=f"{m1.name}.before_model",
                default_destination=f"{m2.name}.before_model",
                model_destination=loop_entry_node,
                end_destination=exit_node,
                can_jump_to=_get_can_jump_to(m1, "before_model"),
            )
        # 마지막 before_model 이후에 모델로 직접 이동합니다
        _add_middleware_edge(
            graph,
            name=f"{middleware_w_before_model[-1].name}.before_model",
            default_destination="model",
            model_destination=loop_entry_node,
            end_destination=exit_node,
            can_jump_to=_get_can_jump_to(middleware_w_before_model[-1], "before_model"),
        )

    # after_model 미들웨어 엣지를 추가합니다
    if middleware_w_after_model:
        graph.add_edge("model", f"{middleware_w_after_model[-1].name}.after_model")
        for idx in range(len(middleware_w_after_model) - 1, 0, -1):
            m1 = middleware_w_after_model[idx]
            m2 = middleware_w_after_model[idx - 1]
            _add_middleware_edge(
                graph,
                name=f"{m1.name}.after_model",
                default_destination=f"{m2.name}.after_model",
                model_destination=loop_entry_node,
                end_destination=exit_node,
                can_jump_to=_get_can_jump_to(m1, "after_model"),
            )
        # 참고: after_model에서 after_agent/END로의 연결은 위의
        # 조건부 엣지 섹션에서 처리됩니다

    # after_agent 미들웨어 엣지를 추가합니다
    if middleware_w_after_agent:
        # after_agent 미들웨어를 연결합니다 (END 전 맨 마지막에 한 번 실행)
        for idx in range(len(middleware_w_after_agent) - 1, 0, -1):
            m1 = middleware_w_after_agent[idx]
            m2 = middleware_w_after_agent[idx - 1]
            _add_middleware_edge(
                graph,
                name=f"{m1.name}.after_agent",
                default_destination=f"{m2.name}.after_agent",
                model_destination=loop_entry_node,
                end_destination=exit_node,
                can_jump_to=_get_can_jump_to(m1, "after_agent"),
            )

        # 마지막 after_agent를 END에 연결합니다
        _add_middleware_edge(
            graph,
            name=f"{middleware_w_after_agent[0].name}.after_agent",
            default_destination=END,
            model_destination=loop_entry_node,
            end_destination=exit_node,
            can_jump_to=_get_can_jump_to(middleware_w_after_agent[0], "after_agent"),
        )

    return graph.compile(
        checkpointer=checkpointer,
        store=store,
        interrupt_before=interrupt_before,
        interrupt_after=interrupt_after,
        debug=debug,
        name=name,
        cache=cache,
    )


def _resolve_jump(
    jump_to: JumpTo | None,
    *,
    model_destination: str,
    end_destination: str,
) -> str | None:
    if jump_to == "model":
        return model_destination
    if jump_to == "end":
        return end_destination
    if jump_to == "tools":
        return "tools"
    return None


def _fetch_last_ai_and_tool_messages(
    messages: list[AnyMessage],
) -> tuple[AIMessage, list[ToolMessage]]:
    last_ai_index: int
    last_ai_message: AIMessage

    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], AIMessage):
            last_ai_index = i
            last_ai_message = cast("AIMessage", messages[i])
            break

    tool_messages = [m for m in messages[last_ai_index + 1 :] if isinstance(m, ToolMessage)]
    return last_ai_message, tool_messages


def _make_model_to_tools_edge(
    *,
    model_destination: str,
    structured_output_tools: dict[str, OutputToolBinding],
    end_destination: str,
) -> Callable[[dict[str, Any]], str | list[Send] | None]:
    def model_to_tools(
        state: dict[str, Any],
    ) -> str | list[Send] | None:
        # 1. 우선순위: 상태에 명시적인 jump_to가 있으면 사용합니다
        if jump_to := state.get("jump_to"):
            return _resolve_jump(
                jump_to,
                model_destination=model_destination,
                end_destination=end_destination,
            )

        last_ai_message, tool_messages = _fetch_last_ai_and_tool_messages(state["messages"])
        tool_message_ids = [m.tool_call_id for m in tool_messages]

        # 2. 종료 조건: 모델이 도구를 호출하지 않았습니다
        # 이것은 에이전트 루프의 전형적인 종료 조건입니다
        if len(last_ai_message.tool_calls) == 0:
            return end_destination

        pending_tool_calls = [
            c
            for c in last_ai_message.tool_calls
            if c["id"] not in tool_message_ids and c["name"] not in structured_output_tools
        ]

        # 3. 도구 실행: 대기 중인 도구 호출이 있으면 도구 노드로 이동합니다
        if pending_tool_calls:
            return [
                Send(
                    "tools",
                    ToolCallWithContext(
                        __type="tool_call_with_context",
                        tool_call=tool_call,
                        state=state,
                    ),
                )
                for tool_call in pending_tool_calls
            ]

        # 4. 종료 조건: 구조화된 응답이 있으면 루프를 종료합니다
        if "structured_response" in state:
            return end_destination

        # 5. 엣지 케이스: AIMessage에 도구 호출이 있지만 대기 중인 도구 호출이 없습니다
        # 이는 인위적인 도구 메시지가 주입되었음을 시사합니다. 모델 노드로 이동합니다
        return model_destination

    return model_to_tools


def _make_model_to_model_edge(
    *,
    model_destination: str,
    end_destination: str,
) -> Callable[[dict[str, Any]], str | list[Send] | None]:
    def model_to_model(
        state: dict[str, Any],
    ) -> str | list[Send] | None:
        # 1. 우선순위: 미들웨어로부터의 명시적인 jump_to 지시를 확인합니다
        if jump_to := state.get("jump_to"):
            return _resolve_jump(
                jump_to,
                model_destination=model_destination,
                end_destination=end_destination,
            )

        # 2. 종료 조건: 구조화된 응답이 생성되었습니다
        if "structured_response" in state:
            return end_destination

        # 3. 기본값: 루프를 계속합니다. 구조화된 출력 생성에 문제가 있었을 수 있으므로
        #     재시도가 필요합니다
        return model_destination

    return model_to_model


def _make_tools_to_model_edge(
    *,
    tool_node: _ToolNode,
    model_destination: str,
    structured_output_tools: dict[str, OutputToolBinding],
    end_destination: str,
) -> Callable[[dict[str, Any]], str | None]:
    def tools_to_model(state: dict[str, Any]) -> str | None:
        last_ai_message, tool_messages = _fetch_last_ai_and_tool_messages(state["messages"])

        # 1. 종료 조건: 실행된 모든 도구가 return_direct=True를 가집니다
        # 클라이언트 측 도구로만 필터링합니다 (제공자 도구는 tool_node에 없음)
        client_side_tool_calls = [
            c for c in last_ai_message.tool_calls if c["name"] in tool_node.tools_by_name
        ]
        if client_side_tool_calls and all(
            tool_node.tools_by_name[c["name"]].return_direct for c in client_side_tool_calls
        ):
            return end_destination

        # 2. 종료 조건: 구조화된 출력 도구가 실행되었습니다
        if any(t.name in structured_output_tools for t in tool_messages):
            return end_destination

        # 3. 기본값: 루프를 계속합니다
        #    도구 실행이 성공적으로 완료되었으므로 모델로 돌아가
        #    도구 결과를 처리하고 다음 작업을 결정할 수 있도록 합니다.
        return model_destination

    return tools_to_model


def _add_middleware_edge(
    graph: StateGraph[
        AgentState[ResponseT], ContextT, _InputAgentState, _OutputAgentState[ResponseT]
    ],
    *,
    name: str,
    default_destination: str,
    model_destination: str,
    end_destination: str,
    can_jump_to: list[JumpTo] | None,
) -> None:
    """미들웨어 노드를 위한 엣지를 그래프에 추가합니다.

    Args:
        graph: 엣지를 추가할 그래프
        name: 미들웨어 노드의 이름
        default_destination: 엣지의 기본 목적지
        model_destination: 모델로 가는 엣지의 목적지
        end_destination: 종료로 가는 엣지의 목적지
        can_jump_to: 엣지의 조건부 점프 가능한 목적지
    """
    if can_jump_to:

        def jump_edge(state: dict[str, Any]) -> str:
            return (
                _resolve_jump(
                    state.get("jump_to"),
                    model_destination=model_destination,
                    end_destination=end_destination,
                )
                or default_destination
            )

        destinations = [default_destination]

        if "end" in can_jump_to:
            destinations.append(end_destination)
        if "tools" in can_jump_to:
            destinations.append("tools")
        if "model" in can_jump_to and name != model_destination:
            destinations.append(model_destination)

        graph.add_conditional_edges(name, jump_edge, destinations)

    else:
        graph.add_edge(name, default_destination)


__all__ = [
    "create_agent",
]
