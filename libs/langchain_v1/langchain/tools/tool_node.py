"""LangGraph 워크플로를 위한 도구 실행 노드입니다.

이 모듈은 LangGraph에서 도구를 실행하기 위한 사전 구축된 기능을 제공합니다.

도구는 모델이 외부 시스템, API, 데이터베이스와 상호 작용하거나 계산을 수행하기 위해
호출할 수 있는 함수입니다.

이 모듈은 다음을 위한 디자인 패턴을 구현합니다:
- 효율성을 위한 여러 도구 호출의 병렬 실행
- 사용자 정의 가능한 오류 메시지를 사용한 강력한 오류 처리
- 그래프 상태에 액세스해야 하는 도구를 위한 상태 주입
- 영구 스토리지가 필요한 도구를 위한 스토어 주입
- 고급 제어 흐름을 위한 명령 기반 상태 업데이트

주요 구성 요소:
    `ToolNode`: LangGraph 워크플로에서 도구를 실행하기 위한 메인 클래스
    `InjectedState`: 그래프 상태를 도구에 주입하기 위한 어노테이션
    `InjectedStore`: 영구 스토어를 도구에 주입하기 위한 어노테이션
    `tools_condition`: 도구 호출을 기반으로 조건부 라우팅을 위한 유틸리티 함수

일반적인 사용법:
    ```python
    from langchain_core.tools import tool
    from langchain.tools import ToolNode


    @tool
    def my_tool(x: int) -> str:
        return f"Result: {x}"


    tool_node = ToolNode([my_tool])
    ```
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Generic,
    Literal,
    TypedDict,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    RemoveMessage,
    ToolCall,
    ToolMessage,
    convert_to_messages,
)
from langchain_core.runnables.config import (
    RunnableConfig,
    get_config_list,
    get_executor_for_config,
)
from langchain_core.tools import BaseTool, InjectedToolArg
from langchain_core.tools import tool as create_tool
from langchain_core.tools.base import (
    TOOL_MESSAGE_BLOCK_TYPES,
    ToolException,
    _DirectlyInjectedToolArg,
    get_all_basemodel_annotations,
)
from langgraph._internal._runnable import RunnableCallable
from langgraph.errors import GraphBubbleUp
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.store.base import BaseStore  # noqa: TC002
from langgraph.types import Command, Send, StreamWriter
from pydantic import BaseModel, ValidationError
from typing_extensions import TypeVar, Unpack

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langgraph.runtime import Runtime
    from pydantic_core import ErrorDetails

# right now we use a dict as the default, can change this to AgentState, but depends
# on if this lives in LangChain or LangGraph... ideally would have some typed
# messages key
StateT = TypeVar("StateT", default=dict)
ContextT = TypeVar("ContextT", default=None)

INVALID_TOOL_NAME_ERROR_TEMPLATE = (
    "Error: {requested_tool} is not a valid tool, try one of [{available_tools}]."
)
TOOL_CALL_ERROR_TEMPLATE = "Error: {error}\n Please fix your mistakes."
TOOL_EXECUTION_ERROR_TEMPLATE = (
    "Error executing tool '{tool_name}' with kwargs {tool_kwargs} with error:\n"
    " {error}\n"
    " Please fix the error and try again."
)
TOOL_INVOCATION_ERROR_TEMPLATE = (
    "Error invoking tool '{tool_name}' with kwargs {tool_kwargs} with error:\n"
    " {error}\n"
    " Please fix the error and try again."
)


class _ToolCallRequestOverrides(TypedDict, total=False):
    """Possible overrides for ToolCallRequest.override() method."""

    tool_call: ToolCall


@dataclass()
class ToolCallRequest:
    """도구 호출 인터셉터에 전달되는 도구 실행 요청입니다.

    Attributes:
        tool_call: 모델 출력의 name, args 및 id가 포함된 도구 호출 딕셔너리입니다.
        tool: 호출할 BaseTool 인스턴스이거나, `ToolNode`에 등록되지 않은 경우 None입니다.
            tool이 `None`인 경우 인터셉터는 검증 없이 요청을 처리할 수 있습니다. 인터셉터가
            `execute()`를 호출하면 검증이 발생하고 등록되지 않은 도구에 대해 오류가 발생합니다.
        state: 에이전트 상태(`dict`, `list` 또는 `BaseModel`)입니다.
        runtime: LangGraph 런타임 컨텍스트(선택 사항, 그래프 외부인 경우 `None`)입니다.
    """

    tool_call: ToolCall
    tool: BaseTool | None
    state: Any
    runtime: ToolRuntime

    def override(self, **overrides: Unpack[_ToolCallRequestOverrides]) -> ToolCallRequest:
        """주어진 재정의로 요청을 새 요청으로 교체합니다.

        지정된 속성이 교체된 새 `ToolCallRequest` 인스턴스를 반환합니다.
        이는 불변 패턴을 따르며 원래 요청은 변경되지 않습니다.

        Args:
            **overrides: 재정의할 속성에 대한 키워드 인수입니다. 지원되는 키:
                - tool_call: name, args 및 id가 포함된 도구 호출 딕셔너리

        Returns:
            지정된 재정의가 적용된 새 ToolCallRequest 인스턴스입니다.

        Examples:
            ```python
            # 원본을 변경하지 않고 도구 호출 인수 수정
            modified_call = {**request.tool_call, "args": {"value": 10}}
            new_request = request.override(tool_call=modified_call)

            # 여러 속성 재정의
            new_request = request.override(tool_call=modified_call, state=new_state)
            ```
        """
        return replace(self, **overrides)


ToolCallWrapper = Callable[
    [ToolCallRequest, Callable[[ToolCallRequest], ToolMessage | Command]],
    ToolMessage | Command,
]
"""다중 호출 지원을 사용한 도구 호출 실행을 위한 래퍼입니다.

래퍼가 받는 것:
    request: tool_call, tool, state 및 runtime이 포함된 ToolCallRequest입니다.
    execute: 도구를 실행하는 Callable(여러 번 호출 가능)입니다.

Returns:
    ToolMessage 또는 Command(최종 결과)입니다.

execute callable은 재시도 로직을 위해 여러 번 호출될 수 있으며,
매번 잠재적으로 수정된 요청과 함께 호출됩니다. execute에 대한 각 호출은
독립적이며 상태를 저장하지 않습니다.

!!! note
    `create_agent`의 미들웨어를 구현할 때는 더 나은 타입 안전성을 위해
    적절하게 타입이 지정된 state 매개변수를 제공하는
    `AgentMiddleware.wrap_tool_call`을 사용하세요.

Examples:
    통과(한 번 실행):

    def handler(request, execute):
        return execute(request)

    실행 전 요청 수정:

    ```python
    def handler(request, execute):
        request.tool_call["args"]["value"] *= 2
        return execute(request)
    ```

    오류 시 재시도(여러 번 실행):

    ```python
    def handler(request, execute):
        for attempt in range(3):
            try:
                result = execute(request)
                if is_valid(result):
                    return result
            except Exception:
                if attempt == 2:
                    raise
        return result
    ```

    응답 기반 조건부 재시도:

    ```python
    def handler(request, execute):
        for attempt in range(3):
            result = execute(request)
            if isinstance(result, ToolMessage) and result.status != "error":
                return result
            if attempt < 2:
                continue
            return result
    ```

    execute를 호출하지 않고 캐시/단락:

    ```python
    def handler(request, execute):
        if cached := get_cache(request):
            return ToolMessage(content=cached, tool_call_id=request.tool_call["id"])
        result = execute(request)
        save_cache(request, result)
        return result
    ```
"""

AsyncToolCallWrapper = Callable[
    [ToolCallRequest, Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]],
    Awaitable[ToolMessage | Command],
]
"""다중 호출 지원을 사용한 도구 호출 실행을 위한 비동기 래퍼입니다."""


class ToolCallWithContext(TypedDict):
    """그래프 상태를 위한 추가 컨텍스트가 있는 ToolCall입니다.

    이것은 Send API를 사용하여 디스패치할 때 추가 컨텍스트(예: 상태)가 있는
    도구 호출을 `ToolNode`가 수락할 수 있도록 돕기 위한 내부 데이터 구조입니다.

    Send API는 create_agent에서 도구 호출을 병렬로 배포하고 그래프 실행이
    무기한 일시 중지될 수 있는 인간 개입 루프 워크플로를 지원하는 데 사용됩니다.
    """

    tool_call: ToolCall
    __type: Literal["tool_call_with_context"]
    """페이로드를 매개변수화하기 위한 타입입니다.

    일반 사용자 상태와의 잠재적인 이름 충돌에 대비하여 "__"를 접두사로 사용합니다.
    """
    state: Any
    """추가 컨텍스트로 제공되는 상태입니다."""


def msg_content_output(output: Any) -> str | list[dict]:
    """도구 출력을 `ToolMessage` 내용 형식으로 변환합니다.

    `str`, `list[dict]`(내용 블록) 및 임의의 객체를 처리하며, JSON 직렬화를
    시도하고 str()로 대체합니다.

    Args:
        output: 모든 타입의 도구 실행 출력입니다.

    Returns:
        `ToolMessage.content`에 적합한 문자열 또는 내용 블록 목록입니다.
    """
    if isinstance(output, str) or (
        isinstance(output, list)
        and all(isinstance(x, dict) and x.get("type") in TOOL_MESSAGE_BLOCK_TYPES for x in output)
    ):
        return output
    # Technically a list of strings is also valid message content, but it's
    # not currently well tested that all chat models support this.
    # And for backwards compatibility we want to make sure we don't break
    # any existing ToolNode usage.
    try:
        return json.dumps(output, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        return str(output)


class ToolInvocationError(ToolException):
    """잘못된 인수로 인해 도구를 호출하는 동안 오류가 발생했습니다.

    이 예외는 `ToolNode`를 사용하여 도구를 호출할 때만 발생합니다!
    """

    def __init__(
        self,
        tool_name: str,
        source: ValidationError,
        tool_kwargs: dict[str, Any],
        filtered_errors: list[ErrorDetails] | None = None,
    ) -> None:
        """ToolInvocationError를 초기화합니다.

        Args:
            tool_name: 실패한 도구의 이름입니다.
            source: 발생한 예외입니다.
            tool_kwargs: 도구에 전달된 키워드 인수입니다.
            filtered_errors: 주입된 인수를 제외한 필터링된 검증 오류의 선택적 목록입니다.
        """
        # Format error display based on filtered errors if provided
        if filtered_errors is not None:
            # Manually format the filtered errors without URLs or fancy formatting
            error_str_parts = []
            for error in filtered_errors:
                loc_str = ".".join(str(loc) for loc in error.get("loc", ()))
                msg = error.get("msg", "Unknown error")
                error_str_parts.append(f"{loc_str}: {msg}")
            error_display_str = "\n".join(error_str_parts)
        else:
            error_display_str = str(source)

        self.message = TOOL_INVOCATION_ERROR_TEMPLATE.format(
            tool_name=tool_name, tool_kwargs=tool_kwargs, error=error_display_str
        )
        self.tool_name = tool_name
        self.tool_kwargs = tool_kwargs
        self.source = source
        self.filtered_errors = filtered_errors
        super().__init__(self.message)


def _default_handle_tool_errors(e: Exception) -> str:
    """도구 오류에 대한 기본 오류 처리기입니다.

    도구가 도구 호출 오류인 경우 메시지를 반환합니다.
    그렇지 않으면 오류를 발생시킵니다.
    """
    if isinstance(e, ToolInvocationError):
        return e.message
    raise e


def _handle_tool_error(
    e: Exception,
    *,
    flag: bool | str | Callable[..., str] | type[Exception] | tuple[type[Exception], ...],
) -> str:
    """예외 처리 구성에 따라 오류 메시지 내용을 생성합니다.

    이 함수는 `ToolNode`의 `handle_tool_errors` 매개변수를 통해 구성된 다양한
    오류 처리 전략을 지원하면서 오류 메시지 생성 로직을 중앙 집중화합니다.

    Args:
        e: 도구 실행 중 발생한 예외입니다.
        flag: 오류 처리 방법에 대한 구성입니다. 다음 중 하나일 수 있습니다:
            - bool: `True`인 경우 기본 오류 템플릿을 사용합니다
            - str: 이 문자열을 오류 메시지로 사용합니다
            - Callable: 예외로 이 함수를 호출하여 오류 메시지를 가져옵니다
            - tuple: 이 컨텍스트에서는 사용되지 않습니다(호출자가 처리)

    Returns:
        `ToolMessage`에 포함할 오류 메시지를 포함하는 문자열입니다.

    Raises:
        ValueError: flag가 지원되는 타입 중 하나가 아닌 경우 발생합니다.

    !!! note
        tuple 케이스는 이 함수가 직접 처리하지 않고 예외 타입 검사를 통해
        호출자가 처리합니다.
    """
    if isinstance(flag, (bool, tuple)) or (isinstance(flag, type) and issubclass(flag, Exception)):
        content = TOOL_CALL_ERROR_TEMPLATE.format(error=repr(e))
    elif isinstance(flag, str):
        content = flag
    elif callable(flag):
        content = flag(e)  # type: ignore [assignment, call-arg]
    else:
        msg = (
            f"Got unexpected type of `handle_tool_error`. Expected bool, str "
            f"or callable. Received: {flag}"
        )
        raise ValueError(msg)
    return content


def _infer_handled_types(handler: Callable[..., str]) -> tuple[type[Exception], ...]:
    """사용자 정의 오류 처리기 함수가 처리하는 예외 타입을 추론합니다.

    이 함수는 사용자 정의 오류 처리기의 타입 어노테이션을 분석하여 처리하도록 설계된
    예외 타입을 결정합니다. 이를 통해 특정 예외만 포착되고 처리기에서 처리되는
    타입 안전 오류 처리가 가능합니다.

    Args:
        handler: 예외를 받아 오류 메시지 문자열을 반환하는 callable입니다.
                첫 번째 매개변수(self/cls가 있는 경우 그 다음)는 처리할 예외 타입으로
                타입 어노테이션되어야 합니다.

    Returns:
        처리기가 처리할 수 있는 예외 타입의 튜플입니다. 이전 버전과의 호환성을 위해
        특정 타입 정보를 사용할 수 없는 경우 (Exception,)을 반환합니다.

    Raises:
        ValueError: 처리기의 어노테이션에 Exception이 아닌 타입이 포함되어 있거나
            Union 타입에 Exception이 아닌 타입이 포함된 경우 발생합니다.

    !!! note
        이 함수는 여러 예외 타입을 다르게 처리해야 하는 처리기를 위해 단일 예외 타입과
        Union 타입을 모두 지원합니다.
    """
    sig = inspect.signature(handler)
    params = list(sig.parameters.values())
    if params:
        # 메서드인 경우 첫 번째 인수는 일반적으로 'self' 또는 'cls'입니다
        if params[0].name in ["self", "cls"] and len(params) == 2:
            first_param = params[1]
        else:
            first_param = params[0]

        type_hints = get_type_hints(handler)
        if first_param.name in type_hints:
            origin = get_origin(first_param.annotation)
            if origin in [Union, UnionType]:
                args = get_args(first_param.annotation)
                if all(issubclass(arg, Exception) for arg in args):
                    return tuple(args)
                msg = (
                    "All types in the error handler error annotation must be "
                    "Exception types. For example, "
                    "`def custom_handler(e: Union[ValueError, TypeError])`. "
                    f"Got '{first_param.annotation}' instead."
                )
                raise ValueError(msg)

            exception_type = type_hints[first_param.name]
            if Exception in exception_type.__mro__:
                return (exception_type,)
            msg = (
                f"Arbitrary types are not supported in the error handler "
                f"signature. Please annotate the error with either a "
                f"specific Exception type or a union of Exception types. "
                "For example, `def custom_handler(e: ValueError)` or "
                "`def custom_handler(e: Union[ValueError, TypeError])`. "
                f"Got '{exception_type}' instead."
            )
            raise ValueError(msg)

    # 타입 정보를 사용할 수 없는 경우 이전 버전과의 호환성을 위해
    # (Exception,)을 반환합니다.
    return (Exception,)


def _filter_validation_errors(
    validation_error: ValidationError,
    tool_to_state_args: dict[str, str | None],
    tool_to_store_arg: str | None,
    tool_to_runtime_arg: str | None,
) -> list[ErrorDetails]:
    """LLM이 제어하는 인수만 포함하도록 검증 오류를 필터링합니다.

    도구 호출이 검증에 실패하면 LLM이 제어하는 인수에 대한 오류만 오류 메시지에
    포함되어야 합니다. 이를 통해 LLM이 실제로 수정할 수 있는 매개변수에 대한
    집중적이고 실행 가능한 피드백을 받을 수 있습니다. 시스템 주입 인수(state, store,
    runtime)는 LLM이 제어할 수 없으므로 필터링됩니다.

    이 함수는 또한 오류 세부 정보의 `input` 필드에서 주입된 인수 값을 제거하여
    LLM이 제공한 인수만 오류 메시지에 나타나도록 합니다.

    Args:
        validation_error: 도구 호출 중 발생한 Pydantic ValidationError입니다.
        tool_to_state_args: 상태 인수 이름을 상태 필드 이름에 매핑합니다.
        tool_to_store_arg: 스토어 인수의 이름입니다(있는 경우).
        tool_to_runtime_arg: 런타임 인수의 이름입니다(있는 경우).

    Returns:
        LLM이 제어하는 인수에 대한 오류만 포함하는 ErrorDetails 목록으로,
        입력 필드에서 시스템 주입 인수 값이 제거됩니다.
    """
    injected_args = set(tool_to_state_args.keys())
    if tool_to_store_arg:
        injected_args.add(tool_to_store_arg)
    if tool_to_runtime_arg:
        injected_args.add(tool_to_runtime_arg)

    filtered_errors: list[ErrorDetails] = []
    for error in validation_error.errors():
        # 오류 위치에 주입된 인수가 포함되어 있는지 확인합니다
        # error['loc']는 ('field_name',) 또는 ('field_name', 'nested_field')와 같은 튜플입니다
        if error["loc"] and error["loc"][0] not in injected_args:
            # 원본 변경을 방지하기 위해 오류 딕셔너리의 복사본을 생성합니다
            error_copy: dict[str, Any] = {**error}

            # dict인 경우 input_value에서 주입된 인수를 제거합니다
            if isinstance(error_copy.get("input"), dict):
                input_dict = error_copy["input"]
                input_copy = {k: v for k, v in input_dict.items() if k not in injected_args}
                error_copy["input"] = input_copy

            # ErrorDetails는 이 구조와 호환되는 TypedDict이므로 캐스트가 안전합니다
            filtered_errors.append(error_copy)  # type: ignore[arg-type]

    return filtered_errors


class _ToolNode(RunnableCallable):
    """LangGraph 워크플로에서 도구를 실행하기 위한 노드입니다.

    함수 호출, 상태 주입, 영구 스토리지 및 제어 흐름을 포함한 도구 실행 패턴을
    처리합니다. 병렬 실행 및 오류 처리를 관리합니다.

    입력 형식:
        1. 메시지 목록이 있는 `messages` 키가 있는 그래프 상태:
            - 에이전트 워크플로의 일반적인 표현
            - `messages_key` 매개변수를 통한 사용자 정의 메시지 키 지원

        2. **메시지 목록**: `[AIMessage(..., tool_calls=[...])]`
            - 마지막 AIMessage에 도구 호출이 있는 메시지 목록

        3. **직접 도구 호출**: `[{"name": "tool", "args": {...}, "id": "1", "type": "tool_call"}]`
            - 직접 도구 실행을 위한 메시지 파싱 우회
            - 프로그래밍 방식 도구 호출 및 테스트용

    출력 형식:
        출력 형식은 입력 타입 및 도구 동작에 따라 다릅니다:

        **일반 도구의 경우**:
        - 딕셔너리 입력 → `{"messages": [ToolMessage(...)]}`
        - 리스트 입력 → `[ToolMessage(...)]`

        **명령 도구의 경우**:
        - `[Command(...)]` 또는 일반 도구 출력과 혼합된 리스트 반환
        - 명령은 상태 업데이트, 탐색 트리거 또는 메시지 전송 가능

    Args:
        tools: 이 노드에서 호출할 수 있는 도구의 시퀀스입니다. 지원:
            - **BaseTool 인스턴스**: 스키마 및 메타데이터가 있는 도구
            - **일반 함수**: 추론된 스키마로 자동 변환되는 도구
        name: 그래프에서 이 노드의 이름 식별자입니다. 디버깅 및
            시각화에 사용됩니다. 기본값은 "tools"입니다.
        tags: 필터링 및 구성을 위해 노드와 연결할 선택적 메타데이터 태그입니다.
            기본값은 `None`입니다.
        handle_tool_errors: 도구 실행 중 오류 처리 구성입니다.
            여러 전략을 지원합니다:

            - **True**: 모든 오류를 포착하고 예외 세부 정보가 포함된 기본
                오류 템플릿으로 ToolMessage를 반환합니다.
            - **str**: 모든 오류를 포착하고 이 사용자 정의
                오류 메시지 문자열로 ToolMessage를 반환합니다.
            - **type[Exception]**: 지정된 타입의 예외만 포착하고
                기본 오류 메시지를 반환합니다.
            - **tuple[type[Exception], ...]**: 지정된
                타입의 예외만 포착하고 기본 오류 메시지를 반환합니다.
            - **Callable[..., str]**: callable의 시그니처와 일치하는 예외를 포착하고
                예외로 호출한 문자열 결과를 반환합니다.
            - **False**: 오류 처리를 완전히 비활성화하여 예외를
                전파할 수 있습니다.

            기본값은 다음을 수행하는 callable입니다:
                - 도구 호출 오류를 포착하고(모델이 제공한 잘못된 인수로 인해) 설명 오류 메시지를 반환합니다
                - 도구 실행 오류를 무시합니다(재발생됨)

        messages_key: 메시지 목록을 포함하는 상태 딕셔너리의 키입니다.
            출력 `ToolMessage` 객체에도 동일한 키가 사용됩니다.
            기본값은 "messages"입니다.
            다른 메시지 필드 이름을 가진 사용자 정의 상태 스키마를 허용합니다.

    Examples:
        기본 사용법:

        ```python
        from langchain.tools import ToolNode
        from langchain_core.tools import tool

        @tool
        def calculator(a: int, b: int) -> int:
            \"\"\"두 숫자를 더합니다.\"\"\"
            return a + b

        tool_node = ToolNode([calculator])
        ```

        상태 주입:

        ```python
        from typing_extensions import Annotated
        from langchain.tools import InjectedState

        @tool
        def context_tool(query: str, state: Annotated[dict, InjectedState]) -> str:
            \"\"\"상태를 사용하는 일부 도구입니다.\"\"\"
            return f"Query: {query}, Messages: {len(state['messages'])}"

        tool_node = ToolNode([context_tool])
        ```

        오류 처리:

        ```python
        def handle_errors(e: ValueError) -> str:
            return "Invalid input provided"


        tool_node = ToolNode([my_tool], handle_tool_errors=handle_errors)
        ```
    """  # noqa: E501

    name: str = "tools"

    def __init__(
        self,
        tools: Sequence[BaseTool | Callable],
        *,
        name: str = "tools",
        tags: list[str] | None = None,
        handle_tool_errors: bool
        | str
        | Callable[..., str]
        | type[Exception]
        | tuple[type[Exception], ...] = _default_handle_tool_errors,
        messages_key: str = "messages",
        wrap_tool_call: ToolCallWrapper | None = None,
        awrap_tool_call: AsyncToolCallWrapper | None = None,
    ) -> None:
        """도구 및 구성으로 `ToolNode`를 초기화합니다.

        Args:
            tools: 실행을 위해 사용할 수 있는 도구의 시퀀스입니다.
            name: 그래프 식별을 위한 노드 이름입니다.
            tags: 선택적 메타데이터 태그입니다.
            handle_tool_errors: 오류 처리 구성입니다.
            messages_key: 메시지를 포함하는 상태 키입니다.
            wrap_tool_call: 도구 실행을 가로채는 동기 래퍼 함수입니다. ToolCallRequest 및
                execute callable을 받아 ToolMessage 또는 Command를 반환합니다.
                재시도, 캐싱, 요청 수정 및 제어 흐름을 활성화합니다.
            awrap_tool_call: 도구 실행을 가로채는 비동기 래퍼 함수입니다.
                제공되지 않으면 비동기 실행을 위해 wrap_tool_call로 대체됩니다.
        """
        super().__init__(self._func, self._afunc, name=name, tags=tags, trace=False)
        self._tools_by_name: dict[str, BaseTool] = {}
        self._tool_to_state_args: dict[str, dict[str, str | None]] = {}
        self._tool_to_store_arg: dict[str, str | None] = {}
        self._tool_to_runtime_arg: dict[str, str | None] = {}
        self._handle_tool_errors = handle_tool_errors
        self._messages_key = messages_key
        self._wrap_tool_call = wrap_tool_call
        self._awrap_tool_call = awrap_tool_call
        for tool in tools:
            if not isinstance(tool, BaseTool):
                tool_ = create_tool(cast("type[BaseTool]", tool))
            else:
                tool_ = tool
            self._tools_by_name[tool_.name] = tool_
            self._tool_to_state_args[tool_.name] = _get_state_args(tool_)
            self._tool_to_store_arg[tool_.name] = _get_store_arg(tool_)
            self._tool_to_runtime_arg[tool_.name] = _get_runtime_arg(tool_)

    @property
    def tools_by_name(self) -> dict[str, BaseTool]:
        """도구 이름에서 BaseTool 인스턴스로의 매핑입니다."""
        return self._tools_by_name

    def _func(
        self,
        input: list[AnyMessage] | dict[str, Any] | BaseModel,
        config: RunnableConfig,
        runtime: Runtime,
    ) -> Any:
        tool_calls, input_type = self._parse_input(input)
        config_list = get_config_list(config, len(tool_calls))

        # 각 도구 호출에 대해 최상위 수준에서 ToolRuntime 인스턴스를 구성합니다
        tool_runtimes = []
        for call, cfg in zip(tool_calls, config_list, strict=False):
            state = self._extract_state(input)
            tool_runtime = ToolRuntime(
                state=state,
                tool_call_id=call["id"],
                config=cfg,
                context=runtime.context,
                store=runtime.store,
                stream_writer=runtime.stream_writer,
            )
            tool_runtimes.append(tool_runtime)

        # 주입 없이 원래 도구 호출을 전달합니다
        input_types = [input_type] * len(tool_calls)
        with get_executor_for_config(config) as executor:
            outputs = list(executor.map(self._run_one, tool_calls, input_types, tool_runtimes))

        return self._combine_tool_outputs(outputs, input_type)

    async def _afunc(
        self,
        input: list[AnyMessage] | dict[str, Any] | BaseModel,
        config: RunnableConfig,
        runtime: Runtime,
    ) -> Any:
        tool_calls, input_type = self._parse_input(input)
        config_list = get_config_list(config, len(tool_calls))

        # 각 도구 호출에 대해 최상위 수준에서 ToolRuntime 인스턴스를 구성합니다
        tool_runtimes = []
        for call, cfg in zip(tool_calls, config_list, strict=False):
            state = self._extract_state(input)
            tool_runtime = ToolRuntime(
                state=state,
                tool_call_id=call["id"],
                config=cfg,
                context=runtime.context,
                store=runtime.store,
                stream_writer=runtime.stream_writer,
            )
            tool_runtimes.append(tool_runtime)

        # 주입 없이 원래 도구 호출을 전달합니다
        coros = []
        for call, tool_runtime in zip(tool_calls, tool_runtimes, strict=False):
            coros.append(self._arun_one(call, input_type, tool_runtime))  # type: ignore[arg-type]
        outputs = await asyncio.gather(*coros)

        return self._combine_tool_outputs(outputs, input_type)

    def _combine_tool_outputs(
        self,
        outputs: list[ToolMessage | Command],
        input_type: Literal["list", "dict", "tool_calls"],
    ) -> list[Command | list[ToolMessage] | dict[str, list[ToolMessage]]]:
        # 이전 버전과의 호환성을 위해 명령이 아닌 도구 출력에 대한 기존 동작을 유지합니다
        if not any(isinstance(output, Command) for output in outputs):
            # TypedDict, pydantic, dataclass 등은 모두 dict에서 로드할 수 있어야 합니다
            return outputs if input_type == "list" else {self._messages_key: outputs}  # type: ignore[return-value, return-value]

        # LangGraph는 Command 및 명령이 아닌 노드 업데이트의 리스트를 자동으로 처리합니다
        combined_outputs: list[Command | list[ToolMessage] | dict[str, list[ToolMessage]]] = []

        # goto가 있는 모든 부모 명령을 단일 부모 명령으로 결합합니다
        parent_command: Command | None = None
        for output in outputs:
            if isinstance(output, Command):
                if (
                    output.graph is Command.PARENT
                    and isinstance(output.goto, list)
                    and all(isinstance(send, Send) for send in output.goto)
                ):
                    if parent_command:
                        parent_command = replace(
                            parent_command,
                            goto=cast("list[Send]", parent_command.goto) + output.goto,
                        )
                    else:
                        parent_command = Command(graph=Command.PARENT, goto=output.goto)
                else:
                    combined_outputs.append(output)
            else:
                combined_outputs.append(
                    [output] if input_type == "list" else {self._messages_key: [output]}
                )

        if parent_command:
            combined_outputs.append(parent_command)
        return combined_outputs

    def _execute_tool_sync(
        self,
        request: ToolCallRequest,
        input_type: Literal["list", "dict", "tool_calls"],
        config: RunnableConfig,
    ) -> ToolMessage | Command:
        """구성된 오류 처리와 함께 도구 호출을 실행합니다.

        Args:
            request: 도구 실행 요청입니다.
            input_type: 입력 형식입니다.
            config: Runnable 구성입니다.

        Returns:
            ToolMessage 또는 Command입니다.

        Raises:
            Exception: 도구가 실패하고 handle_tool_errors가 False인 경우 발생합니다.
        """
        call = request.tool_call
        tool = request.tool

        # 실제로 실행해야 할 때 도구가 존재하는지 검증합니다
        if tool is None:
            if invalid_tool_message := self._validate_tool_call(call):
                return invalid_tool_message
            # 검증이 올바르게 작동한다면 이런 일은 절대 발생하지 않아야 합니다
            msg = f"Tool {call['name']} is not registered with ToolNode"
            raise TypeError(msg)

        # 호출 직전에 상태, 스토어 및 런타임을 주입합니다
        injected_call = self._inject_tool_args(call, request.runtime)
        call_args = {**injected_call, "type": "tool_call"}

        try:
            try:
                response = tool.invoke(call_args, config)
            except ValidationError as exc:
                # 주입된 인수에 대한 오류를 필터링합니다
                filtered_errors = _filter_validation_errors(
                    exc,
                    self._tool_to_state_args.get(call["name"], {}),
                    self._tool_to_store_arg.get(call["name"]),
                    self._tool_to_runtime_arg.get(call["name"]),
                )
                # 오류 보고를 위해 주입된 값이 없는 원래 call["args"]를 사용합니다
                raise ToolInvocationError(call["name"], exc, call["args"], filtered_errors) from exc

        # GraphInterrupt는 항상 발생하는 특수한 예외입니다.
        # 다음과 같은 시나리오에서 트리거될 수 있으며,
        # 가장 일반적으로 `interrupt` 호출에서 GraphInterrupt(GraphBubbleUp)가 발생하는 경우입니다:
        # (1) 도구 내부에서 GraphInterrupt가 발생한 경우
        # (2) 도구로 호출된 그래프의 그래프 노드 내부에서 GraphInterrupt가 발생한 경우
        # (3) 도구로 호출된 그래프 내부에서 서브그래프가 중단될 때 GraphInterrupt가
        #     발생한 경우
        # (2와 3은 "도구가 있는 슈퍼바이저" 멀티 에이전트 아키텍처에서 발생할 수 있습니다)
        except GraphBubbleUp:
            raise
        except Exception as e:
            # 처리되는 예외 타입을 결정합니다
            handled_types: tuple[type[Exception], ...]
            if isinstance(self._handle_tool_errors, type) and issubclass(
                self._handle_tool_errors, Exception
            ):
                handled_types = (self._handle_tool_errors,)
            elif isinstance(self._handle_tool_errors, tuple):
                handled_types = self._handle_tool_errors
            elif callable(self._handle_tool_errors) and not isinstance(
                self._handle_tool_errors, type
            ):
                handled_types = _infer_handled_types(self._handle_tool_errors)
            else:
                # 기본 동작은 모든 예외를 포착하는 것입니다
                handled_types = (Exception,)

            # 이 오류를 처리해야 하는지 확인합니다
            if not self._handle_tool_errors or not isinstance(e, handled_types):
                raise

            # 오류가 처리됨 - 오류 ToolMessage를 생성합니다
            content = _handle_tool_error(e, flag=self._handle_tool_errors)
            return ToolMessage(
                content=content,
                name=call["name"],
                tool_call_id=call["id"],
                status="error",
            )

        # 성공적인 응답을 처리합니다
        if isinstance(response, Command):
            # 핸들러에 반환하기 전에 Command를 검증합니다
            return self._validate_tool_command(response, request.tool_call, input_type)
        if isinstance(response, ToolMessage):
            response.content = cast("str | list", msg_content_output(response.content))
            return response

        msg = f"Tool {call['name']} returned unexpected type: {type(response)}"
        raise TypeError(msg)

    def _run_one(
        self,
        call: ToolCall,
        input_type: Literal["list", "dict", "tool_calls"],
        tool_runtime: ToolRuntime,
    ) -> ToolMessage | Command:
        """구성된 경우 wrap_tool_call 래퍼와 함께 단일 도구 호출을 실행합니다.

        Args:
            call: 도구 호출 딕셔너리입니다.
            input_type: 입력 형식입니다.
            tool_runtime: 도구 런타임입니다.

        Returns:
            ToolMessage 또는 Command입니다.
        """
        # 인터셉터가 등록되지 않은 도구에 대한 요청을 단락시킬 수 있도록
        # 검증은 _execute_tool_sync로 연기됩니다
        tool = self.tools_by_name.get(call["name"])

        # 상태 및 런타임과 함께 도구 요청을 생성합니다
        tool_request = ToolCallRequest(
            tool_call=call,
            tool=tool,
            state=tool_runtime.state,
            runtime=tool_runtime,
        )

        config = tool_runtime.config

        if self._wrap_tool_call is None:
            # 래퍼 없음 - 직접 실행합니다
            return self._execute_tool_sync(tool_request, input_type, config)

        # 여러 번 호출할 수 있는 execute callable을 정의합니다
        def execute(req: ToolCallRequest) -> ToolMessage | Command:
            """주어진 요청으로 도구를 실행합니다. 여러 번 호출할 수 있습니다."""
            return self._execute_tool_sync(req, input_type, config)

        # 요청 및 execute callable과 함께 래퍼를 호출합니다
        try:
            return self._wrap_tool_call(tool_request, execute)
        except Exception as e:
            # 래퍼가 예외를 발생시켰습니다
            if not self._handle_tool_errors:
                raise
            # 오류 메시지로 변환합니다
            content = _handle_tool_error(e, flag=self._handle_tool_errors)
            return ToolMessage(
                content=content,
                name=tool_request.tool_call["name"],
                tool_call_id=tool_request.tool_call["id"],
                status="error",
            )

    async def _execute_tool_async(
        self,
        request: ToolCallRequest,
        input_type: Literal["list", "dict", "tool_calls"],
        config: RunnableConfig,
    ) -> ToolMessage | Command:
        """구성된 오류 처리와 함께 비동기적으로 도구 호출을 실행합니다.

        Args:
            request: 도구 실행 요청입니다.
            input_type: 입력 형식입니다.
            config: Runnable 구성입니다.

        Returns:
            ToolMessage 또는 Command입니다.

        Raises:
            Exception: 도구가 실패하고 handle_tool_errors가 False인 경우 발생합니다.
        """
        call = request.tool_call
        tool = request.tool

        # 실제로 실행해야 할 때 도구가 존재하는지 검증합니다
        if tool is None:
            if invalid_tool_message := self._validate_tool_call(call):
                return invalid_tool_message
            # 검증이 올바르게 작동한다면 이런 일은 절대 발생하지 않아야 합니다
            msg = f"Tool {call['name']} is not registered with ToolNode"
            raise TypeError(msg)

        # 호출 직전에 상태, 스토어 및 런타임을 주입합니다
        injected_call = self._inject_tool_args(call, request.runtime)
        call_args = {**injected_call, "type": "tool_call"}

        try:
            try:
                response = await tool.ainvoke(call_args, config)
            except ValidationError as exc:
                # 주입된 인수에 대한 오류를 필터링합니다
                filtered_errors = _filter_validation_errors(
                    exc,
                    self._tool_to_state_args.get(call["name"], {}),
                    self._tool_to_store_arg.get(call["name"]),
                    self._tool_to_runtime_arg.get(call["name"]),
                )
                # 오류 보고를 위해 주입된 값이 없는 원래 call["args"]를 사용합니다
                raise ToolInvocationError(call["name"], exc, call["args"], filtered_errors) from exc

        # GraphInterrupt는 항상 발생하는 특수한 예외입니다.
        # 다음과 같은 시나리오에서 트리거될 수 있으며,
        # 가장 일반적으로 `interrupt` 호출에서 GraphInterrupt(GraphBubbleUp)가 발생하는 경우입니다:
        # (1) 도구 내부에서 GraphInterrupt가 발생한 경우
        # (2) 도구로 호출된 그래프의 그래프 노드 내부에서 GraphInterrupt가 발생한 경우
        # (3) 도구로 호출된 그래프 내부에서 서브그래프가 중단될 때 GraphInterrupt가
        #     발생한 경우
        # (2와 3은 "도구가 있는 슈퍼바이저" 멀티 에이전트 아키텍처에서 발생할 수 있습니다)
        except GraphBubbleUp:
            raise
        except Exception as e:
            # 처리되는 예외 타입을 결정합니다
            handled_types: tuple[type[Exception], ...]
            if isinstance(self._handle_tool_errors, type) and issubclass(
                self._handle_tool_errors, Exception
            ):
                handled_types = (self._handle_tool_errors,)
            elif isinstance(self._handle_tool_errors, tuple):
                handled_types = self._handle_tool_errors
            elif callable(self._handle_tool_errors) and not isinstance(
                self._handle_tool_errors, type
            ):
                handled_types = _infer_handled_types(self._handle_tool_errors)
            else:
                # 기본 동작은 모든 예외를 포착하는 것입니다
                handled_types = (Exception,)

            # 이 오류를 처리해야 하는지 확인합니다
            if not self._handle_tool_errors or not isinstance(e, handled_types):
                raise

            # 오류가 처리됨 - 오류 ToolMessage를 생성합니다
            content = _handle_tool_error(e, flag=self._handle_tool_errors)
            return ToolMessage(
                content=content,
                name=call["name"],
                tool_call_id=call["id"],
                status="error",
            )

        # 성공적인 응답을 처리합니다
        if isinstance(response, Command):
            # 핸들러에 반환하기 전에 Command를 검증합니다
            return self._validate_tool_command(response, request.tool_call, input_type)
        if isinstance(response, ToolMessage):
            response.content = cast("str | list", msg_content_output(response.content))
            return response

        msg = f"Tool {call['name']} returned unexpected type: {type(response)}"
        raise TypeError(msg)

    async def _arun_one(
        self,
        call: ToolCall,
        input_type: Literal["list", "dict", "tool_calls"],
        tool_runtime: ToolRuntime,
    ) -> ToolMessage | Command:
        """구성된 경우 awrap_tool_call 래퍼와 함께 비동기적으로 단일 도구 호출을 실행합니다.

        Args:
            call: 도구 호출 딕셔너리입니다.
            input_type: 입력 형식입니다.
            tool_runtime: 도구 런타임입니다.

        Returns:
            ToolMessage 또는 Command입니다.
        """
        # 인터셉터가 등록되지 않은 도구에 대한 요청을 단락시킬 수 있도록
        # 검증은 _execute_tool_async로 연기됩니다
        tool = self.tools_by_name.get(call["name"])

        # 상태 및 런타임과 함께 도구 요청을 생성합니다
        tool_request = ToolCallRequest(
            tool_call=call,
            tool=tool,
            state=tool_runtime.state,
            runtime=tool_runtime,
        )

        config = tool_runtime.config

        if self._awrap_tool_call is None and self._wrap_tool_call is None:
            # 래퍼 없음 - 직접 실행합니다
            return await self._execute_tool_async(tool_request, input_type, config)

        # 여러 번 호출할 수 있는 async execute callable을 정의합니다
        async def execute(req: ToolCallRequest) -> ToolMessage | Command:
            """주어진 요청으로 도구를 실행합니다. 여러 번 호출할 수 있습니다."""
            return await self._execute_tool_async(req, input_type, config)

        def _sync_execute(req: ToolCallRequest) -> ToolMessage | Command:
            """동기 래퍼를 위한 동기 실행 대체입니다."""
            return self._execute_tool_sync(req, input_type, config)

        # 요청 및 execute callable과 함께 래퍼를 호출합니다
        try:
            if self._awrap_tool_call is not None:
                return await self._awrap_tool_call(tool_request, execute)
            # None 체크는 이미 위에서 수행되었습니다
            self._wrap_tool_call = cast("ToolCallWrapper", self._wrap_tool_call)
            return self._wrap_tool_call(tool_request, _sync_execute)
        except Exception as e:
            # 래퍼가 예외를 발생시켰습니다
            if not self._handle_tool_errors:
                raise
            # 오류 메시지로 변환합니다
            content = _handle_tool_error(e, flag=self._handle_tool_errors)
            return ToolMessage(
                content=content,
                name=tool_request.tool_call["name"],
                tool_call_id=tool_request.tool_call["id"],
                status="error",
            )

    def _parse_input(
        self,
        input: list[AnyMessage] | dict[str, Any] | BaseModel,
    ) -> tuple[list[ToolCall], Literal["list", "dict", "tool_calls"]]:
        input_type: Literal["list", "dict", "tool_calls"]
        if isinstance(input, list):
            if isinstance(input[-1], dict) and input[-1].get("type") == "tool_call":
                input_type = "tool_calls"
                tool_calls = cast("list[ToolCall]", input)
                return tool_calls, input_type
            input_type = "list"
            messages = input
        elif isinstance(input, dict) and input.get("__type") == "tool_call_with_context":
            # Send API의 ToolCallWithContext를 처리합니다
            # input의 시그니처에 dict[str, Any]가 포함되어 있기 때문에 mypy가
            # 타입을 올바르게 좁힐 수 없습니다. 올바른 타입을 적용하려면 먼저
            # dict[str, Any]를 좁혀야 합니다.
            input_with_ctx = cast("ToolCallWithContext", input)
            input_type = "tool_calls"
            return [input_with_ctx["tool_call"]], input_type
        elif isinstance(input, dict) and (messages := input.get(self._messages_key, [])):
            input_type = "dict"
        elif messages := getattr(input, self._messages_key, []):
            # dict에서 강제 변환할 수 있는 dataclass와 같은 상태로 가정합니다
            input_type = "dict"
        else:
            msg = "No message found in input"
            raise ValueError(msg)

        try:
            latest_ai_message = next(m for m in reversed(messages) if isinstance(m, AIMessage))
        except StopIteration:
            msg = "No AIMessage found in input"
            raise ValueError(msg)

        tool_calls = list(latest_ai_message.tool_calls)
        return tool_calls, input_type

    def _validate_tool_call(self, call: ToolCall) -> ToolMessage | None:
        requested_tool = call["name"]
        if requested_tool not in self.tools_by_name:
            all_tool_names = list(self.tools_by_name.keys())
            content = INVALID_TOOL_NAME_ERROR_TEMPLATE.format(
                requested_tool=requested_tool,
                available_tools=", ".join(all_tool_names),
            )
            return ToolMessage(
                content, name=requested_tool, tool_call_id=call["id"], status="error"
            )
        return None

    def _extract_state(
        self, input: list[AnyMessage] | dict[str, Any] | BaseModel
    ) -> list[AnyMessage] | dict[str, Any] | BaseModel:
        """입력에서 상태를 추출하며, ToolCallWithContext가 있는 경우 처리합니다.

        Args:
            input: 원시 상태 또는 ToolCallWithContext일 수 있는 입력입니다.

        Returns:
            wrap_tool_call 래퍼에 전달할 실제 상태입니다.
        """
        if isinstance(input, dict) and input.get("__type") == "tool_call_with_context":
            return input["state"]
        return input

    def _inject_state(
        self,
        tool_call: ToolCall,
        state: list[AnyMessage] | dict[str, Any] | BaseModel,
    ) -> ToolCall:
        state_args = self._tool_to_state_args[tool_call["name"]]

        if state_args and isinstance(state, list):
            required_fields = list(state_args.values())
            if (
                len(required_fields) == 1 and required_fields[0] == self._messages_key
            ) or required_fields[0] is None:
                state = {self._messages_key: state}
            else:
                err_msg = (
                    f"Invalid input to ToolNode. Tool {tool_call['name']} requires "
                    f"graph state dict as input."
                )
                if any(state_field for state_field in state_args.values()):
                    required_fields_str = ", ".join(f for f in required_fields if f)
                    err_msg += f" State should contain fields {required_fields_str}."
                raise ValueError(err_msg)

        if isinstance(state, dict):
            tool_state_args = {
                tool_arg: state[state_field] if state_field else state
                for tool_arg, state_field in state_args.items()
            }
        else:
            tool_state_args = {
                tool_arg: getattr(state, state_field) if state_field else state
                for tool_arg, state_field in state_args.items()
            }

        tool_call["args"] = {
            **tool_call["args"],
            **tool_state_args,
        }
        return tool_call

    def _inject_store(self, tool_call: ToolCall, store: BaseStore | None) -> ToolCall:
        store_arg = self._tool_to_store_arg[tool_call["name"]]
        if not store_arg:
            return tool_call

        if store is None:
            msg = (
                "Cannot inject store into tools with InjectedStore annotations - "
                "please compile your graph with a store."
            )
            raise ValueError(msg)

        tool_call["args"] = {
            **tool_call["args"],
            store_arg: store,
        }
        return tool_call

    def _inject_runtime(self, tool_call: ToolCall, tool_runtime: ToolRuntime) -> ToolCall:
        """도구 호출 인수에 ToolRuntime을 주입합니다.

        Args:
            tool_call: 런타임을 주입할 도구 호출입니다.
            tool_runtime: 주입할 ToolRuntime 인스턴스입니다.

        Returns:
            필요한 경우 런타임이 주입된 도구 호출입니다.
        """
        runtime_arg = self._tool_to_runtime_arg.get(tool_call["name"])
        if not runtime_arg:
            return tool_call

        tool_call["args"] = {
            **tool_call["args"],
            runtime_arg: tool_runtime,
        }
        return tool_call

    def _inject_tool_args(
        self,
        tool_call: ToolCall,
        tool_runtime: ToolRuntime,
    ) -> ToolCall:
        """도구 호출 인수에 그래프 상태, 스토어 및 런타임을 주입합니다.

        이것은 모델에 의해 제어되어서는 안 되는 그래프 컨텍스트에 도구가 액세스할 수 있도록
        하는 내부 메서드입니다. 도구는 InjectedState, InjectedStore 및 ToolRuntime
        어노테이션을 사용하여 그래프 상태, 영구 스토리지 또는 런타임 컨텍스트에 대한 종속성을
        선언할 수 있습니다. 이 메서드는 이러한 종속성을 자동으로 식별하고 적절한 값을 주입합니다.

        주입 프로세스는 필요한 컨텍스트 인수를 추가하면서 원래 도구 호출 구조를 유지합니다.
        이를 통해 도구는 모델에 내부 상태 관리를 노출하지 않고도 모델에서 호출 가능하고
        컨텍스트를 인식할 수 있습니다.

        Args:
            tool_call: 주입된 인수로 확장할 도구 호출 딕셔너리입니다.
                'name', 'args', 'id' 및 'type' 필드를 포함해야 합니다.
            tool_runtime: 도구에 주입할 모든 런타임 컨텍스트
                (state, config, store, context, stream_writer)를 포함하는 ToolRuntime 인스턴스입니다.

        Returns:
            입력과 동일한 구조를 가지지만 도구의 어노테이션 요구 사항에 따라
            추가 인수가 주입된 새 ToolCall 딕셔너리입니다.

        Raises:
            ValueError: 도구에 스토어 주입이 필요하지만 스토어가 제공되지 않았거나
                상태 주입 요구 사항을 충족할 수 없는 경우 발생합니다.

        !!! note
            이 메서드는 도구 실행 중에 자동으로 호출됩니다. `ToolNode` 외부에서
            호출해서는 안 됩니다.
        """
        if tool_call["name"] not in self.tools_by_name:
            return tool_call

        tool_call_copy: ToolCall = copy(tool_call)
        tool_call_with_state = self._inject_state(tool_call_copy, tool_runtime.state)
        tool_call_with_store = self._inject_store(tool_call_with_state, tool_runtime.store)
        return self._inject_runtime(tool_call_with_store, tool_runtime)

    def _validate_tool_command(
        self,
        command: Command,
        call: ToolCall,
        input_type: Literal["list", "dict", "tool_calls"],
    ) -> Command:
        if isinstance(command.update, dict):
            # input type은 ToolNode가 dict 입력으로 호출될 때 dict입니다
            # (예: {"messages": [AIMessage(..., tool_calls=[...])]})
            if input_type not in ("dict", "tool_calls"):
                msg = (
                    "도구는 ToolNode 입력으로 '{self._messages_key}' 키가 있는 dict를 사용할 때만 "
                    f"Command.update에 dict를 제공할 수 있습니다, "
                    f"받음: {command.update} for tool '{call['name']}'"
                )
                raise ValueError(msg)

            updated_command = deepcopy(command)
            state_update = cast("dict[str, Any]", updated_command.update) or {}
            messages_update = state_update.get(self._messages_key, [])
        elif isinstance(command.update, list):
            # Input type은 ToolNode가 list 입력으로 호출될 때 list입니다
            # (예: [AIMessage(..., tool_calls=[...])])
            if input_type != "list":
                msg = (
                    "도구는 ToolNode 입력으로 메시지 리스트를 사용할 때만 "
                    "Command.update에 메시지 리스트를 제공할 수 있습니다, "
                    f"받음: {command.update} for tool '{call['name']}'"
                )
                raise ValueError(msg)

            updated_command = deepcopy(command)
            messages_update = updated_command.update
        else:
            return command

        # 업데이트가 dict 형식인 경우 메시지 객체로 변환합니다
        messages_update = convert_to_messages(messages_update)

        # 모든 메시지가 제거되는 경우 검증이 필요하지 않습니다
        if messages_update == [RemoveMessage(id=REMOVE_ALL_MESSAGES)]:
            return updated_command

        has_matching_tool_message = False
        for message in messages_update:
            if not isinstance(message, ToolMessage):
                continue

            if message.tool_call_id == call["id"]:
                message.name = call["name"]
                has_matching_tool_message = True

        # 명령이 CURRENT 그래프로 전송되는 경우 Command.update에
        # 도구 호출과 일치하는 ToolMessage가 항상 있는지 검증합니다
        if updated_command.graph is None and not has_matching_tool_message:
            example_update = (
                '`Command(update={"messages": '
                '[ToolMessage("Success", tool_call_id=tool_call_id), ...]}, ...)`'
                if input_type == "dict"
                else "`Command(update="
                '[ToolMessage("Success", tool_call_id=tool_call_id), ...], ...)`'
            )
            msg = (
                "Expected to have a matching ToolMessage in Command.update "
                f"for tool '{call['name']}', got: {messages_update}. "
                "Every tool call (LLM requesting to call a tool) "
                "in the message history MUST have a corresponding ToolMessage. "
                f"You can fix it by modifying the tool to return {example_update}."
            )
            raise ValueError(msg)
        return updated_command


def tools_condition(
    state: list[AnyMessage] | dict[str, Any] | BaseModel,
    messages_key: str = "messages",
) -> Literal["tools", "__end__"]:
    """도구 호출 워크플로를 위한 조건부 라우팅 함수입니다.

    이 유틸리티 함수는 ReAct 스타일 에이전트를 위한 표준 조건부 로직을 구현합니다:
    마지막 AI 메시지에 도구 호출이 포함되어 있으면 도구 실행 노드로 라우팅하고,
    그렇지 않으면 워크플로를 종료합니다. 이 패턴은 대부분의 도구 호출
    에이전트 아키텍처의 기본입니다.

    이 함수는 LangGraph 애플리케이션에서 일반적으로 사용되는 여러 상태 형식을
    처리하여 일관된 동작을 유지하면서 다양한 그래프 디자인에 유연하게 대응합니다.

    Args:
        state: 도구 호출을 확인할 현재 그래프 상태입니다. 지원되는 형식:
            - messages 키를 포함하는 딕셔너리(StateGraph용)
            - messages 속성이 있는 BaseModel 인스턴스
        messages_key: 상태에서 메시지 목록을 포함하는 키 또는 속성 이름입니다.
            이를 통해 다른 상태 스키마를 사용하는 그래프에 대한 사용자 정의가 가능합니다.
            기본값은 "messages"입니다.

    Returns:
        마지막 AI 메시지에 도구 호출이 있으면 "tools", 워크플로를 종료하려면 "__end__"입니다.
        이들은 도구 호출 조건부 엣지의 표준 라우팅 대상입니다.

    Raises:
        ValueError: 제공된 상태 형식에서 메시지를 찾을 수 없는 경우 발생합니다.

    Example:
        ReAct 에이전트의 기본 사용법:

        ```python
        from langgraph.graph import StateGraph
        from langchain.tools import ToolNode
        from langchain.tools.tool_node import tools_condition
        from typing_extensions import TypedDict


        class State(TypedDict):
            messages: list


        graph = StateGraph(State)
        graph.add_node("llm", call_model)
        graph.add_node("tools", ToolNode([my_tool]))
        graph.add_conditional_edges(
            "llm",
            tools_condition,  # "tools" 또는 "__end__"로 라우팅
            {"tools": "tools", "__end__": "__end__"},
        )
        ```

        사용자 정의 messages 키:

        ```python
        def custom_condition(state):
            return tools_condition(state, messages_key="chat_history")
        ```

    !!! note
        이 함수는 `ToolNode` 및 표준 LangGraph 패턴과 원활하게 작동하도록 설계되었습니다.
        도구 호출이 있을 때 마지막 메시지가 `AIMessage`일 것으로 예상하며, 이는
        도구 호출 언어 모델의 표준 출력 형식입니다.
    """
    if isinstance(state, list):
        ai_message = state[-1]
    elif (isinstance(state, dict) and (messages := state.get(messages_key, []))) or (
        messages := getattr(state, messages_key, [])
    ):
        ai_message = messages[-1]
    else:
        msg = f"No messages found in input state to tool_edge: {state}"
        raise ValueError(msg)
    if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
        return "tools"
    return "__end__"


@dataclass
class ToolRuntime(_DirectlyInjectedToolArg, Generic[ContextT, StateT]):
    """도구에 자동으로 주입되는 런타임 컨텍스트입니다.

    도구 함수에 `ToolRuntime` 타입 힌트가 있는 `tool_runtime`이라는 매개변수가 있으면
    도구 실행 시스템은 다음을 포함하는 인스턴스를 자동으로 주입합니다:

    - `state`: 현재 그래프 상태
    - `tool_call_id`: 현재 도구 호출의 ID
    - `config`: 현재 실행을 위한 `RunnableConfig`
    - `context`: 런타임 컨텍스트(langgraph `Runtime`에서)
    - `store`: 영구 스토리지를 위한 `BaseStore` 인스턴스(langgraph `Runtime`에서)
    - `stream_writer`: 스트리밍 출력을 위한 `StreamWriter`(langgraph `Runtime`에서)

    `Annotated` 래퍼가 필요하지 않습니다 - 매개변수로 `runtime: ToolRuntime`만
    사용하면 됩니다.

    Example:
        ```python
        from langchain_core.tools import tool
        from langchain.tools import ToolRuntime

        @tool
        def my_tool(x: int, runtime: ToolRuntime) -> str:
            \"\"\"런타임 컨텍스트에 액세스하는 도구입니다.\"\"\"
            # 상태 액세스
            messages = tool_runtime.state["messages"]

            # tool_call_id 액세스
            print(f"Tool call ID: {tool_runtime.tool_call_id}")

            # config 액세스
            print(f"Run ID: {tool_runtime.config.get('run_id')}")

            # 런타임 컨텍스트 액세스
            user_id = tool_runtime.context.get("user_id")

            # 스토어 액세스
            tool_runtime.store.put(("metrics",), "count", 1)

            # 출력 스트리밍
            tool_runtime.stream_writer.write("Processing...")

            return f"Processed {x}"
        ```

    !!! note
        이것은 타입 검사 및 탐지에 사용되는 마커 클래스입니다.
        실제 런타임 객체는 도구 실행 중에 생성됩니다.
    """

    state: StateT
    context: ContextT
    config: RunnableConfig
    stream_writer: StreamWriter
    tool_call_id: str | None
    store: BaseStore | None


class InjectedState(InjectedToolArg):
    """그래프 상태를 도구 인수에 주입하기 위한 어노테이션입니다.

    이 어노테이션을 사용하면 도구가 상태 관리 세부 정보를 언어 모델에 노출하지 않고
    그래프 상태에 액세스할 수 있습니다. `InjectedState`로 어노테이션된 도구는
    모델의 도구 호출 인터페이스에 보이지 않으면서 실행 중에 자동으로 상태 데이터를
    받습니다.

    Args:
        field: 상태 딕셔너리에서 추출할 선택적 키입니다. `None`인 경우 전체
            상태가 주입됩니다. 지정된 경우 해당 필드의 값만 주입됩니다.
            이를 통해 도구가 전체 상태 구조를 처리하는 대신 특정 상태 구성 요소를
            요청할 수 있습니다.

    Example:
        ```python
        from typing import List
        from typing_extensions import Annotated, TypedDict

        from langchain_core.messages import BaseMessage, AIMessage
        from langchain.tools import InjectedState, ToolNode, tool


        class AgentState(TypedDict):
            messages: List[BaseMessage]
            foo: str


        @tool
        def state_tool(x: int, state: Annotated[dict, InjectedState]) -> str:
            '''상태로 무언가를 수행합니다.'''
            if len(state["messages"]) > 2:
                return state["foo"] + str(x)
            else:
                return "not enough messages"


        @tool
        def foo_tool(x: int, foo: Annotated[str, InjectedState("foo")]) -> str:
            '''상태로 다른 작업을 수행합니다.'''
            return foo + str(x + 1)


        node = ToolNode([state_tool, foo_tool])

        tool_call1 = {"name": "state_tool", "args": {"x": 1}, "id": "1", "type": "tool_call"}
        tool_call2 = {"name": "foo_tool", "args": {"x": 1}, "id": "2", "type": "tool_call"}
        state = {
            "messages": [AIMessage("", tool_calls=[tool_call1, tool_call2])],
            "foo": "bar",
        }
        node.invoke(state)
        ```

        ```python
        [
            ToolMessage(content="not enough messages", name="state_tool", tool_call_id="1"),
            ToolMessage(content="bar2", name="foo_tool", tool_call_id="2"),
        ]
        ```

    !!! note
        - `InjectedState` 인수는 언어 모델에 제시되는 도구 스키마에서 자동으로 제외됩니다
        - `ToolNode`는 실행 중에 주입 프로세스를 처리합니다
        - 도구는 일반 인수(모델이 제어)와 주입된 인수(시스템이 제어)를 혼합할 수 있습니다
        - 상태 주입은 모델이 도구 호출을 생성한 후 도구 실행 전에 발생합니다
    """

    def __init__(self, field: str | None = None) -> None:
        """`InjectedState` 어노테이션을 초기화합니다."""
        self.field = field


class InjectedStore(InjectedToolArg):
    """영구 스토어를 도구 인수에 주입하기 위한 어노테이션입니다.

    이 어노테이션을 사용하면 도구가 스토리지 세부 정보를 언어 모델에 노출하지 않고
    LangGraph의 영구 스토리지 시스템에 액세스할 수 있습니다. InjectedStore로 어노테이션된
    도구는 모델의 도구 호출 인터페이스에 보이지 않으면서 실행 중에 자동으로 스토어
    인스턴스를 받습니다.

    스토어는 도구가 개별 워크플로 실행을 넘어 지속되어야 하는 컨텍스트, 사용자 기본 설정
    또는 기타 데이터를 유지하는 데 사용할 수 있는 영구적인 세션 간 데이터 스토리지를
    제공합니다.

    !!! warning
        `InjectedStore` 어노테이션은 `langchain-core >= 0.3.8`이 필요합니다

    Example:
        ```python
        from typing_extensions import Annotated
        from langgraph.store.memory import InMemoryStore
        from langchain.tools import InjectedStore, ToolNode, tool

        @tool
        def save_preference(
            key: str,
            value: str,
            store: Annotated[Any, InjectedStore()]
        ) -> str:
            \"\"\"사용자 기본 설정을 영구 스토리지에 저장합니다.\"\"\"
            store.put(("preferences",), key, value)
            return f"Saved {key} = {value}"

        @tool
        def get_preference(
            key: str,
            store: Annotated[Any, InjectedStore()]
        ) -> str:
            \"\"\"영구 스토리지에서 사용자 기본 설정을 검색합니다.\"\"\"
            result = store.get(("preferences",), key)
            return result.value if result else "Not found"
        ```

        `ToolNode` 및 그래프 컴파일과 함께 사용:

        ```python
        from langgraph.graph import StateGraph
        from langgraph.store.memory import InMemoryStore

        store = InMemoryStore()
        tool_node = ToolNode([save_preference, get_preference])

        graph = StateGraph(State)
        graph.add_node("tools", tool_node)
        compiled_graph = graph.compile(store=store)  # 스토어가 자동으로 주입됩니다
        ```

        세션 간 지속성:

        ```python
        # 첫 번째 세션
        result1 = graph.invoke({"messages": [HumanMessage("Save my favorite color as blue")]})

        # 나중 세션 - 데이터가 지속됩니다
        result2 = graph.invoke({"messages": [HumanMessage("What's my favorite color?")]})
        ```

    !!! note
        - `InjectedStore` 인수는 언어 모델에 제시되는 도구 스키마에서 자동으로 제외됩니다
        - 스토어 인스턴스는 실행 중에 `ToolNode`에 의해 자동으로 주입됩니다
        - 도구는 스토어의 get/put 메서드를 사용하여 네임스페이스 스토리지에 액세스할 수 있습니다
        - 스토어 주입에는 스토어 인스턴스로 그래프를 컴파일해야 합니다
        - 여러 도구가 데이터 일관성을 위해 동일한 스토어 인스턴스를 공유할 수 있습니다
    """


def _is_injection(
    type_arg: Any,
    injection_type: type[InjectedState | InjectedStore | ToolRuntime],
) -> bool:
    """타입 인수가 주입 어노테이션을 나타내는지 확인합니다.

    이 유틸리티 함수는 타입 어노테이션이 인수가 상태 또는 스토어 데이터와 함께 주입되어야
    함을 나타내는지 여부를 결정합니다. 직접 어노테이션과 Union 또는 Annotated 타입 내의
    중첩 어노테이션을 모두 처리합니다.

    Args:
        type_arg: 주입 어노테이션을 확인할 타입 인수입니다.
        injection_type: 찾을 주입 타입입니다 (InjectedState 또는 InjectedStore).

    Returns:
        타입 인수에 지정된 주입 어노테이션이 포함된 경우 True입니다.
    """
    if isinstance(type_arg, injection_type) or (
        isinstance(type_arg, type) and issubclass(type_arg, injection_type)
    ):
        return True
    origin_ = get_origin(type_arg)
    if origin_ is Union or origin_ is Annotated:
        return any(_is_injection(ta, injection_type) for ta in get_args(type_arg))
    return False


def _get_state_args(tool: BaseTool) -> dict[str, str | None]:
    """도구 어노테이션에서 상태 주입 매핑을 추출합니다.

    이 함수는 도구의 입력 스키마를 분석하여 그래프 상태와 함께 주입되어야 하는
    인수를 식별합니다. InjectedState 어노테이션을 처리하여 도구 인수 이름에서
    상태 필드 이름으로의 매핑을 구축합니다.

    Args:
        tool: 상태 주입 요구 사항을 분석할 도구입니다.

    Returns:
        도구 인수 이름을 상태 필드 이름에 매핑하는 딕셔너리입니다. 필드 이름이
        None인 경우 해당 인수에 전체 상태가 주입되어야 합니다.
    """
    full_schema = tool.get_input_schema()
    tool_args_to_state_fields: dict = {}

    for name, type_ in get_all_basemodel_annotations(full_schema).items():
        injections = [
            type_arg for type_arg in get_args(type_) if _is_injection(type_arg, InjectedState)
        ]
        if len(injections) > 1:
            msg = (
                "A tool argument should not be annotated with InjectedState more than "
                f"once. Received arg {name} with annotations {injections}."
            )
            raise ValueError(msg)
        if len(injections) == 1:
            injection = injections[0]
            if isinstance(injection, InjectedState) and injection.field:
                tool_args_to_state_fields[name] = injection.field
            else:
                tool_args_to_state_fields[name] = None
        else:
            pass
    return tool_args_to_state_fields


def _get_store_arg(tool: BaseTool) -> str | None:
    """도구 어노테이션에서 스토어 주입 인수를 추출합니다.

    이 함수는 도구의 입력 스키마를 분석하여 그래프 스토어와 함께 주입되어야 하는
    인수를 식별합니다. 도구당 하나의 스토어 인수만 지원됩니다.

    Args:
        tool: 스토어 주입 요구 사항을 분석할 도구입니다.

    Returns:
        스토어 주입을 받아야 하는 인수의 이름이거나, 스토어 주입이 필요하지 않은 경우
        None입니다.

    Raises:
        ValueError: 도구 인수에 여러 InjectedStore 어노테이션이 있는 경우 발생합니다.
    """
    full_schema = tool.get_input_schema()
    for name, type_ in get_all_basemodel_annotations(full_schema).items():
        injections = [
            type_arg for type_arg in get_args(type_) if _is_injection(type_arg, InjectedStore)
        ]
        if len(injections) > 1:
            msg = (
                "A tool argument should not be annotated with InjectedStore more than "
                f"once. Received arg {name} with annotations {injections}."
            )
            raise ValueError(msg)
        if len(injections) == 1:
            return name

    return None


def _get_runtime_arg(tool: BaseTool) -> str | None:
    """도구 어노테이션에서 런타임 주입 인수를 추출합니다.

    이 함수는 도구의 입력 스키마를 분석하여 ToolRuntime 인스턴스와 함께 주입되어야 하는
    인수를 식별합니다. 도구당 하나의 런타임 인수만 지원됩니다.

    Args:
        tool: 런타임 주입 요구 사항을 분석할 도구입니다.

    Returns:
        런타임 주입을 받아야 하는 인수의 이름이거나, 런타임 주입이 필요하지 않은 경우
        None입니다.

    Raises:
        ValueError: 도구 인수에 여러 ToolRuntime 어노테이션이 있는 경우 발생합니다.
    """
    full_schema = tool.get_input_schema()
    for name, type_ in get_all_basemodel_annotations(full_schema).items():
        # 매개변수 이름이 "runtime"인지 확인합니다 (타입과 관계없이)
        if name == "runtime":
            return name
        # 타입 자체가 ToolRuntime인지 확인합니다 (직접 사용)
        if _is_injection(type_, ToolRuntime):
            return name
        # ToolRuntime이 Annotated args에 있는지 확인합니다
        injections = [
            type_arg for type_arg in get_args(type_) if _is_injection(type_arg, ToolRuntime)
        ]
        if len(injections) > 1:
            msg = (
                "A tool argument should not be annotated with ToolRuntime more than "
                f"once. Received arg {name} with annotations {injections}."
            )
            raise ValueError(msg)
        if len(injections) == 1:
            return name

    return None
