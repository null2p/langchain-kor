"""도구를 위한 메시지입니다."""

import json
from typing import Any, Literal, cast, overload
from uuid import UUID

from pydantic import Field, model_validator
from typing_extensions import NotRequired, TypedDict, override

from langchain_core.messages import content as types
from langchain_core.messages.base import BaseMessage, BaseMessageChunk, merge_content
from langchain_core.messages.content import InvalidToolCall
from langchain_core.utils._merge import merge_dicts, merge_obj


class ToolOutputMixin:
    """도구가 직접 반환할 수 있는 객체를 위한 Mixin입니다.

    사용자 정의 BaseTool이 `ToolCall`로 호출되고 사용자 정의 코드의 출력이
    `ToolOutputMixin`의 인스턴스가 아닌 경우, 출력은 자동으로 문자열로 변환되어
    `ToolMessage`로 래핑됩니다.

    """


class ToolMessage(BaseMessage, ToolOutputMixin):
    """도구 실행 결과를 모델에 다시 전달하기 위한 메시지입니다.

    `ToolMessage` 객체는 도구 호출의 결과를 포함합니다. 일반적으로 결과는
    `content` 필드 내에 인코딩됩니다.

    Example: id가 있는 도구 호출에서 `42` 결과를 나타내는 `ToolMessage`

    ```python
    from langchain_core.messages import ToolMessage

    ToolMessage(content="42", tool_call_id="call_Jja7J89XsjrOLA5r!MEOW!SL")
    ```

    Example: 도구 출력의 일부만 모델에 전송되고
    전체 출력이 artifact에 전달되는 `ToolMessage`

    ```python
    from langchain_core.messages import ToolMessage

    tool_output = {
        "stdout": "From the graph we can see that the correlation between "
        "x and y is ...",
        "stderr": None,
        "artifacts": {"type": "image", "base64_data": "/9j/4gIcSU..."},
    }

    ToolMessage(
        content=tool_output["stdout"],
        artifact=tool_output,
        tool_call_id="call_Jja7J89XsjrOLA5r!MEOW!SL",
    )
    ```

    `tool_call_id` 필드는 도구 호출 요청과 도구 호출 응답을 연결하는 데 사용됩니다.
    채팅 모델이 여러 도구 호출을 병렬로 요청할 수 있는 상황에서 유용합니다.

    """

    tool_call_id: str
    """이 메시지가 응답하는 도구 호출입니다."""

    type: Literal["tool"] = "tool"
    """메시지의 타입입니다 (직렬화에 사용됨)."""

    artifact: Any = None
    """모델에 전송되지 않는 도구 실행의 아티팩트입니다.

    메시지 내용과 다른 경우에만 지정해야 합니다. 예를 들어, 전체 도구 출력의
    일부만 메시지 내용으로 전달되지만 전체 출력이 코드의 다른 부분에서 필요한 경우입니다.

    """

    status: Literal["success", "error"] = "success"
    """도구 호출의 상태입니다."""

    additional_kwargs: dict = Field(default_factory=dict, repr=False)
    """현재 `BaseMessage`에서 상속되지만 사용되지 않습니다."""
    response_metadata: dict = Field(default_factory=dict, repr=False)
    """현재 `BaseMessage`에서 상속되지만 사용되지 않습니다."""

    @model_validator(mode="before")
    @classmethod
    def coerce_args(cls, values: dict) -> dict:
        """모델 인자를 올바른 타입으로 변환합니다.

        Args:
            values: 모델 인자입니다.

        """
        content = values["content"]
        if isinstance(content, tuple):
            content = list(content)

        if not isinstance(content, (str, list)):
            try:
                values["content"] = str(content)
            except ValueError as e:
                msg = (
                    "ToolMessage content should be a string or a list of string/dicts. "
                    f"Received:\n\n{content=}\n\n which could not be coerced into a "
                    "string."
                )
                raise ValueError(msg) from e
        elif isinstance(content, list):
            values["content"] = []
            for i, x in enumerate(content):
                if not isinstance(x, (str, dict)):
                    try:
                        values["content"].append(str(x))
                    except ValueError as e:
                        msg = (
                            "ToolMessage content should be a string or a list of "
                            "string/dicts. Received a list but "
                            f"element ToolMessage.content[{i}] is not a dict and could "
                            f"not be coerced to a string.:\n\n{x}"
                        )
                        raise ValueError(msg) from e
                else:
                    values["content"].append(x)

        tool_call_id = values["tool_call_id"]
        if isinstance(tool_call_id, (UUID, int, float)):
            values["tool_call_id"] = str(tool_call_id)
        return values

    @overload
    def __init__(
        self,
        content: str | list[str | dict],
        **kwargs: Any,
    ) -> None: ...

    @overload
    def __init__(
        self,
        content: str | list[str | dict] | None = None,
        content_blocks: list[types.ContentBlock] | None = None,
        **kwargs: Any,
    ) -> None: ...

    def __init__(
        self,
        content: str | list[str | dict] | None = None,
        content_blocks: list[types.ContentBlock] | None = None,
        **kwargs: Any,
    ) -> None:
        """`ToolMessage`를 초기화합니다.

        타이핑을 위해 `content`를 위치 인자로 지정하거나 `content_blocks`를 지정합니다.

        Args:
            content: 메시지의 내용입니다.
            content_blocks: 타입이 지정된 표준 내용입니다.
            **kwargs: 추가 필드입니다.
        """
        if content_blocks is not None:
            super().__init__(
                content=cast("str | list[str | dict]", content_blocks),
                **kwargs,
            )
        else:
            super().__init__(content=content, **kwargs)


class ToolMessageChunk(ToolMessage, BaseMessageChunk):
    """도구 메시지 청크입니다."""

    # Ignoring mypy re-assignment here since we're overriding the value
    # to make sure that the chunk variant can be discriminated from the
    # non-chunk variant.
    type: Literal["ToolMessageChunk"] = "ToolMessageChunk"  # type: ignore[assignment]

    @override
    def __add__(self, other: Any) -> BaseMessageChunk:  # type: ignore[override]
        if isinstance(other, ToolMessageChunk):
            if self.tool_call_id != other.tool_call_id:
                msg = "Cannot concatenate ToolMessageChunks with different names."
                raise ValueError(msg)

            return self.__class__(
                tool_call_id=self.tool_call_id,
                content=merge_content(self.content, other.content),
                artifact=merge_obj(self.artifact, other.artifact),
                additional_kwargs=merge_dicts(
                    self.additional_kwargs, other.additional_kwargs
                ),
                response_metadata=merge_dicts(
                    self.response_metadata, other.response_metadata
                ),
                id=self.id,
                status=_merge_status(self.status, other.status),
            )

        return super().__add__(other)


class ToolCall(TypedDict):
    """AI의 도구 호출 요청을 나타냅니다.

    Example:
        ```python
        {"name": "foo", "args": {"a": 1}, "id": "123"}
        ```

        이것은 인자 `{"a": 1}`와 식별자 `'123'`을 사용하여
        `'foo'`라는 이름의 도구를 호출하는 요청을 나타냅니다.

    """

    name: str
    """호출할 도구의 이름입니다."""
    args: dict[str, Any]
    """도구 호출의 인자입니다."""
    id: str | None
    """도구 호출과 연관된 식별자입니다.

    여러 동시 도구 호출이 이루어질 때 이벤트에서 도구 호출 요청과
    도구 호출 결과를 연결하기 위해 식별자가 필요합니다.

    """
    type: NotRequired[Literal["tool_call"]]


def tool_call(
    *,
    name: str,
    args: dict[str, Any],
    id: str | None,
) -> ToolCall:
    """도구 호출을 생성합니다.

    Args:
        name: 호출할 도구의 이름입니다.
        args: 도구 호출의 인자입니다.
        id: 도구 호출과 연관된 식별자입니다.

    Returns:
        생성된 도구 호출입니다.
    """
    return ToolCall(name=name, args=args, id=id, type="tool_call")


class ToolCallChunk(TypedDict):
    """도구 호출의 청크입니다 (스트리밍 시 생성됨).

    `ToolCallChunk`를 병합할 때 (예: `AIMessageChunk.__add__`를 통해),
    모든 문자열 속성이 연결됩니다. `index` 값이 같고 None이 아닌 경우에만 청크가 병합됩니다.

    Example:
    ```python
    left_chunks = [ToolCallChunk(name="foo", args='{"a":', index=0)]
    right_chunks = [ToolCallChunk(name=None, args="1}", index=0)]

    (
        AIMessageChunk(content="", tool_call_chunks=left_chunks)
        + AIMessageChunk(content="", tool_call_chunks=right_chunks)
    ).tool_call_chunks == [ToolCallChunk(name="foo", args='{"a":1}', index=0)]
    ```
    """

    name: str | None
    """호출할 도구의 이름입니다."""
    args: str | None
    """도구 호출의 인자입니다."""
    id: str | None
    """도구 호출과 연관된 식별자입니다."""
    index: int | None
    """시퀀스에서 도구 호출의 인덱스입니다."""
    type: NotRequired[Literal["tool_call_chunk"]]


def tool_call_chunk(
    *,
    name: str | None = None,
    args: str | None = None,
    id: str | None = None,
    index: int | None = None,
) -> ToolCallChunk:
    """도구 호출 청크를 생성합니다.

    Args:
        name: 호출할 도구의 이름입니다.
        args: 도구 호출의 인자입니다.
        id: 도구 호출과 연관된 식별자입니다.
        index: 시퀀스에서 도구 호출의 인덱스입니다.

    Returns:
        생성된 도구 호출 청크입니다.
    """
    return ToolCallChunk(
        name=name, args=args, id=id, index=index, type="tool_call_chunk"
    )


def invalid_tool_call(
    *,
    name: str | None = None,
    args: str | None = None,
    id: str | None = None,
    error: str | None = None,
) -> InvalidToolCall:
    """유효하지 않은 도구 호출을 생성합니다.

    Args:
        name: 호출할 도구의 이름입니다.
        args: 도구 호출의 인자입니다.
        id: 도구 호출과 연관된 식별자입니다.
        error: 도구 호출과 연관된 오류 메시지입니다.

    Returns:
        생성된 유효하지 않은 도구 호출입니다.
    """
    return InvalidToolCall(
        name=name, args=args, id=id, error=error, type="invalid_tool_call"
    )


def default_tool_parser(
    raw_tool_calls: list[dict],
) -> tuple[list[ToolCall], list[InvalidToolCall]]:
    """도구의 최선의 노력 파싱입니다.

    Args:
        raw_tool_calls: 파싱할 원시 도구 호출 딕셔너리 목록입니다.

    Returns:
        도구 호출 및 유효하지 않은 도구 호출의 목록입니다.
    """
    tool_calls = []
    invalid_tool_calls = []
    for raw_tool_call in raw_tool_calls:
        if "function" not in raw_tool_call:
            continue
        function_name = raw_tool_call["function"]["name"]
        try:
            function_args = json.loads(raw_tool_call["function"]["arguments"])
            parsed = tool_call(
                name=function_name or "",
                args=function_args or {},
                id=raw_tool_call.get("id"),
            )
            tool_calls.append(parsed)
        except json.JSONDecodeError:
            invalid_tool_calls.append(
                invalid_tool_call(
                    name=function_name,
                    args=raw_tool_call["function"]["arguments"],
                    id=raw_tool_call.get("id"),
                    error=None,
                )
            )
    return tool_calls, invalid_tool_calls


def default_tool_chunk_parser(raw_tool_calls: list[dict]) -> list[ToolCallChunk]:
    """도구 청크의 최선의 노력 파싱입니다.

    Args:
        raw_tool_calls: 파싱할 원시 도구 호출 딕셔너리 목록입니다.

    Returns:
        파싱된 ToolCallChunk 객체의 목록입니다.
    """
    tool_call_chunks = []
    for tool_call in raw_tool_calls:
        if "function" not in tool_call:
            function_args = None
            function_name = None
        else:
            function_args = tool_call["function"]["arguments"]
            function_name = tool_call["function"]["name"]
        parsed = tool_call_chunk(
            name=function_name,
            args=function_args,
            id=tool_call.get("id"),
            index=tool_call.get("index"),
        )
        tool_call_chunks.append(parsed)
    return tool_call_chunks


def _merge_status(
    left: Literal["success", "error"], right: Literal["success", "error"]
) -> Literal["success", "error"]:
    return "error" if "error" in {left, right} else "success"
