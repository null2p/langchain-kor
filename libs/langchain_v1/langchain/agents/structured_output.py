"""에이전트 응답 형식을 설정하기 위한 타입입니다."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, is_dataclass
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, TypeAdapter
from typing_extensions import Self, is_typeddict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from langchain_core.messages import AIMessage

# Supported schema types: Pydantic models, dataclasses, TypedDict, JSON schema dicts
SchemaT = TypeVar("SchemaT")

SchemaKind = Literal["pydantic", "dataclass", "typeddict", "json_schema"]


class StructuredOutputError(Exception):
    """구조화된 출력 오류의 기본 클래스입니다."""


class MultipleStructuredOutputsError(StructuredOutputError):
    """모델이 하나만 예상되는데 여러 구조화된 출력 도구 호출을 반환할 때 발생합니다."""

    def __init__(self, tool_names: list[str]) -> None:
        """`MultipleStructuredOutputsError`를 초기화합니다.

        Args:
            tool_names: 구조화된 출력을 위해 호출된 도구의 이름입니다.
        """
        self.tool_names = tool_names

        super().__init__(
            "Model incorrectly returned multiple structured responses "
            f"({', '.join(tool_names)}) when only one is expected."
        )


class StructuredOutputValidationError(StructuredOutputError):
    """구조화된 출력 도구 호출 인수가 스키마에 따라 파싱에 실패할 때 발생합니다."""

    def __init__(self, tool_name: str, source: Exception) -> None:
        """`StructuredOutputValidationError`를 초기화합니다.

        Args:
            tool_name: 실패한 도구의 이름입니다.
            source: 발생한 예외입니다.
        """
        self.tool_name = tool_name
        self.source = source
        super().__init__(f"Failed to parse structured output for tool '{tool_name}': {source}.")


def _parse_with_schema(
    schema: type[SchemaT] | dict, schema_kind: SchemaKind, data: dict[str, Any]
) -> Any:
    """지원되는 모든 스키마 타입을 사용하여 데이터를 파싱합니다.

    Args:
        schema: 스키마 타입(Pydantic 모델, `dataclass` 또는 `TypedDict`)입니다.
        schema_kind: `"pydantic"`, `"dataclass"`, `"typeddict"` 또는
            `"json_schema"` 중 하나입니다.
        data: 파싱할 데이터입니다.

    Returns:
        스키마 타입에 따라 파싱된 인스턴스입니다.

    Raises:
        ValueError: 파싱이 실패한 경우 발생합니다.
    """
    if schema_kind == "json_schema":
        return data
    try:
        adapter: TypeAdapter[SchemaT] = TypeAdapter(schema)
        return adapter.validate_python(data)
    except Exception as e:
        schema_name = getattr(schema, "__name__", str(schema))
        msg = f"Failed to parse data to {schema_name}: {e}"
        raise ValueError(msg) from e


@dataclass(init=False)
class _SchemaSpec(Generic[SchemaT]):
    """구조화된 출력 스키마를 설명합니다."""

    schema: type[SchemaT]
    """응답의 스키마로, Pydantic 모델, `dataclass`, `TypedDict` 또는
    JSON 스키마 딕셔너리일 수 있습니다."""

    name: str
    """도구 호출에 사용되는 스키마의 이름입니다.

    제공되지 않으면 모델 이름이 되거나 JSON 스키마인 경우 `"response_format"`이 됩니다.
    """

    description: str
    """스키마의 사용자 정의 설명입니다.

    제공되지 않으면 모델의 docstring을 사용합니다.
    """

    schema_kind: SchemaKind
    """스키마의 종류입니다."""

    json_schema: dict[str, Any]
    """스키마와 연결된 JSON 스키마입니다."""

    strict: bool = False
    """스키마의 엄격한 검증을 강제할지 여부입니다."""

    def __init__(
        self,
        schema: type[SchemaT],
        *,
        name: str | None = None,
        description: str | None = None,
        strict: bool = False,
    ) -> None:
        """스키마와 선택적 매개변수로 SchemaSpec을 초기화합니다."""
        self.schema = schema

        if name:
            self.name = name
        elif isinstance(schema, dict):
            self.name = str(schema.get("title", f"response_format_{str(uuid.uuid4())[:4]}"))
        else:
            self.name = str(getattr(schema, "__name__", f"response_format_{str(uuid.uuid4())[:4]}"))

        self.description = description or (
            schema.get("description", "")
            if isinstance(schema, dict)
            else getattr(schema, "__doc__", None) or ""
        )

        self.strict = strict

        if isinstance(schema, dict):
            self.schema_kind = "json_schema"
            self.json_schema = schema
        elif isinstance(schema, type) and issubclass(schema, BaseModel):
            self.schema_kind = "pydantic"
            self.json_schema = schema.model_json_schema()
        elif is_dataclass(schema):
            self.schema_kind = "dataclass"
            self.json_schema = TypeAdapter(schema).json_schema()
        elif is_typeddict(schema):
            self.schema_kind = "typeddict"
            self.json_schema = TypeAdapter(schema).json_schema()
        else:
            msg = (
                f"Unsupported schema type: {type(schema)}. "
                f"Supported types: Pydantic models, dataclasses, TypedDicts, and JSON schema dicts."
            )
            raise ValueError(msg)


@dataclass(init=False)
class ToolStrategy(Generic[SchemaT]):
    """모델 응답에 도구 호출 전략을 사용합니다."""

    schema: type[SchemaT]
    """도구 호출의 스키마입니다."""

    schema_specs: list[_SchemaSpec[SchemaT]]
    """도구 호출의 스키마 사양입니다."""

    tool_message_content: str | None
    """모델이 인위적인 구조화된 출력 도구를 호출할 때 반환될 도구 메시지의 내용입니다."""

    handle_errors: (
        bool | str | type[Exception] | tuple[type[Exception], ...] | Callable[[Exception], str]
    )
    """`ToolStrategy`를 통한 구조화된 출력에 대한 오류 처리 전략입니다.

    - `True`: 기본 오류 템플릿으로 모든 오류를 포착합니다
    - `str`: 이 사용자 정의 메시지로 모든 오류를 포착합니다
    - `type[Exception]`: 기본 메시지로 이 예외 타입만 포착합니다
    - `tuple[type[Exception], ...]`: 기본 메시지로 이러한 예외 타입만 포착합니다
    - `Callable[[Exception], str]`: 오류 메시지를 반환하는 사용자 정의 함수입니다
    - `False`: 재시도 없이 예외를 전파합니다
    """

    def __init__(
        self,
        schema: type[SchemaT],
        *,
        tool_message_content: str | None = None,
        handle_errors: bool
        | str
        | type[Exception]
        | tuple[type[Exception], ...]
        | Callable[[Exception], str] = True,
    ) -> None:
        """`ToolStrategy`를 초기화합니다.

        스키마, 도구 메시지 내용 및 오류 처리 전략으로 `ToolStrategy`를 초기화합니다.
        """
        self.schema = schema
        self.tool_message_content = tool_message_content
        self.handle_errors = handle_errors

        def _iter_variants(schema: Any) -> Iterable[Any]:
            """Yield leaf variants from Union and JSON Schema oneOf."""
            if get_origin(schema) in (UnionType, Union):
                for arg in get_args(schema):
                    yield from _iter_variants(arg)
                return

            if isinstance(schema, dict) and "oneOf" in schema:
                for sub in schema.get("oneOf", []):
                    yield from _iter_variants(sub)
                return

            yield schema

        self.schema_specs = [_SchemaSpec(s) for s in _iter_variants(schema)]


@dataclass(init=False)
class ProviderStrategy(Generic[SchemaT]):
    """모델 제공자의 기본 구조화된 출력 방법을 사용합니다."""

    schema: type[SchemaT]
    """기본 모드의 스키마입니다."""

    schema_spec: _SchemaSpec[SchemaT]
    """기본 모드의 스키마 사양입니다."""

    def __init__(
        self,
        schema: type[SchemaT],
    ) -> None:
        """스키마로 ProviderStrategy를 초기화합니다."""
        self.schema = schema
        self.schema_spec = _SchemaSpec(schema)

    def to_model_kwargs(self) -> dict[str, Any]:
        """구조화된 출력을 강제하기 위해 모델에 바인딩할 kwargs로 변환합니다."""
        # OpenAI:
        # - see https://platform.openai.com/docs/guides/structured-outputs
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": self.schema_spec.name,
                "schema": self.schema_spec.json_schema,
            },
        }
        return {"response_format": response_format}


@dataclass
class OutputToolBinding(Generic[SchemaT]):
    """구조화된 출력 도구 메타데이터를 추적하기 위한 정보입니다.

    여기에는 도구 호출을 통해 생성된 구조화된 응답을 처리하는 데 필요한 모든 정보가
    포함되어 있으며, 원본 스키마, 타입 분류 및 도구 전략에서 사용하는 해당 도구 구현이
    포함됩니다.
    """

    schema: type[SchemaT]
    """구조화된 출력을 위해 제공된 원본 스키마입니다
    (Pydantic 모델, dataclass, TypedDict 또는 JSON 스키마 딕셔너리)."""

    schema_kind: SchemaKind
    """적절한 응답 구성을 위한 스키마 타입의 분류입니다."""

    tool: BaseTool
    """모델 바인딩을 위해 스키마에서 생성된 LangChain 도구 인스턴스입니다."""

    @classmethod
    def from_schema_spec(cls, schema_spec: _SchemaSpec[SchemaT]) -> Self:
        """`SchemaSpec`에서 `OutputToolBinding` 인스턴스를 생성합니다.

        Args:
            schema_spec: 변환할 `SchemaSpec`입니다.

        Returns:
            적절한 도구가 생성된 `OutputToolBinding` 인스턴스입니다.
        """
        return cls(
            schema=schema_spec.schema,
            schema_kind=schema_spec.schema_kind,
            tool=StructuredTool(
                args_schema=schema_spec.json_schema,
                name=schema_spec.name,
                description=schema_spec.description,
            ),
        )

    def parse(self, tool_args: dict[str, Any]) -> SchemaT:
        """스키마에 따라 도구 인수를 파싱합니다.

        Args:
            tool_args: 도구 호출의 인수입니다.

        Returns:
            스키마 타입에 따라 파싱된 응답입니다.

        Raises:
            ValueError: 파싱이 실패한 경우 발생합니다.
        """
        return _parse_with_schema(self.schema, self.schema_kind, tool_args)


@dataclass
class ProviderStrategyBinding(Generic[SchemaT]):
    """기본 구조화된 출력 메타데이터를 추적하기 위한 정보입니다.

    여기에는 기본 제공자 출력을 통해 생성된 구조화된 응답을 처리하는 데 필요한 모든
    정보가 포함되어 있으며, 원본 스키마, 타입 분류 및 제공자가 강제하는 JSON에 대한
    파싱 로직이 포함됩니다.
    """

    schema: type[SchemaT]
    """구조화된 출력을 위해 제공된 원본 스키마입니다
    (Pydantic 모델, `dataclass`, `TypedDict` 또는 JSON 스키마 딕셔너리)."""

    schema_kind: SchemaKind
    """적절한 응답 구성을 위한 스키마 타입의 분류입니다."""

    @classmethod
    def from_schema_spec(cls, schema_spec: _SchemaSpec[SchemaT]) -> Self:
        """`SchemaSpec`에서 `ProviderStrategyBinding` 인스턴스를 생성합니다.

        Args:
            schema_spec: 변환할 `SchemaSpec`입니다.

        Returns:
            기본 구조화된 출력을 파싱하기 위한 `ProviderStrategyBinding` 인스턴스입니다.
        """
        return cls(
            schema=schema_spec.schema,
            schema_kind=schema_spec.schema_kind,
        )

    def parse(self, response: AIMessage) -> SchemaT:
        """스키마에 따라 `AIMessage` 내용을 파싱합니다.

        Args:
            response: 구조화된 출력을 포함하는 `AIMessage`입니다.

        Returns:
            스키마에 따라 파싱된 응답입니다.

        Raises:
            ValueError: 텍스트 추출, JSON 파싱 또는 스키마 검증이 실패한 경우 발생합니다.
        """
        # Extract text content from AIMessage and parse as JSON
        raw_text = self._extract_text_content_from_message(response)

        import json

        try:
            data = json.loads(raw_text)
        except Exception as e:
            schema_name = getattr(self.schema, "__name__", "response_format")
            msg = (
                f"Native structured output expected valid JSON for {schema_name}, "
                f"but parsing failed: {e}."
            )
            raise ValueError(msg) from e

        # Parse according to schema
        return _parse_with_schema(self.schema, self.schema_kind, data)

    def _extract_text_content_from_message(self, message: AIMessage) -> str:
        """AIMessage에서 텍스트 내용을 추출합니다.

        Args:
            message: 텍스트를 추출할 AI 메시지입니다.

        Returns:
            추출된 텍스트 내용입니다.
        """
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for c in content:
                if isinstance(c, dict):
                    if c.get("type") == "text" and "text" in c:
                        parts.append(str(c["text"]))
                    elif "content" in c and isinstance(c["content"], str):
                        parts.append(c["content"])
                else:
                    parts.append(str(c))
            return "".join(parts)
        return str(content)


class AutoStrategy(Generic[SchemaT]):
    """구조화된 출력에 대한 최상의 전략을 자동으로 선택합니다."""

    schema: type[SchemaT]
    """자동 모드의 스키마입니다."""

    def __init__(
        self,
        schema: type[SchemaT],
    ) -> None:
        """스키마로 AutoStrategy를 초기화합니다."""
        self.schema = schema


ResponseFormat = ToolStrategy[SchemaT] | ProviderStrategy[SchemaT] | AutoStrategy[SchemaT]
