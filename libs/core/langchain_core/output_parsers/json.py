"""JSON 출력을 위한 파서."""

from __future__ import annotations

import json
from json import JSONDecodeError
from typing import Annotated, Any, TypeVar

import jsonpatch  # type: ignore[import-untyped]
import pydantic
from pydantic import SkipValidation
from pydantic.v1 import BaseModel
from typing_extensions import override

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers.format_instructions import JSON_FORMAT_INSTRUCTIONS
from langchain_core.output_parsers.transform import BaseCumulativeTransformOutputParser
from langchain_core.outputs import Generation
from langchain_core.utils.json import (
    parse_and_check_json_markdown,
    parse_json_markdown,
    parse_partial_json,
)

# Union type needs to be last assignment to PydanticBaseModel to make mypy happy.
PydanticBaseModel = BaseModel | pydantic.BaseModel

TBaseModel = TypeVar("TBaseModel", bound=PydanticBaseModel)


class JsonOutputParser(BaseCumulativeTransformOutputParser[Any]):
    """LLM 호출의 출력을 JSON 객체로 파싱합니다.

    스트리밍 모드에서 사용될 때, 지금까지 반환된 모든 키를 포함하는
    부분 JSON 객체를 생성합니다.

    스트리밍에서 `diff`가 `True`로 설정되면, 이전 객체와 현재 객체
    사이의 차이를 설명하는 JSONPatch 작업을 생성합니다.
    """

    pydantic_object: Annotated[type[TBaseModel] | None, SkipValidation()] = None  # type: ignore[valid-type]
    """검증에 사용할 Pydantic 객체입니다.
    `None`이면 검증이 수행되지 않습니다."""

    @override
    def _diff(self, prev: Any | None, next: Any) -> Any:
        return jsonpatch.make_patch(prev, next).patch

    @staticmethod
    def _get_schema(pydantic_object: type[TBaseModel]) -> dict[str, Any]:
        if issubclass(pydantic_object, pydantic.BaseModel):
            return pydantic_object.model_json_schema()
        return pydantic_object.schema()

    @override
    def parse_result(self, result: list[Generation], *, partial: bool = False) -> Any:
        """LLM 호출의 결과를 JSON 객체로 파싱합니다.

        Args:
            result: LLM 호출의 결과입니다.
            partial: 부분 JSON 객체를 파싱할지 여부입니다.
                `True`이면, 출력은 지금까지 반환된 모든 키를 포함하는
                JSON 객체가 됩니다.
                `False`이면, 출력은 완전한 JSON 객체가 됩니다.

        Returns:
            파싱된 JSON 객체입니다.

        Raises:
            OutputParserException: 출력이 유효한 JSON이 아닌 경우 발생합니다.
        """
        text = result[0].text
        text = text.strip()
        if partial:
            try:
                return parse_json_markdown(text)
            except JSONDecodeError:
                return None
        else:
            try:
                return parse_json_markdown(text)
            except JSONDecodeError as e:
                msg = f"Invalid json output: {text}"
                raise OutputParserException(msg, llm_output=text) from e

    def parse(self, text: str) -> Any:
        """LLM 호출의 출력을 JSON 객체로 파싱합니다.

        Args:
            text: LLM 호출의 출력입니다.

        Returns:
            파싱된 JSON 객체입니다.
        """
        return self.parse_result([Generation(text=text)])

    def get_format_instructions(self) -> str:
        """JSON 출력에 대한 형식 지침을 반환합니다.

        Returns:
            JSON 출력에 대한 형식 지침입니다.
        """
        if self.pydantic_object is None:
            return "Return a JSON object."
        # Copy schema to avoid altering original Pydantic schema.
        schema = dict(self._get_schema(self.pydantic_object).items())

        # Remove extraneous fields.
        reduced_schema = schema
        if "title" in reduced_schema:
            del reduced_schema["title"]
        if "type" in reduced_schema:
            del reduced_schema["type"]
        # Ensure json in context is well-formed with double quotes.
        schema_str = json.dumps(reduced_schema, ensure_ascii=False)
        return JSON_FORMAT_INSTRUCTIONS.format(schema=schema_str)

    @property
    def _type(self) -> str:
        return "simple_json_output_parser"


# For backwards compatibility
SimpleJsonOutputParser = JsonOutputParser


__all__ = [
    "JsonOutputParser",
    "SimpleJsonOutputParser",  # For backwards compatibility
    "parse_and_check_json_markdown",  # For backwards compatibility
    "parse_partial_json",  # For backwards compatibility
]
