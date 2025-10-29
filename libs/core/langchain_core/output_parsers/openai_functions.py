"""OpenAI 함수 출력용 파서."""

import copy
import json
from types import GenericAlias
from typing import Any

import jsonpatch  # type: ignore[import-untyped]
from pydantic import BaseModel, model_validator
from pydantic.v1 import BaseModel as BaseModelV1
from typing_extensions import override

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import (
    BaseCumulativeTransformOutputParser,
    BaseGenerationOutputParser,
)
from langchain_core.output_parsers.json import parse_partial_json
from langchain_core.outputs import ChatGeneration, Generation


class OutputFunctionsParser(BaseGenerationOutputParser[Any]):
    """값 집합 중 하나인 출력을 파싱합니다."""

    args_only: bool = True
    """함수 호출의 인수만 반환할지 여부입니다."""

    @override
    def parse_result(self, result: list[Generation], *, partial: bool = False) -> Any:
        """LLM 호출 결과를 JSON 객체로 파싱합니다.

        Args:
            result: LLM 호출의 결과입니다.
            partial: 부분 JSON 객체를 파싱할지 여부입니다.

        Returns:
            파싱된 JSON 객체를 반환합니다.

        Raises:
            `OutputParserException`: 출력이 유효한 JSON이 아닌 경우 발생합니다.
        """
        generation = result[0]
        if not isinstance(generation, ChatGeneration):
            msg = "This output parser can only be used with a chat generation."
            raise OutputParserException(msg)
        message = generation.message
        try:
            func_call = copy.deepcopy(message.additional_kwargs["function_call"])
        except KeyError as exc:
            msg = f"Could not parse function call: {exc}"
            raise OutputParserException(msg) from exc

        if self.args_only:
            return func_call["arguments"]
        return func_call


class JsonOutputFunctionsParser(BaseCumulativeTransformOutputParser[Any]):
    """출력을 JSON 객체로 파싱합니다."""

    strict: bool = False
    """JSON 비준수 문자열을 허용할지 여부입니다.

    참조: https://docs.python.org/3/library/json.html#encoders-and-decoders

    파싱된 출력에 유니코드 문자나 개행 문자가 포함될 수 있을 때 유용합니다.
    """

    args_only: bool = True
    """함수 호출의 인수만 반환할지 여부입니다."""

    @property
    def _type(self) -> str:
        return "json_functions"

    @override
    def _diff(self, prev: Any | None, next: Any) -> Any:
        return jsonpatch.make_patch(prev, next).patch

    def parse_result(self, result: list[Generation], *, partial: bool = False) -> Any:
        """Parse the result of an LLM call to a JSON object.

        Args:
            result: The result of the LLM call.
            partial: Whether to parse partial JSON objects.

        Returns:
            The parsed JSON object.

        Raises:
            OutputParserExcept`ion: If the output is not valid JSON.
        """
        if len(result) != 1:
            msg = f"Expected exactly one result, but got {len(result)}"
            raise OutputParserException(msg)
        generation = result[0]
        if not isinstance(generation, ChatGeneration):
            msg = "This output parser can only be used with a chat generation."
            raise OutputParserException(msg)
        message = generation.message
        try:
            function_call = message.additional_kwargs["function_call"]
        except KeyError as exc:
            if partial:
                return None
            msg = f"Could not parse function call: {exc}"
            raise OutputParserException(msg) from exc
        try:
            if partial:
                try:
                    if self.args_only:
                        return parse_partial_json(
                            function_call["arguments"], strict=self.strict
                        )
                    return {
                        **function_call,
                        "arguments": parse_partial_json(
                            function_call["arguments"], strict=self.strict
                        ),
                    }
                except json.JSONDecodeError:
                    return None
            elif self.args_only:
                try:
                    return json.loads(function_call["arguments"], strict=self.strict)
                except (json.JSONDecodeError, TypeError) as exc:
                    msg = f"Could not parse function call data: {exc}"
                    raise OutputParserException(msg) from exc
            else:
                try:
                    return {
                        **function_call,
                        "arguments": json.loads(
                            function_call["arguments"], strict=self.strict
                        ),
                    }
                except (json.JSONDecodeError, TypeError) as exc:
                    msg = f"Could not parse function call data: {exc}"
                    raise OutputParserException(msg) from exc
        except KeyError:
            return None

    # This method would be called by the default implementation of `parse_result`
    # but we're overriding that method so it's not needed.
    def parse(self, text: str) -> Any:
        """Parse the output of an LLM call to a JSON object.

        Args:
            text: The output of the LLM call.

        Returns:
            The parsed JSON object.
        """
        raise NotImplementedError


class JsonKeyOutputFunctionsParser(JsonOutputFunctionsParser):
    """출력을 JSON 객체의 요소로 파싱합니다."""

    key_name: str
    """반환할 키의 이름입니다."""

    def parse_result(self, result: list[Generation], *, partial: bool = False) -> Any:
        """LLM 호출 결과를 JSON 객체로 파싱합니다.

        Args:
            result: LLM 호출의 결과입니다.
            partial: 부분 JSON 객체를 파싱할지 여부입니다.

        Returns:
            파싱된 JSON 객체를 반환합니다.
        """
        res = super().parse_result(result, partial=partial)
        if partial and res is None:
            return None
        return res.get(self.key_name) if partial else res[self.key_name]


class PydanticOutputFunctionsParser(OutputFunctionsParser):
    """출력을 Pydantic 객체로 파싱합니다.

    이 파서는 OpenAI 함수 형식을 사용하여 함수를 호출하는 채팅 모델의 출력을 파싱하는
    데 사용됩니다.

    파서는 함수 호출 호출을 추출하고 제공된 Pydantic 스키마와 일치시킵니다.

    함수 호출이 제공된 스키마와 일치하지 않으면 예외가 발생합니다.

    Example:
        ```python
        message = AIMessage(
            content="This is a test message",
            additional_kwargs={
                "function_call": {
                    "name": "cookie",
                    "arguments": json.dumps({"name": "value", "age": 10}),
                }
            },
        )
        chat_generation = ChatGeneration(message=message)


        class Cookie(BaseModel):
            name: str
            age: int


        class Dog(BaseModel):
            species: str


        # Full output
        parser = PydanticOutputFunctionsParser(
            pydantic_schema={"cookie": Cookie, "dog": Dog}
        )
        result = parser.parse_result([chat_generation])
        ```

    """

    pydantic_schema: type[BaseModel] | dict[str, type[BaseModel]]
    """출력을 파싱할 Pydantic 스키마입니다.

    여러 스키마가 제공되면 함수 이름을 사용하여 사용할 스키마를 결정합니다.
    """

    @model_validator(mode="before")
    @classmethod
    def validate_schema(cls, values: dict) -> Any:
        """Pydantic 스키마를 검증합니다.

        Args:
            values: 검증할 값입니다.

        Returns:
            검증된 값을 반환합니다.

        Raises:
            ValueError: 스키마가 Pydantic 스키마가 아닌 경우 발생합니다.
        """
        schema = values["pydantic_schema"]
        if "args_only" not in values:
            values["args_only"] = (
                isinstance(schema, type)
                and not isinstance(schema, GenericAlias)
                and issubclass(schema, BaseModel)
            )
        elif values["args_only"] and isinstance(schema, dict):
            msg = (
                "If multiple pydantic schemas are provided then args_only should be"
                " False."
            )
            raise ValueError(msg)
        return values

    @override
    def parse_result(self, result: list[Generation], *, partial: bool = False) -> Any:
        """Parse the result of an LLM call to a JSON object.

        Args:
            result: The result of the LLM call.
            partial: Whether to parse partial JSON objects.

        Raises:
            ValueError: If the Pydantic schema is not valid.

        Returns:
            The parsed JSON object.
        """
        result_ = super().parse_result(result)
        if self.args_only:
            if hasattr(self.pydantic_schema, "model_validate_json"):
                pydantic_args = self.pydantic_schema.model_validate_json(result_)
            else:
                pydantic_args = self.pydantic_schema.parse_raw(result_)  # type: ignore[attr-defined]
        else:
            fn_name = result_["name"]
            args = result_["arguments"]
            if isinstance(self.pydantic_schema, dict):
                pydantic_schema = self.pydantic_schema[fn_name]
            else:
                pydantic_schema = self.pydantic_schema
            if issubclass(pydantic_schema, BaseModel):
                pydantic_args = pydantic_schema.model_validate_json(args)
            elif issubclass(pydantic_schema, BaseModelV1):
                pydantic_args = pydantic_schema.parse_raw(args)
            else:
                msg = f"Unsupported Pydantic schema: {pydantic_schema}"
                raise ValueError(msg)
        return pydantic_args


class PydanticAttrOutputFunctionsParser(PydanticOutputFunctionsParser):
    """출력을 Pydantic 객체의 속성으로 파싱합니다."""

    attr_name: str
    """반환할 속성의 이름입니다."""

    @override
    def parse_result(self, result: list[Generation], *, partial: bool = False) -> Any:
        """LLM 호출 결과를 JSON 객체로 파싱합니다.

        Args:
            result: LLM 호출의 결과입니다.
            partial: 부분 JSON 객체를 파싱할지 여부입니다.

        Returns:
            파싱된 JSON 객체를 반환합니다.
        """
        result = super().parse_result(result)
        return getattr(result, self.attr_name)
