"""Anthropic 도구 호출을 위한 출력 파서."""

from __future__ import annotations

from typing import Any, cast

from langchain_core.messages import AIMessage, ToolCall
from langchain_core.messages.tool import tool_call
from langchain_core.output_parsers import BaseGenerationOutputParser
from langchain_core.outputs import ChatGeneration, Generation
from pydantic import BaseModel, ConfigDict


class ToolsOutputParser(BaseGenerationOutputParser):
    """도구 호출을 위한 출력 파서."""

    first_tool_only: bool = False
    """첫 번째 도구 호출만 반환할지 여부."""
    args_only: bool = False
    """도구 호출의 인수만 반환할지 여부."""
    pydantic_schemas: list[type[BaseModel]] | None = None
    """도구 호출을 파싱할 Pydantic 스키마."""

    model_config = ConfigDict(
        extra="forbid",
    )

    def parse_result(self, result: list[Generation], *, partial: bool = False) -> Any:
        """후보 모델 생성 목록을 특정 형식으로 파싱.

        Args:
            result: 파싱할 `Generation` 목록. 생성은 단일 모델 입력에 대한
                서로 다른 후보 출력으로 가정됩니다.
            partial: (사용되지 않음) 결과가 부분 결과인지 여부. `True`인 경우,
                파서는 완전하지 않거나 유효하지 않을 수 있는 부분 결과를 반환할 수 있습니다.

        Returns:
            구조화된 출력.

        """
        if not result or not isinstance(result[0], ChatGeneration):
            return None if self.first_tool_only else []
        message = cast("AIMessage", result[0].message)
        tool_calls: list = [
            dict(tc) for tc in _extract_tool_calls_from_message(message)
        ]
        if isinstance(message.content, list):
            # Map tool call id to index
            id_to_index = {
                block["id"]: i
                for i, block in enumerate(message.content)
                if isinstance(block, dict) and block["type"] == "tool_use"
            }
            tool_calls = [{**tc, "index": id_to_index[tc["id"]]} for tc in tool_calls]
        if self.pydantic_schemas:
            tool_calls = [self._pydantic_parse(tc) for tc in tool_calls]
        elif self.args_only:
            tool_calls = [tc["args"] for tc in tool_calls]
        else:
            pass

        if self.first_tool_only:
            return tool_calls[0] if tool_calls else None
        return list(tool_calls)

    def _pydantic_parse(self, tool_call: dict) -> BaseModel:
        cls_ = {schema.__name__: schema for schema in self.pydantic_schemas or []}[
            tool_call["name"]
        ]
        return cls_(**tool_call["args"])


def _extract_tool_calls_from_message(message: AIMessage) -> list[ToolCall]:
    """콘텐츠 블록 목록에서 도구 호출을 추출."""
    if message.tool_calls:
        return message.tool_calls
    return extract_tool_calls(message.content)


def extract_tool_calls(content: str | list[str | dict]) -> list[ToolCall]:
    """콘텐츠 블록 목록에서 도구 호출을 추출."""
    if isinstance(content, list):
        tool_calls = []
        for block in content:
            if isinstance(block, str):
                continue
            if block["type"] != "tool_use":
                continue
            tool_calls.append(
                tool_call(name=block["name"], args=block["input"], id=block["id"]),
            )
        return tool_calls
    return []
