"""Anthropic 채팅 모델."""

from __future__ import annotations

import copy
import json
import re
import warnings
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from functools import cached_property
from operator import itemgetter
from typing import Any, Final, Literal, cast

import anthropic
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel, LangSmithParams
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    is_data_content_block,
)
from langchain_core.messages import content as types
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from langchain_core.messages.tool import tool_call_chunk as create_tool_call_chunk
from langchain_core.output_parsers import JsonOutputKeyToolsParser, PydanticToolsParser
from langchain_core.output_parsers.base import OutputParserLike
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableMap, RunnablePassthrough
from langchain_core.tools import BaseTool
from langchain_core.utils import from_env, get_pydantic_field_names, secret_from_env
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.utils.pydantic import is_basemodel_subclass
from langchain_core.utils.utils import _build_model_kwargs
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from typing_extensions import NotRequired, TypedDict

from langchain_anthropic._client_utils import (
    _get_default_async_httpx_client,
    _get_default_httpx_client,
)
from langchain_anthropic._compat import _convert_from_v1_to_anthropic
from langchain_anthropic.output_parsers import extract_tool_calls

_message_type_lookups = {
    "human": "user",
    "ai": "assistant",
    "AIMessageChunk": "assistant",
    "HumanMessageChunk": "user",
}


_MODEL_DEFAULT_MAX_OUTPUT_TOKENS: Final[dict[str, int]] = {
    "claude-opus-4-1": 32000,
    "claude-opus-4": 32000,
    "claude-sonnet-4": 64000,
    "claude-3-7-sonnet": 64000,
    "claude-3-5-sonnet": 8192,
    "claude-3-5-haiku": 8192,
    "claude-3-haiku": 4096,
}
_FALLBACK_MAX_OUTPUT_TOKENS: Final[int] = 4096


def _default_max_tokens_for(model: str | None) -> int:
    """Anthropic 모델의 기본 최대 출력 토큰을 반환 (폴백 포함).

    [최대 토큰 제한](https://docs.claude.com/en/docs/about-claude/models/overview#model-comparison-table)에 대한 Claude 문서를 참조하세요.
    """
    if not model:
        return _FALLBACK_MAX_OUTPUT_TOKENS

    parts = model.split("-")
    family = "-".join(parts[:-1]) if len(parts) > 1 else model

    return _MODEL_DEFAULT_MAX_OUTPUT_TOKENS.get(family, _FALLBACK_MAX_OUTPUT_TOKENS)


class AnthropicTool(TypedDict):
    """Anthropic 도구 정의."""

    name: str
    input_schema: dict[str, Any]
    description: NotRequired[str]
    cache_control: NotRequired[dict[str, str]]


def _is_builtin_tool(tool: Any) -> bool:
    """도구가 내장 Anthropic 도구인지 확인.

    [내장 도구에 대한 Claude 문서](https://docs.claude.com/en/docs/agents-and-tools/tool-use/overview)
    """
    if not isinstance(tool, dict):
        return False

    tool_type = tool.get("type")
    if not tool_type or not isinstance(tool_type, str):
        return False

    _builtin_tool_prefixes = [
        "text_editor_",
        "computer_",
        "bash_",
        "web_search_",
        "web_fetch_",
        "code_execution_",
        "memory_",
    ]
    return any(tool_type.startswith(prefix) for prefix in _builtin_tool_prefixes)


def _format_image(url: str) -> dict:
    """part["image_url"]["url"] 문자열(OpenAI 형식)을 Anthropic 형식으로 변환합니다.

    {
        "type": "base64",
        "media_type": "image/jpeg",
        "data": "/9j/4AAQSkZJRg...",
    }

    또는

    {
        "type": "url",
        "url": "https://example.com/image.jpg",
    }
    """
    # Base64 인코딩된 이미지
    base64_regex = r"^data:(?P<media_type>image/.+);base64,(?P<data>.+)$"
    base64_match = re.match(base64_regex, url)

    if base64_match:
        return {
            "type": "base64",
            "media_type": base64_match.group("media_type"),
            "data": base64_match.group("data"),
        }

    # URL
    url_regex = r"^https?://.*$"
    url_match = re.match(url_regex, url)

    if url_match:
        return {
            "type": "url",
            "url": url,
        }

    msg = (
        "Malformed url parameter."
        " Must be either an image URL (https://example.com/image.jpg)"
        " or base64 encoded string (data:image/png;base64,'/9j/4AAQSk'...)"
    )
    raise ValueError(
        msg,
    )


def _merge_messages(
    messages: Sequence[BaseMessage],
) -> list[SystemMessage | AIMessage | HumanMessage]:
    """연속된 human/tool 메시지를 콘텐츠 블록이 있는 단일 human 메시지로 병합합니다."""  # noqa: E501
    merged: list = []
    for curr in messages:
        if isinstance(curr, ToolMessage):
            if (
                isinstance(curr.content, list)
                and curr.content
                and all(
                    isinstance(block, dict) and block.get("type") == "tool_result"
                    for block in curr.content
                )
            ):
                curr = HumanMessage(curr.content)  # type: ignore[misc]
            else:
                curr = HumanMessage(  # type: ignore[misc]
                    [
                        {
                            "type": "tool_result",
                            "content": curr.content,
                            "tool_use_id": curr.tool_call_id,
                            "is_error": curr.status == "error",
                        },
                    ],
                )
        last = merged[-1] if merged else None
        if any(
            all(isinstance(m, c) for m in (curr, last))
            for c in (SystemMessage, HumanMessage)
        ):
            if isinstance(cast("BaseMessage", last).content, str):
                new_content: list = [
                    {"type": "text", "text": cast("BaseMessage", last).content},
                ]
            else:
                new_content = copy.copy(cast("list", cast("BaseMessage", last).content))
            if isinstance(curr.content, str):
                new_content.append({"type": "text", "text": curr.content})
            else:
                new_content.extend(curr.content)
            merged[-1] = curr.model_copy(update={"content": new_content})
        else:
            merged.append(curr)
    return merged


def _format_data_content_block(block: dict) -> dict:
    """표준 데이터 콘텐츠 블록을 Anthropic이 기대하는 형식으로 포맷합니다."""
    if block["type"] == "image":
        if "url" in block:
            if block["url"].startswith("data:"):
                # 데이터 URI
                formatted_block = {
                    "type": "image",
                    "source": _format_image(block["url"]),
                }
            else:
                formatted_block = {
                    "type": "image",
                    "source": {"type": "url", "url": block["url"]},
                }
        elif "base64" in block or block.get("source_type") == "base64":
            formatted_block = {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": block["mime_type"],
                    "data": block.get("base64") or block.get("data", ""),
                },
            }
        elif "file_id" in block:
            formatted_block = {
                "type": "image",
                "source": {
                    "type": "file",
                    "file_id": block["file_id"],
                },
            }
        elif block.get("source_type") == "id":
            formatted_block = {
                "type": "image",
                "source": {
                    "type": "file",
                    "file_id": block["id"],
                },
            }
        else:
            msg = (
                "Anthropic only supports 'url', 'base64', or 'id' keys for image "
                "content blocks."
            )
            raise ValueError(
                msg,
            )

    elif block["type"] == "file":
        if "url" in block:
            formatted_block = {
                "type": "document",
                "source": {
                    "type": "url",
                    "url": block["url"],
                },
            }
        elif "base64" in block or block.get("source_type") == "base64":
            formatted_block = {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": block.get("mime_type") or "application/pdf",
                    "data": block.get("base64") or block.get("data", ""),
                },
            }
        elif block.get("source_type") == "text":
            formatted_block = {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": block.get("mime_type") or "text/plain",
                    "data": block["text"],
                },
            }
        elif "file_id" in block:
            formatted_block = {
                "type": "document",
                "source": {
                    "type": "file",
                    "file_id": block["file_id"],
                },
            }
        elif block.get("source_type") == "id":
            formatted_block = {
                "type": "document",
                "source": {
                    "type": "file",
                    "file_id": block["id"],
                },
            }
        else:
            msg = (
                "Anthropic only supports 'url', 'base64', or 'id' keys for file "
                "content blocks."
            )
            raise ValueError(msg)

    elif block["type"] == "text-plain":
        formatted_block = {
            "type": "document",
            "source": {
                "type": "text",
                "media_type": block.get("mime_type") or "text/plain",
                "data": block["text"],
            },
        }

    else:
        msg = f"Block of type {block['type']} is not supported."
        raise ValueError(msg)

    if formatted_block:
        for key in ["cache_control", "citations", "title", "context"]:
            if key in block:
                formatted_block[key] = block[key]
            elif (metadata := block.get("extras")) and key in metadata:
                formatted_block[key] = metadata[key]
            elif (metadata := block.get("metadata")) and key in metadata:
                # 하위 호환성
                formatted_block[key] = metadata[key]

    return formatted_block


def _format_messages(
    messages: Sequence[BaseMessage],
) -> tuple[str | list[dict] | None, list[dict]]:
    """Anthropic API용 메시지를 포맷합니다."""
    system: str | list[dict] | None = None
    formatted_messages: list[dict] = []
    merged_messages = _merge_messages(messages)
    for _i, message in enumerate(merged_messages):
        if message.type == "system":
            if system is not None:
                msg = "Received multiple non-consecutive system messages."
                raise ValueError(msg)
            if isinstance(message.content, list):
                system = [
                    (
                        block
                        if isinstance(block, dict)
                        else {"type": "text", "text": block}
                    )
                    for block in message.content
                ]
            else:
                system = message.content
            continue

        role = _message_type_lookups[message.type]
        content: str | list

        if not isinstance(message.content, str):
            # dict로 파싱
            if not isinstance(message.content, list):
                msg = "Anthropic message content must be str or list of dicts"
                raise ValueError(
                    msg,
                )

            # 콘텐츠 채우기
            content = []
            for block in message.content:
                if isinstance(block, str):
                    content.append({"type": "text", "text": block})
                elif isinstance(block, dict):
                    if "type" not in block:
                        msg = "Dict content block must have a type key"
                        raise ValueError(msg)
                    if block["type"] == "image_url":
                        # 형식 변환
                        source = _format_image(block["image_url"]["url"])
                        content.append({"type": "image", "source": source})
                    elif is_data_content_block(block):
                        content.append(_format_data_content_block(block))
                    elif block["type"] == "tool_use":
                        # tool_use 콘텐츠 블록과 동일한 id를 가진 tool_call이
                        # 존재하는 경우, tool_call이 우선됩니다.
                        if isinstance(message, AIMessage) and block["id"] in [
                            tc["id"] for tc in message.tool_calls
                        ]:
                            overlapping = [
                                tc
                                for tc in message.tool_calls
                                if tc["id"] == block["id"]
                            ]
                            content.extend(
                                _lc_tool_calls_to_anthropic_tool_use_blocks(
                                    overlapping,
                                ),
                            )
                        else:
                            if tool_input := block.get("input"):
                                args = tool_input
                            elif "partial_json" in block:
                                try:
                                    args = json.loads(block["partial_json"] or "{}")
                                except json.JSONDecodeError:
                                    args = {}
                            else:
                                args = {}
                            content.append(
                                _AnthropicToolUse(
                                    type="tool_use",
                                    name=block["name"],
                                    input=args,
                                    id=block["id"],
                                )
                            )
                    elif block["type"] in ("server_tool_use", "mcp_tool_use"):
                        formatted_block = {
                            k: v
                            for k, v in block.items()
                            if k
                            in (
                                "type",
                                "id",
                                "input",
                                "name",
                                "server_name",  # for mcp_tool_use
                                "cache_control",
                            )
                        }
                        # 스트리밍 출력 파싱 시도
                        if block.get("input") == {} and "partial_json" in block:
                            try:
                                input_ = json.loads(block["partial_json"])
                                if input_:
                                    formatted_block["input"] = input_
                            except json.JSONDecodeError:
                                pass
                        content.append(formatted_block)
                    elif block["type"] == "text":
                        text = block.get("text", "")
                        # 현재로서는 비어있지 않은 문자열만 추가합니다. 빈 문자열은
                        # 허용되지 않습니다.
                        # https://github.com/anthropics/anthropic-sdk-python/issues/461
                        if text.strip():
                            formatted_block = {
                                k: v
                                for k, v in block.items()
                                if k in ("type", "text", "cache_control", "citations")
                            }
                            # null file_id 필드를 제거하도록 citations 정리
                            if formatted_block.get("citations"):
                                cleaned_citations = []
                                for citation in formatted_block["citations"]:
                                    cleaned_citation = {
                                        k: v
                                        for k, v in citation.items()
                                        if not (k == "file_id" and v is None)
                                    }
                                    cleaned_citations.append(cleaned_citation)
                                formatted_block["citations"] = cleaned_citations
                            content.append(formatted_block)
                    elif block["type"] == "thinking":
                        content.append(
                            {
                                k: v
                                for k, v in block.items()
                                if k
                                in ("type", "thinking", "cache_control", "signature")
                            },
                        )
                    elif block["type"] == "redacted_thinking":
                        content.append(
                            {
                                k: v
                                for k, v in block.items()
                                if k in ("type", "cache_control", "data")
                            },
                        )
                    elif block["type"] == "tool_result":
                        tool_content = _format_messages(
                            [HumanMessage(block["content"])],
                        )[1][0]["content"]
                        content.append({**block, "content": tool_content})
                    elif block["type"] in (
                        "code_execution_tool_result",
                        "mcp_tool_result",
                        "web_search_tool_result",
                        "web_fetch_tool_result",
                    ):
                        content.append(
                            {
                                k: v
                                for k, v in block.items()
                                if k
                                in (
                                    "type",
                                    "content",
                                    "tool_use_id",
                                    "is_error",  # for mcp_tool_result
                                    "cache_control",
                                    "retrieved_at",  # for web_fetch_tool_result
                                )
                            },
                        )
                    else:
                        content.append(block)
                else:
                    msg = (
                        f"Content blocks must be str or dict, instead was: "
                        f"{type(block)}"
                    )
                    raise ValueError(
                        msg,
                    )
        else:
            content = message.content

        # 모든 tool_calls에 tool_use 콘텐츠 블록이 있는지 확인
        if isinstance(message, AIMessage) and message.tool_calls:
            content = content or []
            content = (
                [{"type": "text", "text": message.content}]
                if isinstance(content, str) and content
                else content
            )
            tool_use_ids = [
                cast("dict", block)["id"]
                for block in content
                if cast("dict", block)["type"] == "tool_use"
            ]
            missing_tool_calls = [
                tc for tc in message.tool_calls if tc["id"] not in tool_use_ids
            ]
            cast("list", content).extend(
                _lc_tool_calls_to_anthropic_tool_use_blocks(missing_tool_calls),
            )

        if not content and role == "assistant" and _i < len(merged_messages) - 1:
            # anthropic.BadRequestError: Error code: 400: 선택적인 마지막 assistant 메시지를
            # 제외한 모든 메시지는 비어있지 않은 콘텐츠를 가져야 합니다
            continue
        formatted_messages.append({"role": role, "content": content})
    return system, formatted_messages


def _handle_anthropic_bad_request(e: anthropic.BadRequestError) -> None:
    """Anthropic BadRequestError를 처리합니다."""
    if ("messages: at least one message is required") in e.message:
        message = "Received only system message(s). "
        warnings.warn(message, stacklevel=2)
        raise e
    raise


class ChatAnthropic(BaseChatModel):
    """Anthropic 채팅 모델.

    최신 모델 목록은 [Anthropic의 문서](https://docs.claude.com/en/docs/about-claude/models/overview)를 참조하세요.

    설정:
        `langchain-anthropic`을 설치하고 환경 변수 `ANTHROPIC_API_KEY`를 설정하세요.

        ```bash
        pip install -U langchain-anthropic
        export ANTHROPIC_API_KEY="your-api-key"
        ```

    주요 초기화 인자 — 완성 매개변수:
        model:
            사용할 Anthropic 모델 이름. 예: `'claude-3-7-sonnet-20250219'`.
        temperature:
            샘플링 온도. `0.0`에서 `1.0` 범위.
        max_tokens:
            생성할 최대 토큰 수.

    주요 초기화 인자 — 클라이언트 매개변수:
        timeout:
            요청 타임아웃.
        anthropic_proxy:
            Anthropic 클라이언트에 사용할 프록시, 모든 API 호출에 사용됩니다.
            전달되지 않으면 환경 변수 `ANTHROPIC_PROXY`에서 읽습니다.
        max_retries:
            요청 실패 시 최대 재시도 횟수.
        api_key:
            Anthropic API 키. 전달되지 않으면 환경 변수
            `ANTHROPIC_API_KEY`에서 읽습니다.
        base_url:
            API 요청의 기본 URL. 프록시 또는 서비스
            에뮬레이터를 사용하는 경우에만 지정하세요.

    지원되는 모든 초기화 인자 및 설명은 params 섹션을 참조하세요.

    인스턴스화:
        ```python
        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(
            model="claude-3-7-sonnet-20250219",
            temperature=0,
            max_tokens=1024,
            timeout=None,
            max_retries=2,
            # api_key="...",
            # base_url="...",
            # other params...
        )
        ```

    !!! note
        명시적으로 지원되지 않는 모든 매개변수는 모델이 호출될 때마다
        `anthropic.Anthropic.messages.create(...)` API에 직접 전달됩니다. 예:

        ```python
        from langchain_anthropic import ChatAnthropic
        import anthropic

        ChatAnthropic(..., extra_headers={}).invoke(...)

        # 다음의 기본 API 호출을 결과로 생성:

        anthropic.Anthropic(..).messages.create(..., extra_headers={})

        # 이것은 다음과도 동등:

        ChatAnthropic(...).invoke(..., extra_headers={})
        ```

    호출:
        ```python
        messages = [
            (
                "system",
                "You are a helpful translator. Translate the user sentence to French.",
            ),
            ("human", "I love programming."),
        ]
        model.invoke(messages)
        ```

        ```python
        AIMessage(
            content="J'aime la programmation.",
            response_metadata={
                "id": "msg_01Trik66aiQ9Z1higrD5XFx3",
                "model": "claude-3-7-sonnet-20250219",
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 25, "output_tokens": 11},
            },
            id="run-5886ac5f-3c2e-49f5-8a44-b1e92808c929-0",
            usage_metadata={
                "input_tokens": 25,
                "output_tokens": 11,
                "total_tokens": 36,
            },
        )
        ```

    스트림:
        ```python
        for chunk in model.stream(messages):
            print(chunk.text, end="")
        ```

        ```python
        AIMessageChunk(content="J", id="run-272ff5f9-8485-402c-b90d-eac8babc5b25")
        AIMessageChunk(content="'", id="run-272ff5f9-8485-402c-b90d-eac8babc5b25")
        AIMessageChunk(content="a", id="run-272ff5f9-8485-402c-b90d-eac8babc5b25")
        AIMessageChunk(content="ime", id="run-272ff5f9-8485-402c-b90d-eac8babc5b25")
        AIMessageChunk(content=" la", id="run-272ff5f9-8485-402c-b90d-eac8babc5b25")
        AIMessageChunk(content=" programm", id="run-272ff5f9-8485-402c-b90d-eac8babc5b25")
        AIMessageChunk(content="ation", id="run-272ff5f9-8485-402c-b90d-eac8babc5b25")
        AIMessageChunk(content=".", id="run-272ff5f9-8485-402c-b90d-eac8babc5b25")
        ```

        ```python
        stream = model.stream(messages)
        full = next(stream)
        for chunk in stream:
            full += chunk
        full
        ```

        ```python
        AIMessageChunk(content="J'aime la programmation.", id="run-b34faef0-882f-4869-a19c-ed2b856e6361")
        ```

    비동기:
        ```python
        await model.ainvoke(messages)

        # 스트림:
        # async for chunk in (await model.astream(messages))

        # 배치:
        # await model.abatch([messages])
        ```

        ```python
        AIMessage(
            content="J'aime la programmation.",
            response_metadata={
                "id": "msg_01Trik66aiQ9Z1higrD5XFx3",
                "model": "claude-3-7-sonnet-20250219",
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 25, "output_tokens": 11},
            },
            id="run-5886ac5f-3c2e-49f5-8a44-b1e92808c929-0",
            usage_metadata={
                "input_tokens": 25,
                "output_tokens": 11,
                "total_tokens": 36,
            },
        )
        ```

    도구 호출:
        ```python
        from pydantic import BaseModel, Field


        class GetWeather(BaseModel):
            '''Get the current weather in a given location'''

            location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


        class GetPopulation(BaseModel):
            '''Get the current population in a given location'''

            location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


        model_with_tools = model.bind_tools([GetWeather, GetPopulation])
        ai_msg = model_with_tools.invoke("Which city is hotter today and which is bigger: LA or NY?")
        ai_msg.tool_calls
        ```

        ```python
        [
            {
                "name": "GetWeather",
                "args": {"location": "Los Angeles, CA"},
                "id": "toolu_01KzpPEAgzura7hpBqwHbWdo",
            },
            {
                "name": "GetWeather",
                "args": {"location": "New York, NY"},
                "id": "toolu_01JtgbVGVJbiSwtZk3Uycezx",
            },
            {
                "name": "GetPopulation",
                "args": {"location": "Los Angeles, CA"},
                "id": "toolu_01429aygngesudV9nTbCKGuw",
            },
            {
                "name": "GetPopulation",
                "args": {"location": "New York, NY"},
                "id": "toolu_01JPktyd44tVMeBcPPnFSEJG",
            },
        ]
        ```

        자세한 내용은 `ChatAnthropic.bind_tools()` 메서드를 참조하세요.

    구조화된 출력:
        ```python
        from typing import Optional

        from pydantic import BaseModel, Field


        class Joke(BaseModel):
            '''Joke to tell user.'''

            setup: str = Field(description="The setup of the joke")
            punchline: str = Field(description="The punchline to the joke")
            rating: int | None = Field(description="How funny the joke is, from 1 to 10")


        structured_model = model.with_structured_output(Joke)
        structured_model.invoke("Tell me a joke about cats")
        ```

        ```python
        Joke(
            setup="Why was the cat sitting on the computer?",
            punchline="To keep an eye on the mouse!",
            rating=None,
        )
        ```

        자세한 내용은 `ChatAnthropic.with_structured_output()`을 참조하세요.

    이미지 입력:
        자세한 내용은 [멀티모달 가이드](https://python.langchain.com/docs/how_to/multimodal_inputs/)를
        참조하세요.

        ```python
        import base64

        import httpx
        from langchain_anthropic import ChatAnthropic
        from langchain_core.messages import HumanMessage

        image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
        image_data = base64.b64encode(httpx.get(image_url).content).decode("utf-8")

        model = ChatAnthropic(model="claude-3-5-sonnet-latest")
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": "Can you highlight the differences between these two images?",
                },
                {
                    "type": "image",
                    "base64": image_data,
                    "mime_type": "image/jpeg",
                },
                {
                    "type": "image",
                    "url": image_url,
                },
            ],
        )
        ai_msg = model.invoke([message])
        ai_msg.content
        ```

        ```python
        "After examining both images carefully, I can see that they are actually identical."
        ```

        ??? note "Files API"

            Anthropic의 [Files API](https://docs.claude.com/en/docs/build-with-claude/files)를
            통해 관리되는 파일도 전달할 수 있습니다:

            ```python
            from langchain_anthropic import ChatAnthropic

            model = ChatAnthropic(
                model="claude-sonnet-4-20250514",
                betas=["files-api-2025-04-14"],
            )
            input_message = {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Describe this document.",
                    },
                    {
                        "type": "image",
                        "id": "file_abc123...",
                    },
                ],
            }
            model.invoke([input_message])
            ```

    PDF 입력:
        자세한 내용은 [멀티모달 가이드](https://python.langchain.com/docs/how_to/multimodal_inputs/)를
        참조하세요.

        ```python
        from base64 import b64encode
        from langchain_anthropic import ChatAnthropic
        from langchain_core.messages import HumanMessage
        import requests

        url = "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf"
        data = b64encode(requests.get(url).content).decode()

        model = ChatAnthropic(model="claude-3-5-sonnet-latest")
        ai_msg = model.invoke(
            [
                HumanMessage(
                    [
                        "Summarize this document.",
                        {
                            "type": "file",
                            "mime_type": "application/pdf",
                            "base64": data,
                        },
                    ]
                )
            ]
        )
        ai_msg.content
        ```

        ```python
        "This appears to be a simple document..."
        ```

        ??? note "Files API"

            Anthropic의 [Files API](https://docs.claude.com/en/docs/build-with-claude/files)를
            통해 관리되는 파일도 전달할 수 있습니다:

            ```python
            from langchain_anthropic import ChatAnthropic

            model = ChatAnthropic(
                model="claude-sonnet-4-20250514",
                betas=["files-api-2025-04-14"],
            )
            input_message = {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Describe this document.",
                    },
                    {
                        "type": "file",
                        "id": "file_abc123...",
                    },
                ],
            }
            model.invoke([input_message])
            ```

    확장 추론:
        특정 [Claude 모델](https://docs.claude.com/en/docs/build-with-claude/extended-thinking#supported-models)은
        최종 답변에 이르기까지의 단계별 추론 과정을 출력하는
        [확장 추론](https://docs.claude.com/en/docs/build-with-claude/extended-thinking)
        기능을 지원합니다.

        이를 사용하려면 `ChatAnthropic`을 초기화할 때 `thinking` 매개변수를 지정하세요.

        호출 시 kwarg로 전달할 수도 있습니다.

        이 기능을 사용하려면 토큰 예산을 지정해야 합니다. 사용 예제를 참조하세요:

        ```python
        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(
            model="claude-3-7-sonnet-latest",
            max_tokens=5000,
            thinking={"type": "enabled", "budget_tokens": 2000},
        )

        response = model.invoke("What is the cube root of 50.653?")
        response.content
        ```

        ```python
        [
            {
                "signature": "...",
                "thinking": "To find the cube root of 50.653...",
                "type": "thinking",
            },
            {"text": "The cube root of 50.653 is ...", "type": "text"},
        ]
        ```

        !!! warning "모델 버전 간 추론 차이"
            Claude Messages API는 Claude Sonnet 3.7과 Claude 4 모델에서
            추론을 다르게 처리합니다. 자세한 내용은 [문서](https://docs.claude.com/en/docs/build-with-claude/extended-thinking#differences-in-thinking-across-model-versions)를
            참조하세요.

    인용:
        Anthropic은 사용자가 제공한 소스 문서를 기반으로 Claude가 답변에 컨텍스트를
        첨부할 수 있는 [인용](https://docs.claude.com/en/docs/build-with-claude/citations)
        기능을 지원합니다. `"citations": {"enabled": True}`가 포함된
        [문서 콘텐츠 블록](https://docs.claude.com/en/docs/build-with-claude/citations#document-types)이
        쿼리에 포함되면, Claude는 응답에 인용을 생성할 수 있습니다.

        ```python
        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(model="claude-3-5-haiku-latest")

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "text",
                            "media_type": "text/plain",
                            "data": "The grass is green. The sky is blue.",
                        },
                        "title": "My Document",
                        "context": "This is a trustworthy document.",
                        "citations": {"enabled": True},
                    },
                    {"type": "text", "text": "What color is the grass and sky?"},
                ],
            }
        ]
        response = model.invoke(messages)
        response.content
        ```

        ```python
        [
            {"text": "Based on the document, ", "type": "text"},
            {
                "text": "the grass is green",
                "type": "text",
                "citations": [
                    {
                        "type": "char_location",
                        "cited_text": "The grass is green. ",
                        "document_index": 0,
                        "document_title": "My Document",
                        "start_char_index": 0,
                        "end_char_index": 20,
                    }
                ],
            },
            {"text": ", and ", "type": "text"},
            {
                "text": "the sky is blue",
                "type": "text",
                "citations": [
                    {
                        "type": "char_location",
                        "cited_text": "The sky is blue.",
                        "document_index": 0,
                        "document_title": "My Document",
                        "start_char_index": 20,
                        "end_char_index": 36,
                    }
                ],
            },
            {"text": ".", "type": "text"},
        ]
        ```

    토큰 사용량:
        ```python
        ai_msg = model.invoke(messages)
        ai_msg.usage_metadata
        ```

        ```python
        {"input_tokens": 25, "output_tokens": 11, "total_tokens": 36}
        ```

        토큰 사용량을 포함하는 메시지 청크는 기본적으로 스트리밍 중에
        포함됩니다:

        ```python
        stream = model.stream(messages)
        full = next(stream)
        for chunk in stream:
            full += chunk
        full.usage_metadata
        ```

        ```python
        {"input_tokens": 25, "output_tokens": 11, "total_tokens": 36}
        ```

        stream 메서드에서 `stream_usage=False`를 설정하거나,
        ChatAnthropic을 초기화할 때 `stream_usage=False`를 설정하여 비활성화할 수 있습니다.

    프롬프트 캐싱:
        프롬프트 캐싱은 반복적인 작업이나 일관된 요소가 있는 프롬프트의
        처리 시간과 비용을 줄여줍니다

        !!! note
            특정 모델만 프롬프트 캐싱을 지원합니다.
            전체 목록은 [Claude 문서](https://docs.claude.com/en/docs/build-with-claude/prompt-caching#supported-models)를
            참조하세요.

        ```python
        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(model="claude-3-7-sonnet-20250219")

        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "Below is some long context:",
                    },
                    {
                        "type": "text",
                        "text": f"{long_text}",
                        "cache_control": {"type": "ephemeral"},
                    },
                ],
            },
            {
                "role": "user",
                "content": "What's that about?",
            },
        ]

        response = model.invoke(messages)
        response.usage_metadata["input_token_details"]
        ```

        ```python
        {"cache_read": 0, "cache_creation": 1458}
        ```

        또는 호출 시점에 프롬프트 캐싱을 활성화할 수 있습니다. 컨텍스트의 길이와 같은
        런타임 조건에 따라 조건부로 캐시하고 싶을 수 있습니다. 또한 이것은 무엇을
        캐시할지에 대한 앱 수준 결정에 유용합니다.

        ```python
        response = model.invoke(
            messages,
            cache_control={"type": "ephemeral"},
        )
        ```

        ??? note "확장 캐싱"

            캐시 수명은 기본적으로 5분입니다. 이것이 너무 짧다면, `ttl`을 `'1h'`로
            설정하여 1시간 캐싱을 적용할 수 있습니다.

            ```python
            model = ChatAnthropic(
                model="claude-3-7-sonnet-20250219",
            )

            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"{long_text}",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        },
                    ],
                }
            ]

            response = model.invoke(messages)
            ```

            캐시된 토큰 수의 세부 정보는 응답의 `usage_metadata`의
            `InputTokenDetails`에 포함됩니다:

            ```python
            response = model.invoke(messages)
            response.usage_metadata
            ```

            ```python
            {
                "input_tokens": 1500,
                "output_tokens": 200,
                "total_tokens": 1700,
                "input_token_details": {
                    "cache_read": 0,
                    "cache_creation": 1000,
                    "ephemeral_1h_input_tokens": 750,
                    "ephemeral_5m_input_tokens": 250,
                },
            }
            ```

            자세한 내용은 [Claude 문서](https://docs.claude.com/en/docs/build-with-claude/prompt-caching#1-hour-cache-duration-beta)를
            참조하세요.

    !!! note title="확장 컨텍스트 윈도우 (베타)"

        Claude Sonnet 4는 100만 토큰 컨텍스트 윈도우를 지원하며, 사용량 등급 4의
        조직 및 사용자 정의 속도 제한이 있는 조직에 베타로 제공됩니다.

        ```python
        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(
            model="claude-sonnet-4-20250514",
            betas=["context-1m-2025-08-07"],  # Enable 1M context beta
        )

        long_document = \"\"\"
        This is a very long document that would benefit from the extended 1M
        context window...
        [imagine this continues for hundreds of thousands of tokens]
        \"\"\"

        messages = [
            HumanMessage(f\"\"\"
        Please analyze this document and provide a summary:

        {long_document}

        What are the key themes and main conclusions?
        \"\"\")
        ]

        response = model.invoke(messages)
        ```

        자세한 내용은 [Claude 문서](https://docs.claude.com/en/docs/build-with-claude/context-windows#1m-token-context-window)를
        참조하세요.


    !!! note title="토큰 효율적인 도구 사용 (베타)"

        자세한 내용은 LangChain [문서](https://python.langchain.com/docs/integrations/chat/anthropic/)를
        참조하세요.

        ```python
        from langchain_anthropic import ChatAnthropic
        from langchain_core.tools import tool

        model = ChatAnthropic(
            model="claude-3-7-sonnet-20250219",
            temperature=0,
            model_kwargs={
                "extra_headers": {
                    "anthropic-beta": "token-efficient-tools-2025-02-19"
                }
            }
        )

        @tool
        def get_weather(location: str) -> str:
            \"\"\"Get the weather at a location.\"\"\"
            return "It's sunny."

        model_with_tools = model.bind_tools([get_weather])
        response = model_with_tools.invoke(
            "What's the weather in San Francisco?"
        )
        print(response.tool_calls)
        print(f'Total tokens: {response.usage_metadata["total_tokens"]}')
        ```

        ```txt
        [{'name': 'get_weather', 'args': {'location': 'San Francisco'}, 'id': 'toolu_01HLjQMSb1nWmgevQUtEyz17', 'type': 'tool_call'}]
        Total tokens: 408
        ```

    !!! note title="컨텍스트 관리"

        Anthropic은 모델의 컨텍스트 윈도우를 자동으로 관리하는
        (예: 도구 결과 지우기) 컨텍스트 편집 기능을 지원합니다.

        세부 정보 및 구성 옵션은 [Anthropic 문서](https://docs.claude.com/en/docs/build-with-claude/context-editing)를
        참조하세요.

        ```python
        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(
            model="claude-sonnet-4-5",
            betas=["context-management-2025-06-27"],
            context_management={"edits": [{"type": "clear_tool_uses_20250919"}]},
        )
        model_with_tools = model.bind_tools([{"type": "web_search_20250305", "name": "web_search"}])
        response = model_with_tools.invoke("Search for recent developments in AI")
        ```

    !!! note title="내장 도구"

        자세한 내용은 LangChain [문서](https://python.langchain.com/docs/integrations/chat/anthropic/#built-in-tools)를
        참조하세요.

        ??? note "웹 검색"

            ```python
            from langchain_anthropic import ChatAnthropic

            model = ChatAnthropic(model="claude-3-5-haiku-latest")

            tool = {
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": 3,
            }
            model_with_tools = model.bind_tools([tool])

            response = model_with_tools.invoke("How do I update a web app to TypeScript 5.5?")
            ```

        ??? note "웹 가져오기 (베타)"

            ```python
            from langchain_anthropic import ChatAnthropic

            model = ChatAnthropic(
                model="claude-3-5-haiku-latest",
                betas=["web-fetch-2025-09-10"],  # Enable web fetch beta
            )

            tool = {
                "type": "web_fetch_20250910",
                "name": "web_fetch",
                "max_uses": 3,
            }
            model_with_tools = model.bind_tools([tool])

            response = model_with_tools.invoke("Please analyze the content at https://example.com/article")
            ```

        ??? note "코드 실행"

            ```python
            model = ChatAnthropic(
                model="claude-sonnet-4-20250514",
                betas=["code-execution-2025-05-22"],
            )

            tool = {"type": "code_execution_20250522", "name": "code_execution"}
            model_with_tools = model.bind_tools([tool])

            response = model_with_tools.invoke(
                "Calculate the mean and standard deviation of [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]"
            )
            ```

        ??? note "원격 MCP"

            ```python
            from langchain_anthropic import ChatAnthropic

            mcp_servers = [
                {
                    "type": "url",
                    "url": "https://mcp.deepwiki.com/mcp",
                    "name": "deepwiki",
                    "tool_configuration": {  # optional configuration
                        "enabled": True,
                        "allowed_tools": ["ask_question"],
                    },
                    "authorization_token": "PLACEHOLDER",  # optional authorization
                }
            ]

            model = ChatAnthropic(
                model="claude-sonnet-4-20250514",
                betas=["mcp-client-2025-04-04"],
                mcp_servers=mcp_servers,
            )

            response = model.invoke(
                "What transport protocols does the 2025-03-26 version of the MCP "
                "spec (modelcontextprotocol/modelcontextprotocol) support?"
            )
            ```

        ??? note "텍스트 편집기"

            ```python
            from langchain_anthropic import ChatAnthropic

            model = ChatAnthropic(model="claude-3-7-sonnet-20250219")

            tool = {"type": "text_editor_20250124", "name": "str_replace_editor"}
            model_with_tools = model.bind_tools([tool])

            response = model_with_tools.invoke(
                "There's a syntax error in my primes.py file. Can you help me fix it?"
            )
            print(response.text)
            response.tool_calls
            ```

            ```txt
            I'd be happy to help you fix the syntax error in your primes.py file. First, let's look at the current content of the file to identify the error.

            [{'name': 'str_replace_editor',
            'args': {'command': 'view', 'path': '/repo/primes.py'},
            'id': 'toolu_01VdNgt1YV7kGfj9LFLm6HyQ',
            'type': 'tool_call'}]
            ```

        ??? note "메모리 도구"

            ```python
            from langchain_anthropic import ChatAnthropic

            model = ChatAnthropic(
                model="claude-sonnet-4-5",
                betas=["context-management-2025-06-27"],
            )
            model_with_tools = model.bind_tools([{"type": "memory_20250818", "name": "memory"}])
            response = model_with_tools.invoke("What are my interests?")
            ```

    !!! note title="응답 메타데이터"

        ```python
        ai_msg = model.invoke(messages)
        ai_msg.response_metadata
        ```

        ```python
        {
            "id": "msg_013xU6FHEGEq76aP4RgFerVT",
            "model": "claude-3-7-sonnet-20250219",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 25, "output_tokens": 11},
        }
        ```
    """  # noqa: E501

    model_config = ConfigDict(
        populate_by_name=True,
    )

    model: str = Field(alias="model_name")
    """사용할 모델 이름."""

    max_tokens: int | None = Field(default=None, alias="max_tokens_to_sample")
    """생성당 예측할 토큰 수를 나타냅니다."""

    temperature: float | None = None
    """생성의 무작위성 정도를 조정하는 음수가 아닌 부동 소수점."""

    top_k: int | None = None
    """각 단계에서 고려할 가장 가능성 높은 토큰의 수."""

    top_p: float | None = None
    """각 단계에서 고려할 토큰의 총 확률 질량."""

    default_request_timeout: float | None = Field(None, alias="timeout")
    """Anthropic Completion API 요청에 대한 타임아웃."""

    # SDK 기본값 = 2: https://github.com/anthropics/anthropic-sdk-python?tab=readme-ov-file#retries
    max_retries: int = 2
    """Anthropic Completion API로 전송된 요청에 허용되는 재시도 횟수."""

    stop_sequences: list[str] | None = Field(None, alias="stop")
    """기본 중지 시퀀스."""

    anthropic_api_url: str | None = Field(
        alias="base_url",
        default_factory=from_env(
            ["ANTHROPIC_API_URL", "ANTHROPIC_BASE_URL"],
            default="https://api.anthropic.com",
        ),
    )
    """API 요청의 기본 URL. 프록시 또는 서비스 에뮬레이터를 사용하는 경우에만 지정하세요.

    값이 전달되지 않으면 먼저 `ANTHROPIC_API_URL`에서 값을 읽으려고 시도하고,
    설정되지 않은 경우 `ANTHROPIC_BASE_URL`에서 읽습니다.
    둘 다 설정되지 않은 경우 기본값 `https://api.anthropic.com`이
    사용됩니다.
    """

    anthropic_api_key: SecretStr = Field(
        alias="api_key",
        default_factory=secret_from_env("ANTHROPIC_API_KEY", default=""),
    )
    """제공되지 않으면 환경 변수 `ANTHROPIC_API_KEY`에서 자동으로 읽습니다."""

    anthropic_proxy: str | None = Field(
        default_factory=from_env("ANTHROPIC_PROXY", default=None)
    )
    """Anthropic 클라이언트에 사용할 프록시, 모든 API 호출에 사용됩니다.

    제공되지 않으면 `ANTHROPIC_PROXY` 환경 변수에서
    읽으려고 시도합니다."""

    default_headers: Mapping[str, str] | None = None
    """Anthropic 클라이언트에 전달할 헤더, 모든 API 호출에 사용됩니다."""

    betas: list[str] | None = None
    """활성화할 베타 기능 목록. 지정된 경우 호출이
    client.beta.messages.create를 통해 라우팅됩니다.

    예: `betas=["mcp-client-2025-04-04"]`
    """

    model_kwargs: dict[str, Any] = Field(default_factory=dict)

    streaming: bool = False
    """스트리밍 사용 여부."""

    stream_usage: bool = True
    """스트리밍 출력에 사용량 메타데이터를 포함할지 여부. `True`인 경우 추가
    메시지 청크가 사용량 메타데이터를 포함하여 스트림 중에 생성됩니다.
    """

    thinking: dict[str, Any] | None = Field(default=None)
    """Claude 추론을 위한 매개변수,
    예: `{"type": "enabled", "budget_tokens": 10_000}`"""

    mcp_servers: list[dict[str, Any]] | None = None
    """요청에 사용할 MCP 서버 목록.

    예: `mcp_servers=[{"type": "url", "url": "https://mcp.example.com/mcp",
    "name": "example-mcp"}]`
    """

    context_management: dict[str, Any] | None = None
    """[컨텍스트 관리](https://docs.claude.com/en/docs/build-with-claude/context-editing)를
    위한 구성.
    """

    @property
    def _llm_type(self) -> str:
        """채팅 모델의 타입을 반환합니다."""
        return "anthropic-chat"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """환경 변수에 대한 비밀 키 매핑을 반환합니다."""
        return {
            "anthropic_api_key": "ANTHROPIC_API_KEY",
            "mcp_servers": "ANTHROPIC_MCP_SERVERS",
        }

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """클래스가 langchain에서 직렬화 가능한지 여부."""
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다."""
        return ["langchain", "chat_models", "anthropic"]

    @property
    def _identifying_params(self) -> dict[str, Any]:
        """식별 매개변수를 가져옵니다."""
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "model_kwargs": self.model_kwargs,
            "streaming": self.streaming,
            "max_retries": self.max_retries,
            "default_request_timeout": self.default_request_timeout,
            "thinking": self.thinking,
        }

    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        """추적을 위한 표준 매개변수를 가져옵니다."""
        params = self._get_invocation_params(stop=stop, **kwargs)
        ls_params = LangSmithParams(
            ls_provider="anthropic",
            ls_model_name=params.get("model", self.model),
            ls_model_type="chat",
            ls_temperature=params.get("temperature", self.temperature),
        )
        if ls_max_tokens := params.get("max_tokens", self.max_tokens):
            ls_params["ls_max_tokens"] = ls_max_tokens
        if ls_stop := stop or params.get("stop", None):
            ls_params["ls_stop"] = ls_stop
        return ls_params

    @model_validator(mode="before")
    @classmethod
    def set_default_max_tokens(cls, values: dict[str, Any]) -> Any:
        """기본 max_tokens을 설정합니다."""
        if values.get("max_tokens") is None:
            model = values.get("model") or values.get("model_name")
            values["max_tokens"] = _default_max_tokens_for(model)
        return values

    @model_validator(mode="before")
    @classmethod
    def build_extra(cls, values: dict) -> Any:
        """모델 kwargs를 빌드합니다."""
        all_required_field_names = get_pydantic_field_names(cls)
        return _build_model_kwargs(values, all_required_field_names)

    @cached_property
    def _client_params(self) -> dict[str, Any]:
        client_params: dict[str, Any] = {
            "api_key": self.anthropic_api_key.get_secret_value(),
            "base_url": self.anthropic_api_url,
            "max_retries": self.max_retries,
            "default_headers": (self.default_headers or None),
        }
        # value <= 0은 매개변수를 무시해야 함을 나타냅니다. None은 Anthropic 클라이언트에
        # 의미 있는 값이며 매개변수를 전혀 지정하지 않는 것과 다르게
        # 처리됩니다.
        if self.default_request_timeout is None or self.default_request_timeout > 0:
            client_params["timeout"] = self.default_request_timeout

        return client_params

    @cached_property
    def _client(self) -> anthropic.Client:
        client_params = self._client_params
        http_client_params = {"base_url": client_params["base_url"]}
        if "timeout" in client_params:
            http_client_params["timeout"] = client_params["timeout"]
        if self.anthropic_proxy:
            http_client_params["anthropic_proxy"] = self.anthropic_proxy
        http_client = _get_default_httpx_client(**http_client_params)
        params = {
            **client_params,
            "http_client": http_client,
        }
        return anthropic.Client(**params)

    @cached_property
    def _async_client(self) -> anthropic.AsyncClient:
        client_params = self._client_params
        http_client_params = {"base_url": client_params["base_url"]}
        if "timeout" in client_params:
            http_client_params["timeout"] = client_params["timeout"]
        if self.anthropic_proxy:
            http_client_params["anthropic_proxy"] = self.anthropic_proxy
        http_client = _get_default_async_httpx_client(**http_client_params)
        params = {
            **client_params,
            "http_client": http_client,
        }
        return anthropic.AsyncClient(**params)

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: dict,
    ) -> dict:
        """Anthropic API에 대한 요청 페이로드를 가져옵니다."""
        messages = self._convert_input(input_).to_messages()

        for idx, message in enumerate(messages):
            # v1 콘텐츠 번역
            if (
                isinstance(message, AIMessage)
                and message.response_metadata.get("output_version") == "v1"
            ):
                tcs: list[types.ToolCall] = [
                    {
                        "type": "tool_call",
                        "name": tool_call["name"],
                        "args": tool_call["args"],
                        "id": tool_call.get("id"),
                    }
                    for tool_call in message.tool_calls
                ]
                messages[idx] = message.model_copy(
                    update={
                        "content": _convert_from_v1_to_anthropic(
                            cast(list[types.ContentBlock], message.content),
                            tcs,
                            message.response_metadata.get("model_provider"),
                        )
                    }
                )

        system, formatted_messages = _format_messages(messages)

        # kwargs에 cache_control이 제공된 경우 마지막 메시지와
        # 콘텐츠 블록에 추가합니다.
        if "cache_control" in kwargs and formatted_messages:
            if isinstance(formatted_messages[-1]["content"], list):
                formatted_messages[-1]["content"][-1]["cache_control"] = kwargs.pop(
                    "cache_control"
                )
            elif isinstance(formatted_messages[-1]["content"], str):
                formatted_messages[-1]["content"] = [
                    {
                        "type": "text",
                        "text": formatted_messages[-1]["content"],
                        "cache_control": kwargs.pop("cache_control"),
                    }
                ]
            else:
                pass

        # kwargs에 cache_control이 남아있으면 최상위 매개변수로
        # API에 전달되지만, Anthropic은 메시지 내에 중첩되기를 기대합니다
        _ = kwargs.pop("cache_control", None)

        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": formatted_messages,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "stop_sequences": stop or self.stop_sequences,
            "betas": self.betas,
            "context_management": self.context_management,
            "mcp_servers": self.mcp_servers,
            "system": system,
            **self.model_kwargs,
            **kwargs,
        }
        if self.thinking is not None:
            payload["thinking"] = self.thinking
        return {k: v for k, v in payload.items() if v is not None}

    def _create(self, payload: dict) -> Any:
        if "betas" in payload:
            return self._client.beta.messages.create(**payload)
        return self._client.messages.create(**payload)

    async def _acreate(self, payload: dict) -> Any:
        if "betas" in payload:
            return await self._async_client.beta.messages.create(**payload)
        return await self._async_client.messages.create(**payload)

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        *,
        stream_usage: bool | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        if stream_usage is None:
            stream_usage = self.stream_usage
        kwargs["stream"] = True
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        try:
            stream = self._create(payload)
            coerce_content_to_string = (
                not _tools_in_params(payload)
                and not _documents_in_params(payload)
                and not _thinking_in_params(payload)
            )
            block_start_event = None
            for event in stream:
                msg, block_start_event = _make_message_chunk_from_anthropic_event(
                    event,
                    stream_usage=stream_usage,
                    coerce_content_to_string=coerce_content_to_string,
                    block_start_event=block_start_event,
                )
                if msg is not None:
                    chunk = ChatGenerationChunk(message=msg)
                    if run_manager and isinstance(msg.content, str):
                        run_manager.on_llm_new_token(msg.content, chunk=chunk)
                    yield chunk
        except anthropic.BadRequestError as e:
            _handle_anthropic_bad_request(e)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        *,
        stream_usage: bool | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        if stream_usage is None:
            stream_usage = self.stream_usage
        kwargs["stream"] = True
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        try:
            stream = await self._acreate(payload)
            coerce_content_to_string = (
                not _tools_in_params(payload)
                and not _documents_in_params(payload)
                and not _thinking_in_params(payload)
            )
            block_start_event = None
            async for event in stream:
                msg, block_start_event = _make_message_chunk_from_anthropic_event(
                    event,
                    stream_usage=stream_usage,
                    coerce_content_to_string=coerce_content_to_string,
                    block_start_event=block_start_event,
                )
                if msg is not None:
                    chunk = ChatGenerationChunk(message=msg)
                    if run_manager and isinstance(msg.content, str):
                        await run_manager.on_llm_new_token(msg.content, chunk=chunk)
                    yield chunk
        except anthropic.BadRequestError as e:
            _handle_anthropic_bad_request(e)

    def _format_output(self, data: Any, **kwargs: Any) -> ChatResult:
        """Anthropic API의 출력을 LC로 포맷합니다."""
        data_dict = data.model_dump()
        content = data_dict["content"]

        # citations가 None인 경우 제거 - anthropic sdk 0.45에서 도입됨
        for block in content:
            if (
                isinstance(block, dict)
                and "citations" in block
                and block["citations"] is None
            ):
                block.pop("citations")
            if (
                isinstance(block, dict)
                and block.get("type") == "thinking"
                and "text" in block
                and block["text"] is None
            ):
                block.pop("text")

        llm_output = {
            k: v for k, v in data_dict.items() if k not in ("content", "role", "type")
        }
        response_metadata = {"model_provider": "anthropic"}
        if "model" in llm_output and "model_name" not in llm_output:
            llm_output["model_name"] = llm_output["model"]
        if (
            len(content) == 1
            and content[0]["type"] == "text"
            and not content[0].get("citations")
        ):
            msg = AIMessage(
                content=content[0]["text"], response_metadata=response_metadata
            )
        elif any(block["type"] == "tool_use" for block in content):
            tool_calls = extract_tool_calls(content)
            msg = AIMessage(
                content=content,
                tool_calls=tool_calls,
                response_metadata=response_metadata,
            )
        else:
            msg = AIMessage(content=content, response_metadata=response_metadata)
        msg.usage_metadata = _create_usage_metadata(data.usage)
        return ChatResult(
            generations=[ChatGeneration(message=msg)],
            llm_output=llm_output,
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        try:
            data = self._create(payload)
        except anthropic.BadRequestError as e:
            _handle_anthropic_bad_request(e)
        return self._format_output(data, **kwargs)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        try:
            data = await self._acreate(payload)
        except anthropic.BadRequestError as e:
            _handle_anthropic_bad_request(e)
        return self._format_output(data, **kwargs)

    def _get_llm_for_structured_output_when_thinking_is_enabled(
        self,
        schema: dict | type,
        formatted_tool: AnthropicTool,
    ) -> Runnable[LanguageModelInput, BaseMessage]:
        thinking_admonition = (
            "Anthropic 구조화된 출력은 강제 도구 호출에 의존하는데, "
            "`thinking`이 활성화된 경우 지원되지 않습니다. 도구 호출이 "
            "생성되지 않으면 이 메서드는 langchain_core.exceptions.OutputParserException을 "
            "발생시킵니다. `thinking`을 비활성화하거나 도구가 호출되도록 "
            "프롬프트를 조정하세요."
        )
        warnings.warn(thinking_admonition, stacklevel=2)
        llm = self.bind_tools(
            [schema],
            ls_structured_output_format={
                "kwargs": {"method": "function_calling"},
                "schema": formatted_tool,
            },
        )

        def _raise_if_no_tool_calls(message: AIMessage) -> AIMessage:
            if not message.tool_calls:
                raise OutputParserException(thinking_admonition)
            return message

        return llm | _raise_if_no_tool_calls

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
        *,
        tool_choice: dict[str, str] | str | None = None,
        parallel_tool_calls: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        r"""이 채팅 모델에 도구와 유사한 객체를 바인딩합니다.

        Args:
            tools: 이 채팅 모델에 바인딩할 도구 정의 목록.
                Anthropic 형식 도구 스키마와
                `langchain_core.utils.function_calling.convert_to_openai_tool`에서 처리하는
                모든 도구 정의를 지원합니다.
            tool_choice: 모델이 호출해야 하는 도구. 옵션:

                - 문자열 또는 dict `{"type": "tool", "name": "<<tool_name>>"}`로 도구 이름: 해당 도구 호출;
                - `'auto'`, `{"type: "auto"}`, 또는 `None`: 자동으로 도구 선택 (도구 없음 포함);
                - `'any'` 또는 `{"type: "any"}`: 최소 하나의 도구 호출 강제;
            parallel_tool_calls: 병렬 도구 사용을 비활성화하려면 `False`로 설정합니다.
                기본값은 `None` (지정 없음, 병렬 도구 사용 허용).

                !!! version-added "버전 0.3.2에서 추가됨"
            kwargs: 추가 매개변수는 `bind`에 직접 전달됩니다.

        Example:
            ```python
            from langchain_anthropic import ChatAnthropic
            from pydantic import BaseModel, Field


            class GetWeather(BaseModel):
                '''Get the current weather in a given location'''

                location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


            class GetPrice(BaseModel):
                '''Get the price of a specific product.'''

                product: str = Field(..., description="The product to look up.")


            model = ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0)
            model_with_tools = model.bind_tools([GetWeather, GetPrice])
            model_with_tools.invoke(
                "What is the weather like in San Francisco",
            )
            # -> AIMessage(
            #     content=[
            #         {'text': '<thinking>\nBased on the user\'s question, the relevant function to call is GetWeather, which requires the "location" parameter.\n\nThe user has directly specified the location as "San Francisco". Since San Francisco is a well known city, I can reasonably infer they mean San Francisco, CA without needing the state specified.\n\nAll the required parameters are provided, so I can proceed with the API call.\n</thinking>', 'type': 'text'},
            #         {'text': None, 'type': 'tool_use', 'id': 'toolu_01SCgExKzQ7eqSkMHfygvYuu', 'name': 'GetWeather', 'input': {'location': 'San Francisco, CA'}}
            #     ],
            #     response_metadata={'id': 'msg_01GM3zQtoFv8jGQMW7abLnhi', 'model': 'claude-3-5-sonnet-latest', 'stop_reason': 'tool_use', 'stop_sequence': None, 'usage': {'input_tokens': 487, 'output_tokens': 145}},
            #     id='run-87b1331e-9251-4a68-acef-f0a018b639cc-0'
            # )
            ```

        예제 — tool_choice `'any'`로 도구 호출 강제:

            ```python
            from langchain_anthropic import ChatAnthropic
            from pydantic import BaseModel, Field


            class GetWeather(BaseModel):
                '''Get the current weather in a given location'''

                location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


            class GetPrice(BaseModel):
                '''Get the price of a specific product.'''

                product: str = Field(..., description="The product to look up.")


            model = ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0)
            model_with_tools = model.bind_tools([GetWeather, GetPrice], tool_choice="any")
            model_with_tools.invoke(
                "what is the weather like in San Francisco",
            )
            ```

        예제 — `tool_choice` `'<name_of_tool>'`로 특정 도구 호출 강제:

        ```python
        from langchain_anthropic import ChatAnthropic
        from pydantic import BaseModel, Field


        class GetWeather(BaseModel):
            '''Get the current weather in a given location'''

            location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


        class GetPrice(BaseModel):
            '''Get the price of a specific product.'''

            product: str = Field(..., description="The product to look up.")


        model = ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0)
        model_with_tools = model.bind_tools([GetWeather, GetPrice], tool_choice="GetWeather")
        model_with_tools.invoke("What is the weather like in San Francisco")
        ```

        예제 — 특정 도구 캐시:

        ```python
        from langchain_anthropic import ChatAnthropic, convert_to_anthropic_tool
        from pydantic import BaseModel, Field


        class GetWeather(BaseModel):
            '''Get the current weather in a given location'''

            location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


        class GetPrice(BaseModel):
            '''Get the price of a specific product.'''

            product: str = Field(..., description="The product to look up.")


        # bind_tools에 전달하기 전에 pydantic 클래스를 anthropic 도구 형식으로 변환하여
        # 도구에 'cache_control' 필드를 설정할 수 있습니다.
        cached_price_tool = convert_to_anthropic_tool(GetPrice)
        # 현재 지원되는 유일한 "cache_control" 값은
        # {"type": "ephemeral"}입니다.
        cached_price_tool["cache_control"] = {"type": "ephemeral"}

        # 베타 캐시 제어 API 사용을 활성화하려면
        # 추가 헤더를 전달해야 합니다.
        model = ChatAnthropic(
            model="claude-3-5-sonnet-latest",
            temperature=0,
        )
        model_with_tools = model.bind_tools([GetWeather, cached_price_tool])
        model_with_tools.invoke("What is the weather like in San Francisco")
        ```

        출력:

        ```python
        AIMessage(
            content=[
                {
                    "text": "Certainly! I can help you find out the current weather in San Francisco. To get this information, I'll use the GetWeather function. Let me fetch that data for you right away.",
                    "type": "text",
                },
                {
                    "id": "toolu_01TS5h8LNo7p5imcG7yRiaUM",
                    "input": {"location": "San Francisco, CA"},
                    "name": "GetWeather",
                    "type": "tool_use",
                },
            ],
            response_metadata={
                "id": "msg_01Xg7Wr5inFWgBxE5jH9rpRo",
                "model": "claude-3-5-sonnet-latest",
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 171,
                    "output_tokens": 96,
                    "cache_creation_input_tokens": 1470,
                    "cache_read_input_tokens": 0,
                },
            },
            id="run-b36a5b54-5d69-470e-a1b0-b932d00b089e-0",
            tool_calls=[
                {
                    "name": "GetWeather",
                    "args": {"location": "San Francisco, CA"},
                    "id": "toolu_01TS5h8LNo7p5imcG7yRiaUM",
                    "type": "tool_call",
                }
            ],
            usage_metadata={
                "input_tokens": 171,
                "output_tokens": 96,
                "total_tokens": 267,
            },
        )
        ```

        도구를 다시 호출하면 AIMessage.response_metadata의 "usage" 정보에서 캐시 히트가 발생했음을 확인할 수 있습니다:

        ```python
        AIMessage(
            content=[
                {
                    "text": "To get the current weather in San Francisco, I can use the GetWeather function. Let me check that for you.",
                    "type": "text",
                },
                {
                    "id": "toolu_01HtVtY1qhMFdPprx42qU2eA",
                    "input": {"location": "San Francisco, CA"},
                    "name": "GetWeather",
                    "type": "tool_use",
                },
            ],
            response_metadata={
                "id": "msg_016RfWHrRvW6DAGCdwB6Ac64",
                "model": "claude-3-5-sonnet-latest",
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 171,
                    "output_tokens": 82,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 1470,
                },
            },
            id="run-88b1f825-dcb7-4277-ac27-53df55d22001-0",
            tool_calls=[
                {
                    "name": "GetWeather",
                    "args": {"location": "San Francisco, CA"},
                    "id": "toolu_01HtVtY1qhMFdPprx42qU2eA",
                    "type": "tool_call",
                }
            ],
            usage_metadata={
                "input_tokens": 171,
                "output_tokens": 82,
                "total_tokens": 253,
            },
        )
        ```
        """  # noqa: E501
        formatted_tools = [
            tool if _is_builtin_tool(tool) else convert_to_anthropic_tool(tool)
            for tool in tools
        ]
        if not tool_choice:
            pass
        elif isinstance(tool_choice, dict):
            kwargs["tool_choice"] = tool_choice
        elif isinstance(tool_choice, str) and tool_choice in ("any", "auto"):
            kwargs["tool_choice"] = {"type": tool_choice}
        elif isinstance(tool_choice, str):
            kwargs["tool_choice"] = {"type": "tool", "name": tool_choice}
        else:
            msg = (
                f"Unrecognized 'tool_choice' type {tool_choice=}. Expected dict, "
                f"str, or None."
            )
            raise ValueError(
                msg,
            )

        if parallel_tool_calls is not None:
            disable_parallel_tool_use = not parallel_tool_calls
            if "tool_choice" in kwargs:
                kwargs["tool_choice"]["disable_parallel_tool_use"] = (
                    disable_parallel_tool_use
                )
            else:
                kwargs["tool_choice"] = {
                    "type": "auto",
                    "disable_parallel_tool_use": disable_parallel_tool_use,
                }

        return self.bind(tools=formatted_tools, **kwargs)

    def with_structured_output(
        self,
        schema: dict | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict | BaseModel]:
        """주어진 스키마에 맞게 포맷된 출력을 반환하는 모델 래퍼.

        Args:
            schema: 출력 스키마. 다음 형식으로 전달할 수 있습니다:

                - Anthropic 도구 스키마,
                - OpenAI 함수/도구 스키마,
                - JSON 스키마,
                - `TypedDict` 클래스,
                - 또는 Pydantic 클래스.

                `schema`가 Pydantic 클래스인 경우 모델 출력은 해당 클래스의
                Pydantic 인스턴스가 되며, 모델이 생성한 필드는
                Pydantic 클래스에 의해 검증됩니다. 그렇지 않으면 모델 출력은
                dict가 되며 검증되지 않습니다.

                Pydantic 또는 `TypedDict` 클래스를 지정할 때 스키마 필드의
                타입과 설명을 올바르게 지정하는 방법에 대한 자세한 내용은
                `langchain_core.utils.function_calling.convert_to_openai_tool`을 참조하세요.
            include_raw:
                `False`인 경우 파싱된 구조화된 출력만 반환됩니다.
                모델 출력 파싱 중 오류가 발생하면 예외가 발생합니다. `True`인 경우
                원시 모델 응답(`BaseMessage`)과 파싱된 모델
                응답이 모두 반환됩니다. 출력 파싱 중 오류가 발생하면
                예외가 포착되어 함께 반환됩니다.

                최종 출력은 항상 `'raw'`, `'parsed'`,
                `'parsing_error'` 키를 가진 `dict`입니다.
            kwargs: 추가 키워드 인자는 무시됩니다.

        Returns:
            `langchain_core.language_models.chat.BaseChatModel`과 동일한 입력을 받는
                `Runnable`. `include_raw`가 `False`이고 `schema`가 Pydantic 클래스인 경우,
                `Runnable`은 `schema`의 인스턴스(즉, Pydantic 객체)를 출력합니다.
                그렇지 않고 `include_raw`가 `False`이면 `Runnable`은 `dict`를 출력합니다.

                `include_raw`가 `True`인 경우, `Runnable`은 다음 키를 가진 `dict`를 출력합니다:

                - `'raw'`: `BaseMessage`
                - `'parsed'`: 파싱 오류가 있는 경우 `None`, 그렇지 않으면 타입은
                    위에서 설명한 대로 `schema`에 따라 달라집니다.
                - `'parsing_error'`: `BaseException | None`

        예제: Pydantic 스키마 (`include_raw=False`):

        ```python
        from langchain_anthropic import ChatAnthropic
        from pydantic import BaseModel


        class AnswerWithJustification(BaseModel):
            '''An answer to the user question along with justification for the answer.'''

            answer: str
            justification: str


        model = ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0)
        structured_model = model.with_structured_output(AnswerWithJustification)

        structured_model.invoke("What weighs more a pound of bricks or a pound of feathers")

        # -> AnswerWithJustification(
        #     answer='They weigh the same',
        #     justification='Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ.'
        # )
        ```

        예제: Pydantic 스키마 (`include_raw=True`):

        ```python
        from langchain_anthropic import ChatAnthropic
        from pydantic import BaseModel


        class AnswerWithJustification(BaseModel):
            '''An answer to the user question along with justification for the answer.'''

            answer: str
            justification: str


        model = ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0)
        structured_model = model.with_structured_output(AnswerWithJustification, include_raw=True)

        structured_model.invoke("What weighs more a pound of bricks or a pound of feathers")
        # -> {
        #     'raw': AIMessage(content='', additional_kwargs={'tool_calls': [{'id': 'call_Ao02pnFYXD6GN1yzc0uXPsvF', 'function': {'arguments': '{"answer":"They weigh the same.","justification":"Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ."}', 'name': 'AnswerWithJustification'}, 'type': 'function'}]}),
        #     'parsed': AnswerWithJustification(answer='They weigh the same.', justification='Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ.'),
        #     'parsing_error': None
        # }
        ```

        예제: `dict` 스키마 (`include_raw=False`):

        ```python
        from langchain_anthropic import ChatAnthropic

        schema = {
            "name": "AnswerWithJustification",
            "description": "An answer to the user question along with justification for the answer.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "justification": {"type": "string"},
                },
                "required": ["answer", "justification"],
            },
        }
        model = ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0)
        structured_model = model.with_structured_output(schema)

        structured_model.invoke("What weighs more a pound of bricks or a pound of feathers")
        # -> {
        #     'answer': 'They weigh the same',
        #     'justification': 'Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume and density of the two substances differ.'
        # }
        ```
        """  # noqa: E501
        formatted_tool = convert_to_anthropic_tool(schema)
        tool_name = formatted_tool["name"]
        if self.thinking is not None and self.thinking.get("type") == "enabled":
            llm = self._get_llm_for_structured_output_when_thinking_is_enabled(
                schema,
                formatted_tool,
            )
        else:
            llm = self.bind_tools(
                [schema],
                tool_choice=tool_name,
                ls_structured_output_format={
                    "kwargs": {"method": "function_calling"},
                    "schema": formatted_tool,
                },
            )

        if isinstance(schema, type) and is_basemodel_subclass(schema):
            output_parser: OutputParserLike = PydanticToolsParser(
                tools=[schema],
                first_tool_only=True,
            )
        else:
            output_parser = JsonOutputKeyToolsParser(
                key_name=tool_name,
                first_tool_only=True,
            )

        if include_raw:
            parser_assign = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | output_parser,
                parsing_error=lambda _: None,
            )
            parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
            parser_with_fallback = parser_assign.with_fallbacks(
                [parser_none],
                exception_key="parsing_error",
            )
            return RunnableMap(raw=llm) | parser_with_fallback
        return llm | output_parser

    def get_num_tokens_from_messages(
        self,
        messages: list[BaseMessage],
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool] | None = None,
        **kwargs: Any,
    ) -> int:
        """입력 메시지 시퀀스의 토큰을 계산합니다.

        Args:
            messages: 토큰화할 메시지 입력.
            tools: 제공된 경우, 도구 스키마로 변환할 `dict`, `BaseModel`, 함수 또는 `BaseTool`
                객체의 시퀀스.
            kwargs: 추가 키워드 인자는 Anthropic
                `messages.count_tokens` 메서드로 전달됩니다.

        기본 사용법:

        ```python
        from langchain_anthropic import ChatAnthropic
        from langchain_core.messages import HumanMessage, SystemMessage

        model = ChatAnthropic(model="claude-3-5-sonnet-20241022")

        messages = [
            SystemMessage(content="You are a scientist"),
            HumanMessage(content="Hello, Claude"),
        ]
        model.get_num_tokens_from_messages(messages)
        ```

        ```txt
        14
        ```

        도구 스키마 전달:

        ```python
        from langchain_anthropic import ChatAnthropic
        from langchain_core.messages import HumanMessage
        from langchain_core.tools import tool

        model = ChatAnthropic(model="claude-3-5-sonnet-20241022")

        @tool(parse_docstring=True)
        def get_weather(location: str) -> str:
            \"\"\"Get the current weather in a given location

            Args:
                location: The city and state, e.g. San Francisco, CA
            \"\"\"
            return "Sunny"

        messages = [
            HumanMessage(content="What's the weather like in San Francisco?"),
        ]
        model.get_num_tokens_from_messages(messages, tools=[get_weather])
        ```

        ```txt
        403
        ```

        !!! warning "0.3.0에서 동작이 변경되었습니다"
            메시지의 토큰을 계산하기 위해 Anthropic의 [토큰 카운팅 API](https://docs.claude.com/en/docs/build-with-claude/token-counting)를 사용합니다.

        """  # noqa: D214,E501
        formatted_system, formatted_messages = _format_messages(messages)
        if isinstance(formatted_system, str):
            kwargs["system"] = formatted_system
        if tools:
            kwargs["tools"] = [convert_to_anthropic_tool(tool) for tool in tools]
        if self.context_management is not None:
            kwargs["context_management"] = self.context_management

        if self.betas is not None:
            beta_response = self._client.beta.messages.count_tokens(
                betas=self.betas,
                model=self.model,
                messages=formatted_messages,  # type: ignore[arg-type]
                **kwargs,
            )
            return beta_response.input_tokens
        response = self._client.messages.count_tokens(
            model=self.model,
            messages=formatted_messages,  # type: ignore[arg-type]
            **kwargs,
        )
        return response.input_tokens


def convert_to_anthropic_tool(
    tool: dict[str, Any] | type | Callable | BaseTool,
) -> AnthropicTool:
    """도구와 유사한 객체를 Anthropic 도구 정의로 변환합니다."""
    # 이미 Anthropic 도구 형식인 경우
    if isinstance(tool, dict) and all(
        k in tool for k in ("name", "description", "input_schema")
    ):
        anthropic_formatted = AnthropicTool(tool)  # type: ignore[misc]
    else:
        oai_formatted = convert_to_openai_tool(tool)["function"]
        anthropic_formatted = AnthropicTool(
            name=oai_formatted["name"],
            input_schema=oai_formatted["parameters"],
        )
        if "description" in oai_formatted:
            anthropic_formatted["description"] = oai_formatted["description"]
    return anthropic_formatted


def _tools_in_params(params: dict) -> bool:
    return (
        "tools" in params
        or ("extra_body" in params and params["extra_body"].get("tools"))
        or "mcp_servers" in params
    )


def _thinking_in_params(params: dict) -> bool:
    return params.get("thinking", {}).get("type") == "enabled"


def _documents_in_params(params: dict) -> bool:
    for message in params.get("messages", []):
        if isinstance(message.get("content"), list):
            for block in message["content"]:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "document"
                    and block.get("citations", {}).get("enabled")
                ):
                    return True
    return False


class _AnthropicToolUse(TypedDict):
    type: Literal["tool_use"]
    name: str
    input: dict
    id: str


def _lc_tool_calls_to_anthropic_tool_use_blocks(
    tool_calls: list[ToolCall],
) -> list[_AnthropicToolUse]:
    return [
        _AnthropicToolUse(
            type="tool_use",
            name=tool_call["name"],
            input=tool_call["args"],
            id=cast("str", tool_call["id"]),
        )
        for tool_call in tool_calls
    ]


def _make_message_chunk_from_anthropic_event(
    event: anthropic.types.RawMessageStreamEvent,
    *,
    stream_usage: bool = True,
    coerce_content_to_string: bool,
    block_start_event: anthropic.types.RawMessageStreamEvent | None = None,
) -> tuple[AIMessageChunk | None, anthropic.types.RawMessageStreamEvent | None]:
    """Anthropic 스트리밍 이벤트를 `AIMessageChunk`로 변환합니다.

    Args:
        event: Anthropic SDK의 원시 스트리밍 이벤트
        stream_usage: 출력 청크에 사용량 메타데이터를 포함할지 여부.
        coerce_content_to_string: 구조화된 콘텐츠를 일반
            텍스트 문자열로 변환할지 여부. True인 경우 텍스트 콘텐츠만 보존되고, False인 경우
            도구 호출 및 인용과 같은 구조화된 콘텐츠가 유지됩니다.
        block_start_event: 이전 콘텐츠 블록 시작 이벤트, 도구 사용 블록을 추적하고
            관련 이벤트 간의 컨텍스트를 유지하는 데 사용됩니다.

    Returns:
        다음을 포함하는 튜플:
        - AIMessageChunk: 적절한 콘텐츠 및
          메타데이터가 포함된 변환된 메시지 청크, 또는 이벤트가 청크를 생성하지 않으면 None
        - RawMessageStreamEvent: 순차적 이벤트 간에 콘텐츠
          블록을 추적하기 위한 업데이트된 `block_start_event`, 또는 해당하지 않으면 None

    Note:
        모든 Anthropic 이벤트가 메시지 청크를 생성하는 것은 아닙니다. 내부
        상태 변경과 같은 이벤트는 메시지 청크에 대해 None을 반환하지만
        컨텍스트 추적을 위해 `block_start_event`를 업데이트할 수 있습니다.

    """
    message_chunk: AIMessageChunk | None = None
    # 참조: Anthropic SDK 스트리밍 구현
    # https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/lib/streaming/_messages.py  # noqa: E501

    if event.type == "message_start" and stream_usage:
        # 모델 이름을 캡처하지만 usage_metadata는 아직 포함하지 않음
        # 완전한 정보와 함께 message_delta에서 제대로 보고될 것이기 때문
        if hasattr(event.message, "model"):
            response_metadata: dict[str, Any] = {"model_name": event.message.model}
        else:
            response_metadata = {}

        message_chunk = AIMessageChunk(
            content="" if coerce_content_to_string else [],
            response_metadata=response_metadata,
        )

    elif (
        event.type == "content_block_start"
        and event.content_block is not None
        and event.content_block.type
        in (
            "tool_use",  # 표준 도구 사용
            "code_execution_tool_result",  # 내장 코드 실행 결과
            "document",
            "redacted_thinking",
            "mcp_tool_use",
            "mcp_tool_result",
            "server_tool_use",  # 서버 측 도구 사용
            "web_search_tool_result",  # 내장 웹 검색 결과
            "web_fetch_tool_result",  # 내장 웹 가져오기 결과,
        )
    ):
        if coerce_content_to_string:
            warnings.warn("예상치 못한 도구 콘텐츠 블록을 수신했습니다.", stacklevel=2)

        content_block = event.content_block.model_dump()
        content_block["index"] = event.index
        if event.content_block.type == "tool_use":
            tool_call_chunk = create_tool_call_chunk(
                index=event.index,
                id=event.content_block.id,
                name=event.content_block.name,
                args="",
            )
            tool_call_chunks = [tool_call_chunk]
        else:
            tool_call_chunks = []
        message_chunk = AIMessageChunk(
            content=[content_block],
            tool_call_chunks=tool_call_chunks,
        )
        block_start_event = event

    # 점진적 콘텐츠 업데이트 처리
    elif event.type == "content_block_delta":
        # 텍스트 및 인용 델타 (점진적 텍스트 콘텐츠)
        if event.delta.type in ("text_delta", "citations_delta"):
            if coerce_content_to_string and hasattr(event.delta, "text"):
                text = getattr(event.delta, "text", "")
                message_chunk = AIMessageChunk(content=text)
            else:
                content_block = event.delta.model_dump()
                content_block["index"] = event.index

                # 모든 인용 델타는 텍스트 블록의 일부
                content_block["type"] = "text"
                if "citation" in content_block:
                    # 존재하는 경우 인용을 리스트에 할당
                    content_block["citations"] = [content_block.pop("citation")]
                message_chunk = AIMessageChunk(content=[content_block])

        # 추론
        elif event.delta.type in {"thinking_delta", "signature_delta"}:
            content_block = event.delta.model_dump()
            content_block["index"] = event.index
            content_block["type"] = "thinking"
            message_chunk = AIMessageChunk(content=[content_block])

        # 도구 입력 JSON (스트리밍 도구 인자)
        elif event.delta.type == "input_json_delta":
            content_block = event.delta.model_dump()
            content_block["index"] = event.index
            start_event_block = (
                getattr(block_start_event, "content_block", None)
                if block_start_event
                else None
            )
            if (
                start_event_block is not None
                and getattr(start_event_block, "type", None) == "tool_use"
            ):
                tool_call_chunk = create_tool_call_chunk(
                    index=event.index,
                    id=None,
                    name=None,
                    args=event.delta.partial_json,
                )
                tool_call_chunks = [tool_call_chunk]
            else:
                tool_call_chunks = []
            message_chunk = AIMessageChunk(
                content=[content_block],
                tool_call_chunks=tool_call_chunks,
            )

    # 최종 사용량 메타데이터 및 완료 정보 처리
    elif event.type == "message_delta" and stream_usage:
        usage_metadata = _create_usage_metadata(event.usage)
        response_metadata = {
            "stop_reason": event.delta.stop_reason,
            "stop_sequence": event.delta.stop_sequence,
        }
        if context_management := getattr(event, "context_management", None):
            response_metadata["context_management"] = context_management.model_dump()
        message_chunk = AIMessageChunk(
            content="" if coerce_content_to_string else [],
            usage_metadata=usage_metadata,
            response_metadata=response_metadata,
        )
        if message_chunk.response_metadata.get("stop_reason"):
            # 최종 Anthropic 스트림 청크 표시
            message_chunk.chunk_position = "last"
    # 처리되지 않는 이벤트 타입 (예: `content_block_stop`, `ping` 이벤트)
    # https://docs.claude.com/en/docs/build-with-claude/streaming#other-events
    else:
        pass

    if message_chunk:
        message_chunk.response_metadata["model_provider"] = "anthropic"
    return message_chunk, block_start_event


def _create_usage_metadata(anthropic_usage: BaseModel) -> UsageMetadata:
    """Anthropic `Usage` 데이터로부터 LangChain `UsageMetadata`를 생성합니다.

    Note: Anthropic의 `input_tokens`는 캐시된 토큰을 제외하므로, 수동으로
    `cache_read` 및 `cache_creation` 토큰을 추가하여 실제 총합을 얻습니다.

    """
    input_token_details: dict = {
        "cache_read": getattr(anthropic_usage, "cache_read_input_tokens", None),
        "cache_creation": getattr(anthropic_usage, "cache_creation_input_tokens", None),
    }

    # 제공된 경우 캐시 TTL 정보 추가 (5분 및 1시간 임시 캐시)
    cache_creation = getattr(anthropic_usage, "cache_creation", None)

    # 현재는 5m 및 1h 키만 복사하지만, 향후 더 많은 키가 추가되면
    # 이 튜플을 확장해야 합니다
    cache_creation_keys = ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
    if cache_creation:
        if isinstance(cache_creation, BaseModel):
            cache_creation = cache_creation.model_dump()
        for k in cache_creation_keys:
            input_token_details[k] = cache_creation.get(k)

    # 전체 입력 토큰 계산: Anthropic의 `input_tokens`는 캐시된 토큰을 제외하므로,
    # 실제 총 입력 토큰 수를 얻기 위해 다시 추가해야 합니다
    input_tokens = (
        (getattr(anthropic_usage, "input_tokens", 0) or 0)  # 기본 입력 토큰
        + (input_token_details["cache_read"] or 0)  # 캐시에서 읽은 토큰
        + (input_token_details["cache_creation"] or 0)  # 캐시 생성에 사용된 토큰
    )
    output_tokens = getattr(anthropic_usage, "output_tokens", 0) or 0

    return UsageMetadata(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        input_token_details=InputTokenDetails(
            **{k: v for k, v in input_token_details.items() if v is not None},
        ),
    )
