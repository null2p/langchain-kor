"""OpenAI 채팅 래퍼."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import ssl
import sys
import warnings
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from functools import partial
from io import BytesIO
from json import JSONDecodeError
from math import ceil
from operator import itemgetter
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
    TypeVar,
    cast,
)
from urllib.parse import urlparse

import certifi
import openai
import tiktoken
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import (
    BaseChatModel,
    LangSmithParams,
)
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    BaseMessageChunk,
    ChatMessage,
    ChatMessageChunk,
    FunctionMessage,
    FunctionMessageChunk,
    HumanMessage,
    HumanMessageChunk,
    InvalidToolCall,
    SystemMessage,
    SystemMessageChunk,
    ToolCall,
    ToolMessage,
    ToolMessageChunk,
    is_data_content_block,
)
from langchain_core.messages import content as types
from langchain_core.messages.ai import (
    InputTokenDetails,
    OutputTokenDetails,
    UsageMetadata,
)
from langchain_core.messages.block_translators.openai import (
    _convert_from_v03_ai_message,
    convert_to_openai_data_block,
)
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.output_parsers.openai_tools import (
    JsonOutputKeyToolsParser,
    PydanticToolsParser,
    make_invalid_tool_call,
    parse_tool_call,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableMap,
    RunnablePassthrough,
)
from langchain_core.runnables.config import run_in_executor
from langchain_core.tools import BaseTool
from langchain_core.tools.base import _stringify
from langchain_core.utils import get_pydantic_field_names
from langchain_core.utils.function_calling import (
    convert_to_openai_function,
    convert_to_openai_tool,
)
from langchain_core.utils.pydantic import (
    PydanticBaseModel,
    TypeBaseModel,
    is_basemodel_subclass,
)
from langchain_core.utils.utils import _build_model_kwargs, from_env, secret_from_env
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    model_validator,
)
from pydantic.v1 import BaseModel as BaseModelV1
from typing_extensions import Self

from langchain_openai.chat_models._client_utils import (
    _get_default_async_httpx_client,
    _get_default_httpx_client,
    _resolve_sync_and_async_api_keys,
)
from langchain_openai.chat_models._compat import (
    _convert_from_v1_to_chat_completions,
    _convert_from_v1_to_responses,
    _convert_to_v03_ai_message,
)

if TYPE_CHECKING:
    from openai.types.responses import Response

logger = logging.getLogger(__name__)

# 이 SSL 컨텍스트는 기본 `verify=True`와 동일합니다.
# https://www.python-httpx.org/advanced/ssl/#configuring-client-instances
global_ssl_context = ssl.create_default_context(cafile=certifi.where())

WellKnownTools = (
    "file_search",
    "web_search_preview",
    "web_search",
    "computer_use_preview",
    "code_interpreter",
    "mcp",
    "image_generation",
)


def _convert_dict_to_message(_dict: Mapping[str, Any]) -> BaseMessage:
    """딕셔너리를 LangChain 메시지로 변환합니다.

    Args:
        _dict: 딕셔너리입니다.

    Returns:
        LangChain 메시지입니다.
    """
    role = _dict.get("role")
    name = _dict.get("name")
    id_ = _dict.get("id")
    if role == "user":
        return HumanMessage(content=_dict.get("content", ""), id=id_, name=name)
    if role == "assistant":
        # Azure를 위한 수정
        # 또한 OpenAI는 도구 호출에 대해 None을 반환합니다
        content = _dict.get("content", "") or ""
        additional_kwargs: dict = {}
        if function_call := _dict.get("function_call"):
            additional_kwargs["function_call"] = dict(function_call)
        tool_calls = []
        invalid_tool_calls = []
        if raw_tool_calls := _dict.get("tool_calls"):
            for raw_tool_call in raw_tool_calls:
                try:
                    tool_calls.append(parse_tool_call(raw_tool_call, return_id=True))
                except Exception as e:
                    invalid_tool_calls.append(
                        make_invalid_tool_call(raw_tool_call, str(e))
                    )
        if audio := _dict.get("audio"):
            additional_kwargs["audio"] = audio
        return AIMessage(
            content=content,
            additional_kwargs=additional_kwargs,
            name=name,
            id=id_,
            tool_calls=tool_calls,
            invalid_tool_calls=invalid_tool_calls,
        )
    if role in ("system", "developer"):
        additional_kwargs = {"__openai_role__": role} if role == "developer" else {}
        return SystemMessage(
            content=_dict.get("content", ""),
            name=name,
            id=id_,
            additional_kwargs=additional_kwargs,
        )
    if role == "function":
        return FunctionMessage(
            content=_dict.get("content", ""), name=cast(str, _dict.get("name")), id=id_
        )
    if role == "tool":
        additional_kwargs = {}
        if "name" in _dict:
            additional_kwargs["name"] = _dict["name"]
        return ToolMessage(
            content=_dict.get("content", ""),
            tool_call_id=cast(str, _dict.get("tool_call_id")),
            additional_kwargs=additional_kwargs,
            name=name,
            id=id_,
        )
    return ChatMessage(content=_dict.get("content", ""), role=role, id=id_)  # type: ignore[arg-type]


def _format_message_content(
    content: Any,
    api: Literal["chat/completions", "responses"] = "chat/completions",
    role: str | None = None,
) -> Any:
    """메시지 콘텐츠를 형식화합니다."""
    if content and isinstance(content, list):
        formatted_content = []
        for block in content:
            # 예상치 못한 블록 타입 제거
            if (
                isinstance(block, dict)
                and "type" in block
                and block["type"] in ("tool_use", "thinking", "reasoning_content")
            ):
                continue
            if (
                isinstance(block, dict)
                and is_data_content_block(block)
                # Responses API 메시지는 _compat에서 별도로 처리됩니다 (이미지 생성 호출로 파싱됨)
                and not (api == "responses" and str(role).lower().startswith("ai"))
            ):
                formatted_content.append(convert_to_openai_data_block(block, api=api))
            # Anthropic 이미지 블록
            elif (
                isinstance(block, dict)
                and block.get("type") == "image"
                and (source := block.get("source"))
                and isinstance(source, dict)
            ):
                if source.get("type") == "base64" and (
                    (media_type := source.get("media_type"))
                    and (data := source.get("data"))
                ):
                    formatted_content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{data}"},
                        }
                    )
                elif source.get("type") == "url" and (url := source.get("url")):
                    formatted_content.append(
                        {"type": "image_url", "image_url": {"url": url}}
                    )
                else:
                    continue
            else:
                formatted_content.append(block)
    else:
        formatted_content = content

    return formatted_content


def _convert_message_to_dict(
    message: BaseMessage,
    api: Literal["chat/completions", "responses"] = "chat/completions",
) -> dict:
    """LangChain 메시지를 OpenAI가 예상하는 딕셔너리 형식으로 변환합니다."""
    message_dict: dict[str, Any] = {
        "content": _format_message_content(message.content, api=api, role=message.type)
    }
    if (name := message.name or message.additional_kwargs.get("name")) is not None:
        message_dict["name"] = name

    # 역할 및 추가 메시지 데이터 채우기
    if isinstance(message, ChatMessage):
        message_dict["role"] = message.role
    elif isinstance(message, HumanMessage):
        message_dict["role"] = "user"
    elif isinstance(message, AIMessage):
        message_dict["role"] = "assistant"
        if message.tool_calls or message.invalid_tool_calls:
            message_dict["tool_calls"] = [
                _lc_tool_call_to_openai_tool_call(tc) for tc in message.tool_calls
            ] + [
                _lc_invalid_tool_call_to_openai_tool_call(tc)
                for tc in message.invalid_tool_calls
            ]
        elif "tool_calls" in message.additional_kwargs:
            message_dict["tool_calls"] = message.additional_kwargs["tool_calls"]
            tool_call_supported_props = {"id", "type", "function"}
            message_dict["tool_calls"] = [
                {k: v for k, v in tool_call.items() if k in tool_call_supported_props}
                for tool_call in message_dict["tool_calls"]
            ]
        elif "function_call" in message.additional_kwargs:
            # 동일한 메시지에 function_call과 tool_calls가 모두 있으면 OpenAI는 400 오류를 발생시킵니다.
            message_dict["function_call"] = message.additional_kwargs["function_call"]
        else:
            pass
        # 도구 호출이 있는 경우, content null 값은 빈 문자열이 아니라 None이어야 합니다.
        if "function_call" in message_dict or "tool_calls" in message_dict:
            message_dict["content"] = message_dict["content"] or None

        audio: dict[str, Any] | None = None
        for block in message.content:
            if (
                isinstance(block, dict)
                and block.get("type") == "audio"
                and (id_ := block.get("id"))
                and api != "responses"
            ):
                # openai는 데이터를 다시 전달하는 것을 지원하지 않으며 ID만 지원합니다
                # https://platform.openai.com/docs/guides/audio/multi-turn-conversations
                audio = {"id": id_}
        if not audio and "audio" in message.additional_kwargs:
            raw_audio = message.additional_kwargs["audio"]
            audio = (
                {"id": message.additional_kwargs["audio"]["id"]}
                if "id" in raw_audio
                else raw_audio
            )
        if audio:
            message_dict["audio"] = audio
    elif isinstance(message, SystemMessage):
        message_dict["role"] = message.additional_kwargs.get(
            "__openai_role__", "system"
        )
    elif isinstance(message, FunctionMessage):
        message_dict["role"] = "function"
    elif isinstance(message, ToolMessage):
        message_dict["role"] = "tool"
        message_dict["tool_call_id"] = message.tool_call_id

        supported_props = {"content", "role", "tool_call_id"}
        message_dict = {k: v for k, v in message_dict.items() if k in supported_props}
    else:
        msg = f"Got unknown type {message}"
        raise TypeError(msg)
    return message_dict


def _convert_delta_to_message_chunk(
    _dict: Mapping[str, Any], default_class: type[BaseMessageChunk]
) -> BaseMessageChunk:
    """LangChain 메시지 청크로 변환합니다."""
    id_ = _dict.get("id")
    role = cast(str, _dict.get("role"))
    content = cast(str, _dict.get("content") or "")
    additional_kwargs: dict = {}
    if _dict.get("function_call"):
        function_call = dict(_dict["function_call"])
        if "name" in function_call and function_call["name"] is None:
            function_call["name"] = ""
        additional_kwargs["function_call"] = function_call
    tool_call_chunks = []
    if raw_tool_calls := _dict.get("tool_calls"):
        try:
            tool_call_chunks = [
                tool_call_chunk(
                    name=rtc["function"].get("name"),
                    args=rtc["function"].get("arguments"),
                    id=rtc.get("id"),
                    index=rtc["index"],
                )
                for rtc in raw_tool_calls
            ]
        except KeyError:
            pass

    if role == "user" or default_class == HumanMessageChunk:
        return HumanMessageChunk(content=content, id=id_)
    if role == "assistant" or default_class == AIMessageChunk:
        return AIMessageChunk(
            content=content,
            additional_kwargs=additional_kwargs,
            id=id_,
            tool_call_chunks=tool_call_chunks,  # type: ignore[arg-type]
        )
    if role in ("system", "developer") or default_class == SystemMessageChunk:
        if role == "developer":
            additional_kwargs = {"__openai_role__": "developer"}
        else:
            additional_kwargs = {}
        return SystemMessageChunk(
            content=content, id=id_, additional_kwargs=additional_kwargs
        )
    if role == "function" or default_class == FunctionMessageChunk:
        return FunctionMessageChunk(content=content, name=_dict["name"], id=id_)
    if role == "tool" or default_class == ToolMessageChunk:
        return ToolMessageChunk(
            content=content, tool_call_id=_dict["tool_call_id"], id=id_
        )
    if role or default_class == ChatMessageChunk:
        return ChatMessageChunk(content=content, role=role, id=id_)
    return default_class(content=content, id=id_)  # type: ignore[call-arg]


def _update_token_usage(
    overall_token_usage: int | dict, new_usage: int | dict
) -> int | dict:
    # 토큰 사용량은 정수 또는 딕셔너리입니다
    # `reasoning_tokens`는 `completion_tokens_details` 내부에 중첩되어 있습니다
    if isinstance(new_usage, int):
        if not isinstance(overall_token_usage, int):
            msg = (
                f"Got different types for token usage: "
                f"{type(new_usage)} and {type(overall_token_usage)}"
            )
            raise ValueError(msg)
        return new_usage + overall_token_usage
    if isinstance(new_usage, dict):
        if not isinstance(overall_token_usage, dict):
            msg = (
                f"Got different types for token usage: "
                f"{type(new_usage)} and {type(overall_token_usage)}"
            )
            raise ValueError(msg)
        return {
            k: _update_token_usage(overall_token_usage.get(k, 0), v)
            for k, v in new_usage.items()
        }
    warnings.warn(f"Unexpected type for token usage: {type(new_usage)}")
    return new_usage


def _handle_openai_bad_request(e: openai.BadRequestError) -> None:
    if (
        "'response_format' of type 'json_schema' is not supported with this model"
    ) in e.message:
        message = (
            "This model does not support OpenAI's structured output feature, which "
            "is the default method for `with_structured_output` as of "
            "langchain-openai==0.3. To use `with_structured_output` with this model, "
            'specify `method="function_calling"`.'
        )
        warnings.warn(message)
        raise e
    if "Invalid schema for response_format" in e.message:
        message = (
            "Invalid schema for OpenAI's structured output feature, which is the "
            "default method for `with_structured_output` as of langchain-openai==0.3. "
            'Specify `method="function_calling"` instead or update your schema. '
            "See supported schemas: "
            "https://platform.openai.com/docs/guides/structured-outputs#supported-schemas"
        )
        warnings.warn(message)
        raise e
    raise


_BM = TypeVar("_BM", bound=BaseModel)
_DictOrPydanticClass: TypeAlias = dict[str, Any] | type[_BM] | type
_DictOrPydantic: TypeAlias = dict | _BM


class BaseChatOpenAI(BaseChatModel):
    """채팅을 위한 OpenAI 대규모 언어 모델 주변의 기본 래퍼입니다."""

    client: Any = Field(default=None, exclude=True)  #: :meta private:
    async_client: Any = Field(default=None, exclude=True)  #: :meta private:
    root_client: Any = Field(default=None, exclude=True)  #: :meta private:
    root_async_client: Any = Field(default=None, exclude=True)  #: :meta private:
    model_name: str = Field(default="gpt-3.5-turbo", alias="model")
    """사용할 모델 이름입니다."""
    temperature: float | None = None
    """사용할 샘플링 온도입니다."""
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    """명시적으로 지정되지 않은 `create` 호출에 유효한 모든 모델 매개변수를 보유합니다."""
    openai_api_key: (
        SecretStr | None | Callable[[], str] | Callable[[], Awaitable[str]]
    ) = Field(
        alias="api_key", default_factory=secret_from_env("OPENAI_API_KEY", default=None)
    )
    """사용할 API 키입니다.

    `OPENAI_API_KEY` 환경 변수에서 추론하거나, 문자열로 지정하거나,
    문자열을 반환하는 동기 또는 비동기 호출 가능 객체로 지정할 수 있습니다.

    ??? example "환경 변수로 지정"

        ```bash
        export OPENAI_API_KEY=...
        ```
        ```python
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model="gpt-5-nano")
        ```

    ??? example "문자열로 지정"

        ```python
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model="gpt-5-nano", api_key="...")
        ```

    ??? example "동기 호출 가능 객체로 지정"
        ```python
        from langchain_openai import ChatOpenAI

        def get_api_key() -> str:
            # API 키를 검색하는 사용자 정의 로직
            return "..."

        model = ChatOpenAI(model="gpt-5-nano", api_key=get_api_key)
        ```

    ??? example "비동기 호출 가능 객체로 지정"
        ```python
        from langchain_openai import ChatOpenAI

        async def get_api_key() -> str:
            # API 키를 검색하는 사용자 정의 비동기 로직
            return "..."

        model = ChatOpenAI(model="gpt-5-nano", api_key=get_api_key)
        ```
    """
    openai_api_base: str | None = Field(default=None, alias="base_url")
    """API 요청을 위한 기본 URL 경로입니다. 프록시나 서비스 에뮬레이터를 사용하지 않는 경우 비워두세요."""  # noqa: E501
    openai_organization: str | None = Field(default=None, alias="organization")
    """제공되지 않으면 `OPENAI_ORG_ID` 환경 변수에서 자동으로 추론됩니다."""
    # to support explicit proxy for OpenAI
    openai_proxy: str | None = Field(
        default_factory=from_env("OPENAI_PROXY", default=None)
    )
    request_timeout: float | tuple[float, float] | Any | None = Field(
        default=None, alias="timeout"
    )
    """OpenAI completion API 요청에 대한 타임아웃입니다. float, `httpx.Timeout` 또는
    `None`이 될 수 있습니다."""
    stream_usage: bool | None = None
    """스트리밍 출력에 사용량 메타데이터를 포함할지 여부입니다. 활성화되면 사용량 메타데이터를
    포함하는 추가 메시지 청크가 스트림 중에 생성됩니다.

    많은 채팅 완성 API가 스트리밍 토큰 사용량을 지원하지 않으므로,
    `openai_api_base`가 설정되거나 모델이 사용자 정의 클라이언트로 초기화되지 않는 한
    이 매개변수가 활성화됩니다.

    !!! version-added "버전 0.3.9에서 추가됨"

    !!! warning "0.3.35에서 동작 변경됨"
        기본 기본 URL 및 클라이언트에 대해 활성화됨.
    """
    max_retries: int | None = None
    """생성 시 수행할 최대 재시도 횟수입니다."""
    presence_penalty: float | None = None
    """반복되는 토큰에 패널티를 부여합니다."""
    frequency_penalty: float | None = None
    """빈도에 따라 반복되는 토큰에 패널티를 부여합니다."""
    seed: int | None = None
    """생성을 위한 시드입니다"""
    logprobs: bool | None = None
    """logprob을 반환할지 여부입니다."""
    top_logprobs: int | None = None
    """각 토큰 위치에서 반환할 가장 가능성이 높은 토큰의 수입니다. 각 토큰은 관련
    로그 확률을 가집니다. 이 매개변수를 사용하는 경우 `logprobs`가 true로 설정되어야 합니다."""
    logit_bias: dict[int, int] | None = None
    """완성에서 지정된 토큰이 나타날 가능성을 수정합니다."""
    streaming: bool = False
    """결과를 스트리밍할지 여부입니다."""
    n: int | None = None
    """각 프롬프트에 대해 생성할 채팅 완성의 수입니다."""
    top_p: float | None = None
    """각 단계에서 고려할 토큰의 총 확률 질량입니다."""
    max_tokens: int | None = Field(default=None)
    """생성할 최대 토큰 수입니다."""
    reasoning_effort: str | None = None
    """추론 모델의 추론 노력을 제한합니다. Chat Completions API에서 사용합니다.

    추론 모델 전용입니다.

    현재 지원되는 값은 `'minimal'`, `'low'`, `'medium'`, `'high'`입니다.
    추론 노력을 줄이면 응답 속도가 빨라지고 응답의 추론에 사용되는 토큰이 줄어들 수 있습니다.
    """
    reasoning: dict[str, Any] | None = None
    """추론 모델을 위한 추론 매개변수입니다. Responses API에서 사용합니다.

    ```python
    reasoning={
        "effort": "medium",  # "low", "medium", "high" 중 하나
        "summary": "auto",  # "auto", "concise", "detailed" 중 하나
    }
    ```

    !!! version-added "버전 0.3.24에서 추가됨"
    """
    verbosity: str | None = None
    """추론 모델의 응답에 대한 상세도 수준을 제어합니다. Responses API에서 사용합니다.

    현재 지원되는 값은 `'low'`, `'medium'`, `'high'`입니다.

    !!! version-added "버전 0.3.28에서 추가됨"
    """
    tiktoken_model_name: str | None = None
    """이 클래스를 사용할 때 tiktoken에 전달할 모델 이름입니다.
    Tiktoken은 문서의 토큰 수를 세어 특정 한도 이하로 제한하는 데 사용됩니다.
    기본적으로 None으로 설정되면 임베딩 모델 이름과 동일합니다. 그러나
    tiktoken이 지원하지 않는 모델 이름으로 이 Embedding 클래스를 사용하려는
    경우가 있을 수 있습니다. 여기에는 Azure 임베딩을 사용하거나 OpenAI와 유사한
    API를 제공하지만 다른 모델을 사용하는 많은 모델 제공자 중 하나를 사용할 때가
    포함됩니다. 이러한 경우 tiktoken이 호출될 때 오류가 발생하지 않도록 여기에서
    사용할 모델 이름을 지정할 수 있습니다."""
    default_headers: Mapping[str, str] | None = None
    default_query: Mapping[str, object] | None = None
    # 사용자 정의 httpx 클라이언트를 구성합니다. 자세한 내용은
    # [httpx 문서](https://www.python-httpx.org/api/#client)를 참조하세요.
    http_client: Any | None = Field(default=None, exclude=True)
    """선택적 `httpx.Client`입니다. 동기 호출에만 사용됩니다. 비동기 호출을 위한
    사용자 정의 클라이언트를 원하는 경우 `http_async_client`도 지정해야 합니다.
    """
    http_async_client: Any | None = Field(default=None, exclude=True)
    """선택적 `httpx.AsyncClient`입니다. 비동기 호출에만 사용됩니다. 동기 호출을 위한
    사용자 정의 클라이언트를 원하는 경우 `http_client`도 지정해야 합니다."""
    stop: list[str] | str | None = Field(default=None, alias="stop_sequences")
    """기본 중지 시퀀스입니다."""
    extra_body: Mapping[str, Any] | None = None
    """vLLM, LM Studio 또는 기타 제공자와 같은 OpenAI 호환 API에 요청할 때
    요청 매개변수에 포함할 선택적 추가 JSON 속성입니다.

    이는 OpenAI 호환 API 제공자에 특정하지만 표준 OpenAI API의 일부가 아닌
    사용자 정의 매개변수를 전달하는 권장 방법입니다.

    Examples:
        - [LM Studio](https://lmstudio.ai/) TTL 매개변수: `extra_body={"ttl": 300}`
        - [vLLM](https://github.com/vllm-project/vllm) 사용자 정의 매개변수:
            `extra_body={"use_beam_search": True}`
        - 기타 제공자별 매개변수

    !!! warning
        표준 OpenAI API의 일부가 아닌 사용자 정의 매개변수에 `model_kwargs`를 사용하지
        마세요. API 호출 시 오류가 발생합니다. 대신 `extra_body`를 사용하세요.
    """

    include_response_headers: bool = False
    """출력 메시지의 `response_metadata`에 응답 헤더를 포함할지 여부입니다."""
    disabled_params: dict[str, Any] | None = Field(default=None)
    """주어진 모델에 대해 비활성화해야 하는 OpenAI 클라이언트 또는
    `chat.completions` 엔드포인트의 매개변수입니다.

    `{"param": None | ['val1', 'val2']}`로 지정해야 하며, 키는 매개변수이고 값은
    None(해당 매개변수를 절대 사용하지 않음을 의미) 또는 매개변수에 대한
    비활성화된 값의 목록입니다.

    예를 들어, 오래된 모델은 `'parallel_tool_calls'` 매개변수를 전혀 지원하지 않을 수
    있으며, 이 경우 `disabled_params={"parallel_tool_calls": None}`을 전달할 수
    있습니다.

    매개변수가 비활성화되면 예를 들어 `with_structured_output`과 같은 모든 메서드에서
    기본적으로 사용되지 않습니다. 그러나 이것이 사용자가 호출 중에 매개변수를 직접
    전달하는 것을 방지하지는 않습니다.
    """

    include: list[str] | None = None
    """Responses API의 생성에 포함할 추가 필드입니다.

    지원되는 값:

    - `'file_search_call.results'`
    - `'message.input_image.image_url'`
    - `'computer_call_output.output.image_url'`
    - `'reasoning.encrypted_content'`
    - `'code_interpreter_call.outputs'`

    !!! version-added "버전 0.3.24에서 추가됨"
    """

    service_tier: str | None = None
    """요청에 대한 지연 시간 계층입니다. 옵션은 `'auto'`, `'default'`, `'flex'`입니다.
    OpenAI의 확장 계층 서비스 사용자와 관련이 있습니다.
    """

    store: bool | None = None
    """True인 경우 OpenAI가 향후 사용을 위해 응답 데이터를 저장할 수 있습니다.

    Responses API의 경우 기본값은 `True`이고 Chat Completions API의 경우 `False`입니다.

    !!! version-added "버전 0.3.24에서 추가됨"
    """

    truncation: str | None = None
    """잘림 전략(Responses API)입니다. `'auto'` 또는 `'disabled'`(기본값)일 수 있습니다.
    `'auto'`인 경우 모델은 컨텍스트 창에 맞추기 위해 메시지 시퀀스 중간에서
    입력 항목을 삭제할 수 있습니다.

    !!! version-added "버전 0.3.24에서 추가됨"
    """

    use_previous_response_id: bool = False
    """`True`인 경우 가장 최근 응답의 ID를 사용하여 항상 `previous_response_id`를
    전달합니다. Responses API 전용입니다.

    가장 최근 응답까지의 입력 메시지는 요청 페이로드에서 제거됩니다.

    예를 들어 다음 두 가지는 동일합니다:

    ```python
    model = ChatOpenAI(
        model="...",
        use_previous_response_id=True,
    )
    model.invoke(
        [
            HumanMessage("Hello"),
            AIMessage("Hi there!", response_metadata={"id": "resp_123"}),
            HumanMessage("How are you?"),
        ]
    )
    ```

    ```python
    model = ChatOpenAI(model="...", use_responses_api=True)
    model.invoke([HumanMessage("How are you?")], previous_response_id="resp_123")
    ```

    !!! version-added "버전 0.3.26에서 추가됨"
    """

    use_responses_api: bool | None = None
    """Chat API 대신 Responses API를 사용할지 여부입니다.

    지정되지 않으면 호출 매개변수를 기반으로 추론됩니다.

    !!! version-added "버전 0.3.9에서 추가됨"
    """

    output_version: str | None = Field(
        default_factory=from_env("LC_OUTPUT_VERSION", default=None)
    )
    """사용할 `AIMessage` 출력 형식의 버전입니다.

    이 필드는 채팅 모델 `AIMessage` 응답에 대한 새로운 출력 형식을 이전 버전과
    호환되는 방식으로 출시하는 데 사용됩니다.

    지원되는 값:

    - `'v0'`: `langchain-openai 0.3.x` 기준 `AIMessage` 형식.
    - `'responses/v1'`: Responses API 출력 항목을 AIMessage 콘텐츠 블록으로 형식화
        (Responses API 전용)
    - `'v1'`: LangChain 교차 공급자 표준의 v1.

    !!! warning "1.0.0에서 동작 변경됨"
        기본값이 `"responses/v1"`로 업데이트됨.
    """

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def build_extra(cls, values: dict[str, Any]) -> Any:
        """전달된 추가 매개변수에서 추가 kwargs를 빌드합니다."""
        all_required_field_names = get_pydantic_field_names(cls)
        return _build_model_kwargs(values, all_required_field_names)

    @model_validator(mode="before")
    @classmethod
    def validate_temperature(cls, values: dict[str, Any]) -> Any:
        """다양한 모델에 대한 temperature 매개변수를 검증합니다.

        - gpt-5 모델(gpt-5-chat 제외)은 `temperature=1` 또는 설정 안 함만 허용
            (기본값은 1)
        """
        model = values.get("model_name") or values.get("model") or ""

        # o1 모델의 경우, 제공되지 않으면 temperature=1로 설정합니다
        if model.startswith("o1") and "temperature" not in values:
            values["temperature"] = 1

        # gpt-5 모델의 경우, temperature 제한을 처리합니다
        # gpt-5-chat 모델은 temperature를 지원합니다
        if model.startswith("gpt-5") and "chat" not in model:
            temperature = values.get("temperature")
            if temperature is not None and temperature != 1:
                # gpt-5(non-chat)의 경우, temperature=1만 지원됩니다
                # 따라서 기본값이 아닌 값은 제거합니다
                values.pop("temperature", None)

        return values

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """환경에 api key와 python 패키지가 존재하는지 검증합니다."""
        if self.n is not None and self.n < 1:
            msg = "n은 최소 1이어야 합니다."
            raise ValueError(msg)
        if self.n is not None and self.n > 1 and self.streaming:
            msg = "스트리밍 시 n은 1이어야 합니다."
            raise ValueError(msg)

        # 이전 버전과의 호환성을 위해 OPENAI_ORGANIZATION을 확인합니다.
        self.openai_organization = (
            self.openai_organization
            or os.getenv("OPENAI_ORG_ID")
            or os.getenv("OPENAI_ORGANIZATION")
        )
        self.openai_api_base = self.openai_api_base or os.getenv("OPENAI_API_BASE")

        # 기본 기본 URL 및 클라이언트를 사용하는 경우 기본적으로 stream_usage를 활성화합니다
        if (
            all(
                getattr(self, key, None) is None
                for key in (
                    "stream_usage",
                    "openai_proxy",
                    "openai_api_base",
                    "base_url",
                    "client",
                    "root_client",
                    "async_client",
                    "root_async_client",
                    "http_client",
                    "http_async_client",
                )
            )
            and "OPENAI_BASE_URL" not in os.environ
        ):
            self.stream_usage = True

        # SecretStr 또는 Callable에서 API 키를 해석합니다
        sync_api_key_value: str | Callable[[], str] | None = None
        async_api_key_value: str | Callable[[], Awaitable[str]] | None = None

        if self.openai_api_key is not None:
            # OpenAI 및 AsyncOpenAI 클라이언트가 API 키에 대해 동기 또는 비동기
            # 호출 가능 객체를 모두 지원하므로 여기서 별도의 값을 해석해야 합니다.
            sync_api_key_value, async_api_key_value = _resolve_sync_and_async_api_keys(
                self.openai_api_key
            )

        client_params: dict = {
            "organization": self.openai_organization,
            "base_url": self.openai_api_base,
            "timeout": self.request_timeout,
            "default_headers": self.default_headers,
            "default_query": self.default_query,
        }
        if self.max_retries is not None:
            client_params["max_retries"] = self.max_retries

        if self.openai_proxy and (self.http_client or self.http_async_client):
            openai_proxy = self.openai_proxy
            http_client = self.http_client
            http_async_client = self.http_async_client
            msg = (
                "'http_client'/'http_async_client' 중 하나가 이미 지정된 경우 "
                "'openai_proxy'를 지정할 수 없습니다. 받은 값:\n"
                f"{openai_proxy=}\n{http_client=}\n{http_async_client=}"
            )
            raise ValueError(msg)
        if not self.client:
            if sync_api_key_value is None:
                # 유효한 동기 API 키가 없으면 client를 None으로 두고
                # 호출 시 유용한 오류를 발생시킵니다.
                self.client = None
                self.root_client = None
            else:
                if self.openai_proxy and not self.http_client:
                    try:
                        import httpx
                    except ImportError as e:
                        msg = (
                            "httpx 파이썬 패키지를 임포트할 수 없습니다. "
                            "`pip install httpx`를 사용하여 설치해주세요."
                        )
                        raise ImportError(msg) from e
                    self.http_client = httpx.Client(
                        proxy=self.openai_proxy, verify=global_ssl_context
                    )
                sync_specific = {
                    "http_client": self.http_client
                    or _get_default_httpx_client(
                        self.openai_api_base, self.request_timeout
                    ),
                    "api_key": sync_api_key_value,
                }
                self.root_client = openai.OpenAI(**client_params, **sync_specific)  # type: ignore[arg-type]
                self.client = self.root_client.chat.completions
        if not self.async_client:
            if self.openai_proxy and not self.http_async_client:
                try:
                    import httpx
                except ImportError as e:
                    msg = (
                        "httpx 파이썬 패키지를 임포트할 수 없습니다. "
                        "`pip install httpx`를 사용하여 설치해주세요."
                    )
                    raise ImportError(msg) from e
                self.http_async_client = httpx.AsyncClient(
                    proxy=self.openai_proxy, verify=global_ssl_context
                )
            async_specific = {
                "http_client": self.http_async_client
                or _get_default_async_httpx_client(
                    self.openai_api_base, self.request_timeout
                ),
                "api_key": async_api_key_value,
            }
            self.root_async_client = openai.AsyncOpenAI(
                **client_params,
                **async_specific,  # type: ignore[arg-type]
            )
            self.async_client = self.root_async_client.chat.completions
        return self

    @property
    def _default_params(self) -> dict[str, Any]:
        """OpenAI API 호출을 위한 기본 매개변수를 가져옵니다."""
        exclude_if_none = {
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "seed": self.seed,
            "top_p": self.top_p,
            "logprobs": self.logprobs,
            "top_logprobs": self.top_logprobs,
            "logit_bias": self.logit_bias,
            "stop": self.stop or None,  # 이것에 대한 빈 리스트도 제외합니다
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body,
            "n": self.n,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "reasoning": self.reasoning,
            "verbosity": self.verbosity,
            "include": self.include,
            "service_tier": self.service_tier,
            "truncation": self.truncation,
            "store": self.store,
        }

        return {
            "model": self.model_name,
            "stream": self.streaming,
            **{k: v for k, v in exclude_if_none.items() if v is not None},
            **self.model_kwargs,
        }

    def _combine_llm_outputs(self, llm_outputs: list[dict | None]) -> dict:
        overall_token_usage: dict = {}
        system_fingerprint = None
        for output in llm_outputs:
            if output is None:
                # 스트리밍 중에 발생합니다
                continue
            token_usage = output.get("token_usage")
            if token_usage is not None:
                for k, v in token_usage.items():
                    if v is None:
                        continue
                    if k in overall_token_usage:
                        overall_token_usage[k] = _update_token_usage(
                            overall_token_usage[k], v
                        )
                    else:
                        overall_token_usage[k] = v
            if system_fingerprint is None:
                system_fingerprint = output.get("system_fingerprint")
        combined = {"token_usage": overall_token_usage, "model_name": self.model_name}
        if system_fingerprint:
            combined["system_fingerprint"] = system_fingerprint
        return combined

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        if chunk.get("type") == "content.delta":  # beta.chat.completions.stream에서
            return None
        token_usage = chunk.get("usage")
        choices = (
            chunk.get("choices", [])
            # beta.chat.completions.stream에서
            or chunk.get("chunk", {}).get("choices", [])
        )

        usage_metadata: UsageMetadata | None = (
            _create_usage_metadata(token_usage, chunk.get("service_tier"))
            if token_usage
            else None
        )
        if len(choices) == 0:
            # logprobs는 암시적으로 None입니다
            generation_chunk = ChatGenerationChunk(
                message=default_chunk_class(content="", usage_metadata=usage_metadata),
                generation_info=base_generation_info,
            )
            if self.output_version == "v1":
                generation_chunk.message.content = []
                generation_chunk.message.response_metadata["output_version"] = "v1"

            return generation_chunk

        choice = choices[0]
        if choice["delta"] is None:
            return None

        message_chunk = _convert_delta_to_message_chunk(
            choice["delta"], default_chunk_class
        )
        generation_info = {**base_generation_info} if base_generation_info else {}

        if finish_reason := choice.get("finish_reason"):
            generation_info["finish_reason"] = finish_reason
            if model_name := chunk.get("model"):
                generation_info["model_name"] = model_name
            if system_fingerprint := chunk.get("system_fingerprint"):
                generation_info["system_fingerprint"] = system_fingerprint
            if service_tier := chunk.get("service_tier"):
                generation_info["service_tier"] = service_tier
            if isinstance(message_chunk, AIMessageChunk):
                message_chunk.chunk_position = "last"

        logprobs = choice.get("logprobs")
        if logprobs:
            generation_info["logprobs"] = logprobs

        if usage_metadata and isinstance(message_chunk, AIMessageChunk):
            message_chunk.usage_metadata = usage_metadata

        message_chunk.response_metadata["model_provider"] = "openai"
        return ChatGenerationChunk(
            message=message_chunk, generation_info=generation_info or None
        )

    def _ensure_sync_client_available(self) -> None:
        """동기 클라이언트가 사용 가능한지 확인하고, 사용 불가능하면 오류를 발생시킵니다."""
        if self.client is None:
            msg = (
                "동기 클라이언트를 사용할 수 없습니다. 이는 API 키에 대해 비동기 호출 가능 "
                "객체가 제공된 경우 발생합니다. 대신 비동기 메서드(ainvoke, astream)를 "
                "사용하거나 API 키에 문자열 또는 동기 호출 가능 객체를 제공하세요."
            )
            raise ValueError(msg)

    def _stream_responses(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        self._ensure_sync_client_available()
        kwargs["stream"] = True
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        if self.include_response_headers:
            raw_context_manager = self.root_client.with_raw_response.responses.create(
                **payload
            )
            context_manager = raw_context_manager.parse()
            headers = {"headers": dict(raw_context_manager.headers)}
        else:
            context_manager = self.root_client.responses.create(**payload)
            headers = {}
        original_schema_obj = kwargs.get("response_format")

        with context_manager as response:
            is_first_chunk = True
            current_index = -1
            current_output_index = -1
            current_sub_index = -1
            has_reasoning = False
            for chunk in response:
                metadata = headers if is_first_chunk else {}
                (
                    current_index,
                    current_output_index,
                    current_sub_index,
                    generation_chunk,
                ) = _convert_responses_chunk_to_generation_chunk(
                    chunk,
                    current_index,
                    current_output_index,
                    current_sub_index,
                    schema=original_schema_obj,
                    metadata=metadata,
                    has_reasoning=has_reasoning,
                    output_version=self.output_version,
                )
                if generation_chunk:
                    if run_manager:
                        run_manager.on_llm_new_token(
                            generation_chunk.text, chunk=generation_chunk
                        )
                    is_first_chunk = False
                    if "reasoning" in generation_chunk.message.additional_kwargs:
                        has_reasoning = True
                    yield generation_chunk

    async def _astream_responses(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        kwargs["stream"] = True
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        if self.include_response_headers:
            raw_context_manager = (
                await self.root_async_client.with_raw_response.responses.create(
                    **payload
                )
            )
            context_manager = raw_context_manager.parse()
            headers = {"headers": dict(raw_context_manager.headers)}
        else:
            context_manager = await self.root_async_client.responses.create(**payload)
            headers = {}
        original_schema_obj = kwargs.get("response_format")

        async with context_manager as response:
            is_first_chunk = True
            current_index = -1
            current_output_index = -1
            current_sub_index = -1
            has_reasoning = False
            async for chunk in response:
                metadata = headers if is_first_chunk else {}
                (
                    current_index,
                    current_output_index,
                    current_sub_index,
                    generation_chunk,
                ) = _convert_responses_chunk_to_generation_chunk(
                    chunk,
                    current_index,
                    current_output_index,
                    current_sub_index,
                    schema=original_schema_obj,
                    metadata=metadata,
                    has_reasoning=has_reasoning,
                    output_version=self.output_version,
                )
                if generation_chunk:
                    if run_manager:
                        await run_manager.on_llm_new_token(
                            generation_chunk.text, chunk=generation_chunk
                        )
                    is_first_chunk = False
                    if "reasoning" in generation_chunk.message.additional_kwargs:
                        has_reasoning = True
                    yield generation_chunk

    def _should_stream_usage(
        self, stream_usage: bool | None = None, **kwargs: Any
    ) -> bool:
        """스트리밍 출력에 사용량 메타데이터를 포함할지 여부를 결정합니다.

        이전 버전과의 호환성을 위해 kwargs 또는 `model_kwargs`에 명시적으로 전달된
        `stream_options`를 확인하고 `self.stream_usage`를 재정의합니다.
        """
        stream_usage_sources = [  # 우선순위 순서
            stream_usage,
            kwargs.get("stream_options", {}).get("include_usage"),
            self.model_kwargs.get("stream_options", {}).get("include_usage"),
            self.stream_usage,
        ]
        for source in stream_usage_sources:
            if isinstance(source, bool):
                return source
        return self.stream_usage or False

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        *,
        stream_usage: bool | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        self._ensure_sync_client_available()
        kwargs["stream"] = True
        stream_usage = self._should_stream_usage(stream_usage, **kwargs)
        if stream_usage:
            kwargs["stream_options"] = {"include_usage": stream_usage}
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        default_chunk_class: type[BaseMessageChunk] = AIMessageChunk
        base_generation_info = {}

        if "response_format" in payload:
            if self.include_response_headers:
                warnings.warn(
                    "response_format이 지정된 경우 현재 응답 헤더를 포함할 수 없습니다."
                )
            payload.pop("stream")
            response_stream = self.root_client.beta.chat.completions.stream(**payload)
            context_manager = response_stream
        else:
            if self.include_response_headers:
                raw_response = self.client.with_raw_response.create(**payload)
                response = raw_response.parse()
                base_generation_info = {"headers": dict(raw_response.headers)}
            else:
                response = self.client.create(**payload)
            context_manager = response
        try:
            with context_manager as response:
                is_first_chunk = True
                for chunk in response:
                    if not isinstance(chunk, dict):
                        chunk = chunk.model_dump()
                    generation_chunk = self._convert_chunk_to_generation_chunk(
                        chunk,
                        default_chunk_class,
                        base_generation_info if is_first_chunk else {},
                    )
                    if generation_chunk is None:
                        continue
                    default_chunk_class = generation_chunk.message.__class__
                    logprobs = (generation_chunk.generation_info or {}).get("logprobs")
                    if run_manager:
                        run_manager.on_llm_new_token(
                            generation_chunk.text,
                            chunk=generation_chunk,
                            logprobs=logprobs,
                        )
                    is_first_chunk = False
                    yield generation_chunk
        except openai.BadRequestError as e:
            _handle_openai_bad_request(e)
        if hasattr(response, "get_final_completion") and "response_format" in payload:
            final_completion = response.get_final_completion()
            generation_chunk = self._get_generation_chunk_from_completion(
                final_completion
            )
            if run_manager:
                run_manager.on_llm_new_token(
                    generation_chunk.text, chunk=generation_chunk
                )
            yield generation_chunk

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._ensure_sync_client_available()
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        generation_info = None
        raw_response = None
        try:
            if "response_format" in payload:
                payload.pop("stream")
                try:
                    raw_response = (
                        self.root_client.chat.completions.with_raw_response.parse(
                            **payload
                        )
                    )
                    response = raw_response.parse()
                except openai.BadRequestError as e:
                    _handle_openai_bad_request(e)
            elif self._use_responses_api(payload):
                original_schema_obj = kwargs.get("response_format")
                if original_schema_obj and _is_pydantic_class(original_schema_obj):
                    raw_response = self.root_client.responses.with_raw_response.parse(
                        **payload
                    )
                else:
                    raw_response = self.root_client.responses.with_raw_response.create(
                        **payload
                    )
                response = raw_response.parse()
                if self.include_response_headers:
                    generation_info = {"headers": dict(raw_response.headers)}
                return _construct_lc_result_from_responses_api(
                    response,
                    schema=original_schema_obj,
                    metadata=generation_info,
                    output_version=self.output_version,
                )
            else:
                raw_response = self.client.with_raw_response.create(**payload)
                response = raw_response.parse()
        except Exception as e:
            if raw_response is not None and hasattr(raw_response, "http_response"):
                e.response = raw_response.http_response  # type: ignore[attr-defined]
            raise e
        if (
            self.include_response_headers
            and raw_response is not None
            and hasattr(raw_response, "headers")
        ):
            generation_info = {"headers": dict(raw_response.headers)}
        return self._create_chat_result(response, generation_info)

    def _use_responses_api(self, payload: dict) -> bool:
        if isinstance(self.use_responses_api, bool):
            return self.use_responses_api
        if (
            self.output_version == "responses/v1"
            or self.include is not None
            or self.reasoning is not None
            or self.truncation is not None
            or self.use_previous_response_id
        ):
            return True
        return _use_responses_api(payload)

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        messages = self._convert_input(input_).to_messages()
        if stop is not None:
            kwargs["stop"] = stop

        payload = {**self._default_params, **kwargs}

        if self._use_responses_api(payload):
            if self.use_previous_response_id:
                last_messages, previous_response_id = _get_last_messages(messages)
                payload_to_use = last_messages if previous_response_id else messages
                if previous_response_id:
                    payload["previous_response_id"] = previous_response_id
                payload = _construct_responses_api_payload(payload_to_use, payload)
            else:
                payload = _construct_responses_api_payload(messages, payload)
        else:
            payload["messages"] = [
                _convert_message_to_dict(_convert_from_v1_to_chat_completions(m))
                if isinstance(m, AIMessage)
                else _convert_message_to_dict(m)
                for m in messages
            ]
        return payload

    def _create_chat_result(
        self,
        response: dict | openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        generations = []

        response_dict = (
            response if isinstance(response, dict) else response.model_dump()
        )
        # 때때로 AI 모델 호출에서 오류가 발생할 수 있으며, 이 경우 오류를 발생시켜야 합니다
        # (일반적으로 `choices`에 대한 null 값이 뒤따르며, 이는 아래에서 별도로 처리합니다).
        if response_dict.get("error"):
            raise ValueError(response_dict.get("error"))

        # 잘못된 형식의 응답을 반환하는 비OpenAI 채팅 완성 API에 대해 유익한 오류 메시지를 발생시킵니다.
        try:
            choices = response_dict["choices"]
        except KeyError as e:
            msg = f"응답에 `choices` 키가 없습니다: {response_dict.keys()}"
            raise KeyError(msg) from e

        if choices is None:
            msg = "`choices`에 대한 null 값을 가진 응답을 받았습니다."
            raise TypeError(msg)

        token_usage = response_dict.get("usage")
        service_tier = response_dict.get("service_tier")

        for res in choices:
            message = _convert_dict_to_message(res["message"])
            if token_usage and isinstance(message, AIMessage):
                message.usage_metadata = _create_usage_metadata(
                    token_usage, service_tier
                )
            generation_info = generation_info or {}
            generation_info["finish_reason"] = (
                res.get("finish_reason")
                if res.get("finish_reason") is not None
                else generation_info.get("finish_reason")
            )
            if "logprobs" in res:
                generation_info["logprobs"] = res["logprobs"]
            gen = ChatGeneration(message=message, generation_info=generation_info)
            generations.append(gen)
        llm_output = {
            "token_usage": token_usage,
            "model_provider": "openai",
            "model_name": response_dict.get("model", self.model_name),
            "system_fingerprint": response_dict.get("system_fingerprint", ""),
        }
        if "id" in response_dict:
            llm_output["id"] = response_dict["id"]
        if service_tier:
            llm_output["service_tier"] = service_tier

        if isinstance(response, openai.BaseModel) and getattr(
            response, "choices", None
        ):
            message = response.choices[0].message  # type: ignore[attr-defined]
            if hasattr(message, "parsed"):
                generations[0].message.additional_kwargs["parsed"] = message.parsed
            if hasattr(message, "refusal"):
                generations[0].message.additional_kwargs["refusal"] = message.refusal

        return ChatResult(generations=generations, llm_output=llm_output)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        *,
        stream_usage: bool | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        kwargs["stream"] = True
        stream_usage = self._should_stream_usage(stream_usage, **kwargs)
        if stream_usage:
            kwargs["stream_options"] = {"include_usage": stream_usage}
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        default_chunk_class: type[BaseMessageChunk] = AIMessageChunk
        base_generation_info = {}

        if "response_format" in payload:
            if self.include_response_headers:
                warnings.warn(
                    "response_format이 지정된 경우 현재 응답 헤더를 포함할 수 없습니다."
                )
            payload.pop("stream")
            response_stream = self.root_async_client.beta.chat.completions.stream(
                **payload
            )
            context_manager = response_stream
        else:
            if self.include_response_headers:
                raw_response = await self.async_client.with_raw_response.create(
                    **payload
                )
                response = raw_response.parse()
                base_generation_info = {"headers": dict(raw_response.headers)}
            else:
                response = await self.async_client.create(**payload)
            context_manager = response
        try:
            async with context_manager as response:
                is_first_chunk = True
                async for chunk in response:
                    if not isinstance(chunk, dict):
                        chunk = chunk.model_dump()
                    generation_chunk = self._convert_chunk_to_generation_chunk(
                        chunk,
                        default_chunk_class,
                        base_generation_info if is_first_chunk else {},
                    )
                    if generation_chunk is None:
                        continue
                    default_chunk_class = generation_chunk.message.__class__
                    logprobs = (generation_chunk.generation_info or {}).get("logprobs")
                    if run_manager:
                        await run_manager.on_llm_new_token(
                            generation_chunk.text,
                            chunk=generation_chunk,
                            logprobs=logprobs,
                        )
                    is_first_chunk = False
                    yield generation_chunk
        except openai.BadRequestError as e:
            _handle_openai_bad_request(e)
        if hasattr(response, "get_final_completion") and "response_format" in payload:
            final_completion = await response.get_final_completion()
            generation_chunk = self._get_generation_chunk_from_completion(
                final_completion
            )
            if run_manager:
                await run_manager.on_llm_new_token(
                    generation_chunk.text, chunk=generation_chunk
                )
            yield generation_chunk

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        generation_info = None
        raw_response = None
        try:
            if "response_format" in payload:
                payload.pop("stream")
                try:
                    raw_response = await self.root_async_client.chat.completions.with_raw_response.parse(  # noqa: E501
                        **payload
                    )
                    response = raw_response.parse()
                except openai.BadRequestError as e:
                    _handle_openai_bad_request(e)
            elif self._use_responses_api(payload):
                original_schema_obj = kwargs.get("response_format")
                if original_schema_obj and _is_pydantic_class(original_schema_obj):
                    raw_response = (
                        await self.root_async_client.responses.with_raw_response.parse(
                            **payload
                        )
                    )
                else:
                    raw_response = (
                        await self.root_async_client.responses.with_raw_response.create(
                            **payload
                        )
                    )
                response = raw_response.parse()
                if self.include_response_headers:
                    generation_info = {"headers": dict(raw_response.headers)}
                return _construct_lc_result_from_responses_api(
                    response,
                    schema=original_schema_obj,
                    metadata=generation_info,
                    output_version=self.output_version,
                )
            else:
                raw_response = await self.async_client.with_raw_response.create(
                    **payload
                )
                response = raw_response.parse()
        except Exception as e:
            if raw_response is not None and hasattr(raw_response, "http_response"):
                e.response = raw_response.http_response  # type: ignore[attr-defined]
            raise e
        if (
            self.include_response_headers
            and raw_response is not None
            and hasattr(raw_response, "headers")
        ):
            generation_info = {"headers": dict(raw_response.headers)}
        return await run_in_executor(
            None, self._create_chat_result, response, generation_info
        )

    @property
    def _identifying_params(self) -> dict[str, Any]:
        """식별 매개변수를 가져옵니다."""
        return {"model_name": self.model_name, **self._default_params}

    def _get_invocation_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """모델을 호출하는 데 사용되는 매개변수를 가져옵니다."""
        params = {
            "model": self.model_name,
            **super()._get_invocation_params(stop=stop),
            **self._default_params,
            **kwargs,
        }
        # 내장 원격 MCP 도구 호출에서 헤더 숨기기
        if (tools := params.get("tools")) and isinstance(tools, list):
            params["tools"] = [
                ({**tool, "headers": "**REDACTED**"} if "headers" in tool else tool)
                if isinstance(tool, dict) and tool.get("type") == "mcp"
                else tool
                for tool in tools
            ]

        return params

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> LangSmithParams:
        """추적을 위한 표준 매개변수를 가져옵니다."""
        params = self._get_invocation_params(stop=stop, **kwargs)
        ls_params = LangSmithParams(
            ls_provider="openai",
            ls_model_name=params.get("model", self.model_name),
            ls_model_type="chat",
            ls_temperature=params.get("temperature", self.temperature),
        )
        if ls_max_tokens := params.get("max_tokens", self.max_tokens) or params.get(
            "max_completion_tokens", self.max_tokens
        ):
            ls_params["ls_max_tokens"] = ls_max_tokens
        if ls_stop := stop or params.get("stop", None):
            ls_params["ls_stop"] = ls_stop
        return ls_params

    @property
    def _llm_type(self) -> str:
        """채팅 모델의 타입을 반환합니다.

        특정 모델 이름에 관계없이 항상 `'openai-chat'`을 반환합니다.
        """
        return "openai-chat"

    def _get_encoding_model(self) -> tuple[str, tiktoken.Encoding]:
        if self.tiktoken_model_name is not None:
            model = self.tiktoken_model_name
        else:
            model = self.model_name
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoder = "cl100k_base"
            if (
                self.model_name.startswith("gpt-4o")
                or self.model_name.startswith("gpt-4.1")
                or self.model_name.startswith("gpt-5")
            ):
                encoder = "o200k_base"
            encoding = tiktoken.get_encoding(encoder)
        return model, encoding

    def get_token_ids(self, text: str) -> list[int]:
        """tiktoken 패키지를 사용하여 텍스트에 존재하는 토큰을 가져옵니다."""
        if self.custom_get_token_ids is not None:
            return self.custom_get_token_ids(text)
        # Python 3.7 이하에서는 tiktoken이 지원되지 않습니다
        if sys.version_info[1] <= 7:
            return super().get_token_ids(text)
        _, encoding_model = self._get_encoding_model()
        return encoding_model.encode(text)

    def get_num_tokens_from_messages(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool] | None = None,
    ) -> int:
        """`tiktoken` 패키지를 사용하여 `gpt-3.5-turbo` 및 `gpt-4`에 대한 토큰 수를 계산합니다.

        !!! warning
            이미지를 base64 문자열로 지정하는 경우 이미지 토큰을 계산하려면 `pillow`가
            설치되어 있어야 하며, 이미지를 URL로 지정하는 경우 `pillow`와 `httpx`가 모두
            설치되어 있어야 합니다. 이들이 설치되어 있지 않으면 토큰 계산에서 이미지
            입력이 무시됩니다.

        [OpenAI 참조](https://github.com/openai/openai-cookbook/blob/main/examples/How_to_format_inputs_to_ChatGPT_models.ipynb).

        Args:
            messages: 토큰화할 메시지 입력입니다.
            tools: 제공된 경우, 도구 스키마로 변환될 `dict`, `BaseModel`, 함수 또는
                `BaseTool`의 시퀀스입니다.
        """
        # TODO: 바인딩된 도구를 입력의 일부로 계산합니다.
        if tools is not None:
            warnings.warn(
                "도구 스키마의 토큰 계산은 아직 지원되지 않습니다. 도구를 무시합니다."
            )
        if sys.version_info[1] <= 7:
            return super().get_num_tokens_from_messages(messages)
        model, encoding = self._get_encoding_model()
        if model.startswith("gpt-3.5-turbo-0301"):
            # 모든 메시지는 <im_start>{role/name}\n{content}<im_end>\n 형식을 따릅니다
            tokens_per_message = 4
            # 이름이 있으면 역할이 생략됩니다
            tokens_per_name = -1
        elif model.startswith(("gpt-3.5-turbo", "gpt-4", "gpt-5")):
            tokens_per_message = 3
            tokens_per_name = 1
        else:
            msg = (
                f"get_num_tokens_from_messages()는 현재 모델 {model}에 대해 구현되지 "
                f"않았습니다. 메시지가 토큰으로 변환되는 방법에 대한 정보는 "
                "https://platform.openai.com/docs/guides/text-generation/managing-tokens"
                "를 참조하세요."
            )
            raise NotImplementedError(msg)
        num_tokens = 0
        messages_dict = [_convert_message_to_dict(m) for m in messages]
        for message in messages_dict:
            num_tokens += tokens_per_message
            for key, value in message.items():
                # 이것은 추론된 근사치입니다. OpenAI는 도구 메시지 토큰을 계산하는 방법을 문서화하지 않습니다.
                if key == "tool_call_id":
                    num_tokens += 3
                    continue
                if isinstance(value, list):
                    # 내용 또는 도구 호출
                    for val in value:
                        if isinstance(val, str) or val["type"] == "text":
                            text = val["text"] if isinstance(val, dict) else val
                            num_tokens += len(encoding.encode(text))
                        elif val["type"] == "image_url":
                            if val["image_url"].get("detail") == "low":
                                num_tokens += 85
                            else:
                                image_size = _url_to_size(val["image_url"]["url"])
                                if not image_size:
                                    continue
                                num_tokens += _count_image_tokens(*image_size)
                        # 도구/함수 호출 토큰 계산은 OpenAI에서 문서화되지 않았습니다.
                        # 이것은 근사치입니다.
                        elif val["type"] == "function":
                            num_tokens += len(
                                encoding.encode(val["function"]["arguments"])
                            )
                            num_tokens += len(encoding.encode(val["function"]["name"]))
                        elif val["type"] == "file":
                            warnings.warn(
                                "파일 입력에 대한 토큰 계산은 지원되지 않습니다. "
                                "파일 입력을 무시합니다."
                            )
                        else:
                            msg = f"인식할 수 없는 콘텐츠 블록 타입입니다\n\n{val}"
                            raise ValueError(msg)
                elif not value:
                    continue
                else:
                    # 메시지 값이 문자열이 아닌 경우 str(value)로 변환합니다
                    # 함수 메시지에서 발생합니다
                    num_tokens += len(encoding.encode(str(value)))
                if key == "name":
                    num_tokens += tokens_per_name
        # 모든 응답은 <im_start>assistant로 시작됩니다
        num_tokens += 3
        return num_tokens

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
        *,
        tool_choice: dict | str | bool | None = None,
        strict: bool | None = None,
        parallel_tool_calls: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """도구와 유사한 객체를 이 채팅 모델에 바인딩합니다.

        모델이 OpenAI 도구 호출 API와 호환된다고 가정합니다.

        Args:
            tools: 이 채팅 모델에 바인딩할 도구 정의 목록입니다.
                `langchain_core.utils.function_calling.convert_to_openai_tool`에서 처리하는
                모든 도구 정의를 지원합니다.
            tool_choice: 모델이 호출해야 하는 도구입니다. 옵션:

                - `'<<tool_name>>'` 형식의 `str`: `<<tool_name>>` 도구를 호출합니다.
                - `'auto'`: 도구를 자동으로 선택합니다 (도구 없음 포함).
                - `'none'`: 도구를 호출하지 않습니다.
                - `'any'` 또는 `'required'` 또는 `True`: 최소 하나의 도구를 강제로 호출합니다.
                - `{"type": "function", "function": {"name": <<tool_name>>}}` 형식의 `dict`: `<<tool_name>>` 도구를 호출합니다.
                - `False` 또는 `None`: 효과 없음, 기본 OpenAI 동작입니다.
            strict: `True`인 경우 모델 출력이 도구 정의에 제공된 JSON Schema와 정확히
                일치하도록 보장됩니다. 입력 스키마도
                [지원되는 스키마](https://platform.openai.com/docs/guides/structured-outputs/supported-schemas?api-mode=responses#supported-schemas)에
                따라 검증됩니다.
                `False`인 경우 입력 스키마가 검증되지 않고 모델 출력도 검증되지 않습니다.
                `None`인 경우 `strict` 인자가 모델에 전달되지 않습니다.
            parallel_tool_calls: 병렬 도구 사용을 비활성화하려면 `False`로 설정합니다.
                기본값은 `None`입니다 (지정 없음, 병렬 도구 사용 허용).
            kwargs: 추가 매개변수는 `bind`에 직접 전달됩니다.
        """  # noqa: E501
        if parallel_tool_calls is not None:
            kwargs["parallel_tool_calls"] = parallel_tool_calls
        formatted_tools = [
            convert_to_openai_tool(tool, strict=strict) for tool in tools
        ]
        tool_names = []
        for tool in formatted_tools:
            if "function" in tool:
                tool_names.append(tool["function"]["name"])
            elif "name" in tool:
                tool_names.append(tool["name"])
            else:
                pass
        if tool_choice:
            if isinstance(tool_choice, str):
                # tool_choice는 도구/함수 이름입니다
                if tool_choice in tool_names:
                    tool_choice = {
                        "type": "function",
                        "function": {"name": tool_choice},
                    }
                elif tool_choice in WellKnownTools:
                    tool_choice = {"type": tool_choice}
                # 'any'는 OpenAI API에서 기본적으로 지원되지 않습니다.
                # 다른 모델들이 'required' 대신 'any'를 사용하므로 우리는 'any'를 지원합니다.
                elif tool_choice == "any":
                    tool_choice = "required"
                else:
                    pass
            elif isinstance(tool_choice, bool):
                tool_choice = "required"
            elif isinstance(tool_choice, dict):
                pass
            else:
                msg = (
                    f"인식할 수 없는 tool_choice 타입입니다. str, bool 또는 dict가 예상됩니다. "
                    f"받은 값: {tool_choice}"
                )
                raise ValueError(msg)
            kwargs["tool_choice"] = tool_choice
        return super().bind(tools=formatted_tools, **kwargs)

    def with_structured_output(
        self,
        schema: _DictOrPydanticClass | None = None,
        *,
        method: Literal[
            "function_calling", "json_mode", "json_schema"
        ] = "function_calling",
        include_raw: bool = False,
        strict: bool | None = None,
        tools: list | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, _DictOrPydantic]:
        """주어진 스키마와 일치하도록 형식화된 출력을 반환하는 모델 래퍼입니다.

        Args:
            schema: 출력 스키마입니다. 다음과 같이 전달할 수 있습니다:

                - OpenAI 함수/도구 스키마,
                - JSON Schema,
                - `TypedDict` 클래스,
                - 또는 Pydantic 클래스.

                `schema`가 Pydantic 클래스인 경우 모델 출력은 해당 클래스의 Pydantic
                인스턴스가 되며, 모델 생성 필드는 Pydantic 클래스에 의해 검증됩니다.
                그렇지 않으면 모델 출력은 dict이며 검증되지 않습니다.

                Pydantic 또는 `TypedDict` 클래스를 지정할 때 스키마 필드의 타입과
                설명을 올바르게 지정하는 방법에 대한 자세한 내용은
                `langchain_core.utils.function_calling.convert_to_openai_tool`을 참조하세요.

            method: 모델 생성을 조정하는 방법으로, 다음 중 하나입니다:

                - `'function_calling'`:
                    OpenAI의 [도구 호출 API](https://platform.openai.com/docs/guides/function-calling)를
                    사용합니다 (이전에는 함수 호출이라고 불렸습니다)
                - `'json_schema'`:
                    OpenAI의 [구조화된 출력 API](https://platform.openai.com/docs/guides/structured-outputs)를
                    사용합니다
                - `'json_mode'`:
                    OpenAI의 [JSON 모드](https://platform.openai.com/docs/guides/structured-outputs/json-mode)를
                    사용합니다.
                    JSON 모드를 사용하는 경우 출력을 원하는 스키마로 형식화하기 위한
                    지침을 모델 호출에 포함해야 합니다

            include_raw:
                `False`인 경우 파싱된 구조화된 출력만 반환됩니다. 모델 출력 파싱 중
                오류가 발생하면 발생합니다. `True`인 경우 원시 모델 응답(`BaseMessage`)과
                파싱된 모델 응답이 모두 반환됩니다. 출력 파싱 중 오류가 발생하면
                포착되어 반환됩니다.

                최종 출력은 항상 `'raw'`, `'parsed'`, `'parsing_error'` 키를 가진
                `dict`입니다.
            strict:

                - `True`:
                    모델 출력이 스키마와 정확히 일치하도록 보장됩니다.
                    입력 스키마도
                    [지원되는 스키마](https://platform.openai.com/docs/guides/structured-outputs/supported-schemas?api-mode=responses#supported-schemas)에
                    따라 검증됩니다.
                - `False`:
                    입력 스키마가 검증되지 않고 모델 출력도 검증되지 않습니다.
                - `None`:
                    `strict` 인자가 모델에 전달되지 않습니다.

            tools:
                채팅 모델에 바인딩할 도구와 유사한 객체의 목록입니다. 다음이 필요합니다:

                - `method`가 `'json_schema'`입니다 (기본값).
                - `strict=True`
                - `include_raw=True`

                모델이 도구를 호출하기로 선택하면 `'raw'`의 결과 `AIMessage`에
                도구 호출이 포함됩니다.

                ??? example

                    ```python
                    from langchain.chat_models import init_chat_model
                    from pydantic import BaseModel


                    class ResponseSchema(BaseModel):
                        response: str


                    def get_weather(location: str) -> str:
                        \"\"\"Get weather at a location.\"\"\"
                        pass

                    model = init_chat_model("openai:gpt-4o-mini")

                    structured_model = model.with_structured_output(
                        ResponseSchema,
                        tools=[get_weather],
                        strict=True,
                        include_raw=True,
                    )

                    structured_model.invoke("What's the weather in Boston?")
                    ```

                    ```python
                    {
                        "raw": AIMessage(content="", tool_calls=[...], ...),
                        "parsing_error": None,
                        "parsed": None,
                    }
                    ```

            kwargs: 추가 키워드 인자는 모델에 전달됩니다.

        Returns:
            `langchain_core.language_models.chat.BaseChatModel`과 동일한 입력을 받는
                `Runnable`입니다. `include_raw`가 `False`이고 `schema`가 Pydantic
                클래스인 경우 `Runnable`은 `schema`의 인스턴스(즉, Pydantic 객체)를
                출력합니다. 그렇지 않고 `include_raw`가 `False`인 경우 `Runnable`은
                `dict`를 출력합니다.

                `include_raw`가 `True`인 경우 `Runnable`은 다음 키를 가진 `dict`를
                출력합니다:

                - `'raw'`: `BaseMessage`
                - `'parsed'`: 파싱 오류가 있는 경우 `None`, 그렇지 않으면 위에서 설명한
                    대로 `schema`에 따라 타입이 결정됩니다.
                - `'parsing_error'`: `BaseException | None`

        !!! warning "0.3.12에서 동작 변경됨"
            `tools` 지원이 추가되었습니다.

        !!! warning "0.3.21에서 동작 변경됨"
            `kwargs`를 모델에 전달합니다.
        """
        if strict is not None and method == "json_mode":
            msg = "인자 `strict`는 `method`='json_mode'와 함께 지원되지 않습니다"
            raise ValueError(msg)
        is_pydantic_schema = _is_pydantic_class(schema)

        if method == "json_schema":
            # Pydantic BaseModel V1 확인
            if (
                is_pydantic_schema and issubclass(schema, BaseModelV1)  # type: ignore[arg-type]
            ):
                warnings.warn(
                    "Pydantic BaseModel V1 스키마를 받았습니다. 이는 "
                    'method="json_schema"에서 지원되지 않습니다. method="function_calling"을 '
                    "사용하거나 JSON Schema 또는 Pydantic V2 BaseModel을 통해 스키마를 지정하세요. "
                    'method="function_calling"으로 재정의합니다.'
                )
                method = "function_calling"
            # 호환되지 않는 모델 확인
            if self.model_name and (
                self.model_name.startswith("gpt-3")
                or self.model_name.startswith("gpt-4-")
                or self.model_name == "gpt-4"
            ):
                warnings.warn(
                    f"모델 {self.model_name}은 OpenAI의 구조화된 출력 API를 지원하지 않으므로 "
                    f"method='json_schema'를 사용할 수 없습니다. 지원되는 모델은 여기에서 "
                    f"확인할 수 있습니다: "
                    f"https://platform.openai.com/docs/guides/structured-outputs#supported-models. "  # noqa: E501
                    "이 경고를 수정하려면 `method='function_calling'을 설정하세요. "
                    "method='function_calling'으로 재정의합니다."
                )
                method = "function_calling"

        if method == "function_calling":
            if schema is None:
                msg = (
                    "method가 'json_mode'가 아닌 경우 schema를 지정해야 합니다. "
                    "None을 받았습니다."
                )
                raise ValueError(msg)
            tool_name = convert_to_openai_tool(schema)["function"]["name"]
            bind_kwargs = self._filter_disabled_params(
                **{
                    "tool_choice": tool_name,
                    "parallel_tool_calls": False,
                    "strict": strict,
                    "ls_structured_output_format": {
                        "kwargs": {"method": method, "strict": strict},
                        "schema": schema,
                    },
                    **kwargs,
                }
            )

            llm = self.bind_tools([schema], **bind_kwargs)
            if is_pydantic_schema:
                output_parser: Runnable = PydanticToolsParser(
                    tools=[schema],  # type: ignore[list-item]
                    first_tool_only=True,  # type: ignore[list-item]
                )
            else:
                output_parser = JsonOutputKeyToolsParser(
                    key_name=tool_name, first_tool_only=True
                )
        elif method == "json_mode":
            llm = self.bind(
                **{
                    "response_format": {"type": "json_object"},
                    "ls_structured_output_format": {
                        "kwargs": {"method": method},
                        "schema": schema,
                    },
                    **kwargs,
                }
            )
            output_parser = (
                PydanticOutputParser(pydantic_object=schema)  # type: ignore[arg-type]
                if is_pydantic_schema
                else JsonOutputParser()
            )
        elif method == "json_schema":
            if schema is None:
                msg = (
                    "method가 'json_mode'가 아닌 경우 schema를 지정해야 합니다. "
                    "None을 받았습니다."
                )
                raise ValueError(msg)
            response_format = _convert_to_openai_response_format(schema, strict=strict)
            bind_kwargs = {
                **dict(
                    response_format=response_format,
                    ls_structured_output_format={
                        "kwargs": {"method": method, "strict": strict},
                        "schema": convert_to_openai_tool(schema),
                    },
                    **kwargs,
                )
            }
            if tools:
                bind_kwargs["tools"] = [
                    convert_to_openai_tool(t, strict=strict) for t in tools
                ]
            llm = self.bind(**bind_kwargs)
            if is_pydantic_schema:
                output_parser = RunnableLambda(
                    partial(_oai_structured_outputs_parser, schema=cast(type, schema))
                ).with_types(output_type=cast(type, schema))
            else:
                output_parser = JsonOutputParser()
        else:
            msg = (
                f"인식할 수 없는 method 인자입니다. 'function_calling' 또는 "
                f"'json_mode' 중 하나가 예상됩니다. 받은 값: '{method}'"
            )
            raise ValueError(msg)

        if include_raw:
            parser_assign = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | output_parser, parsing_error=lambda _: None
            )
            parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
            parser_with_fallback = parser_assign.with_fallbacks(
                [parser_none], exception_key="parsing_error"
            )
            return RunnableMap(raw=llm) | parser_with_fallback
        return llm | output_parser

    def _filter_disabled_params(self, **kwargs: Any) -> dict[str, Any]:
        if not self.disabled_params:
            return kwargs
        filtered = {}
        for k, v in kwargs.items():
            # Skip param
            if k in self.disabled_params and (
                self.disabled_params[k] is None or v in self.disabled_params[k]
            ):
                continue
            # Keep param
            filtered[k] = v
        return filtered

    def _get_generation_chunk_from_completion(
        self, completion: openai.BaseModel
    ) -> ChatGenerationChunk:
        """completion에서 청크를 가져옵니다 (예: 스트림의 최종 completion에서)."""
        chat_result = self._create_chat_result(completion)
        chat_message = chat_result.generations[0].message
        if isinstance(chat_message, AIMessage):
            usage_metadata = chat_message.usage_metadata
            # 이미 청크로 전송된 tool_calls 건너뛰기
            if "tool_calls" in chat_message.additional_kwargs:
                chat_message.additional_kwargs.pop("tool_calls")
        else:
            usage_metadata = None
        message = AIMessageChunk(
            content="",
            additional_kwargs=chat_message.additional_kwargs,
            usage_metadata=usage_metadata,
        )
        return ChatGenerationChunk(
            message=message, generation_info=chat_result.llm_output
        )


class ChatOpenAI(BaseChatOpenAI):  # type: ignore[override]
    r"""OpenAI 채팅 모델 API에 대한 인터페이스입니다.

    ???+ info "Setup"

        `langchain-openai`를 설치하고 환경 변수 `OPENAI_API_KEY`를 설정합니다.

        ```bash
        pip install -U langchain-openai

        # 또는 uv 사용
        uv add langchain-openai
        ```

        ```bash
        export OPENAI_API_KEY="your-api-key"
        ```

    ??? info "주요 초기화 인자 — 완성 매개변수"

        | Param               | Type          | Description                                                                                      |
        | ------------------- | ------------- | ------------------------------------------------------------------------------------------------ |
        | `model`             | `str`         | 사용할 OpenAI 모델의 이름입니다.                                                                |
        | `temperature`       | `float`       | 샘플링 온도입니다.                                                                              |
        | `max_tokens`        | `int | None`  | 생성할 최대 토큰 수입니다.                                                                      |
        | `logprobs`          | `bool | None` | logprob을 반환할지 여부입니다.                                                                  |
        | `stream_options`    | `dict`        | 스트리밍 출력을 구성합니다. 예: 스트리밍 시 토큰 사용량 반환 여부 (`{"include_usage": True}`). |
        | `use_responses_api` | `bool | None` | responses API를 사용할지 여부입니다.                                                            |

        지원되는 전체 초기화 인자 목록과 설명은 아래를 참조하세요.

    ??? info "주요 초기화 인자 — 클라이언트 매개변수"

        | Param          | Type                                       | Description                                                                                     |
        | -------------- | ------------------------------------------ | ----------------------------------------------------------------------------------------------- |
        | `timeout`      | `float | Tuple[float, float] | Any | None` | 요청에 대한 타임아웃입니다.                                                                     |
        | `max_retries`  | `int | None`                               | 최대 재시도 횟수입니다.                                                                         |
        | `api_key`      | `str | None`                               | OpenAI API 키입니다. 전달되지 않으면 환경 변수 `OPENAI_API_KEY`에서 읽습니다.                  |
        | `base_url`     | `str | None`                               | API 요청을 위한 기본 URL입니다. 프록시나 서비스 에뮬레이터를 사용하는 경우에만 지정합니다.     |
        | `organization` | `str | None`                               | OpenAI 조직 ID입니다. 전달되지 않으면 환경 변수 `OPENAI_ORG_ID`에서 읽습니다.                  |

        지원되는 전체 초기화 인자 목록과 설명은 아래를 참조하세요.

    ??? info "인스턴스화"

        원하는 매개변수로 모델 인스턴스를 생성합니다. 예를 들어:

        ```python
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            model="...",
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            # api_key="...",
            # base_url="...",
            # organization="...",
            # other params...
        )
        ```

        사용 가능한 모든 매개변수는 아래를 참조하세요.

        !!! tip "보존되는 매개변수"
            명시적으로 지원되지 않는 매개변수는 모델이 호출될 때마다
            [`openai.OpenAI.chat.completions.create(...)`](https://platform.openai.com/docs/api-reference/chat/create)에
            직접 전달됩니다. 예를 들어:

            ```python
            from langchain_openai import ChatOpenAI
            import openai

            ChatOpenAI(..., frequency_penalty=0.2).invoke(...)

            # 다음의 기본 API 호출 결과:

            openai.OpenAI(..).chat.completions.create(..., frequency_penalty=0.2)

            # 이는 다음과도 동일합니다:

            ChatOpenAI(...).invoke(..., frequency_penalty=0.2)
            ```

    ??? info "호출"

        모델로부터 응답을 생성합니다:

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

        `AIMessage` 응답이 생성됩니다:

        ```python
        AIMessage(
            content="J'adore la programmation.",
            response_metadata={
                "token_usage": {
                    "completion_tokens": 5,
                    "prompt_tokens": 31,
                    "total_tokens": 36,
                },
                "model_name": "gpt-4o",
                "system_fingerprint": "fp_43dfabdef1",
                "finish_reason": "stop",
                "logprobs": None,
            },
            id="run-012cffe2-5d3d-424d-83b5-51c6d4a593d1-0",
            usage_metadata={"input_tokens": 31, "output_tokens": 5, "total_tokens": 36},
        )
        ```

    ??? info "스트림"

        모델로부터 응답을 스트리밍합니다:

        ```python
        for chunk in model.stream(messages):
            print(chunk.text, end="")
        ```

        부분 콘텐츠를 가진 `AIMessageChunk` 객체 시퀀스가 생성됩니다:

        ```python
        AIMessageChunk(content="", id="run-9e1517e3-12bf-48f2-bb1b-2e824f7cd7b0")
        AIMessageChunk(content="J", id="run-9e1517e3-12bf-48f2-bb1b-2e824f7cd7b0")
        AIMessageChunk(content="'adore", id="run-9e1517e3-12bf-48f2-bb1b-2e824f7cd7b0")
        AIMessageChunk(content=" la", id="run-9e1517e3-12bf-48f2-bb1b-2e824f7cd7b0")
        AIMessageChunk(
            content=" programmation", id="run-9e1517e3-12bf-48f2-bb1b-2e824f7cd7b0"
        )
        AIMessageChunk(content=".", id="run-9e1517e3-12bf-48f2-bb1b-2e824f7cd7b0")
        AIMessageChunk(
            content="",
            response_metadata={"finish_reason": "stop"},
            id="run-9e1517e3-12bf-48f2-bb1b-2e824f7cd7b0",
        )
        ```

        전체 메시지를 수집하려면 청크를 연결할 수 있습니다:

        ```python
        stream = model.stream(messages)
        full = next(stream)
        for chunk in stream:
            full += chunk
        ```

        ```python
        full = AIMessageChunk(
            content="J'adore la programmation.",
            response_metadata={"finish_reason": "stop"},
            id="run-bf917526-7f58-4683-84f7-36a6b671d140",
        )
        ```

    ??? info "비동기"

        `invoke`, `stream`, `batch`의 비동기 버전도 사용할 수 있습니다:

        ```python
        # Invoke
        await model.ainvoke(messages)

        # Stream
        async for chunk in (await model.astream(messages))

        # Batch
        await model.abatch([messages])
        ```

        `AIMessage` 응답이 생성됩니다:

        ```python
        AIMessage(
            content="J'adore la programmation.",
            response_metadata={
                "token_usage": {
                    "completion_tokens": 5,
                    "prompt_tokens": 31,
                    "total_tokens": 36,
                },
                "model_name": "gpt-4o",
                "system_fingerprint": "fp_43dfabdef1",
                "finish_reason": "stop",
                "logprobs": None,
            },
            id="run-012cffe2-5d3d-424d-83b5-51c6d4a593d1-0",
            usage_metadata={
                "input_tokens": 31,
                "output_tokens": 5,
                "total_tokens": 36,
            },
        )
        ```

        배치 호출의 경우 `list[AIMessage]`가 생성됩니다.

    ??? info "도구 호출"

        ```python
        from pydantic import BaseModel, Field


        class GetWeather(BaseModel):
            '''Get the current weather in a given location'''

            location: str = Field(
                ..., description="The city and state, e.g. San Francisco, CA"
            )


        class GetPopulation(BaseModel):
            '''Get the current population in a given location'''

            location: str = Field(
                ..., description="The city and state, e.g. San Francisco, CA"
            )


        model_with_tools = model.bind_tools(
            [GetWeather, GetPopulation]
            # strict = True  # 도구 인자 스키마가 준수되도록 강제합니다
        )
        ai_msg = model_with_tools.invoke(
            "Which city is hotter today and which is bigger: LA or NY?"
        )
        ai_msg.tool_calls
        ```

        ```python
        [
            {
                "name": "GetWeather",
                "args": {"location": "Los Angeles, CA"},
                "id": "call_6XswGD5Pqk8Tt5atYr7tfenU",
            },
            {
                "name": "GetWeather",
                "args": {"location": "New York, NY"},
                "id": "call_ZVL15vA8Y7kXqOy3dtmQgeCi",
            },
            {
                "name": "GetPopulation",
                "args": {"location": "Los Angeles, CA"},
                "id": "call_49CFW8zqC9W7mh7hbMLSIrXw",
            },
            {
                "name": "GetPopulation",
                "args": {"location": "New York, NY"},
                "id": "call_6ghfKxV264jEfe1mRIkS3PE7",
            },
        ]
        ```

        !!! note "병렬 도구 호출"
            [`openai >= 1.32`](https://pypi.org/project/openai/)는 기본값이 `True`인
            `parallel_tool_calls` 매개변수를 지원합니다. 이 매개변수를 `False`로 설정하여
            병렬 도구 호출을 비활성화할 수 있습니다:

            ```python
            ai_msg = model_with_tools.invoke(
                "What is the weather in LA and NY?", parallel_tool_calls=False
            )
            ai_msg.tool_calls
            ```

            ```python
            [
                {
                    "name": "GetWeather",
                    "args": {"location": "Los Angeles, CA"},
                    "id": "call_4OoY0ZR99iEvC7fevsH8Uhtz",
                }
            ]
            ```

        다른 런타임 매개변수와 마찬가지로 `parallel_tool_calls`는
        `model.bind(parallel_tool_calls=False)`를 사용하여 모델에 바인딩하거나
        `model_kwargs`를 설정하여 인스턴스화 중에 설정할 수 있습니다.

        자세한 내용은 `bind_tools`를 참조하세요.

    ??? info "내장(서버 측) 도구"

        OpenAI Responses API에서 지원하는
        [내장 도구](https://platform.openai.com/docs/guides/tools?api-mode=responses)에
        액세스할 수 있습니다. 자세한 내용은
        [LangChain 문서](https://docs.langchain.com/oss/python/integrations/chat/openai#responses-api)를
        참조하세요.

        ```python
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model="...", output_version="responses/v1")

        tool = {"type": "web_search"}
        model_with_tools = model.bind_tools([tool])

        response = model_with_tools.invoke("What was a positive news story from today?")
        response.content
        ```

        ```python
        [
            {
                "type": "text",
                "text": "Today, a heartwarming story emerged from ...",
                "annotations": [
                    {
                        "end_index": 778,
                        "start_index": 682,
                        "title": "Title of story",
                        "type": "url_citation",
                        "url": "<url of story>",
                    }
                ],
            }
        ]
        ```

        !!! version-added "버전 0.3.9에서 추가됨"

        !!! version-added "버전 0.3.26에서 추가됨: `AIMessage` 형식 업데이트"
            [`langchain-openai >= 0.3.26`](https://pypi.org/project/langchain-openai/#history)은
            사용자가 Responses API를 사용할 때 업데이트된 `AIMessage` 형식을 선택할 수
            있도록 합니다. `ChatOpenAI(..., output_version="responses/v1")`로 설정하면
            추론 요약, 내장 도구 호출 및 기타 응답 항목의 출력을 `additional_kwargs`가 아닌
            메시지의 `content` 필드로 형식화합니다. 새 애플리케이션에는 이 형식을 권장합니다.

    ??? info "대화 상태 관리"

        OpenAI의 Responses API는 [대화 상태](https://platform.openai.com/docs/guides/conversation-state?api-mode=responses)
        관리를 지원합니다. 이전 메시지의 응답 ID를 전달하면 대화 스레드가 계속됩니다.

        ```python
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            model="...",
            use_responses_api=True,
            output_version="responses/v1",
        )
        response = model.invoke("Hi, I'm Bob.")
        response.text
        ```

        ```txt
        "Hi Bob! How can I assist you today?"
        ```

        ```python
        second_response = model.invoke(
            "What is my name?",
            previous_response_id=response.response_metadata["id"],
        )
        second_response.text
        ```

        ```txt
        "Your name is Bob. How can I help you today, Bob?"
        ```

        !!! version-added "버전 0.3.9에서 추가됨"

        !!! version-added "버전 0.3.26에서 추가됨"
            `use_previous_response_id`를 사용하여 `ChatOpenAI`를 초기화할 수도 있습니다.
            그러면 가장 최근 응답까지의 입력 메시지가 요청 페이로드에서 제거되고,
            가장 최근 응답의 ID를 사용하여 `previous_response_id`가 설정됩니다.

            ```python
            model = ChatOpenAI(model="...", use_previous_response_id=True)
            ```

    ??? info "추론 출력"

        OpenAI의 Responses API는 내부 추론 프로세스의 요약을 노출하는
        [추론 모델](https://platform.openai.com/docs/guides/reasoning?api-mode=responses)을
        지원합니다.

        ```python
        from langchain_openai import ChatOpenAI

        reasoning = {
            "effort": "medium",  # 'low', 'medium', or 'high'
            "summary": "auto",  # 'detailed', 'auto', or None
        }

        model = ChatOpenAI(
            model="...", reasoning=reasoning, output_version="responses/v1"
        )
        response = model.invoke("What is 3^3?")

        # Response text
        print(f"Output: {response.text}")

        # Reasoning summaries
        for block in response.content:
            if block["type"] == "reasoning":
                for summary in block["summary"]:
                    print(summary["text"])
        ```

        ```txt
        Output: 3³ = 27
        Reasoning: The user wants to know...
        ```

        !!! version-added "버전 0.3.26에서 추가됨: `AIMessage` 형식 업데이트"
            [`langchain-openai >= 0.3.26`](https://pypi.org/project/langchain-openai/#history)은
            사용자가 Responses API를 사용할 때 업데이트된 `AIMessage` 형식을 선택할 수
            있도록 합니다. `ChatOpenAI(..., output_version="responses/v1")`로 설정하면
            추론 요약, 내장 도구 호출 및 기타 응답 항목의 출력을 `additional_kwargs`가 아닌
            메시지의 `content` 필드로 형식화합니다. 새 애플리케이션에는 이 형식을 권장합니다.

    ??? info "구조화된 출력"

        ```python
        from pydantic import BaseModel, Field


        class Joke(BaseModel):
            '''Joke to tell user.'''

            setup: str = Field(description="The setup of the joke")
            punchline: str = Field(description="The punchline to the joke")
            rating: int | None = Field(
                description="How funny the joke is, from 1 to 10"
            )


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

        자세한 내용은 `with_structured_output`을 참조하세요.

    ??? info "JSON 모드"

        ```python
        json_model = model.bind(response_format={"type": "json_object"})
        ai_msg = json_model.invoke(
            "Return a JSON object with key 'random_ints' and a value of 10 random ints in [0-99]"
        )
        ai_msg.content
        ```

        ```txt
        '\\n{\\n  "random_ints": [23, 87, 45, 12, 78, 34, 56, 90, 11, 67]\\n}'
        ```

    ??? info "이미지 입력"

        ```python
        import base64
        import httpx
        from langchain.messages import HumanMessage

        image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
        image_data = base64.b64encode(httpx.get(image_url).content).decode("utf-8")
        message = HumanMessage(
            content=[
                {"type": "text", "text": "describe the weather in this image"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                },
            ]
        )

        ai_msg = model.invoke([message])
        ai_msg.content
        ```

        ```txt
        "The weather in the image appears to be clear and pleasant. The sky is mostly blue with scattered, light clouds, suggesting a sunny day with minimal cloud cover. There is no indication of rain or strong winds, and the overall scene looks bright and calm. The lush green grass and clear visibility further indicate good weather conditions."
        ```

    ??? info "토큰 사용량"

        ```python
        ai_msg = model.invoke(messages)
        ai_msg.usage_metadata

        ```txt
        {"input_tokens": 28, "output_tokens": 5, "total_tokens": 33}
        ```

        스트리밍 시에는 `stream_usage` kwarg를 설정하세요:

        ```python
        stream = model.stream(messages, stream_usage=True)
        full = next(stream)
        for chunk in stream:
            full += chunk
        full.usage_metadata
        ```

        ```txt
        {"input_tokens": 28, "output_tokens": 5, "total_tokens": 33}
        ```

    ??? info "로그 확률"

        ```python
        logprobs_model = model.bind(logprobs=True)
        ai_msg = logprobs_model.invoke(messages)
        ai_msg.response_metadata["logprobs"]
        ```

        ```txt
        {
            "content": [
                {
                    "token": "J",
                    "bytes": [74],
                    "logprob": -4.9617593e-06,
                    "top_logprobs": [],
                },
                {
                    "token": "'adore",
                    "bytes": [39, 97, 100, 111, 114, 101],
                    "logprob": -0.25202933,
                    "top_logprobs": [],
                },
                {
                    "token": " la",
                    "bytes": [32, 108, 97],
                    "logprob": -0.20141791,
                    "top_logprobs": [],
                },
                {
                    "token": " programmation",
                    "bytes": [
                        32,
                        112,
                        114,
                        111,
                        103,
                        114,
                        97,
                        109,
                        109,
                        97,
                        116,
                        105,
                        111,
                        110,
                    ],
                    "logprob": -1.9361265e-07,
                    "top_logprobs": [],
                },
                {
                    "token": ".",
                    "bytes": [46],
                    "logprob": -1.2233183e-05,
                    "top_logprobs": [],
                },
            ]
        }
        ```

    ??? info "응답 메타데이터"

        ```python
        ai_msg = model.invoke(messages)
        ai_msg.response_metadata
        ```

        ```txt
        {
            "token_usage": {
                "completion_tokens": 5,
                "prompt_tokens": 28,
                "total_tokens": 33,
            },
            "model_name": "gpt-4o",
            "system_fingerprint": "fp_319be4768e",
            "finish_reason": "stop",
            "logprobs": None,
        }
        ```

    ??? info "Flex 처리"

        OpenAI는 다양한 [서비스 티어](https://platform.openai.com/docs/guides/flex-processing?api-mode=responses)를
        제공합니다. "flex" 티어는 요청에 대해 더 저렴한 가격을 제공하지만, 응답이 더 오래 걸릴 수 있고
        리소스가 항상 사용 가능하지 않을 수 있다는 단점이 있습니다.
        이 접근 방식은 모델 테스트, 데이터 향상 또는 비동기적으로 실행할 수 있는 작업을 포함한
        중요하지 않은 작업에 가장 적합합니다.

        사용하려면 `service_tier="flex"`로 모델을 초기화하세요:

        ```python
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model="...", service_tier="flex")
        ```

        이것은 일부 모델에만 사용할 수 있는 베타 기능입니다.
        자세한 내용은 OpenAI [flex 처리 문서](https://platform.openai.com/docs/guides/flex-processing?api-mode=responses)를
        참조하세요.

    ??? info "OpenAI 호환 API"

        `ChatOpenAI`는 [LM Studio](https://lmstudio.ai/), [vLLM](https://github.com/vllm-project/vllm),
        [Ollama](https://ollama.com/) 등과 같은 OpenAI 호환 API와 함께 사용할 수 있습니다.

        이러한 제공자에 특정한 커스텀 매개변수를 사용하려면 `extra_body` 매개변수를 사용하세요.

        ```python title="LM Studio example with TTL (auto-eviction)"
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            base_url="http://localhost:1234/v1",
            api_key="lm-studio",  # Can be any string
            model="mlx-community/QwQ-32B-4bit",
            temperature=0,
            extra_body={"ttl": 300},  # Auto-evict model after 5 minutes of inactivity
        )
        ```

        ```python title="vLLM example with custom parameters"
        model = ChatOpenAI(
            base_url="http://localhost:8000/v1",
            api_key="EMPTY",
            model="meta-llama/Llama-2-7b-chat-hf",
            extra_body={"use_beam_search": True, "best_of": 4},
        )
        ```

    ??? info "`model_kwargs` vs `extra_body`"

        다양한 유형의 API 인자에 올바른 매개변수를 사용하세요:

        **`model_kwargs` 사용:**

        - 클래스 매개변수로 명시적으로 정의되지 않은 표준 OpenAI API 매개변수
        - 최상위 요청 페이로드로 평탄화되어야 하는 매개변수
        - 예: `max_completion_tokens`, `stream_options`, `modalities`, `audio`

        ```python
        # 표준 OpenAI 매개변수
        model = ChatOpenAI(
            model="...",
            model_kwargs={
                "stream_options": {"include_usage": True},
                "max_completion_tokens": 300,
                "modalities": ["text", "audio"],
                "audio": {"voice": "alloy", "format": "wav"},
            },
        )
        ```

        **`extra_body` 사용:**

        - OpenAI 호환 제공자(vLLM, LM Studio 등)에 특정한 커스텀 매개변수
        - 요청에서 `extra_body` 아래에 중첩되어야 하는 매개변수
        - 모든 비표준 OpenAI API 매개변수

        ```python
        # 커스텀 제공자 매개변수
        model = ChatOpenAI(
            base_url="http://localhost:8000/v1",
            model="custom-model",
            extra_body={
                "use_beam_search": True,  # vLLM 매개변수
                "best_of": 4,  # vLLM 매개변수
                "ttl": 300,  # LM Studio 매개변수
            },
        )
        ```

        **주요 차이점:**

        - `model_kwargs`: 매개변수가 **최상위 레벨로 병합됨** (요청 페이로드)
        - `extra_body`: 매개변수가 요청의 `extra_body` 키 **아래에 중첩됨**

        !!! warning
            커스텀 매개변수에는 `model_kwargs`가 **아닌** `extra_body`를 항상 사용하세요.
            비OpenAI 매개변수에 `model_kwargs`를 사용하면 API 오류가 발생합니다.

    ??? info "프롬프트 캐싱 최적화"

        반복적인 프롬프트가 있는 대량 애플리케이션의 경우, 호출마다 `prompt_cache_key`를
        사용하여 캐시 적중률을 향상시키고 비용을 절감하세요:

        ```python
        model = ChatOpenAI(model="...")

        response = model.invoke(
            messages,
            prompt_cache_key="example-key-a",  # Routes to same machine for cache hits
        )

        customer_response = model.invoke(messages, prompt_cache_key="example-key-b")
        support_response = model.invoke(messages, prompt_cache_key="example-key-c")

        # 컨텍스트 기반 동적 캐시 키
        cache_key = f"example-key-{dynamic_suffix}"
        response = model.invoke(messages, prompt_cache_key=cache_key)
        ```

        캐시 키는 동일한 프롬프트 접두사를 가진 요청이 기존 캐시가 있는 머신으로
        라우팅되도록 보장하여 캐시된 토큰에 대한 비용 절감 및 지연 시간 개선을 제공합니다.
    """  # noqa: E501

    max_tokens: int | None = Field(default=None, alias="max_completion_tokens")
    """생성할 최대 토큰 수입니다."""

    @property
    def lc_secrets(self) -> dict[str, str]:
        """비밀 환경 변수의 매핑입니다."""
        return {"openai_api_key": "OPENAI_API_KEY"}

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다."""
        return ["langchain", "chat_models", "openai"]

    @property
    def lc_attributes(self) -> dict[str, Any]:
        """LangChain 객체의 속성을 가져옵니다."""
        attributes: dict[str, Any] = {}

        if self.openai_organization:
            attributes["openai_organization"] = self.openai_organization

        if self.openai_api_base:
            attributes["openai_api_base"] = self.openai_api_base

        if self.openai_proxy:
            attributes["openai_proxy"] = self.openai_proxy

        return attributes

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 모델을 LangChain으로 직렬화할 수 있는지 반환합니다."""
        return True

    @property
    def _default_params(self) -> dict[str, Any]:
        """OpenAI API 호출을 위한 기본 매개변수를 가져옵니다."""
        params = super()._default_params
        if "max_tokens" in params:
            params["max_completion_tokens"] = params.pop("max_tokens")

        return params

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        # max_tokens는 2024년 9월 릴리스에서 max_completion_tokens로 대체되어 더 이상 사용되지 않습니다
        if "max_tokens" in payload:
            payload["max_completion_tokens"] = payload.pop("max_tokens")

        # o 시리즈 모델의 경우 시스템 메시지 역할을 "developer"로 변경합니다
        if self.model_name and re.match(r"^o\d", self.model_name):
            for message in payload.get("messages", []):
                if message["role"] == "system":
                    message["role"] = "developer"
        return payload

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        """Chat Completions 또는 Responses API로 라우팅합니다."""
        if self._use_responses_api({**kwargs, **self.model_kwargs}):
            return super()._stream_responses(*args, **kwargs)
        return super()._stream(*args, **kwargs)

    async def _astream(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Chat Completions 또는 Responses API로 라우팅합니다."""
        if self._use_responses_api({**kwargs, **self.model_kwargs}):
            async for chunk in super()._astream_responses(*args, **kwargs):
                yield chunk
        else:
            async for chunk in super()._astream(*args, **kwargs):
                yield chunk

    def with_structured_output(
        self,
        schema: _DictOrPydanticClass | None = None,
        *,
        method: Literal["function_calling", "json_mode", "json_schema"] = "json_schema",
        include_raw: bool = False,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, _DictOrPydantic]:
        r"""주어진 스키마와 일치하도록 형식화된 출력을 반환하는 모델 래퍼입니다.

        Args:
            schema: 출력 스키마입니다. 다음과 같이 전달할 수 있습니다:

                - OpenAI function/tool 스키마,
                - JSON Schema,
                - `TypedDict` 클래스,
                - 또는 Pydantic 클래스.

                `schema`가 Pydantic 클래스인 경우 모델 출력은 해당 클래스의
                Pydantic 인스턴스가 되며, 모델에서 생성된 필드는 Pydantic 클래스에
                의해 검증됩니다. 그렇지 않으면 모델 출력은 dict가 되며 검증되지 않습니다.

                Pydantic 또는 `TypedDict` 클래스를 지정할 때 스키마 필드의 타입 및
                설명을 올바르게 지정하는 방법에 대한 자세한 내용은
                `langchain_core.utils.function_calling.convert_to_openai_tool`을 참조하세요.

            method: 모델 생성을 조정하는 방법으로, 다음 중 하나입니다:

                - `'json_schema'`:
                    OpenAI의 [Structured Output API](https://platform.openai.com/docs/guides/structured-outputs)를
                    사용합니다. 지원되는 모델 목록은 문서를 참조하세요.
                - `'function_calling'`:
                    OpenAI의 [tool-calling API](https://platform.openai.com/docs/guides/function-calling)를
                    사용합니다 (이전에는 function calling이라고 불렸습니다).
                - `'json_mode'`:
                    OpenAI의 [JSON mode](https://platform.openai.com/docs/guides/structured-outputs/json-mode)를
                    사용합니다. JSON 모드를 사용하는 경우 원하는 스키마로 출력을 형식화하는
                    지침을 모델 호출에 포함해야 합니다.

                [메서드 간의 차이점](https://platform.openai.com/docs/guides/structured-outputs/function-calling-vs-response-format)에
                대해 자세히 알아보세요.

            include_raw:
                `False`인 경우 파싱된 구조화된 출력만 반환됩니다. 모델 출력 파싱 중
                오류가 발생하면 발생합니다. `True`인 경우 원시 모델 응답(`BaseMessage`)과
                파싱된 모델 응답이 모두 반환됩니다. 출력 파싱 중 오류가 발생하면
                캐치되어 반환됩니다.

                최종 출력은 항상 `'raw'`, `'parsed'`, `'parsing_error'` 키가 있는 `dict`입니다.
            strict:

                - `True`:
                    모델 출력이 스키마와 정확히 일치하도록 보장됩니다.
                    입력 스키마도 [지원되는 스키마](https://platform.openai.com/docs/guides/structured-outputs/supported-schemas?api-mode=responses#supported-schemas)에
                    따라 검증됩니다.
                - `False`:
                    입력 스키마가 검증되지 않고 모델 출력도 검증되지 않습니다.
                - `None`:
                    `strict` 인자가 모델에 전달되지 않습니다.

                스키마가 `TypedDict` 또는 JSON 스키마를 통해 지정된 경우 `strict`는
                기본적으로 활성화되지 않습니다. 활성화하려면 `strict=True`를 전달하세요.

                !!! note
                    `strict`는 `method`가 `'json_schema'` 또는 `'function_calling'`인 경우에만 null이 아닐 수 있습니다.
            tools:
                채팅 모델에 바인딩할 도구 유사 객체 목록입니다. 다음이 필요합니다:

                - `method`가 `'json_schema'`입니다 (기본값).
                - `strict=True`
                - `include_raw=True`

                모델이 도구를 호출하기로 선택하면 `'raw'`의 결과 `AIMessage`에
                도구 호출이 포함됩니다.

                ??? example

                    ```python
                    from langchain.chat_models import init_chat_model
                    from pydantic import BaseModel


                    class ResponseSchema(BaseModel):
                        response: str


                    def get_weather(location: str) -> str:
                        \"\"\"Get weather at a location.\"\"\"
                        pass

                    model = init_chat_model("openai:gpt-4o-mini")

                    structured_model = model.with_structured_output(
                        ResponseSchema,
                        tools=[get_weather],
                        strict=True,
                        include_raw=True,
                    )

                    structured_model.invoke("What's the weather in Boston?")
                    ```

                    ```python
                    {
                        "raw": AIMessage(content="", tool_calls=[...], ...),
                        "parsing_error": None,
                        "parsed": None,
                    }
                    ```

            kwargs: 모델에 전달되는 추가 키워드 인자입니다.

        Returns:
            `langchain_core.language_models.chat.BaseChatModel`과 동일한 입력을 받는
                `Runnable`입니다. `include_raw`가 `False`이고 `schema`가 Pydantic 클래스인 경우,
                `Runnable`은 `schema`의 인스턴스(즉, Pydantic 객체)를 출력합니다.
                그렇지 않고 `include_raw`가 `False`인 경우 `Runnable`은 `dict`를 출력합니다.

                `include_raw`가 `True`인 경우, `Runnable`은 다음 키가 있는 `dict`를 출력합니다:

                - `'raw'`: `BaseMessage`
                - `'parsed'`: 파싱 오류가 있는 경우 `None`, 그렇지 않으면 위에서 설명한 대로
                    `schema`에 따라 타입이 결정됩니다.
                - `'parsing_error'`: `BaseException | None`

        !!! warning "0.3.0에서 동작 변경됨"
            `method` 기본값이 `"function_calling"`에서 `"json_schema"`로 변경되었습니다.

        !!! warning "0.3.12에서 동작 변경됨"
            `tools` 지원이 추가되었습니다.

        !!! warning "0.3.21에서 동작 변경됨"
            `kwargs`를 모델에 전달합니다.

        ??? note "예시: `schema=Pydantic` 클래스, `method='json_schema'`, `include_raw=False`, `strict=True`"

            참고로, OpenAI는 `strict = True`인 경우 제공할 수 있는 스키마 유형에 대해
            여러 제한 사항이 있습니다. Pydantic을 사용할 때, 우리 모델은 Field 메타데이터
            (예: min/max 제약 조건)를 지정할 수 없으며 필드는 기본값을 가질 수 없습니다.

            [모든 제약 조건](https://platform.openai.com/docs/guides/structured-outputs/supported-schemas)을
            참조하세요.

            ```python
            from langchain_openai import ChatOpenAI
            from pydantic import BaseModel, Field


            class AnswerWithJustification(BaseModel):
                '''An answer to the user question along with justification for the answer.'''

                answer: str
                justification: str | None = Field(
                    default=..., description="A justification for the answer."
                )


            model = ChatOpenAI(model="...", temperature=0)
            structured_model = model.with_structured_output(AnswerWithJustification)

            structured_model.invoke(
                "What weighs more a pound of bricks or a pound of feathers"
            )
            ```

            ```python
            AnswerWithJustification(
                answer="They weigh the same",
                justification="Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ.",
            )
            ```

        ??? note "예시: `schema=Pydantic` 클래스, `method='function_calling'`, `include_raw=False`, `strict=False`"

            ```python
            from langchain_openai import ChatOpenAI
            from pydantic import BaseModel, Field


            class AnswerWithJustification(BaseModel):
                '''An answer to the user question along with justification for the answer.'''

                answer: str
                justification: str | None = Field(
                    default=..., description="A justification for the answer."
                )


            model = ChatOpenAI(model="...", temperature=0)
            structured_model = model.with_structured_output(
                AnswerWithJustification, method="function_calling"
            )

            structured_model.invoke(
                "What weighs more a pound of bricks or a pound of feathers"
            )
            ```

            ```python
            AnswerWithJustification(
                answer="They weigh the same",
                justification="Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ.",
            )
            ```

        ??? note "예시: `schema=Pydantic` 클래스, `method='json_schema'`, `include_raw=True`"

            ```python
            from langchain_openai import ChatOpenAI
            from pydantic import BaseModel


            class AnswerWithJustification(BaseModel):
                '''An answer to the user question along with justification for the answer.'''

                answer: str
                justification: str


            model = ChatOpenAI(model="...", temperature=0)
            structured_model = model.with_structured_output(
                AnswerWithJustification, include_raw=True
            )

            structured_model.invoke(
                "What weighs more a pound of bricks or a pound of feathers"
            )
            ```

            ```python
            {
                "raw": AIMessage(
                    content="",
                    additional_kwargs={
                        "tool_calls": [
                            {
                                "id": "call_Ao02pnFYXD6GN1yzc0uXPsvF",
                                "function": {
                                    "arguments": '{"answer":"They weigh the same.","justification":"Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ."}',
                                    "name": "AnswerWithJustification",
                                },
                                "type": "function",
                            }
                        ]
                    },
                ),
                "parsed": AnswerWithJustification(
                    answer="They weigh the same.",
                    justification="Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ.",
                ),
                "parsing_error": None,
            }
            ```

        ??? note "예시: `schema=TypedDict` 클래스, `method='json_schema'`, `include_raw=False`, `strict=False`"

            ```python
            from typing_extensions import Annotated, TypedDict

            from langchain_openai import ChatOpenAI


            class AnswerWithJustification(TypedDict):
                '''An answer to the user question along with justification for the answer.'''

                answer: str
                justification: Annotated[
                    str | None, None, "A justification for the answer."
                ]


            model = ChatOpenAI(model="...", temperature=0)
            structured_model = model.with_structured_output(AnswerWithJustification)

            structured_model.invoke(
                "What weighs more a pound of bricks or a pound of feathers"
            )
            ```

            ```python
            {
                "answer": "They weigh the same",
                "justification": "Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume and density of the two substances differ.",
            }
            ```

        ??? note "예시: `schema=OpenAI` function 스키마, `method='json_schema'`, `include_raw=False`"

            ```python
            from langchain_openai import ChatOpenAI

            oai_schema = {
                "name": "AnswerWithJustification",
                "description": "An answer to the user question along with justification for the answer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string"},
                        "justification": {
                            "description": "A justification for the answer.",
                            "type": "string",
                        },
                    },
                    "required": ["answer"],
                },
            }

            model = ChatOpenAI(model="...", temperature=0)
            structured_model = model.with_structured_output(oai_schema)

            structured_model.invoke(
                "What weighs more a pound of bricks or a pound of feathers"
            )
            ```

            ```python
            {
                "answer": "They weigh the same",
                "justification": "Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume and density of the two substances differ.",
            }
            ```

        ??? note "예시: `schema=Pydantic` 클래스, `method='json_mode'`, `include_raw=True`"

            ```python
            from langchain_openai import ChatOpenAI
            from pydantic import BaseModel


            class AnswerWithJustification(BaseModel):
                answer: str
                justification: str


            model = ChatOpenAI(model="...", temperature=0)
            structured_model = model.with_structured_output(
                AnswerWithJustification, method="json_mode", include_raw=True
            )

            structured_model.invoke(
                "Answer the following question. "
                "Make sure to return a JSON blob with keys 'answer' and 'justification'.\\n\\n"
                "What's heavier a pound of bricks or a pound of feathers?"
            )
            ```

            ```python
            {
                "raw": AIMessage(
                    content='{\\n    "answer": "They are both the same weight.",\\n    "justification": "Both a pound of bricks and a pound of feathers weigh one pound. The difference lies in the volume and density of the materials, not the weight." \\n}'
                ),
                "parsed": AnswerWithJustification(
                    answer="They are both the same weight.",
                    justification="Both a pound of bricks and a pound of feathers weigh one pound. The difference lies in the volume and density of the materials, not the weight.",
                ),
                "parsing_error": None,
            }
            ```

        ??? note "예시: `schema=None`, `method='json_mode'`, `include_raw=True`"

            ```python
            structured_model = model.with_structured_output(
                method="json_mode", include_raw=True
            )

            structured_model.invoke(
                "Answer the following question. "
                "Make sure to return a JSON blob with keys 'answer' and 'justification'.\\n\\n"
                "What's heavier a pound of bricks or a pound of feathers?"
            )
            ```

            ```python
            {
                "raw": AIMessage(
                    content='{\\n    "answer": "They are both the same weight.",\\n    "justification": "Both a pound of bricks and a pound of feathers weigh one pound. The difference lies in the volume and density of the materials, not the weight." \\n}'
                ),
                "parsed": {
                    "answer": "They are both the same weight.",
                    "justification": "Both a pound of bricks and a pound of feathers weigh one pound. The difference lies in the volume and density of the materials, not the weight.",
                },
                "parsing_error": None,
            }
            ```

        """  # noqa: E501
        return super().with_structured_output(
            schema, method=method, include_raw=include_raw, strict=strict, **kwargs
        )


def _is_pydantic_class(obj: Any) -> bool:
    return isinstance(obj, type) and is_basemodel_subclass(obj)


def _lc_tool_call_to_openai_tool_call(tool_call: ToolCall) -> dict:
    return {
        "type": "function",
        "id": tool_call["id"],
        "function": {
            "name": tool_call["name"],
            "arguments": json.dumps(tool_call["args"], ensure_ascii=False),
        },
    }


def _lc_invalid_tool_call_to_openai_tool_call(
    invalid_tool_call: InvalidToolCall,
) -> dict:
    return {
        "type": "function",
        "id": invalid_tool_call["id"],
        "function": {
            "name": invalid_tool_call["name"],
            "arguments": invalid_tool_call["args"],
        },
    }


def _url_to_size(image_source: str) -> tuple[int, int] | None:
    try:
        from PIL import Image  # type: ignore[import]
    except ImportError:
        logger.info(
            "이미지 토큰을 계산할 수 없습니다. 이미지 토큰을 계산하려면 "
            "`pip install -U pillow httpx`를 설치하세요."
        )
        return None
    if _is_url(image_source):
        try:
            import httpx
        except ImportError:
            logger.info(
                "이미지 토큰을 계산할 수 없습니다. 이미지 토큰을 계산하려면 "
                "`pip install -U httpx`를 설치하세요."
            )
            return None
        response = httpx.get(image_source)
        response.raise_for_status()
        width, height = Image.open(BytesIO(response.content)).size
        return width, height
    if _is_b64(image_source):
        _, encoded = image_source.split(",", 1)
        data = base64.b64decode(encoded)
        width, height = Image.open(BytesIO(data)).size
        return width, height
    return None


def _count_image_tokens(width: int, height: int) -> int:
    # 참고: https://platform.openai.com/docs/guides/vision/calculating-costs
    width, height = _resize(width, height)
    h = ceil(height / 512)
    w = ceil(width / 512)
    return (170 * h * w) + 85


def _is_url(s: str) -> bool:
    try:
        result = urlparse(s)
        return all([result.scheme, result.netloc])
    except Exception as e:
        logger.debug("Unable to parse URL: %s", e)
        return False


def _is_b64(s: str) -> bool:
    return s.startswith("data:image")


def _resize(width: int, height: int) -> tuple[int, int]:
    # 더 긴 쪽은 2048 이하여야 합니다
    if width > 2048 or height > 2048:
        if width > height:
            height = (height * 2048) // width
            width = 2048
        else:
            width = (width * 2048) // height
            height = 2048
    # 더 짧은 쪽은 768 이하여야 합니다
    if width > 768 and height > 768:
        if width > height:
            width = (width * 768) // height
            height = 768
        else:
            height = (width * 768) // height
            width = 768
    return width, height


def _convert_to_openai_response_format(
    schema: dict[str, Any] | type, *, strict: bool | None = None
) -> dict | TypeBaseModel:
    if isinstance(schema, type) and is_basemodel_subclass(schema):
        return schema

    if (
        isinstance(schema, dict)
        and "json_schema" in schema
        and schema.get("type") == "json_schema"
    ):
        response_format = schema
    elif isinstance(schema, dict) and "name" in schema and "schema" in schema:
        response_format = {"type": "json_schema", "json_schema": schema}
    else:
        if strict is None:
            if isinstance(schema, dict) and isinstance(schema.get("strict"), bool):
                strict = schema["strict"]
            else:
                strict = False
        function = convert_to_openai_function(schema, strict=strict)
        function["schema"] = function.pop("parameters")
        response_format = {"type": "json_schema", "json_schema": function}

    if (
        strict is not None
        and strict is not response_format["json_schema"].get("strict")
        and isinstance(schema, dict)
    ):
        msg = (
            f"출력 스키마에 이미 'strict' 값이 "
            f"{schema['json_schema']['strict']}로 설정되어 있지만 'strict'가 "
            f"with_structured_output에 {strict}로 전달되었습니다. "
            f"'strict'가 한 곳에만 지정되어 있는지 확인하세요."
        )
        raise ValueError(msg)
    return response_format


def _oai_structured_outputs_parser(
    ai_msg: AIMessage, schema: type[_BM]
) -> PydanticBaseModel | None:
    if parsed := ai_msg.additional_kwargs.get("parsed"):
        if isinstance(parsed, dict):
            return schema(**parsed)
        return parsed
    if ai_msg.additional_kwargs.get("refusal"):
        raise OpenAIRefusalError(ai_msg.additional_kwargs["refusal"])
    if any(
        isinstance(block, dict)
        and block.get("type") == "non_standard"
        and "refusal" in block["value"]
        for block in ai_msg.content
    ):
        refusal = next(
            block["value"]["refusal"]
            for block in ai_msg.content
            if isinstance(block, dict)
            and block["type"] == "non_standard"
            and "refusal" in block["value"]
        )
        raise OpenAIRefusalError(refusal)
    if ai_msg.tool_calls:
        return None
    msg = (
        "Structured Output 응답에 'parsed' 필드나 'refusal' "
        f"필드가 없습니다. 수신된 메시지:\n\n{ai_msg}"
    )
    raise ValueError(msg)


class OpenAIRefusalError(Exception):
    """OpenAI Structured Outputs API가 거부를 반환할 때 발생하는 오류입니다.

    사용자가 생성한 입력으로 OpenAI의 Structured Outputs API를 사용할 때
    모델이 안전상의 이유로 요청을 거부할 수 있습니다.

    [거부에 대한 자세한 내용](https://platform.openai.com/docs/guides/structured-outputs/refusals)을
    참조하세요.
    """


def _create_usage_metadata(
    oai_token_usage: dict, service_tier: str | None = None
) -> UsageMetadata:
    input_tokens = oai_token_usage.get("prompt_tokens") or 0
    output_tokens = oai_token_usage.get("completion_tokens") or 0
    total_tokens = oai_token_usage.get("total_tokens") or input_tokens + output_tokens
    if service_tier not in {"priority", "flex"}:
        service_tier = None
    service_tier_prefix = f"{service_tier}_" if service_tier else ""
    input_token_details: dict = {
        "audio": (oai_token_usage.get("prompt_tokens_details") or {}).get(
            "audio_tokens"
        ),
        f"{service_tier_prefix}cache_read": (
            oai_token_usage.get("prompt_tokens_details") or {}
        ).get("cached_tokens"),
    }
    output_token_details: dict = {
        "audio": (oai_token_usage.get("completion_tokens_details") or {}).get(
            "audio_tokens"
        ),
        f"{service_tier_prefix}reasoning": (
            oai_token_usage.get("completion_tokens_details") or {}
        ).get("reasoning_tokens"),
    }
    if service_tier is not None:
        # Avoid counting cache and reasoning tokens towards the service tier token
        # counts, since service tier tokens are already priced differently
        input_token_details[service_tier] = input_tokens - input_token_details.get(
            f"{service_tier_prefix}cache_read", 0
        )
        output_token_details[service_tier] = output_tokens - output_token_details.get(
            f"{service_tier_prefix}reasoning", 0
        )
    return UsageMetadata(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        input_token_details=InputTokenDetails(
            **{k: v for k, v in input_token_details.items() if v is not None}
        ),
        output_token_details=OutputTokenDetails(
            **{k: v for k, v in output_token_details.items() if v is not None}
        ),
    )


def _create_usage_metadata_responses(
    oai_token_usage: dict, service_tier: str | None = None
) -> UsageMetadata:
    input_tokens = oai_token_usage.get("input_tokens", 0)
    output_tokens = oai_token_usage.get("output_tokens", 0)
    total_tokens = oai_token_usage.get("total_tokens", input_tokens + output_tokens)
    if service_tier not in {"priority", "flex"}:
        service_tier = None
    service_tier_prefix = f"{service_tier}_" if service_tier else ""
    output_token_details: dict = {
        f"{service_tier_prefix}reasoning": (
            oai_token_usage.get("output_tokens_details") or {}
        ).get("reasoning_tokens")
    }
    input_token_details: dict = {
        f"{service_tier_prefix}cache_read": (
            oai_token_usage.get("input_tokens_details") or {}
        ).get("cached_tokens")
    }
    if service_tier is not None:
        # Avoid counting cache and reasoning tokens towards the service tier token
        # counts, since service tier tokens are already priced differently
        output_token_details[service_tier] = output_tokens - output_token_details.get(
            f"{service_tier_prefix}reasoning", 0
        )
        input_token_details[service_tier] = input_tokens - input_token_details.get(
            f"{service_tier_prefix}cache_read", 0
        )
    return UsageMetadata(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        input_token_details=InputTokenDetails(
            **{k: v for k, v in input_token_details.items() if v is not None}
        ),
        output_token_details=OutputTokenDetails(
            **{k: v for k, v in output_token_details.items() if v is not None}
        ),
    )


def _is_builtin_tool(tool: dict) -> bool:
    return "type" in tool and tool["type"] != "function"


def _use_responses_api(payload: dict) -> bool:
    uses_builtin_tools = "tools" in payload and any(
        _is_builtin_tool(tool) for tool in payload["tools"]
    )
    responses_only_args = {
        "include",
        "previous_response_id",
        "reasoning",
        "text",
        "truncation",
    }
    return bool(uses_builtin_tools or responses_only_args.intersection(payload))


def _get_last_messages(
    messages: Sequence[BaseMessage],
) -> tuple[Sequence[BaseMessage], str | None]:
    """'id'가 있는 마지막 `AIMessage` 이후 대화의 마지막 부분을 가져옵니다.

    반환:
    1. 비어 있지 않은 `response_metadata["id"]`를 가진 가장 최근의 `AIMessage` 이후의
        모든 메시지 (빈 목록일 수 있음),
    2. 그 `id`.

    가장 최근의 `AIMessage`에 `id`가 없는 경우 (또는 `AIMessage`가 전혀 없는 경우)
    전체 대화가 `None`과 함께 반환됩니다.
    """
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, AIMessage):
            response_id = msg.response_metadata.get("id")
            if response_id and response_id.startswith("resp_"):
                return messages[i + 1 :], response_id
            # 유효한 response_id가 있는 AIMessage를 계속 검색합니다

    return messages, None


def _construct_responses_api_payload(
    messages: Sequence[BaseMessage], payload: dict
) -> dict:
    # 레거시 매개변수 이름 변경
    for legacy_token_param in ["max_tokens", "max_completion_tokens"]:
        if legacy_token_param in payload:
            payload["max_output_tokens"] = payload.pop(legacy_token_param)
    if "reasoning_effort" in payload and "reasoning" not in payload:
        payload["reasoning"] = {"effort": payload.pop("reasoning_effort")}

    # responses API에서 지원하지 않는 모델의 temperature 매개변수 제거
    model = payload.get("model") or ""
    if model.startswith("gpt-5") and "chat" not in model:  # gpt-5-chat는 지원합니다
        payload.pop("temperature", None)

    payload["input"] = _construct_responses_api_input(messages)
    if tools := payload.pop("tools", None):
        new_tools: list = []
        for tool in tools:
            # 채팅 api: {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}, "strict": ...}}  # noqa: E501
            # responses api: {"type": "function", "name": "...", "description": "...", "parameters": {...}, "strict": ...}  # noqa: E501
            if tool["type"] == "function" and "function" in tool:
                new_tools.append({"type": "function", **tool["function"]})
            else:
                if tool["type"] == "image_generation":
                    # 부분 이미지 처리 (아직 지원되지 않음)
                    if "partial_images" in tool:
                        msg = (
                            "부분 이미지 생성은 LangChain ChatOpenAI 클라이언트를 통해 "
                            "아직 지원되지 않습니다. image_generation 도구에서 "
                            "'partial_images' 키를 제거하세요."
                        )
                        raise NotImplementedError(msg)
                    if payload.get("stream") and "partial_images" not in tool:
                        # OpenAI는 이 매개변수를 설정하도록 요구합니다. 스트리밍 중에는 무시합니다.
                        tool["partial_images"] = 1
                    else:
                        pass

                new_tools.append(tool)

        payload["tools"] = new_tools
    if tool_choice := payload.pop("tool_choice", None):
        # 채팅 api: {"type": "function", "function": {"name": "..."}}
        # responses api: {"type": "function", "name": "..."}
        if (
            isinstance(tool_choice, dict)
            and tool_choice["type"] == "function"
            and "function" in tool_choice
        ):
            payload["tool_choice"] = {"type": "function", **tool_choice["function"]}
        else:
            payload["tool_choice"] = tool_choice

    # 구조화된 출력
    if schema := payload.pop("response_format", None):
        # pydantic + 비스트리밍 케이스의 경우 responses.parse를 사용합니다.
        # 그렇지 않은 경우 responses.create를 사용합니다.
        strict = payload.pop("strict", None)
        if not payload.get("stream") and _is_pydantic_class(schema):
            payload["text_format"] = schema
        else:
            if _is_pydantic_class(schema):
                schema_dict = schema.model_json_schema()
                strict = True
            else:
                schema_dict = schema
            if schema_dict == {"type": "json_object"}:  # JSON 모드
                if "text" in payload and isinstance(payload["text"], dict):
                    payload["text"]["format"] = {"type": "json_object"}
                else:
                    payload["text"] = {"format": {"type": "json_object"}}
            elif (
                (
                    response_format := _convert_to_openai_response_format(
                        schema_dict, strict=strict
                    )
                )
                and (isinstance(response_format, dict))
                and (response_format["type"] == "json_schema")
            ):
                format_value = {"type": "json_schema", **response_format["json_schema"]}
                if "text" in payload and isinstance(payload["text"], dict):
                    payload["text"]["format"] = format_value
                else:
                    payload["text"] = {"format": format_value}
            else:
                pass

    verbosity = payload.pop("verbosity", None)
    if verbosity is not None:
        if "text" in payload and isinstance(payload["text"], dict):
            payload["text"]["verbosity"] = verbosity
        else:
            payload["text"] = {"verbosity": verbosity}

    return payload


def _format_annotation_to_lc(annotation: dict[str, Any]) -> dict[str, Any]:
    # langchain-core는 스트리밍 집계를 위해 `"index"` 키를 예약합니다.
    # 여기서 이름을 변경합니다.
    if annotation.get("type") == "file_citation" and "index" in annotation:
        new_annotation = annotation.copy()
        new_annotation["file_index"] = new_annotation.pop("index")
        return new_annotation
    return annotation


def _format_annotation_from_lc(annotation: dict[str, Any]) -> dict[str, Any]:
    if annotation.get("type") == "file_citation" and "file_index" in annotation:
        new_annotation = annotation.copy()
        new_annotation["index"] = new_annotation.pop("file_index")
        return new_annotation
    return annotation


def _convert_chat_completions_blocks_to_responses(
    block: dict[str, Any],
) -> dict[str, Any]:
    """채팅 완성 콘텐츠 블록을 Responses API 형식으로 변환합니다.

    텍스트, 이미지, 파일 블록만 처리합니다. 다른 블록은 그대로 통과합니다.
    """
    if block["type"] == "text":
        # 채팅 api: {"type": "text", "text": "..."}
        # responses api: {"type": "input_text", "text": "..."}
        return {"type": "input_text", "text": block["text"]}
    if block["type"] == "image_url":
        # 채팅 api: {"type": "image_url", "image_url": {"url": "...", "detail": "..."}}  # noqa: E501
        # responses api: {"type": "image_url", "image_url": "...", "detail": "...", "file_id": "..."}  # noqa: E501
        new_block = {
            "type": "input_image",
            "image_url": block["image_url"]["url"],
        }
        if block["image_url"].get("detail"):
            new_block["detail"] = block["image_url"]["detail"]
        return new_block
    if block["type"] == "file":
        return {"type": "input_file", **block["file"]}
    return block


def _ensure_valid_tool_message_content(tool_output: Any) -> str | list[dict]:
    if isinstance(tool_output, str):
        return tool_output
    if isinstance(tool_output, list) and all(
        isinstance(block, dict)
        and block.get("type")
        in (
            "input_text",
            "input_image",
            "input_file",
            "text",
            "image_url",
            "file",
        )
        for block in tool_output
    ):
        return [
            _convert_chat_completions_blocks_to_responses(block)
            for block in tool_output
        ]
    return _stringify(tool_output)


def _make_computer_call_output_from_message(
    message: ToolMessage,
) -> dict[str, Any] | None:
    computer_call_output: dict[str, Any] | None = None
    if isinstance(message.content, list):
        for block in message.content:
            if (
                message.additional_kwargs.get("type") == "computer_call_output"
                and isinstance(block, dict)
                and block.get("type") == "input_image"
            ):
                # 첫 번째 input_image 블록 사용
                computer_call_output = {
                    "call_id": message.tool_call_id,
                    "type": "computer_call_output",
                    "output": block,
                }
                break
            if (
                isinstance(block, dict)
                and block.get("type") == "non_standard"
                and block.get("value", {}).get("type") == "computer_call_output"
            ):
                computer_call_output = block["value"]
                break
    elif message.additional_kwargs.get("type") == "computer_call_output":
        # 문자열, image_url로 가정
        computer_call_output = {
            "call_id": message.tool_call_id,
            "type": "computer_call_output",
            "output": {"type": "input_image", "image_url": message.content},
        }
    if (
        computer_call_output is not None
        and "acknowledged_safety_checks" in message.additional_kwargs
    ):
        computer_call_output["acknowledged_safety_checks"] = message.additional_kwargs[
            "acknowledged_safety_checks"
        ]
    return computer_call_output


def _make_custom_tool_output_from_message(message: ToolMessage) -> dict | None:
    custom_tool_output = None
    for block in message.content:
        if isinstance(block, dict) and block.get("type") == "custom_tool_call_output":
            custom_tool_output = {
                "type": "custom_tool_call_output",
                "call_id": message.tool_call_id,
                "output": block.get("output") or "",
            }
            break
        if (
            isinstance(block, dict)
            and block.get("type") == "non_standard"
            and block.get("value", {}).get("type") == "custom_tool_call_output"
        ):
            custom_tool_output = block["value"]
            break

    return custom_tool_output


def _pop_index_and_sub_index(block: dict) -> dict:
    """스트리밍 시 `langchain-core`는 텍스트 블록을 집계하기 위해 `index`를 사용합니다.

    OpenAI API는 이 키를 지원하지 않으므로 제거해야 합니다.
    """
    new_block = {k: v for k, v in block.items() if k != "index"}
    if "summary" in new_block and isinstance(new_block["summary"], list):
        new_summary = []
        for sub_block in new_block["summary"]:
            new_sub_block = {k: v for k, v in sub_block.items() if k != "index"}
            new_summary.append(new_sub_block)
        new_block["summary"] = new_summary
    return new_block


def _construct_responses_api_input(messages: Sequence[BaseMessage]) -> list:
    """OpenAI Responses API를 위한 입력을 구성합니다."""
    input_ = []
    for lc_msg in messages:
        if isinstance(lc_msg, AIMessage):
            lc_msg = _convert_from_v03_ai_message(lc_msg)
            msg = _convert_message_to_dict(lc_msg, api="responses")
            if isinstance(msg.get("content"), list) and all(
                isinstance(block, dict) for block in msg["content"]
            ):
                tcs: list[types.ToolCall] = [
                    {
                        "type": "tool_call",
                        "name": tool_call["name"],
                        "args": tool_call["args"],
                        "id": tool_call.get("id"),
                    }
                    for tool_call in lc_msg.tool_calls
                ]
                msg["content"] = _convert_from_v1_to_responses(msg["content"], tcs)
        else:
            msg = _convert_message_to_dict(lc_msg, api="responses")
            # 비표준 콘텐츠 블록에서 콘텐츠 가져오기
            if isinstance(msg["content"], list):
                for i, block in enumerate(msg["content"]):
                    if isinstance(block, dict) and block.get("type") == "non_standard":
                        msg["content"][i] = block["value"]
        # "name" 매개변수는 지원되지 않습니다
        if "name" in msg:
            msg.pop("name")
        if msg["role"] == "tool":
            tool_output = msg["content"]
            computer_call_output = _make_computer_call_output_from_message(
                cast(ToolMessage, lc_msg)
            )
            custom_tool_output = _make_custom_tool_output_from_message(lc_msg)  # type: ignore[arg-type]
            if computer_call_output:
                input_.append(computer_call_output)
            elif custom_tool_output:
                input_.append(custom_tool_output)
            else:
                tool_output = _ensure_valid_tool_message_content(tool_output)
                function_call_output = {
                    "type": "function_call_output",
                    "output": tool_output,
                    "call_id": msg["tool_call_id"],
                }
                input_.append(function_call_output)
        elif msg["role"] == "assistant":
            if isinstance(msg.get("content"), list):
                for block in msg["content"]:
                    if isinstance(block, dict) and (block_type := block.get("type")):
                        # 단일 메시지의 콘텐츠 블록 집계
                        if block_type in ("text", "output_text", "refusal"):
                            msg_id = block.get("id")
                            if block_type in ("text", "output_text"):
                                new_block = {
                                    "type": "output_text",
                                    "text": block["text"],
                                    "annotations": [
                                        _format_annotation_from_lc(annotation)
                                        for annotation in block.get("annotations") or []
                                    ],
                                }
                            elif block_type == "refusal":
                                new_block = {
                                    "type": "refusal",
                                    "refusal": block["refusal"],
                                }
                            for item in input_:
                                if (item_id := item.get("id")) and item_id == msg_id:
                                    # 이 ID를 가진 기존 블록이 있으면 추가합니다
                                    if "content" not in item:
                                        item["content"] = []
                                    item["content"].append(new_block)
                                    break
                            else:
                                # 이 ID를 가진 블록이 없으면 새로 생성합니다
                                input_.append(
                                    {
                                        "type": "message",
                                        "content": [new_block],
                                        "role": "assistant",
                                        "id": msg_id,
                                    }
                                )
                        elif block_type in (
                            "reasoning",
                            "web_search_call",
                            "file_search_call",
                            "function_call",
                            "computer_call",
                            "custom_tool_call",
                            "code_interpreter_call",
                            "mcp_call",
                            "mcp_list_tools",
                            "mcp_approval_request",
                        ):
                            input_.append(_pop_index_and_sub_index(block))
                        elif block_type == "image_generation_call":
                            # 이전 이미지 생성 호출은 ID로 참조할 수 있습니다
                            input_.append(
                                {"type": "image_generation_call", "id": block["id"]}
                            )
                        else:
                            pass
            elif isinstance(msg.get("content"), str):
                input_.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": msg["content"],
                                "annotations": [],
                            }
                        ],
                    }
                )

            # 아직 없는 경우 도구 호출에서 함수 호출 추가
            if tool_calls := msg.pop("tool_calls", None):
                content_call_ids = {
                    block["call_id"]
                    for block in input_
                    if block.get("type") in ("function_call", "custom_tool_call")
                    and "call_id" in block
                }
                for tool_call in tool_calls:
                    if tool_call["id"] not in content_call_ids:
                        function_call = {
                            "type": "function_call",
                            "name": tool_call["function"]["name"],
                            "arguments": tool_call["function"]["arguments"],
                            "call_id": tool_call["id"],
                        }
                        input_.append(function_call)

        elif msg["role"] in ("user", "system", "developer"):
            if isinstance(msg["content"], list):
                new_blocks = []
                non_message_item_types = ("mcp_approval_response",)
                for block in msg["content"]:
                    if block["type"] in ("text", "image_url", "file"):
                        new_blocks.append(
                            _convert_chat_completions_blocks_to_responses(block)
                        )
                    elif block["type"] in ("input_text", "input_image", "input_file"):
                        new_blocks.append(block)
                    elif block["type"] in non_message_item_types:
                        input_.append(block)
                    else:
                        pass
                msg["content"] = new_blocks
                if msg["content"]:
                    input_.append(msg)
            else:
                input_.append(msg)
        else:
            input_.append(msg)

    return input_


def _get_output_text(response: Response) -> str:
    """안전한 출력 텍스트 추출.

    컨텍스트: OpenAI SDK가 `1.99.2`에서 `response.output_text`를 일시적으로 삭제했습니다.
    """
    if hasattr(response, "output_text"):
        return response.output_text
    texts = [
        content.text
        for output in response.output
        if output.type == "message"
        for content in output.content
        if content.type == "output_text"
    ]
    return "".join(texts)


def _construct_lc_result_from_responses_api(
    response: Response,
    schema: type[_BM] | None = None,
    metadata: dict | None = None,
    output_version: str | None = None,
) -> ChatResult:
    """OpenAI Response API 응답에서 `ChatResponse`를 구성합니다."""
    if response.error:
        raise ValueError(response.error)

    if output_version is None:
        # None의 센티넬 값은 output_version이 명시적으로 설정되었는지 알려줍니다.
        # `output_version="responses/v1"`을 명시적으로 설정하면 별도로 Responses API가 활성화됩니다.
        output_version = "responses/v1"

    response_metadata = {
        k: v
        for k, v in response.model_dump(exclude_none=True, mode="json").items()
        if k
        in (
            "created_at",
            # 하위 호환성: response_metadata와 최상위 레벨 ID 모두에 응답 ID 유지
            "id",
            "incomplete_details",
            "metadata",
            "object",
            "status",
            "user",
            "model",
            "service_tier",
        )
    }
    if metadata:
        response_metadata.update(metadata)
    # 채팅 완성 호출과의 호환성을 위해
    response_metadata["model_provider"] = "openai"
    response_metadata["model_name"] = response_metadata.get("model")
    if response.usage:
        usage_metadata = _create_usage_metadata_responses(
            response.usage.model_dump(), response.service_tier
        )
    else:
        usage_metadata = None

    content_blocks: list = []
    tool_calls = []
    invalid_tool_calls = []
    additional_kwargs: dict = {}
    for output in response.output:
        if output.type == "message":
            for content in output.content:
                if content.type == "output_text":
                    block = {
                        "type": "text",
                        "text": content.text,
                        "annotations": [
                            _format_annotation_to_lc(annotation.model_dump())
                            for annotation in content.annotations
                        ]
                        if isinstance(content.annotations, list)
                        else [],
                        "id": output.id,
                    }
                    content_blocks.append(block)
                    if hasattr(content, "parsed"):
                        additional_kwargs["parsed"] = content.parsed
                if content.type == "refusal":
                    content_blocks.append(
                        {"type": "refusal", "refusal": content.refusal, "id": output.id}
                    )
        elif output.type == "function_call":
            content_blocks.append(output.model_dump(exclude_none=True, mode="json"))
            try:
                args = json.loads(output.arguments, strict=False)
                error = None
            except JSONDecodeError as e:
                args = output.arguments
                error = str(e)
            if error is None:
                tool_call = {
                    "type": "tool_call",
                    "name": output.name,
                    "args": args,
                    "id": output.call_id,
                }
                tool_calls.append(tool_call)
            else:
                tool_call = {
                    "type": "invalid_tool_call",
                    "name": output.name,
                    "args": args,
                    "id": output.call_id,
                    "error": error,
                }
                invalid_tool_calls.append(tool_call)
        elif output.type == "custom_tool_call":
            content_blocks.append(output.model_dump(exclude_none=True, mode="json"))
            tool_call = {
                "type": "tool_call",
                "name": output.name,
                "args": {"__arg1": output.input},
                "id": output.call_id,
            }
            tool_calls.append(tool_call)
        elif output.type in (
            "reasoning",
            "web_search_call",
            "file_search_call",
            "computer_call",
            "code_interpreter_call",
            "mcp_call",
            "mcp_list_tools",
            "mcp_approval_request",
            "image_generation_call",
        ):
            content_blocks.append(output.model_dump(exclude_none=True, mode="json"))

    # 스트리밍 케이스에서 구조화된 출력을 파싱하기 위한 해결 방법.
    #    from openai import OpenAI
    #    from pydantic import BaseModel

    #    class Foo(BaseModel):
    #        response: str

    #    client = OpenAI()

    #    client.responses.parse(
    #        model="...",
    #        input=[{"content": "how are ya", "role": "user"}],
    #        text_format=Foo,
    #        stream=True,  # <-- 오류
    #    )
    output_text = _get_output_text(response)
    if (
        schema is not None
        and "parsed" not in additional_kwargs
        and output_text  # 도구 호출은 빈 출력 텍스트를 생성할 수 있습니다
        and response.text
        and (text_config := response.text.model_dump())
        and (format_ := text_config.get("format", {}))
        and (format_.get("type") == "json_schema")
    ):
        try:
            parsed_dict = json.loads(output_text)
            if schema and _is_pydantic_class(schema):
                parsed = schema(**parsed_dict)
            else:
                parsed = parsed_dict
            additional_kwargs["parsed"] = parsed
        except json.JSONDecodeError:
            pass

    message = AIMessage(
        content=content_blocks,
        id=response.id,
        usage_metadata=usage_metadata,
        response_metadata=response_metadata,
        additional_kwargs=additional_kwargs,
        tool_calls=tool_calls,
        invalid_tool_calls=invalid_tool_calls,
    )
    if output_version == "v0":
        message = _convert_to_v03_ai_message(message)

    return ChatResult(generations=[ChatGeneration(message=message)])


def _convert_responses_chunk_to_generation_chunk(
    chunk: Any,
    current_index: int,  # index in content
    current_output_index: int,  # index in Response output
    current_sub_index: int,  # index of content block in output item
    schema: type[_BM] | None = None,
    metadata: dict | None = None,
    has_reasoning: bool = False,
    output_version: str | None = None,
) -> tuple[int, int, int, ChatGenerationChunk | None]:
    def _advance(output_idx: int, sub_idx: int | None = None) -> None:
        """스트리밍 중 추적되는 인덱스를 진행합니다.

        예제: 다음 형식의 응답 항목을 스트리밍합니다:

        ```python
        {
            "type": "message",  # output_index 0
            "role": "assistant",
            "id": "msg_123",
            "content": [
                {"type": "output_text", "text": "foo"},  # sub_index 0
                {"type": "output_text", "text": "bar"},  # sub_index 1
            ],
        }
        ```

        이것은 공유된 `output_index`와 각 콘텐츠 블록에 대한 두 개의 하위 인덱스를 가진 단일 항목입니다.

        이것은 두 개의 텍스트 블록을 가진 `AIMessage`로 처리됩니다:

        ```python
        AIMessage(
            [
                {"type": "text", "text": "foo", "id": "msg_123"},  # index 0
                {"type": "text", "text": "bar", "id": "msg_123"},  # index 1
            ]
        )
        ```

        이 함수는 출력 또는 하위 인덱스의 업데이트를 식별하고 그에 따라 현재 인덱스를 증가시킵니다.
        """
        nonlocal current_index, current_output_index, current_sub_index
        if sub_idx is None:
            if current_output_index != output_idx:
                current_index += 1
        else:
            if (current_output_index != output_idx) or (current_sub_index != sub_idx):
                current_index += 1
            current_sub_index = sub_idx
        current_output_index = output_idx

    if output_version is None:
        # None의 센티넬 값은 output_version이 명시적으로 설정되었는지 알려줍니다.
        # `output_version="responses/v1"`을 명시적으로 설정하면 별도로 Responses API가 활성화됩니다.
        output_version = "responses/v1"

    content = []
    tool_call_chunks: list = []
    additional_kwargs: dict = {}
    response_metadata = metadata or {}
    response_metadata["model_provider"] = "openai"
    usage_metadata = None
    chunk_position: Literal["last"] | None = None
    id = None
    if chunk.type == "response.output_text.delta":
        _advance(chunk.output_index, chunk.content_index)
        content.append({"type": "text", "text": chunk.delta, "index": current_index})
    elif chunk.type == "response.output_text.annotation.added":
        _advance(chunk.output_index, chunk.content_index)
        if isinstance(chunk.annotation, dict):
            # openai==1.82.0에서 발생한 중대한 변경으로 보입니다
            annotation = chunk.annotation
        else:
            annotation = chunk.annotation.model_dump(exclude_none=True, mode="json")

        content.append(
            {
                "type": "text",
                "annotations": [_format_annotation_to_lc(annotation)],
                "index": current_index,
            }
        )
    elif chunk.type == "response.output_text.done":
        content.append({"type": "text", "id": chunk.item_id, "index": current_index})
    elif chunk.type == "response.created":
        id = chunk.response.id
        response_metadata["id"] = chunk.response.id  # 하위 호환성
    elif chunk.type == "response.completed":
        msg = cast(
            AIMessage,
            (
                _construct_lc_result_from_responses_api(
                    chunk.response, schema=schema, output_version=output_version
                )
                .generations[0]
                .message
            ),
        )
        if parsed := msg.additional_kwargs.get("parsed"):
            additional_kwargs["parsed"] = parsed
        usage_metadata = msg.usage_metadata
        response_metadata = {
            k: v for k, v in msg.response_metadata.items() if k != "id"
        }
        chunk_position = "last"
    elif chunk.type == "response.output_item.added" and chunk.item.type == "message":
        if output_version == "v0":
            id = chunk.item.id
        else:
            pass
    elif (
        chunk.type == "response.output_item.added"
        and chunk.item.type == "function_call"
    ):
        _advance(chunk.output_index)
        tool_call_chunks.append(
            {
                "type": "tool_call_chunk",
                "name": chunk.item.name,
                "args": chunk.item.arguments,
                "id": chunk.item.call_id,
                "index": current_index,
            }
        )
        content.append(
            {
                "type": "function_call",
                "name": chunk.item.name,
                "arguments": chunk.item.arguments,
                "call_id": chunk.item.call_id,
                "id": chunk.item.id,
                "index": current_index,
            }
        )
    elif chunk.type == "response.output_item.done" and chunk.item.type in (
        "web_search_call",
        "file_search_call",
        "computer_call",
        "code_interpreter_call",
        "mcp_call",
        "mcp_list_tools",
        "mcp_approval_request",
        "image_generation_call",
    ):
        _advance(chunk.output_index)
        tool_output = chunk.item.model_dump(exclude_none=True, mode="json")
        tool_output["index"] = current_index
        content.append(tool_output)
    elif (
        chunk.type == "response.output_item.done"
        and chunk.item.type == "custom_tool_call"
    ):
        _advance(chunk.output_index)
        tool_output = chunk.item.model_dump(exclude_none=True, mode="json")
        tool_output["index"] = current_index
        content.append(tool_output)
        tool_call_chunks.append(
            {
                "type": "tool_call_chunk",
                "name": chunk.item.name,
                "args": json.dumps({"__arg1": chunk.item.input}),
                "id": chunk.item.call_id,
                "index": current_index,
            }
        )
    elif chunk.type == "response.function_call_arguments.delta":
        _advance(chunk.output_index)
        tool_call_chunks.append(
            {"type": "tool_call_chunk", "args": chunk.delta, "index": current_index}
        )
        content.append(
            {"type": "function_call", "arguments": chunk.delta, "index": current_index}
        )
    elif chunk.type == "response.refusal.done":
        content.append({"type": "refusal", "refusal": chunk.refusal})
    elif chunk.type == "response.output_item.added" and chunk.item.type == "reasoning":
        _advance(chunk.output_index)
        current_sub_index = 0
        reasoning = chunk.item.model_dump(exclude_none=True, mode="json")
        reasoning["index"] = current_index
        content.append(reasoning)
    elif chunk.type == "response.reasoning_summary_part.added":
        _advance(chunk.output_index)
        content.append(
            {
                # langchain-core는 텍스트 블록을 집계하기 위해 `index` 키를 사용합니다.
                "summary": [
                    {"index": chunk.summary_index, "type": "summary_text", "text": ""}
                ],
                "index": current_index,
                "type": "reasoning",
                "id": chunk.item_id,
            }
        )
    elif chunk.type == "response.image_generation_call.partial_image":
        # 부분 이미지는 아직 지원되지 않습니다.
        pass
    elif chunk.type == "response.reasoning_summary_text.delta":
        _advance(chunk.output_index)
        content.append(
            {
                "summary": [
                    {
                        "index": chunk.summary_index,
                        "type": "summary_text",
                        "text": chunk.delta,
                    }
                ],
                "index": current_index,
                "type": "reasoning",
            }
        )
    else:
        return current_index, current_output_index, current_sub_index, None

    message = AIMessageChunk(
        content=content,  # type: ignore[arg-type]
        tool_call_chunks=tool_call_chunks,
        usage_metadata=usage_metadata,
        response_metadata=response_metadata,
        additional_kwargs=additional_kwargs,
        id=id,
        chunk_position=chunk_position,
    )
    if output_version == "v0":
        message = cast(
            AIMessageChunk,
            _convert_to_v03_ai_message(message, has_reasoning=has_reasoning),
        )

    return (
        current_index,
        current_output_index,
        current_sub_index,
        ChatGenerationChunk(message=message),
    )
