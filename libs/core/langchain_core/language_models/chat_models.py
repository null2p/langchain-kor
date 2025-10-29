"""대화형 AI를 위한 채팅 모델."""

from __future__ import annotations

import asyncio
import inspect
import json
import typing
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from functools import cached_property
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import override

from langchain_core.caches import BaseCache
from langchain_core.callbacks import (
    AsyncCallbackManager,
    AsyncCallbackManagerForLLMRun,
    CallbackManager,
    CallbackManagerForLLMRun,
    Callbacks,
)
from langchain_core.globals import get_llm_cache
from langchain_core.language_models._utils import (
    _normalize_messages,
    _update_message_content_to_blocks,
)
from langchain_core.language_models.base import (
    BaseLanguageModel,
    LangSmithParams,
    LanguageModelInput,
)
from langchain_core.load import dumpd, dumps
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    BaseMessage,
    convert_to_messages,
    is_data_content_block,
    message_chunk_to_message,
)
from langchain_core.messages import content as types
from langchain_core.messages.block_translators.openai import (
    convert_to_openai_image_block,
)
from langchain_core.output_parsers.openai_tools import (
    JsonOutputKeyToolsParser,
    PydanticToolsParser,
)
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
    Generation,
    LLMResult,
    RunInfo,
)
from langchain_core.outputs.chat_generation import merge_chat_generation_chunks
from langchain_core.prompt_values import ChatPromptValue, PromptValue, StringPromptValue
from langchain_core.rate_limiters import BaseRateLimiter
from langchain_core.runnables import RunnableMap, RunnablePassthrough
from langchain_core.runnables.config import ensure_config, run_in_executor
from langchain_core.tracers._streaming import _StreamingCallbackHandler
from langchain_core.utils.function_calling import (
    convert_to_json_schema,
    convert_to_openai_tool,
)
from langchain_core.utils.pydantic import TypeBaseModel, is_basemodel_subclass
from langchain_core.utils.utils import LC_ID_PREFIX, from_env

if TYPE_CHECKING:
    import uuid

    from langchain_core.output_parsers.base import OutputParserLike
    from langchain_core.runnables import Runnable, RunnableConfig
    from langchain_core.tools import BaseTool


def _generate_response_from_error(error: BaseException) -> list[ChatGeneration]:
    if hasattr(error, "response"):
        response = error.response
        metadata: dict = {}
        if hasattr(response, "json"):
            try:
                metadata["body"] = response.json()
            except Exception:
                metadata["body"] = getattr(response, "text", None)
        if hasattr(response, "headers"):
            try:
                metadata["headers"] = dict(response.headers)
            except Exception:
                metadata["headers"] = None
        if hasattr(response, "status_code"):
            metadata["status_code"] = response.status_code
        if hasattr(error, "request_id"):
            metadata["request_id"] = error.request_id
        generations = [
            ChatGeneration(message=AIMessage(content="", response_metadata=metadata))
        ]
    else:
        generations = []

    return generations


def _format_for_tracing(messages: list[BaseMessage]) -> list[BaseMessage]:
    """`on_chat_model_start`에서 추적을 위한 메시지 포맷팅.

    - 이미지 콘텐츠 블록을 OpenAI Chat Completions 형식으로 업데이트 (하위 호환성).
    - 단일 키를 가진 콘텐츠 블록에 `type` 키를 추가.

    Args:
        messages: 포맷팅할 메시지 리스트.

    Returns:
        추적을 위해 포맷팅된 메시지 리스트.

    """
    messages_to_trace = []
    for message in messages:
        message_to_trace = message
        if isinstance(message.content, list):
            for idx, block in enumerate(message.content):
                if isinstance(block, dict):
                    # 이미지 콘텐츠 블록을 OpenAI Chat Completions 형식으로 업데이트합니다.
                    if (
                        block.get("type") == "image"
                        and is_data_content_block(block)
                        and not ("file_id" in block or block.get("source_type") == "id")
                    ):
                        if message_to_trace is message:
                            # 얕은 복사
                            message_to_trace = message.model_copy()
                            message_to_trace.content = list(message_to_trace.content)

                        message_to_trace.content[idx] = (  # type: ignore[index]  # mypy confused by .model_copy
                            convert_to_openai_image_block(block)
                        )
                    elif (
                        block.get("type") == "file"
                        and is_data_content_block(block)  # v0 (image/audio/file) 또는 v1
                        and "base64" in block
                        # 하위 호환성: v1 base64 블록을 v0로 변환합니다
                    ):
                        if message_to_trace is message:
                            # 얕은 복사
                            message_to_trace = message.model_copy()
                            message_to_trace.content = list(message_to_trace.content)

                        message_to_trace.content[idx] = {  # type: ignore[index]
                            **{k: v for k, v in block.items() if k != "base64"},
                            "data": block["base64"],
                            "source_type": "base64",
                        }
                    elif len(block) == 1 and "type" not in block:
                        # 추적은 모든 콘텐츠 블록에 "type" 키가 있다고 가정합니다. 여기서는
                        # 이 키가 없고 타입에 대한 명백한 선택이 있는 경우(예: 블록에 단일 키)
                        # 이 키를 추가합니다.
                        if message_to_trace is message:
                            # 얕은 복사
                            message_to_trace = message.model_copy()
                            message_to_trace.content = list(message_to_trace.content)
                        key = next(iter(block))
                        message_to_trace.content[idx] = {  # type: ignore[index]
                            "type": key,
                            key: block[key],
                        }
        messages_to_trace.append(message_to_trace)

    return messages_to_trace


def generate_from_stream(stream: Iterator[ChatGenerationChunk]) -> ChatResult:
    """스트림으로부터 생성.

    Args:
        stream: `ChatGenerationChunk`의 이터레이터.

    Raises:
        ValueError: 스트림에서 생성 결과를 찾을 수 없는 경우.

    Returns:
        채팅 결과.

    """
    generation = next(stream, None)
    if generation:
        generation += list(stream)
    if generation is None:
        msg = "No generations found in stream."
        raise ValueError(msg)
    return ChatResult(
        generations=[
            ChatGeneration(
                message=message_chunk_to_message(generation.message),
                generation_info=generation.generation_info,
            )
        ]
    )


async def agenerate_from_stream(
    stream: AsyncIterator[ChatGenerationChunk],
) -> ChatResult:
    """스트림으로부터 비동기 생성.

    Args:
        stream: `ChatGenerationChunk`의 이터레이터.

    Returns:
        채팅 결과.

    """
    chunks = [chunk async for chunk in stream]
    return await run_in_executor(None, generate_from_stream, iter(chunks))


def _format_ls_structured_output(ls_structured_output_format: dict | None) -> dict:
    if ls_structured_output_format:
        try:
            ls_structured_output_format_dict = {
                "ls_structured_output_format": {
                    "kwargs": ls_structured_output_format.get("kwargs", {}),
                    "schema": convert_to_json_schema(
                        ls_structured_output_format["schema"]
                    ),
                }
            }
        except ValueError:
            ls_structured_output_format_dict = {}
    else:
        ls_structured_output_format_dict = {}

    return ls_structured_output_format_dict


class BaseChatModel(BaseLanguageModel[AIMessage], ABC):
    r"""채팅 모델의 기본 클래스.

    주요 명령형 메서드:
        실제로 기본 모델을 호출하는 메서드들.

        이 표는 주요 명령형 메서드의 간략한 개요를 제공합니다. 전체 문서는 기본 `Runnable` 참조를 확인하세요.

        | 메서드                 | 입력                                                        | 출력                                                     | 설명                                                                      |
        | ---------------------- | ------------------------------------------------------------ | ---------------------------------------------------------- | -------------------------------------------------------------------------------- |
        | `invoke`               | `str` \| `list[dict | tuple | BaseMessage]` \| `PromptValue` | `BaseMessage`                                              | 단일 채팅 모델 호출.                                                        |
        | `ainvoke`              | `'''`                                                        | `BaseMessage`                                              | 비동기 실행기에서 `invoke`를 실행하는 것이 기본값.                               |
        | `stream`               | `'''`                                                        | `Iterator[BaseMessageChunk]`                               | `invoke`의 출력을 생성하는 것이 기본값.                                         |
        | `astream`              | `'''`                                                        | `AsyncIterator[BaseMessageChunk]`                          | `ainvoke`의 출력을 생성하는 것이 기본값.                                        |
        | `astream_events`       | `'''`                                                        | `AsyncIterator[StreamEvent]`                               | 이벤트 유형: `on_chat_model_start`, `on_chat_model_stream`, `on_chat_model_end`. |
        | `batch`                | `list[''']`                                                  | `list[BaseMessage]`                                        | 동시 스레드에서 `invoke`를 실행하는 것이 기본값.                              |
        | `abatch`               | `list[''']`                                                  | `list[BaseMessage]`                                        | 동시 스레드에서 `ainvoke`를 실행하는 것이 기본값.                             |
        | `batch_as_completed`   | `list[''']`                                                  | `Iterator[tuple[int, Union[BaseMessage, Exception]]]`      | 동시 스레드에서 `invoke`를 실행하는 것이 기본값.                              |
        | `abatch_as_completed`  | `list[''']`                                                  | `AsyncIterator[tuple[int, Union[BaseMessage, Exception]]]` | 동시 스레드에서 `ainvoke`를 실행하는 것이 기본값.                             |

    주요 선언형 메서드:
        채팅 모델을 사용하여 다른 `Runnable`을 생성하는 메서드들.

        이 표는 주요 선언형 메서드의 간략한 개요를 제공합니다. 전체 문서는 각 메서드의 참조를 확인하세요.

        | 메서드                       | 설명                                                                                |
        | ---------------------------- | ------------------------------------------------------------------------------------------ |
        | `bind_tools`                 | 도구를 호출할 수 있는 채팅 모델 생성.                                                     |
        | `with_structured_output`     | 스키마를 사용하여 모델 출력을 구조화하는 래퍼 생성.                                  |
        | `with_retry`                 | 실패 시 모델 호출을 재시도하는 래퍼 생성.                                        |
        | `with_fallbacks`             | 실패 시 다른 모델로 대체하는 래퍼 생성.                                 |
        | `configurable_fields`        | `RunnableConfig`를 통해 런타임에 구성할 수 있는 모델의 초기화 인자 지정. |
        | `configurable_alternatives`  | `RunnableConfig`를 통해 런타임에 교체할 수 있는 대체 모델 지정.    |

    커스텀 채팅 모델 생성:
        커스텀 채팅 모델 구현은 이 클래스를 상속해야 합니다.
        구현에 필요하거나 선택적인 메서드 및 속성에 대한 정보는
        아래 표를 참조하세요.

        | 메서드/속성                  | 설명                                                        | 필수 여부          |
        | -------------------------------- | ------------------------------------------------------------------ | ----------------- |
        | `_generate`                      | 프롬프트로부터 채팅 결과를 생성하는 데 사용                        | 필수          |
        | `_llm_type` (속성)           | 모델 유형을 고유하게 식별하는 데 사용. 로깅에 사용. | 필수          |
        | `_identifying_params` (속성) | 추적 목적을 위한 모델 매개변수화 표현.             | 선택          |
        | `_stream`                        | 스트리밍을 구현하는 데 사용                                         | 선택          |
        | `_agenerate`                     | 네이티브 비동기 메서드를 구현하는 데 사용                             | 선택          |
        | `_astream`                       | `_stream`의 비동기 버전을 구현하는 데 사용                        | 선택          |

    """  # noqa: E501

    rate_limiter: BaseRateLimiter | None = Field(default=None, exclude=True)
    "요청 수를 제한하는 데 사용할 선택적 속도 제한기."

    disable_streaming: bool | Literal["tool_calling"] = False
    """이 모델에 대해 스트리밍을 비활성화할지 여부.

    스트리밍이 우회되면 `stream`/`astream`/`astream_events`가
    `invoke`/`ainvoke`로 위임됩니다.

    - `True`인 경우, 항상 스트리밍 케이스를 우회합니다.
    - `'tool_calling'`인 경우, 모델이 `tools` 키워드 인자와 함께
        호출될 때만 스트리밍 케이스를 우회합니다. 즉, LangChain이 tools 인자가
        제공될 때만 자동으로 비스트리밍 동작(`invoke`)으로 전환합니다.
        이는 두 가지 장점을 모두 제공합니다.
    - `False` (기본값)인 경우, 가능하면 항상 스트리밍 케이스를 사용합니다.

    이 플래그의 주요 이유는 코드가 `stream`을 사용하여 작성되었을 때
    사용자가 구현이 스트리밍을 제대로 지원하지 않는 다른 모델로
    교체하고 싶을 수 있기 때문입니다.
    """

    output_version: str | None = Field(
        default_factory=from_env("LC_OUTPUT_VERSION", default=None)
    )
    """메시지 콘텐츠에 저장할 `AIMessage` 출력 형식의 버전.

    `AIMessage.content_blocks`는 `content`의 내용을 표준 형식으로
    지연 파싱합니다. 이 플래그는 예를 들어 직렬화 목적으로 표준 형식을
    메시지 콘텐츠에 추가로 저장하는 데 사용할 수 있습니다.

    지원되는 값:

    - `'v0'`: 콘텐츠의 제공자별 형식 (`content_blocks`로 지연 파싱 가능)
    - `'v1'`: 콘텐츠의 표준화된 형식 (`content_blocks`와 일치)

    파트너 패키지(예:
    [`langchain-openai`](https://pypi.org/project/langchain-openai))도 이 필드를
    사용하여 하위 호환 방식으로 새로운 콘텐츠 형식을 출시할 수 있습니다.

    !!! version-added "버전 1.0에서 추가됨"

    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @cached_property
    def _serialized(self) -> dict[str, Any]:
        return dumpd(self)

    # --- Runnable methods ---

    @property
    @override
    def OutputType(self) -> Any:
        """이 `Runnable`의 출력 타입 가져오기."""
        return AnyMessage

    def _convert_input(self, model_input: LanguageModelInput) -> PromptValue:
        if isinstance(model_input, PromptValue):
            return model_input
        if isinstance(model_input, str):
            return StringPromptValue(text=model_input)
        if isinstance(model_input, Sequence):
            return ChatPromptValue(messages=convert_to_messages(model_input))
        msg = (
            f"Invalid input type {type(model_input)}. "
            "Must be a PromptValue, str, or list of BaseMessages."
        )
        raise ValueError(msg)

    @override
    def invoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        config = ensure_config(config)
        return cast(
            "AIMessage",
            cast(
                "ChatGeneration",
                self.generate_prompt(
                    [self._convert_input(input)],
                    stop=stop,
                    callbacks=config.get("callbacks"),
                    tags=config.get("tags"),
                    metadata=config.get("metadata"),
                    run_name=config.get("run_name"),
                    run_id=config.pop("run_id", None),
                    **kwargs,
                ).generations[0][0],
            ).message,
        )

    @override
    async def ainvoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        config = ensure_config(config)
        llm_result = await self.agenerate_prompt(
            [self._convert_input(input)],
            stop=stop,
            callbacks=config.get("callbacks"),
            tags=config.get("tags"),
            metadata=config.get("metadata"),
            run_name=config.get("run_name"),
            run_id=config.pop("run_id", None),
            **kwargs,
        )
        return cast(
            "AIMessage", cast("ChatGeneration", llm_result.generations[0][0]).message
        )

    def _should_stream(
        self,
        *,
        async_api: bool,
        run_manager: CallbackManagerForLLMRun
        | AsyncCallbackManagerForLLMRun
        | None = None,
        **kwargs: Any,
    ) -> bool:
        """주어진 모델 호출이 스트리밍 API를 사용해야 하는지 결정."""
        sync_not_implemented = type(self)._stream == BaseChatModel._stream  # noqa: SLF001
        async_not_implemented = type(self)._astream == BaseChatModel._astream  # noqa: SLF001

        # 스트리밍이 구현되었는지 확인합니다.
        if (not async_api) and sync_not_implemented:
            return False
        # 비동기는 동기로 대체되므로 여기서 둘 다 확인합니다.
        if async_api and async_not_implemented and sync_not_implemented:
            return False

        # 이 인스턴스에서 스트리밍이 비활성화되었는지 확인합니다.
        if self.disable_streaming is True:
            return False
        # 모든 모델에서 도구는 "tools" kwarg를 통해 전달된다고 가정합니다.
        if self.disable_streaming == "tool_calling" and kwargs.get("tools"):
            return False

        # 런타임 스트리밍 플래그가 전달되었는지 확인합니다.
        if "stream" in kwargs:
            return kwargs["stream"]

        if "streaming" in self.model_fields_set:
            streaming_value = getattr(self, "streaming", None)
            if isinstance(streaming_value, bool):
                return streaming_value

        # 스트리밍 콜백 핸들러가 전달되었는지 확인합니다.
        handlers = run_manager.handlers if run_manager else []
        return any(isinstance(h, _StreamingCallbackHandler) for h in handlers)

    @override
    def stream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> Iterator[AIMessageChunk]:
        if not self._should_stream(async_api=False, **{**kwargs, "stream": True}):
            # 모델이 스트리밍을 구현하지 않으므로 기본 구현을 사용합니다
            yield cast(
                "AIMessageChunk",
                self.invoke(input, config=config, stop=stop, **kwargs),
            )
        else:
            config = ensure_config(config)
            messages = self._convert_input(input).to_messages()
            ls_structured_output_format = kwargs.pop(
                "ls_structured_output_format", None
            ) or kwargs.pop("structured_output_format", None)
            ls_structured_output_format_dict = _format_ls_structured_output(
                ls_structured_output_format
            )

            params = self._get_invocation_params(stop=stop, **kwargs)
            options = {"stop": stop, **kwargs, **ls_structured_output_format_dict}
            inheritable_metadata = {
                **(config.get("metadata") or {}),
                **self._get_ls_params(stop=stop, **kwargs),
            }
            callback_manager = CallbackManager.configure(
                config.get("callbacks"),
                self.callbacks,
                self.verbose,
                config.get("tags"),
                self.tags,
                inheritable_metadata,
                self.metadata,
            )
            (run_manager,) = callback_manager.on_chat_model_start(
                self._serialized,
                [_format_for_tracing(messages)],
                invocation_params=params,
                options=options,
                name=config.get("run_name"),
                run_id=config.pop("run_id", None),
                batch_size=1,
            )

            chunks: list[ChatGenerationChunk] = []

            if self.rate_limiter:
                self.rate_limiter.acquire(blocking=True)

            try:
                input_messages = _normalize_messages(messages)
                run_id = "-".join((LC_ID_PREFIX, str(run_manager.run_id)))
                yielded = False
                index = -1
                index_type = ""
                for chunk in self._stream(input_messages, stop=stop, **kwargs):
                    if chunk.message.id is None:
                        chunk.message.id = run_id
                    chunk.message.response_metadata = _gen_info_and_msg_metadata(chunk)
                    if self.output_version == "v1":
                        # Overwrite .content with .content_blocks
                        chunk.message = _update_message_content_to_blocks(
                            chunk.message, "v1"
                        )
                        for block in cast(
                            "list[types.ContentBlock]", chunk.message.content
                        ):
                            if block["type"] != index_type:
                                index_type = block["type"]
                                index = index + 1
                            if "index" not in block:
                                block["index"] = index
                    run_manager.on_llm_new_token(
                        cast("str", chunk.message.content), chunk=chunk
                    )
                    chunks.append(chunk)
                    yield cast("AIMessageChunk", chunk.message)
                    yielded = True

                # 아직 생성되지 않은 경우 chunk_position="last"로 최종 빈 청크를 생성합니다
                if (
                    yielded
                    and isinstance(chunk.message, AIMessageChunk)
                    and not chunk.message.chunk_position
                ):
                    empty_content: str | list = (
                        "" if isinstance(chunk.message.content, str) else []
                    )
                    msg_chunk = AIMessageChunk(
                        content=empty_content, chunk_position="last", id=run_id
                    )
                    run_manager.on_llm_new_token(
                        "", chunk=ChatGenerationChunk(message=msg_chunk)
                    )
                    yield msg_chunk
            except BaseException as e:
                generations_with_error_metadata = _generate_response_from_error(e)
                chat_generation_chunk = merge_chat_generation_chunks(chunks)
                if chat_generation_chunk:
                    generations = [
                        [chat_generation_chunk],
                        generations_with_error_metadata,
                    ]
                else:
                    generations = [generations_with_error_metadata]
                run_manager.on_llm_error(
                    e,
                    response=LLMResult(generations=generations),
                )
                raise

            generation = merge_chat_generation_chunks(chunks)
            if generation is None:
                err = ValueError("No generation chunks were returned")
                run_manager.on_llm_error(err, response=LLMResult(generations=[]))
                raise err

            run_manager.on_llm_end(LLMResult(generations=[[generation]]))

    @override
    async def astream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessageChunk]:
        if not self._should_stream(async_api=True, **{**kwargs, "stream": True}):
            # 비동기 또는 동기 스트림이 구현되지 않았으므로 ainvoke로 대체합니다
            yield cast(
                "AIMessageChunk",
                await self.ainvoke(input, config=config, stop=stop, **kwargs),
            )
            return

        config = ensure_config(config)
        messages = self._convert_input(input).to_messages()

        ls_structured_output_format = kwargs.pop(
            "ls_structured_output_format", None
        ) or kwargs.pop("structured_output_format", None)
        ls_structured_output_format_dict = _format_ls_structured_output(
            ls_structured_output_format
        )

        params = self._get_invocation_params(stop=stop, **kwargs)
        options = {"stop": stop, **kwargs, **ls_structured_output_format_dict}
        inheritable_metadata = {
            **(config.get("metadata") or {}),
            **self._get_ls_params(stop=stop, **kwargs),
        }
        callback_manager = AsyncCallbackManager.configure(
            config.get("callbacks"),
            self.callbacks,
            self.verbose,
            config.get("tags"),
            self.tags,
            inheritable_metadata,
            self.metadata,
        )
        (run_manager,) = await callback_manager.on_chat_model_start(
            self._serialized,
            [_format_for_tracing(messages)],
            invocation_params=params,
            options=options,
            name=config.get("run_name"),
            run_id=config.pop("run_id", None),
            batch_size=1,
        )

        if self.rate_limiter:
            await self.rate_limiter.aacquire(blocking=True)

        chunks: list[ChatGenerationChunk] = []

        try:
            input_messages = _normalize_messages(messages)
            run_id = "-".join((LC_ID_PREFIX, str(run_manager.run_id)))
            yielded = False
            index = -1
            index_type = ""
            async for chunk in self._astream(
                input_messages,
                stop=stop,
                **kwargs,
            ):
                if chunk.message.id is None:
                    chunk.message.id = run_id
                chunk.message.response_metadata = _gen_info_and_msg_metadata(chunk)
                if self.output_version == "v1":
                    # Overwrite .content with .content_blocks
                    chunk.message = _update_message_content_to_blocks(
                        chunk.message, "v1"
                    )
                    for block in cast(
                        "list[types.ContentBlock]", chunk.message.content
                    ):
                        if block["type"] != index_type:
                            index_type = block["type"]
                            index = index + 1
                        if "index" not in block:
                            block["index"] = index
                await run_manager.on_llm_new_token(
                    cast("str", chunk.message.content), chunk=chunk
                )
                chunks.append(chunk)
                yield cast("AIMessageChunk", chunk.message)
                yielded = True

            # 아직 생성되지 않은 경우 chunk_position="last"로 최종 빈 청크를 생성합니다
            if (
                yielded
                and isinstance(chunk.message, AIMessageChunk)
                and not chunk.message.chunk_position
            ):
                empty_content: str | list = (
                    "" if isinstance(chunk.message.content, str) else []
                )
                msg_chunk = AIMessageChunk(
                    content=empty_content, chunk_position="last", id=run_id
                )
                await run_manager.on_llm_new_token(
                    "", chunk=ChatGenerationChunk(message=msg_chunk)
                )
                yield msg_chunk
        except BaseException as e:
            generations_with_error_metadata = _generate_response_from_error(e)
            chat_generation_chunk = merge_chat_generation_chunks(chunks)
            if chat_generation_chunk:
                generations = [[chat_generation_chunk], generations_with_error_metadata]
            else:
                generations = [generations_with_error_metadata]
            await run_manager.on_llm_error(
                e,
                response=LLMResult(generations=generations),
            )
            raise

        generation = merge_chat_generation_chunks(chunks)
        if not generation:
            err = ValueError("No generation chunks were returned")
            await run_manager.on_llm_error(err, response=LLMResult(generations=[]))
            raise err

        await run_manager.on_llm_end(
            LLMResult(generations=[[generation]]),
        )

    # --- Custom methods ---

    def _combine_llm_outputs(self, llm_outputs: list[dict | None]) -> dict:  # noqa: ARG002
        return {}

    def _convert_cached_generations(self, cache_val: list) -> list[ChatGeneration]:
        """캐시된 Generation 객체를 ChatGeneration 객체로 변환.

        캐시에 ChatGeneration 객체 대신 Generation 객체가 포함된 경우를 처리합니다.
        이는 직렬화/역직렬화 문제 또는 레거시 캐시 데이터 때문에 발생할 수 있습니다 (#22389 참조).

        Args:
            cache_val: 캐시된 생성 객체의 리스트.

        Returns:
            ChatGeneration 객체의 리스트.

        """
        converted_generations = []
        for gen in cache_val:
            if isinstance(gen, Generation) and not isinstance(gen, ChatGeneration):
                # 텍스트 콘텐츠에서 AIMessage를 생성하여
                # Generation을 ChatGeneration으로 변환합니다
                chat_gen = ChatGeneration(
                    message=AIMessage(content=gen.text),
                    generation_info=gen.generation_info,
                )
                converted_generations.append(chat_gen)
            else:
                # 이미 ChatGeneration이거나 다른 예상 타입입니다
                if hasattr(gen, "message") and isinstance(gen.message, AIMessage):
                    # 캐시 히트 시 비용을 0으로 초기화합니다
                    gen.message = gen.message.model_copy(
                        update={
                            "usage_metadata": {
                                **(gen.message.usage_metadata or {}),
                                "total_cost": 0,
                            }
                        }
                    )
                converted_generations.append(gen)
        return converted_generations

    def _get_invocation_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        params = self.dict()
        params["stop"] = stop
        return {**params, **kwargs}

    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        """추적을 위한 표준 매개변수 가져오기."""
        # 클래스 이름에서 기본 제공자를 가져옵니다
        default_provider = self.__class__.__name__
        if default_provider.startswith("Chat"):
            default_provider = default_provider[4:].lower()
        elif default_provider.endswith("Chat"):
            default_provider = default_provider[:-4]
        default_provider = default_provider.lower()

        ls_params = LangSmithParams(ls_provider=default_provider, ls_model_type="chat")
        if stop:
            ls_params["ls_stop"] = stop

        # model
        if "model" in kwargs and isinstance(kwargs["model"], str):
            ls_params["ls_model_name"] = kwargs["model"]
        elif hasattr(self, "model") and isinstance(self.model, str):
            ls_params["ls_model_name"] = self.model
        elif hasattr(self, "model_name") and isinstance(self.model_name, str):
            ls_params["ls_model_name"] = self.model_name

        # temperature
        if "temperature" in kwargs and isinstance(kwargs["temperature"], float):
            ls_params["ls_temperature"] = kwargs["temperature"]
        elif hasattr(self, "temperature") and isinstance(self.temperature, float):
            ls_params["ls_temperature"] = self.temperature

        # max_tokens
        if "max_tokens" in kwargs and isinstance(kwargs["max_tokens"], int):
            ls_params["ls_max_tokens"] = kwargs["max_tokens"]
        elif hasattr(self, "max_tokens") and isinstance(self.max_tokens, int):
            ls_params["ls_max_tokens"] = self.max_tokens

        return ls_params

    def _get_llm_string(self, stop: list[str] | None = None, **kwargs: Any) -> str:
        if self.is_lc_serializable():
            params = {**kwargs, "stop": stop}
            param_string = str(sorted(params.items()))
            # 이 코드는 json과 dict 사이를 왔다갔다하므로 매우 효율적이지는 않습니다.
            serialized_repr = self._serialized
            _cleanup_llm_representation(serialized_repr, 1)
            llm_string = json.dumps(serialized_repr, sort_keys=True)
            return llm_string + "---" + param_string
        params = self._get_invocation_params(stop=stop, **kwargs)
        params = {**params, **kwargs}
        return str(sorted(params.items()))

    def generate(
        self,
        messages: list[list[BaseMessage]],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        *,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str | None = None,
        run_id: uuid.UUID | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """일련의 프롬프트를 모델에 전달하고 모델 생성 결과를 반환합니다.

        이 메서드는 배치 API를 제공하는 모델에 대해 배치 호출을 활용해야 합니다.

        다음과 같은 경우에 이 메서드를 사용하세요:

        1. 배치 호출을 활용하고자 할 때,
        2. 모델로부터 최상위 생성 값 이상의 출력이 필요할 때,
        3. 기본 언어 모델 유형에 구애받지 않는 체인을 구축할 때
            (예: 순수 텍스트 완성 모델 vs 채팅 모델).

        Args:
            messages: 메시지의 리스트의 리스트.
            stop: 생성 시 사용할 중단 단어. 모델 출력은 이러한 부분 문자열 중 하나가
                처음 나타날 때 잘립니다.
            callbacks: 전달할 `Callbacks`. 생성 과정 전반에 걸쳐 로깅이나 스트리밍과 같은
                추가 기능을 실행하는 데 사용됩니다.
            tags: 적용할 태그.
            metadata: 적용할 메타데이터.
            run_name: 실행 이름.
            run_id: 실행 ID.
            **kwargs: 임의의 추가 키워드 인자. 일반적으로 모델 제공자 API 호출에
                전달됩니다.

        Returns:
            각 입력 프롬프트에 대한 후보 `Generations` 리스트와 추가 모델 제공자별 출력을
                포함하는 `LLMResult`.

        """
        ls_structured_output_format = kwargs.pop(
            "ls_structured_output_format", None
        ) or kwargs.pop("structured_output_format", None)
        ls_structured_output_format_dict = _format_ls_structured_output(
            ls_structured_output_format
        )

        params = self._get_invocation_params(stop=stop, **kwargs)
        options = {"stop": stop, **ls_structured_output_format_dict}
        inheritable_metadata = {
            **(metadata or {}),
            **self._get_ls_params(stop=stop, **kwargs),
        }

        callback_manager = CallbackManager.configure(
            callbacks,
            self.callbacks,
            self.verbose,
            tags,
            self.tags,
            inheritable_metadata,
            self.metadata,
        )
        messages_to_trace = [
            _format_for_tracing(message_list) for message_list in messages
        ]
        run_managers = callback_manager.on_chat_model_start(
            self._serialized,
            messages_to_trace,
            invocation_params=params,
            options=options,
            name=run_name,
            run_id=run_id,
            batch_size=len(messages),
        )
        results = []
        input_messages = [
            _normalize_messages(message_list) for message_list in messages
        ]
        for i, m in enumerate(input_messages):
            try:
                results.append(
                    self._generate_with_cache(
                        m,
                        stop=stop,
                        run_manager=run_managers[i] if run_managers else None,
                        **kwargs,
                    )
                )
            except BaseException as e:
                if run_managers:
                    generations_with_error_metadata = _generate_response_from_error(e)
                    run_managers[i].on_llm_error(
                        e,
                        response=LLMResult(
                            generations=[generations_with_error_metadata]
                        ),
                    )
                raise
        flattened_outputs = [
            LLMResult(generations=[res.generations], llm_output=res.llm_output)
            for res in results
        ]
        llm_output = self._combine_llm_outputs([res.llm_output for res in results])
        generations = [res.generations for res in results]
        output = LLMResult(generations=generations, llm_output=llm_output)
        if run_managers:
            run_infos = []
            for manager, flattened_output in zip(
                run_managers, flattened_outputs, strict=False
            ):
                manager.on_llm_end(flattened_output)
                run_infos.append(RunInfo(run_id=manager.run_id))
            output.run = run_infos
        return output

    async def agenerate(
        self,
        messages: list[list[BaseMessage]],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        *,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str | None = None,
        run_id: uuid.UUID | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """일련의 프롬프트를 모델에 비동기적으로 전달하고 생성 결과를 반환합니다.

        이 메서드는 배치 API를 제공하는 모델에 대해 배치 호출을 활용해야 합니다.

        다음과 같은 경우에 이 메서드를 사용하세요:

        1. 배치 호출을 활용하고자 할 때,
        2. 모델로부터 최상위 생성 값 이상의 출력이 필요할 때,
        3. 기본 언어 모델 유형에 구애받지 않는 체인을 구축할 때
            (예: 순수 텍스트 완성 모델 vs 채팅 모델).

        Args:
            messages: 메시지의 리스트의 리스트.
            stop: 생성 시 사용할 중단 단어. 모델 출력은 이러한 부분 문자열 중 하나가
                처음 나타날 때 잘립니다.
            callbacks: 전달할 `Callbacks`. 생성 과정 전반에 걸쳐 로깅이나 스트리밍과 같은
                추가 기능을 실행하는 데 사용됩니다.
            tags: 적용할 태그.
            metadata: 적용할 메타데이터.
            run_name: 실행 이름.
            run_id: 실행 ID.
            **kwargs: 임의의 추가 키워드 인자. 일반적으로 모델 제공자 API 호출에
                전달됩니다.

        Returns:
            각 입력 프롬프트에 대한 후보 `Generations` 리스트와 추가 모델 제공자별 출력을
                포함하는 `LLMResult`.

        """
        ls_structured_output_format = kwargs.pop(
            "ls_structured_output_format", None
        ) or kwargs.pop("structured_output_format", None)
        ls_structured_output_format_dict = _format_ls_structured_output(
            ls_structured_output_format
        )

        params = self._get_invocation_params(stop=stop, **kwargs)
        options = {"stop": stop, **ls_structured_output_format_dict}
        inheritable_metadata = {
            **(metadata or {}),
            **self._get_ls_params(stop=stop, **kwargs),
        }

        callback_manager = AsyncCallbackManager.configure(
            callbacks,
            self.callbacks,
            self.verbose,
            tags,
            self.tags,
            inheritable_metadata,
            self.metadata,
        )

        messages_to_trace = [
            _format_for_tracing(message_list) for message_list in messages
        ]
        run_managers = await callback_manager.on_chat_model_start(
            self._serialized,
            messages_to_trace,
            invocation_params=params,
            options=options,
            name=run_name,
            batch_size=len(messages),
            run_id=run_id,
        )

        input_messages = [
            _normalize_messages(message_list) for message_list in messages
        ]
        results = await asyncio.gather(
            *[
                self._agenerate_with_cache(
                    m,
                    stop=stop,
                    run_manager=run_managers[i] if run_managers else None,
                    **kwargs,
                )
                for i, m in enumerate(input_messages)
            ],
            return_exceptions=True,
        )
        exceptions = []
        for i, res in enumerate(results):
            if isinstance(res, BaseException):
                if run_managers:
                    generations_with_error_metadata = _generate_response_from_error(res)
                    await run_managers[i].on_llm_error(
                        res,
                        response=LLMResult(
                            generations=[generations_with_error_metadata]
                        ),
                    )
                exceptions.append(res)
        if exceptions:
            if run_managers:
                await asyncio.gather(
                    *[
                        run_manager.on_llm_end(
                            LLMResult(
                                generations=[res.generations],  # type: ignore[union-attr]
                                llm_output=res.llm_output,  # type: ignore[union-attr]
                            )
                        )
                        for run_manager, res in zip(run_managers, results, strict=False)
                        if not isinstance(res, Exception)
                    ]
                )
            raise exceptions[0]
        flattened_outputs = [
            LLMResult(generations=[res.generations], llm_output=res.llm_output)  # type: ignore[union-attr]
            for res in results
        ]
        llm_output = self._combine_llm_outputs([res.llm_output for res in results])  # type: ignore[union-attr]
        generations = [res.generations for res in results]  # type: ignore[union-attr]
        output = LLMResult(generations=generations, llm_output=llm_output)
        await asyncio.gather(
            *[
                run_manager.on_llm_end(flattened_output)
                for run_manager, flattened_output in zip(
                    run_managers, flattened_outputs, strict=False
                )
            ]
        )
        if run_managers:
            output.run = [
                RunInfo(run_id=run_manager.run_id) for run_manager in run_managers
            ]
        return output

    @override
    def generate_prompt(
        self,
        prompts: list[PromptValue],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> LLMResult:
        prompt_messages = [p.to_messages() for p in prompts]
        return self.generate(prompt_messages, stop=stop, callbacks=callbacks, **kwargs)

    @override
    async def agenerate_prompt(
        self,
        prompts: list[PromptValue],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> LLMResult:
        prompt_messages = [p.to_messages() for p in prompts]
        return await self.agenerate(
            prompt_messages, stop=stop, callbacks=callbacks, **kwargs
        )

    def _generate_with_cache(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        llm_cache = self.cache if isinstance(self.cache, BaseCache) else get_llm_cache()
        # 명시적으로 False로 설정되지 않은 한 캐시를 확인해야 합니다
        # None 캐시는 구성된 경우 기본 전역 캐시를 사용해야 함을 의미합니다.
        check_cache = self.cache or self.cache is None
        if check_cache:
            if llm_cache:
                llm_string = self._get_llm_string(stop=stop, **kwargs)
                prompt = dumps(messages)
                cache_val = llm_cache.lookup(prompt, llm_string)
                if isinstance(cache_val, list):
                    converted_generations = self._convert_cached_generations(cache_val)
                    return ChatResult(generations=converted_generations)
            elif self.cache is None:
                pass
            else:
                msg = "Asked to cache, but no cache found at `langchain.cache`."
                raise ValueError(msg)

        # 캐시를 확인한 후 속도 제한기를 적용합니다.
        # 일반적으로 캐시 조회는 속도 제한을 하지 않지만
        # API 요청은 속도 제한을 해야 합니다.
        if self.rate_limiter:
            self.rate_limiter.acquire(blocking=True)

        # stream이 명시적으로 설정되지 않은 경우 astream_events() 또는 astream_log()에 의해
        # 암시적으로 요청되었는지 확인합니다. _stream이 구현되지 않은 경우 중단합니다.
        if self._should_stream(
            async_api=False,
            run_manager=run_manager,
            **kwargs,
        ):
            chunks: list[ChatGenerationChunk] = []
            run_id: str | None = (
                f"{LC_ID_PREFIX}-{run_manager.run_id}" if run_manager else None
            )
            yielded = False
            index = -1
            index_type = ""
            for chunk in self._stream(messages, stop=stop, **kwargs):
                chunk.message.response_metadata = _gen_info_and_msg_metadata(chunk)
                if self.output_version == "v1":
                    # Overwrite .content with .content_blocks
                    chunk.message = _update_message_content_to_blocks(
                        chunk.message, "v1"
                    )
                    for block in cast(
                        "list[types.ContentBlock]", chunk.message.content
                    ):
                        if block["type"] != index_type:
                            index_type = block["type"]
                            index = index + 1
                        if "index" not in block:
                            block["index"] = index
                if run_manager:
                    if chunk.message.id is None:
                        chunk.message.id = run_id
                    run_manager.on_llm_new_token(
                        cast("str", chunk.message.content), chunk=chunk
                    )
                chunks.append(chunk)
                yielded = True

            # 아직 생성되지 않은 경우 chunk_position="last"로 최종 빈 청크를 생성합니다
            if (
                yielded
                and isinstance(chunk.message, AIMessageChunk)
                and not chunk.message.chunk_position
            ):
                empty_content: str | list = (
                    "" if isinstance(chunk.message.content, str) else []
                )
                chunk = ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=empty_content, chunk_position="last", id=run_id
                    )
                )
                if run_manager:
                    run_manager.on_llm_new_token("", chunk=chunk)
                chunks.append(chunk)
            result = generate_from_stream(iter(chunks))
        elif inspect.signature(self._generate).parameters.get("run_manager"):
            result = self._generate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
        else:
            result = self._generate(messages, stop=stop, **kwargs)

        if self.output_version == "v1":
            # .content를 .content_blocks로 덮어씁니다
            for generation in result.generations:
                generation.message = _update_message_content_to_blocks(
                    generation.message, "v1"
                )

        # 각 생성 결과에 응답 메타데이터를 추가합니다
        for idx, generation in enumerate(result.generations):
            if run_manager and generation.message.id is None:
                generation.message.id = f"{LC_ID_PREFIX}-{run_manager.run_id}-{idx}"
            generation.message.response_metadata = _gen_info_and_msg_metadata(
                generation
            )
        if len(result.generations) == 1 and result.llm_output is not None:
            result.generations[0].message.response_metadata = {
                **result.llm_output,
                **result.generations[0].message.response_metadata,
            }
        if check_cache and llm_cache:
            llm_cache.update(prompt, llm_string, result.generations)
        return result

    async def _agenerate_with_cache(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        llm_cache = self.cache if isinstance(self.cache, BaseCache) else get_llm_cache()
        # 명시적으로 False로 설정되지 않은 한 캐시를 확인해야 합니다
        # None 캐시는 구성된 경우 기본 전역 캐시를 사용해야 함을 의미합니다.
        check_cache = self.cache or self.cache is None
        if check_cache:
            if llm_cache:
                llm_string = self._get_llm_string(stop=stop, **kwargs)
                prompt = dumps(messages)
                cache_val = await llm_cache.alookup(prompt, llm_string)
                if isinstance(cache_val, list):
                    converted_generations = self._convert_cached_generations(cache_val)
                    return ChatResult(generations=converted_generations)
            elif self.cache is None:
                pass
            else:
                msg = "Asked to cache, but no cache found at `langchain.cache`."
                raise ValueError(msg)

        # 캐시를 확인한 후 속도 제한기를 적용합니다.
        # 일반적으로 캐시 조회는 속도 제한을 하지 않지만
        # API 요청은 속도 제한을 해야 합니다.
        if self.rate_limiter:
            await self.rate_limiter.aacquire(blocking=True)

        # stream이 명시적으로 설정되지 않은 경우 astream_events() 또는 astream_log()에 의해
        # 암시적으로 요청되었는지 확인합니다. _astream이 구현되지 않은 경우 중단합니다.
        if self._should_stream(
            async_api=True,
            run_manager=run_manager,
            **kwargs,
        ):
            chunks: list[ChatGenerationChunk] = []
            run_id: str | None = (
                f"{LC_ID_PREFIX}-{run_manager.run_id}" if run_manager else None
            )
            yielded = False
            index = -1
            index_type = ""
            async for chunk in self._astream(messages, stop=stop, **kwargs):
                chunk.message.response_metadata = _gen_info_and_msg_metadata(chunk)
                if self.output_version == "v1":
                    # Overwrite .content with .content_blocks
                    chunk.message = _update_message_content_to_blocks(
                        chunk.message, "v1"
                    )
                    for block in cast(
                        "list[types.ContentBlock]", chunk.message.content
                    ):
                        if block["type"] != index_type:
                            index_type = block["type"]
                            index = index + 1
                        if "index" not in block:
                            block["index"] = index
                if run_manager:
                    if chunk.message.id is None:
                        chunk.message.id = run_id
                    await run_manager.on_llm_new_token(
                        cast("str", chunk.message.content), chunk=chunk
                    )
                chunks.append(chunk)
                yielded = True

            # 아직 생성되지 않은 경우 chunk_position="last"로 최종 빈 청크를 생성합니다
            if (
                yielded
                and isinstance(chunk.message, AIMessageChunk)
                and not chunk.message.chunk_position
            ):
                empty_content: str | list = (
                    "" if isinstance(chunk.message.content, str) else []
                )
                chunk = ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=empty_content, chunk_position="last", id=run_id
                    )
                )
                if run_manager:
                    await run_manager.on_llm_new_token("", chunk=chunk)
                chunks.append(chunk)
            result = generate_from_stream(iter(chunks))
        elif inspect.signature(self._agenerate).parameters.get("run_manager"):
            result = await self._agenerate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
        else:
            result = await self._agenerate(messages, stop=stop, **kwargs)

        if self.output_version == "v1":
            # .content를 .content_blocks로 덮어씁니다
            for generation in result.generations:
                generation.message = _update_message_content_to_blocks(
                    generation.message, "v1"
                )

        # 각 생성 결과에 응답 메타데이터를 추가합니다
        for idx, generation in enumerate(result.generations):
            if run_manager and generation.message.id is None:
                generation.message.id = f"{LC_ID_PREFIX}-{run_manager.run_id}-{idx}"
            generation.message.response_metadata = _gen_info_and_msg_metadata(
                generation
            )
        if len(result.generations) == 1 and result.llm_output is not None:
            result.generations[0].message.response_metadata = {
                **result.llm_output,
                **result.generations[0].message.response_metadata,
            }
        if check_cache and llm_cache:
            await llm_cache.aupdate(prompt, llm_string, result.generations)
        return result

    @abstractmethod
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """결과를 생성합니다.

        Args:
            messages: 생성할 메시지.
            stop: 생성 시 사용할 선택적 중단 단어 리스트.
            run_manager: 이 호출에 사용할 선택적 콜백 매니저.
            **kwargs: 모델에 전달할 추가 키워드 인자.

        Returns:
            채팅 결과.
        """

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """결과를 생성합니다.

        Args:
            messages: 생성할 메시지.
            stop: 생성 시 사용할 선택적 중단 단어 리스트.
            run_manager: 이 호출에 사용할 선택적 콜백 매니저.
            **kwargs: 모델에 전달할 추가 키워드 인자.

        Returns:
            채팅 결과.
        """
        return await run_in_executor(
            None,
            self._generate,
            messages,
            stop,
            run_manager.get_sync() if run_manager else None,
            **kwargs,
        )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """모델의 출력을 스트리밍합니다.

        Args:
            messages: 생성할 메시지.
            stop: 생성 시 사용할 선택적 중단 단어 리스트.
            run_manager: 이 호출에 사용할 선택적 콜백 매니저.
            **kwargs: 모델에 전달할 추가 키워드 인자.

        Yields:
            채팅 생성 청크.
        """
        raise NotImplementedError

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """모델의 출력을 스트리밍합니다.

        Args:
            messages: 생성할 메시지.
            stop: 생성 시 사용할 선택적 중단 단어 리스트.
            run_manager: 이 호출에 사용할 선택적 콜백 매니저.
            **kwargs: 모델에 전달할 추가 키워드 인자.

        Yields:
            채팅 생성 청크.
        """
        iterator = await run_in_executor(
            None,
            self._stream,
            messages,
            stop,
            run_manager.get_sync() if run_manager else None,
            **kwargs,
        )
        done = object()
        while True:
            item = await run_in_executor(
                None,
                next,
                iterator,
                done,
            )
            if item is done:
                break
            yield item  # type: ignore[misc]

    async def _call_async(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> BaseMessage:
        result = await self.agenerate(
            [messages], stop=stop, callbacks=callbacks, **kwargs
        )
        generation = result.generations[0][0]
        if isinstance(generation, ChatGeneration):
            return generation.message
        msg = "Unexpected generation type"
        raise ValueError(msg)

    @property
    @abstractmethod
    def _llm_type(self) -> str:
        """채팅 모델의 유형을 반환합니다."""

    @override
    def dict(self, **kwargs: Any) -> dict:
        """LLM의 딕셔너리를 반환합니다."""
        starter_dict = dict(self._identifying_params)
        starter_dict["_type"] = self._llm_type
        return starter_dict

    def bind_tools(
        self,
        tools: Sequence[
            typing.Dict[str, Any] | type | Callable | BaseTool  # noqa: UP006
        ],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """모델에 도구를 바인딩합니다.

        Args:
            tools: 모델에 바인딩할 도구의 시퀀스.
            tool_choice: 사용할 도구. "any"인 경우 모든 도구를 사용할 수 있습니다.

        Returns:
            메시지를 반환하는 Runnable.

        """
        raise NotImplementedError

    def with_structured_output(
        self,
        schema: typing.Dict | type,  # noqa: UP006
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, typing.Dict | BaseModel]:  # noqa: UP006
        """주어진 스키마와 일치하도록 포맷된 출력을 반환하는 모델 래퍼.

        Args:
            schema: 출력 스키마. 다음과 같이 전달할 수 있습니다:

                - OpenAI 함수/도구 스키마,
                - JSON 스키마,
                - `TypedDict` 클래스,
                - 또는 Pydantic 클래스.

                `schema`가 Pydantic 클래스인 경우 모델 출력은 해당 클래스의
                Pydantic 인스턴스가 되며, 모델이 생성한 필드는 Pydantic 클래스에 의해
                검증됩니다. 그렇지 않으면 모델 출력은 dict가 되며 검증되지 않습니다.

                Pydantic 또는 `TypedDict` 클래스를 지정할 때 스키마 필드의 타입과
                설명을 올바르게 지정하는 방법에 대한 자세한 내용은
                `langchain_core.utils.function_calling.convert_to_openai_tool`을 참조하세요.

            include_raw:
                `False`인 경우 파싱된 구조화된 출력만 반환됩니다.
                모델 출력 파싱 중 오류가 발생하면 예외가 발생합니다. `True`인 경우
                원시 모델 응답(`BaseMessage`)과 파싱된 모델 응답이 모두 반환됩니다.
                출력 파싱 중 오류가 발생하면 포착되어 함께 반환됩니다.

                최종 출력은 항상 `'raw'`, `'parsed'`, `'parsing_error'` 키를 가진 `dict`입니다.

        Raises:
            ValueError: 지원되지 않는 `kwargs`가 있는 경우.
            NotImplementedError: 모델이 `with_structured_output()`을 구현하지 않은 경우.

        Returns:
            `langchain_core.language_models.chat.BaseChatModel`과 동일한 입력을 받는 `Runnable`.
                `include_raw`가 `False`이고 `schema`가 Pydantic 클래스인 경우,
                `Runnable`은 `schema`의 인스턴스(즉, Pydantic 객체)를 출력합니다.
                그렇지 않고 `include_raw`가 `False`인 경우 `Runnable`은 `dict`를 출력합니다.

                `include_raw`가 `True`인 경우, `Runnable`은 다음 키를 가진 `dict`를 출력합니다:

                - `'raw'`: `BaseMessage`
                - `'parsed'`: 파싱 오류가 발생한 경우 `None`, 그렇지 않으면 위에서 설명한 대로
                    `schema`에 따라 타입이 결정됩니다.
                - `'parsing_error'`: `BaseException | None`

        Example: Pydantic 스키마 (`include_raw=False`):

        ```python
        from pydantic import BaseModel


        class AnswerWithJustification(BaseModel):
            '''An answer to the user question along with justification for the answer.'''

            answer: str
            justification: str


        model = ChatModel(model="model-name", temperature=0)
        structured_model = model.with_structured_output(AnswerWithJustification)

        structured_model.invoke(
            "What weighs more a pound of bricks or a pound of feathers"
        )

        # -> AnswerWithJustification(
        #     answer='They weigh the same',
        #     justification='Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ.'
        # )
        ```

        Example: Pydantic 스키마 (`include_raw=True`):

        ```python
        from pydantic import BaseModel


        class AnswerWithJustification(BaseModel):
            '''An answer to the user question along with justification for the answer.'''

            answer: str
            justification: str


        model = ChatModel(model="model-name", temperature=0)
        structured_model = model.with_structured_output(
            AnswerWithJustification, include_raw=True
        )

        structured_model.invoke(
            "What weighs more a pound of bricks or a pound of feathers"
        )
        # -> {
        #     'raw': AIMessage(content='', additional_kwargs={'tool_calls': [{'id': 'call_Ao02pnFYXD6GN1yzc0uXPsvF', 'function': {'arguments': '{"answer":"They weigh the same.","justification":"Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ."}', 'name': 'AnswerWithJustification'}, 'type': 'function'}]}),
        #     'parsed': AnswerWithJustification(answer='They weigh the same.', justification='Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume or density of the objects may differ.'),
        #     'parsing_error': None
        # }
        ```

        Example: `dict` 스키마 (`include_raw=False`):

        ```python
        from pydantic import BaseModel
        from langchain_core.utils.function_calling import convert_to_openai_tool


        class AnswerWithJustification(BaseModel):
            '''An answer to the user question along with justification for the answer.'''

            answer: str
            justification: str


        dict_schema = convert_to_openai_tool(AnswerWithJustification)
        model = ChatModel(model="model-name", temperature=0)
        structured_model = model.with_structured_output(dict_schema)

        structured_model.invoke(
            "What weighs more a pound of bricks or a pound of feathers"
        )
        # -> {
        #     'answer': 'They weigh the same',
        #     'justification': 'Both a pound of bricks and a pound of feathers weigh one pound. The weight is the same, but the volume and density of the two substances differ.'
        # }
        ```

        !!! warning "버전 0.2.26에서 동작 변경됨"
            TypedDict 클래스 지원이 추가되었습니다.

        """  # noqa: E501
        _ = kwargs.pop("method", None)
        _ = kwargs.pop("strict", None)
        if kwargs:
            msg = f"Received unsupported arguments {kwargs}"
            raise ValueError(msg)

        if type(self).bind_tools is BaseChatModel.bind_tools:
            msg = "with_structured_output is not implemented for this model."
            raise NotImplementedError(msg)

        llm = self.bind_tools(
            [schema],
            tool_choice="any",
            ls_structured_output_format={
                "kwargs": {"method": "function_calling"},
                "schema": schema,
            },
        )
        if isinstance(schema, type) and is_basemodel_subclass(schema):
            output_parser: OutputParserLike = PydanticToolsParser(
                tools=[cast("TypeBaseModel", schema)], first_tool_only=True
            )
        else:
            key_name = convert_to_openai_tool(schema)["function"]["name"]
            output_parser = JsonOutputKeyToolsParser(
                key_name=key_name, first_tool_only=True
            )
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


class SimpleChatModel(BaseChatModel):
    """채팅 모델이 상속할 수 있는 단순화된 구현.

    !!! note
        이 구현은 주로 하위 호환성을 위해 존재합니다. 새로운
        구현의 경우 `BaseChatModel`을 직접 사용하세요.

    """

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        output_str = self._call(messages, stop=stop, run_manager=run_manager, **kwargs)
        message = AIMessage(content=output_str)
        generation = ChatGeneration(message=message)
        return ChatResult(generations=[generation])

    @abstractmethod
    def _call(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        """더 간단한 인터페이스."""

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return await run_in_executor(
            None,
            self._generate,
            messages,
            stop=stop,
            run_manager=run_manager.get_sync() if run_manager else None,
            **kwargs,
        )


def _gen_info_and_msg_metadata(
    generation: ChatGeneration | ChatGenerationChunk,
) -> dict:
    return {
        **(generation.generation_info or {}),
        **generation.message.response_metadata,
    }


def _cleanup_llm_representation(serialized: Any, depth: int) -> None:
    """직렬화된 객체에서 직렬화할 수 없는 객체를 제거합니다."""
    if depth > 100:  # 병리학적 경우에는 처리하지 않습니다
        return

    if not isinstance(serialized, dict):
        return

    if (
        "type" in serialized
        and serialized["type"] == "not_implemented"
        and "repr" in serialized
    ):
        del serialized["repr"]

    if "graph" in serialized:
        del serialized["graph"]

    if "kwargs" in serialized:
        kwargs = serialized["kwargs"]

        for value in kwargs.values():
            _cleanup_llm_representation(value, depth + 1)
