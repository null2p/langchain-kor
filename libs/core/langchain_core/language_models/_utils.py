import re
from collections.abc import Sequence
from typing import (
    TYPE_CHECKING,
    Literal,
    TypedDict,
    TypeVar,
)

if TYPE_CHECKING:
    from langchain_core.messages import BaseMessage
from langchain_core.messages.content import (
    ContentBlock,
)


def is_openai_data_block(
    block: dict, filter_: Literal["image", "audio", "file"] | None = None
) -> bool:
    """블록이 OpenAI Chat Completions 형식의 멀티모달 데이터를 포함하는지 확인합니다.

    데이터 및 ID 스타일 블록을 모두 지원합니다 (예: `'file_data'` 및 `'file_id'`)

    추가 키가 있는 경우, 필수 키가 있고 유효한 한 무시되며 결과에 영향을 주지 않습니다.

    Args:
        block: 확인할 콘텐츠 블록입니다.
        filter_: 제공된 경우, 이 특정 타입과 일치하는 블록에 대해서만 `True`를 반환합니다.
            - "image": image_url 블록만 일치
            - "audio": input_audio 블록만 일치
            - "file": 파일 블록만 일치
            `None`인 경우, 모든 유효한 OpenAI 데이터 블록 타입과 일치합니다. 즉, 블록에
            유효한 OpenAI 데이터 타입이 있지만 filter_가 다른 타입으로 설정된 경우 이
            함수는 `False`를 반환합니다.

    Returns:
        블록이 유효한 OpenAI 데이터 블록이고 filter_와 일치하면 (제공된 경우)
        `True`를 반환합니다.

    """
    if block.get("type") == "image_url":
        if filter_ is not None and filter_ != "image":
            return False
        if (
            (set(block.keys()) <= {"type", "image_url", "detail"})
            and (image_url := block.get("image_url"))
            and isinstance(image_url, dict)
        ):
            url = image_url.get("url")
            if isinstance(url, str):
                # Required per OpenAI spec
                return True
            # Ignore `'detail'` since it's optional and specific to OpenAI

    elif block.get("type") == "input_audio":
        if filter_ is not None and filter_ != "audio":
            return False
        if (audio := block.get("input_audio")) and isinstance(audio, dict):
            audio_data = audio.get("data")
            audio_format = audio.get("format")
            # Both required per OpenAI spec
            if isinstance(audio_data, str) and isinstance(audio_format, str):
                return True

    elif block.get("type") == "file":
        if filter_ is not None and filter_ != "file":
            return False
        if (file := block.get("file")) and isinstance(file, dict):
            file_data = file.get("file_data")
            file_id = file.get("file_id")
            # Files can be either base64-encoded or pre-uploaded with an ID
            if isinstance(file_data, str) or isinstance(file_id, str):
                return True

    else:
        return False

    # Has no `'type'` key
    return False


class ParsedDataUri(TypedDict):
    source_type: Literal["base64"]
    data: str
    mime_type: str


def _parse_data_uri(uri: str) -> ParsedDataUri | None:
    """데이터 URI를 구성 요소로 파싱합니다.

    파싱에 실패하면 `None`을 반환합니다. MIME 타입이나 데이터가 없으면 `None`을
    반환합니다.

    Example:
        ```python
        data_uri = "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
        parsed = _parse_data_uri(data_uri)

        assert parsed == {
            "source_type": "base64",
            "mime_type": "image/jpeg",
            "data": "/9j/4AAQSkZJRg...",
        }
        ```
    """
    regex = r"^data:(?P<mime_type>[^;]+);base64,(?P<data>.+)$"
    match = re.match(regex, uri)
    if match is None:
        return None

    mime_type = match.group("mime_type")
    data = match.group("data")
    if not mime_type or not data:
        return None

    return {
        "source_type": "base64",
        "data": data,
        "mime_type": mime_type,
    }


def _normalize_messages(
    messages: Sequence["BaseMessage"],
) -> list["BaseMessage"]:
    """메시지 형식을 LangChain v1 표준 콘텐츠 블록으로 정규화합니다.

    채팅 모델은 이미 다음을 지원합니다:
    - OpenAI Chat Completions 형식의 이미지
        이들은 변경되지 않고 그대로 전달됩니다
    - LangChain v1 표준 콘텐츠 블록

    이 함수는 다음에 대한 지원을 확장합니다:
    - OpenAI Chat Completions 형식의 `[Audio](https://platform.openai.com/docs/api-reference/chat/create)` 및
        `[file](https://platform.openai.com/docs/api-reference/files)` 데이터
        - 이미지는 기술적으로 지원되지만 채팅 모델이 직접 처리할 것으로 예상합니다;
            이는 향후 변경될 수 있습니다
    - 하위 호환성을 위한 LangChain v0 표준 콘텐츠 블록

    !!! warning "1.0.0에서 동작이 변경되었습니다"
        이전 버전에서는 이 함수가 LangChain v0 형식의 메시지를 반환했습니다.
        이제는 LangChain v1 형식의 메시지를 반환하며, 업그레이드된 채팅 모델은
        메시지 히스토리를 다시 전달할 때 이를 받기를 기대합니다. 하위 호환성을 위해
        이 함수는 v0 메시지 콘텐츠를 v1 형식으로 변환합니다.

    ??? note "v0 콘텐츠 블록 스키마"

        `URLContentBlock`:

        ```python
        {
            mime_type: NotRequired[str]
            type: Literal['image', 'audio', 'file'],
            source_type: Literal['url'],
            url: str,
        }
        ```

        `Base64ContentBlock`:

        ```python
        {
            mime_type: NotRequired[str]
            type: Literal['image', 'audio', 'file'],
            source_type: Literal['base64'],
            data: str,
        }
        ```

        `IDContentBlock`:

        (실제로는 사용되지 않았습니다)

        ```python
        {
            type: Literal["image", "audio", "file"],
            source_type: Literal["id"],
            id: str,
        }
        ```

        `PlainTextContentBlock`:

        ```python
        {
            mime_type: NotRequired[str]
            type: Literal['file'],
            source_type: Literal['text'],
            url: str,
        }
        ```

    v1 메시지가 전달되면 그대로 반환되므로, 안전을 위해 항상 v1 메시지를 이 함수에
    전달할 수 있습니다.

    참고로, 다음은 우리가 기대하는 OpenAI Chat Completions 스키마입니다:

    Chat Completions 이미지. URL 기반 또는 base64 인코딩 가능. MIME 타입 png,
    jpeg/jpg, webp, static gif를 지원합니다:
    {
        "type": Literal['image_url'],
        "image_url": {
            "url": Union["data:$MIME_TYPE;base64,$BASE64_ENCODED_IMAGE", "$IMAGE_URL"],
            "detail": Literal['low', 'high', 'auto'] = 'auto',  # OpenAI에서 지원
        }
    }

    Chat Completions 오디오:
    {
        "type": Literal['input_audio'],
        "input_audio": {
            "format": Literal['wav', 'mp3'],
            "data": str = "$BASE64_ENCODED_AUDIO",
        },
    }

    Chat Completions 파일: base64 또는 사전 업로드된 파일 ID
    {
        "type": Literal['file'],
        "file": Union[
            {
                "filename": str | None = "$FILENAME",
                "file_data": str = "$BASE64_ENCODED_FILE",
            },
            {
                "file_id": str = "$FILE_ID",  # OpenAI에 사전 업로드된 파일용
            },
        ],
    }

    """
    from langchain_core.messages.block_translators.langchain_v0 import (  # noqa: PLC0415
        _convert_legacy_v0_content_block_to_v1,
    )
    from langchain_core.messages.block_translators.openai import (  # noqa: PLC0415
        _convert_openai_format_to_data_block,
    )

    formatted_messages = []
    for message in messages:
        # We preserve input messages - the caller may reuse them elsewhere and expects
        # them to remain unchanged. We only create a copy if we need to translate.
        formatted_message = message

        if isinstance(message.content, list):
            for idx, block in enumerate(message.content):
                # OpenAI Chat Completions multimodal data blocks to v1 standard
                if (
                    isinstance(block, dict)
                    and block.get("type") in {"input_audio", "file"}
                    # Discriminate between OpenAI/LC format since they share `'type'`
                    and is_openai_data_block(block)
                ):
                    formatted_message = _ensure_message_copy(message, formatted_message)

                    converted_block = _convert_openai_format_to_data_block(block)
                    _update_content_block(formatted_message, idx, converted_block)

                # Convert multimodal LangChain v0 to v1 standard content blocks
                elif (
                    isinstance(block, dict)
                    and block.get("type")
                    in {
                        "image",
                        "audio",
                        "file",
                    }
                    and block.get("source_type")  # v1 doesn't have `source_type`
                    in {
                        "url",
                        "base64",
                        "id",
                        "text",
                    }
                ):
                    formatted_message = _ensure_message_copy(message, formatted_message)

                    converted_block = _convert_legacy_v0_content_block_to_v1(block)
                    _update_content_block(formatted_message, idx, converted_block)
                    continue

                # else, pass through blocks that look like they have v1 format unchanged

        formatted_messages.append(formatted_message)

    return formatted_messages


T = TypeVar("T", bound="BaseMessage")


def _ensure_message_copy(message: T, formatted_message: T) -> T:
    """아직 복사되지 않은 경우 메시지의 복사본을 생성합니다."""
    if formatted_message is message:
        formatted_message = message.model_copy()
        # Shallow-copy content list to allow modifications
        formatted_message.content = list(formatted_message.content)
    return formatted_message


def _update_content_block(
    formatted_message: "BaseMessage", idx: int, new_block: ContentBlock | dict
) -> None:
    """주어진 인덱스의 콘텐츠 블록을 업데이트하며 타입 문제를 처리합니다."""
    # Type ignore needed because:
    # - `BaseMessage.content` is typed as `Union[str, list[Union[str, dict]]]`
    # - When content is str, indexing fails (index error)
    # - When content is list, the items are `Union[str, dict]` but we're assigning
    #   `Union[ContentBlock, dict]` where ContentBlock is richer than dict
    # - This is safe because we only call this when we've verified content is a list and
    #   we're doing content block conversions
    formatted_message.content[idx] = new_block  # type: ignore[index, assignment]


def _update_message_content_to_blocks(message: T, output_version: str) -> T:
    return message.model_copy(
        update={
            "content": message.content_blocks,
            "response_metadata": {
                **message.response_metadata,
                "output_version": output_version,
            },
        }
    )
