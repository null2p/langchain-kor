"""대형 언어 모델 입출력을 위한 표준 멀티모달 콘텐츠 블록.

!!! warning
    이 모듈은 활발히 개발 중입니다. API가 불안정하며 향후 릴리스에서
    변경될 수 있습니다.

이 모듈은 LLM에 대한 입력 및 출력을 나타내기 위한 표준화된 데이터 구조를
제공합니다. 핵심 추상화는 `TypedDict`인 **Content Block**입니다.

**근거**

서로 다른 LLM 제공자는 별개의 호환되지 않는 API 스키마를 사용합니다.
이 모듈은 이러한 상호 작용을 용이하게 하기 위해 통합된 제공자 중립적 형식을
제공합니다. 모델로 또는 모델로부터의 메시지는 단순히 콘텐츠 블록의 리스트이며,
단일 순서 시퀀스에서 텍스트, 이미지 및 기타 콘텐츠를 자연스럽게 인터리브할 수
있습니다.

특정 제공자를 위한 어댑터는 이 표준 블록 리스트를 해당 API에서 요구하는 형식으로
변환하는 역할을 담당합니다.

**확장성**

표준 블록에 **아직 매핑되지 않은** 데이터는 `NonStandardContentBlock`을 사용하여
나타낼 수 있으며, 이를 통해 타입 검사 및 검증의 이점을 잃지 않고 제공자별 데이터를
포함할 수 있습니다.

또한 표준 블록 **내의** 제공자별 필드는 기본적으로 각 블록의 `extras` 필드에서
완전히 지원됩니다. 이를 통해 표준 구조를 깨지 않고 추가 메타데이터를 포함할 수
있습니다.

!!! warning
    제공자별 데이터에 `extras` 필드를 과도하게 의존하지 마세요! 이 필드는
    PEP 728로 이동함에 따라 향후 릴리스에서 사용 중단될 예정입니다.

!!! note
    [PEP 728](https://peps.python.org/pep-0728/)이 널리 채택되면
    Content Block에 매개변수로 `extra_items=Any`를 추가할 것입니다. 이는 타입
    검사기에 `extras` 필드 외부에서 제공자별 추가 필드가 허용됨을 나타내며,
    이것이 제공자별 메타데이터를 추가하는 새로운 표준 접근 방식이 될 것입니다.

    ??? note

        **Example with PEP 728 provider-specific fields:**

        ```python
        # Content block definition
        # NOTE: `extra_items=Any`
        class TextContentBlock(TypedDict, extra_items=Any):
            type: Literal["text"]
            id: NotRequired[str]
            text: str
            annotations: NotRequired[list[Annotation]]
            index: NotRequired[int]
        ```

        ```python
        from langchain_core.messages.content import TextContentBlock

        # Create a text content block with provider-specific fields
        my_block: TextContentBlock = {
            # Add required fields
            "type": "text",
            "text": "Hello, world!",
            # Additional fields not specified in the TypedDict
            # These are valid with PEP 728 and are typed as Any
            "openai_metadata": {"model": "gpt-4", "temperature": 0.7},
            "anthropic_usage": {"input_tokens": 10, "output_tokens": 20},
            "custom_field": "any value",
        }

        # Mutating an existing block to add provider-specific fields
        openai_data = my_block["openai_metadata"]  # Type: Any
        ```

        PEP 728은 아직 이를 지원하지 않는 타입 체커의 경고를 억제하기 위해
        `# type: ignore[call-arg]` 주석으로 활성화됩니다. 이 기능은 Python 3.13+
        에서 올바르게 작동하며 에코시스템이 따라잡으면 완전히 지원될 것입니다.

**주요 블록 타입**

이 모듈은 다음을 포함한 여러 유형의 콘텐츠 블록을 정의합니다:

- `TextContentBlock`: 표준 텍스트 출력입니다.
- `Citation`: 텍스트 출력을 소스 문서에 연결하는 주석입니다.
- `ToolCall`: 함수 호출을 위한 블록입니다.
- `ReasoningContentBlock`: 모델의 사고 과정을 캡처합니다.
- 멀티모달 데이터:
    - `ImageContentBlock`
    - `AudioContentBlock`
    - `VideoContentBlock`
    - `PlainTextContentBlock` (예: .txt 또는 .md 파일)
    - `FileContentBlock` (예: PDF 등)

**사용 예제**

```python
# 직접 생성:
from langchain_core.messages.content import TextContentBlock, ImageContentBlock

multimodal_message: AIMessage(
    content_blocks=[
        TextContentBlock(type="text", text="What is shown in this image?"),
        ImageContentBlock(
            type="image",
            url="https://www.langchain.com/images/brand/langchain_logo_text_w_white.png",
            mime_type="image/png",
        ),
    ]
)

# 팩토리 함수 사용:
from langchain_core.messages.content import create_text_block, create_image_block

multimodal_message: AIMessage(
    content=[
        create_text_block("What is shown in this image?"),
        create_image_block(
            url="https://www.langchain.com/images/brand/langchain_logo_text_w_white.png",
            mime_type="image/png",
        ),
    ]
)
```

팩토리 함수는 다음과 같은 이점을 제공합니다:
- 자동 ID 생성 (제공되지 않은 경우)
- `type` 필드를 수동으로 지정할 필요 없음
"""

from typing import Any, Literal, get_args, get_type_hints

from typing_extensions import NotRequired, TypedDict

from langchain_core.utils.utils import ensure_id


class Citation(TypedDict):
    """문서의 데이터를 인용하기 위한 주석입니다.

    !!! note
        `start`/`end` 인덱스는 소스 텍스트가 아니라 **응답 텍스트**를 참조합니다.
        즉, 인덱스는 원본 문서(`url`에 지정된)가 아니라 모델의 응답에 상대적입니다.

    !!! note "팩토리 함수"
        `create_citation`은 `Citation`을 생성하는 팩토리로도 사용할 수 있습니다.
        이점은 다음과 같습니다:

        * 자동 ID 생성 (제공되지 않은 경우)
        * 생성 시 필수 인자가 엄격하게 검증됨

    """

    type: Literal["citation"]
    """콘텐츠 블록의 타입입니다. 구분에 사용됩니다."""

    id: NotRequired[str]
    """콘텐츠 블록 식별자입니다.

    다음 중 하나입니다:

    - 제공자에 의해 생성됨 (예: OpenAI의 파일 ID)
    - 생성 시 LangChain에 의해 생성됨 (`'lc_'` 접두사가 붙은 `UUID4`)

    """

    url: NotRequired[str]
    """문서 소스의 URL입니다."""

    title: NotRequired[str]
    """소스 문서 제목입니다.

    예를 들어, 웹 페이지의 페이지 제목 또는 논문의 제목입니다.
    """

    start_index: NotRequired[int]
    """**응답 텍스트**(`TextContentBlock.text`)의 시작 인덱스입니다."""

    end_index: NotRequired[int]
    """**응답 텍스트**(`TextContentBlock.text`)의 종료 인덱스입니다."""

    cited_text: NotRequired[str]
    """인용되는 소스 텍스트의 발췌입니다."""

    # NOTE: `text_start_index` 및 `text_end_index`와 같은 원시 문서 텍스트에 대한
    # 범위는 현재 어떤 제공자도 지원하지 않으므로 포함하지 않습니다.
    # `cited_text`가 대부분의 사용 사례에 충분해야 한다고 생각되며, 파일 형식이나
    # 인코딩 방식에 관계없이 원시 문서 텍스트에서 범위를 안정적으로 추출하기 어렵습니다.

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다."""


class NonStandardAnnotation(TypedDict):
    """제공자별 주석 형식입니다."""

    type: Literal["non_standard_annotation"]
    """콘텐츠 블록의 타입입니다. 구분에 사용됩니다."""

    id: NotRequired[str]
    """콘텐츠 블록 식별자입니다.

    다음 중 하나입니다:

    - 제공자에 의해 생성됨 (예: OpenAI의 파일 ID)
    - 생성 시 LangChain에 의해 생성됨 (`'lc_'` 접두사가 붙은 `UUID4`)

    """

    value: dict[str, Any]
    """제공자별 주석 데이터입니다."""


Annotation = Citation | NonStandardAnnotation
"""정의된 모든 `Annotation` 타입의 합집합입니다."""


class TextContentBlock(TypedDict):
    """LLM의 텍스트 출력입니다.

    일반적으로 언어 모델의 응답이나 사용자 메시지의 텍스트와 같은 메시지의 주요
    텍스트 콘텐츠를 나타냅니다.

    !!! note "팩토리 함수"
        `create_text_block`은 `TextContentBlock`을 생성하는 팩토리로도 사용할 수
        있습니다. 이점은 다음과 같습니다:

        * 자동 ID 생성 (제공되지 않은 경우)
        * 생성 시 필수 인자가 엄격하게 검증됨

    """

    type: Literal["text"]
    """콘텐츠 블록의 타입입니다. 구분에 사용됩니다."""

    id: NotRequired[str]
    """콘텐츠 블록 식별자입니다.

    다음 중 하나입니다:

    - 제공자에 의해 생성됨 (예: OpenAI의 파일 ID)
    - 생성 시 LangChain에 의해 생성됨 (`'lc_'` 접두사가 붙은 `UUID4`)

    """

    text: str
    """블록 텍스트입니다."""

    annotations: NotRequired[list[Annotation]]
    """`Citation` 및 기타 주석입니다."""

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다."""


class ToolCall(TypedDict):
    """AI의 도구 호출 요청을 나타냅니다.

    Example:
        ```python
        {"name": "foo", "args": {"a": 1}, "id": "123"}
        ```

        이것은 인자 {"a": 1}과 식별자 "123"으로 "foo"라는 이름의 도구를 호출하는
        요청을 나타냅니다.

    !!! note "팩토리 함수"
        `create_tool_call`은 `ToolCall`을 생성하는 팩토리로도 사용할 수 있습니다.
        이점은 다음과 같습니다:

        * 자동 ID 생성 (제공되지 않은 경우)
        * 생성 시 필수 인자가 엄격하게 검증됨

    """

    type: Literal["tool_call"]
    """구분에 사용됩니다."""

    id: str | None
    """도구 호출과 연관된 식별자입니다.

    여러 동시 도구 호출이 이루어질 때 이벤트에서 도구 호출 요청을 도구 호출
    결과와 연결하는 데 식별자가 필요합니다.

    """
    # TODO: Consider making this NotRequired[str] in the future.

    name: str
    """호출할 도구의 이름입니다."""

    args: dict[str, Any]
    """도구 호출에 대한 인자입니다."""

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다."""


class ToolCallChunk(TypedDict):
    """도구 호출의 청크입니다 (스트리밍 중에 생성됨).

    `ToolCallChunks`를 병합할 때 (예: `AIMessageChunk.__add__`를 통해),
    모든 문자열 속성이 연결됩니다. 청크는 `index` 값이 같고 `None`이 아닌 경우에만
    병합됩니다.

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

    # TODO: Consider making fields NotRequired[str] in the future.

    type: Literal["tool_call_chunk"]
    """직렬화에 사용됩니다."""

    id: str | None
    """도구 호출과 연관된 식별자입니다.

    여러 동시 도구 호출이 이루어질 때 이벤트에서 도구 호출 요청을 도구 호출
    결과와 연결하는 데 식별자가 필요합니다.

    """

    name: str | None
    """호출할 도구의 이름입니다."""

    args: str | None
    """도구 호출에 대한 인자입니다."""

    index: NotRequired[int | str]
    """시퀀스에서 도구 호출의 인덱스입니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다."""


class InvalidToolCall(TypedDict):
    """LLM이 만든 오류를 허용합니다.

    여기서 생성 중에 발생한 오류를 표시하기 위해 `error` 키를 추가합니다
    (예: 잘못된 JSON 인자).

    """

    # TODO: Consider making fields NotRequired[str] in the future.

    type: Literal["invalid_tool_call"]
    """구분에 사용됩니다."""

    id: str | None
    """도구 호출과 연관된 식별자입니다.

    여러 동시 도구 호출이 이루어질 때 이벤트에서 도구 호출 요청을 도구 호출
    결과와 연결하는 데 식별자가 필요합니다.

    """

    name: str | None
    """호출할 도구의 이름입니다."""

    args: str | None
    """도구 호출에 대한 인자입니다."""

    error: str | None
    """도구 호출과 관련된 에러 메시지입니다."""

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다."""


class ServerToolCall(TypedDict):
    """서버 측에서 실행되는 도구 호출입니다.

    예: 코드 실행, 웹 검색 등.
    """

    type: Literal["server_tool_call"]
    """구분에 사용됩니다."""

    id: str
    """도구 호출과 연관된 식별자입니다."""

    name: str
    """호출할 도구의 이름입니다."""

    args: dict[str, Any]
    """도구 호출에 대한 인자입니다."""

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다."""


class ServerToolCallChunk(TypedDict):
    """서버 측 도구 호출의 청크입니다 (스트리밍 중에 생성됨)."""

    type: Literal["server_tool_call_chunk"]
    """구분에 사용됩니다."""

    name: NotRequired[str]
    """호출할 도구의 이름입니다."""

    args: NotRequired[str]
    """도구 호출 인자의 JSON 부분 문자열입니다."""

    id: NotRequired[str]
    """도구 호출과 연관된 식별자입니다."""

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다."""


class ServerToolResult(TypedDict):
    """서버 측 도구 호출의 결과입니다."""

    type: Literal["server_tool_result"]
    """구분에 사용됩니다."""

    id: NotRequired[str]
    """서버 도구 결과와 연관된 식별자입니다."""

    tool_call_id: str
    """대응하는 서버 도구 호출의 ID입니다."""

    status: Literal["success", "error"]
    """서버 측 도구의 실행 상태입니다."""

    output: NotRequired[Any]
    """실행된 도구의 출력입니다."""

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다."""


class ReasoningContentBlock(TypedDict):
    """LLM의 추론 출력입니다.

    !!! note "팩토리 함수"
        `create_reasoning_block`은 `ReasoningContentBlock`을 생성하는 팩토리로도
        사용할 수 있습니다. 이점은 다음과 같습니다:

        * 자동 ID 생성 (제공되지 않은 경우)
        * 생성 시 필수 인자가 엄격하게 검증됨

    """

    type: Literal["reasoning"]
    """콘텐츠 블록의 타입입니다. 구분에 사용됩니다."""

    id: NotRequired[str]
    """콘텐츠 블록 식별자입니다.

    다음 중 하나입니다:

    - 제공자에 의해 생성됨 (예: OpenAI의 파일 ID)
    - 생성 시 LangChain에 의해 생성됨 (`'lc_'` 접두사가 붙은 `UUID4`)

    """

    reasoning: NotRequired[str]
    """추론 텍스트입니다.

    사고 요약 또는 원시 추론 텍스트 자체입니다. 이는 종종 모델의 응답에서
    `<think>` 태그로부터 파싱됩니다.

    """

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다."""


# Note: `title` and `context` are fields that could be used to provide additional
# information about the file, such as a description or summary of its content.
# E.g. with Claude, you can provide a context for a file which is passed to the model.
class ImageContentBlock(TypedDict):
    """이미지 데이터입니다.

    !!! note "팩토리 함수"
        `create_image_block`은 `ImageContentBlock`을 생성하는 팩토리로도 사용할 수
        있습니다. 이점은 다음과 같습니다:

        * 자동 ID 생성 (제공되지 않은 경우)
        * 생성 시 필수 인자가 엄격하게 검증됨

    """

    type: Literal["image"]
    """콘텐츠 블록의 타입입니다. 구분에 사용됩니다."""

    id: NotRequired[str]
    """콘텐츠 블록 식별자입니다.

    다음 중 하나입니다:

    - 제공자에 의해 생성됨 (예: OpenAI의 파일 ID)
    - 생성 시 LangChain에 의해 생성됨 (`'lc_'` 접두사가 붙은 `UUID4`)

    """

    file_id: NotRequired[str]
    """이미지 파일의 ID입니다. 예: 파일 저장 시스템에서 제공됨."""

    mime_type: NotRequired[str]
    """이미지의 MIME 타입입니다. base64에 필수입니다.

    [IANA의 예제](https://www.iana.org/assignments/media-types/media-types.xhtml#image)

    """

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    url: NotRequired[str]
    """이미지의 URL입니다."""

    base64: NotRequired[str]
    """base64 문자열로 된 데이터입니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다. 이미지 데이터 자체에는 사용하지 않아야 합니다."""


class VideoContentBlock(TypedDict):
    """비디오 데이터입니다.

    !!! note "팩토리 함수"
        `create_video_block`은 `VideoContentBlock`을 생성하는 팩토리로도 사용할 수
        있습니다. 이점은 다음과 같습니다:

        * 자동 ID 생성 (제공되지 않은 경우)
        * 생성 시 필수 인자가 엄격하게 검증됨

    """

    type: Literal["video"]
    """콘텐츠 블록의 타입입니다. 구분에 사용됩니다."""

    id: NotRequired[str]
    """콘텐츠 블록 식별자입니다.

    다음 중 하나입니다:

    - 제공자에 의해 생성됨 (예: OpenAI의 파일 ID)
    - 생성 시 LangChain에 의해 생성됨 (`'lc_'` 접두사가 붙은 `UUID4`)

    """

    file_id: NotRequired[str]
    """비디오 파일의 ID입니다. 예: 파일 저장 시스템에서 제공됨."""

    mime_type: NotRequired[str]
    """비디오의 MIME 타입입니다. base64에 필수입니다.

    [IANA의 예제](https://www.iana.org/assignments/media-types/media-types.xhtml#video)

    """

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    url: NotRequired[str]
    """비디오의 URL입니다."""

    base64: NotRequired[str]
    """base64 문자열로 된 데이터입니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다. 비디오 데이터 자체에는 사용하지 않아야 합니다."""


class AudioContentBlock(TypedDict):
    """오디오 데이터입니다.

    !!! note "팩토리 함수"
        `create_audio_block`은 `AudioContentBlock`을 생성하는 팩토리로도 사용할 수
        있습니다. 이점은 다음과 같습니다:
        * 자동 ID 생성 (제공되지 않은 경우)
        * 생성 시 필수 인자가 엄격하게 검증됨

    """

    type: Literal["audio"]
    """콘텐츠 블록의 타입입니다. 구분에 사용됩니다."""

    id: NotRequired[str]
    """콘텐츠 블록 식별자입니다.

    다음 중 하나입니다:

    - 제공자에 의해 생성됨 (예: OpenAI의 파일 ID)
    - 생성 시 LangChain에 의해 생성됨 (`'lc_'` 접두사가 붙은 `UUID4`)

    """

    file_id: NotRequired[str]
    """오디오 파일의 ID입니다. 예: 파일 저장 시스템에서 제공됨."""

    mime_type: NotRequired[str]
    """오디오의 MIME 타입입니다. base64에 필수입니다.

    [IANA의 예제](https://www.iana.org/assignments/media-types/media-types.xhtml#audio)

    """

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    url: NotRequired[str]
    """오디오의 URL입니다."""

    base64: NotRequired[str]
    """base64 문자열로 된 데이터입니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다. 오디오 데이터 자체에는 사용하지 않아야 합니다."""


class PlainTextContentBlock(TypedDict):
    """평문 데이터입니다 (예: 문서에서 추출됨).

    !!! note
        `PlainTextContentBlock`은 `langchain-core<1.0.0`에 존재했습니다. 이름은
        유지되었지만 구조는 크게 변경되었습니다. 구버전과 신버전 간에 공유되는
        키는 `type`과 `text`뿐이며, `type` 값은 `'text'`에서 `'text-plain'`으로
        변경되었습니다.

    !!! note
        제목과 컨텍스트는 모델에 전달될 수 있는 선택적 필드입니다. Anthropic
        [예제](https://docs.claude.com/en/docs/build-with-claude/citations#citable-vs-non-citable-content)를
        참조하세요.

    !!! note "팩토리 함수"
        `create_plaintext_block`은 `PlainTextContentBlock`을 생성하는 팩토리로도
        사용할 수 있습니다. 이점은 다음과 같습니다:

        * 자동 ID 생성 (제공되지 않은 경우)
        * 생성 시 필수 인자가 엄격하게 검증됨

    """

    type: Literal["text-plain"]
    """콘텐츠 블록의 타입입니다. 구분에 사용됩니다."""

    id: NotRequired[str]
    """콘텐츠 블록 식별자입니다.

    다음 중 하나입니다:

    - 제공자에 의해 생성됨 (예: OpenAI의 파일 ID)
    - 생성 시 LangChain에 의해 생성됨 (`'lc_'` 접두사가 붙은 `UUID4`)

    """

    file_id: NotRequired[str]
    """평문 파일의 ID입니다. 예: 파일 저장 시스템에서 제공됨."""

    mime_type: Literal["text/plain"]
    """파일의 MIME 타입입니다. base64에 필수입니다."""

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    url: NotRequired[str]
    """평문의 URL입니다."""

    base64: NotRequired[str]
    """base64 문자열로 된 데이터입니다."""

    text: NotRequired[str]
    """평문 콘텐츠입니다. 데이터가 base64로 제공되는 경우 선택 사항입니다."""

    title: NotRequired[str]
    """텍스트 데이터의 제목입니다. 예: 문서의 제목."""

    context: NotRequired[str]
    """텍스트의 컨텍스트입니다. 예: 텍스트 콘텐츠의 설명 또는 요약."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다. 데이터 자체에는 사용하지 않아야 합니다."""


class FileContentBlock(TypedDict):
    """다른 멀티모달 블록 타입에 맞지 않는 파일 데이터입니다.

    이 블록은 이미지, 오디오 또는 평문이 아닌 파일을 위한 것입니다. 예를 들어
    PDF, Word 문서 등에 사용할 수 있습니다.

    파일이 이미지, 오디오 또는 평문인 경우, 해당하는 콘텐츠 블록 타입을 사용해야
    합니다 (예: `ImageContentBlock`, `AudioContentBlock`, `PlainTextContentBlock`).

    !!! note "팩토리 함수"
        `create_file_block`은 `FileContentBlock`을 생성하는 팩토리로도 사용할 수
        있습니다. 이점은 다음과 같습니다:

        * 자동 ID 생성 (제공되지 않은 경우)
        * 생성 시 필수 인자가 엄격하게 검증됨

    """

    type: Literal["file"]
    """콘텐츠 블록의 타입입니다. 구분에 사용됩니다."""

    id: NotRequired[str]
    """콘텐츠 블록 식별자입니다.

    다음 중 하나입니다:

    - 제공자에 의해 생성됨 (예: OpenAI의 파일 ID)
    - 생성 시 LangChain에 의해 생성됨 (`'lc_'` 접두사가 붙은 `UUID4`)

    """

    file_id: NotRequired[str]
    """파일의 ID입니다. 예: 파일 저장 시스템에서 제공됨."""

    mime_type: NotRequired[str]
    """파일의 MIME 타입입니다. base64에 필수입니다.

    [IANA의 예제](https://www.iana.org/assignments/media-types/media-types.xhtml)

    """

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""

    url: NotRequired[str]
    """파일의 URL입니다."""

    base64: NotRequired[str]
    """base64 문자열로 된 데이터입니다."""

    extras: NotRequired[dict[str, Any]]
    """제공자별 메타데이터입니다. 파일 데이터 자체에는 사용하지 않아야 합니다."""


# Future modalities to consider:
# - 3D models
# - Tabular data


class NonStandardContentBlock(TypedDict):
    """제공자별 데이터입니다.

    이 블록은 아직 표준 타입이 없는 데이터를 포함합니다.

    이 블록의 목적은 단순히 제공자별 페이로드를 보관하는 것이어야 합니다.
    제공자의 비표준 출력에 추론 및 도구 호출이 포함되어 있다면, 해당 페이로드를
    파싱하고 대응하는 표준 `ReasoningContentBlock` 및 `ToolCalls`를 생성하는 것은
    어댑터의 역할이어야 합니다.

    제공자별 데이터는 `value` 필드에 포함되어야 하므로 `extras` 필드가 없습니다.

    !!! note "팩토리 함수"
        `create_non_standard_block`은 `NonStandardContentBlock`을 생성하는
        팩토리로도 사용할 수 있습니다. 이점은 다음과 같습니다:

        * 자동 ID 생성 (제공되지 않은 경우)
        * 생성 시 필수 인자가 엄격하게 검증됨

    """

    type: Literal["non_standard"]
    """콘텐츠 블록의 타입입니다. 구분에 사용됩니다."""

    id: NotRequired[str]
    """콘텐츠 블록 식별자입니다.

    다음 중 하나입니다:

    - 제공자에 의해 생성됨 (예: OpenAI의 파일 ID)
    - 생성 시 LangChain에 의해 생성됨 (`'lc_'` 접두사가 붙은 `UUID4`)

    """

    value: dict[str, Any]
    """제공자별 데이터입니다."""

    index: NotRequired[int | str]
    """집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다."""


# --- Aliases ---
DataContentBlock = (
    ImageContentBlock
    | VideoContentBlock
    | AudioContentBlock
    | PlainTextContentBlock
    | FileContentBlock
)
"""정의된 모든 멀티모달 데이터 `ContentBlock` 타입의 합집합입니다."""

ToolContentBlock = (
    ToolCall | ToolCallChunk | ServerToolCall | ServerToolCallChunk | ServerToolResult
)

ContentBlock = (
    TextContentBlock
    | InvalidToolCall
    | ReasoningContentBlock
    | NonStandardContentBlock
    | DataContentBlock
    | ToolContentBlock
)
"""정의된 모든 `ContentBlock` 타입 및 별칭의 합집합입니다."""


KNOWN_BLOCK_TYPES = {
    # Text output
    "text",
    "reasoning",
    # Tools
    "tool_call",
    "invalid_tool_call",
    "tool_call_chunk",
    # Multimodal data
    "image",
    "audio",
    "file",
    "text-plain",
    "video",
    # Server-side tool calls
    "server_tool_call",
    "server_tool_call_chunk",
    "server_tool_result",
    # Catch-all
    "non_standard",
    # citation and non_standard_annotation intentionally omitted
}
"""이것들은 `langchain-core>=1.0.0`에 알려진 블록 타입입니다.

블록의 타입이 이 집합에 없으면 제공자별로 간주됩니다.
"""


def _get_data_content_block_types() -> tuple[str, ...]:
    """DataContentBlock 합집합 멤버에서 타입 리터럴을 동적으로 가져옵니다.

    예제: ("image", "video", "audio", "text-plain", "file")

    구형 멀티모달 블록의 타입 리터럴은 신형 블록과 함께 사용됩니다.
    구체적으로 "image", "audio", "file"입니다.

    자세한 내용은 `language_models._utils`의 `_normalize_messages` docstring을
    참조하세요.
    """
    data_block_types = []

    for block_type in get_args(DataContentBlock):
        hints = get_type_hints(block_type)
        if "type" in hints:
            type_annotation = hints["type"]
            if hasattr(type_annotation, "__args__"):
                # This is a Literal type, get the literal value
                literal_value = type_annotation.__args__[0]
                data_block_types.append(literal_value)

    return tuple(data_block_types)


def is_data_content_block(block: dict) -> bool:
    """제공된 콘텐츠 블록이 데이터 콘텐츠 블록인지 확인합니다.

    v0(구형) 및 v1(신형) 멀티모달 데이터 블록 모두에 대해 True를 반환합니다.

    Args:
        block: 확인할 콘텐츠 블록입니다.

    Returns:
        콘텐츠 블록이 데이터 콘텐츠 블록이면 `True`, 그렇지 않으면 `False`입니다.

    """
    if block.get("type") not in _get_data_content_block_types():
        return False

    if any(key in block for key in ("url", "base64", "file_id", "text")):
        # Type is valid and at least one data field is present
        # (Accepts old-style image and audio URLContentBlock)

        # 'text' is checked to support v0 PlainTextContentBlock types
        # We must guard against new style TextContentBlock which also has 'text' `type`
        # by ensuring the presense of `source_type`
        if block["type"] == "text" and "source_type" not in block:  # noqa: SIM103  # This is more readable
            return False

        return True

    if "source_type" in block:
        # Old-style content blocks had possible types of 'image', 'audio', and 'file'
        # which is not captured in the prior check
        source_type = block["source_type"]
        if (source_type == "url" and "url" in block) or (
            source_type == "base64" and "data" in block
        ):
            return True
        if (source_type == "id" and "id" in block) or (
            source_type == "text" and "url" in block
        ):
            return True

    return False


def create_text_block(
    text: str,
    *,
    id: str | None = None,
    annotations: list[Annotation] | None = None,
    index: int | str | None = None,
    **kwargs: Any,
) -> TextContentBlock:
    """`TextContentBlock`을 생성합니다.

    Args:
        text: 블록의 텍스트 콘텐츠입니다.
        id: 콘텐츠 블록 식별자입니다. 제공되지 않으면 자동으로 생성됩니다.
        annotations: 텍스트에 대한 `Citation` 및 기타 주석입니다.
        index: 집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다.

    Returns:
        올바르게 포맷된 `TextContentBlock`입니다.

    !!! note
        `id`는 제공되지 않으면 자동으로 생성되며, LangChain이 생성한 ID임을
        나타내기 위해 `'lc_'` 접두사가 붙은 UUID4 형식을 사용합니다.

    """
    block = TextContentBlock(
        type="text",
        text=text,
        id=ensure_id(id),
    )
    if annotations is not None:
        block["annotations"] = annotations
    if index is not None:
        block["index"] = index

    extras = {k: v for k, v in kwargs.items() if v is not None}
    if extras:
        block["extras"] = extras

    return block


def create_image_block(
    *,
    url: str | None = None,
    base64: str | None = None,
    file_id: str | None = None,
    mime_type: str | None = None,
    id: str | None = None,
    index: int | str | None = None,
    **kwargs: Any,
) -> ImageContentBlock:
    """`ImageContentBlock`을 생성합니다.

    Args:
        url: 이미지의 URL입니다.
        base64: Base64로 인코딩된 이미지 데이터입니다.
        file_id: 파일 저장 시스템의 이미지 파일 ID입니다.
        mime_type: 이미지의 MIME 타입입니다. base64 데이터에 필수입니다.
        id: 콘텐츠 블록 식별자입니다. 제공되지 않으면 자동으로 생성됩니다.
        index: 집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다.

    Returns:
        올바르게 포맷된 `ImageContentBlock`입니다.

    Raises:
        ValueError: 이미지 소스가 제공되지 않았거나 `base64`가 `mime_type` 없이
            사용된 경우.

    !!! note
        `id`는 제공되지 않으면 자동으로 생성되며, LangChain이 생성한 ID임을
        나타내기 위해 `'lc_'` 접두사가 붙은 UUID4 형식을 사용합니다.

    """
    if not any([url, base64, file_id]):
        msg = "Must provide one of: url, base64, or file_id"
        raise ValueError(msg)

    block = ImageContentBlock(type="image", id=ensure_id(id))

    if url is not None:
        block["url"] = url
    if base64 is not None:
        block["base64"] = base64
    if file_id is not None:
        block["file_id"] = file_id
    if mime_type is not None:
        block["mime_type"] = mime_type
    if index is not None:
        block["index"] = index

    extras = {k: v for k, v in kwargs.items() if v is not None}
    if extras:
        block["extras"] = extras

    return block


def create_video_block(
    *,
    url: str | None = None,
    base64: str | None = None,
    file_id: str | None = None,
    mime_type: str | None = None,
    id: str | None = None,
    index: int | str | None = None,
    **kwargs: Any,
) -> VideoContentBlock:
    """`VideoContentBlock`을 생성합니다.

    Args:
        url: 비디오의 URL입니다.
        base64: Base64로 인코딩된 비디오 데이터입니다.
        file_id: 파일 저장 시스템의 비디오 파일 ID입니다.
        mime_type: 비디오의 MIME 타입입니다. base64 데이터에 필수입니다.
        id: 콘텐츠 블록 식별자입니다. 제공되지 않으면 자동으로 생성됩니다.
        index: 집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다.

    Returns:
        올바르게 포맷된 `VideoContentBlock`입니다.

    Raises:
        ValueError: 비디오 소스가 제공되지 않았거나 `base64`가 `mime_type` 없이
            사용된 경우.

    !!! note
        `id`는 제공되지 않으면 자동으로 생성되며, LangChain이 생성한 ID임을
        나타내기 위해 `'lc_'` 접두사가 붙은 UUID4 형식을 사용합니다.

    """
    if not any([url, base64, file_id]):
        msg = "Must provide one of: url, base64, or file_id"
        raise ValueError(msg)

    if base64 and not mime_type:
        msg = "mime_type is required when using base64 data"
        raise ValueError(msg)

    block = VideoContentBlock(type="video", id=ensure_id(id))

    if url is not None:
        block["url"] = url
    if base64 is not None:
        block["base64"] = base64
    if file_id is not None:
        block["file_id"] = file_id
    if mime_type is not None:
        block["mime_type"] = mime_type
    if index is not None:
        block["index"] = index

    extras = {k: v for k, v in kwargs.items() if v is not None}
    if extras:
        block["extras"] = extras

    return block


def create_audio_block(
    *,
    url: str | None = None,
    base64: str | None = None,
    file_id: str | None = None,
    mime_type: str | None = None,
    id: str | None = None,
    index: int | str | None = None,
    **kwargs: Any,
) -> AudioContentBlock:
    """`AudioContentBlock`을 생성합니다.

    Args:
        url: 오디오의 URL입니다.
        base64: Base64로 인코딩된 오디오 데이터입니다.
        file_id: 파일 저장 시스템의 오디오 파일 ID입니다.
        mime_type: 오디오의 MIME 타입입니다. base64 데이터에 필수입니다.
        id: 콘텐츠 블록 식별자입니다. 제공되지 않으면 자동으로 생성됩니다.
        index: 집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다.

    Returns:
        올바르게 포맷된 `AudioContentBlock`입니다.

    Raises:
        ValueError: 오디오 소스가 제공되지 않았거나 `base64`가 `mime_type` 없이
            사용된 경우.

    !!! note
        `id`는 제공되지 않으면 자동으로 생성되며, LangChain이 생성한 ID임을
        나타내기 위해 `'lc_'` 접두사가 붙은 UUID4 형식을 사용합니다.

    """
    if not any([url, base64, file_id]):
        msg = "Must provide one of: url, base64, or file_id"
        raise ValueError(msg)

    if base64 and not mime_type:
        msg = "mime_type is required when using base64 data"
        raise ValueError(msg)

    block = AudioContentBlock(type="audio", id=ensure_id(id))

    if url is not None:
        block["url"] = url
    if base64 is not None:
        block["base64"] = base64
    if file_id is not None:
        block["file_id"] = file_id
    if mime_type is not None:
        block["mime_type"] = mime_type
    if index is not None:
        block["index"] = index

    extras = {k: v for k, v in kwargs.items() if v is not None}
    if extras:
        block["extras"] = extras

    return block


def create_file_block(
    *,
    url: str | None = None,
    base64: str | None = None,
    file_id: str | None = None,
    mime_type: str | None = None,
    id: str | None = None,
    index: int | str | None = None,
    **kwargs: Any,
) -> FileContentBlock:
    """`FileContentBlock`을 생성합니다.

    Args:
        url: 파일의 URL입니다.
        base64: Base64로 인코딩된 파일 데이터입니다.
        file_id: 파일 저장 시스템의 파일 ID입니다.
        mime_type: 파일의 MIME 타입입니다. base64 데이터에 필수입니다.
        id: 콘텐츠 블록 식별자입니다. 제공되지 않으면 자동으로 생성됩니다.
        index: 집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다.

    Returns:
        올바르게 포맷된 `FileContentBlock`입니다.

    Raises:
        ValueError: 파일 소스가 제공되지 않았거나 `base64`가 `mime_type` 없이
            사용된 경우.

    !!! note
        `id`는 제공되지 않으면 자동으로 생성되며, LangChain이 생성한 ID임을
        나타내기 위해 `'lc_'` 접두사가 붙은 UUID4 형식을 사용합니다.

    """
    if not any([url, base64, file_id]):
        msg = "Must provide one of: url, base64, or file_id"
        raise ValueError(msg)

    if base64 and not mime_type:
        msg = "mime_type is required when using base64 data"
        raise ValueError(msg)

    block = FileContentBlock(type="file", id=ensure_id(id))

    if url is not None:
        block["url"] = url
    if base64 is not None:
        block["base64"] = base64
    if file_id is not None:
        block["file_id"] = file_id
    if mime_type is not None:
        block["mime_type"] = mime_type
    if index is not None:
        block["index"] = index

    extras = {k: v for k, v in kwargs.items() if v is not None}
    if extras:
        block["extras"] = extras

    return block


def create_plaintext_block(
    text: str | None = None,
    url: str | None = None,
    base64: str | None = None,
    file_id: str | None = None,
    title: str | None = None,
    context: str | None = None,
    id: str | None = None,
    index: int | str | None = None,
    **kwargs: Any,
) -> PlainTextContentBlock:
    """`PlainTextContentBlock`을 생성합니다.

    Args:
        text: 평문 콘텐츠입니다.
        url: 평문 파일의 URL입니다.
        base64: Base64로 인코딩된 평문 데이터입니다.
        file_id: 파일 저장 시스템의 평문 파일 ID입니다.
        title: 텍스트 데이터의 제목입니다.
        context: 텍스트 콘텐츠의 컨텍스트 또는 설명입니다.
        id: 콘텐츠 블록 식별자입니다. 제공되지 않으면 자동으로 생성됩니다.
        index: 집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다.

    Returns:
        올바르게 포맷된 `PlainTextContentBlock`입니다.

    !!! note
        `id`는 제공되지 않으면 자동으로 생성되며, LangChain이 생성한 ID임을
        나타내기 위해 `'lc_'` 접두사가 붙은 UUID4 형식을 사용합니다.

    """
    block = PlainTextContentBlock(
        type="text-plain",
        mime_type="text/plain",
        id=ensure_id(id),
    )

    if text is not None:
        block["text"] = text
    if url is not None:
        block["url"] = url
    if base64 is not None:
        block["base64"] = base64
    if file_id is not None:
        block["file_id"] = file_id
    if title is not None:
        block["title"] = title
    if context is not None:
        block["context"] = context
    if index is not None:
        block["index"] = index

    extras = {k: v for k, v in kwargs.items() if v is not None}
    if extras:
        block["extras"] = extras

    return block


def create_tool_call(
    name: str,
    args: dict[str, Any],
    *,
    id: str | None = None,
    index: int | str | None = None,
    **kwargs: Any,
) -> ToolCall:
    """`ToolCall`을 생성합니다.

    Args:
        name: 호출할 도구의 이름입니다.
        args: 도구 호출에 대한 인자입니다.
        id: 도구 호출의 식별자입니다. 제공되지 않으면 자동으로 생성됩니다.
        index: 집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다.

    Returns:
        올바르게 포맷된 `ToolCall`입니다.

    !!! note
        `id`는 제공되지 않으면 자동으로 생성되며, LangChain이 생성한 ID임을
        나타내기 위해 `'lc_'` 접두사가 붙은 UUID4 형식을 사용합니다.

    """
    block = ToolCall(
        type="tool_call",
        name=name,
        args=args,
        id=ensure_id(id),
    )

    if index is not None:
        block["index"] = index

    extras = {k: v for k, v in kwargs.items() if v is not None}
    if extras:
        block["extras"] = extras

    return block


def create_reasoning_block(
    reasoning: str | None = None,
    id: str | None = None,
    index: int | str | None = None,
    **kwargs: Any,
) -> ReasoningContentBlock:
    """`ReasoningContentBlock`을 생성합니다.

    Args:
        reasoning: 추론 텍스트 또는 사고 요약입니다.
        id: 콘텐츠 블록 식별자입니다. 제공되지 않으면 자동으로 생성됩니다.
        index: 집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다.

    Returns:
        올바르게 포맷된 `ReasoningContentBlock`입니다.

    !!! note
        `id`는 제공되지 않으면 자동으로 생성되며, LangChain이 생성한 ID임을
        나타내기 위해 `'lc_'` 접두사가 붙은 UUID4 형식을 사용합니다.

    """
    block = ReasoningContentBlock(
        type="reasoning",
        reasoning=reasoning or "",
        id=ensure_id(id),
    )

    if index is not None:
        block["index"] = index

    extras = {k: v for k, v in kwargs.items() if v is not None}
    if extras:
        block["extras"] = extras

    return block


def create_citation(
    *,
    url: str | None = None,
    title: str | None = None,
    start_index: int | None = None,
    end_index: int | None = None,
    cited_text: str | None = None,
    id: str | None = None,
    **kwargs: Any,
) -> Citation:
    """`Citation`을 생성합니다.

    Args:
        url: 문서 소스의 URL입니다.
        title: 소스 문서 제목입니다.
        start_index: 인용이 적용되는 응답 텍스트의 시작 인덱스입니다.
        end_index: 인용이 적용되는 응답 텍스트의 종료 인덱스입니다.
        cited_text: 인용되는 소스 텍스트의 발췌입니다.
        id: 콘텐츠 블록 식별자입니다. 제공되지 않으면 자동으로 생성됩니다.

    Returns:
        올바르게 포맷된 `Citation`입니다.

    !!! note
        `id`는 제공되지 않으면 자동으로 생성되며, LangChain이 생성한 ID임을
        나타내기 위해 `'lc_'` 접두사가 붙은 UUID4 형식을 사용합니다.

    """
    block = Citation(type="citation", id=ensure_id(id))

    if url is not None:
        block["url"] = url
    if title is not None:
        block["title"] = title
    if start_index is not None:
        block["start_index"] = start_index
    if end_index is not None:
        block["end_index"] = end_index
    if cited_text is not None:
        block["cited_text"] = cited_text

    extras = {k: v for k, v in kwargs.items() if v is not None}
    if extras:
        block["extras"] = extras

    return block


def create_non_standard_block(
    value: dict[str, Any],
    *,
    id: str | None = None,
    index: int | str | None = None,
) -> NonStandardContentBlock:
    """`NonStandardContentBlock`을 생성합니다.

    Args:
        value: 제공자별 데이터입니다.
        id: 콘텐츠 블록 식별자입니다. 제공되지 않으면 자동으로 생성됩니다.
        index: 집계 응답에서 블록의 인덱스입니다. 스트리밍 중 사용됩니다.

    Returns:
        올바르게 포맷된 `NonStandardContentBlock`입니다.

    !!! note
        `id`는 제공되지 않으면 자동으로 생성되며, LangChain이 생성한 ID임을
        나타내기 위해 `'lc_'` 접두사가 붙은 UUID4 형식을 사용합니다.

    """
    block = NonStandardContentBlock(
        type="non_standard",
        value=value,
        id=ensure_id(id),
    )

    if index is not None:
        block["index"] = index

    return block
