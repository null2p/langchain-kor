"""기본 메시지."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast, overload

from pydantic import ConfigDict, Field
from typing_extensions import Self

from langchain_core._api.deprecation import warn_deprecated
from langchain_core.load.serializable import Serializable
from langchain_core.messages import content as types
from langchain_core.utils import get_bolded_text
from langchain_core.utils._merge import merge_dicts, merge_lists
from langchain_core.utils.interactive_env import is_interactive_env

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.prompts.chat import ChatPromptTemplate


def _extract_reasoning_from_additional_kwargs(
    message: BaseMessage,
) -> types.ReasoningContentBlock | None:
    """`additional_kwargs`에서 `reasoning_content`를 추출합니다.

    다양한 형식으로 저장된 추론 콘텐츠를 처리합니다:
    - `additional_kwargs["reasoning_content"]` (문자열) - Ollama, DeepSeek, XAI, Groq

    Args:
        message: 추론을 추출할 메시지.

    Returns:
        추론 콘텐츠가 발견되면 `ReasoningContentBlock`, 그렇지 않으면 None.
    """
    additional_kwargs = getattr(message, "additional_kwargs", {})

    reasoning_content = additional_kwargs.get("reasoning_content")
    if reasoning_content is not None and isinstance(reasoning_content, str):
        return {"type": "reasoning", "reasoning": reasoning_content}

    return None


class TextAccessor(str):
    """속성 및 메서드 접근 패턴을 모두 지원하는 문자열 유사 객체입니다.

    메시지 객체에서 메서드 기반에서 속성 기반 텍스트 접근으로 전환하는 동안 하위 호환성을 유지하기 위해 존재합니다.
    LangChain <v1.0에서는 메시지 텍스트가 `.text()` 메서드 호출을 통해 접근되었습니다.
    v1.0 이상에서는 `.text`를 통한 속성 접근이 선호되는 패턴입니다.

    기존 코드를 즉시 중단시키지 않고, `TextAccessor`는 두 가지 패턴을 모두 허용합니다:
    - 최신 속성 접근: `message.text` (문자열을 직접 반환)
    - 레거시 메서드 접근: `message.text()` (호출 가능, 사용 중단 경고 발생)

    """

    __slots__ = ()

    def __new__(cls, value: str) -> Self:
        """새로운 TextAccessor 인스턴스를 생성합니다."""
        return str.__new__(cls, value)

    def __call__(self) -> str:
        """하위 호환성을 위해 메서드 스타일 텍스트 접근을 활성화합니다.

        이 메서드는 `.text()`를 메서드로 호출하는 레거시 코드를 지원하기 위해서만 존재합니다.
        새 코드는 속성 접근(`.text`)을 사용해야 합니다.

        !!! deprecated
            `langchain-core` 1.0.0부터 `.text()`를 메서드로 호출하는 것은 사용 중단되었습니다.
            대신 `.text`를 속성으로 사용하세요. 이 메서드는 2.0.0에서 제거될 예정입니다.

        Returns:
            속성 접근과 동일한 문자열 콘텐츠.

        """
        warn_deprecated(
            since="1.0.0",
            message=(
                "Calling .text() as a method is deprecated. "
                "Use .text as a property instead (e.g., message.text)."
            ),
            removal="2.0.0",
        )
        return str(self)


class BaseMessage(Serializable):
    """기본 추상 메시지 클래스입니다.

    메시지는 채팅 모델의 입력 및 출력입니다.
    """

    content: str | list[str | dict]
    """메시지의 내용."""

    additional_kwargs: dict = Field(default_factory=dict)
    """메시지와 관련된 추가 페이로드 데이터를 위해 예약되어 있습니다.

    예를 들어, AI의 메시지의 경우 모델 제공자가 인코딩한 도구 호출을 포함할 수 있습니다.

    """

    response_metadata: dict = Field(default_factory=dict)
    """예시: 응답 헤더, 로그 확률, 토큰 수, 모델 이름."""

    type: str
    """메시지의 타입. 메시지 타입에 고유한 문자열이어야 합니다.

    이 필드의 목적은 메시지를 역직렬화할 때 메시지 타입을 쉽게 식별할 수 있도록 하는 것입니다.

    """

    name: str | None = None
    """메시지의 선택적 이름.

    사람이 읽을 수 있는 메시지 이름을 제공하는 데 사용할 수 있습니다.

    이 필드의 사용은 선택 사항이며, 사용 여부는 모델 구현에 달려 있습니다.

    """

    id: str | None = Field(default=None, coerce_numbers_to_str=True)
    """메시지의 선택적 고유 식별자.

    이는 이상적으로 메시지를 생성한 제공자/모델에 의해 제공되어야 합니다.

    """

    model_config = ConfigDict(
        extra="allow",
    )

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
        """`BaseMessage`를 초기화합니다.

        위치 인수로 `content`를 지정하거나 타이핑을 위해 `content_blocks`를 지정하세요.

        Args:
            content: 메시지의 내용.
            content_blocks: 타입이 지정된 표준 콘텐츠.
            **kwargs: 부모 클래스에 전달할 추가 인수.
        """
        if content_blocks is not None:
            super().__init__(content=content_blocks, **kwargs)
        else:
            super().__init__(content=content, **kwargs)

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """`BaseMessage`는 직렬화 가능합니다.

        Returns:
            True
        """
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "schema", "messages"]`
        """
        return ["langchain", "schema", "messages"]

    @property
    def content_blocks(self) -> list[types.ContentBlock]:
        r"""메시지 내용에서 콘텐츠 블록을 로드합니다.

        !!! version-added "버전 1.0.0에서 추가됨"

        """
        # Needed here to avoid circular import, as these classes import BaseMessages
        from langchain_core.messages import content as types  # noqa: PLC0415
        from langchain_core.messages.block_translators.anthropic import (  # noqa: PLC0415
            _convert_to_v1_from_anthropic_input,
        )
        from langchain_core.messages.block_translators.bedrock_converse import (  # noqa: PLC0415
            _convert_to_v1_from_converse_input,
        )
        from langchain_core.messages.block_translators.google_genai import (  # noqa: PLC0415
            _convert_to_v1_from_genai_input,
        )
        from langchain_core.messages.block_translators.langchain_v0 import (  # noqa: PLC0415
            _convert_v0_multimodal_input_to_v1,
        )
        from langchain_core.messages.block_translators.openai import (  # noqa: PLC0415
            _convert_to_v1_from_chat_completions_input,
        )

        blocks: list[types.ContentBlock] = []
        content = (
            # Transpose string content to list, otherwise assumed to be list
            [self.content]
            if isinstance(self.content, str) and self.content
            else self.content
        )
        for item in content:
            if isinstance(item, str):
                # Plain string content is treated as a text block
                blocks.append({"type": "text", "text": item})
            elif isinstance(item, dict):
                item_type = item.get("type")
                if item_type not in types.KNOWN_BLOCK_TYPES:
                    # Handle all provider-specific or None type blocks as non-standard -
                    # we'll come back to these later
                    blocks.append({"type": "non_standard", "value": item})
                else:
                    # Guard against v0 blocks that share the same `type` keys
                    if "source_type" in item:
                        blocks.append({"type": "non_standard", "value": item})
                        continue

                    # This can't be a v0 block (since they require `source_type`),
                    # so it's a known v1 block type
                    blocks.append(cast("types.ContentBlock", item))

        # Subsequent passes: attempt to unpack non-standard blocks.
        # This is the last stop - if we can't parse it here, it is left as non-standard
        for parsing_step in [
            _convert_v0_multimodal_input_to_v1,
            _convert_to_v1_from_chat_completions_input,
            _convert_to_v1_from_anthropic_input,
            _convert_to_v1_from_genai_input,
            _convert_to_v1_from_converse_input,
        ]:
            blocks = parsing_step(blocks)
        return blocks

    @property
    def text(self) -> TextAccessor:
        """메시지의 텍스트 내용을 문자열로 가져옵니다.

        속성(`message.text`)과 메서드(`message.text()`) 모두로 사용할 수 있습니다.

        !!! deprecated
            `langchain-core` 1.0.0부터 `.text()`를 메서드로 호출하는 것은 사용 중단되었습니다.
            대신 `.text`를 속성으로 사용하세요. 이 메서드는 2.0.0에서 제거될 예정입니다.

        Returns:
            메시지의 텍스트 내용.

        """
        if isinstance(self.content, str):
            text_value = self.content
        else:
            # must be a list
            blocks = [
                block
                for block in self.content
                if isinstance(block, str)
                or (block.get("type") == "text" and isinstance(block.get("text"), str))
            ]
            text_value = "".join(
                block if isinstance(block, str) else block["text"] for block in blocks
            )
        return TextAccessor(text_value)

    def __add__(self, other: Any) -> ChatPromptTemplate:
        """이 메시지를 다른 메시지와 연결합니다.

        Args:
            other: 이 메시지와 연결할 다른 메시지.

        Returns:
            두 메시지를 모두 포함하는 ChatPromptTemplate.
        """
        # Import locally to prevent circular imports.
        from langchain_core.prompts.chat import ChatPromptTemplate  # noqa: PLC0415

        prompt = ChatPromptTemplate(messages=[self])
        return prompt + other

    def pretty_repr(
        self,
        html: bool = False,  # noqa: FBT001,FBT002
    ) -> str:
        """메시지의 깔끔한 표현을 가져옵니다.

        Args:
            html: 메시지를 HTML로 포맷할지 여부. `True`인 경우 메시지가 HTML 태그로 포맷됩니다.

        Returns:
            메시지의 깔끔한 표현.

        """
        title = get_msg_title_repr(self.type.title() + " Message", bold=html)
        # TODO: handle non-string content.
        if self.name is not None:
            title += f"\nName: {self.name}"
        return f"{title}\n\n{self.content}"

    def pretty_print(self) -> None:
        """메시지의 깔끔한 표현을 출력합니다."""
        print(self.pretty_repr(html=is_interactive_env()))  # noqa: T201


def merge_content(
    first_content: str | list[str | dict],
    *contents: str | list[str | dict],
) -> str | list[str | dict]:
    """여러 메시지 내용을 병합합니다.

    Args:
        first_content: 첫 번째 `content`. 문자열 또는 리스트일 수 있습니다.
        contents: 나머지 `content`들. 문자열 또는 리스트일 수 있습니다.

    Returns:
        병합된 내용.

    """
    merged: str | list[str | dict]
    merged = "" if first_content is None else first_content

    for content in contents:
        # If current is a string
        if isinstance(merged, str):
            # If the next chunk is also a string, then merge them naively
            if isinstance(content, str):
                merged += content
            # If the next chunk is a list, add the current to the start of the list
            else:
                merged = [merged, *content]
        elif isinstance(content, list):
            # If both are lists
            merged = merge_lists(cast("list", merged), content)  # type: ignore[assignment]
        # If the first content is a list, and the second content is a string
        # If the last element of the first content is a string
        # Add the second content to the last element
        elif merged and isinstance(merged[-1], str):
            merged[-1] += content
        # If second content is an empty string, treat as a no-op
        elif content == "":
            pass
        # Otherwise, add the second content as a new element of the list
        elif merged:
            merged.append(content)
    return merged


class BaseMessageChunk(BaseMessage):
    """다른 메시지 청크와 연결할 수 있는 메시지 청크입니다."""

    def __add__(self, other: Any) -> BaseMessageChunk:  # type: ignore[override]
        """메시지 청크는 다른 메시지 청크와의 연결을 지원합니다.

        이 기능은 스트리밍 모델에서 생성된 메시지 청크를 완전한 메시지로 결합하는 데 유용합니다.

        Args:
            other: 이 청크와 연결할 다른 메시지 청크.

        Returns:
            이 메시지 청크와 다른 메시지 청크를 연결한 새로운 메시지 청크.

        Raises:
            TypeError: 다른 객체가 메시지 청크가 아닌 경우.

        예를 들어,

        `AIMessageChunk(content="Hello") + AIMessageChunk(content=" World")`

        는 `AIMessageChunk(content="Hello World")`를 생성합니다.

        """
        if isinstance(other, BaseMessageChunk):
            # If both are (subclasses of) BaseMessageChunk,
            # concat into a single BaseMessageChunk

            return self.__class__(
                id=self.id,
                type=self.type,
                content=merge_content(self.content, other.content),
                additional_kwargs=merge_dicts(
                    self.additional_kwargs, other.additional_kwargs
                ),
                response_metadata=merge_dicts(
                    self.response_metadata, other.response_metadata
                ),
            )
        if isinstance(other, list) and all(
            isinstance(o, BaseMessageChunk) for o in other
        ):
            content = merge_content(self.content, *(o.content for o in other))
            additional_kwargs = merge_dicts(
                self.additional_kwargs, *(o.additional_kwargs for o in other)
            )
            response_metadata = merge_dicts(
                self.response_metadata, *(o.response_metadata for o in other)
            )
            return self.__class__(  # type: ignore[call-arg]
                id=self.id,
                content=content,
                additional_kwargs=additional_kwargs,
                response_metadata=response_metadata,
            )
        msg = (
            'unsupported operand type(s) for +: "'
            f"{self.__class__.__name__}"
            f'" and "{other.__class__.__name__}"'
        )
        raise TypeError(msg)


def message_to_dict(message: BaseMessage) -> dict:
    """메시지를 딕셔너리로 변환합니다.

    Args:
        message: 변환할 메시지.

    Returns:
        딕셔너리로 변환된 메시지. 딕셔너리는 메시지 타입을 포함하는 `type` 키와
        메시지 데이터를 딕셔너리로 포함하는 `data` 키를 갖습니다.

    """
    return {"type": message.type, "data": message.model_dump()}


def messages_to_dict(messages: Sequence[BaseMessage]) -> list[dict]:
    """메시지 시퀀스를 딕셔너리 리스트로 변환합니다.

    Args:
        messages: 변환할 메시지 시퀀스 (`BaseMessage`들).

    Returns:
        딕셔너리로 변환된 메시지 리스트.

    """
    return [message_to_dict(m) for m in messages]


def get_msg_title_repr(title: str, *, bold: bool = False) -> str:
    """메시지의 제목 표현을 가져옵니다.

    Args:
        title: 제목.
        bold: 제목을 굵게 표시할지 여부.

    Returns:
        제목 표현.

    """
    padded = " " + title + " "
    sep_len = (80 - len(padded)) // 2
    sep = "=" * sep_len
    second_sep = sep + "=" if len(padded) % 2 else sep
    if bold:
        padded = get_bolded_text(padded)
    return f"{sep}{padded}{second_sep}"
