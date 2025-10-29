"""기본 언어 모델 클래스."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
    TypeVar,
)

from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing_extensions import TypedDict, override

from langchain_core.caches import BaseCache
from langchain_core.callbacks import Callbacks
from langchain_core.globals import get_verbose
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    MessageLikeRepresentation,
    get_buffer_string,
)
from langchain_core.prompt_values import (
    ChatPromptValueConcrete,
    PromptValue,
    StringPromptValue,
)
from langchain_core.runnables import Runnable, RunnableSerializable

if TYPE_CHECKING:
    from langchain_core.outputs import LLMResult

try:
    from transformers import GPT2TokenizerFast  # type: ignore[import-not-found]

    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False


class LangSmithParams(TypedDict, total=False):
    """LangSmith 추적을 위한 매개변수."""

    ls_provider: str
    """모델의 제공자."""
    ls_model_name: str
    """모델의 이름."""
    ls_model_type: Literal["chat", "llm"]
    """모델의 유형. 'chat' 또는 'llm'이어야 합니다."""
    ls_temperature: float | None
    """생성을 위한 온도 값."""
    ls_max_tokens: int | None
    """생성을 위한 최대 토큰 수."""
    ls_stop: list[str] | None
    """생성을 위한 중지 단어."""


@cache  # Cache the tokenizer
def get_tokenizer() -> Any:
    """GPT-2 토크나이저 인스턴스를 가져옵니다.

    이 함수는 호출될 때마다 토크나이저를 다시 로드하지 않도록 캐시됩니다.

    Raises:
        ImportError: transformers 패키지가 설치되지 않은 경우.

    Returns:
        GPT-2 토크나이저 인스턴스.

    """
    if not _HAS_TRANSFORMERS:
        msg = (
            "Could not import transformers python package. "
            "This is needed in order to calculate get_token_ids. "
            "Please install it with `pip install transformers`."
        )
        raise ImportError(msg)
    # create a GPT-2 tokenizer instance
    return GPT2TokenizerFast.from_pretrained("gpt2")


def _get_token_ids_default_method(text: str) -> list[int]:
    """텍스트를 토큰 ID로 인코딩합니다."""
    # get the cached tokenizer
    tokenizer = get_tokenizer()

    # tokenize the text using the GPT-2 tokenizer
    return tokenizer.encode(text)


LanguageModelInput = PromptValue | str | Sequence[MessageLikeRepresentation]
"""언어 모델에 대한 입력."""

LanguageModelOutput = BaseMessage | str
"""언어 모델로부터의 출력."""

LanguageModelLike = Runnable[LanguageModelInput, LanguageModelOutput]
"""언어 모델에 대한 입력/출력 인터페이스."""

LanguageModelOutputVar = TypeVar("LanguageModelOutputVar", AIMessage, str)
"""언어 모델 출력의 타입 변수."""


def _get_verbosity() -> bool:
    return get_verbose()


class BaseLanguageModel(
    RunnableSerializable[LanguageModelInput, LanguageModelOutputVar], ABC
):
    """언어 모델과 인터페이스하기 위한 추상 기본 클래스.

    모든 언어 모델 래퍼는 `BaseLanguageModel`로부터 상속됩니다.

    """

    cache: BaseCache | bool | None = Field(default=None, exclude=True)
    """응답을 캐시할지 여부.

    * `True`인 경우, 전역 캐시를 사용합니다.
    * `False`인 경우, 캐시를 사용하지 않습니다.
    * `None`인 경우, 전역 캐시가 설정되어 있으면 사용하고, 그렇지 않으면 캐시를 사용하지 않습니다.
    * `BaseCache`의 인스턴스인 경우, 제공된 캐시를 사용합니다.

    현재 모델의 스트리밍 메서드에는 캐싱이 지원되지 않습니다.
    """
    verbose: bool = Field(default_factory=_get_verbosity, exclude=True, repr=False)
    """응답 텍스트를 출력할지 여부."""
    callbacks: Callbacks = Field(default=None, exclude=True)
    """실행 추적에 추가할 콜백."""
    tags: list[str] | None = Field(default=None, exclude=True)
    """실행 추적에 추가할 태그."""
    metadata: dict[str, Any] | None = Field(default=None, exclude=True)
    """실행 추적에 추가할 메타데이터."""
    custom_get_token_ids: Callable[[str], list[int]] | None = Field(
        default=None, exclude=True
    )
    """토큰 수를 계산하는 데 사용할 선택적 인코더."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @field_validator("verbose", mode="before")
    def set_verbose(cls, verbose: bool | None) -> bool:  # noqa: FBT001
        """verbose가 `None`인 경우 설정합니다.

        이를 통해 사용자는 `None`을 verbose로 전달하여 전역 설정에 액세스할 수 있습니다.

        Args:
            verbose: 사용할 상세 출력 설정.

        Returns:
            사용할 상세 출력 설정.

        """
        if verbose is None:
            return _get_verbosity()
        return verbose

    @property
    @override
    def InputType(self) -> TypeAlias:
        """이 `Runnable`에 대한 입력 타입을 가져옵니다."""
        # This is a version of LanguageModelInput which replaces the abstract
        # base class BaseMessage with a union of its subclasses, which makes
        # for a much better schema.
        return str | StringPromptValue | ChatPromptValueConcrete | list[AnyMessage]

    @abstractmethod
    def generate_prompt(
        self,
        prompts: list[PromptValue],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> LLMResult:
        """프롬프트 시퀀스를 모델에 전달하고 모델 생성 결과를 반환합니다.

        이 메서드는 일괄 처리 API를 제공하는 모델의 경우 일괄 호출을 활용해야 합니다.

        다음과 같은 경우에 이 메서드를 사용하세요:

        1. 일괄 호출을 활용하고자 할 때,
        2. 모델에서 최상위 생성 값 이외에 더 많은 출력이 필요할 때,
        3. 기본 언어 모델 유형에 구애받지 않는 체인을 구축하는 경우
            (예: 순수 텍스트 완성 모델 대 채팅 모델).

        Args:
            prompts: `PromptValue` 객체의 리스트. `PromptValue`는 모든 언어 모델의 형식에
                맞게 변환할 수 있는 객체입니다 (순수 텍스트 생성 모델의 경우 문자열,
                채팅 모델의 경우 `BaseMessage` 객체).
            stop: 생성 시 사용할 중지 단어. 모델 출력은 이러한 하위 문자열 중 하나가
                처음 나타나는 지점에서 잘립니다.
            callbacks: 전달할 `Callbacks`. 생성 전반에 걸쳐 로깅이나 스트리밍과 같은
                추가 기능을 실행하는 데 사용됩니다.
            **kwargs: 임의의 추가 키워드 인수. 일반적으로 모델 제공자 API 호출에
                전달됩니다.

        Returns:
            각 입력 프롬프트에 대한 후보 `Generation` 객체 리스트와 모델 제공자별
                추가 출력을 포함하는 `LLMResult`.

        """

    @abstractmethod
    async def agenerate_prompt(
        self,
        prompts: list[PromptValue],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> LLMResult:
        """프롬프트 시퀀스를 비동기적으로 전달하고 모델 생성 결과를 반환합니다.

        이 메서드는 일괄 처리 API를 제공하는 모델의 경우 일괄 호출을 활용해야 합니다.

        다음과 같은 경우에 이 메서드를 사용하세요:

        1. 일괄 호출을 활용하고자 할 때,
        2. 모델에서 최상위 생성 값 이외에 더 많은 출력이 필요할 때,
        3. 기본 언어 모델 유형에 구애받지 않는 체인을 구축하는 경우
            (예: 순수 텍스트 완성 모델 대 채팅 모델).

        Args:
            prompts: `PromptValue` 객체의 리스트. `PromptValue`는 모든 언어 모델의 형식에
                맞게 변환할 수 있는 객체입니다 (순수 텍스트 생성 모델의 경우 문자열,
                채팅 모델의 경우 `BaseMessage` 객체).
            stop: 생성 시 사용할 중지 단어. 모델 출력은 이러한 하위 문자열 중 하나가
                처음 나타나는 지점에서 잘립니다.
            callbacks: 전달할 `Callbacks`. 생성 전반에 걸쳐 로깅이나 스트리밍과 같은
                추가 기능을 실행하는 데 사용됩니다.
            **kwargs: 임의의 추가 키워드 인수. 일반적으로 모델 제공자 API 호출에
                전달됩니다.

        Returns:
            각 입력 프롬프트에 대한 후보 `Generation` 객체 리스트와 모델 제공자별
                추가 출력을 포함하는 `LLMResult`.

        """

    def with_structured_output(
        self, schema: dict | type, **kwargs: Any
    ) -> Runnable[LanguageModelInput, dict | BaseModel]:
        """이 클래스에서는 구현되지 않았습니다."""
        # Implement this on child class if there is a way of steering the model to
        # generate responses that match a given schema.
        raise NotImplementedError

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        """식별 매개변수를 가져옵니다."""
        return self.lc_attributes

    def get_token_ids(self, text: str) -> list[int]:
        """텍스트에서 토큰의 순서대로 정렬된 ID를 반환합니다.

        Args:
            text: 토큰화할 문자열 입력.

        Returns:
            텍스트에서 발생하는 순서대로 토큰에 해당하는 ID 리스트.
        """
        if self.custom_get_token_ids is not None:
            return self.custom_get_token_ids(text)
        return _get_token_ids_default_method(text)

    def get_num_tokens(self, text: str) -> int:
        """텍스트에 존재하는 토큰의 수를 가져옵니다.

        입력이 모델의 컨텍스트 윈도우에 맞는지 확인하는 데 유용합니다.

        Args:
            text: 토큰화할 문자열 입력.

        Returns:
            텍스트의 정수형 토큰 수.

        """
        return len(self.get_token_ids(text))

    def get_num_tokens_from_messages(
        self,
        messages: list[BaseMessage],
        tools: Sequence | None = None,
    ) -> int:
        """메시지의 토큰 수를 가져옵니다.

        입력이 모델의 컨텍스트 윈도우에 맞는지 확인하는 데 유용합니다.

        !!! note
            `get_num_tokens_from_messages`의 기본 구현은 도구 스키마를 무시합니다.

        Args:
            messages: 토큰화할 메시지 입력.
            tools: 제공되는 경우, 도구 스키마로 변환할 dict, `BaseModel`, 함수 또는
                `BaseTool` 객체의 시퀀스.

        Returns:
            메시지 전체의 토큰 수 합계.

        """
        if tools is not None:
            warnings.warn(
                "Counting tokens in tool schemas is not yet supported. Ignoring tools.",
                stacklevel=2,
            )
        return sum(self.get_num_tokens(get_buffer_string([m])) for m in messages)
