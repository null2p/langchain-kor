"""언어 모델용 구조화된 프롬프트 템플릿."""

from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from typing import (
    Any,
)

from pydantic import BaseModel, Field
from typing_extensions import override

from langchain_core._api.beta_decorator import beta
from langchain_core.language_models.base import BaseLanguageModel
from langchain_core.prompts.chat import (
    ChatPromptTemplate,
    MessageLikeRepresentation,
)
from langchain_core.prompts.string import PromptTemplateFormat
from langchain_core.runnables.base import (
    Other,
    Runnable,
    RunnableSequence,
    RunnableSerializable,
)
from langchain_core.utils import get_pydantic_field_names


@beta()
class StructuredPrompt(ChatPromptTemplate):
    """언어 모델용 구조화된 프롬프트 템플릿."""

    schema_: dict | type
    """구조화된 프롬프트의 스키마."""
    structured_output_kwargs: dict[str, Any] = Field(default_factory=dict)

    def __init__(
        self,
        messages: Sequence[MessageLikeRepresentation],
        schema_: dict | type[BaseModel] | None = None,
        *,
        structured_output_kwargs: dict[str, Any] | None = None,
        template_format: PromptTemplateFormat = "f-string",
        **kwargs: Any,
    ) -> None:
        """구조화된 프롬프트 템플릿을 생성합니다.

        Args:
            messages: 메시지 시퀀스.
            schema_: 구조화된 프롬프트의 스키마.
            structured_output_kwargs: 구조화된 출력을 위한 추가 kwargs.
            template_format: 프롬프트의 템플릿 형식.
        """
        schema_ = schema_ or kwargs.pop("schema")
        structured_output_kwargs = structured_output_kwargs or {}
        for k in set(kwargs).difference(get_pydantic_field_names(self.__class__)):
            structured_output_kwargs[k] = kwargs.pop(k)
        super().__init__(
            messages=messages,
            schema_=schema_,
            structured_output_kwargs=structured_output_kwargs,
            template_format=template_format,
            **kwargs,
        )

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        예를 들어, 클래스가 `langchain.llms.openai.OpenAI`인 경우
        네임스페이스는 `["langchain", "llms", "openai"]`입니다.

        Returns:
            LangChain 객체의 네임스페이스.
        """
        return cls.__module__.split(".")

    @classmethod
    def from_messages_and_schema(
        cls,
        messages: Sequence[MessageLikeRepresentation],
        schema: dict | type,
        **kwargs: Any,
    ) -> ChatPromptTemplate:
        """다양한 메시지 형식에서 채팅 프롬프트 템플릿을 생성합니다.

        Examples:
            메시지 템플릿 리스트에서 인스턴스화:

            ```python
            from langchain_core.prompts import StructuredPrompt


            class OutputSchema(BaseModel):
                name: str
                value: int


            template = StructuredPrompt(
                [
                    ("human", "Hello, how are you?"),
                    ("ai", "I'm doing well, thanks!"),
                    ("human", "That's good to hear."),
                ],
                OutputSchema,
            )
            ```
        Args:
            messages: 메시지 표현 시퀀스.
                메시지는 다음 형식으로 표현할 수 있습니다:
                (1) BaseMessagePromptTemplate, (2) BaseMessage, (3) 2-튜플
                (메시지 타입, 템플릿); 예: ("human", "{user_input}"),
                (4) 2-튜플 (메시지 클래스, 템플릿), (5) 문자열 (
                ("human", template)의 축약형); 예: "{user_input}"
            schema: 함수 호출의 딕셔너리 표현 또는 Pydantic 모델.
            **kwargs: `ChatModel.with_structured_output(schema, **kwargs)`에
                전달할 추가 kwargs.

        Returns:
            구조화된 프롬프트 템플릿

        """
        return cls(messages, schema, **kwargs)

    @override
    def __or__(
        self,
        other: Runnable[Any, Other]
        | Callable[[Iterator[Any]], Iterator[Other]]
        | Callable[[AsyncIterator[Any]], AsyncIterator[Other]]
        | Callable[[Any], Other]
        | Mapping[str, Runnable[Any, Other] | Callable[[Any], Other] | Any],
    ) -> RunnableSerializable[dict, Other]:
        return self.pipe(other)

    def pipe(
        self,
        *others: Runnable[Any, Other]
        | Callable[[Iterator[Any]], Iterator[Other]]
        | Callable[[AsyncIterator[Any]], AsyncIterator[Other]]
        | Callable[[Any], Other]
        | Mapping[str, Runnable[Any, Other] | Callable[[Any], Other] | Any],
        name: str | None = None,
    ) -> RunnableSerializable[dict, Other]:
        """구조화된 프롬프트를 언어 모델에 파이프합니다.

        Args:
            others: 구조화된 프롬프트를 파이프할 언어 모델.
            name: 파이프라인의 이름.

        Returns:
            RunnableSequence 객체.

        Raises:
            NotImplementedError: `others`의 첫 번째 요소가
            언어 모델이 아닌 경우.
        """
        if (others and isinstance(others[0], BaseLanguageModel)) or hasattr(
            others[0], "with_structured_output"
        ):
            return RunnableSequence(
                self,
                others[0].with_structured_output(
                    self.schema_, **self.structured_output_kwargs
                ),
                *others[1:],
                name=name,
            )
        msg = "Structured prompts need to be piped to a language model."
        raise NotImplementedError(msg)
