"""Few-shot 예제를 포함하는 프롬프트 템플릿."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)
from typing_extensions import override

from langchain_core.example_selectors import BaseExampleSelector
from langchain_core.messages import BaseMessage, get_buffer_string
from langchain_core.prompts.chat import BaseChatPromptTemplate
from langchain_core.prompts.message import BaseMessagePromptTemplate
from langchain_core.prompts.prompt import PromptTemplate
from langchain_core.prompts.string import (
    DEFAULT_FORMATTER_MAPPING,
    StringPromptTemplate,
    check_valid_template,
    get_template_variables,
)

if TYPE_CHECKING:
    from pathlib import Path

    from typing_extensions import Self


class _FewShotPromptTemplateMixin(BaseModel):
    """Few-shot 예제를 포함하는 프롬프트 템플릿."""

    examples: list[dict] | None = None
    """프롬프트에 형식화할 예제.
    이것 또는 example_selector 중 하나를 제공해야 합니다."""

    example_selector: BaseExampleSelector | None = None
    """프롬프트에 형식화할 예제를 선택하는 ExampleSelector.
    이것 또는 examples 중 하나를 제공해야 합니다."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    @model_validator(mode="before")
    @classmethod
    def check_examples_and_selector(cls, values: dict) -> Any:
        """examples/example_selector 중 하나만 제공되었는지 확인합니다.

        Args:
            values: 확인할 값.

        Returns:
            유효한 경우 값.

        Raises:
            ValueError: examples와 example_selector가 둘 다 제공되지 않은 경우.
            ValueError: examples와 example_selector가 둘 다 제공된 경우.
        """
        examples = values.get("examples")
        example_selector = values.get("example_selector")
        if examples and example_selector:
            msg = "Only one of 'examples' and 'example_selector' should be provided"
            raise ValueError(msg)

        if examples is None and example_selector is None:
            msg = "One of 'examples' and 'example_selector' should be provided"
            raise ValueError(msg)

        return values

    def _get_examples(self, **kwargs: Any) -> list[dict]:
        """프롬프트 형식화에 사용할 예제를 가져옵니다.

        Args:
            **kwargs: 예제 선택기에 전달할 키워드 인자.

        Returns:
            예제 리스트.

        Raises:
            ValueError: examples와 example_selector가 둘 다 제공되지 않은 경우.
        """
        if self.examples is not None:
            return self.examples
        if self.example_selector is not None:
            return self.example_selector.select_examples(kwargs)
        msg = "One of 'examples' and 'example_selector' should be provided"
        raise ValueError(msg)

    async def _aget_examples(self, **kwargs: Any) -> list[dict]:
        """프롬프트 형식화에 사용할 예제를 비동기적으로 가져옵니다.

        Args:
            **kwargs: 예제 선택기에 전달할 키워드 인자.

        Returns:
            예제 리스트.

        Raises:
            ValueError: examples와 example_selector가 둘 다 제공되지 않은 경우.
        """
        if self.examples is not None:
            return self.examples
        if self.example_selector is not None:
            return await self.example_selector.aselect_examples(kwargs)
        msg = "One of 'examples' and 'example_selector' should be provided"
        raise ValueError(msg)


class FewShotPromptTemplate(_FewShotPromptTemplateMixin, StringPromptTemplate):
    """Few-shot 예제를 포함하는 프롬프트 템플릿."""

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스는 직렬화할 수 없으므로 False를 반환합니다."""
        return False

    validate_template: bool = False
    """템플릿 유효성 검사를 시도할지 여부."""

    example_prompt: PromptTemplate
    """개별 예제를 형식화하는 데 사용되는 PromptTemplate."""

    suffix: str
    """예제 뒤에 넣을 프롬프트 템플릿 문자열."""

    example_separator: str = "\n\n"
    """접두사, 예제 및 접미사를 결합하는 데 사용되는 문자열 구분자."""

    prefix: str = ""
    """예제 앞에 넣을 프롬프트 템플릿 문자열."""

    template_format: Literal["f-string", "jinja2"] = "f-string"
    """프롬프트 템플릿의 형식. 옵션: 'f-string', 'jinja2'."""

    def __init__(self, **kwargs: Any) -> None:
        """Few-shot 프롬프트 템플릿을 초기화합니다."""
        if "input_variables" not in kwargs and "example_prompt" in kwargs:
            kwargs["input_variables"] = kwargs["example_prompt"].input_variables
        super().__init__(**kwargs)

    @model_validator(mode="after")
    def template_is_valid(self) -> Self:
        """접두사, 접미사 및 입력 변수가 일관성이 있는지 확인합니다."""
        if self.validate_template:
            check_valid_template(
                self.prefix + self.suffix,
                self.template_format,
                self.input_variables + list(self.partial_variables),
            )
        elif self.template_format:
            self.input_variables = [
                var
                for var in get_template_variables(
                    self.prefix + self.suffix, self.template_format
                )
                if var not in self.partial_variables
            ]
        return self

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    def format(self, **kwargs: Any) -> str:
        """입력으로 프롬프트를 형식화하여 문자열을 생성합니다.

        이 메서드를 사용하여 프롬프트의 문자열 표현을 생성합니다.

        Args:
            **kwargs: 형식화에 사용할 키워드 인자.

        Returns:
            프롬프트의 문자열 표현.
        """
        kwargs = self._merge_partial_and_user_variables(**kwargs)
        # Get the examples to use.
        examples = self._get_examples(**kwargs)
        examples = [
            {k: e[k] for k in self.example_prompt.input_variables} for e in examples
        ]
        # Format the examples.
        example_strings = [
            self.example_prompt.format(**example) for example in examples
        ]
        # Create the overall template.
        pieces = [self.prefix, *example_strings, self.suffix]
        template = self.example_separator.join([piece for piece in pieces if piece])

        # Format the template with the input variables.
        return DEFAULT_FORMATTER_MAPPING[self.template_format](template, **kwargs)

    async def aformat(self, **kwargs: Any) -> str:
        """입력으로 프롬프트를 비동기적으로 형식화하여 문자열을 생성합니다.

        이 메서드를 사용하여 프롬프트의 문자열 표현을 생성합니다.

        Args:
            **kwargs: 형식화에 사용할 키워드 인자.

        Returns:
            프롬프트의 문자열 표현.
        """
        kwargs = self._merge_partial_and_user_variables(**kwargs)
        # Get the examples to use.
        examples = await self._aget_examples(**kwargs)
        examples = [
            {k: e[k] for k in self.example_prompt.input_variables} for e in examples
        ]
        # Format the examples.
        example_strings = [
            await self.example_prompt.aformat(**example) for example in examples
        ]
        # Create the overall template.
        pieces = [self.prefix, *example_strings, self.suffix]
        template = self.example_separator.join([piece for piece in pieces if piece])

        # Format the template with the input variables.
        return DEFAULT_FORMATTER_MAPPING[self.template_format](template, **kwargs)

    @property
    def _prompt_type(self) -> str:
        """프롬프트 타입 키를 반환합니다."""
        return "few_shot"

    def save(self, file_path: Path | str) -> None:
        """프롬프트 템플릿을 파일에 저장합니다.

        Args:
            file_path: 프롬프트 템플릿을 저장할 경로.

        Raises:
            ValueError: example_selector가 제공된 경우.
        """
        if self.example_selector:
            msg = "Saving an example selector is not currently supported"
            raise ValueError(msg)
        return super().save(file_path)


class FewShotChatMessagePromptTemplate(
    BaseChatPromptTemplate, _FewShotPromptTemplateMixin
):
    """Few-shot 예제를 지원하는 채팅 프롬프트 템플릿.

    이 프롬프트 템플릿이 생성하는 상위 레벨 구조는 접두사 메시지, 예제 메시지 및
    접미사 메시지로 구성된 메시지 리스트입니다.

    이 구조를 사용하면 다음과 같이 중간 예제가 있는 대화를 만들 수 있습니다:

        System: You are a helpful AI Assistant
        Human: What is 2+2?
        AI: 4
        Human: What is 2+3?
        AI: 5
        Human: What is 4+4?

    이 프롬프트 템플릿은 고정된 예제 리스트를 생성하거나 입력을 기반으로
    동적으로 예제를 선택하는 데 사용할 수 있습니다.

    Examples:
        Prompt template with a fixed list of examples (matching the sample
        conversation above):

        ```python
        from langchain_core.prompts import (
            FewShotChatMessagePromptTemplate,
            ChatPromptTemplate,
        )

        examples = [
            {"input": "2+2", "output": "4"},
            {"input": "2+3", "output": "5"},
        ]

        example_prompt = ChatPromptTemplate.from_messages(
            [
                ("human", "What is {input}?"),
                ("ai", "{output}"),
            ]
        )

        few_shot_prompt = FewShotChatMessagePromptTemplate(
            examples=examples,
            # This is a prompt template used to format each individual example.
            example_prompt=example_prompt,
        )

        final_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a helpful AI Assistant"),
                few_shot_prompt,
                ("human", "{input}"),
            ]
        )
        final_prompt.format(input="What is 4+4?")
        ```

        Prompt template with dynamically selected examples:

        ```python
        from langchain_core.prompts import SemanticSimilarityExampleSelector
        from langchain_core.embeddings import OpenAIEmbeddings
        from langchain_core.vectorstores import Chroma

        examples = [
            {"input": "2+2", "output": "4"},
            {"input": "2+3", "output": "5"},
            {"input": "2+4", "output": "6"},
            # ...
        ]

        to_vectorize = [" ".join(example.values()) for example in examples]
        embeddings = OpenAIEmbeddings()
        vectorstore = Chroma.from_texts(to_vectorize, embeddings, metadatas=examples)
        example_selector = SemanticSimilarityExampleSelector(vectorstore=vectorstore)

        from langchain_core import SystemMessage
        from langchain_core.prompts import HumanMessagePromptTemplate
        from langchain_core.prompts.few_shot import FewShotChatMessagePromptTemplate

        few_shot_prompt = FewShotChatMessagePromptTemplate(
            # Which variable(s) will be passed to the example selector.
            input_variables=["input"],
            example_selector=example_selector,
            # Define how each example will be formatted.
            # In this case, each example will become 2 messages:
            # 1 human, and 1 AI
            example_prompt=(
                HumanMessagePromptTemplate.from_template("{input}")
                + AIMessagePromptTemplate.from_template("{output}")
            ),
        )
        # Define the overall prompt.
        final_prompt = (
            SystemMessagePromptTemplate.from_template("You are a helpful AI Assistant")
            + few_shot_prompt
            + HumanMessagePromptTemplate.from_template("{input}")
        )
        # Show the prompt
        print(final_prompt.format_messages(input="What's 3+3?"))  # noqa: T201

        # Use within an LLM
        from langchain_core.chat_models import ChatAnthropic

        chain = final_prompt | ChatAnthropic(model="claude-3-haiku-20240307")
        chain.invoke({"input": "What's 3+3?"})
        ```
    """

    input_variables: list[str] = Field(default_factory=list)
    """프롬프트 템플릿이 example_selector에 전달할 변수 이름의 리스트
    (제공된 경우)."""

    example_prompt: BaseMessagePromptTemplate | BaseChatPromptTemplate
    """각 예제를 형식화하는 클래스."""

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스는 직렬화할 수 없으므로 False를 반환합니다."""
        return False

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    def format_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs를 메시지 리스트로 형식화합니다.

        Args:
            **kwargs: 메시지의 템플릿을 채우는 데 사용할 키워드 인자.

        Returns:
            모든 템플릿 변수가 채워진 형식화된 메시지 리스트.
        """
        # Get the examples to use.
        examples = self._get_examples(**kwargs)
        examples = [
            {k: e[k] for k in self.example_prompt.input_variables} for e in examples
        ]
        # Format the examples.
        return [
            message
            for example in examples
            for message in self.example_prompt.format_messages(**example)
        ]

    async def aformat_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs를 비동기적으로 메시지 리스트로 형식화합니다.

        Args:
            **kwargs: 메시지의 템플릿을 채우는 데 사용할 키워드 인자.

        Returns:
            모든 템플릿 변수가 채워진 형식화된 메시지 리스트.
        """
        # Get the examples to use.
        examples = await self._aget_examples(**kwargs)
        examples = [
            {k: e[k] for k in self.example_prompt.input_variables} for e in examples
        ]
        # Format the examples.
        return [
            message
            for example in examples
            for message in await self.example_prompt.aformat_messages(**example)
        ]

    def format(self, **kwargs: Any) -> str:
        """입력으로 프롬프트를 형식화하여 문자열을 생성합니다.

        이 메서드를 사용하여 채팅 메시지로 구성된 프롬프트의 문자열 표현을
        생성합니다.

        문자열 기반 완성 언어 모델에 제공하거나 디버깅하는 데 유용합니다.

        Args:
            **kwargs: 형식화에 사용할 키워드 인자.

        Returns:
            프롬프트의 문자열 표현
        """
        messages = self.format_messages(**kwargs)
        return get_buffer_string(messages)

    async def aformat(self, **kwargs: Any) -> str:
        """입력으로 프롬프트를 비동기적으로 형식화하여 문자열을 생성합니다.

        이 메서드를 사용하여 채팅 메시지로 구성된 프롬프트의 문자열 표현을
        생성합니다.

        문자열 기반 완성 언어 모델에 제공하거나 디버깅하는 데 유용합니다.

        Args:
            **kwargs: 형식화에 사용할 키워드 인자.

        Returns:
            프롬프트의 문자열 표현
        """
        messages = await self.aformat_messages(**kwargs)
        return get_buffer_string(messages)

    @override
    def pretty_repr(self, html: bool = False) -> str:
        """프롬프트 템플릿의 예쁜 표현을 반환합니다.

        Args:
            html: HTML 형식의 문자열을 반환할지 여부.

        Returns:
            프롬프트 템플릿의 예쁜 표현.
        """
        raise NotImplementedError
