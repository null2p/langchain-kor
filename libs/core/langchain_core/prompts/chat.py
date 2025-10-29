"""채팅 프롬프트 템플릿."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    TypedDict,
    TypeVar,
    cast,
    overload,
)

from pydantic import (
    Field,
    PositiveInt,
    SkipValidation,
    model_validator,
)
from typing_extensions import Self, override

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    convert_to_messages,
)
from langchain_core.messages.base import get_msg_title_repr
from langchain_core.prompt_values import ChatPromptValue, ImageURL
from langchain_core.prompts.base import BasePromptTemplate
from langchain_core.prompts.dict import DictPromptTemplate
from langchain_core.prompts.image import ImagePromptTemplate
from langchain_core.prompts.message import (
    BaseMessagePromptTemplate,
)
from langchain_core.prompts.prompt import PromptTemplate
from langchain_core.prompts.string import (
    PromptTemplateFormat,
    StringPromptTemplate,
    get_template_variables,
)
from langchain_core.utils import get_colored_text
from langchain_core.utils.interactive_env import is_interactive_env

if TYPE_CHECKING:
    from collections.abc import Sequence


class MessagesPlaceholder(BaseMessagePromptTemplate):
    """변수가 이미 메시지 리스트라고 가정하는 프롬프트 템플릿.

    메시지 리스트를 전달하는 데 사용할 수 있는 플레이스홀더입니다.

    직접 사용:

        ```python
        from langchain_core.prompts import MessagesPlaceholder

        prompt = MessagesPlaceholder("history")
        prompt.format_messages()  # raises KeyError

        prompt = MessagesPlaceholder("history", optional=True)
        prompt.format_messages()  # returns empty list []

        prompt.format_messages(
            history=[
                ("system", "You are an AI assistant."),
                ("human", "Hello!"),
            ]
        )
        # -> [
        #     SystemMessage(content="You are an AI assistant."),
        #     HumanMessage(content="Hello!"),
        # ]
        ```

    채팅 기록으로 프롬프트 구축:

        ```python
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a helpful assistant."),
                MessagesPlaceholder("history"),
                ("human", "{question}"),
            ]
        )
        prompt.invoke(
            {
                "history": [("human", "what's 5 + 2"), ("ai", "5 + 2 is 7")],
                "question": "now multiply that by 4",
            }
        )
        # -> ChatPromptValue(messages=[
        #     SystemMessage(content="You are a helpful assistant."),
        #     HumanMessage(content="what's 5 + 2"),
        #     AIMessage(content="5 + 2 is 7"),
        #     HumanMessage(content="now multiply that by 4"),
        # ])
        ```

    메시지 개수 제한:

        ```python
        from langchain_core.prompts import MessagesPlaceholder

        prompt = MessagesPlaceholder("history", n_messages=1)

        prompt.format_messages(
            history=[
                ("system", "You are an AI assistant."),
                ("human", "Hello!"),
            ]
        )
        # -> [
        #     HumanMessage(content="Hello!"),
        # ]
        ```
    """

    variable_name: str
    """메시지로 사용할 변수 이름."""

    optional: bool = False
    """`True`이면 format_messages를 인수 없이 호출할 수 있으며 빈 리스트를 반환합니다.
        `False`이면 값이 빈 리스트이더라도 `variable_name` 이름의 인수를 전달해야 합니다."""

    n_messages: PositiveInt | None = None
    """포함할 최대 메시지 개수. `None`이면 모든 메시지를 포함합니다.
    """

    def __init__(
        self, variable_name: str, *, optional: bool = False, **kwargs: Any
    ) -> None:
        """메시지 플레이스홀더를 생성합니다.

        Args:
            variable_name: 메시지로 사용할 변수 이름.
            optional: `True`이면 format_messages를 인수 없이 호출할 수 있으며 빈 리스트를
                반환합니다. `False`이면 값이 빈 리스트이더라도 `variable_name` 이름의 인수를
                전달해야 합니다.
        """
        # mypy can't detect the init which is defined in the parent class
        # b/c these are BaseModel classes.
        super().__init__(variable_name=variable_name, optional=optional, **kwargs)

    def format_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs로부터 메시지를 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            BaseMessage 리스트.

        Raises:
            ValueError: 변수가 메시지 리스트가 아닌 경우.
        """
        value = (
            kwargs.get(self.variable_name, [])
            if self.optional
            else kwargs[self.variable_name]
        )
        if not isinstance(value, list):
            msg = (
                f"변수 {self.variable_name}는 기본 메시지의 리스트여야 합니다, "
                f"받은 값: {value} (타입: {type(value)})"
            )
            raise ValueError(msg)  # noqa: TRY004
        value = convert_to_messages(value)
        if self.n_messages:
            value = value[-self.n_messages :]
        return value

    @property
    def input_variables(self) -> list[str]:
        """이 프롬프트 템플릿의 입력 변수.

        Returns:
            입력 변수 이름 리스트.
        """
        return [self.variable_name] if not self.optional else []

    @override
    def pretty_repr(self, html: bool = False) -> str:
        """사람이 읽을 수 있는 표현.

        Args:
            html: HTML로 포맷할지 여부.

        Returns:
            사람이 읽을 수 있는 표현.
        """
        var = "{" + self.variable_name + "}"
        if html:
            title = get_msg_title_repr("Messages Placeholder", bold=True)
            var = get_colored_text(var, "yellow")
        else:
            title = get_msg_title_repr("Messages Placeholder")
        return f"{title}\n\n{var}"


MessagePromptTemplateT = TypeVar(
    "MessagePromptTemplateT", bound="BaseStringMessagePromptTemplate"
)
"""메시지 프롬프트 템플릿의 타입 변수."""


class BaseStringMessagePromptTemplate(BaseMessagePromptTemplate, ABC):
    """문자열 프롬프트 템플릿을 사용하는 메시지 프롬프트 템플릿의 기본 클래스."""

    prompt: StringPromptTemplate
    """문자열 프롬프트 템플릿."""
    additional_kwargs: dict = Field(default_factory=dict)
    """프롬프트 템플릿에 전달할 추가 키워드 인수."""

    @classmethod
    def from_template(
        cls,
        template: str,
        template_format: PromptTemplateFormat = "f-string",
        partial_variables: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Self:
        """문자열 템플릿에서 클래스를 생성합니다.

        Args:
            template: 템플릿.
            template_format: 템플릿의 형식.
            partial_variables: 템플릿을 부분적으로 채우는 데 사용할 수 있는 변수 딕셔너리.
                예를 들어, 템플릿이 `"{variable1} {variable2}"`이고 `partial_variables`가
                `{"variable1": "foo"}`이면 최종 프롬프트는 `"foo {variable2}"`가 됩니다.

            **kwargs: 생성자에 전달할 키워드 인수.

        Returns:
            이 클래스의 새 인스턴스.
        """
        prompt = PromptTemplate.from_template(
            template,
            template_format=template_format,
            partial_variables=partial_variables,
        )
        return cls(prompt=prompt, **kwargs)

    @classmethod
    def from_template_file(
        cls,
        template_file: str | Path,
        **kwargs: Any,
    ) -> Self:
        """템플릿 파일로부터 클래스를 생성합니다.

        Args:
            template_file: 템플릿 파일 경로. 문자열 또는 Path.
            **kwargs: 생성자에 전달할 키워드 인수.

        Returns:
            이 클래스의 새 인스턴스.
        """
        prompt = PromptTemplate.from_file(template_file)
        return cls(prompt=prompt, **kwargs)

    @abstractmethod
    def format(self, **kwargs: Any) -> BaseMessage:
        """프롬프트 템플릿을 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            포맷된 메시지.
        """

    async def aformat(self, **kwargs: Any) -> BaseMessage:
        """프롬프트 템플릿을 비동기적으로 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            포맷된 메시지.
        """
        return self.format(**kwargs)

    def format_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs로부터 메시지를 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            BaseMessage 리스트.
        """
        return [self.format(**kwargs)]

    async def aformat_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs로부터 메시지를 비동기적으로 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            BaseMessage 리스트.
        """
        return [await self.aformat(**kwargs)]

    @property
    def input_variables(self) -> list[str]:
        """이 프롬프트 템플릿의 입력 변수.

        Returns:
            입력 변수 이름 리스트.
        """
        return self.prompt.input_variables

    @override
    def pretty_repr(self, html: bool = False) -> str:
        """사람이 읽을 수 있는 표현.

        Args:
            html: HTML로 포맷할지 여부.

        Returns:
            사람이 읽을 수 있는 표현.
        """
        # TODO: Handle partials
        title = self.__class__.__name__.replace("MessagePromptTemplate", " Message")
        title = get_msg_title_repr(title, bold=html)
        return f"{title}\n\n{self.prompt.pretty_repr(html=html)}"


class ChatMessagePromptTemplate(BaseStringMessagePromptTemplate):
    """채팅 메시지 프롬프트 템플릿."""

    role: str
    """메시지의 역할."""

    def format(self, **kwargs: Any) -> BaseMessage:
        """프롬프트 템플릿을 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            포맷된 메시지.
        """
        text = self.prompt.format(**kwargs)
        return ChatMessage(
            content=text, role=self.role, additional_kwargs=self.additional_kwargs
        )

    async def aformat(self, **kwargs: Any) -> BaseMessage:
        """프롬프트 템플릿을 비동기적으로 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            포맷된 메시지.
        """
        text = await self.prompt.aformat(**kwargs)
        return ChatMessage(
            content=text, role=self.role, additional_kwargs=self.additional_kwargs
        )


class _TextTemplateParam(TypedDict, total=False):
    text: str | dict


class _ImageTemplateParam(TypedDict, total=False):
    image_url: str | dict


class _StringImageMessagePromptTemplate(BaseMessagePromptTemplate):
    """사용자로부터 전송된 메시지인 Human 메시지 프롬프트 템플릿."""

    prompt: (
        StringPromptTemplate
        | list[StringPromptTemplate | ImagePromptTemplate | DictPromptTemplate]
    )
    """프롬프트 템플릿."""
    additional_kwargs: dict = Field(default_factory=dict)
    """프롬프트 템플릿에 전달할 추가 키워드 인수."""

    _msg_class: type[BaseMessage]

    @classmethod
    def from_template(
        cls: type[Self],
        template: str
        | list[str | _TextTemplateParam | _ImageTemplateParam | dict[str, Any]],
        template_format: PromptTemplateFormat = "f-string",
        *,
        partial_variables: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Self:
        """문자열 템플릿으로부터 클래스를 생성합니다.

        Args:
            template: 템플릿.
            template_format: 템플릿의 형식.
                옵션: 'f-string', 'mustache', 'jinja2'.
            partial_variables: 부분적으로 사용할 수 있는 변수 딕셔너리.

            **kwargs: 생성자에 전달할 키워드 인수.

        Returns:
            이 클래스의 새 인스턴스.

        Raises:
            ValueError: 템플릿이 문자열 또는 문자열 리스트가 아닌 경우.
        """
        if isinstance(template, str):
            prompt: StringPromptTemplate | list = PromptTemplate.from_template(
                template,
                template_format=template_format,
                partial_variables=partial_variables,
            )
            return cls(prompt=prompt, **kwargs)
        if isinstance(template, list):
            if (partial_variables is not None) and len(partial_variables) > 0:
                msg = "부분 변수는 템플릿 리스트에서 지원되지 않습니다."
                raise ValueError(msg)
            prompt = []
            for tmpl in template:
                if isinstance(tmpl, str) or (
                    isinstance(tmpl, dict)
                    and "text" in tmpl
                    and set(tmpl.keys()) <= {"type", "text"}
                ):
                    if isinstance(tmpl, str):
                        text: str = tmpl
                    else:
                        text = cast("_TextTemplateParam", tmpl)["text"]  # type: ignore[assignment]
                    prompt.append(
                        PromptTemplate.from_template(
                            text, template_format=template_format
                        )
                    )
                elif (
                    isinstance(tmpl, dict)
                    and "image_url" in tmpl
                    and set(tmpl.keys())
                    <= {
                        "type",
                        "image_url",
                    }
                ):
                    img_template = cast("_ImageTemplateParam", tmpl)["image_url"]
                    input_variables = []
                    if isinstance(img_template, str):
                        variables = get_template_variables(
                            img_template, template_format
                        )
                        if variables:
                            if len(variables) > 1:
                                msg = (
                                    "이미지 템플릿당 하나의 포맷 변수만 허용됩니다."
                                    f"\n받은 값: {variables}"
                                    f"\n출처: {tmpl}"
                                )
                                raise ValueError(msg)
                            input_variables = [variables[0]]
                        img_template = {"url": img_template}
                        img_template_obj = ImagePromptTemplate(
                            input_variables=input_variables,
                            template=img_template,
                            template_format=template_format,
                        )
                    elif isinstance(img_template, dict):
                        img_template = dict(img_template)
                        for key in ["url", "path", "detail"]:
                            if key in img_template:
                                input_variables.extend(
                                    get_template_variables(
                                        img_template[key], template_format
                                    )
                                )
                        img_template_obj = ImagePromptTemplate(
                            input_variables=input_variables,
                            template=img_template,
                            template_format=template_format,
                        )
                    else:
                        msg = f"잘못된 이미지 템플릿: {tmpl}"
                        raise ValueError(msg)
                    prompt.append(img_template_obj)
                elif isinstance(tmpl, dict):
                    if template_format == "jinja2":
                        msg = (
                            "jinja2는 안전하지 않으며 딕셔너리로 표현된 템플릿에서 지원되지 않습니다. "
                            "'f-string' 또는 'mustache' 형식을 사용하세요."
                        )
                        raise ValueError(msg)
                    data_template_obj = DictPromptTemplate(
                        template=cast("dict[str, Any]", tmpl),
                        template_format=template_format,
                    )
                    prompt.append(data_template_obj)
                else:
                    msg = f"잘못된 템플릿: {tmpl}"
                    raise ValueError(msg)
            return cls(prompt=prompt, **kwargs)
        msg = f"잘못된 템플릿: {template}"
        raise ValueError(msg)

    @classmethod
    def from_template_file(
        cls: type[Self],
        template_file: str | Path,
        input_variables: list[str],
        **kwargs: Any,
    ) -> Self:
        """템플릿 파일로부터 클래스를 생성합니다.

        Args:
            template_file: 템플릿 파일 경로. 문자열 또는 Path.
            input_variables: 입력 변수 리스트.
            **kwargs: 생성자에 전달할 키워드 인수.

        Returns:
            이 클래스의 새 인스턴스.
        """
        template = Path(template_file).read_text(encoding="utf-8")
        return cls.from_template(template, input_variables=input_variables, **kwargs)

    def format_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs로부터 메시지를 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            BaseMessage 리스트.
        """
        return [self.format(**kwargs)]

    async def aformat_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs로부터 메시지를 비동기적으로 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            BaseMessage 리스트.
        """
        return [await self.aformat(**kwargs)]

    @property
    def input_variables(self) -> list[str]:
        """이 프롬프트 템플릿의 입력 변수.

        Returns:
            입력 변수 이름 리스트.
        """
        prompts = self.prompt if isinstance(self.prompt, list) else [self.prompt]
        return [iv for prompt in prompts for iv in prompt.input_variables]

    def format(self, **kwargs: Any) -> BaseMessage:
        """프롬프트 템플릿을 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            포맷된 메시지.
        """
        if isinstance(self.prompt, StringPromptTemplate):
            text = self.prompt.format(**kwargs)
            return self._msg_class(
                content=text, additional_kwargs=self.additional_kwargs
            )
        content: list = []
        for prompt in self.prompt:
            inputs = {var: kwargs[var] for var in prompt.input_variables}
            if isinstance(prompt, StringPromptTemplate):
                formatted: str | ImageURL | dict[str, Any] = prompt.format(**inputs)
                content.append({"type": "text", "text": formatted})
            elif isinstance(prompt, ImagePromptTemplate):
                formatted = prompt.format(**inputs)
                content.append({"type": "image_url", "image_url": formatted})
            elif isinstance(prompt, DictPromptTemplate):
                formatted = prompt.format(**inputs)
                content.append(formatted)
        return self._msg_class(
            content=content, additional_kwargs=self.additional_kwargs
        )

    async def aformat(self, **kwargs: Any) -> BaseMessage:
        """프롬프트 템플릿을 비동기적으로 포맷합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            포맷된 메시지.
        """
        if isinstance(self.prompt, StringPromptTemplate):
            text = await self.prompt.aformat(**kwargs)
            return self._msg_class(
                content=text, additional_kwargs=self.additional_kwargs
            )
        content: list = []
        for prompt in self.prompt:
            inputs = {var: kwargs[var] for var in prompt.input_variables}
            if isinstance(prompt, StringPromptTemplate):
                formatted: str | ImageURL | dict[str, Any] = await prompt.aformat(
                    **inputs
                )
                content.append({"type": "text", "text": formatted})
            elif isinstance(prompt, ImagePromptTemplate):
                formatted = await prompt.aformat(**inputs)
                content.append({"type": "image_url", "image_url": formatted})
            elif isinstance(prompt, DictPromptTemplate):
                formatted = prompt.format(**inputs)
                content.append(formatted)
        return self._msg_class(
            content=content, additional_kwargs=self.additional_kwargs
        )

    @override
    def pretty_repr(self, html: bool = False) -> str:
        """사람이 읽을 수 있는 표현.

        Args:
            html: HTML로 포맷할지 여부.

        Returns:
            사람이 읽을 수 있는 표현.
        """
        # TODO: Handle partials
        title = self.__class__.__name__.replace("MessagePromptTemplate", " Message")
        title = get_msg_title_repr(title, bold=html)
        prompts = self.prompt if isinstance(self.prompt, list) else [self.prompt]
        prompt_reprs = "\n\n".join(prompt.pretty_repr(html=html) for prompt in prompts)
        return f"{title}\n\n{prompt_reprs}"


class HumanMessagePromptTemplate(_StringImageMessagePromptTemplate):
    """사용자로부터 전송된 메시지인 Human 메시지 프롬프트 템플릿."""

    _msg_class: type[BaseMessage] = HumanMessage


class AIMessagePromptTemplate(_StringImageMessagePromptTemplate):
    """AI로부터 전송된 메시지인 AI 메시지 프롬프트 템플릿."""

    _msg_class: type[BaseMessage] = AIMessage


class SystemMessagePromptTemplate(_StringImageMessagePromptTemplate):
    """시스템 메시지 프롬프트 템플릿.

    사용자에게 전송되지 않는 메시지입니다.
    """

    _msg_class: type[BaseMessage] = SystemMessage


class BaseChatPromptTemplate(BasePromptTemplate, ABC):
    """채팅 프롬프트 템플릿의 기본 클래스."""

    @property
    @override
    def lc_attributes(self) -> dict:
        return {"input_variables": self.input_variables}

    def format(self, **kwargs: Any) -> str:
        """채팅 템플릿을 문자열로 포맷합니다.

        Args:
            **kwargs: 이 채팅 템플릿의 모든 템플릿 메시지에서 템플릿 변수를 채우는 데 사용할
                키워드 인수.

        Returns:
            포맷된 문자열.
        """
        return self.format_prompt(**kwargs).to_string()

    async def aformat(self, **kwargs: Any) -> str:
        """채팅 템플릿을 비동기적으로 문자열로 포맷합니다.

        Args:
            **kwargs: 이 채팅 템플릿의 모든 템플릿 메시지에서 템플릿 변수를 채우는 데 사용할
                키워드 인수.

        Returns:
            포맷된 문자열.
        """
        return (await self.aformat_prompt(**kwargs)).to_string()

    def format_prompt(self, **kwargs: Any) -> ChatPromptValue:
        """프롬프트를 포맷합니다. ChatPromptValue를 반환해야 합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            ChatPromptValue.
        """
        messages = self.format_messages(**kwargs)
        return ChatPromptValue(messages=messages)

    async def aformat_prompt(self, **kwargs: Any) -> ChatPromptValue:
        """프롬프트를 비동기적으로 포맷합니다. ChatPromptValue를 반환해야 합니다.

        Args:
            **kwargs: 포맷팅에 사용할 키워드 인수.

        Returns:
            PromptValue.
        """
        messages = await self.aformat_messages(**kwargs)
        return ChatPromptValue(messages=messages)

    @abstractmethod
    def format_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs를 메시지 리스트로 포맷합니다.

        Returns:
            메시지 리스트.
        """

    async def aformat_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """kwargs를 비동기적으로 메시지 리스트로 포맷합니다.

        Returns:
            메시지 리스트.
        """
        return self.format_messages(**kwargs)

    def pretty_repr(
        self,
        html: bool = False,  # noqa: FBT001,FBT002
    ) -> str:
        """사람이 읽을 수 있는 표현.

        Args:
            html: HTML로 포맷할지 여부.

        Returns:
            사람이 읽을 수 있는 표현.
        """
        raise NotImplementedError

    def pretty_print(self) -> None:
        """사람이 읽을 수 있는 표현을 출력합니다."""
        print(self.pretty_repr(html=is_interactive_env()))  # noqa: T201


MessageLike = BaseMessagePromptTemplate | BaseMessage | BaseChatPromptTemplate

MessageLikeRepresentation = (
    MessageLike
    | tuple[str | type, str | list[dict] | list[object]]
    | str
    | dict[str, Any]
)


class ChatPromptTemplate(BaseChatPromptTemplate):
    """채팅 모델용 프롬프트 템플릿.

    채팅 모델용 유연한 템플릿 프롬프트를 생성하는 데 사용합니다.

    Examples:
        !!! warning "0.2.24에서 동작 변경"
            `ChatPromptTemplate.from_messages()`가 지원하는 모든 Message-like 형식을
            `ChatPromptTemplate()` 초기화에 직접 전달할 수 있습니다.

        ```python
        from langchain_core.prompts import ChatPromptTemplate

        template = ChatPromptTemplate(
            [
                ("system", "You are a helpful AI bot. Your name is {name}."),
                ("human", "Hello, how are you doing?"),
                ("ai", "I'm doing well, thanks!"),
                ("human", "{user_input}"),
            ]
        )

        prompt_value = template.invoke(
            {
                "name": "Bob",
                "user_input": "What is your name?",
            }
        )
        # Output:
        # ChatPromptValue(
        #    messages=[
        #        SystemMessage(content='You are a helpful AI bot. Your name is Bob.'),
        #        HumanMessage(content='Hello, how are you doing?'),
        #        AIMessage(content="I'm doing well, thanks!"),
        #        HumanMessage(content='What is your name?')
        #    ]
        # )
        ```

    Messages Placeholder:

        ```python
        # Human/AI/Tool/Function 메시지 외에도
        # 클래스를 직접 사용하거나 단축 튜플 구문을 사용하여
        # MessagesPlaceholder로 템플릿을 초기화할 수 있습니다:

        template = ChatPromptTemplate(
            [
                ("system", "You are a helpful AI bot."),
                # 템플릿이 "conversation" 키 아래에서 선택적 메시지 리스트를 받는다는 의미
                ("placeholder", "{conversation}"),
                # 동등하게:
                # MessagesPlaceholder(variable_name="conversation", optional=True)
            ]
        )

        prompt_value = template.invoke(
            {
                "conversation": [
                    ("human", "Hi!"),
                    ("ai", "How can I assist you today?"),
                    ("human", "Can you make me an ice cream sundae?"),
                    ("ai", "No."),
                ]
            }
        )

        # Output:
        # ChatPromptValue(
        #    messages=[
        #        SystemMessage(content='You are a helpful AI bot.'),
        #        HumanMessage(content='Hi!'),
        #        AIMessage(content='How can I assist you today?'),
        #        HumanMessage(content='Can you make me an ice cream sundae?'),
        #        AIMessage(content='No.'),
        #    ]
        # )
        ```

    단일 변수 템플릿:

        프롬프트에 단일 입력 변수만 있는 경우 (즉, "{variable_name}"의 인스턴스가 1개),
        그리고 딕셔너리가 아닌 객체로 템플릿을 호출하면, 프롬프트 템플릿은
        제공된 인수를 해당 변수 위치에 주입합니다.


        ```python
        from langchain_core.prompts import ChatPromptTemplate

        template = ChatPromptTemplate(
            [
                ("system", "You are a helpful AI bot. Your name is Carl."),
                ("human", "{user_input}"),
            ]
        )

        prompt_value = template.invoke("Hello, there!")
        # 다음과 동등:
        # prompt_value = template.invoke({"user_input": "Hello, there!"})

        # Output:
        #  ChatPromptValue(
        #     messages=[
        #         SystemMessage(content='You are a helpful AI bot. Your name is Carl.'),
        #         HumanMessage(content='Hello, there!'),
        #     ]
        # )
        ```
    """  # noqa: E501

    messages: Annotated[list[MessageLike], SkipValidation()]
    """메시지 프롬프트 템플릿 또는 메시지로 구성된 메시지 리스트."""
    validate_template: bool = False
    """템플릿 유효성 검사를 시도할지 여부."""

    def __init__(
        self,
        messages: Sequence[MessageLikeRepresentation],
        *,
        template_format: PromptTemplateFormat = "f-string",
        **kwargs: Any,
    ) -> None:
        """다양한 메시지 형식으로부터 채팅 프롬프트 템플릿을 생성합니다.

        Args:
            messages: 메시지 표현의 시퀀스.
                메시지는 다음 형식으로 표현될 수 있습니다:
                (1) BaseMessagePromptTemplate, (2) BaseMessage, (3) 2-튜플
                (메시지 타입, 템플릿); 예: ("human", "{user_input}"),
                (4) 2-튜플 (메시지 클래스, 템플릿), (5) 문자열 - ("human", template)의 단축 표현;
                예: "{user_input}".
            template_format: 템플릿의 형식.
            input_variables: 프롬프트의 입력으로 필요한 변수 이름 리스트.
            optional_variables: 선택적인 플레이스홀더 또는 MessagePlaceholder의 변수 이름 리스트.
                이러한 변수는 프롬프트로부터 자동으로 추론되며 사용자가 제공할 필요가 없습니다.
            partial_variables: 프롬프트 템플릿이 가지고 있는 부분 변수의 딕셔너리.
                부분 변수는 템플릿을 채워서 프롬프트를 호출할 때마다 전달할 필요가 없도록 합니다.
            validate_template: 템플릿의 유효성을 검사할지 여부.
            input_types: 프롬프트 템플릿이 기대하는 변수 타입의 딕셔너리.
                제공되지 않으면 모든 변수는 문자열로 가정됩니다.

        Examples:
            메시지 템플릿 리스트로부터 인스턴스화:

            ```python
            template = ChatPromptTemplate(
                [
                    ("human", "Hello, how are you?"),
                    ("ai", "I'm doing well, thanks!"),
                    ("human", "That's good to hear."),
                ]
            )
            ```

            혼합된 메시지 형식으로부터 인스턴스화:

            ```python
            template = ChatPromptTemplate(
                [
                    SystemMessage(content="hello"),
                    ("human", "Hello, how are you?"),
                ]
            )
            ```
        """
        messages_ = [
            _convert_to_message_template(message, template_format)
            for message in messages
        ]

        # 메시지로부터 입력 변수를 자동으로 추론
        input_vars: set[str] = set()
        optional_variables: set[str] = set()
        partial_vars: dict[str, Any] = {}
        for _message in messages_:
            if isinstance(_message, MessagesPlaceholder) and _message.optional:
                partial_vars[_message.variable_name] = []
                optional_variables.add(_message.variable_name)
            elif isinstance(
                _message, (BaseChatPromptTemplate, BaseMessagePromptTemplate)
            ):
                input_vars.update(_message.input_variables)

        kwargs = {
            "input_variables": sorted(input_vars),
            "optional_variables": sorted(optional_variables),
            "partial_variables": partial_vars,
            **kwargs,
        }
        cast("type[ChatPromptTemplate]", super()).__init__(messages=messages_, **kwargs)

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "prompts", "chat"]`
        """
        return ["langchain", "prompts", "chat"]

    def __add__(self, other: Any) -> ChatPromptTemplate:
        """두 프롬프트 템플릿을 결합합니다.

        Args:
            other: 다른 프롬프트 템플릿.

        Returns:
            결합된 프롬프트 템플릿.
        """
        partials = {**self.partial_variables}

        # ChatPromptTemplate이 아닐 수 있으므로 other에 partial variables가 있는지 확인 필요
        if hasattr(other, "partial_variables") and other.partial_variables:
            partials.update(other.partial_variables)

        # 쉬운 결합을 허용
        if isinstance(other, ChatPromptTemplate):
            return ChatPromptTemplate(messages=self.messages + other.messages).partial(
                **partials
            )
        if isinstance(
            other, (BaseMessagePromptTemplate, BaseMessage, BaseChatPromptTemplate)
        ):
            return ChatPromptTemplate(messages=[*self.messages, other]).partial(
                **partials
            )
        if isinstance(other, (list, tuple)):
            other_ = ChatPromptTemplate.from_messages(other)
            return ChatPromptTemplate(messages=self.messages + other_.messages).partial(
                **partials
            )
        if isinstance(other, str):
            prompt = HumanMessagePromptTemplate.from_template(other)
            return ChatPromptTemplate(messages=[*self.messages, prompt]).partial(
                **partials
            )
        msg = f"+ 연산자에 지원되지 않는 피연산자 타입: {type(other)}"
        raise NotImplementedError(msg)

    @model_validator(mode="before")
    @classmethod
    def validate_input_variables(cls, values: dict) -> Any:
        """입력 변수의 유효성을 검사합니다.

        input_variables가 설정되지 않은 경우, 메시지의 모든 입력 변수의 합집합으로 설정됩니다.

        Args:
            values: 검증할 값.

        Returns:
            검증된 값.

        Raises:
            ValueError: 입력 변수가 일치하지 않는 경우.
        """
        messages = values["messages"]
        input_vars: set = set()
        optional_variables = set()
        input_types: dict[str, Any] = values.get("input_types", {})
        for message in messages:
            if isinstance(message, (BaseMessagePromptTemplate, BaseChatPromptTemplate)):
                input_vars.update(message.input_variables)
            if isinstance(message, MessagesPlaceholder):
                if "partial_variables" not in values:
                    values["partial_variables"] = {}
                if (
                    message.optional
                    and message.variable_name not in values["partial_variables"]
                ):
                    values["partial_variables"][message.variable_name] = []
                    optional_variables.add(message.variable_name)
                if message.variable_name not in input_types:
                    input_types[message.variable_name] = list[AnyMessage]
        if "partial_variables" in values:
            input_vars -= set(values["partial_variables"])
        if optional_variables:
            input_vars -= optional_variables
        if "input_variables" in values and values.get("validate_template"):
            if input_vars != set(values["input_variables"]):
                msg = (
                    "input_variables가 일치하지 않습니다. "
                    f"기대값: {input_vars}. "
                    f"받은 값: {values['input_variables']}"
                )
                raise ValueError(msg)
        else:
            values["input_variables"] = sorted(input_vars)
        if optional_variables:
            values["optional_variables"] = sorted(optional_variables)
        values["input_types"] = input_types
        return values

    @classmethod
    def from_template(cls, template: str, **kwargs: Any) -> ChatPromptTemplate:
        """템플릿 문자열로부터 채팅 프롬프트 템플릿을 생성합니다.

        사람으로부터의 단일 메시지로 구성된 채팅 템플릿을 생성합니다.

        Args:
            template: 템플릿 문자열
            **kwargs: 생성자에 전달할 키워드 인수.

        Returns:
            이 클래스의 새 인스턴스.
        """
        prompt_template = PromptTemplate.from_template(template, **kwargs)
        message = HumanMessagePromptTemplate(prompt=prompt_template)
        return cls.from_messages([message])

    @classmethod
    def from_messages(
        cls,
        messages: Sequence[MessageLikeRepresentation],
        template_format: PromptTemplateFormat = "f-string",
    ) -> ChatPromptTemplate:
        """다양한 메시지 형식으로부터 채팅 프롬프트 템플릿을 생성합니다.

        Examples:
            메시지 템플릿 리스트로부터 인스턴스화:

            ```python
            template = ChatPromptTemplate.from_messages(
                [
                    ("human", "Hello, how are you?"),
                    ("ai", "I'm doing well, thanks!"),
                    ("human", "That's good to hear."),
                ]
            )
            ```

            혼합된 메시지 형식으로부터 인스턴스화:

            ```python
            template = ChatPromptTemplate.from_messages(
                [
                    SystemMessage(content="hello"),
                    ("human", "Hello, how are you?"),
                ]
            )
            ```
        Args:
            messages: 메시지 표현의 시퀀스.
                메시지는 다음 형식으로 표현될 수 있습니다:
                (1) BaseMessagePromptTemplate, (2) BaseMessage, (3) 2-튜플
                (메시지 타입, 템플릿); 예: ("human", "{user_input}"),
                (4) 2-튜플 (메시지 클래스, 템플릿), (5) 문자열 - ("human", template)의 단축 표현;
                예: "{user_input}".
            template_format: 템플릿의 형식.

        Returns:
            채팅 프롬프트 템플릿.

        """
        return cls(messages, template_format=template_format)

    def format_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """채팅 템플릿을 완성된 메시지 리스트로 포맷합니다.

        Args:
            **kwargs: 이 채팅 템플릿의 모든 템플릿 메시지에서 템플릿 변수를 채우는 데 사용할
                키워드 인수.

        Raises:
            ValueError: 메시지가 예상치 못한 타입인 경우.

        Returns:
            포맷된 메시지 리스트.
        """
        kwargs = self._merge_partial_and_user_variables(**kwargs)
        result = []
        for message_template in self.messages:
            if isinstance(message_template, BaseMessage):
                result.extend([message_template])
            elif isinstance(
                message_template, (BaseMessagePromptTemplate, BaseChatPromptTemplate)
            ):
                message = message_template.format_messages(**kwargs)
                result.extend(message)
            else:
                msg = f"예상치 못한 입력: {message_template}"
                raise ValueError(msg)  # noqa: TRY004
        return result

    async def aformat_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """채팅 템플릿을 비동기적으로 완성된 메시지 리스트로 포맷합니다.

        Args:
            **kwargs: 이 채팅 템플릿의 모든 템플릿 메시지에서 템플릿 변수를 채우는 데 사용할
                키워드 인수.

        Returns:
            포맷된 메시지 리스트.

        Raises:
            ValueError: 예상치 못한 입력인 경우.
        """
        kwargs = self._merge_partial_and_user_variables(**kwargs)
        result = []
        for message_template in self.messages:
            if isinstance(message_template, BaseMessage):
                result.extend([message_template])
            elif isinstance(
                message_template, (BaseMessagePromptTemplate, BaseChatPromptTemplate)
            ):
                message = await message_template.aformat_messages(**kwargs)
                result.extend(message)
            else:
                msg = f"예상치 못한 입력: {message_template}"
                raise ValueError(msg)  # noqa:TRY004
        return result

    def partial(self, **kwargs: Any) -> ChatPromptTemplate:
        """일부 입력 변수가 이미 채워진 새로운 ChatPromptTemplate을 가져옵니다.

        Args:
            **kwargs: 템플릿 변수를 채우는 데 사용할 키워드 인수.
                입력 변수의 하위 집합이어야 합니다.

        Returns:
            새로운 ChatPromptTemplate.


        Example:
            ```python
            from langchain_core.prompts import ChatPromptTemplate

            template = ChatPromptTemplate.from_messages(
                [
                    ("system", "You are an AI assistant named {name}."),
                    ("human", "Hi I'm {user}"),
                    ("ai", "Hi there, {user}, I'm {name}."),
                    ("human", "{input}"),
                ]
            )
            template2 = template.partial(user="Lucy", name="R2D2")

            template2.format_messages(input="hello")
            ```
        """
        prompt_dict = self.__dict__.copy()
        prompt_dict["input_variables"] = list(
            set(self.input_variables).difference(kwargs)
        )
        prompt_dict["partial_variables"] = {**self.partial_variables, **kwargs}
        return type(self)(**prompt_dict)

    def append(self, message: MessageLikeRepresentation) -> None:
        """채팅 템플릿의 끝에 메시지를 추가합니다.

        Args:
            message: 추가할 메시지의 표현.
        """
        self.messages.append(_convert_to_message_template(message))

    def extend(self, messages: Sequence[MessageLikeRepresentation]) -> None:
        """메시지 시퀀스로 채팅 템플릿을 확장합니다.

        Args:
            messages: 추가할 메시지 표현의 시퀀스.
        """
        self.messages.extend(
            [_convert_to_message_template(message) for message in messages]
        )

    @overload
    def __getitem__(self, index: int) -> MessageLike: ...

    @overload
    def __getitem__(self, index: slice) -> ChatPromptTemplate: ...

    def __getitem__(self, index: int | slice) -> MessageLike | ChatPromptTemplate:
        """채팅 템플릿을 인덱싱하는 데 사용합니다.

        Returns:
            index가 int이면 해당 인덱스의 메시지를 반환합니다.
            index가 slice이면 해당 슬라이스의 메시지를 포함하는 새로운 `ChatPromptTemplate`을
            반환합니다.
        """
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self.messages))
            messages = self.messages[start:stop:step]
            return ChatPromptTemplate.from_messages(messages)
        return self.messages[index]

    def __len__(self) -> int:
        """채팅 템플릿의 길이를 반환합니다."""
        return len(self.messages)

    @property
    def _prompt_type(self) -> str:
        """프롬프트 타입의 이름. 직렬화에 사용됩니다."""
        return "chat"

    def save(self, file_path: Path | str) -> None:
        """프롬프트를 파일에 저장합니다.

        Args:
            file_path: 파일 경로.
        """
        raise NotImplementedError

    @override
    def pretty_repr(self, html: bool = False) -> str:
        """사람이 읽을 수 있는 표현.

        Args:
            html: HTML로 포맷할지 여부.

        Returns:
            사람이 읽을 수 있는 표현.
        """
        # TODO: handle partials
        return "\n\n".join(msg.pretty_repr(html=html) for msg in self.messages)


def _create_template_from_message_type(
    message_type: str,
    template: str | list,
    template_format: PromptTemplateFormat = "f-string",
) -> BaseMessagePromptTemplate:
    """메시지 타입과 템플릿 문자열로부터 메시지 프롬프트 템플릿을 생성합니다.

    Args:
        message_type: 메시지 템플릿의 타입 (예: "human", "ai" 등)
        template: 템플릿 문자열.
        template_format: 템플릿의 형식.

    Returns:
        적절한 타입의 메시지 프롬프트 템플릿.

    Raises:
        ValueError: 예상치 못한 메시지 타입인 경우.
    """
    if message_type in {"human", "user"}:
        message: BaseMessagePromptTemplate = HumanMessagePromptTemplate.from_template(
            template, template_format=template_format
        )
    elif message_type in {"ai", "assistant"}:
        message = AIMessagePromptTemplate.from_template(
            cast("str", template), template_format=template_format
        )
    elif message_type == "system":
        message = SystemMessagePromptTemplate.from_template(
            cast("str", template), template_format=template_format
        )
    elif message_type == "placeholder":
        if isinstance(template, str):
            if template[0] != "{" or template[-1] != "}":
                msg = (
                    f"잘못된 플레이스홀더 템플릿: {template}."
                    " 중괄호로 둘러싸인 변수 이름이 필요합니다."
                )
                raise ValueError(msg)
            var_name = template[1:-1]
            message = MessagesPlaceholder(variable_name=var_name, optional=True)
        elif len(template) == 2 and isinstance(template[1], bool):
            var_name_wrapped, is_optional = template
            if not isinstance(var_name_wrapped, str):
                msg = f"변수 이름은 문자열이어야 합니다. 받은 값: {var_name_wrapped}"
                raise ValueError(msg)  # noqa:TRY004
            if var_name_wrapped[0] != "{" or var_name_wrapped[-1] != "}":
                msg = (
                    f"잘못된 플레이스홀더 템플릿: {var_name_wrapped}."
                    " 중괄호로 둘러싸인 변수 이름이 필요합니다."
                )
                raise ValueError(msg)
            var_name = var_name_wrapped[1:-1]

            message = MessagesPlaceholder(variable_name=var_name, optional=is_optional)
        else:
            msg = (
                "플레이스홀더 메시지 타입에 대한 예상치 못한 인수입니다."
                " 단일 문자열 변수 이름 또는"
                " [variable_name: str, is_optional: bool] 리스트가 필요합니다."
                f" 받은 값: {template}"
            )
            raise ValueError(msg)
    else:
        msg = (
            f"예상치 못한 메시지 타입: {message_type}. 'human',"
            f" 'user', 'ai', 'assistant', 또는 'system' 중 하나를 사용하세요."
        )
        raise ValueError(msg)
    return message


def _convert_to_message_template(
    message: MessageLikeRepresentation,
    template_format: PromptTemplateFormat = "f-string",
) -> BaseMessage | BaseMessagePromptTemplate | BaseChatPromptTemplate:
    """다양한 메시지 형식으로부터 메시지를 인스턴스화합니다.

    메시지 형식은 다음 중 하나일 수 있습니다:

    - BaseMessagePromptTemplate
    - BaseMessage
    - 2-튜플 (역할 문자열, 템플릿); 예: ("human", "{user_input}")
    - 2-튜플 (메시지 클래스, 템플릿)
    - 문자열: ("human", template)의 단축 표현; 예: "{user_input}"

    Args:
        message: 지원되는 형식 중 하나로 표현된 메시지.
        template_format: 템플릿의 형식.

    Returns:
        메시지 또는 메시지 템플릿의 인스턴스.

    Raises:
        ValueError: 예상치 못한 메시지 타입인 경우.
        ValueError: 2-튜플이 2개의 요소를 가지지 않는 경우.
    """
    if isinstance(message, (BaseMessagePromptTemplate, BaseChatPromptTemplate)):
        message_: BaseMessage | BaseMessagePromptTemplate | BaseChatPromptTemplate = (
            message
        )
    elif isinstance(message, BaseMessage):
        message_ = message
    elif isinstance(message, str):
        message_ = _create_template_from_message_type(
            "human", message, template_format=template_format
        )
    elif isinstance(message, (tuple, dict)):
        if isinstance(message, dict):
            if set(message.keys()) != {"content", "role"}:
                msg = (
                    "딕셔너리가 정확히 'role'과 'content' 키를 가져야 합니다."
                    f" 받은 값: {message}"
                )
                raise ValueError(msg)
            message = (message["role"], message["content"])
        if len(message) != 2:
            msg = f"2-튜플 (역할, 템플릿)이 필요합니다. 받은 값: {message}"
            raise ValueError(msg)
        message_type_str, template = message
        if isinstance(message_type_str, str):
            message_ = _create_template_from_message_type(
                message_type_str, template, template_format=template_format
            )
        else:
            message_ = message_type_str(
                prompt=PromptTemplate.from_template(
                    cast("str", template), template_format=template_format
                )
            )
    else:
        msg = f"지원되지 않는 메시지 타입: {type(message)}"
        raise NotImplementedError(msg)

    return message_


# 하위 호환성을 위해:
_convert_to_message = _convert_to_message_template
