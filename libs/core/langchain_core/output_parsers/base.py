"""언어 모델 출력을 위한 기본 파서입니다."""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    TypeVar,
)

from typing_extensions import override

from langchain_core.language_models import LanguageModelOutput
from langchain_core.messages import AnyMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, Generation
from langchain_core.runnables import Runnable, RunnableConfig, RunnableSerializable
from langchain_core.runnables.config import run_in_executor

if TYPE_CHECKING:
    from langchain_core.prompt_values import PromptValue

T = TypeVar("T")
OutputParserLike = Runnable[LanguageModelOutput, T]


class BaseLLMOutputParser(ABC, Generic[T]):
    """모델 출력을 파싱하기 위한 추상 기본 클래스입니다."""

    @abstractmethod
    def parse_result(self, result: list[Generation], *, partial: bool = False) -> T:
        """후보 모델 `Generation` 객체 리스트를 특정 형식으로 파싱합니다.

        Args:
            result: 파싱할 `Generation` 리스트입니다. `Generation` 객체들은
                단일 모델 입력에 대한 서로 다른 후보 출력으로 간주됩니다.
            partial: 출력을 부분 결과로 파싱할지 여부입니다. 부분 결과를
                파싱할 수 있는 파서에 유용합니다.

        Returns:
            구조화된 출력입니다.
        """

    async def aparse_result(
        self, result: list[Generation], *, partial: bool = False
    ) -> T:
        """후보 모델 `Generation` 객체 리스트를 비동기적으로 특정 형식으로 파싱합니다.

        Args:
            result: 파싱할 `Generation` 리스트입니다. Generation들은
                단일 모델 입력에 대한 서로 다른 후보 출력으로 간주됩니다.
            partial: 출력을 부분 결과로 파싱할지 여부입니다. 부분 결과를
                파싱할 수 있는 파서에 유용합니다.

        Returns:
            구조화된 출력입니다.
        """  # noqa: E501
        return await run_in_executor(None, self.parse_result, result, partial=partial)


class BaseGenerationOutputParser(
    BaseLLMOutputParser, RunnableSerializable[LanguageModelOutput, T]
):
    """LLM 호출의 출력을 파싱하기 위한 기본 클래스입니다."""

    @property
    @override
    def InputType(self) -> Any:
        """파서의 입력 타입을 반환합니다."""
        return str | AnyMessage

    @property
    @override
    def OutputType(self) -> type[T]:
        """파서의 출력 타입을 반환합니다."""
        # even though mypy complains this isn't valid,
        # it is good enough for pydantic to build the schema from
        return T  # type: ignore[misc]

    @override
    def invoke(
        self,
        input: str | BaseMessage,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> T:
        if isinstance(input, BaseMessage):
            return self._call_with_config(
                lambda inner_input: self.parse_result(
                    [ChatGeneration(message=inner_input)]
                ),
                input,
                config,
                run_type="parser",
            )
        return self._call_with_config(
            lambda inner_input: self.parse_result([Generation(text=inner_input)]),
            input,
            config,
            run_type="parser",
        )

    @override
    async def ainvoke(
        self,
        input: str | BaseMessage,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> T:
        if isinstance(input, BaseMessage):
            return await self._acall_with_config(
                lambda inner_input: self.aparse_result(
                    [ChatGeneration(message=inner_input)]
                ),
                input,
                config,
                run_type="parser",
            )
        return await self._acall_with_config(
            lambda inner_input: self.aparse_result([Generation(text=inner_input)]),
            input,
            config,
            run_type="parser",
        )


class BaseOutputParser(
    BaseLLMOutputParser, RunnableSerializable[LanguageModelOutput, T]
):
    """LLM 호출의 출력을 파싱하기 위한 기본 클래스입니다.

    출력 파서는 언어 모델 응답을 구조화하는 데 도움을 줍니다.

    Example:
        ```python
        class BooleanOutputParser(BaseOutputParser[bool]):
            true_val: str = "YES"
            false_val: str = "NO"

            def parse(self, text: str) -> bool:
                cleaned_text = text.strip().upper()
                if cleaned_text not in (
                    self.true_val.upper(),
                    self.false_val.upper(),
                ):
                    raise OutputParserException(
                        f"BooleanOutputParser expected output value to either be "
                        f"{self.true_val} or {self.false_val} (case-insensitive). "
                        f"Received {cleaned_text}."
                    )
                return cleaned_text == self.true_val.upper()

            @property
            def _type(self) -> str:
                return "boolean_output_parser"
        ```
    """

    @property
    @override
    def InputType(self) -> Any:
        """파서의 입력 타입을 반환합니다."""
        return str | AnyMessage

    @property
    @override
    def OutputType(self) -> type[T]:
        """파서의 출력 타입을 반환합니다.

        이 속성은 클래스의 첫 번째 타입 인자에서 추론됩니다.

        Raises:
            TypeError: 클래스가 추론 가능한 `OutputType`을 가지고 있지 않은 경우 발생합니다.
        """
        for base in self.__class__.mro():
            if hasattr(base, "__pydantic_generic_metadata__"):
                metadata = base.__pydantic_generic_metadata__
                if "args" in metadata and len(metadata["args"]) > 0:
                    return metadata["args"][0]

        msg = (
            f"Runnable {self.__class__.__name__} doesn't have an inferable OutputType. "
            "Override the OutputType property to specify the output type."
        )
        raise TypeError(msg)

    @override
    def invoke(
        self,
        input: str | BaseMessage,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> T:
        if isinstance(input, BaseMessage):
            return self._call_with_config(
                lambda inner_input: self.parse_result(
                    [ChatGeneration(message=inner_input)]
                ),
                input,
                config,
                run_type="parser",
            )
        return self._call_with_config(
            lambda inner_input: self.parse_result([Generation(text=inner_input)]),
            input,
            config,
            run_type="parser",
        )

    @override
    async def ainvoke(
        self,
        input: str | BaseMessage,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> T:
        if isinstance(input, BaseMessage):
            return await self._acall_with_config(
                lambda inner_input: self.aparse_result(
                    [ChatGeneration(message=inner_input)]
                ),
                input,
                config,
                run_type="parser",
            )
        return await self._acall_with_config(
            lambda inner_input: self.aparse_result([Generation(text=inner_input)]),
            input,
            config,
            run_type="parser",
        )

    @override
    def parse_result(self, result: list[Generation], *, partial: bool = False) -> T:
        """후보 모델 `Generation` 객체 리스트를 특정 형식으로 파싱합니다.

        반환 값은 결과의 첫 번째 `Generation`에서만 파싱되며,
            이는 가장 높은 가능성을 가진 `Generation`으로 간주됩니다.

        Args:
            result: 파싱할 `Generation` 리스트입니다. `Generation` 객체들은
                단일 모델 입력에 대한 서로 다른 후보 출력으로 간주됩니다.
            partial: 출력을 부분 결과로 파싱할지 여부입니다. 부분 결과를
                파싱할 수 있는 파서에 유용합니다.

        Returns:
            구조화된 출력입니다.
        """
        return self.parse(result[0].text)

    @abstractmethod
    def parse(self, text: str) -> T:
        """단일 문자열 모델 출력을 특정 구조로 파싱합니다.

        Args:
            text: 언어 모델의 문자열 출력입니다.

        Returns:
            구조화된 출력입니다.
        """

    async def aparse_result(
        self, result: list[Generation], *, partial: bool = False
    ) -> T:
        """후보 모델 `Generation` 객체 리스트를 비동기적으로 특정 형식으로 파싱합니다.

        반환 값은 결과의 첫 번째 `Generation`에서만 파싱되며,
            이는 가장 높은 가능성을 가진 `Generation`으로 간주됩니다.

        Args:
            result: 파싱할 `Generation` 리스트입니다. `Generation` 객체들은
                단일 모델 입력에 대한 서로 다른 후보 출력으로 간주됩니다.
            partial: 출력을 부분 결과로 파싱할지 여부입니다. 부분 결과를
                파싱할 수 있는 파서에 유용합니다.

        Returns:
            구조화된 출력입니다.
        """  # noqa: E501
        return await run_in_executor(None, self.parse_result, result, partial=partial)

    async def aparse(self, text: str) -> T:
        """단일 문자열 모델 출력을 비동기적으로 특정 구조로 파싱합니다.

        Args:
            text: 언어 모델의 문자열 출력입니다.

        Returns:
            구조화된 출력입니다.
        """
        return await run_in_executor(None, self.parse, text)

    # TODO: rename 'completion' -> 'text'.
    def parse_with_prompt(
        self,
        completion: str,
        prompt: PromptValue,  # noqa: ARG002
    ) -> Any:
        """컨텍스트를 위해 입력 프롬프트와 함께 LLM 호출의 출력을 파싱합니다.

        프롬프트는 주로 `OutputParser`가 어떤 방식으로든 출력을 재시도하거나
        수정하고자 할 때 제공되며, 이를 위해 프롬프트의 정보가 필요합니다.

        Args:
            completion: 언어 모델의 문자열 출력입니다.
            prompt: 입력 `PromptValue`입니다.

        Returns:
            구조화된 출력입니다.
        """
        return self.parse(completion)

    def get_format_instructions(self) -> str:
        """LLM 출력이 어떻게 포맷되어야 하는지에 대한 지침입니다."""
        raise NotImplementedError

    @property
    def _type(self) -> str:
        """직렬화를 위한 출력 파서 타입을 반환합니다."""
        msg = (
            f"_type property is not implemented in class {self.__class__.__name__}."
            " This is required for serialization."
        )
        raise NotImplementedError(msg)

    def dict(self, **kwargs: Any) -> dict:
        """출력 파서의 딕셔너리 표현을 반환합니다."""
        output_parser_dict = super().model_dump(**kwargs)
        with contextlib.suppress(NotImplementedError):
            output_parser_dict["_type"] = self._type
        return output_parser_dict
