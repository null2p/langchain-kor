"""프롬프트 템플릿의 기본 클래스."""

from __future__ import annotations

import contextlib
import json
import typing
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from functools import cached_property
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    TypeVar,
)

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self, override

from langchain_core.exceptions import ErrorCode, create_message
from langchain_core.load import dumpd
from langchain_core.output_parsers.base import BaseOutputParser
from langchain_core.prompt_values import (
    ChatPromptValueConcrete,
    PromptValue,
    StringPromptValue,
)
from langchain_core.runnables import RunnableConfig, RunnableSerializable
from langchain_core.runnables.config import ensure_config
from langchain_core.utils.pydantic import create_model_v2

if TYPE_CHECKING:
    from langchain_core.documents import Document


FormatOutputType = TypeVar("FormatOutputType")


class BasePromptTemplate(
    RunnableSerializable[dict, PromptValue], ABC, Generic[FormatOutputType]
):
    """프롬프트를 반환하는 모든 프롬프트 템플릿의 기본 클래스."""

    input_variables: list[str]
    """프롬프트의 입력으로 필요한 변수 이름 목록."""
    optional_variables: list[str] = Field(default=[])
    """선택적 placeholder 또는 MessagePlaceholder에 사용되는 변수 이름 목록.
       이 변수들은 프롬프트에서 자동으로 추론되며 사용자가 제공할 필요가 없습니다."""
    input_types: typing.Dict[str, Any] = Field(default_factory=dict, exclude=True)  # noqa: UP006
    """프롬프트 템플릿이 기대하는 변수 타입의 딕셔너리.
    제공되지 않으면 모든 변수는 문자열로 간주됩니다."""
    output_parser: BaseOutputParser | None = None
    """포맷된 프롬프트로 LLM을 호출한 출력을 파싱하는 방법."""
    partial_variables: Mapping[str, Any] = Field(default_factory=dict)
    """프롬프트 템플릿이 보유한 부분 변수의 딕셔너리.

    부분 변수는 템플릿에 미리 채워지므로 프롬프트를 호출할 때마다
    전달할 필요가 없습니다."""
    metadata: typing.Dict[str, Any] | None = None  # noqa: UP006
    """추적에 사용될 메타데이터."""
    tags: list[str] | None = None
    """추적에 사용될 태그."""

    @model_validator(mode="after")
    def validate_variable_names(self) -> Self:
        """변수 이름에 제한된 이름이 포함되지 않았는지 검증합니다."""
        if "stop" in self.input_variables:
            msg = (
                "Cannot have an input variable named 'stop', as it is used internally,"
                " please rename."
            )
            raise ValueError(
                create_message(message=msg, error_code=ErrorCode.INVALID_PROMPT_INPUT)
            )
        if "stop" in self.partial_variables:
            msg = (
                "Cannot have an partial variable named 'stop', as it is used "
                "internally, please rename."
            )
            raise ValueError(
                create_message(message=msg, error_code=ErrorCode.INVALID_PROMPT_INPUT)
            )

        overall = set(self.input_variables).intersection(self.partial_variables)
        if overall:
            msg = f"Found overlapping input and partial variables: {overall}"
            raise ValueError(
                create_message(message=msg, error_code=ErrorCode.INVALID_PROMPT_INPUT)
            )
        return self

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "schema", "prompt_template"]`
        """
        return ["langchain", "schema", "prompt_template"]

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스가 직렬화 가능하므로 `True`를 반환합니다."""
        return True

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @cached_property
    def _serialized(self) -> dict[str, Any]:
        return dumpd(self)

    @property
    @override
    def OutputType(self) -> Any:
        """프롬프트의 출력 타입을 반환합니다."""
        return StringPromptValue | ChatPromptValueConcrete

    @override
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        """프롬프트의 입력 스키마를 가져옵니다.

        Args:
            config: 프롬프트의 설정.

        Returns:
            프롬프트의 입력 스키마.
        """
        # This is correct, but pydantic typings/mypy don't think so.
        required_input_variables = {
            k: (self.input_types.get(k, str), ...) for k in self.input_variables
        }
        optional_input_variables = {
            k: (self.input_types.get(k, str), None) for k in self.optional_variables
        }
        return create_model_v2(
            "PromptInput",
            field_definitions={**required_input_variables, **optional_input_variables},
        )

    def _validate_input(self, inner_input: Any) -> dict:
        if not isinstance(inner_input, dict):
            if len(self.input_variables) == 1:
                var_name = self.input_variables[0]
                inner_input = {var_name: inner_input}

            else:
                msg = (
                    f"Expected mapping type as input to {self.__class__.__name__}. "
                    f"Received {type(inner_input)}."
                )
                raise TypeError(
                    create_message(
                        message=msg, error_code=ErrorCode.INVALID_PROMPT_INPUT
                    )
                )
        missing = set(self.input_variables).difference(inner_input)
        if missing:
            msg = (
                f"Input to {self.__class__.__name__} is missing variables {missing}. "
                f" Expected: {self.input_variables}"
                f" Received: {list(inner_input.keys())}"
            )
            example_key = missing.pop()
            msg += (
                f"\nNote: if you intended {{{example_key}}} to be part of the string"
                " and not a variable, please escape it with double curly braces like: "
                f"'{{{{{example_key}}}}}'."
            )
            raise KeyError(
                create_message(message=msg, error_code=ErrorCode.INVALID_PROMPT_INPUT)
            )
        return inner_input

    def _format_prompt_with_error_handling(self, inner_input: dict) -> PromptValue:
        inner_input_ = self._validate_input(inner_input)
        return self.format_prompt(**inner_input_)

    async def _aformat_prompt_with_error_handling(
        self, inner_input: dict
    ) -> PromptValue:
        inner_input_ = self._validate_input(inner_input)
        return await self.aformat_prompt(**inner_input_)

    @override
    def invoke(
        self, input: dict, config: RunnableConfig | None = None, **kwargs: Any
    ) -> PromptValue:
        """프롬프트를 호출합니다.

        Args:
            input: 프롬프트에 전달할 입력 딕셔너리.
            config: 프롬프트의 설정.

        Returns:
            프롬프트의 출력.
        """
        config = ensure_config(config)
        if self.metadata:
            config["metadata"] = {**config["metadata"], **self.metadata}
        if self.tags:
            config["tags"] += self.tags
        return self._call_with_config(
            self._format_prompt_with_error_handling,
            input,
            config,
            run_type="prompt",
            serialized=self._serialized,
        )

    @override
    async def ainvoke(
        self, input: dict, config: RunnableConfig | None = None, **kwargs: Any
    ) -> PromptValue:
        """비동기적으로 프롬프트를 호출합니다.

        Args:
            input: 프롬프트에 전달할 입력 딕셔너리.
            config: 프롬프트의 설정.

        Returns:
            프롬프트의 출력.
        """
        config = ensure_config(config)
        if self.metadata:
            config["metadata"].update(self.metadata)
        if self.tags:
            config["tags"].extend(self.tags)
        return await self._acall_with_config(
            self._aformat_prompt_with_error_handling,
            input,
            config,
            run_type="prompt",
            serialized=self._serialized,
        )

    @abstractmethod
    def format_prompt(self, **kwargs: Any) -> PromptValue:
        """프롬프트 값을 생성합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달할 모든 인자.

        Returns:
            프롬프트의 출력.
        """

    async def aformat_prompt(self, **kwargs: Any) -> PromptValue:
        """비동기적으로 프롬프트 값을 생성합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달할 모든 인자.

        Returns:
            프롬프트의 출력.
        """
        return self.format_prompt(**kwargs)

    def partial(self, **kwargs: str | Callable[[], str]) -> BasePromptTemplate:
        """프롬프트 템플릿의 부분 인스턴스를 반환합니다.

        Args:
            **kwargs: 설정할 부분 변수.

        Returns:
            프롬프트 템플릿의 부분 인스턴스.
        """
        prompt_dict = self.__dict__.copy()
        prompt_dict["input_variables"] = list(
            set(self.input_variables).difference(kwargs)
        )
        prompt_dict["partial_variables"] = {**self.partial_variables, **kwargs}
        return type(self)(**prompt_dict)

    def _merge_partial_and_user_variables(self, **kwargs: Any) -> dict[str, Any]:
        # Get partial params:
        partial_kwargs = {
            k: v if not callable(v) else v() for k, v in self.partial_variables.items()
        }
        return {**partial_kwargs, **kwargs}

    @abstractmethod
    def format(self, **kwargs: Any) -> FormatOutputType:
        """입력으로 프롬프트를 포맷합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달할 모든 인자.

        Returns:
            포맷된 문자열.

        Example:
        ```python
        prompt.format(variable1="foo")
        ```
        """

    async def aformat(self, **kwargs: Any) -> FormatOutputType:
        """비동기적으로 입력으로 프롬프트를 포맷합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달할 모든 인자.

        Returns:
            포맷된 문자열.

        Example:
        ```python
        await prompt.aformat(variable1="foo")
        ```
        """
        return self.format(**kwargs)

    @property
    def _prompt_type(self) -> str:
        """프롬프트 타입 키를 반환합니다."""
        raise NotImplementedError

    def dict(self, **kwargs: Any) -> dict:
        """프롬프트의 딕셔너리 표현을 반환합니다.

        Args:
            **kwargs: 딕셔너리에 전달할 추가 인자.

        Returns:
            프롬프트의 딕셔너리 표현.
        """
        prompt_dict = super().model_dump(**kwargs)
        with contextlib.suppress(NotImplementedError):
            prompt_dict["_type"] = self._prompt_type
        return prompt_dict

    def save(self, file_path: Path | str) -> None:
        """프롬프트를 저장합니다.

        Args:
            file_path: 프롬프트를 저장할 디렉토리 경로.

        Raises:
            `ValueError`: 프롬프트에 부분 변수가 있는 경우.
            `ValueError`: 파일 경로가 json 또는 yaml이 아닌 경우.
            `NotImplementedError`: 프롬프트 타입이 구현되지 않은 경우.

        Example:
        ```python
        prompt.save(file_path="path/prompt.yaml")
        ```
        """
        if self.partial_variables:
            msg = "Cannot save prompt with partial variables."
            raise ValueError(msg)

        # Fetch dictionary to save
        prompt_dict = self.dict()
        if "_type" not in prompt_dict:
            msg = f"Prompt {self} does not support saving."
            raise NotImplementedError(msg)

        # Convert file to Path object.
        save_path = Path(file_path)

        directory_path = save_path.parent
        directory_path.mkdir(parents=True, exist_ok=True)

        if save_path.suffix == ".json":
            with save_path.open("w", encoding="utf-8") as f:
                json.dump(prompt_dict, f, indent=4)
        elif save_path.suffix.endswith((".yaml", ".yml")):
            with save_path.open("w", encoding="utf-8") as f:
                yaml.dump(prompt_dict, f, default_flow_style=False)
        else:
            msg = f"{save_path} must be json or yaml"
            raise ValueError(msg)


def _get_document_info(doc: Document, prompt: BasePromptTemplate[str]) -> dict:
    base_info = {"page_content": doc.page_content, **doc.metadata}
    missing_metadata = set(prompt.input_variables).difference(base_info)
    if len(missing_metadata) > 0:
        required_metadata = [
            iv for iv in prompt.input_variables if iv != "page_content"
        ]
        msg = (
            f"Document prompt requires documents to have metadata variables: "
            f"{required_metadata}. Received document with missing metadata: "
            f"{list(missing_metadata)}."
        )
        raise ValueError(
            create_message(message=msg, error_code=ErrorCode.INVALID_PROMPT_INPUT)
        )
    return {k: base_info[k] for k in prompt.input_variables}


def format_document(doc: Document, prompt: BasePromptTemplate[str]) -> str:
    """프롬프트 템플릿을 기반으로 문서를 문자열로 포맷합니다.

    먼저 문서에서 두 소스로부터 정보를 가져옵니다:

    1. page_content:
        `document.page_content`의 정보를 가져와서
        `page_content`라는 이름의 변수에 할당합니다.
    2. metadata:
        `document.metadata`의 정보를 가져와서
        동일한 이름의 변수에 할당합니다.

    그런 다음 이러한 변수들이 `prompt`에 전달되어 포맷된 문자열을 생성합니다.

    Args:
        doc: page_content와 metadata가 최종 문자열을 생성하는 데 사용될 Document.
        prompt: page_content와 metadata를 최종 문자열로 포맷하는 데 사용될 BasePromptTemplate.

    Returns:
        포맷된 문서의 문자열.

    Example:
        ```python
        from langchain_core.documents import Document
        from langchain_core.prompts import PromptTemplate

        doc = Document(page_content="This is a joke", metadata={"page": "1"})
        prompt = PromptTemplate.from_template("Page {page}: {page_content}")
        format_document(doc, prompt)
        >>> "Page 1: This is a joke"

        ```
    """
    return prompt.format(**_get_document_info(doc, prompt))


async def aformat_document(doc: Document, prompt: BasePromptTemplate[str]) -> str:
    """프롬프트 템플릿을 기반으로 비동기적으로 문서를 문자열로 포맷합니다.

    먼저 문서에서 두 소스로부터 정보를 가져옵니다:

    1. page_content:
        `document.page_content`의 정보를 가져와서
        `page_content`라는 이름의 변수에 할당합니다.
    2. metadata:
        `document.metadata`의 정보를 가져와서
        동일한 이름의 변수에 할당합니다.

    그런 다음 이러한 변수들이 `prompt`에 전달되어 포맷된 문자열을 생성합니다.

    Args:
        doc: page_content와 metadata가 최종 문자열을 생성하는 데 사용될 Document.
        prompt: page_content와 metadata를 최종 문자열로 포맷하는 데 사용될 BasePromptTemplate.

    Returns:
        포맷된 문서의 문자열.
    """
    return await prompt.aformat(**_get_document_info(doc, prompt))
