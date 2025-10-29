"""프롬프트 스키마 정의."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, model_validator
from typing_extensions import override

from langchain_core.prompts.string import (
    DEFAULT_FORMATTER_MAPPING,
    PromptTemplateFormat,
    StringPromptTemplate,
    check_valid_template,
    get_template_variables,
    mustache_schema,
)

if TYPE_CHECKING:
    from langchain_core.runnables.config import RunnableConfig


class PromptTemplate(StringPromptTemplate):
    """언어 모델용 프롬프트 템플릿.

    프롬프트 템플릿은 문자열 템플릿으로 구성됩니다. 사용자로부터 매개변수 집합을 받아
    언어 모델용 프롬프트를 생성하는 데 사용할 수 있습니다.

    템플릿은 f-string(기본값), jinja2 또는 mustache 구문을 사용하여 포맷할 수 있습니다.

    *보안 경고*:
        `template_format="jinja2"` 대신 `template_format="f-string"`을 사용하거나,
        신뢰할 수 없는 출처의 jinja2 템플릿은 절대 허용하지 마세요.
        임의의 Python 코드 실행으로 이어질 수 있습니다.

        LangChain 0.0.329부터 Jinja2 템플릿은 기본적으로 Jinja2의
        SandboxedEnvironment를 사용하여 렌더링됩니다. 이 샌드박싱은
        보안을 보장하는 것이 아니라 최선의 노력으로 취급해야 하며,
        옵트인 방식이 아닌 옵트아웃 방식입니다.

        샌드박싱에도 불구하고 신뢰할 수 없는 출처의 jinja2 템플릿은
        절대 사용하지 않는 것을 권장합니다.

    Example:
        ```python
        from langchain_core.prompts import PromptTemplate

        # Instantiation using from_template (recommended)
        prompt = PromptTemplate.from_template("Say {foo}")
        prompt.format(foo="bar")

        # Instantiation using initializer
        prompt = PromptTemplate(template="Say {foo}")
        ```
    """

    @property
    @override
    def lc_attributes(self) -> dict[str, Any]:
        return {
            "template_format": self.template_format,
        }

    @classmethod
    @override
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "prompts", "prompt"]`
        """
        return ["langchain", "prompts", "prompt"]

    template: str
    """프롬프트 템플릿."""

    template_format: PromptTemplateFormat = "f-string"
    """프롬프트 템플릿의 형식.
    옵션: 'f-string', 'mustache', 'jinja2'."""

    validate_template: bool = False
    """템플릿 유효성 검사를 시도할지 여부."""

    @model_validator(mode="before")
    @classmethod
    def pre_init_validation(cls, values: dict) -> Any:
        """템플릿과 입력 변수가 일치하는지 확인합니다."""
        if values.get("template") is None:
            # Will let pydantic fail with a ValidationError if template
            # is not provided.
            return values

        # Set some default values based on the field defaults
        values.setdefault("template_format", "f-string")
        values.setdefault("partial_variables", {})

        if values.get("validate_template"):
            if values["template_format"] == "mustache":
                msg = "Mustache templates cannot be validated."
                raise ValueError(msg)

            if "input_variables" not in values:
                msg = "Input variables must be provided to validate the template."
                raise ValueError(msg)

            all_inputs = values["input_variables"] + list(values["partial_variables"])
            check_valid_template(
                values["template"], values["template_format"], all_inputs
            )

        if values["template_format"]:
            values["input_variables"] = [
                var
                for var in get_template_variables(
                    values["template"], values["template_format"]
                )
                if var not in values["partial_variables"]
            ]

        return values

    @override
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        """프롬프트의 입력 스키마를 가져옵니다.

        Args:
            config: 실행 가능한 구성.

        Returns:
            프롬프트의 입력 스키마.
        """
        if self.template_format != "mustache":
            return super().get_input_schema(config)

        return mustache_schema(self.template)

    def __add__(self, other: Any) -> PromptTemplate:
        """+ 연산자를 오버라이드하여 프롬프트 템플릿을 결합할 수 있게 합니다.

        Raises:
            ValueError: 템플릿 형식이 f-string이 아니거나 부분 변수가 충돌하는 경우.
            NotImplementedError: 다른 객체가 `PromptTemplate` 또는 문자열이 아닌 경우.

        Returns:
            두 템플릿을 결합한 새로운 `PromptTemplate`.
        """
        # Allow for easy combining
        if isinstance(other, PromptTemplate):
            if self.template_format != other.template_format:
                msg = "Cannot add templates of different formats"
                raise ValueError(msg)
            input_variables = list(
                set(self.input_variables) | set(other.input_variables)
            )
            template = self.template + other.template
            # If any do not want to validate, then don't
            validate_template = self.validate_template and other.validate_template
            partial_variables = dict(self.partial_variables.items())
            for k, v in other.partial_variables.items():
                if k in partial_variables:
                    msg = "Cannot have same variable partialed twice."
                    raise ValueError(msg)
                partial_variables[k] = v
            return PromptTemplate(
                template=template,
                input_variables=input_variables,
                partial_variables=partial_variables,
                template_format=self.template_format,
                validate_template=validate_template,
            )
        if isinstance(other, str):
            prompt = PromptTemplate.from_template(
                other,
                template_format=self.template_format,
            )
            return self + prompt
        msg = f"Unsupported operand type for +: {type(other)}"
        raise NotImplementedError(msg)

    @property
    def _prompt_type(self) -> str:
        """프롬프트 타입 키를 반환합니다."""
        return "prompt"

    def format(self, **kwargs: Any) -> str:
        """입력값으로 프롬프트를 포맷합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달될 모든 인수.

        Returns:
            포맷된 문자열.
        """
        kwargs = self._merge_partial_and_user_variables(**kwargs)
        return DEFAULT_FORMATTER_MAPPING[self.template_format](self.template, **kwargs)

    @classmethod
    def from_examples(
        cls,
        examples: list[str],
        suffix: str,
        input_variables: list[str],
        example_separator: str = "\n\n",
        prefix: str = "",
        **kwargs: Any,
    ) -> PromptTemplate:
        """접두사 및 접미사와 함께 리스트 형식의 예제를 받아 프롬프트를 생성합니다.

        예제에서 동적으로 프롬프트를 생성하는 방법으로 사용하기 위한 것입니다.

        Args:
            examples: 프롬프트에 사용할 예제 리스트.
            suffix: 예제 리스트 뒤에 올 문자열. 일반적으로 사용자 입력을 설정합니다.
            input_variables: 최종 프롬프트 템플릿이 기대할 변수 이름 리스트.
            example_separator: 예제 사이에 사용할 구분자.
            prefix: 예제 앞에 올 문자열. 일반적으로 예제를 포함합니다.

        Returns:
            생성된 최종 프롬프트.
        """
        template = example_separator.join([prefix, *examples, suffix])
        return cls(input_variables=input_variables, template=template, **kwargs)

    @classmethod
    def from_file(
        cls,
        template_file: str | Path,
        encoding: str | None = None,
        **kwargs: Any,
    ) -> PromptTemplate:
        """파일에서 프롬프트를 로드합니다.

        Args:
            template_file: 프롬프트 템플릿이 포함된 파일의 경로.
            encoding: 템플릿 파일을 열 때 사용할 인코딩 시스템.
                제공되지 않으면 OS 기본값을 사용합니다.

        Returns:
            파일에서 로드된 프롬프트.
        """
        template = Path(template_file).read_text(encoding=encoding)
        return cls.from_template(template=template, **kwargs)

    @classmethod
    def from_template(
        cls,
        template: str,
        *,
        template_format: PromptTemplateFormat = "f-string",
        partial_variables: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> PromptTemplate:
        """템플릿에서 프롬프트 템플릿을 로드합니다.

        *보안 경고*:
            `template_format="jinja2"` 대신 `template_format="f-string"`을 사용하거나,
            신뢰할 수 없는 출처의 jinja2 템플릿은 절대 허용하지 마세요.
            임의의 Python 코드 실행으로 이어질 수 있습니다.

            LangChain 0.0.329부터 Jinja2 템플릿은 기본적으로 Jinja2의
            SandboxedEnvironment를 사용하여 렌더링됩니다. 이 샌드박싱은
            보안을 보장하는 것이 아니라 최선의 노력으로 취급해야 하며,
            옵트인 방식이 아닌 옵트아웃 방식입니다.

            샌드박싱에도 불구하고 신뢰할 수 없는 출처의 jinja2 템플릿은
            절대 사용하지 않는 것을 권장합니다.

        Args:
            template: 로드할 템플릿.
            template_format: 템플릿의 형식. jinja2는 `jinja2`, mustache는 `mustache`,
                f-string은 `f-string`을 사용합니다.
            partial_variables: 템플릿을 부분적으로 채우는 데 사용할 수 있는 변수 딕셔너리.
                예를 들어, 템플릿이 `"{variable1} {variable2}"`이고 `partial_variables`가
                `{"variable1": "foo"}`이면 최종 프롬프트는 `"foo {variable2}"`가 됩니다.
            **kwargs: 프롬프트 템플릿에 전달할 기타 인수.

        Returns:
            템플릿에서 로드된 프롬프트 템플릿.
        """
        input_variables = get_template_variables(template, template_format)
        partial_variables_ = partial_variables or {}

        if partial_variables_:
            input_variables = [
                var for var in input_variables if var not in partial_variables_
            ]

        return cls(
            input_variables=input_variables,
            template=template,
            template_format=template_format,
            partial_variables=partial_variables_,
            **kwargs,
        )
