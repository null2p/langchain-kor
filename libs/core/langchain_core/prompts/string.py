"""BasePrompt 스키마 정의."""

from __future__ import annotations

import warnings
from abc import ABC
from collections.abc import Callable, Sequence
from string import Formatter
from typing import Any, Literal

from pydantic import BaseModel, create_model

from langchain_core.prompt_values import PromptValue, StringPromptValue
from langchain_core.prompts.base import BasePromptTemplate
from langchain_core.utils import get_colored_text, mustache
from langchain_core.utils.formatting import formatter
from langchain_core.utils.interactive_env import is_interactive_env

try:
    from jinja2 import Environment, meta
    from jinja2.sandbox import SandboxedEnvironment

    _HAS_JINJA2 = True
except ImportError:
    _HAS_JINJA2 = False

PromptTemplateFormat = Literal["f-string", "mustache", "jinja2"]


def jinja2_formatter(template: str, /, **kwargs: Any) -> str:
    """jinja2를 사용하여 템플릿을 포맷합니다.

    *보안 경고*:
        LangChain 0.0.329부터 이 메서드는 기본적으로 Jinja2의
        SandboxedEnvironment를 사용합니다. 하지만 이 샌드박싱은
        보안을 보장하는 것이 아니라 최선의 노력으로 취급해야 합니다.
        신뢰할 수 없는 출처의 jinja2 템플릿은 허용하지 마세요.
        임의의 Python 코드 실행으로 이어질 수 있습니다.

        https://jinja.palletsprojects.com/en/3.1.x/sandbox/

    Args:
        template: 템플릿 문자열.
        **kwargs: 템플릿을 포맷할 변수.

    Returns:
        포맷된 문자열.

    Raises:
        ImportError: jinja2가 설치되지 않은 경우.
    """
    if not _HAS_JINJA2:
        msg = (
            "jinja2 not installed, which is needed to use the jinja2_formatter. "
            "Please install it with `pip install jinja2`."
            "Please be cautious when using jinja2 templates. "
            "Do not expand jinja2 templates using unverified or user-controlled "
            "inputs as that can result in arbitrary Python code execution."
        )
        raise ImportError(msg)

    # This uses a sandboxed environment to prevent arbitrary code execution.
    # Jinja2 uses an opt-out rather than opt-in approach for sand-boxing.
    # Please treat this sand-boxing as a best-effort approach rather than
    # a guarantee of security.
    # We recommend to never use jinja2 templates with untrusted inputs.
    # https://jinja.palletsprojects.com/en/3.1.x/sandbox/
    # approach not a guarantee of security.
    return SandboxedEnvironment().from_string(template).render(**kwargs)


def validate_jinja2(template: str, input_variables: list[str]) -> None:
    """입력 변수가 템플릿에 유효한지 검증합니다.

    누락되거나 추가 변수가 발견되면 경고를 발생시킵니다.

    Args:
        template: 템플릿 문자열.
        input_variables: 입력 변수.
    """
    input_variables_set = set(input_variables)
    valid_variables = _get_jinja2_variables_from_template(template)
    missing_variables = valid_variables - input_variables_set
    extra_variables = input_variables_set - valid_variables

    warning_message = ""
    if missing_variables:
        warning_message += f"Missing variables: {missing_variables} "

    if extra_variables:
        warning_message += f"Extra variables: {extra_variables}"

    if warning_message:
        warnings.warn(warning_message.strip(), stacklevel=7)


def _get_jinja2_variables_from_template(template: str) -> set[str]:
    if not _HAS_JINJA2:
        msg = (
            "jinja2 not installed, which is needed to use the jinja2_formatter. "
            "Please install it with `pip install jinja2`."
        )
        raise ImportError(msg)
    env = Environment()  # noqa: S701
    ast = env.parse(template)
    return meta.find_undeclared_variables(ast)


def mustache_formatter(template: str, /, **kwargs: Any) -> str:
    """mustache를 사용하여 템플릿을 포맷합니다.

    Args:
        template: 템플릿 문자열.
        **kwargs: 템플릿을 포맷할 변수.

    Returns:
        포맷된 문자열.
    """
    return mustache.render(template, kwargs)


def mustache_template_vars(
    template: str,
) -> set[str]:
    """mustache 템플릿에서 최상위 변수를 가져옵니다.

    `{{person.name}}`과 같은 중첩 변수의 경우 최상위 키(`person`)만 반환됩니다.

    Args:
        template: 템플릿 문자열.

    Returns:
       템플릿의 최상위 변수.
    """
    variables: set[str] = set()
    section_depth = 0
    for type_, key in mustache.tokenize(template):
        if type_ == "end":
            section_depth -= 1
        elif (
            type_ in {"variable", "section", "inverted section", "no escape"}
            and key != "."
            and section_depth == 0
        ):
            variables.add(key.split(".")[0])
        if type_ in {"section", "inverted section"}:
            section_depth += 1
    return variables


Defs = dict[str, "Defs"]


def mustache_schema(template: str) -> type[BaseModel]:
    """mustache 템플릿에서 변수를 가져옵니다.

    Args:
        template: 템플릿 문자열.

    Returns:
        Pydantic 모델로서의 템플릿 변수.
    """
    fields = {}
    prefix: tuple[str, ...] = ()
    section_stack: list[tuple[str, ...]] = []
    for type_, key in mustache.tokenize(template):
        if key == ".":
            continue
        if type_ == "end":
            if section_stack:
                prefix = section_stack.pop()
        elif type_ in {"section", "inverted section"}:
            section_stack.append(prefix)
            prefix += tuple(key.split("."))
            fields[prefix] = False
        elif type_ in {"variable", "no escape"}:
            fields[prefix + tuple(key.split("."))] = True

    for fkey, fval in fields.items():
        fields[fkey] = fval and not any(
            is_subsequence(fkey, k) for k in fields if k != fkey
        )
    defs: Defs = {}  # None means leaf node
    while fields:
        field, is_leaf = fields.popitem()
        current = defs
        for part in field[:-1]:
            current = current.setdefault(part, {})
        current.setdefault(field[-1], "" if is_leaf else {})  # type: ignore[arg-type]
    return _create_model_recursive("PromptInput", defs)


def _create_model_recursive(name: str, defs: Defs) -> type:
    return create_model(  # type: ignore[call-overload]
        name,
        **{
            k: (_create_model_recursive(k, v), None) if v else (type(v), None)
            for k, v in defs.items()
        },
    )


DEFAULT_FORMATTER_MAPPING: dict[str, Callable] = {
    "f-string": formatter.format,
    "mustache": mustache_formatter,
    "jinja2": jinja2_formatter,
}

DEFAULT_VALIDATOR_MAPPING: dict[str, Callable] = {
    "f-string": formatter.validate_input_variables,
    "jinja2": validate_jinja2,
}


def check_valid_template(
    template: str, template_format: str, input_variables: list[str]
) -> None:
    """템플릿 문자열이 유효한지 확인합니다.

    Args:
        template: 템플릿 문자열.
        template_format: 템플릿 형식. "f-string" 또는 "jinja2" 중 하나여야 합니다.
        input_variables: 입력 변수.

    Raises:
        ValueError: 템플릿 형식이 지원되지 않는 경우.
        ValueError: 프롬프트 스키마가 유효하지 않은 경우.
    """
    try:
        validator_func = DEFAULT_VALIDATOR_MAPPING[template_format]
    except KeyError as exc:
        msg = (
            f"Invalid template format {template_format!r}, should be one of"
            f" {list(DEFAULT_FORMATTER_MAPPING)}."
        )
        raise ValueError(msg) from exc
    try:
        validator_func(template, input_variables)
    except (KeyError, IndexError) as exc:
        msg = (
            "Invalid prompt schema; check for mismatched or missing input parameters"
            f" from {input_variables}."
        )
        raise ValueError(msg) from exc


def get_template_variables(template: str, template_format: str) -> list[str]:
    """템플릿에서 변수를 가져옵니다.

    Args:
        template: 템플릿 문자열.
        template_format: 템플릿 형식. "f-string" 또는 "jinja2" 중 하나여야 합니다.

    Returns:
        템플릿의 변수.

    Raises:
        ValueError: 템플릿 형식이 지원되지 않는 경우.
    """
    if template_format == "jinja2":
        # Get the variables for the template
        input_variables = _get_jinja2_variables_from_template(template)
    elif template_format == "f-string":
        input_variables = {
            v for _, v, _, _ in Formatter().parse(template) if v is not None
        }
    elif template_format == "mustache":
        input_variables = mustache_template_vars(template)
    else:
        msg = f"Unsupported template format: {template_format}"
        raise ValueError(msg)

    return sorted(input_variables)


class StringPromptTemplate(BasePromptTemplate, ABC):
    """프롬프트를 반환하는 format 메서드를 노출하는 문자열 프롬프트."""

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "prompts", "base"]`
        """
        return ["langchain", "prompts", "base"]

    def format_prompt(self, **kwargs: Any) -> PromptValue:
        """입력값으로 프롬프트를 포맷합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달될 모든 인수.

        Returns:
            포맷된 문자열.
        """
        return StringPromptValue(text=self.format(**kwargs))

    async def aformat_prompt(self, **kwargs: Any) -> PromptValue:
        """입력값으로 프롬프트를 비동기적으로 포맷합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달될 모든 인수.

        Returns:
            포맷된 문자열.
        """
        return StringPromptValue(text=await self.aformat(**kwargs))

    def pretty_repr(
        self,
        html: bool = False,  # noqa: FBT001,FBT002
    ) -> str:
        """프롬프트의 예쁜 표현을 가져옵니다.

        Args:
            html: HTML 형식 문자열을 반환할지 여부.

        Returns:
            프롬프트의 예쁜 표현.
        """
        # TODO: handle partials
        dummy_vars = {
            input_var: "{" + f"{input_var}" + "}" for input_var in self.input_variables
        }
        if html:
            dummy_vars = {
                k: get_colored_text(v, "yellow") for k, v in dummy_vars.items()
            }
        return self.format(**dummy_vars)

    def pretty_print(self) -> None:
        """프롬프트의 예쁜 표현을 출력합니다."""
        print(self.pretty_repr(html=is_interactive_env()))  # noqa: T201


def is_subsequence(child: Sequence, parent: Sequence) -> bool:
    """child가 parent의 부분 수열이면 True를 반환합니다."""
    if len(child) == 0 or len(parent) == 0:
        return False
    if len(parent) < len(child):
        return False
    return all(child[i] == parent[i] for i in range(len(child)))
