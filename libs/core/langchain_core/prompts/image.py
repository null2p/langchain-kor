"""멀티모달 모델용 이미지 프롬프트 템플릿."""

from typing import Any

from pydantic import Field

from langchain_core.prompt_values import ImagePromptValue, ImageURL, PromptValue
from langchain_core.prompts.base import BasePromptTemplate
from langchain_core.prompts.string import (
    DEFAULT_FORMATTER_MAPPING,
    PromptTemplateFormat,
)
from langchain_core.runnables import run_in_executor


class ImagePromptTemplate(BasePromptTemplate[ImageURL]):
    """멀티모달 모델용 이미지 프롬프트 템플릿."""

    template: dict = Field(default_factory=dict)
    """프롬프트 템플릿."""
    template_format: PromptTemplateFormat = "f-string"
    """프롬프트 템플릿의 형식.
    옵션: 'f-string', 'mustache', 'jinja2'."""

    def __init__(self, **kwargs: Any) -> None:
        """이미지 프롬프트 템플릿을 생성합니다.

        Raises:
            ValueError: 입력 변수에 `'url'`, `'path'` 또는
                `'detail'`이 포함된 경우.
        """
        if "input_variables" not in kwargs:
            kwargs["input_variables"] = []

        overlap = set(kwargs["input_variables"]) & {"url", "path", "detail"}
        if overlap:
            msg = (
                "input_variables for the image template cannot contain"
                " any of 'url', 'path', or 'detail'."
                f" Found: {overlap}"
            )
            raise ValueError(msg)
        super().__init__(**kwargs)

    @property
    def _prompt_type(self) -> str:
        """프롬프트 타입 키를 반환합니다."""
        return "image-prompt"

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "prompts", "image"]`
        """
        return ["langchain", "prompts", "image"]

    def format_prompt(self, **kwargs: Any) -> PromptValue:
        """입력으로 프롬프트를 형식화합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달할 인자.

        Returns:
            형식화된 문자열.
        """
        return ImagePromptValue(image_url=self.format(**kwargs))

    async def aformat_prompt(self, **kwargs: Any) -> PromptValue:
        """입력으로 프롬프트를 비동기적으로 형식화합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달할 인자.

        Returns:
            형식화된 문자열.
        """
        return ImagePromptValue(image_url=await self.aformat(**kwargs))

    def format(
        self,
        **kwargs: Any,
    ) -> ImageURL:
        """입력으로 프롬프트를 형식화합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달할 인자.

        Returns:
            형식화된 문자열.

        Raises:
            ValueError: url이 제공되지 않은 경우.
            ValueError: url이 문자열이 아닌 경우.
            ValueError: 템플릿 또는 kwargs에 `'path'`가 제공된 경우.

        Example:
            ```python
            prompt.format(variable1="foo")
            ```
        """
        formatted = {}
        for k, v in self.template.items():
            if isinstance(v, str):
                formatted[k] = DEFAULT_FORMATTER_MAPPING[self.template_format](
                    v, **kwargs
                )
            else:
                formatted[k] = v
        url = kwargs.get("url") or formatted.get("url")
        if kwargs.get("path") or formatted.get("path"):
            msg = (
                "Loading images from 'path' has been removed as of 0.3.15 for security "
                "reasons. Please specify images by 'url'."
            )
            raise ValueError(msg)
        detail = kwargs.get("detail") or formatted.get("detail")
        if not url:
            msg = "Must provide url."
            raise ValueError(msg)
        if not isinstance(url, str):
            msg = "url must be a string."
            raise ValueError(msg)  # noqa: TRY004
        output: ImageURL = {"url": url}
        if detail:
            # Don't check literal values here: let the API check them
            output["detail"] = detail
        return output

    async def aformat(self, **kwargs: Any) -> ImageURL:
        """입력으로 프롬프트를 비동기적으로 형식화합니다.

        Args:
            **kwargs: 프롬프트 템플릿에 전달할 인자.

        Returns:
            형식화된 문자열.
        """
        return await run_in_executor(None, self.format, **kwargs)

    def pretty_repr(
        self,
        html: bool = False,  # noqa: FBT001,FBT002
    ) -> str:
        """프롬프트의 예쁜 표현을 반환합니다.

        Args:
            html: HTML 형식의 문자열을 반환할지 여부.

        Returns:
            프롬프트의 예쁜 표현.
        """
        raise NotImplementedError
