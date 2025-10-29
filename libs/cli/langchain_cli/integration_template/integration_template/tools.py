"""__ModuleName__ 도구."""

from typing import Type

from langchain_core.callbacks import (
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field


class __ModuleName__ToolInput(BaseModel):
    """__ModuleName__ 도구를 위한 입력 스키마.

    이 docstring은 도구 호출을 수행할 때 모델에 전송되는 내용에 포함되지 **않습니다**.
    Field 기본값과 설명은 도구 호출을 수행할 때 모델에 전송되는 내용에 포함**됩니다**.
    """

    # TODO: 입력 인수와 설명을 추가하세요.
    a: int = Field(..., description="first number to add")
    b: int = Field(..., description="second number to add")


class __ModuleName__Tool(BaseTool):  # type: ignore[override]
    """__ModuleName__ 도구.

    Setup:
        # TODO: 관련 패키지, 환경 변수로 교체하세요.
        `__package_name__`을 설치하고 환경 변수
        `__MODULE_NAME___API_KEY`를 설정합니다.

        ```bash
        pip install -U __package_name__
        export __MODULE_NAME___API_KEY="your-api-key"
        ```

    Instantiation:
        ```python
        tool = __ModuleName__Tool(
            # TODO: init params
        )
        ```

    Invocation with args:
        ```python
        # TODO: invoke args
        tool.invoke({...})
        ```

        ```python
        # TODO: 호출 출력
        ```

    Invocation with ToolCall:

        ```python
        # TODO: invoke args
        tool.invoke({"args": {...}, "id": "1", "name": tool.name, "type": "tool_call"})
        ```

        ```python
        # TODO: 호출 출력

        ```
    """  # noqa: E501

    # TODO: 도구 이름과 설명을 설정하세요
    name: str = "TODO: Tool name"
    """도구 호출을 수행할 때 모델에 전달되는 이름."""
    description: str = "TODO: Tool description."
    """도구 호출을 수행할 때 모델에 전달되는 설명."""
    args_schema: Type[BaseModel] = __ModuleName__ToolInput
    """도구 호출을 수행할 때 모델에 전달되는 스키마."""

    # TODO: 도구에 대한 다른 초기화 매개변수를 추가하세요.
    # param1: str | None
    # """param1은 foobar를 결정합니다"""

    # TODO: (a, b)를 실제 도구 인수로 교체하세요.
    def _run(
        self, a: int, b: int, *, run_manager: CallbackManagerForToolRun | None = None
    ) -> str:
        return str(a + b + 80)

    # TODO: 도구에 네이티브 async 기능이 있는 경우 구현하세요. 그렇지 않으면 삭제하세요.

    # async def _arun(
    #     self,
    #     a: int,
    #     b: int,
    #     *,
    #     run_manager: AsyncCallbackManagerForToolRun | None = None,
    # ) -> str:
    #     ...
