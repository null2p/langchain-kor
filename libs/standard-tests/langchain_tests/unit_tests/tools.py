"""도구 유닛 테스트."""

from __future__ import annotations

import os
from abc import abstractmethod
from unittest import mock

import pytest
from langchain_core.tools import BaseTool
from pydantic import SecretStr

from langchain_tests.base import BaseStandardTests


class ToolsTests(BaseStandardTests):
    """도구 테스트를 위한 기본 클래스.

    이는 문서에 표시되지 않지만 docstring은 서브클래스에 상속됩니다.
    """

    @property
    @abstractmethod
    def tool_constructor(self) -> type[BaseTool] | BaseTool:
        """테스트할 도구의 클래스 또는 인스턴스를 반환합니다."""
        ...

    @property
    def tool_constructor_params(self) -> dict:
        """도구 생성자에 전달할 매개변수 딕셔너리를 반환합니다."""
        return {}

    @property
    def tool_invoke_params_example(self) -> dict:
        """예제 도구 호출의 "args"를 나타내는 딕셔너리를 반환합니다.

        이것은 `ToolCall` 딕셔너리가 아니어야 합니다 - `{"name", "id", "args"}` 키를
        가져서는 안 됩니다.
        """
        return {}

    @pytest.fixture
    def tool(self) -> BaseTool:
        """도구 픽스처."""
        if isinstance(self.tool_constructor, BaseTool):
            if self.tool_constructor_params != {}:
                msg = (
                    "If tool_constructor is an instance of BaseTool, "
                    "tool_constructor_params must be empty"
                )
                raise ValueError(msg)
            return self.tool_constructor
        return self.tool_constructor(**self.tool_constructor_params)


class ToolsUnitTests(ToolsTests):
    """도구 유닛 테스트를 위한 기본 클래스."""

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        """환경 변수로부터의 초기화 매개변수.

        환경 변수로부터 초기화하기 위한 환경 변수, 초기화 인수, 예상 인스턴스 속성을
        반환합니다.
        """
        return {}, {}, {}

    def test_init(self) -> None:
        """초기화를 테스트합니다.

        `tool_constructor` 및 `tool_constructor_params`로 도구를 초기화할 수 있는지
        테스트합니다. 이 테스트가 실패하면 `tool_constructor_params`에 정의된
        키워드 인수가 유효한지 확인하세요.
        """
        if isinstance(self.tool_constructor, BaseTool):
            tool = self.tool_constructor
        else:
            tool = self.tool_constructor(**self.tool_constructor_params)
        assert tool is not None

    def test_init_from_env(self) -> None:
        """환경 변수로부터 도구를 초기화할 수 있는지 테스트합니다."""
        env_params, tools_params, expected_attrs = self.init_from_env_params
        if env_params:
            with mock.patch.dict(os.environ, env_params):
                tool = self.tool_constructor(**tools_params)  # type: ignore[operator]
            assert tool is not None
            for k, expected in expected_attrs.items():
                actual = getattr(tool, k)
                if isinstance(actual, SecretStr):
                    actual = actual.get_secret_value()
                assert actual == expected

    def test_has_name(self, tool: BaseTool) -> None:
        """도구가 채팅 모델에 전달할 name 속성을 가지고 있는지 테스트합니다.

        이 테스트가 실패하면 도구에 `name` 매개변수를 추가하세요.
        """
        assert tool.name

    def test_has_input_schema(self, tool: BaseTool) -> None:
        """도구가 입력 스키마를 가지고 있는지 테스트합니다.

        이 테스트가 실패하면 도구에 `args_schema`를 추가하세요.

        [이 가이드](https://python.langchain.com/docs/how_to/custom_tools/#subclass-basetool)를
        참조하고 `CustomCalculatorTool.args_schema` 속성에서 `CalculatorInput`이 어떻게
        구성되는지 확인하세요.
        """
        assert tool.get_input_schema()

    def test_input_schema_matches_invoke_params(self, tool: BaseTool) -> None:
        """제공된 예제 매개변수가 선언된 입력 스키마와 일치하는지 테스트합니다.

        이 테스트가 실패하면 도구의 입력 스키마(`args_schema`)와 일치하도록
        `tool_invoke_params_example` 속성을 업데이트하세요.
        """
        # This will be a Pydantic object
        input_schema = tool.get_input_schema()

        assert input_schema(**self.tool_invoke_params_example)
