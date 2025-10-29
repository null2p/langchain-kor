"""도구를 위한 통합 테스트."""

from langchain_core.messages import ToolCall
from langchain_core.tools import BaseTool

from langchain_tests.unit_tests.tools import ToolsTests


class ToolsIntegrationTests(ToolsTests):
    """도구 통합 테스트를 위한 기본 클래스."""

    def test_invoke_matches_output_schema(self, tool: BaseTool) -> None:
        """invoke가 출력 스키마와 일치하는지 테스트합니다.

        `ToolCall`로 호출되면 도구는 유효한 `ToolMessage` 콘텐츠를 반환해야 합니다.

        [커스텀 도구 가이드](https://python.langchain.com/docs/how_to/custom_tools/)를 따랐다면
        이 테스트는 항상 통과해야 합니다. ToolCall 입력은 `langchain_core.tools.BaseTool` 클래스에
        의해 처리되기 때문입니다.

        이 가이드를 따르지 않았다면, 도구의 `invoke` 메서드가 ToolCall을 나타내는 딕셔너리를
        입력으로 받을 때 (개별 인수가 아닌) 유효한 ToolMessage 콘텐츠를 반환하는지 확인해야 합니다.
        """
        tool_call = ToolCall(
            name=tool.name,
            args=self.tool_invoke_params_example,
            id="123",
            type="tool_call",
        )
        result = tool.invoke(tool_call)

        tool_message = result
        if tool.response_format == "content_and_artifact":
            # artifact can be anything, except none
            assert tool_message.artifact is not None

        # check content is a valid ToolMessage content
        assert isinstance(tool_message.content, str | list)
        if isinstance(tool_message.content, list):
            # content blocks must be str or dict
            assert all(isinstance(c, str | dict) for c in tool_message.content)

    async def test_async_invoke_matches_output_schema(self, tool: BaseTool) -> None:
        """비동기 invoke가 출력 스키마와 일치하는지 테스트합니다.

        `ToolCall`로 ainvoke되면 도구는 유효한 `ToolMessage` 콘텐츠를 반환해야 합니다.

        디버깅 팁은 `test_invoke_matches_output_schema`를 참조하세요.
        """
        tool_call = ToolCall(
            name=tool.name,
            args=self.tool_invoke_params_example,
            id="123",
            type="tool_call",
        )
        result = await tool.ainvoke(tool_call)

        tool_message = result
        if tool.response_format == "content_and_artifact":
            # artifact can be anything, except none
            assert tool_message.artifact is not None

        # check content is a valid ToolMessage content
        assert isinstance(tool_message.content, str | list)
        if isinstance(tool_message.content, list):
            # content blocks must be str or dict
            assert all(isinstance(c, str | dict) for c in tool_message.content)

    def test_invoke_no_tool_call(self, tool: BaseTool) -> None:
        """` ToolCall` 없이 invoke를 테스트합니다.

        `ToolCall` 없이 호출되면 도구는 무엇이든 반환할 수 있지만 오류를 발생시키면 안 됩니다.

        이 테스트가 실패하면 도구가 `tool_invoke_params_example`에서 정의한 입력을
        올바르게 처리하지 않고 오류를 발생시키는 것입니다.

        이 테스트에는 검사가 없습니다. kwargs 딕셔너리로 호출될 때 도구가 오류를
        발생시키지 않는지 확인하는 것입니다.
        """
        tool.invoke(self.tool_invoke_params_example)

    async def test_async_invoke_no_tool_call(self, tool: BaseTool) -> None:
        """`ToolCall` 없이 비동기 invoke를 테스트합니다.

        `ToolCall` 없이 ainvoke되면 도구는 무엇이든 반환할 수 있지만 오류를 발생시키면 안 됩니다.

        디버깅 팁은 `test_invoke_no_tool_call`을 참조하세요.
        """
        await tool.ainvoke(self.tool_invoke_params_example)
