"""__ModuleName__ 툴킷."""

from typing import List

from langchain_core.tools import BaseTool, BaseToolkit


class __ModuleName__Toolkit(BaseToolkit):
    # TODO: docstring의 모든 TODO를 교체하세요. 예제 docstring 참조:
    # https://github.com/langchain-ai/langchain/blob/c123cb2b304f52ab65db4714eeec46af69a861ec/libs/community/langchain_community/agent_toolkits/sql/toolkit.py#L19
    """__ModuleName__ 툴킷.

    # TODO: 관련 패키지, 환경 변수 등으로 교체하세요.
    Setup:
        `__package_name__`을 설치하고 환경 변수
        `__MODULE_NAME___API_KEY`를 설정합니다.

        ```bash
        pip install -U __package_name__
        export __MODULE_NAME___API_KEY="your-api-key"
        ```

    # TODO: 관련 매개변수로 채우세요.
    Key init args:
        arg 1: type
            description
        arg 2: type
            description

    # TODO: 관련 초기화 매개변수로 교체하세요.
    Instantiate:
        ```python
        from __package_name__ import __ModuleName__Toolkit

        toolkit = __ModuleName__Toolkit(
            # ...
        )
        ```

    Tools:
        ```python
        toolkit.get_tools()
        ```

        ```txt
        # TODO: 예제 출력.
        ```

    Use within an agent:
        ```python
        from langgraph.prebuilt import create_react_agent

        agent_executor = create_react_agent(llm, tools)

        example_query = "..."

        events = agent_executor.stream(
            {"messages": [("user", example_query)]},
            stream_mode="values",
        )
        for event in events:
            event["messages"][-1].pretty_print()
        ```

        ```txt
        # TODO: 예제 출력.
        ```

    """

    # TODO: 이 메서드는 도구를 나열하기 위해 반드시 구현되어야 합니다.
    def get_tools(self) -> List[BaseTool]:
        raise NotImplementedError()
