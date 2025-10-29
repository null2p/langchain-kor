"""표준 출력으로 출력하는 콜백 핸들러입니다."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from typing_extensions import override

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.utils import print_text

if TYPE_CHECKING:
    from langchain_core.agents import AgentAction, AgentFinish


class StdOutCallbackHandler(BaseCallbackHandler):
    """표준 출력으로 출력하는 콜백 핸들러입니다."""

    def __init__(self, color: str | None = None) -> None:
        """콜백 핸들러를 초기화합니다.

        Args:
            color: 텍스트에 사용할 색상입니다.
        """
        self.color = color

    @override
    def on_chain_start(
        self, serialized: dict[str, Any], inputs: dict[str, Any], **kwargs: Any
    ) -> None:
        """chain에 진입하고 있음을 출력합니다.

        Args:
            serialized: 직렬화된 chain입니다.
            inputs: chain에 대한 입력입니다.
            **kwargs: 추가 키워드 인수입니다.
        """
        if "name" in kwargs:
            name = kwargs["name"]
        elif serialized:
            name = serialized.get("name", serialized.get("id", ["<unknown>"])[-1])
        else:
            name = "<unknown>"
        print(f"\n\n\033[1m> Entering new {name} chain...\033[0m")  # noqa: T201

    @override
    def on_chain_end(self, outputs: dict[str, Any], **kwargs: Any) -> None:
        """chain을 완료했음을 출력합니다.

        Args:
            outputs: chain의 출력입니다.
            **kwargs: 추가 키워드 인수입니다.
        """
        print("\n\033[1m> Finished chain.\033[0m")  # noqa: T201

    @override
    def on_agent_action(
        self, action: AgentAction, color: str | None = None, **kwargs: Any
    ) -> Any:
        """에이전트 액션 시 실행합니다.

        Args:
            action: 에이전트 액션입니다.
            color: 텍스트에 사용할 색상입니다.
            **kwargs: 추가 키워드 인수입니다.
        """
        print_text(action.log, color=color or self.color)

    @override
    def on_tool_end(
        self,
        output: Any,
        color: str | None = None,
        observation_prefix: str | None = None,
        llm_prefix: str | None = None,
        **kwargs: Any,
    ) -> None:
        """최종 액션이 아닌 경우 관찰을 출력합니다.

        Args:
            output: 출력할 출력입니다.
            color: 텍스트에 사용할 색상입니다.
            observation_prefix: 관찰 접두사입니다.
            llm_prefix: LLM 접두사입니다.
            **kwargs: 추가 키워드 인수입니다.
        """
        output = str(output)
        if observation_prefix is not None:
            print_text(f"\n{observation_prefix}")
        print_text(output, color=color or self.color)
        if llm_prefix is not None:
            print_text(f"\n{llm_prefix}")

    @override
    def on_text(
        self,
        text: str,
        color: str | None = None,
        end: str = "",
        **kwargs: Any,
    ) -> None:
        """에이전트가 종료될 때 실행합니다.

        Args:
            text: 출력할 텍스트입니다.
            color: 텍스트에 사용할 색상입니다.
            end: 사용할 종료 문자입니다.
            **kwargs: 추가 키워드 인수입니다.
        """
        print_text(text, color=color or self.color, end=end)

    @override
    def on_agent_finish(
        self, finish: AgentFinish, color: str | None = None, **kwargs: Any
    ) -> None:
        """에이전트 종료 시 실행합니다.

        Args:
            finish: 에이전트 완료입니다.
            color: 텍스트에 사용할 색상입니다.
            **kwargs: 추가 키워드 인수입니다.
        """
        print_text(finish.log, color=color or self.color, end="\n")
