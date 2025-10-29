"""에이전트 액션, 관찰, 반환 값을 나타내기 위한 스키마 정의입니다.

!!! warning
    스키마 정의는 하위 호환성을 위해 제공됩니다.

!!! warning
    새로운 에이전트는 더 간단하고 유연한 방식으로 에이전트를 정의할 수 있는
    [langgraph 라이브러리](https://github.com/langchain-ai/langgraph)를 사용하여
    구축해야 합니다.

    기존 에이전트를 최신 langgraph 에이전트로 마이그레이션하는 방법에 대한
    정보는 [마이그레이션 가이드](https://python.langchain.com/docs/how_to/migrate_agent/)를
    참조하세요.

에이전트는 언어 모델을 사용하여 수행할 일련의 액션을 선택합니다.

기본 에이전트는 다음과 같은 방식으로 작동합니다:

1. 프롬프트가 주어지면 에이전트는 LLM을 사용하여 수행할 액션
    (예: 실행할 도구)을 요청합니다.
2. 에이전트는 액션을 실행하고 (예: 도구를 실행), 관찰을 받습니다.
3. 에이전트는 관찰을 LLM에 반환하며, 이는 다음 액션을 생성하는 데
    사용될 수 있습니다.
4. 에이전트가 중단 조건에 도달하면 최종 반환 값을 반환합니다.

에이전트 자체의 스키마는 langchain.agents.agent에 정의되어 있습니다.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.load.serializable import Serializable
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    FunctionMessage,
    HumanMessage,
)


class AgentAction(Serializable):
    """에이전트가 액션을 실행하기 위한 요청을 나타냅니다.

    액션은 실행할 도구의 이름과 도구에 전달할 입력으로 구성됩니다.
    log는 액션에 대한 추가 정보를 전달하는 데 사용됩니다.
    """

    tool: str
    """실행할 도구의 이름입니다."""
    tool_input: str | dict
    """도구에 전달할 입력입니다."""
    log: str
    """액션에 대해 로깅할 추가 정보입니다.
    이 로그는 여러 방식으로 사용될 수 있습니다. 첫째, LLM이 이 (tool, tool_input)으로
    이어지도록 정확히 무엇을 예측했는지 감사하는 데 사용될 수 있습니다.
    둘째, 향후 반복에서 LLM의 이전 생각을 보여주는 데 사용될 수 있습니다.
    이는 (tool, tool_input)이 LLM 예측에 대한 전체 정보를 포함하지 않을 때
    유용합니다 (예: tool/tool_input 전의 `thought`)."""
    type: Literal["AgentAction"] = "AgentAction"

    # 하위 호환성을 위해 위치 인자로 인스턴스화를 지원하도록 init을 오버라이드합니다.
    def __init__(self, tool: str, tool_input: str | dict, log: str, **kwargs: Any):
        """AgentAction을 생성합니다.

        Args:
            tool: 실행할 도구의 이름
            tool_input: 도구에 전달할 입력
            log: 액션에 대해 로깅할 추가 정보
        """
        super().__init__(tool=tool, tool_input=tool_input, log=log, **kwargs)

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """AgentAction이 직렬화 가능한지 여부를 반환합니다.

        Returns:
            True
        """
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "schema", "agent"]`
        """
        return ["langchain", "schema", "agent"]

    @property
    def messages(self) -> Sequence[BaseMessage]:
        """이 액션에 해당하는 메시지를 반환합니다."""
        return _convert_agent_action_to_messages(self)


class AgentActionMessageLog(AgentAction):
    """에이전트가 실행할 액션을 나타냅니다.

    이는 AgentAction과 유사하지만, 채팅 메시지로 구성된 메시지 로그를 포함합니다.
    이는 ChatModel을 사용할 때 유용하며, 에이전트의 관점에서 대화 기록을
    재구성하는 데 사용됩니다.
    """

    message_log: Sequence[BaseMessage]
    """log와 유사하게, (tool, tool_input)을 파싱하기 전에 LLM이 예측한
    정확한 메시지에 대한 추가 정보를 전달하는 데 사용될 수 있습니다.
    이는 (tool, tool_input)만으로 LLM 예측을 완전히 재현할 수 없고,
    향후 에이전트 반복을 위해 해당 LLM 예측이 필요한 경우 유용합니다.
    `log`와 비교하여, 이는 기본 LLM이 채팅 모델이고 (따라서 문자열이 아닌
    메시지를 반환하는 경우) 유용합니다."""
    # AgentAction의 타입을 오버라이드하므로 타입 검사를 무시합니다.
    # 이는 이 경우에 올바른 방식입니다.
    # 타입 리터럴은 직렬화 목적으로 사용됩니다.
    type: Literal["AgentActionMessageLog"] = "AgentActionMessageLog"  # type: ignore[assignment]


class AgentStep(Serializable):
    """AgentAction 실행 결과입니다."""

    action: AgentAction
    """실행된 AgentAction입니다."""
    observation: Any
    """AgentAction의 결과입니다."""

    @property
    def messages(self) -> Sequence[BaseMessage]:
        """이 관찰에 해당하는 메시지를 반환합니다."""
        return _convert_agent_observation_to_messages(self.action, self.observation)


class AgentFinish(Serializable):
    """ActionAgent의 최종 반환 값입니다.

    에이전트는 중단 조건에 도달하면 AgentFinish를 반환합니다.
    """

    return_values: dict
    """반환 값 딕셔너리입니다."""
    log: str
    """반환 값에 대해 로깅할 추가 정보입니다.
    이는 파싱된 반환 값뿐만 아니라 전체 LLM 예측을 전달하는 데 사용됩니다.
    예를 들어, 전체 LLM 예측이 `Final Answer: 2`인 경우 반환 값으로 `2`만
    반환하고 싶지만, 디버깅이나 관찰성 목적으로 전체 문자열을 `log`로
    전달할 수 있습니다.
    """
    type: Literal["AgentFinish"] = "AgentFinish"

    def __init__(self, return_values: dict, log: str, **kwargs: Any):
        """하위 호환성을 위해 위치 인자로 인스턴스화를 지원하도록 init을 오버라이드합니다."""
        super().__init__(return_values=return_values, log=log, **kwargs)

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스가 직렬화 가능한지 여부를 나타내는 True를 반환합니다."""
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "schema", "agent"]`
        """
        return ["langchain", "schema", "agent"]

    @property
    def messages(self) -> Sequence[BaseMessage]:
        """이 관찰에 해당하는 메시지를 반환합니다."""
        return [AIMessage(content=self.log)]


def _convert_agent_action_to_messages(
    agent_action: AgentAction,
) -> Sequence[BaseMessage]:
    """에이전트 액션을 메시지로 변환합니다.

    이 코드는 에이전트 액션에서 원본 AI 메시지를 재구성하는 데 사용됩니다.

    Args:
        agent_action: 변환할 에이전트 액션

    Returns:
        원본 도구 호출에 해당하는 AIMessage
    """
    if isinstance(agent_action, AgentActionMessageLog):
        return agent_action.message_log
    return [AIMessage(content=agent_action.log)]


def _convert_agent_observation_to_messages(
    agent_action: AgentAction, observation: Any
) -> Sequence[BaseMessage]:
    """에이전트 액션을 메시지로 변환합니다.

    이 코드는 에이전트 액션에서 원본 AI 메시지를 재구성하는 데 사용됩니다.

    Args:
        agent_action: 변환할 에이전트 액션
        observation: 메시지로 변환할 관찰 결과

    Returns:
        원본 도구 호출에 해당하는 AIMessage
    """
    if isinstance(agent_action, AgentActionMessageLog):
        return [_create_function_message(agent_action, observation)]
    content = observation
    if not isinstance(observation, str):
        try:
            content = json.dumps(observation, ensure_ascii=False)
        except Exception:
            content = str(observation)
    return [HumanMessage(content=content)]


def _create_function_message(
    agent_action: AgentAction, observation: Any
) -> FunctionMessage:
    """에이전트 액션과 관찰 결과를 함수 메시지로 변환합니다.

    Args:
        agent_action: 에이전트의 도구 호출 요청
        observation: 도구 호출의 결과

    Returns:
        원본 도구 호출에 해당하는 FunctionMessage
    """
    if not isinstance(observation, str):
        try:
            content = json.dumps(observation, ensure_ascii=False)
        except Exception:
            content = str(observation)
    else:
        content = observation
    return FunctionMessage(
        name=agent_action.tool,
        content=content,
    )
