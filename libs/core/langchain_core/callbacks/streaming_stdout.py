"""새로운 LLM 토큰에 대해 표준 출력으로 스트리밍하는 콜백 핸들러입니다."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from langchain_core.callbacks.base import BaseCallbackHandler

if TYPE_CHECKING:
    from langchain_core.agents import AgentAction, AgentFinish
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult


class StreamingStdOutCallbackHandler(BaseCallbackHandler):
    """스트리밍을 위한 콜백 핸들러입니다. 스트리밍을 지원하는 LLM에서만 작동합니다."""

    def on_llm_start(
        self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any
    ) -> None:
        """LLM이 실행을 시작할 때 실행합니다.

        Args:
            serialized: 직렬화된 LLM입니다.
            prompts: 실행할 프롬프트입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        **kwargs: Any,
    ) -> None:
        """LLM이 실행을 시작할 때 실행합니다.

        Args:
            serialized: 직렬화된 LLM입니다.
            messages: 실행할 메시지입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    @override
    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        """새로운 LLM 토큰에 대해 실행합니다. 스트리밍이 활성화된 경우에만 사용할 수 있습니다.

        Args:
            token: 새 토큰입니다.
            **kwargs: 추가 키워드 인수입니다.
        """
        sys.stdout.write(token)
        sys.stdout.flush()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """LLM이 실행을 종료할 때 실행합니다.

        Args:
            response: LLM의 응답입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        """LLM에서 오류가 발생할 때 실행합니다.

        Args:
            error: 발생한 오류입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_chain_start(
        self, serialized: dict[str, Any], inputs: dict[str, Any], **kwargs: Any
    ) -> None:
        """체인이 실행을 시작할 때 실행합니다.

        Args:
            serialized: 직렬화된 체인입니다.
            inputs: 체인에 대한 입력입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_chain_end(self, outputs: dict[str, Any], **kwargs: Any) -> None:
        """체인이 실행을 종료할 때 실행합니다.

        Args:
            outputs: 체인의 출력입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_chain_error(self, error: BaseException, **kwargs: Any) -> None:
        """체인에서 오류가 발생할 때 실행합니다.

        Args:
            error: 발생한 오류입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, **kwargs: Any
    ) -> None:
        """도구가 실행을 시작할 때 실행합니다.

        Args:
            serialized: 직렬화된 도구입니다.
            input_str: 입력 문자열입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_agent_action(self, action: AgentAction, **kwargs: Any) -> Any:
        """에이전트 동작에서 실행합니다.

        Args:
            action: 에이전트 동작입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        """도구가 실행을 종료할 때 실행합니다.

        Args:
            output: 도구의 출력입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        """도구에서 오류가 발생할 때 실행합니다.

        Args:
            error: 발생한 오류입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_text(self, text: str, **kwargs: Any) -> None:
        """임의의 텍스트에서 실행합니다.

        Args:
            text: 출력할 텍스트입니다.
            **kwargs: 추가 키워드 인수입니다.
        """

    def on_agent_finish(self, finish: AgentFinish, **kwargs: Any) -> None:
        """에이전트 종료 시 실행합니다.

        Args:
            finish: 에이전트 완료입니다.
            **kwargs: 추가 키워드 인수입니다.
        """
