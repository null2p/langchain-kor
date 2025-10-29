"""LangChain의 기본 콜백 핸들러입니다."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from typing_extensions import Self

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from tenacity import RetryCallState

    from langchain_core.agents import AgentAction, AgentFinish
    from langchain_core.documents import Document
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import ChatGenerationChunk, GenerationChunk, LLMResult

_LOGGER = logging.getLogger(__name__)


class RetrieverManagerMixin:
    """Retriever 콜백을 위한 Mixin 클래스입니다."""

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """Retriever에서 오류가 발생했을 때 실행됩니다.

        Args:
            error: 발생한 오류입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """Retriever 실행이 완료되었을 때 실행됩니다.

        Args:
            documents: 검색된 문서들입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """


class LLMManagerMixin:
    """LLM 콜백을 위한 Mixin 클래스입니다."""

    def on_llm_new_token(
        self,
        token: str,
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """새로운 출력 토큰이 생성될 때 실행됩니다. 스트리밍이 활성화된 경우에만 사용 가능합니다.

        채팅 모델과 일반 모델(레거시 LLM) 모두에 적용됩니다.

        Args:
            token: 새로운 토큰입니다.
            chunk: 새로 생성된 청크로, 내용 및 기타 정보를 포함합니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """LLM 실행이 완료되었을 때 실행됩니다.

        Args:
            response: 생성된 응답입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """LLM에서 오류가 발생했을 때 실행됩니다.

        Args:
            error: 발생한 오류입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """


class ChainManagerMixin:
    """체인 콜백을 위한 Mixin 클래스입니다."""

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """체인 실행이 완료되었을 때 실행됩니다.

        Args:
            outputs: 체인의 출력 결과입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """체인에서 오류가 발생했을 때 실행됩니다.

        Args:
            error: 발생한 오류입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """에이전트 액션이 실행될 때 호출됩니다.

        Args:
            action: 에이전트 액션입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """에이전트가 종료될 때 실행됩니다.

        Args:
            finish: 에이전트 종료 정보입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """


class ToolManagerMixin:
    """도구 콜백을 위한 Mixin 클래스입니다."""

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """도구 실행이 완료되었을 때 실행됩니다.

        Args:
            output: 도구의 출력 결과입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """도구에서 오류가 발생했을 때 실행됩니다.

        Args:
            error: 발생한 오류입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """


class CallbackManagerMixin:
    """콜백 매니저를 위한 Mixin 클래스입니다."""

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """LLM이 실행을 시작할 때 실행됩니다.

        !!! warning
            이 메서드는 일반 모델(레거시 LLM)에 대해 호출됩니다. 채팅 모델에 대한
            핸들러를 구현하는 경우 `on_chat_model_start`를 대신 사용해야 합니다.

        Args:
            serialized: 직렬화된 LLM입니다.
            prompts: 프롬프트 목록입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            metadata: 메타데이터입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """채팅 모델이 실행을 시작할 때 실행됩니다.

        !!! warning
            이 메서드는 채팅 모델에 대해 호출됩니다. 일반 모델에 대한 핸들러를
            구현하는 경우 `on_llm_start`를 대신 사용해야 합니다.

        Args:
            serialized: 직렬화된 채팅 모델입니다.
            messages: 메시지 목록입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            metadata: 메타데이터입니다.
            **kwargs: 추가 키워드 인자입니다.
        """
        # NotImplementedError는 의도적으로 발생시킵니다
        # 이 예외가 발생하면 콜백 핸들러는 on_llm_start로 대체됩니다
        msg = f"{self.__class__.__name__} does not implement `on_chat_model_start`"
        raise NotImplementedError(msg)

    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Retriever가 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 Retriever입니다.
            query: 검색 쿼리입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            metadata: 메타데이터입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """체인이 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 체인입니다.
            inputs: 입력 데이터입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            metadata: 메타데이터입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """도구가 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 체인입니다.
            input_str: 입력 문자열입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            metadata: 메타데이터입니다.
            inputs: 입력 데이터입니다.
            **kwargs: 추가 키워드 인자입니다.
        """


class RunManagerMixin:
    """실행 매니저를 위한 Mixin 클래스입니다."""

    def on_text(
        self,
        text: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """임의의 텍스트에 대해 실행됩니다.

        Args:
            text: 텍스트입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_retry(
        self,
        retry_state: RetryCallState,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """재시도 이벤트가 발생할 때 실행됩니다.

        Args:
            retry_state: 재시도 상태입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    def on_custom_event(
        self,
        name: str,
        data: Any,
        *,
        run_id: UUID,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """커스텀 이벤트 핸들러를 정의하려면 이 메서드를 오버라이드하세요.

        Args:
            name: 커스텀 이벤트의 이름입니다.
            data: 커스텀 이벤트의 데이터입니다. 형식은 사용자가 지정한
                형식과 일치합니다.
            run_id: 실행 ID입니다.
            tags: 커스텀 이벤트와 연결된 태그입니다
                (상속된 태그 포함).
            metadata: 커스텀 이벤트와 연결된 메타데이터입니다
                (상속된 메타데이터 포함).
        """


class BaseCallbackHandler(
    LLMManagerMixin,
    ChainManagerMixin,
    ToolManagerMixin,
    RetrieverManagerMixin,
    CallbackManagerMixin,
    RunManagerMixin,
):
    """LangChain의 기본 콜백 핸들러입니다."""

    raise_error: bool = False
    """예외가 발생했을 때 오류를 발생시킬지 여부입니다."""

    run_inline: bool = False
    """콜백을 인라인으로 실행할지 여부입니다."""

    @property
    def ignore_llm(self) -> bool:
        """LLM 콜백을 무시할지 여부입니다."""
        return False

    @property
    def ignore_retry(self) -> bool:
        """재시도 콜백을 무시할지 여부입니다."""
        return False

    @property
    def ignore_chain(self) -> bool:
        """체인 콜백을 무시할지 여부입니다."""
        return False

    @property
    def ignore_agent(self) -> bool:
        """에이전트 콜백을 무시할지 여부입니다."""
        return False

    @property
    def ignore_retriever(self) -> bool:
        """Retriever 콜백을 무시할지 여부입니다."""
        return False

    @property
    def ignore_chat_model(self) -> bool:
        """채팅 모델 콜백을 무시할지 여부입니다."""
        return False

    @property
    def ignore_custom_event(self) -> bool:
        """커스텀 이벤트를 무시할지 여부입니다."""
        return False


class AsyncCallbackHandler(BaseCallbackHandler):
    """LangChain의 비동기 콜백 핸들러입니다."""

    async def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """모델이 실행을 시작할 때 실행됩니다.

        !!! warning
            이 메서드는 일반 모델(레거시 LLM)에 대해 호출됩니다. 채팅 모델에 대한
            핸들러를 구현하는 경우 `on_chat_model_start`를 대신 사용해야 합니다.

        Args:
            serialized: 직렬화된 LLM입니다.
            prompts: 프롬프트 목록입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            metadata: 메타데이터입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """채팅 모델이 실행을 시작할 때 실행됩니다.

        !!! warning
            이 메서드는 채팅 모델에 대해 호출됩니다. 일반 모델에 대한 핸들러를
            구현하는 경우 `on_llm_start`를 대신 사용해야 합니다.

        Args:
            serialized: 직렬화된 채팅 모델입니다.
            messages: 메시지 목록입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            metadata: 메타데이터입니다.
            **kwargs: 추가 키워드 인자입니다.
        """
        # NotImplementedError는 의도적으로 발생시킵니다
        # 이 예외가 발생하면 콜백 핸들러는 on_llm_start로 대체됩니다
        msg = f"{self.__class__.__name__} does not implement `on_chat_model_start`"
        raise NotImplementedError(msg)

    async def on_llm_new_token(
        self,
        token: str,
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """새로운 출력 토큰이 생성될 때 실행됩니다. 스트리밍이 활성화된 경우에만 사용 가능합니다.

        채팅 모델과 일반 모델(레거시 LLM) 모두에 적용됩니다.

        Args:
            token: 새로운 토큰입니다.
            chunk: 새로 생성된 청크로, 내용 및 기타 정보를 포함합니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """모델 실행이 완료되었을 때 실행됩니다.

        Args:
            response: 생성된 응답입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """LLM에서 오류가 발생했을 때 실행됩니다.

        Args:
            error: 발생한 오류입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
                - response (LLMResult): 오류가 발생하기 전에 생성된 응답입니다.
        """

    async def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """체인이 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 체인입니다.
            inputs: 입력 데이터입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            metadata: 메타데이터입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """체인 실행이 완료되었을 때 실행됩니다.

        Args:
            outputs: 체인의 출력 결과입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """체인에서 오류가 발생했을 때 실행됩니다.

        Args:
            error: 발생한 오류입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """도구가 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 도구입니다.
            input_str: 입력 문자열입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            metadata: 메타데이터입니다.
            inputs: 입력 데이터입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """도구 실행이 완료되었을 때 실행됩니다.

        Args:
            output: 도구의 출력 결과입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """도구에서 오류가 발생했을 때 실행됩니다.

        Args:
            error: 발생한 오류입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_text(
        self,
        text: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """임의의 텍스트에 대해 실행됩니다.

        Args:
            text: 텍스트입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_retry(
        self,
        retry_state: RetryCallState,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        """재시도 이벤트가 발생할 때 실행됩니다.

        Args:
            retry_state: 재시도 상태입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """에이전트 액션이 실행될 때 호출됩니다.

        Args:
            action: 에이전트 액션입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """에이전트가 종료될 때 실행됩니다.

        Args:
            finish: 에이전트 종료 정보입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Retriever가 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 Retriever입니다.
            query: 검색 쿼리입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            metadata: 메타데이터입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Retriever 실행이 완료되었을 때 실행됩니다.

        Args:
            documents: 검색된 문서들입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Retriever에서 오류가 발생했을 때 실행됩니다.

        Args:
            error: 발생한 오류입니다.
            run_id: 실행 ID입니다. 현재 실행의 ID를 나타냅니다.
            parent_run_id: 부모 실행 ID입니다. 부모 실행의 ID를 나타냅니다.
            tags: 태그 목록입니다.
            **kwargs: 추가 키워드 인자입니다.
        """

    async def on_custom_event(
        self,
        name: str,
        data: Any,
        *,
        run_id: UUID,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """커스텀 이벤트 핸들러를 정의하려면 이 메서드를 오버라이드하세요.

        Args:
            name: 커스텀 이벤트의 이름입니다.
            data: 커스텀 이벤트의 데이터입니다. 형식은 사용자가 지정한
                형식과 일치합니다.
            run_id: 실행 ID입니다.
            tags: 커스텀 이벤트와 연결된 태그입니다
                (상속된 태그 포함).
            metadata: 커스텀 이벤트와 연결된 메타데이터입니다
                (상속된 메타데이터 포함).
        """


class BaseCallbackManager(CallbackManagerMixin):
    """LangChain의 기본 콜백 매니저입니다."""

    def __init__(
        self,
        handlers: list[BaseCallbackHandler],
        inheritable_handlers: list[BaseCallbackHandler] | None = None,
        parent_run_id: UUID | None = None,
        *,
        tags: list[str] | None = None,
        inheritable_tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inheritable_metadata: dict[str, Any] | None = None,
    ) -> None:
        """콜백 매니저를 초기화합니다.

        Args:
            handlers: 핸들러 목록입니다.
            inheritable_handlers: 상속 가능한 핸들러 목록입니다.
            parent_run_id: 부모 실행 ID입니다.
            tags: 태그 목록입니다.
            inheritable_tags: 상속 가능한 태그 목록입니다.
            metadata: 메타데이터입니다.
            inheritable_metadata: 상속 가능한 메타데이터입니다.
        """
        self.handlers: list[BaseCallbackHandler] = handlers
        self.inheritable_handlers: list[BaseCallbackHandler] = (
            inheritable_handlers or []
        )
        self.parent_run_id: UUID | None = parent_run_id
        self.tags = tags or []
        self.inheritable_tags = inheritable_tags or []
        self.metadata = metadata or {}
        self.inheritable_metadata = inheritable_metadata or {}

    def copy(self) -> Self:
        """콜백 매니저의 복사본을 반환합니다."""
        return self.__class__(
            handlers=self.handlers.copy(),
            inheritable_handlers=self.inheritable_handlers.copy(),
            parent_run_id=self.parent_run_id,
            tags=self.tags.copy(),
            inheritable_tags=self.inheritable_tags.copy(),
            metadata=self.metadata.copy(),
            inheritable_metadata=self.inheritable_metadata.copy(),
        )

    def merge(self, other: BaseCallbackManager) -> Self:
        """다른 콜백 매니저와 현재 콜백 매니저를 병합합니다.

        서브클래스에서 오버라이드될 수 있습니다. 주로 merge_configs 내부에서
        사용됩니다.

        Returns:
            현재 객체와 동일한 타입의 병합된 콜백 매니저입니다.

        Example: 두 콜백 매니저를 병합하는 예제입니다.

            ```python
            from langchain_core.callbacks.manager import (
                CallbackManager,
                trace_as_chain_group,
            )
            from langchain_core.callbacks.stdout import StdOutCallbackHandler

            manager = CallbackManager(handlers=[StdOutCallbackHandler()], tags=["tag2"])
            with trace_as_chain_group("My Group Name", tags=["tag1"]) as group_manager:
                merged_manager = group_manager.merge(manager)
                print(merged_manager.handlers)
                # [
                #    <langchain_core.callbacks.stdout.StdOutCallbackHandler object at ...>,
                #    <langchain_core.callbacks.streaming_stdout.StreamingStdOutCallbackHandler object at ...>,
                # ]

                print(merged_manager.tags)
                #    ['tag2', 'tag1']
            ```
        """  # noqa: E501
        manager = self.__class__(
            parent_run_id=self.parent_run_id or other.parent_run_id,
            handlers=[],
            inheritable_handlers=[],
            tags=list(set(self.tags + other.tags)),
            inheritable_tags=list(set(self.inheritable_tags + other.inheritable_tags)),
            metadata={
                **self.metadata,
                **other.metadata,
            },
        )

        handlers = self.handlers + other.handlers
        inheritable_handlers = self.inheritable_handlers + other.inheritable_handlers

        for handler in handlers:
            manager.add_handler(handler)

        for handler in inheritable_handlers:
            manager.add_handler(handler, inherit=True)
        return manager

    @property
    def is_async(self) -> bool:
        """콜백 매니저가 비동기인지 여부입니다."""
        return False

    def add_handler(
        self,
        handler: BaseCallbackHandler,
        inherit: bool = True,  # noqa: FBT001,FBT002
    ) -> None:
        """콜백 매니저에 핸들러를 추가합니다.

        Args:
            handler: 추가할 핸들러입니다.
            inherit: 핸들러를 상속할지 여부입니다.
        """
        if handler not in self.handlers:
            self.handlers.append(handler)
        if inherit and handler not in self.inheritable_handlers:
            self.inheritable_handlers.append(handler)

    def remove_handler(self, handler: BaseCallbackHandler) -> None:
        """콜백 매니저에서 핸들러를 제거합니다.

        Args:
            handler: 제거할 핸들러입니다.
        """
        if handler in self.handlers:
            self.handlers.remove(handler)
        if handler in self.inheritable_handlers:
            self.inheritable_handlers.remove(handler)

    def set_handlers(
        self,
        handlers: list[BaseCallbackHandler],
        inherit: bool = True,  # noqa: FBT001,FBT002
    ) -> None:
        """핸들러를 콜백 매니저의 유일한 핸들러로 설정합니다.

        Args:
            handlers: 설정할 핸들러 목록입니다.
            inherit: 핸들러를 상속할지 여부입니다.
        """
        self.handlers = []
        self.inheritable_handlers = []
        for handler in handlers:
            self.add_handler(handler, inherit=inherit)

    def set_handler(
        self,
        handler: BaseCallbackHandler,
        inherit: bool = True,  # noqa: FBT001,FBT002
    ) -> None:
        """핸들러를 콜백 매니저의 유일한 핸들러로 설정합니다.

        Args:
            handler: 설정할 핸들러입니다.
            inherit: 핸들러를 상속할지 여부입니다.
        """
        self.set_handlers([handler], inherit=inherit)

    def add_tags(
        self,
        tags: list[str],
        inherit: bool = True,  # noqa: FBT001,FBT002
    ) -> None:
        """콜백 매니저에 태그를 추가합니다.

        Args:
            tags: 추가할 태그 목록입니다.
            inherit: 태그를 상속할지 여부입니다.
        """
        for tag in tags:
            if tag in self.tags:
                self.remove_tags([tag])
        self.tags.extend(tags)
        if inherit:
            self.inheritable_tags.extend(tags)

    def remove_tags(self, tags: list[str]) -> None:
        """콜백 매니저에서 태그를 제거합니다.

        Args:
            tags: 제거할 태그 목록입니다.
        """
        for tag in tags:
            if tag in self.tags:
                self.tags.remove(tag)
            if tag in self.inheritable_tags:
                self.inheritable_tags.remove(tag)

    def add_metadata(
        self,
        metadata: dict[str, Any],
        inherit: bool = True,  # noqa: FBT001,FBT002
    ) -> None:
        """콜백 매니저에 메타데이터를 추가합니다.

        Args:
            metadata: 추가할 메타데이터입니다.
            inherit: 메타데이터를 상속할지 여부입니다.
        """
        self.metadata.update(metadata)
        if inherit:
            self.inheritable_metadata.update(metadata)

    def remove_metadata(self, keys: list[str]) -> None:
        """콜백 매니저에서 메타데이터를 제거합니다.

        Args:
            keys: 제거할 키 목록입니다.
        """
        for key in keys:
            self.metadata.pop(key, None)
            self.inheritable_metadata.pop(key, None)


Callbacks = list[BaseCallbackHandler] | BaseCallbackManager | None
