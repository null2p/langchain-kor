"""실행 매니저."""

from __future__ import annotations

import asyncio
import atexit
import functools
import logging
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from contextvars import copy_context
from typing import TYPE_CHECKING, Any, TypeVar, cast
from uuid import UUID

from langsmith.run_helpers import get_tracing_context
from typing_extensions import Self, override

from langchain_core.callbacks.base import (
    BaseCallbackHandler,
    BaseCallbackManager,
    Callbacks,
    ChainManagerMixin,
    LLMManagerMixin,
    RetrieverManagerMixin,
    RunManagerMixin,
    ToolManagerMixin,
)
from langchain_core.callbacks.stdout import StdOutCallbackHandler
from langchain_core.globals import get_debug
from langchain_core.messages import BaseMessage, get_buffer_string
from langchain_core.tracers.context import (
    _configure_hooks,
    _get_trace_callbacks,
    _get_tracer_project,
    _tracing_v2_is_enabled,
    tracing_v2_callback_var,
)
from langchain_core.tracers.langchain import LangChainTracer
from langchain_core.tracers.schemas import Run
from langchain_core.tracers.stdout import ConsoleCallbackHandler
from langchain_core.utils.env import env_var_is_set

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Coroutine, Generator, Sequence

    from tenacity import RetryCallState

    from langchain_core.agents import AgentAction, AgentFinish
    from langchain_core.documents import Document
    from langchain_core.outputs import ChatGenerationChunk, GenerationChunk, LLMResult
    from langchain_core.runnables.config import RunnableConfig

logger = logging.getLogger(__name__)


def _get_debug() -> bool:
    return get_debug()


@contextmanager
def trace_as_chain_group(
    group_name: str,
    callback_manager: CallbackManager | None = None,
    *,
    inputs: dict[str, Any] | None = None,
    project_name: str | None = None,
    example_id: str | UUID | None = None,
    run_id: UUID | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Generator[CallbackManagerForChainGroup, None, None]:
    """컨텍스트 매니저에서 체인 그룹에 대한 콜백 매니저를 가져옵니다.

    단일 체인으로 구성되지 않았더라도 여러 호출을 단일 실행으로 그룹화하는 데 유용합니다.

    Args:
        group_name: 체인 그룹의 이름.
        callback_manager: 사용할 콜백 매니저.
        inputs: 체인 그룹에 대한 입력.
        project_name: 프로젝트 이름.
        example_id: 예제 ID.
        run_id: 실행 ID.
        tags: 모든 실행에 적용할 상속 가능한 태그.
        metadata: 모든 실행에 적용할 메타데이터.

    !!! note
        LangSmith에서 추적을 보려면 `LANGCHAIN_TRACING_V2` 환경 변수를 true로 설정해야 합니다.

    Yields:
        체인 그룹에 대한 콜백 매니저.

    Example:
        ```python
        llm_input = "Foo"
        with trace_as_chain_group("group_name", inputs={"input": llm_input}) as manager:
            # 체인 그룹에 대한 콜백 매니저 사용
            res = llm.invoke(llm_input, {"callbacks": manager})
            manager.on_chain_end({"output": res})
        ```
    """
    cb = _get_trace_callbacks(
        project_name, example_id, callback_manager=callback_manager
    )
    cm = CallbackManager.configure(
        inheritable_callbacks=cb,
        inheritable_tags=tags,
        inheritable_metadata=metadata,
    )

    run_manager = cm.on_chain_start({"name": group_name}, inputs or {}, run_id=run_id)
    child_cm = run_manager.get_child()
    group_cm = CallbackManagerForChainGroup(
        child_cm.handlers,
        child_cm.inheritable_handlers,
        child_cm.parent_run_id,
        parent_run_manager=run_manager,
        tags=child_cm.tags,
        inheritable_tags=child_cm.inheritable_tags,
        metadata=child_cm.metadata,
        inheritable_metadata=child_cm.inheritable_metadata,
    )
    try:
        yield group_cm
    except Exception as e:
        if not group_cm.ended:
            run_manager.on_chain_error(e)
        raise
    else:
        if not group_cm.ended:
            run_manager.on_chain_end({})


@asynccontextmanager
async def atrace_as_chain_group(
    group_name: str,
    callback_manager: AsyncCallbackManager | None = None,
    *,
    inputs: dict[str, Any] | None = None,
    project_name: str | None = None,
    example_id: str | UUID | None = None,
    run_id: UUID | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> AsyncGenerator[AsyncCallbackManagerForChainGroup, None]:
    """컨텍스트 매니저에서 체인 그룹에 대한 비동기 콜백 매니저를 가져옵니다.

    단일 체인으로 구성되지 않았더라도 여러 비동기 호출을 단일 실행으로 그룹화하는 데 유용합니다.

    Args:
        group_name: 체인 그룹의 이름.
        callback_manager: 사용할 비동기 콜백 매니저로, 추적 및 기타 콜백 동작을 관리합니다.
        inputs: 체인 그룹에 대한 입력.
        project_name: 프로젝트 이름.
        example_id: 예제 ID.
        run_id: 실행 ID.
        tags: 모든 실행에 적용할 상속 가능한 태그.
        metadata: 모든 실행에 적용할 메타데이터.

    Yields:
        체인 그룹에 대한 비동기 콜백 매니저.

    !!! note
        LangSmith에서 추적을 보려면 `LANGCHAIN_TRACING_V2` 환경 변수를 true로 설정해야 합니다.

    Example:
        ```python
        llm_input = "Foo"
        async with atrace_as_chain_group(
            "group_name", inputs={"input": llm_input}
        ) as manager:
            # 체인 그룹에 대한 비동기 콜백 매니저 사용
            res = await llm.ainvoke(llm_input, {"callbacks": manager})
            await manager.on_chain_end({"output": res})
        ```
    """
    cb = _get_trace_callbacks(
        project_name, example_id, callback_manager=callback_manager
    )
    cm = AsyncCallbackManager.configure(
        inheritable_callbacks=cb, inheritable_tags=tags, inheritable_metadata=metadata
    )

    run_manager = await cm.on_chain_start(
        {"name": group_name}, inputs or {}, run_id=run_id
    )
    child_cm = run_manager.get_child()
    group_cm = AsyncCallbackManagerForChainGroup(
        child_cm.handlers,
        child_cm.inheritable_handlers,
        child_cm.parent_run_id,
        parent_run_manager=run_manager,
        tags=child_cm.tags,
        inheritable_tags=child_cm.inheritable_tags,
        metadata=child_cm.metadata,
        inheritable_metadata=child_cm.inheritable_metadata,
    )
    try:
        yield group_cm
    except Exception as e:
        if not group_cm.ended:
            await run_manager.on_chain_error(e)
        raise
    else:
        if not group_cm.ended:
            await run_manager.on_chain_end({})


Func = TypeVar("Func", bound=Callable)


def shielded(func: Func) -> Func:
    """awaitable 메서드가 항상 취소로부터 보호되도록 만듭니다.

    Args:
        func: 보호할 함수.

    Returns:
        보호된 함수

    """

    @functools.wraps(func)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        return await asyncio.shield(func(*args, **kwargs))

    return cast("Func", wrapped)


def handle_event(
    handlers: list[BaseCallbackHandler],
    event_name: str,
    ignore_condition_name: str | None,
    *args: Any,
    **kwargs: Any,
) -> None:
    """CallbackManager를 위한 범용 이벤트 핸들러입니다.

    !!! note
        이 함수는 `LangServe`에서 이벤트를 처리하는 데 사용됩니다.

    Args:
        handlers: 이벤트를 처리할 핸들러 목록.
        event_name: 이벤트 이름(예: `'on_llm_start'`).
        ignore_condition_name: 핸들러에 정의된 속성 이름으로, True일 경우
            해당 이벤트에 대해 핸들러를 건너뜁니다.
        *args: 이벤트 핸들러에 전달할 인자.
        **kwargs: 이벤트 핸들러에 전달할 키워드 인자

    """
    coros: list[Coroutine[Any, Any, Any]] = []

    try:
        message_strings: list[str] | None = None
        for handler in handlers:
            try:
                if ignore_condition_name is None or not getattr(
                    handler, ignore_condition_name
                ):
                    event = getattr(handler, event_name)(*args, **kwargs)
                    if asyncio.iscoroutine(event):
                        coros.append(event)
            except NotImplementedError as e:
                if event_name == "on_chat_model_start":
                    if message_strings is None:
                        message_strings = [get_buffer_string(m) for m in args[1]]
                    handle_event(
                        [handler],
                        "on_llm_start",
                        "ignore_llm",
                        args[0],
                        message_strings,
                        *args[2:],
                        **kwargs,
                    )
                else:
                    handler_name = handler.__class__.__name__
                    logger.warning(
                        "%s.%s 콜백에서 NotImplementedError 발생: %s",
                        handler_name,
                        event_name,
                        repr(e),
                    )
            except Exception as e:
                logger.warning(
                    "%s.%s 콜백에서 오류 발생: %s",
                    handler.__class__.__name__,
                    event_name,
                    repr(e),
                )
                if handler.raise_error:
                    raise
    finally:
        if coros:
            try:
                # 현재 이벤트 루프가 없으면 RuntimeError를 발생시킵니다.
                asyncio.get_running_loop()
                loop_running = True
            except RuntimeError:
                loop_running = False

            if loop_running:
                # 실행 중인 루프에 이 코루틴을 제출하려고 하면
                # 실행 중인 코루틴에서 여기에 도달했을 것이므로 데드락이 발생하며,
                # 이 코루틴을 실행하기 위해 중단할 수 없습니다.
                # 해결책은 전역 공유 스레드 풀 executor에서 동기 함수를 실행하여
                # 메인 이벤트 루프의 차단을 방지하는 것입니다.
                _executor().submit(
                    cast("Callable", copy_context().run), _run_coros, coros
                ).result()
            else:
                # 실행 중인 루프가 없으면 코루틴을 직접 실행할 수 있습니다.
                _run_coros(coros)


def _run_coros(coros: list[Coroutine[Any, Any, Any]]) -> None:
    if hasattr(asyncio, "Runner"):
        # Python 3.11 이상
        # 새 이벤트 루프에서 코루틴을 실행하며 다음을 처리합니다:
        # - 신호 핸들러 설치
        # - `coros`에 의해 예약된 대기 중인 작업 실행
        # - asyncgens와 executors 종료
        # - 루프 종료
        with asyncio.Runner() as runner:
            # 코루틴을 실행하고 결과를 가져옵니다
            for coro in coros:
                try:
                    runner.run(coro)
                except Exception as e:
                    logger.warning("콜백 코루틴에서 오류 발생: %s", repr(e))

            # coros에 의해 예약된 대기 중인 작업이 모두 완료될 때까지 실행합니다
            while pending := asyncio.all_tasks(runner.get_loop()):
                runner.run(asyncio.wait(pending))
    else:
        # Python 3.11 이전 버전에서는 Runner API를 사용할 수 없으므로
        # 각 코루틴을 새 이벤트 루프에서 실행해야 합니다.
        for coro in coros:
            try:
                asyncio.run(coro)
            except Exception as e:
                logger.warning("콜백 코루틴에서 오류 발생: %s", repr(e))


async def _ahandle_event_for_handler(
    handler: BaseCallbackHandler,
    event_name: str,
    ignore_condition_name: str | None,
    *args: Any,
    **kwargs: Any,
) -> None:
    try:
        if ignore_condition_name is None or not getattr(handler, ignore_condition_name):
            event = getattr(handler, event_name)
            if asyncio.iscoroutinefunction(event):
                await event(*args, **kwargs)
            elif handler.run_inline:
                event(*args, **kwargs)
            else:
                await asyncio.get_event_loop().run_in_executor(
                    None,
                    cast(
                        "Callable",
                        functools.partial(copy_context().run, event, *args, **kwargs),
                    ),
                )
    except NotImplementedError as e:
        if event_name == "on_chat_model_start":
            message_strings = [get_buffer_string(m) for m in args[1]]
            await _ahandle_event_for_handler(
                handler,
                "on_llm_start",
                "ignore_llm",
                args[0],
                message_strings,
                *args[2:],
                **kwargs,
            )
        else:
            logger.warning(
                "%s.%s 콜백에서 NotImplementedError 발생: %s",
                handler.__class__.__name__,
                event_name,
                repr(e),
            )
    except Exception as e:
        logger.warning(
            "%s.%s 콜백에서 오류 발생: %s",
            handler.__class__.__name__,
            event_name,
            repr(e),
        )
        if handler.raise_error:
            raise


async def ahandle_event(
    handlers: list[BaseCallbackHandler],
    event_name: str,
    ignore_condition_name: str | None,
    *args: Any,
    **kwargs: Any,
) -> None:
    """`AsyncCallbackManager`를 위한 비동기 범용 이벤트 핸들러입니다.

    !!! note
        이 함수는 `LangServe`에서 이벤트를 처리하는 데 사용됩니다.

    Args:
        handlers: 이벤트를 처리할 핸들러 목록.
        event_name: 이벤트 이름(예: `'on_llm_start'`).
        ignore_condition_name: 핸들러에 정의된 속성 이름으로, True일 경우
            해당 이벤트에 대해 핸들러를 건너뜁니다.
        *args: 이벤트 핸들러에 전달할 인자.
        **kwargs: 이벤트 핸들러에 전달할 키워드 인자.

    """
    for handler in [h for h in handlers if h.run_inline]:
        await _ahandle_event_for_handler(
            handler, event_name, ignore_condition_name, *args, **kwargs
        )
    await asyncio.gather(
        *(
            _ahandle_event_for_handler(
                handler,
                event_name,
                ignore_condition_name,
                *args,
                **kwargs,
            )
            for handler in handlers
            if not handler.run_inline
        )
    )


class BaseRunManager(RunManagerMixin):
    """실행 매니저의 기본 클래스(바인딩된 콜백 매니저)입니다."""

    def __init__(
        self,
        *,
        run_id: UUID,
        handlers: list[BaseCallbackHandler],
        inheritable_handlers: list[BaseCallbackHandler],
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        inheritable_tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inheritable_metadata: dict[str, Any] | None = None,
    ) -> None:
        """실행 매니저를 초기화합니다.

        Args:
            run_id: 실행 ID.
            handlers: 핸들러 목록.
            inheritable_handlers: 상속 가능한 핸들러 목록.
            parent_run_id: 부모 실행 ID.
            tags: 태그 목록.
            inheritable_tags: 상속 가능한 태그 목록.
            metadata: 메타데이터.
            inheritable_metadata: 상속 가능한 메타데이터.

        """
        self.run_id = run_id
        self.handlers = handlers
        self.inheritable_handlers = inheritable_handlers
        self.parent_run_id = parent_run_id
        self.tags = tags or []
        self.inheritable_tags = inheritable_tags or []
        self.metadata = metadata or {}
        self.inheritable_metadata = inheritable_metadata or {}

    @classmethod
    def get_noop_manager(cls) -> Self:
        """어떤 작업도 수행하지 않는 매니저를 반환합니다.

        Returns:
            noop 매니저.

        """
        return cls(
            run_id=uuid.uuid4(),
            handlers=[],
            inheritable_handlers=[],
            tags=[],
            inheritable_tags=[],
            metadata={},
            inheritable_metadata={},
        )


class RunManager(BaseRunManager):
    """동기 실행 매니저."""

    def on_text(
        self,
        text: str,
        **kwargs: Any,
    ) -> None:
        """텍스트가 수신되면 실행됩니다.

        Args:
            text: 수신된 텍스트.
            **kwargs: 추가 키워드 인자.
        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_text",
            None,
            text,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    def on_retry(
        self,
        retry_state: RetryCallState,
        **kwargs: Any,
    ) -> None:
        """재시도가 수신되면 실행됩니다.

        Args:
            retry_state: 재시도 상태.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_retry",
            "ignore_retry",
            retry_state,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )


class ParentRunManager(RunManager):
    """동기 부모 실행 관리자."""

    def get_child(self, tag: str | None = None) -> CallbackManager:
        """자식 콜백 매니저를 가져옵니다.

        Args:
            tag: 자식 콜백 매니저의 태그.

        Returns:
            자식 콜백 매니저.

        """
        manager = CallbackManager(handlers=[], parent_run_id=self.run_id)
        manager.set_handlers(self.inheritable_handlers)
        manager.add_tags(self.inheritable_tags)
        manager.add_metadata(self.inheritable_metadata)
        if tag is not None:
            manager.add_tags([tag], inherit=False)
        return manager


class AsyncRunManager(BaseRunManager, ABC):
    """비동기 실행 관리자."""

    @abstractmethod
    def get_sync(self) -> RunManager:
        """동등한 동기 RunManager를 가져옵니다.

        Returns:
            동기 RunManager.

        """

    async def on_text(
        self,
        text: str,
        **kwargs: Any,
    ) -> None:
        """텍스트가 수신되면 실행됩니다.

        Args:
            text: 수신된 텍스트.
            **kwargs: 추가 키워드 인자.
        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_text",
            None,
            text,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    async def on_retry(
        self,
        retry_state: RetryCallState,
        **kwargs: Any,
    ) -> None:
        """재시도가 수신되면 비동기 실행됩니다.

        Args:
            retry_state: 재시도 상태.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_retry",
            "ignore_retry",
            retry_state,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )


class AsyncParentRunManager(AsyncRunManager):
    """비동기 부모 실행 관리자."""

    def get_child(self, tag: str | None = None) -> AsyncCallbackManager:
        """자식 콜백 매니저를 가져옵니다.

        Args:
            tag: 자식 콜백 매니저의 태그.

        Returns:
            자식 콜백 매니저.

        """
        manager = AsyncCallbackManager(handlers=[], parent_run_id=self.run_id)
        manager.set_handlers(self.inheritable_handlers)
        manager.add_tags(self.inheritable_tags)
        manager.add_metadata(self.inheritable_metadata)
        if tag is not None:
            manager.add_tags([tag], inherit=False)
        return manager


class CallbackManagerForLLMRun(RunManager, LLMManagerMixin):
    """LLM 실행을 위한 콜백 관리자."""

    def on_llm_new_token(
        self,
        token: str,
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        **kwargs: Any,
    ) -> None:
        """LLM이 새 토큰을 생성할 때 실행됩니다.

        Args:
            token: 새 토큰.
            chunk: 청크.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_llm_new_token",
            "ignore_llm",
            token=token,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            chunk=chunk,
            **kwargs,
        )

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """LLM이 실행을 종료할 때 실행됩니다.

        Args:
            response: LLM 결과.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_llm_end",
            "ignore_llm",
            response,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    def on_llm_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """LLM에서 오류가 발생할 때 실행됩니다.

        Args:
            error: 오류.
            **kwargs: 추가 키워드 인자.
                - response (LLMResult): 오류가 발생하기 전에 생성된 응답.
        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_llm_error",
            "ignore_llm",
            error,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )


class AsyncCallbackManagerForLLMRun(AsyncRunManager, LLMManagerMixin):
    """LLM 실행을 위한 비동기 콜백 관리자."""

    def get_sync(self) -> CallbackManagerForLLMRun:
        """동등한 동기 RunManager를 가져옵니다.

        Returns:
            동기 RunManager.

        """
        return CallbackManagerForLLMRun(
            run_id=self.run_id,
            handlers=self.handlers,
            inheritable_handlers=self.inheritable_handlers,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            inheritable_tags=self.inheritable_tags,
            metadata=self.metadata,
            inheritable_metadata=self.inheritable_metadata,
        )

    async def on_llm_new_token(
        self,
        token: str,
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        **kwargs: Any,
    ) -> None:
        """LLM이 새 토큰을 생성할 때 실행됩니다.

        Args:
            token: 새 토큰.
            chunk: 청크.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_llm_new_token",
            "ignore_llm",
            token,
            chunk=chunk,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    @shielded
    async def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """LLM이 실행을 종료할 때 실행됩니다.

        Args:
            response: LLM 결과.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_llm_end",
            "ignore_llm",
            response,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    @shielded
    async def on_llm_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """LLM에서 오류가 발생할 때 실행됩니다.

        Args:
            error: 오류.
            **kwargs: 추가 키워드 인자.
                - response (LLMResult): 오류가 발생하기 전에 생성된 응답.



        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_llm_error",
            "ignore_llm",
            error,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )


class CallbackManagerForChainRun(ParentRunManager, ChainManagerMixin):
    """체인 실행을 위한 콜백 관리자."""

    def on_chain_end(self, outputs: dict[str, Any] | Any, **kwargs: Any) -> None:
        """체인이 실행을 종료할 때 실행됩니다.

        Args:
            outputs: 체인의 출력.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_chain_end",
            "ignore_chain",
            outputs,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    def on_chain_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """체인에서 오류가 발생할 때 실행됩니다.

        Args:
            error: 오류.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_chain_error",
            "ignore_chain",
            error,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    def on_agent_action(self, action: AgentAction, **kwargs: Any) -> None:
        """에이전트 동작이 수신되면 실행됩니다.

        Args:
            action: 에이전트 동작.
            **kwargs: 추가 키워드 인자.
        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_agent_action",
            "ignore_agent",
            action,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    def on_agent_finish(self, finish: AgentFinish, **kwargs: Any) -> None:
        """에이전트 완료가 수신되면 실행됩니다.

        Args:
            finish: 에이전트 완료.
            **kwargs: 추가 키워드 인자.
        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_agent_finish",
            "ignore_agent",
            finish,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )


class AsyncCallbackManagerForChainRun(AsyncParentRunManager, ChainManagerMixin):
    """체인 실행을 위한 비동기 콜백 관리자."""

    def get_sync(self) -> CallbackManagerForChainRun:
        """동등한 동기 RunManager를 가져옵니다.

        Returns:
            동기 RunManager.
        """
        return CallbackManagerForChainRun(
            run_id=self.run_id,
            handlers=self.handlers,
            inheritable_handlers=self.inheritable_handlers,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            inheritable_tags=self.inheritable_tags,
            metadata=self.metadata,
            inheritable_metadata=self.inheritable_metadata,
        )

    @shielded
    async def on_chain_end(self, outputs: dict[str, Any] | Any, **kwargs: Any) -> None:
        """체인이 실행을 종료할 때 실행됩니다.

        Args:
            outputs: 체인의 출력.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_chain_end",
            "ignore_chain",
            outputs,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    @shielded
    async def on_chain_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """체인에서 오류가 발생할 때 실행됩니다.

        Args:
            error: 오류.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_chain_error",
            "ignore_chain",
            error,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    async def on_agent_action(self, action: AgentAction, **kwargs: Any) -> None:
        """에이전트 동작이 수신될 때 실행됩니다.

        Args:
            action: 에이전트 동작.
            **kwargs: 추가 키워드 인자.
        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_agent_action",
            "ignore_agent",
            action,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    async def on_agent_finish(self, finish: AgentFinish, **kwargs: Any) -> None:
        """에이전트 완료가 수신될 때 실행됩니다.

        Args:
            finish: 에이전트 완료.
            **kwargs: 추가 키워드 인자.
        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_agent_finish",
            "ignore_agent",
            finish,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )


class CallbackManagerForToolRun(ParentRunManager, ToolManagerMixin):
    """도구 실행을 위한 콜백 관리자."""

    def on_tool_end(
        self,
        output: Any,
        **kwargs: Any,
    ) -> None:
        """도구가 실행을 종료할 때 실행됩니다.

        Args:
            output: 도구의 출력.
            **kwargs: 이벤트 핸들러에 전달할 키워드 인자

        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_tool_end",
            "ignore_agent",
            output,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    def on_tool_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """도구에서 오류가 발생할 때 실행됩니다.

        Args:
            error: 오류.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_tool_error",
            "ignore_agent",
            error,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )


class AsyncCallbackManagerForToolRun(AsyncParentRunManager, ToolManagerMixin):
    """도구 실행을 위한 비동기 콜백 관리자."""

    def get_sync(self) -> CallbackManagerForToolRun:
        """동등한 동기 RunManager를 가져옵니다.

        Returns:
            동기 RunManager.
        """
        return CallbackManagerForToolRun(
            run_id=self.run_id,
            handlers=self.handlers,
            inheritable_handlers=self.inheritable_handlers,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            inheritable_tags=self.inheritable_tags,
            metadata=self.metadata,
            inheritable_metadata=self.inheritable_metadata,
        )

    async def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        """도구가 실행을 종료할 때 비동기 실행됩니다.

        Args:
            output: 도구의 출력.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_tool_end",
            "ignore_agent",
            output,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    async def on_tool_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """도구에서 오류가 발생할 때 실행됩니다.

        Args:
            error: 오류.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_tool_error",
            "ignore_agent",
            error,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )


class CallbackManagerForRetrieverRun(ParentRunManager, RetrieverManagerMixin):
    """리트리버 실행을 위한 콜백 관리자."""

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        **kwargs: Any,
    ) -> None:
        """리트리버가 실행을 종료할 때 실행됩니다.

        Args:
            documents: 검색된 문서.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_retriever_end",
            "ignore_retriever",
            documents,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    def on_retriever_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """리트리버에서 오류가 발생할 때 실행됩니다.

        Args:
            error: 오류.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        handle_event(
            self.handlers,
            "on_retriever_error",
            "ignore_retriever",
            error,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )


class AsyncCallbackManagerForRetrieverRun(
    AsyncParentRunManager,
    RetrieverManagerMixin,
):
    """리트리버 실행을 위한 비동기 콜백 관리자."""

    def get_sync(self) -> CallbackManagerForRetrieverRun:
        """동등한 동기 RunManager를 가져옵니다.

        Returns:
            동기 RunManager.

        """
        return CallbackManagerForRetrieverRun(
            run_id=self.run_id,
            handlers=self.handlers,
            inheritable_handlers=self.inheritable_handlers,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            inheritable_tags=self.inheritable_tags,
            metadata=self.metadata,
            inheritable_metadata=self.inheritable_metadata,
        )

    @shielded
    async def on_retriever_end(
        self, documents: Sequence[Document], **kwargs: Any
    ) -> None:
        """리트리버가 실행을 종료할 때 실행됩니다.

        Args:
            documents: 검색된 문서.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_retriever_end",
            "ignore_retriever",
            documents,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )

    @shielded
    async def on_retriever_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """리트리버에서 오류가 발생할 때 실행됩니다.

        Args:
            error: 오류.
            **kwargs: 추가 키워드 인자.

        """
        if not self.handlers:
            return
        await ahandle_event(
            self.handlers,
            "on_retriever_error",
            "ignore_retriever",
            error,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            **kwargs,
        )


class CallbackManager(BaseCallbackManager):
    """LangChain을 위한 콜백 관리자."""

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> list[CallbackManagerForLLMRun]:
        """LLM이 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 LLM.
            prompts: 프롬프트 목록.
            run_id: 실행 ID.
            **kwargs: 추가 키워드 인자.

        Returns:
            LLM 실행으로서 각 프롬프트에 대한 콜백 관리자.

        """
        managers = []
        for i, prompt in enumerate(prompts):
            # 동일한 실행 ID를 가진 중복 실행을 가질 수 없습니다 (제공된 경우)
            run_id_ = run_id if i == 0 and run_id is not None else uuid.uuid4()
            handle_event(
                self.handlers,
                "on_llm_start",
                "ignore_llm",
                serialized,
                [prompt],
                run_id=run_id_,
                parent_run_id=self.parent_run_id,
                tags=self.tags,
                metadata=self.metadata,
                **kwargs,
            )

            managers.append(
                CallbackManagerForLLMRun(
                    run_id=run_id_,
                    handlers=self.handlers,
                    inheritable_handlers=self.inheritable_handlers,
                    parent_run_id=self.parent_run_id,
                    tags=self.tags,
                    inheritable_tags=self.inheritable_tags,
                    metadata=self.metadata,
                    inheritable_metadata=self.inheritable_metadata,
                )
            )

        return managers

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> list[CallbackManagerForLLMRun]:
        """채팅 모델이 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 LLM.
            messages: 메시지 목록.
            run_id: 실행 ID.
            **kwargs: 추가 키워드 인자.

        Returns:
            LLM 실행으로서 각 메시지 목록에 대한 콜백 관리자.

        """
        managers = []
        for message_list in messages:
            if run_id is not None:
                run_id_ = run_id
                run_id = None
            else:
                run_id_ = uuid.uuid4()
            handle_event(
                self.handlers,
                "on_chat_model_start",
                "ignore_chat_model",
                serialized,
                [message_list],
                run_id=run_id_,
                parent_run_id=self.parent_run_id,
                tags=self.tags,
                metadata=self.metadata,
                **kwargs,
            )

            managers.append(
                CallbackManagerForLLMRun(
                    run_id=run_id_,
                    handlers=self.handlers,
                    inheritable_handlers=self.inheritable_handlers,
                    parent_run_id=self.parent_run_id,
                    tags=self.tags,
                    inheritable_tags=self.inheritable_tags,
                    metadata=self.metadata,
                    inheritable_metadata=self.inheritable_metadata,
                )
            )

        return managers

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any] | Any,
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> CallbackManagerForChainRun:
        """체인이 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 체인.
            inputs: 체인에 대한 입력.
            run_id: 실행 ID.
            **kwargs: 추가 키워드 인자.

        Returns:
            체인 실행을 위한 콜백 관리자.

        """
        if run_id is None:
            run_id = uuid.uuid4()
        handle_event(
            self.handlers,
            "on_chain_start",
            "ignore_chain",
            serialized,
            inputs,
            run_id=run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            metadata=self.metadata,
            **kwargs,
        )

        return CallbackManagerForChainRun(
            run_id=run_id,
            handlers=self.handlers,
            inheritable_handlers=self.inheritable_handlers,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            inheritable_tags=self.inheritable_tags,
            metadata=self.metadata,
            inheritable_metadata=self.inheritable_metadata,
        )

    @override
    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> CallbackManagerForToolRun:
        """도구가 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 도구의 직렬화된 표현.
            input_str: 문자열로서 도구에 대한 입력.
                문자열이 아닌 입력은 문자열로 캐스트됩니다.
            run_id: 실행 ID.
            parent_run_id: 부모 실행 ID.
            inputs: 제공된 경우 도구에 대한 원본 입력.
                원본 입력이 필요한 경우 input_str 대신 사용을 권장합니다.
                제공된 경우 입력은 딕셔너리로 형식화되어야 합니다.
                키는 도구의 명명된 인수에 해당합니다.
            **kwargs: 이벤트 핸들러에 전달할 키워드 인자

        Returns:
            도구 실행을 위한 콜백 관리자.

        """
        if run_id is None:
            run_id = uuid.uuid4()

        handle_event(
            self.handlers,
            "on_tool_start",
            "ignore_agent",
            serialized,
            input_str,
            run_id=run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            metadata=self.metadata,
            inputs=inputs,
            **kwargs,
        )

        return CallbackManagerForToolRun(
            run_id=run_id,
            handlers=self.handlers,
            inheritable_handlers=self.inheritable_handlers,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            inheritable_tags=self.inheritable_tags,
            metadata=self.metadata,
            inheritable_metadata=self.inheritable_metadata,
        )

    @override
    def on_retriever_start(
        self,
        serialized: dict[str, Any] | None,
        query: str,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> CallbackManagerForRetrieverRun:
        """리트리버가 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 리트리버.
            query: 쿼리.
            run_id: 실행 ID.
            parent_run_id: 부모 실행 ID.
            **kwargs: 추가 키워드 인자.

        Returns:
            리트리버 실행을 위한 콜백 관리자.
        """
        if run_id is None:
            run_id = uuid.uuid4()

        handle_event(
            self.handlers,
            "on_retriever_start",
            "ignore_retriever",
            serialized,
            query,
            run_id=run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            metadata=self.metadata,
            **kwargs,
        )

        return CallbackManagerForRetrieverRun(
            run_id=run_id,
            handlers=self.handlers,
            inheritable_handlers=self.inheritable_handlers,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            inheritable_tags=self.inheritable_tags,
            metadata=self.metadata,
            inheritable_metadata=self.inheritable_metadata,
        )

    def on_custom_event(
        self,
        name: str,
        data: Any,
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """핸들러에 임시 이벤트를 전달합니다 (비동기 버전).

        이 이벤트는 LangChain 내부 코드에서 사용되어서는 안 됩니다. 이 이벤트는
        특별히 라이브러리 사용자가 애플리케이션에 맞춰진 사용자 정의
        이벤트를 전달하기 위한 것입니다.

        Args:
            name: 임시 이벤트의 이름.
            data: 임시 이벤트의 데이터.
            run_id: 실행 ID.

        Raises:
            ValueError: 추가 키워드 인자가 전달된 경우.
        """
        if not self.handlers:
            return
        if kwargs:
            msg = (
                "dispatcher API는 추가 키워드 인자를 허용하지 않습니다. "
                "추가 키워드 인자를 전달하지 말고 대신 "
                "data 필드에 포함시켜 주세요."
            )
            raise ValueError(msg)
        if run_id is None:
            run_id = uuid.uuid4()

        handle_event(
            self.handlers,
            "on_custom_event",
            "ignore_custom_event",
            name,
            data,
            run_id=run_id,
            tags=self.tags,
            metadata=self.metadata,
        )

    @classmethod
    def configure(
        cls,
        inheritable_callbacks: Callbacks = None,
        local_callbacks: Callbacks = None,
        verbose: bool = False,  # noqa: FBT001,FBT002
        inheritable_tags: list[str] | None = None,
        local_tags: list[str] | None = None,
        inheritable_metadata: dict[str, Any] | None = None,
        local_metadata: dict[str, Any] | None = None,
    ) -> CallbackManager:
        """콜백 관리자를 구성합니다.

        Args:
            inheritable_callbacks: 상속 가능한 콜백.
            local_callbacks: 로컬 콜백.
            verbose: 상세 모드 활성화 여부.
            inheritable_tags: 상속 가능한 태그.
            local_tags: 로컬 태그.
            inheritable_metadata: 상속 가능한 메타데이터.
            local_metadata: 로컬 메타데이터.

        Returns:
            구성된 콜백 관리자.
        """
        return _configure(
            cls,
            inheritable_callbacks,
            local_callbacks,
            inheritable_tags,
            local_tags,
            inheritable_metadata,
            local_metadata,
            verbose=verbose,
        )


class CallbackManagerForChainGroup(CallbackManager):
    """체인 그룹을 위한 콜백 관리자."""

    def __init__(
        self,
        handlers: list[BaseCallbackHandler],
        inheritable_handlers: list[BaseCallbackHandler] | None = None,
        parent_run_id: UUID | None = None,
        *,
        parent_run_manager: CallbackManagerForChainRun,
        **kwargs: Any,
    ) -> None:
        """콜백 관리자를 초기화합니다.

        Args:
            handlers: 핸들러 목록.
            inheritable_handlers: 상속 가능한 핸들러 목록.
            parent_run_id: 부모 실행 ID.
            parent_run_manager: 부모 실행 관리자.
            **kwargs: 추가 키워드 인자.

        """
        super().__init__(
            handlers,
            inheritable_handlers,
            parent_run_id,
            **kwargs,
        )
        self.parent_run_manager = parent_run_manager
        self.ended = False

    @override
    def copy(self) -> CallbackManagerForChainGroup:
        return self.__class__(
            handlers=self.handlers.copy(),
            inheritable_handlers=self.inheritable_handlers.copy(),
            parent_run_id=self.parent_run_id,
            tags=self.tags.copy(),
            inheritable_tags=self.inheritable_tags.copy(),
            metadata=self.metadata.copy(),
            inheritable_metadata=self.inheritable_metadata.copy(),
            parent_run_manager=self.parent_run_manager,
        )

    def merge(
        self: CallbackManagerForChainGroup, other: BaseCallbackManager
    ) -> CallbackManagerForChainGroup:
        """그룹 콜백 관리자를 다른 콜백 관리자와 병합합니다.

        부모 실행 관리자가 보존되도록 기본 클래스의 병합 메서드를 덮어씁니다.
        현재 객체의 parent_run_manager를 유지합니다.

        Returns:
            다른 객체의 핸들러, 태그 및 기타 속성이 병합된 현재 객체의 복사본.

        Example: 두 콜백 관리자 병합하기.

            ```python
            from langchain_core.callbacks.manager import (
                CallbackManager,
                trace_as_chain_group,
            )
            from langchain_core.callbacks.stdout import StdOutCallbackHandler

            manager = CallbackManager(handlers=[StdOutCallbackHandler()], tags=["tag2"])
            with trace_as_chain_group("My Group Name", tags=["tag1"]) as group_manager:
                merged_manager = group_manager.merge(manager)
                print(type(merged_manager))
                # <class 'langchain_core.callbacks.manager.CallbackManagerForChainGroup'>

                print(merged_manager.handlers)
                # [
                #    <langchain_core.callbacks.stdout.LangChainTracer object at ...>,
                #    <langchain_core.callbacks.streaming_stdout.StdOutCallbackHandler object at ...>,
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
            parent_run_manager=self.parent_run_manager,
        )

        handlers = self.handlers + other.handlers
        inheritable_handlers = self.inheritable_handlers + other.inheritable_handlers

        for handler in handlers:
            manager.add_handler(handler)

        for handler in inheritable_handlers:
            manager.add_handler(handler, inherit=True)
        return manager

    def on_chain_end(self, outputs: dict[str, Any] | Any, **kwargs: Any) -> None:
        """추적된 체인 그룹이 종료될 때 실행됩니다.

        Args:
            outputs: 체인의 출력.
            **kwargs: 추가 키워드 인자.

        """
        self.ended = True
        return self.parent_run_manager.on_chain_end(outputs, **kwargs)

    def on_chain_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """체인에서 오류가 발생할 때 실행됩니다.

        Args:
            error: 오류.
            **kwargs: 추가 키워드 인자.

        """
        self.ended = True
        return self.parent_run_manager.on_chain_error(error, **kwargs)


class AsyncCallbackManager(BaseCallbackManager):
    """LangChain의 콜백을 처리하는 비동기 콜백 관리자."""

    @property
    def is_async(self) -> bool:
        """핸들러가 비동기인지 반환합니다."""
        return True

    async def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> list[AsyncCallbackManagerForLLMRun]:
        """LLM이 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 LLM.
            prompts: 프롬프트 목록.
            run_id: 실행 ID.
            **kwargs: 추가 키워드 인자.

        Returns:
            각 프롬프트에 해당하는 각 LLM 실행에 대한 비동기 콜백 관리자 목록.
        """
        inline_tasks = []
        non_inline_tasks = []
        inline_handlers = [handler for handler in self.handlers if handler.run_inline]
        non_inline_handlers = [
            handler for handler in self.handlers if not handler.run_inline
        ]
        managers = []

        for prompt in prompts:
            if run_id is not None:
                run_id_ = run_id
                run_id = None
            else:
                run_id_ = uuid.uuid4()

            if inline_handlers:
                inline_tasks.append(
                    ahandle_event(
                        inline_handlers,
                        "on_llm_start",
                        "ignore_llm",
                        serialized,
                        [prompt],
                        run_id=run_id_,
                        parent_run_id=self.parent_run_id,
                        tags=self.tags,
                        metadata=self.metadata,
                        **kwargs,
                    )
                )
            else:
                non_inline_tasks.append(
                    ahandle_event(
                        non_inline_handlers,
                        "on_llm_start",
                        "ignore_llm",
                        serialized,
                        [prompt],
                        run_id=run_id_,
                        parent_run_id=self.parent_run_id,
                        tags=self.tags,
                        metadata=self.metadata,
                        **kwargs,
                    )
                )

            managers.append(
                AsyncCallbackManagerForLLMRun(
                    run_id=run_id_,
                    handlers=self.handlers,
                    inheritable_handlers=self.inheritable_handlers,
                    parent_run_id=self.parent_run_id,
                    tags=self.tags,
                    inheritable_tags=self.inheritable_tags,
                    metadata=self.metadata,
                    inheritable_metadata=self.inheritable_metadata,
                )
            )

        # 인라인 작업을 순차적으로 실행합니다
        for inline_task in inline_tasks:
            await inline_task

        # 인라인이 아닌 작업을 동시에 실행합니다
        if non_inline_tasks:
            await asyncio.gather(*non_inline_tasks)

        return managers

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> list[AsyncCallbackManagerForLLMRun]:
        """LLM이 실행을 시작할 때 비동기 실행됩니다.

        Args:
            serialized: 직렬화된 LLM.
            messages: 메시지 목록.
            run_id: 실행 ID.
            **kwargs: 추가 키워드 인자.

        Returns:
            각 내부 메시지 목록에 해당하는 각 LLM 실행에 대한 비동기 콜백 관리자 목록.
        """
        inline_tasks = []
        non_inline_tasks = []
        managers = []

        for message_list in messages:
            if run_id is not None:
                run_id_ = run_id
                run_id = None
            else:
                run_id_ = uuid.uuid4()

            for handler in self.handlers:
                task = ahandle_event(
                    [handler],
                    "on_chat_model_start",
                    "ignore_chat_model",
                    serialized,
                    [message_list],
                    run_id=run_id_,
                    parent_run_id=self.parent_run_id,
                    tags=self.tags,
                    metadata=self.metadata,
                    **kwargs,
                )
                if handler.run_inline:
                    inline_tasks.append(task)
                else:
                    non_inline_tasks.append(task)

            managers.append(
                AsyncCallbackManagerForLLMRun(
                    run_id=run_id_,
                    handlers=self.handlers,
                    inheritable_handlers=self.inheritable_handlers,
                    parent_run_id=self.parent_run_id,
                    tags=self.tags,
                    inheritable_tags=self.inheritable_tags,
                    metadata=self.metadata,
                    inheritable_metadata=self.inheritable_metadata,
                )
            )

        # 인라인 작업을 순차적으로 실행합니다
        for task in inline_tasks:
            await task

        # 인라인이 아닌 작업을 동시에 실행합니다
        if non_inline_tasks:
            await asyncio.gather(*non_inline_tasks)

        return managers

    async def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any] | Any,
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> AsyncCallbackManagerForChainRun:
        """체인이 실행을 시작할 때 비동기 실행됩니다.

        Args:
            serialized: 직렬화된 체인.
            inputs: 체인에 대한 입력.
            run_id: 실행 ID.
            **kwargs: 추가 키워드 인자.

        Returns:
            체인 실행을 위한 비동기 콜백 관리자.
        """
        if run_id is None:
            run_id = uuid.uuid4()

        await ahandle_event(
            self.handlers,
            "on_chain_start",
            "ignore_chain",
            serialized,
            inputs,
            run_id=run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            metadata=self.metadata,
            **kwargs,
        )

        return AsyncCallbackManagerForChainRun(
            run_id=run_id,
            handlers=self.handlers,
            inheritable_handlers=self.inheritable_handlers,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            inheritable_tags=self.inheritable_tags,
            metadata=self.metadata,
            inheritable_metadata=self.inheritable_metadata,
        )

    @override
    async def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> AsyncCallbackManagerForToolRun:
        """도구가 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 도구.
            input_str: 도구에 대한 입력.
            run_id: 실행 ID.
            parent_run_id: 부모 실행의 ID.
            **kwargs: 추가 키워드 인자.

        Returns:
            도구 실행을 위한 비동기 콜백 관리자.
        """
        if run_id is None:
            run_id = uuid.uuid4()

        await ahandle_event(
            self.handlers,
            "on_tool_start",
            "ignore_agent",
            serialized,
            input_str,
            run_id=run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            metadata=self.metadata,
            **kwargs,
        )

        return AsyncCallbackManagerForToolRun(
            run_id=run_id,
            handlers=self.handlers,
            inheritable_handlers=self.inheritable_handlers,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            inheritable_tags=self.inheritable_tags,
            metadata=self.metadata,
            inheritable_metadata=self.inheritable_metadata,
        )

    async def on_custom_event(
        self,
        name: str,
        data: Any,
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """핸들러에 임시 이벤트를 전송합니다 (비동기 버전).

        이 이벤트는 내부 LangChain 코드에서 사용되어서는 안 됩니다. 이 이벤트는
        특히 라이브러리 사용자가 자신의 애플리케이션에 맞춤화된 사용자 정의
        이벤트를 전송하기 위한 것입니다.

        Args:
            name: 임시 이벤트의 이름.
            data: 임시 이벤트의 데이터.
            run_id: 실행 ID.

        Raises:
            ValueError: 추가 키워드 인자가 전달된 경우.
        """
        if not self.handlers:
            return
        if run_id is None:
            run_id = uuid.uuid4()

        if kwargs:
            msg = (
                "dispatcher API는 추가 키워드 인자를 허용하지 않습니다. "
                "추가 키워드 인자를 전달하지 말고 대신 "
                "data 필드에 포함시켜 주세요."
            )
            raise ValueError(msg)
        await ahandle_event(
            self.handlers,
            "on_custom_event",
            "ignore_custom_event",
            name,
            data,
            run_id=run_id,
            tags=self.tags,
            metadata=self.metadata,
        )

    @override
    async def on_retriever_start(
        self,
        serialized: dict[str, Any] | None,
        query: str,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> AsyncCallbackManagerForRetrieverRun:
        """리트리버가 실행을 시작할 때 실행됩니다.

        Args:
            serialized: 직렬화된 리트리버.
            query: 쿼리.
            run_id: 실행 ID.
            parent_run_id: 부모 실행의 ID.
            **kwargs: 추가 키워드 인자.

        Returns:
            리트리버 실행을 위한 비동기 콜백 관리자.
        """
        if run_id is None:
            run_id = uuid.uuid4()

        await ahandle_event(
            self.handlers,
            "on_retriever_start",
            "ignore_retriever",
            serialized,
            query,
            run_id=run_id,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            metadata=self.metadata,
            **kwargs,
        )

        return AsyncCallbackManagerForRetrieverRun(
            run_id=run_id,
            handlers=self.handlers,
            inheritable_handlers=self.inheritable_handlers,
            parent_run_id=self.parent_run_id,
            tags=self.tags,
            inheritable_tags=self.inheritable_tags,
            metadata=self.metadata,
            inheritable_metadata=self.inheritable_metadata,
        )

    @classmethod
    def configure(
        cls,
        inheritable_callbacks: Callbacks = None,
        local_callbacks: Callbacks = None,
        verbose: bool = False,  # noqa: FBT001,FBT002
        inheritable_tags: list[str] | None = None,
        local_tags: list[str] | None = None,
        inheritable_metadata: dict[str, Any] | None = None,
        local_metadata: dict[str, Any] | None = None,
    ) -> AsyncCallbackManager:
        """비동기 콜백 관리자를 구성합니다.

        Args:
            inheritable_callbacks: 상속 가능한 콜백.
            local_callbacks: 로컬 콜백.
            verbose: verbose 모드 활성화 여부.
            inheritable_tags: 상속 가능한 태그.
            local_tags: 로컬 태그.
            inheritable_metadata: 상속 가능한 메타데이터.
            local_metadata: 로컬 메타데이터.

        Returns:
            구성된 비동기 콜백 관리자.
        """
        return _configure(
            cls,
            inheritable_callbacks,
            local_callbacks,
            inheritable_tags,
            local_tags,
            inheritable_metadata,
            local_metadata,
            verbose=verbose,
        )


class AsyncCallbackManagerForChainGroup(AsyncCallbackManager):
    """체인 그룹을 위한 비동기 콜백 관리자."""

    def __init__(
        self,
        handlers: list[BaseCallbackHandler],
        inheritable_handlers: list[BaseCallbackHandler] | None = None,
        parent_run_id: UUID | None = None,
        *,
        parent_run_manager: AsyncCallbackManagerForChainRun,
        **kwargs: Any,
    ) -> None:
        """비동기 콜백 관리자를 초기화합니다.

        Args:
            handlers: 핸들러 목록.
            inheritable_handlers: 상속 가능한 핸들러 목록.
            parent_run_id: 부모 실행의 ID.
            parent_run_manager: 부모 실행 관리자.
            **kwargs: 추가 키워드 인자.
        """
        super().__init__(
            handlers,
            inheritable_handlers,
            parent_run_id,
            **kwargs,
        )
        self.parent_run_manager = parent_run_manager
        self.ended = False

    def copy(self) -> AsyncCallbackManagerForChainGroup:
        """비동기 콜백 관리자의 복사본을 반환합니다."""
        return self.__class__(
            handlers=self.handlers.copy(),
            inheritable_handlers=self.inheritable_handlers.copy(),
            parent_run_id=self.parent_run_id,
            tags=self.tags.copy(),
            inheritable_tags=self.inheritable_tags.copy(),
            metadata=self.metadata.copy(),
            inheritable_metadata=self.inheritable_metadata.copy(),
            parent_run_manager=self.parent_run_manager,
        )

    def merge(
        self: AsyncCallbackManagerForChainGroup, other: BaseCallbackManager
    ) -> AsyncCallbackManagerForChainGroup:
        """그룹 콜백 관리자를 다른 콜백 관리자와 병합합니다.

        부모 실행 관리자가 보존되도록 기본 클래스의 병합 메서드를 덮어씁니다.
        현재 객체의 parent_run_manager를 유지합니다.

        Returns:
            다른 콜백 관리자의 핸들러, 태그 등이 병합된 현재
            AsyncCallbackManagerForChainGroup의 복사본.

        Example: 두 콜백 관리자 병합하기.

            ```python
            from langchain_core.callbacks.manager import (
                CallbackManager,
                atrace_as_chain_group,
            )
            from langchain_core.callbacks.stdout import StdOutCallbackHandler

            manager = CallbackManager(handlers=[StdOutCallbackHandler()], tags=["tag2"])
            async with atrace_as_chain_group(
                "My Group Name", tags=["tag1"]
            ) as group_manager:
                merged_manager = group_manager.merge(manager)
                print(type(merged_manager))
                # <class 'langchain_core.callbacks.manager.AsyncCallbackManagerForChainGroup'>

                print(merged_manager.handlers)
                # [
                #    <langchain_core.callbacks.stdout.LangChainTracer object at ...>,
                #    <langchain_core.callbacks.streaming_stdout.StdOutCallbackHandler object at ...>,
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
            parent_run_manager=self.parent_run_manager,
        )

        handlers = self.handlers + other.handlers
        inheritable_handlers = self.inheritable_handlers + other.inheritable_handlers

        for handler in handlers:
            manager.add_handler(handler)

        for handler in inheritable_handlers:
            manager.add_handler(handler, inherit=True)
        return manager

    async def on_chain_end(self, outputs: dict[str, Any] | Any, **kwargs: Any) -> None:
        """추적된 체인 그룹이 종료될 때 실행됩니다.

        Args:
            outputs: 체인의 출력.
            **kwargs: 추가 키워드 인자.
        """
        self.ended = True
        await self.parent_run_manager.on_chain_end(outputs, **kwargs)

    async def on_chain_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """체인에서 오류가 발생할 때 실행됩니다.

        Args:
            error: 오류.
            **kwargs: 추가 키워드 인자.
        """
        self.ended = True
        await self.parent_run_manager.on_chain_error(error, **kwargs)


T = TypeVar("T", CallbackManager, AsyncCallbackManager)


def _configure(
    callback_manager_cls: type[T],
    inheritable_callbacks: Callbacks = None,
    local_callbacks: Callbacks = None,
    inheritable_tags: list[str] | None = None,
    local_tags: list[str] | None = None,
    inheritable_metadata: dict[str, Any] | None = None,
    local_metadata: dict[str, Any] | None = None,
    *,
    verbose: bool = False,
) -> T:
    """콜백 관리자를 구성합니다.

    Args:
        callback_manager_cls: 콜백 관리자 클래스.
        inheritable_callbacks: 상속 가능한 콜백.
        local_callbacks: 로컬 콜백.
        inheritable_tags: 상속 가능한 태그.
        local_tags: 로컬 태그.
        inheritable_metadata: 상속 가능한 메타데이터.
        local_metadata: 로컬 메타데이터.
        verbose: verbose 모드 활성화 여부.

    Raises:
        RuntimeError: `LANGCHAIN_TRACING`은 설정되었지만 `LANGCHAIN_TRACING_V2`는 설정되지 않은 경우.

    Returns:
        구성된 콜백 관리자.
    """
    tracing_context = get_tracing_context()
    tracing_metadata = tracing_context["metadata"]
    tracing_tags = tracing_context["tags"]
    run_tree: Run | None = tracing_context["parent"]
    parent_run_id = None if run_tree is None else run_tree.id
    callback_manager = callback_manager_cls(
        handlers=[],
        parent_run_id=parent_run_id,
    )
    if inheritable_callbacks or local_callbacks:
        if isinstance(inheritable_callbacks, list) or inheritable_callbacks is None:
            inheritable_callbacks_ = inheritable_callbacks or []
            callback_manager = callback_manager_cls(
                handlers=inheritable_callbacks_.copy(),
                inheritable_handlers=inheritable_callbacks_.copy(),
                parent_run_id=parent_run_id,
            )
        else:
            parent_run_id_ = inheritable_callbacks.parent_run_id
            # 외부 추적 컨텍스트와 상속된 컨텍스트 간의 연결을 끊습니다
            if parent_run_id is not None and (
                parent_run_id_ is None
                # LC 부모가 이미 실행 트리에 반영된 경우,
                # run_tree가 동일한 부모이거나 부모의 자식임을 알 수 있습니다.
                or (run_tree and str(parent_run_id_) in run_tree.dotted_order)
            ):
                parent_run_id_ = parent_run_id
                # 그렇지 않으면 LC 컨텍스트가 실행 트리를 넘어 진행되었으며
                # 부모를 상속하지 않아야 한다고 가정합니다.
            callback_manager = callback_manager_cls(
                handlers=inheritable_callbacks.handlers.copy(),
                inheritable_handlers=inheritable_callbacks.inheritable_handlers.copy(),
                parent_run_id=parent_run_id_,
                tags=inheritable_callbacks.tags.copy(),
                inheritable_tags=inheritable_callbacks.inheritable_tags.copy(),
                metadata=inheritable_callbacks.metadata.copy(),
                inheritable_metadata=inheritable_callbacks.inheritable_metadata.copy(),
            )
        local_handlers_ = (
            local_callbacks
            if isinstance(local_callbacks, list)
            else (local_callbacks.handlers if local_callbacks else [])
        )
        for handler in local_handlers_:
            callback_manager.add_handler(handler, inherit=False)
    if inheritable_tags or local_tags:
        callback_manager.add_tags(inheritable_tags or [])
        callback_manager.add_tags(local_tags or [], inherit=False)
    if inheritable_metadata or local_metadata:
        callback_manager.add_metadata(inheritable_metadata or {})
        callback_manager.add_metadata(local_metadata or {}, inherit=False)
    if tracing_metadata:
        callback_manager.add_metadata(tracing_metadata.copy())
    if tracing_tags:
        callback_manager.add_tags(tracing_tags.copy())

    v1_tracing_enabled_ = env_var_is_set("LANGCHAIN_TRACING") or env_var_is_set(
        "LANGCHAIN_HANDLER"
    )

    tracer_v2 = tracing_v2_callback_var.get()
    tracing_v2_enabled_ = _tracing_v2_is_enabled()

    if v1_tracing_enabled_ and not tracing_v2_enabled_:
        # 둘 다 활성화된 경우 v1 추적기를 무시할 수 있습니다
        msg = (
            "LangChainTracerV1을 사용한 추적은 더 이상 지원되지 않습니다. "
            "대신 추적을 활성화하려면 LANGCHAIN_TRACING_V2 환경 변수를 설정하세요."
        )
        raise RuntimeError(msg)

    tracer_project = _get_tracer_project()
    debug = _get_debug()
    if verbose or debug or tracing_v2_enabled_:
        if verbose and not any(
            isinstance(handler, StdOutCallbackHandler)
            for handler in callback_manager.handlers
        ):
            if debug:
                pass
            else:
                callback_manager.add_handler(StdOutCallbackHandler(), inherit=False)
        if debug and not any(
            isinstance(handler, ConsoleCallbackHandler)
            for handler in callback_manager.handlers
        ):
            callback_manager.add_handler(ConsoleCallbackHandler())
        if tracing_v2_enabled_ and not any(
            isinstance(handler, LangChainTracer)
            for handler in callback_manager.handlers
        ):
            if tracer_v2:
                callback_manager.add_handler(tracer_v2)
            else:
                try:
                    handler = LangChainTracer(
                        project_name=tracer_project,
                        client=(
                            run_tree.client
                            if run_tree is not None
                            else tracing_context["client"]
                        ),
                        tags=tracing_tags,
                    )
                    callback_manager.add_handler(handler)
                except Exception as e:
                    logger.warning(
                        "요청된 LangChainTracer를 로드할 수 없습니다. "
                        "이 경고를 비활성화하려면 "
                        "LANGCHAIN_TRACING_V2 환경 변수를 설정 해제하세요.\n"
                        "%s",
                        repr(e),
                    )
        if run_tree is not None:
            for handler in callback_manager.handlers:
                if isinstance(handler, LangChainTracer):
                    handler.order_map[run_tree.id] = (
                        run_tree.trace_id,
                        run_tree.dotted_order,
                    )
                    handler.run_map[str(run_tree.id)] = run_tree
    for var, inheritable, handler_class, env_var in _configure_hooks:
        create_one = (
            env_var is not None
            and env_var_is_set(env_var)
            and handler_class is not None
        )
        if var.get() is not None or create_one:
            var_handler = (
                var.get() or cast("type[BaseCallbackHandler]", handler_class)()
            )
            if handler_class is None:
                if not any(
                    handler is var_handler  # 직접 포인터 비교
                    for handler in callback_manager.handlers
                ):
                    callback_manager.add_handler(var_handler, inheritable)
            elif not any(
                isinstance(handler, handler_class)
                for handler in callback_manager.handlers
            ):
                callback_manager.add_handler(var_handler, inheritable)
    return callback_manager


async def adispatch_custom_event(
    name: str, data: Any, *, config: RunnableConfig | None = None
) -> None:
    """핸들러에 임시 이벤트를 전송합니다.

    Args:
        name: 임시 이벤트의 이름.
        data: 임시 이벤트의 데이터. 자유 형식 데이터입니다. 이상적으로는
            다운스트림의 직렬화 문제를 방지하기 위해 JSON 직렬화 가능해야 하지만,
            이것은 강제되지 않습니다.
        config: 선택적 config 객체. 비동기 API를 미러링하지만 반드시 필요하지는 않습니다.

    Raises:
        RuntimeError: 이벤트와 연결할 부모 실행 ID가 없는 경우.

    Example:
        ```python
        from langchain_core.callbacks import (
            AsyncCallbackHandler,
            adispatch_custom_event
        )
        from langchain_core.runnable import RunnableLambda

        class CustomCallbackManager(AsyncCallbackHandler):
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
                print(f"커스텀 이벤트 수신: {name}, 데이터: {data}")

        callback = CustomCallbackManager()

        async def foo(inputs):
            await adispatch_custom_event("my_event", {"bar": "buzz})
            return inputs

        foo_ = RunnableLambda(foo)
        await foo_.ainvoke({"a": "1"}, {"callbacks": [CustomCallbackManager()]})
        ```

    Example: astream 이벤트와 함께 사용

        ```python
        from langchain_core.callbacks import (
            AsyncCallbackHandler,
            adispatch_custom_event
        )
        from langchain_core.runnable import RunnableLambda

        class CustomCallbackManager(AsyncCallbackHandler):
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
                print(f"커스텀 이벤트 수신: {name}, 데이터: {data}")

        callback = CustomCallbackManager()

        async def foo(inputs):
            await adispatch_custom_event("event_type_1", {"bar": "buzz})
            await adispatch_custom_event("event_type_2", 5)
            return inputs

        foo_ = RunnableLambda(foo)

        async for event in foo_.ainvoke_stream(
            {"a": "1"},
            version="v2",
            config={"callbacks": [CustomCallbackManager()]}
        ):
            print(event)
        ```

    !!! warning
        python <= 3.10을 사용하고 비동기를 사용하는 경우, `config` 매개변수를
        반드시 지정해야 하며 그렇지 않으면 함수가 오류를 발생시킵니다.
        이는 python <= 3.10의 asyncio 제한 사항 때문이며, 이로 인해 LangChain이
        사용자를 대신하여 config 객체를 자동으로 전파하는 것을 방지합니다.
    """
    # 순환 import를 방지하기 위해 로컬에서 import합니다.
    from langchain_core.runnables.config import (  # noqa: PLC0415
        ensure_config,
        get_async_callback_manager_for_config,
    )

    config = ensure_config(config)
    callback_manager = get_async_callback_manager_for_config(config)
    # 부모 실행을 위한 콜백 관리자를 가져오려고 합니다.
    # 이것은 도구나 람다 내에서 임시 이벤트를 전송하고 메타데이터 이벤트가
    # 각각에 대해 새 실행 ID가 생성되는 대신 부모 실행과 연결되도록 하기 위한
    # 현재의 임시 해결책입니다.
    if callback_manager.parent_run_id is None:
        msg = (
            "부모 실행 ID 없이는 임시 이벤트를 전송할 수 없습니다. "
            "이 함수는 기존 실행 내에서만 호출할 수 있습니다(예: "
            "도구 내부, RunnableLambda 또는 RunnableGenerator 내부). "
            "이미 그렇게 하고 있는데도 이 오류가 표시되면 "
            "config 매개변수를 명시적으로 전달해 보세요."
        )
        raise RuntimeError(msg)

    await callback_manager.on_custom_event(
        name,
        data,
        run_id=callback_manager.parent_run_id,
    )


def dispatch_custom_event(
    name: str, data: Any, *, config: RunnableConfig | None = None
) -> None:
    """임시 이벤트를 전송합니다.

    Args:
        name: 임시 이벤트의 이름.
        data: 임시 이벤트의 데이터. 자유 형식 데이터입니다. 이상적으로는
            다운스트림의 직렬화 문제를 방지하기 위해 JSON 직렬화 가능해야 하지만,
            이것은 강제되지 않습니다.
        config: 선택적 config 객체. 비동기 API를 미러링하지만 반드시 필요하지는 않습니다.

    Raises:
        RuntimeError: 이벤트와 연결할 부모 실행 ID가 없는 경우.

    Example:
        ```python
        from langchain_core.callbacks import BaseCallbackHandler
        from langchain_core.callbacks import dispatch_custom_event
        from langchain_core.runnable import RunnableLambda

        class CustomCallbackManager(BaseCallbackHandler):
            def on_custom_event(
                self,
                name: str,
                data: Any,
                *,
                run_id: UUID,
                tags: list[str] | None = None,
                metadata: dict[str, Any] | None = None,
                **kwargs: Any,
            ) -> None:
                print(f"커스텀 이벤트 수신: {name}, 데이터: {data}")

        def foo(inputs):
            dispatch_custom_event("my_event", {"bar": "buzz})
            return inputs

        foo_ = RunnableLambda(foo)
        foo_.invoke({"a": "1"}, {"callbacks": [CustomCallbackManager()]})
        ```
    """
    # 순환 import를 방지하기 위해 로컬에서 import합니다.
    from langchain_core.runnables.config import (  # noqa: PLC0415
        ensure_config,
        get_callback_manager_for_config,
    )

    config = ensure_config(config)
    callback_manager = get_callback_manager_for_config(config)
    # 부모 실행을 위한 콜백 관리자를 가져오려고 합니다.
    # 이것은 도구나 람다 내에서 임시 이벤트를 전송하고 메타데이터 이벤트가
    # 각각에 대해 새 실행 ID가 생성되는 대신 부모 실행과 연결되도록 하기 위한
    # 현재의 임시 해결책입니다.
    if callback_manager.parent_run_id is None:
        msg = (
            "부모 실행 ID 없이는 임시 이벤트를 전송할 수 없습니다. "
            "이 함수는 기존 실행 내에서만 호출할 수 있습니다(예: "
            "도구 내부, RunnableLambda 또는 RunnableGenerator 내부). "
            "이미 그렇게 하고 있는데도 이 오류가 표시되면 "
            "config 매개변수를 명시적으로 전달해 보세요."
        )
        raise RuntimeError(msg)
    callback_manager.on_custom_event(
        name,
        data,
        run_id=callback_manager.parent_run_id,
    )


@functools.lru_cache(maxsize=1)
def _executor() -> ThreadPoolExecutor:
    # 사용자가 SYNC 컨텍스트에서 실행할 ASYNC 콜백 핸들러를 지정하고
    # 이벤트 루프가 이미 실행 중인 경우, 데드락이 발생할 수 있으므로
    # 실행 중인 루프에 코루틴을 제출할 수 없습니다. 대신 백그라운드 스레드에서
    # 스케줄링해야 합니다. 매번 새 executor를 생성하고 종료하는 것을 피하기 위해
    # 지연 생성되는 공유 executor를 사용합니다. 일반적인 langchain 병렬 처리
    # (batch 등)를 사용하는 경우 1개의 워커만 필요하지만, 자체 executor와
    # 혼합하여 사용할 때 속도 저하 가능성을 줄이기 위해 지금은 더 많이 허용합니다.
    cutie = ThreadPoolExecutor(max_workers=10)
    atexit.register(cutie.shutdown, wait=True)
    return cutie
