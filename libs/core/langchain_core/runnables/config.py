"""Runnable을 위한 설정 유틸리티입니다."""

from __future__ import annotations

import asyncio
import uuid
import warnings
from collections.abc import Awaitable, Callable, Generator, Iterable, Iterator, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import Context, ContextVar, Token, copy_context
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    ParamSpec,
    TypeVar,
    cast,
)

from langsmith.run_helpers import _set_tracing_context, get_tracing_context
from typing_extensions import TypedDict

from langchain_core.callbacks.manager import AsyncCallbackManager, CallbackManager
from langchain_core.runnables.utils import (
    Input,
    Output,
    accepts_config,
    accepts_run_manager,
)
from langchain_core.tracers.langchain import LangChainTracer

if TYPE_CHECKING:
    from langchain_core.callbacks.base import BaseCallbackManager, Callbacks
    from langchain_core.callbacks.manager import (
        AsyncCallbackManagerForChainRun,
        CallbackManagerForChainRun,
    )
else:
    # Pydantic validates through typed dicts, but
    # the callbacks need forward refs updated
    Callbacks = list | Any | None


class EmptyDict(TypedDict, total=False):
    """빈 딕셔너리 타입입니다."""


class RunnableConfig(TypedDict, total=False):
    """Runnable에 대한 설정입니다."""

    tags: list[str]
    """
    이 호출 및 모든 하위 호출(예: LLM을 호출하는 Chain)에 대한 태그입니다.
    이를 사용하여 호출을 필터링할 수 있습니다.
    """

    metadata: dict[str, Any]
    """
    이 호출 및 모든 하위 호출(예: LLM을 호출하는 Chain)에 대한 메타데이터입니다.
    키는 문자열이어야 하며, 값은 JSON 직렬화 가능해야 합니다.
    """

    callbacks: Callbacks
    """
    이 호출 및 모든 하위 호출(예: LLM을 호출하는 Chain)에 대한 콜백입니다.
    태그는 모든 콜백에 전달되며, 메타데이터는 handle*Start 콜백에 전달됩니다.
    """

    run_name: str
    """
    이 호출에 대한 추적기 실행의 이름입니다. 기본값은 클래스의 이름입니다.
    """

    max_concurrency: int | None
    """
    병렬 호출의 최대 수입니다. 제공되지 않으면 `ThreadPoolExecutor`의 기본값으로 설정됩니다.
    """

    recursion_limit: int
    """
    호출이 재귀할 수 있는 최대 횟수입니다. 제공되지 않으면 기본값은 `25`입니다.
    """

    configurable: dict[str, Any]
    """
    `configurable_fields` 또는 `configurable_alternatives`를 통해 이전에 이 `Runnable` 또는
    하위 Runnable에서 구성 가능하게 만든 속성의 런타임 값입니다.
    구성 가능하게 만든 속성에 대한 설명은 `output_schema`를 확인하세요.
    """

    run_id: uuid.UUID | None
    """
    이 호출에 대한 추적기 실행의 고유 식별자입니다. 제공되지 않으면 새 UUID가 생성됩니다.
    """


CONFIG_KEYS = [
    "tags",
    "metadata",
    "callbacks",
    "run_name",
    "max_concurrency",
    "recursion_limit",
    "configurable",
    "run_id",
]

COPIABLE_KEYS = [
    "tags",
    "metadata",
    "callbacks",
    "configurable",
]

DEFAULT_RECURSION_LIMIT = 25


var_child_runnable_config: ContextVar[RunnableConfig | None] = ContextVar(
    "child_runnable_config", default=None
)


# This is imported and used in langgraph, so don't break.
def _set_config_context(
    config: RunnableConfig,
) -> tuple[Token[RunnableConfig | None], dict[str, Any] | None]:
    """자식 Runnable 설정 + 추적 컨텍스트를 설정합니다.

    Args:
        config: 설정할 설정입니다.

    Returns:
        설정을 재설정할 토큰과 이전 추적 컨텍스트입니다.
    """
    config_token = var_child_runnable_config.set(config)
    current_context = None
    if (
        (callbacks := config.get("callbacks"))
        and (
            parent_run_id := getattr(callbacks, "parent_run_id", None)
        )  # Is callback manager
        and (
            tracer := next(
                (
                    handler
                    for handler in getattr(callbacks, "handlers", [])
                    if isinstance(handler, LangChainTracer)
                ),
                None,
            )
        )
        and (run := tracer.run_map.get(str(parent_run_id)))
    ):
        current_context = get_tracing_context()
        _set_tracing_context({"parent": run})
    return config_token, current_context


@contextmanager
def set_config_context(config: RunnableConfig) -> Generator[Context, None, None]:
    """자식 Runnable 설정 + 추적 컨텍스트를 설정합니다.

    Args:
        config: 설정할 설정입니다.

    Yields:
        설정 컨텍스트입니다.
    """
    ctx = copy_context()
    config_token, _ = ctx.run(_set_config_context, config)
    try:
        yield ctx
    finally:
        ctx.run(var_child_runnable_config.reset, config_token)
        ctx.run(
            _set_tracing_context,
            {
                "parent": None,
                "project_name": None,
                "tags": None,
                "metadata": None,
                "enabled": None,
                "client": None,
            },
        )


def ensure_config(config: RunnableConfig | None = None) -> RunnableConfig:
    """설정이 모든 키가 존재하는 딕셔너리인지 확인합니다.

    Args:
        config: 확인할 설정입니다.

    Returns:
        확인된 설정입니다.
    """
    empty = RunnableConfig(
        tags=[],
        metadata={},
        callbacks=None,
        recursion_limit=DEFAULT_RECURSION_LIMIT,
        configurable={},
    )
    if var_config := var_child_runnable_config.get():
        empty.update(
            cast(
                "RunnableConfig",
                {
                    k: v.copy() if k in COPIABLE_KEYS else v  # type: ignore[attr-defined]
                    for k, v in var_config.items()
                    if v is not None
                },
            )
        )
    if config is not None:
        empty.update(
            cast(
                "RunnableConfig",
                {
                    k: v.copy() if k in COPIABLE_KEYS else v  # type: ignore[attr-defined]
                    for k, v in config.items()
                    if v is not None and k in CONFIG_KEYS
                },
            )
        )
    if config is not None:
        for k, v in config.items():
            if k not in CONFIG_KEYS and v is not None:
                empty["configurable"][k] = v
    for key, value in empty.get("configurable", {}).items():
        if (
            not key.startswith("__")
            and isinstance(value, (str, int, float, bool))
            and key not in empty["metadata"]
            and key != "api_key"
        ):
            empty["metadata"][key] = value
    return empty


def get_config_list(
    config: RunnableConfig | Sequence[RunnableConfig] | None, length: int
) -> list[RunnableConfig]:
    """단일 설정 또는 설정 목록에서 설정 목록을 가져옵니다.

     batch() 또는 abatch()를 재정의하는 서브클래스에 유용합니다.

    Args:
        config: 설정 또는 설정 목록입니다.
        length: 목록의 길이입니다.

    Returns:
        설정 목록입니다.

    Raises:
        ValueError: 목록의 길이가 입력의 길이와 같지 않은 경우입니다.

    """
    if length < 0:
        msg = f"length must be >= 0, but got {length}"
        raise ValueError(msg)
    if isinstance(config, Sequence) and len(config) != length:
        msg = (
            f"config must be a list of the same length as inputs, "
            f"but got {len(config)} configs for {length} inputs"
        )
        raise ValueError(msg)

    if isinstance(config, Sequence):
        return list(map(ensure_config, config))
    if length > 1 and isinstance(config, dict) and config.get("run_id") is not None:
        warnings.warn(
            "Provided run_id be used only for the first element of the batch.",
            category=RuntimeWarning,
            stacklevel=3,
        )
        subsequent = cast(
            "RunnableConfig", {k: v for k, v in config.items() if k != "run_id"}
        )
        return [
            ensure_config(subsequent) if i else ensure_config(config)
            for i in range(length)
        ]
    return [ensure_config(config) for i in range(length)]


def patch_config(
    config: RunnableConfig | None,
    *,
    callbacks: BaseCallbackManager | None = None,
    recursion_limit: int | None = None,
    max_concurrency: int | None = None,
    run_name: str | None = None,
    configurable: dict[str, Any] | None = None,
) -> RunnableConfig:
    """새로운 값으로 설정을 패치합니다.

    Args:
        config: 패치할 설정입니다.
        callbacks: 설정할 콜백입니다.
        recursion_limit: 설정할 재귀 제한입니다.
        max_concurrency: 설정할 최대 동시성입니다.
        run_name: 설정할 실행 이름입니다.
        configurable: 설정할 구성 가능 항목입니다.

    Returns:
        패치된 설정입니다.
    """
    config = ensure_config(config)
    if callbacks is not None:
        # If we're replacing callbacks, we need to unset run_name
        # As that should apply only to the same run as the original callbacks
        config["callbacks"] = callbacks
        if "run_name" in config:
            del config["run_name"]
        if "run_id" in config:
            del config["run_id"]
    if recursion_limit is not None:
        config["recursion_limit"] = recursion_limit
    if max_concurrency is not None:
        config["max_concurrency"] = max_concurrency
    if run_name is not None:
        config["run_name"] = run_name
    if configurable is not None:
        config["configurable"] = {**config.get("configurable", {}), **configurable}
    return config


def merge_configs(*configs: RunnableConfig | None) -> RunnableConfig:
    """여러 설정을 하나로 병합합니다.

    Args:
        *configs: 병합할 설정들입니다.

    Returns:
        병합된 설정입니다.
    """
    base: RunnableConfig = {}
    # Even though the keys aren't literals, this is correct
    # because both dicts are the same type
    for config in (ensure_config(c) for c in configs if c is not None):
        for key in config:
            if key == "metadata":
                base["metadata"] = {
                    **base.get("metadata", {}),
                    **(config.get("metadata") or {}),
                }
            elif key == "tags":
                base["tags"] = sorted(
                    set(base.get("tags", []) + (config.get("tags") or [])),
                )
            elif key == "configurable":
                base["configurable"] = {
                    **base.get("configurable", {}),
                    **(config.get("configurable") or {}),
                }
            elif key == "callbacks":
                base_callbacks = base.get("callbacks")
                these_callbacks = config["callbacks"]
                # callbacks can be either None, list[handler] or manager
                # so merging two callbacks values has 6 cases
                if isinstance(these_callbacks, list):
                    if base_callbacks is None:
                        base["callbacks"] = these_callbacks.copy()
                    elif isinstance(base_callbacks, list):
                        base["callbacks"] = base_callbacks + these_callbacks
                    else:
                        # base_callbacks is a manager
                        mngr = base_callbacks.copy()
                        for callback in these_callbacks:
                            mngr.add_handler(callback, inherit=True)
                        base["callbacks"] = mngr
                elif these_callbacks is not None:
                    # these_callbacks is a manager
                    if base_callbacks is None:
                        base["callbacks"] = these_callbacks.copy()
                    elif isinstance(base_callbacks, list):
                        mngr = these_callbacks.copy()
                        for callback in base_callbacks:
                            mngr.add_handler(callback, inherit=True)
                        base["callbacks"] = mngr
                    else:
                        # base_callbacks is also a manager
                        base["callbacks"] = base_callbacks.merge(these_callbacks)
            elif key == "recursion_limit":
                if config["recursion_limit"] != DEFAULT_RECURSION_LIMIT:
                    base["recursion_limit"] = config["recursion_limit"]
            elif key in COPIABLE_KEYS and config[key] is not None:  # type: ignore[literal-required]
                base[key] = config[key].copy()  # type: ignore[literal-required]
            else:
                base[key] = config[key] or base.get(key)  # type: ignore[literal-required]
    return base


def call_func_with_variable_args(
    func: Callable[[Input], Output]
    | Callable[[Input, RunnableConfig], Output]
    | Callable[[Input, CallbackManagerForChainRun], Output]
    | Callable[[Input, CallbackManagerForChainRun, RunnableConfig], Output],
    input: Input,
    config: RunnableConfig,
    run_manager: CallbackManagerForChainRun | None = None,
    **kwargs: Any,
) -> Output:
    """run_manager 및/또는 config를 선택적으로 받을 수 있는 함수를 호출합니다.

    Args:
        func: 호출할 함수입니다.
        input: 함수에 전달할 입력입니다.
        config: 함수에 전달할 설정입니다.
        run_manager: 함수에 전달할 실행 관리자입니다.
        **kwargs: 함수에 전달할 키워드 인수입니다.

    Returns:
        함수의 출력입니다.
    """
    if accepts_config(func):
        if run_manager is not None:
            kwargs["config"] = patch_config(config, callbacks=run_manager.get_child())
        else:
            kwargs["config"] = config
    if run_manager is not None and accepts_run_manager(func):
        kwargs["run_manager"] = run_manager
    return func(input, **kwargs)  # type: ignore[call-arg]


def acall_func_with_variable_args(
    func: Callable[[Input], Awaitable[Output]]
    | Callable[[Input, RunnableConfig], Awaitable[Output]]
    | Callable[[Input, AsyncCallbackManagerForChainRun], Awaitable[Output]]
    | Callable[
        [Input, AsyncCallbackManagerForChainRun, RunnableConfig], Awaitable[Output]
    ],
    input: Input,
    config: RunnableConfig,
    run_manager: AsyncCallbackManagerForChainRun | None = None,
    **kwargs: Any,
) -> Awaitable[Output]:
    """run_manager 및/또는 config를 선택적으로 받을 수 있는 비동기 함수를 호출합니다.

    Args:
        func: 호출할 함수입니다.
        input: 함수에 전달할 입력입니다.
        config: 함수에 전달할 설정입니다.
        run_manager: 함수에 전달할 실행 관리자입니다.
        **kwargs: 함수에 전달할 키워드 인수입니다.

    Returns:
        함수의 출력입니다.
    """
    if accepts_config(func):
        if run_manager is not None:
            kwargs["config"] = patch_config(config, callbacks=run_manager.get_child())
        else:
            kwargs["config"] = config
    if run_manager is not None and accepts_run_manager(func):
        kwargs["run_manager"] = run_manager
    return func(input, **kwargs)  # type: ignore[call-arg]


def get_callback_manager_for_config(config: RunnableConfig) -> CallbackManager:
    """설정에 대한 콜백 관리자를 가져옵니다.

    Args:
        config: 설정입니다.

    Returns:
        콜백 관리자입니다.
    """
    return CallbackManager.configure(
        inheritable_callbacks=config.get("callbacks"),
        inheritable_tags=config.get("tags"),
        inheritable_metadata=config.get("metadata"),
    )


def get_async_callback_manager_for_config(
    config: RunnableConfig,
) -> AsyncCallbackManager:
    """설정에 대한 비동기 콜백 관리자를 가져옵니다.

    Args:
        config: 설정입니다.

    Returns:
        비동기 콜백 관리자입니다.
    """
    return AsyncCallbackManager.configure(
        inheritable_callbacks=config.get("callbacks"),
        inheritable_tags=config.get("tags"),
        inheritable_metadata=config.get("metadata"),
    )


P = ParamSpec("P")
T = TypeVar("T")


class ContextThreadPoolExecutor(ThreadPoolExecutor):
    """컨텍스트를 자식 스레드로 복사하는 ThreadPoolExecutor입니다."""

    def submit(  # type: ignore[override]
        self,
        func: Callable[P, T],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> Future[T]:
        """실행기에 함수를 제출합니다.

        Args:
            func: 제출할 함수입니다.
            *args: 함수에 전달할 위치 인수입니다.
            **kwargs: 함수에 전달할 키워드 인수입니다.

        Returns:
            함수에 대한 퓨처입니다.
        """
        return super().submit(
            cast("Callable[..., T]", partial(copy_context().run, func, *args, **kwargs))
        )

    def map(
        self,
        fn: Callable[..., T],
        *iterables: Iterable[Any],
        **kwargs: Any,
    ) -> Iterator[T]:
        """여러 이터러블에 함수를 매핑합니다.

        Args:
            fn: 매핑할 함수입니다.
            *iterables: 매핑할 이터러블입니다.
            timeout: 매핑의 타임아웃입니다.
            chunksize: 매핑의 청크 크기입니다.

        Returns:
            매핑된 함수의 이터레이터입니다.
        """
        contexts = [copy_context() for _ in range(len(iterables[0]))]  # type: ignore[arg-type]

        def _wrapped_fn(*args: Any) -> T:
            return contexts.pop().run(fn, *args)

        return super().map(
            _wrapped_fn,
            *iterables,
            **kwargs,
        )


@contextmanager
def get_executor_for_config(
    config: RunnableConfig | None,
) -> Generator[Executor, None, None]:
    """설정에 대한 실행기를 가져옵니다.

    Args:
        config: 설정입니다.

    Yields:
        실행기입니다.
    """
    config = config or {}
    with ContextThreadPoolExecutor(
        max_workers=config.get("max_concurrency")
    ) as executor:
        yield executor


async def run_in_executor(
    executor_or_config: Executor | RunnableConfig | None,
    func: Callable[P, T],
    *args: P.args,
    **kwargs: P.kwargs,
) -> T:
    """실행기에서 함수를 실행합니다.

    Args:
        executor_or_config: 실행할 실행기 또는 설정입니다.
        func: 함수입니다.
        *args: 함수에 전달할 위치 인수입니다.
        **kwargs: 함수에 전달할 키워드 인수입니다.

    Returns:
        함수의 출력입니다.
    """

    def wrapper() -> T:
        try:
            return func(*args, **kwargs)
        except StopIteration as exc:
            # StopIteration can't be set on an asyncio.Future
            # it raises a TypeError and leaves the Future pending forever
            # so we need to convert it to a RuntimeError
            raise RuntimeError from exc

    if executor_or_config is None or isinstance(executor_or_config, dict):
        # Use default executor with context copied from current context
        return await asyncio.get_running_loop().run_in_executor(
            None,
            cast("Callable[..., T]", partial(copy_context().run, wrapper)),
        )

    return await asyncio.get_running_loop().run_in_executor(executor_or_config, wrapper)
