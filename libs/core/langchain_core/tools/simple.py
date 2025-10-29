"""함수 또는 코루틴을 직접 받는 도구입니다."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from inspect import signature
from typing import (
    TYPE_CHECKING,
    Any,
)

from typing_extensions import override

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.runnables import RunnableConfig, run_in_executor
from langchain_core.tools.base import (
    ArgsSchema,
    BaseTool,
    ToolException,
    _get_runnable_config_param,
)

if TYPE_CHECKING:
    from langchain_core.messages import ToolCall


class Tool(BaseTool):
    """함수 또는 코루틴을 직접 받는 도구입니다."""

    description: str = ""
    func: Callable[..., str] | None
    """도구가 호출될 때 실행할 함수입니다."""
    coroutine: Callable[..., Awaitable[str]] | None = None
    """함수의 비동기 버전입니다."""

    # --- Runnable ---

    @override
    async def ainvoke(
        self,
        input: str | dict | ToolCall,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        if not self.coroutine:
            # If the tool does not implement async, fall back to default implementation
            return await run_in_executor(config, self.invoke, input, config, **kwargs)

        return await super().ainvoke(input, config, **kwargs)

    # --- Tool ---

    @property
    def args(self) -> dict:
        """도구의 입력 인자입니다.

        Returns:
            도구의 입력 인자.
        """
        if self.args_schema is not None:
            return super().args
        # For backwards compatibility, if the function signature is ambiguous,
        # assume it takes a single string input.
        return {"tool_input": {"type": "string"}}

    def _to_args_and_kwargs(
        self, tool_input: str | dict, tool_call_id: str | None
    ) -> tuple[tuple, dict]:
        """도구 입력을 Pydantic 모델로 변환합니다.

        Args:
            tool_input: 도구에 대한 입력입니다.
            tool_call_id: 도구 호출의 ID입니다.

        Raises:
            ToolException: 도구 입력이 유효하지 않은 경우.

        Returns:
            Pydantic 모델 인자와 키워드 인자.
        """
        args, kwargs = super()._to_args_and_kwargs(tool_input, tool_call_id)
        # For backwards compatibility. The tool must be run with a single input
        all_args = list(args) + list(kwargs.values())
        if len(all_args) != 1:
            msg = (
                f"""Too many arguments to single-input tool {self.name}.
                Consider using StructuredTool instead."""
                f" Args: {all_args}"
            )
            raise ToolException(msg)
        return tuple(all_args), {}

    def _run(
        self,
        *args: Any,
        config: RunnableConfig,
        run_manager: CallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> Any:
        """도구를 사용합니다.

        Args:
            *args: 도구에 전달할 위치 인자
            config: 실행에 대한 설정
            run_manager: 실행에 사용할 선택적 콜백 매니저
            **kwargs: 도구에 전달할 키워드 인자

        Returns:
            도구 실행 결과
        """
        if self.func:
            if run_manager and signature(self.func).parameters.get("callbacks"):
                kwargs["callbacks"] = run_manager.get_child()
            if config_param := _get_runnable_config_param(self.func):
                kwargs[config_param] = config
            return self.func(*args, **kwargs)
        msg = "Tool does not support sync invocation."
        raise NotImplementedError(msg)

    async def _arun(
        self,
        *args: Any,
        config: RunnableConfig,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> Any:
        """도구를 비동기적으로 사용합니다.

        Args:
            *args: 도구에 전달할 위치 인자
            config: 실행에 대한 설정
            run_manager: 실행에 사용할 선택적 콜백 매니저
            **kwargs: 도구에 전달할 키워드 인자

        Returns:
            도구 실행 결과
        """
        if self.coroutine:
            if run_manager and signature(self.coroutine).parameters.get("callbacks"):
                kwargs["callbacks"] = run_manager.get_child()
            if config_param := _get_runnable_config_param(self.coroutine):
                kwargs[config_param] = config
            return await self.coroutine(*args, **kwargs)

        # NOTE: this code is unreachable since _arun is only called if coroutine is not
        # None.
        return await super()._arun(
            *args, config=config, run_manager=run_manager, **kwargs
        )

    # TODO: this is for backwards compatibility, remove in future
    def __init__(
        self, name: str, func: Callable | None, description: str, **kwargs: Any
    ) -> None:
        """도구를 초기화합니다."""
        super().__init__(name=name, func=func, description=description, **kwargs)

    @classmethod
    def from_function(
        cls,
        func: Callable | None,
        name: str,  # We keep these required to support backwards compatibility
        description: str,
        return_direct: bool = False,  # noqa: FBT001,FBT002
        args_schema: ArgsSchema | None = None,
        coroutine: Callable[..., Awaitable[Any]]
        | None = None,  # This is last for compatibility, but should be after func
        **kwargs: Any,
    ) -> Tool:
        """함수로부터 도구를 초기화합니다.

        Args:
            func: 도구를 생성할 함수입니다.
            name: 도구의 이름입니다.
            description: 도구의 설명입니다.
            return_direct: 출력을 직접 반환할지 여부입니다.
            args_schema: 도구의 입력 인자 스키마입니다.
            coroutine: 함수의 비동기 버전입니다.
            **kwargs: 도구에 전달할 추가 인자입니다.

        Returns:
            도구 객체.

        Raises:
            ValueError: 함수가 제공되지 않은 경우.
        """
        if func is None and coroutine is None:
            msg = "Function and/or coroutine must be provided"
            raise ValueError(msg)
        return cls(
            name=name,
            func=func,
            coroutine=coroutine,
            description=description,
            return_direct=return_direct,
            args_schema=args_schema,
            **kwargs,
        )
