"""구조화된 도구입니다."""

from __future__ import annotations

import textwrap
from collections.abc import Awaitable, Callable
from inspect import signature
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
)

from pydantic import Field, SkipValidation
from typing_extensions import override

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.runnables import RunnableConfig, run_in_executor
from langchain_core.tools.base import (
    FILTERED_ARGS,
    ArgsSchema,
    BaseTool,
    _get_runnable_config_param,
    create_schema_from_function,
)
from langchain_core.utils.pydantic import is_basemodel_subclass

if TYPE_CHECKING:
    from langchain_core.messages import ToolCall


class StructuredTool(BaseTool):
    """여러 개의 입력에서 작동할 수 있는 도구입니다."""

    description: str = ""
    args_schema: Annotated[ArgsSchema, SkipValidation()] = Field(
        ..., description="The tool schema."
    )
    """입력 인자의 스키마입니다."""
    func: Callable[..., Any] | None = None
    """도구가 호출될 때 실행할 함수입니다."""
    coroutine: Callable[..., Awaitable[Any]] | None = None
    """함수의 비동기 버전입니다."""

    # --- Runnable ---

    # TODO: Is this needed?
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
        msg = "StructuredTool does not support sync invocation."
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

        # If self.coroutine is None, then this will delegate to the default
        # implementation which is expected to delegate to _run on a separate thread.
        return await super()._arun(
            *args, config=config, run_manager=run_manager, **kwargs
        )

    @classmethod
    def from_function(
        cls,
        func: Callable | None = None,
        coroutine: Callable[..., Awaitable[Any]] | None = None,
        name: str | None = None,
        description: str | None = None,
        return_direct: bool = False,  # noqa: FBT001,FBT002
        args_schema: ArgsSchema | None = None,
        infer_schema: bool = True,  # noqa: FBT001,FBT002
        *,
        response_format: Literal["content", "content_and_artifact"] = "content",
        parse_docstring: bool = False,
        error_on_invalid_docstring: bool = False,
        **kwargs: Any,
    ) -> StructuredTool:
        """주어진 함수로부터 도구를 생성합니다.

        함수로부터 도구를 생성하는 데 도움을 주는 클래스 메서드입니다.

        Args:
            func: 도구를 생성할 함수입니다.
            coroutine: 도구를 생성할 비동기 함수입니다.
            name: 도구의 이름입니다. 기본값은 함수 이름입니다.
            description: 도구의 설명입니다.
                기본값은 함수 docstring입니다.
            return_direct: 결과를 직접 반환할지 또는 콜백으로 반환할지 여부입니다.
            args_schema: 도구의 입력 인자 스키마입니다.
            infer_schema: 함수의 시그니처로부터 스키마를 추론할지 여부입니다.
            response_format: 도구 응답 형식입니다. `"content"`인 경우 도구의 출력이
                `ToolMessage`의 내용으로 해석됩니다. `"content_and_artifact"`인 경우
                출력은 `ToolMessage`의 `(content, artifact)`에 해당하는 두 요소 튜플이어야 합니다.
            parse_docstring: `infer_schema`와 `parse_docstring`이 모두 참인 경우
                Google 스타일 함수 docstring에서 매개변수 설명을 파싱하려고 시도합니다.
            error_on_invalid_docstring: `parse_docstring`이 제공된 경우
                유효하지 않은 Google 스타일 docstring에 대해 `ValueError`를 발생시킬지 여부를 설정합니다.
            **kwargs: 도구에 전달할 추가 인자

        Returns:
            도구 객체.

        Raises:
            ValueError: 함수가 제공되지 않은 경우.
            ValueError: 함수에 docstring이 없고 description이
                제공되지 않은 경우.
            TypeError: `args_schema`가 `BaseModel` 또는 dict가 아닌 경우.

        Examples:
            ```python
            def add(a: int, b: int) -> int:
                \"\"\"Add two numbers\"\"\"
                return a + b
            tool = StructuredTool.from_function(add)
            tool.run(1, 2) # 3

            ```
        """
        if func is not None:
            source_function = func
        elif coroutine is not None:
            source_function = coroutine
        else:
            msg = "Function and/or coroutine must be provided"
            raise ValueError(msg)
        name = name or source_function.__name__
        if args_schema is None and infer_schema:
            # schema name is appended within function
            args_schema = create_schema_from_function(
                name,
                source_function,
                parse_docstring=parse_docstring,
                error_on_invalid_docstring=error_on_invalid_docstring,
                filter_args=_filter_schema_args(source_function),
            )
        description_ = description
        if description is None and not parse_docstring:
            description_ = source_function.__doc__ or None
        if description_ is None and args_schema:
            if isinstance(args_schema, type) and is_basemodel_subclass(args_schema):
                description_ = args_schema.__doc__
                if (
                    description_
                    and "A base class for creating Pydantic models" in description_
                ):
                    description_ = ""
                elif not description_:
                    description_ = None
            elif isinstance(args_schema, dict):
                description_ = args_schema.get("description")
            else:
                msg = (
                    "Invalid args_schema: expected BaseModel or dict, "
                    f"got {args_schema}"
                )
                raise TypeError(msg)
        if description_ is None:
            msg = "Function must have a docstring if description not provided."
            raise ValueError(msg)
        if description is None:
            # Only apply if using the function's docstring
            description_ = textwrap.dedent(description_).strip()

        # Description example:
        # search_api(query: str) - Searches the API for the query.
        description_ = f"{description_.strip()}"
        return cls(
            name=name,
            func=func,
            coroutine=coroutine,
            args_schema=args_schema,
            description=description_,
            return_direct=return_direct,
            response_format=response_format,
            **kwargs,
        )


def _filter_schema_args(func: Callable) -> list[str]:
    filter_args = list(FILTERED_ARGS)
    if config_param := _get_runnable_config_param(func):
        filter_args.append(config_param)
    # filter_args.extend(_get_non_model_params(type_hints))
    return filter_args
