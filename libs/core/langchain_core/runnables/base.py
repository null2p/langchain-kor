"""`Runnable`을 위한 기본 클래스 및 유틸리티."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import functools
import inspect
import threading
from abc import ABC, abstractmethod
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterator,
    Mapping,
    Sequence,
)
from concurrent.futures import FIRST_COMPLETED, wait
from functools import wraps
from itertools import tee
from operator import itemgetter
from types import GenericAlias
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Protocol,
    TypeVar,
    cast,
    get_args,
    get_type_hints,
    overload,
)

from pydantic import BaseModel, ConfigDict, Field, RootModel
from typing_extensions import override

from langchain_core._api import beta_decorator
from langchain_core.callbacks.manager import AsyncCallbackManager, CallbackManager
from langchain_core.load.serializable import (
    Serializable,
    SerializedConstructor,
    SerializedNotImplemented,
)
from langchain_core.runnables.config import (
    RunnableConfig,
    acall_func_with_variable_args,
    call_func_with_variable_args,
    ensure_config,
    get_async_callback_manager_for_config,
    get_callback_manager_for_config,
    get_config_list,
    get_executor_for_config,
    merge_configs,
    patch_config,
    run_in_executor,
    set_config_context,
)
from langchain_core.runnables.utils import (
    AddableDict,
    AnyConfigurableField,
    ConfigurableField,
    ConfigurableFieldSpec,
    Input,
    Output,
    accepts_config,
    accepts_run_manager,
    coro_with_context,
    gated_coro,
    gather_with_concurrency,
    get_function_first_arg_dict_keys,
    get_function_nonlocals,
    get_lambda_source,
    get_unique_config_specs,
    indent_lines_after_first,
    is_async_callable,
    is_async_generator,
)
from langchain_core.tracers._streaming import _StreamingCallbackHandler
from langchain_core.tracers.event_stream import (
    _astream_events_implementation_v1,
    _astream_events_implementation_v2,
)
from langchain_core.tracers.log_stream import (
    LogStreamCallbackHandler,
    _astream_log_implementation,
)
from langchain_core.tracers.root_listeners import (
    AsyncRootListenersTracer,
    RootListenersTracer,
)
from langchain_core.utils.aiter import aclosing, atee, py_anext
from langchain_core.utils.iter import safetee
from langchain_core.utils.pydantic import create_model_v2

if TYPE_CHECKING:
    from langchain_core.callbacks.manager import (
        AsyncCallbackManagerForChainRun,
        CallbackManagerForChainRun,
    )
    from langchain_core.prompts.base import BasePromptTemplate
    from langchain_core.runnables.fallbacks import (
        RunnableWithFallbacks as RunnableWithFallbacksT,
    )
    from langchain_core.runnables.graph import Graph
    from langchain_core.runnables.retry import ExponentialJitterParams
    from langchain_core.runnables.schema import StreamEvent
    from langchain_core.tools import BaseTool
    from langchain_core.tracers.log_stream import RunLog, RunLogPatch
    from langchain_core.tracers.root_listeners import AsyncListener
    from langchain_core.tracers.schemas import Run


Other = TypeVar("Other")


class Runnable(ABC, Generic[Input, Output]):
    """호출, 배치, 스트리밍, 변환 및 조합이 가능한 작업 단위입니다.

    주요 메서드
    ===========

    - **`invoke`/`ainvoke`**: 단일 입력을 출력으로 변환합니다.
    - **`batch`/`abatch`**: 여러 입력을 효율적으로 출력으로 변환합니다.
    - **`stream`/`astream`**: 단일 입력에서 생성되는 출력을 스트리밍합니다.
    - **`astream_log`**: 입력에서 출력과 선택된 중간 결과를 스트리밍합니다.

    내장 최적화:

    - **Batch**: 기본적으로 배치는 스레드 풀 실행자를 사용하여 invoke()를 병렬로 실행합니다.
        배치 최적화를 위해 오버라이드할 수 있습니다.

    - **Async**: `'a'` 접두사가 있는 메서드는 비동기입니다. 기본적으로 asyncio의 스레드 풀을
        사용하여 동기 메서드를 실행합니다.
        네이티브 비동기를 위해 오버라이드할 수 있습니다.

    모든 메서드는 선택적 config 인수를 받으며, 이를 통해 실행 구성, 추적 및 디버깅을 위한
    태그 및 메타데이터 추가 등이 가능합니다.

    Runnable은 `input_schema` 속성, `output_schema` 속성 및 `config_schema` 메서드를
    통해 입력, 출력 및 구성에 대한 스키마 정보를 노출합니다.

    LCEL 및 조합
    ====================

    LangChain Expression Language(LCEL)는 `Runnable` 객체를 체인으로 조합하는 선언적
    방법입니다.
    이 방식으로 구성된 모든 체인은 자동으로 동기, 비동기, 배치 및 스트리밍을 지원합니다.

    주요 조합 기본 요소는 `RunnableSequence`와 `RunnableParallel`입니다.

    **`RunnableSequence`**는 일련의 runnable을 순차적으로 호출하며, 한 Runnable의 출력이
    다음 Runnable의 입력이 됩니다. `|` 연산자를 사용하거나 runnable 리스트를
    `RunnableSequence`에 전달하여 구성합니다.

    **`RunnableParallel`**은 runnable을 동시에 호출하며, 각각에 동일한 입력을 제공합니다.
    시퀀스 내의 dict 리터럴을 사용하거나 dict를 `RunnableParallel`에 전달하여 구성합니다.


    예를 들어,

    ```python
    from langchain_core.runnables import RunnableLambda

    # `|` 연산자를 사용하여 구성된 RunnableSequence
    sequence = RunnableLambda(lambda x: x + 1) | RunnableLambda(lambda x: x * 2)
    sequence.invoke(1)  # 4
    sequence.batch([1, 2, 3])  # [4, 6, 8]


    # dict 리터럴을 사용하여 구성된 RunnableParallel을 포함하는 시퀀스
    sequence = RunnableLambda(lambda x: x + 1) | {
        "mul_2": RunnableLambda(lambda x: x * 2),
        "mul_5": RunnableLambda(lambda x: x * 5),
    }
    sequence.invoke(1)  # {'mul_2': 4, 'mul_5': 10}
    ```

    표준 메서드
    ================

    모든 `Runnable`은 동작을 수정하는 데 사용할 수 있는 추가 메서드를 노출합니다
    (예: 재시도 정책 추가, 라이프사이클 리스너 추가, 구성 가능하게 만들기 등).

    이러한 메서드는 다른 `Runnable`을 조합하여 구성된 `Runnable` 체인을 포함한 모든
    `Runnable`에서 작동합니다.
    자세한 내용은 개별 메서드를 참조하세요.

    예를 들어,

    ```python
    from langchain_core.runnables import RunnableLambda

    import random

    def add_one(x: int) -> int:
        return x + 1


    def buggy_double(y: int) -> int:
        \"\"\"70%의 확률로 실패하는 버그가 있는 코드\"\"\"
        if random.random() > 0.3:
            print('이 코드가 실패했으며, 재시도될 것입니다!')  # noqa: T201
            raise ValueError('버그가 있는 코드가 트리거됨')
        return y * 2

    sequence = (
        RunnableLambda(add_one) |
        RunnableLambda(buggy_double).with_retry( # 실패 시 재시도
            stop_after_attempt=10,
            wait_exponential_jitter=False
        )
    )

    print(sequence.input_schema.model_json_schema()) # 추론된 입력 스키마 표시
    print(sequence.output_schema.model_json_schema()) # 추론된 출력 스키마 표시
    print(sequence.invoke(2)) # 시퀀스 호출 (위의 재시도에 주목!)
    ```

    디버깅 및 추적
    =====================

    체인이 길어지면 중간 결과를 확인하여 체인을 디버깅하고 추적하는 것이 유용할 수 있습니다.

    모든 체인에 대한 디버그 출력을 활성화하려면 전역 디버그 플래그를 True로 설정할 수 있습니다:

        ```python
        from langchain_core.globals import set_debug

        set_debug(True)
        ```

    또는 기존 또는 사용자 정의 콜백을 특정 체인에 전달할 수 있습니다:

        ```python
        from langchain_core.tracers import ConsoleCallbackHandler

        chain.invoke(..., config={"callbacks": [ConsoleCallbackHandler()]})
        ```

    UI 등 더 많은 기능은 [LangSmith](https://docs.smith.langchain.com/)를 확인하세요.

    """

    name: str | None
    """`Runnable`의 이름입니다. 디버깅 및 추적에 사용됩니다."""

    def get_name(self, suffix: str | None = None, *, name: str | None = None) -> str:
        """`Runnable`의 이름을 가져옵니다.

        Args:
            suffix: 이름에 추가할 선택적 접미사입니다.
            name: `Runnable`의 이름 대신 사용할 선택적 이름입니다.

        Returns:
            `Runnable`의 이름입니다.
        """
        if name:
            name_ = name
        elif hasattr(self, "name") and self.name:
            name_ = self.name
        else:
            # runnable 서브클래스가 pydantic 모델이기도 한 경우를 처리합니다.
            cls = self.__class__
            # pydantic 서브클래스인 경우, 제네릭인지 확인하고
            # 그렇다면 원래 이름을 복원합니다.
            if (
                hasattr(
                    cls,
                    "__pydantic_generic_metadata__",
                )
                and "origin" in cls.__pydantic_generic_metadata__
                and cls.__pydantic_generic_metadata__["origin"] is not None
            ):
                name_ = cls.__pydantic_generic_metadata__["origin"].__name__
            else:
                name_ = cls.__name__

        if suffix:
            if name_[0].isupper():
                return name_ + suffix.title()
            return name_ + "_" + suffix.lower()
        return name_

    @property
    def InputType(self) -> type[Input]:  # noqa: N802
        """입력 타입입니다.

        이 `Runnable`이 받는 입력의 타입을 타입 어노테이션으로 지정합니다.

        Raises:
            TypeError: 입력 타입을 추론할 수 없는 경우 발생합니다.
        """
        # 먼저 모든 부모 클래스를 순회하여 그 중 하나가 Pydantic 모델인 경우
        # __pydantic_generic_metadata__ 속성을 통해 해당 모델에서
        # 제네릭 매개변수화를 가져옵니다.
        for base in self.__class__.mro():
            if hasattr(base, "__pydantic_generic_metadata__"):
                metadata = base.__pydantic_generic_metadata__
                if "args" in metadata and len(metadata["args"]) == 2:
                    return metadata["args"][0]

        # 부모 클래스에서 Pydantic 모델을 찾지 못한 경우
        # __orig_bases__를 순회합니다. 이는 pydantic 모델이 아닌
        # Runnable에 해당합니다.
        for cls in self.__class__.__orig_bases__:  # type: ignore[attr-defined]
            type_args = get_args(cls)
            if type_args and len(type_args) == 2:
                return type_args[0]

        msg = (
            f"Runnable {self.get_name()} doesn't have an inferable InputType. "
            "Override the InputType property to specify the input type."
        )
        raise TypeError(msg)

    @property
    def OutputType(self) -> type[Output]:  # noqa: N802
        """출력 타입입니다.

        이 `Runnable`이 생성하는 출력의 타입을 타입 어노테이션으로 지정합니다.

        Raises:
            TypeError: 출력 타입을 추론할 수 없는 경우 발생합니다.
        """
        # 먼저 베이스를 순회합니다 - 이는 모든 pydantic 모델을
        # 제네릭화하는 데 도움이 됩니다.
        for base in self.__class__.mro():
            if hasattr(base, "__pydantic_generic_metadata__"):
                metadata = base.__pydantic_generic_metadata__
                if "args" in metadata and len(metadata["args"]) == 2:
                    return metadata["args"][1]

        for cls in self.__class__.__orig_bases__:  # type: ignore[attr-defined]
            type_args = get_args(cls)
            if type_args and len(type_args) == 2:
                return type_args[1]

        msg = (
            f"Runnable {self.get_name()} doesn't have an inferable OutputType. "
            "Override the OutputType property to specify the output type."
        )
        raise TypeError(msg)

    @property
    def input_schema(self) -> type[BaseModel]:
        """이 `Runnable`이 받는 입력의 타입을 Pydantic 모델로 지정합니다."""
        return self.get_input_schema()

    def get_input_schema(
        self,
        config: RunnableConfig | None = None,  # noqa: ARG002
    ) -> type[BaseModel]:
        """`Runnable`에 대한 입력을 검증하는 데 사용할 수 있는 Pydantic 모델을 가져옵니다.

        `configurable_fields` 및 `configurable_alternatives` 메서드를 활용하는
        `Runnable` 객체는 호출되는 구성에 따라 동적 입력 스키마를 갖습니다.

        이 메서드를 사용하면 특정 구성에 대한 입력 스키마를 가져올 수 있습니다.

        Args:
            config: 스키마 생성 시 사용할 구성입니다.

        Returns:
            입력을 검증하는 데 사용할 수 있는 Pydantic 모델입니다.
        """
        root_type = self.InputType

        if (
            inspect.isclass(root_type)
            and not isinstance(root_type, GenericAlias)
            and issubclass(root_type, BaseModel)
        ):
            return root_type

        return create_model_v2(
            self.get_name("Input"),
            root=root_type,
            # create model이 Pydantic 모델을 생성하기 위해
            # 적절한 타입 어노테이션에 접근해야 합니다.
            # 모델을 생성할 때 모델이 생성되는 네임스페이스에 대한
            # 정보를 전달하므로 타입 어노테이션도 올바르게
            # 해결될 수 있습니다.
            # self.__class__.__module__은 Runnable이 다른 모듈에서
            # 서브클래스화되는 경우를 처리합니다.
            module_name=self.__class__.__module__,
        )

    def get_input_jsonschema(
        self, config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        """`Runnable`에 대한 입력을 나타내는 JSON 스키마를 가져옵니다.

        Args:
            config: 스키마 생성 시 사용할 구성입니다.

        Returns:
            `Runnable`에 대한 입력을 나타내는 JSON 스키마입니다.

        Example:
            ```python
            from langchain_core.runnables import RunnableLambda


            def add_one(x: int) -> int:
                return x + 1


            runnable = RunnableLambda(add_one)

            print(runnable.get_input_jsonschema())
            ```

        !!! version-added "Added in version 0.3.0"

        """
        return self.get_input_schema(config).model_json_schema()

    @property
    def output_schema(self) -> type[BaseModel]:
        """출력 스키마입니다.

        이 `Runnable`이 생성하는 출력의 타입을 Pydantic 모델로 지정합니다.
        """
        return self.get_output_schema()

    def get_output_schema(
        self,
        config: RunnableConfig | None = None,  # noqa: ARG002
    ) -> type[BaseModel]:
        """`Runnable`에 대한 출력을 검증하는 데 사용할 수 있는 Pydantic 모델을 가져옵니다.

        `configurable_fields` 및 `configurable_alternatives` 메서드를 활용하는
        `Runnable` 객체는 호출되는 구성에 따라 동적 출력 스키마를 갖습니다.

        이 메서드를 사용하면 특정 구성에 대한 출력 스키마를 가져올 수 있습니다.

        Args:
            config: 스키마 생성 시 사용할 구성입니다.

        Returns:
            출력을 검증하는 데 사용할 수 있는 Pydantic 모델입니다.
        """
        root_type = self.OutputType

        if (
            inspect.isclass(root_type)
            and not isinstance(root_type, GenericAlias)
            and issubclass(root_type, BaseModel)
        ):
            return root_type

        return create_model_v2(
            self.get_name("Output"),
            root=root_type,
            # create model이 Pydantic 모델을 생성하기 위해
            # 적절한 타입 어노테이션에 접근해야 합니다.
            # 모델을 생성할 때 모델이 생성되는 네임스페이스에 대한
            # 정보를 전달하므로 타입 어노테이션도 올바르게
            # 해결될 수 있습니다.
            # self.__class__.__module__은 Runnable이 다른 모듈에서
            # 서브클래스화되는 경우를 처리합니다.
            module_name=self.__class__.__module__,
        )

    def get_output_jsonschema(
        self, config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        """`Runnable`의 출력을 나타내는 JSON 스키마를 가져옵니다.

        Args:
            config: 스키마 생성 시 사용할 구성입니다.

        Returns:
            `Runnable`의 출력을 나타내는 JSON 스키마입니다.

        Example:
            ```python
            from langchain_core.runnables import RunnableLambda


            def add_one(x: int) -> int:
                return x + 1


            runnable = RunnableLambda(add_one)

            print(runnable.get_output_jsonschema())
            ```

        !!! version-added "Added in version 0.3.0"

        """
        return self.get_output_schema(config).model_json_schema()

    @property
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        """이 `Runnable`에 대한 구성 가능한 필드 목록입니다."""
        return []

    def config_schema(self, *, include: Sequence[str] | None = None) -> type[BaseModel]:
        """이 `Runnable`이 받는 구성의 타입을 Pydantic 모델로 지정합니다.

        필드를 구성 가능하게 표시하려면 `configurable_fields` 및
        `configurable_alternatives` 메서드를 참조하세요.

        Args:
            include: 구성 스키마에 포함할 필드 목록입니다.

        Returns:
            구성을 검증하는 데 사용할 수 있는 Pydantic 모델입니다.

        """
        include = include or []
        config_specs = self.config_specs
        configurable = (
            create_model_v2(
                "Configurable",
                field_definitions={
                    spec.id: (
                        spec.annotation,
                        Field(
                            spec.default, title=spec.name, description=spec.description
                        ),
                    )
                    for spec in config_specs
                },
            )
            if config_specs
            else None
        )

        # NotRequired를 구현하려면 대신 typed dict를 생성해야 하는 경우가 많습니다!
        all_fields = {
            **({"configurable": (configurable, None)} if configurable else {}),
            **{
                field_name: (field_type, None)
                for field_name, field_type in get_type_hints(RunnableConfig).items()
                if field_name in [i for i in include if i != "configurable"]
            },
        }
        return create_model_v2(self.get_name("Config"), field_definitions=all_fields)

    def get_config_jsonschema(
        self, *, include: Sequence[str] | None = None
    ) -> dict[str, Any]:
        """`Runnable`의 구성을 나타내는 JSON 스키마를 가져옵니다.

        Args:
            include: 구성 스키마에 포함할 필드 목록입니다.

        Returns:
            `Runnable`의 구성을 나타내는 JSON 스키마입니다.

        !!! version-added "Added in version 0.3.0"

        """
        return self.config_schema(include=include).model_json_schema()

    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        """이 `Runnable`의 그래프 표현을 반환합니다."""
        # 순환 임포트를 방지하기 위해 로컬에서 임포트합니다
        from langchain_core.runnables.graph import Graph  # noqa: PLC0415

        graph = Graph()
        try:
            input_node = graph.add_node(self.get_input_schema(config))
        except TypeError:
            input_node = graph.add_node(create_model_v2(self.get_name("Input")))
        runnable_node = graph.add_node(
            self, metadata=config.get("metadata") if config else None
        )
        try:
            output_node = graph.add_node(self.get_output_schema(config))
        except TypeError:
            output_node = graph.add_node(create_model_v2(self.get_name("Output")))
        graph.add_edge(input_node, runnable_node)
        graph.add_edge(runnable_node, output_node)
        return graph

    def get_prompts(
        self, config: RunnableConfig | None = None
    ) -> list[BasePromptTemplate]:
        """이 `Runnable`에서 사용하는 프롬프트 목록을 반환합니다."""
        # 순환 임포트를 방지하기 위해 로컬에서 임포트합니다
        from langchain_core.prompts.base import BasePromptTemplate  # noqa: PLC0415

        return [
            node.data
            for node in self.get_graph(config=config).nodes.values()
            if isinstance(node.data, BasePromptTemplate)
        ]

    def __or__(
        self,
        other: Runnable[Any, Other]
        | Callable[[Iterator[Any]], Iterator[Other]]
        | Callable[[AsyncIterator[Any]], AsyncIterator[Other]]
        | Callable[[Any], Other]
        | Mapping[str, Runnable[Any, Other] | Callable[[Any], Other] | Any],
    ) -> RunnableSerializable[Input, Other]:
        """Runnable "or" 연산자입니다.

        이 `Runnable`을 다른 객체와 조합하여
        `RunnableSequence`를 생성합니다.

        Args:
            other: 다른 `Runnable` 또는 `Runnable`과 유사한 객체입니다.

        Returns:
            새로운 `Runnable`입니다.
        """
        return RunnableSequence(self, coerce_to_runnable(other))

    def __ror__(
        self,
        other: Runnable[Other, Any]
        | Callable[[Iterator[Other]], Iterator[Any]]
        | Callable[[AsyncIterator[Other]], AsyncIterator[Any]]
        | Callable[[Other], Any]
        | Mapping[str, Runnable[Other, Any] | Callable[[Other], Any] | Any],
    ) -> RunnableSerializable[Other, Output]:
        """Runnable "reverse-or" 연산자입니다.

        이 `Runnable`을 다른 객체와 조합하여
        `RunnableSequence`를 생성합니다.

        Args:
            other: 다른 `Runnable` 또는 `Runnable`과 유사한 객체입니다.

        Returns:
            새로운 `Runnable`입니다.
        """
        return RunnableSequence(coerce_to_runnable(other), self)

    def pipe(
        self,
        *others: Runnable[Any, Other] | Callable[[Any], Other],
        name: str | None = None,
    ) -> RunnableSerializable[Input, Other]:
        """`Runnable` 객체를 파이프합니다.

        이 `Runnable`을 `Runnable`과 유사한 객체들과 조합하여
        `RunnableSequence`를 만듭니다.

        `RunnableSequence(self, *others)` 또는 `self | others[0] | ...`와 동일합니다.

        Example:
            ```python
            from langchain_core.runnables import RunnableLambda


            def add_one(x: int) -> int:
                return x + 1


            def mul_two(x: int) -> int:
                return x * 2


            runnable_1 = RunnableLambda(add_one)
            runnable_2 = RunnableLambda(mul_two)
            sequence = runnable_1.pipe(runnable_2)
            # 또는 동등하게:
            # sequence = runnable_1 | runnable_2
            # sequence = RunnableSequence(first=runnable_1, last=runnable_2)
            sequence.invoke(1)
            await sequence.ainvoke(1)
            # -> 4

            sequence.batch([1, 2, 3])
            await sequence.abatch([1, 2, 3])
            # -> [4, 6, 8]
            ```

        Args:
            *others: 조합할 다른 `Runnable` 또는 `Runnable`과 유사한 객체들입니다.
            name: 결과 `RunnableSequence`의 선택적 이름입니다.

        Returns:
            새로운 `Runnable`입니다.
        """
        return RunnableSequence(self, *others, name=name)

    def pick(self, keys: str | list[str]) -> RunnableSerializable[Any, Any]:
        """이 `Runnable`의 출력 `dict`에서 키를 선택합니다.

        단일 키 선택:

        ```python
        import json

        from langchain_core.runnables import RunnableLambda, RunnableMap

        as_str = RunnableLambda(str)
        as_json = RunnableLambda(json.loads)
        chain = RunnableMap(str=as_str, json=as_json)

        chain.invoke("[1, 2, 3]")
        # -> {"str": "[1, 2, 3]", "json": [1, 2, 3]}

        json_only_chain = chain.pick("json")
        json_only_chain.invoke("[1, 2, 3]")
        # -> [1, 2, 3]
        ```

        키 리스트 선택:

        ```python
        from typing import Any

        import json

        from langchain_core.runnables import RunnableLambda, RunnableMap

        as_str = RunnableLambda(str)
        as_json = RunnableLambda(json.loads)


        def as_bytes(x: Any) -> bytes:
            return bytes(x, "utf-8")


        chain = RunnableMap(str=as_str, json=as_json, bytes=RunnableLambda(as_bytes))

        chain.invoke("[1, 2, 3]")
        # -> {"str": "[1, 2, 3]", "json": [1, 2, 3], "bytes": b"[1, 2, 3]"}

        json_and_bytes_chain = chain.pick(["json", "bytes"])
        json_and_bytes_chain.invoke("[1, 2, 3]")
        # -> {"json": [1, 2, 3], "bytes": b"[1, 2, 3]"}
        ```

        Args:
            keys: 출력 dict에서 선택할 키 또는 키 리스트입니다.

        Returns:
            새로운 `Runnable`입니다.

        """
        # 순환 임포트를 방지하기 위해 로컬에서 임포트합니다
        from langchain_core.runnables.passthrough import RunnablePick  # noqa: PLC0415

        return self | RunnablePick(keys)

    def assign(
        self,
        **kwargs: Runnable[dict[str, Any], Any]
        | Callable[[dict[str, Any]], Any]
        | Mapping[str, Runnable[dict[str, Any], Any] | Callable[[dict[str, Any]], Any]],
    ) -> RunnableSerializable[Any, Any]:
        """이 `Runnable`의 `dict` 출력에 새 필드를 할당합니다.

        ```python
        from langchain_community.llms.fake import FakeStreamingListLLM
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import SystemMessagePromptTemplate
        from langchain_core.runnables import Runnable
        from operator import itemgetter

        prompt = (
            SystemMessagePromptTemplate.from_template("You are a nice assistant.")
            + "{question}"
        )
        model = FakeStreamingListLLM(responses=["foo-lish"])

        chain: Runnable = prompt | model | {"str": StrOutputParser()}

        chain_with_assign = chain.assign(hello=itemgetter("str") | model)

        print(chain_with_assign.input_schema.model_json_schema())
        # {'title': 'PromptInput', 'type': 'object', 'properties':
        {'question': {'title': 'Question', 'type': 'string'}}}
        print(chain_with_assign.output_schema.model_json_schema())
        # {'title': 'RunnableSequenceOutput', 'type': 'object', 'properties':
        {'str': {'title': 'Str',
        'type': 'string'}, 'hello': {'title': 'Hello', 'type': 'string'}}}
        ```

        Args:
            **kwargs: 이 `Runnable`의 전체 출력 dict로 호출될 `Runnable` 또는
                `Runnable`과 유사한 객체에 대한 키 매핑입니다.

        Returns:
            새로운 `Runnable`입니다.

        """
        # 순환 임포트를 방지하기 위해 로컬에서 임포트합니다
        from langchain_core.runnables.passthrough import RunnableAssign  # noqa: PLC0415

        return self | RunnableAssign(RunnableParallel[dict[str, Any]](kwargs))

    """ --- Public API --- """

    @abstractmethod
    def invoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Output:
        """단일 입력을 출력으로 변환합니다.

        Args:
            input: `Runnable`에 대한 입력입니다.
            config: `Runnable`을 호출할 때 사용할 구성입니다.
                구성은 추적 목적의 `'tags'`, `'metadata'`, 병렬로 수행할 작업의 양을
                제어하는 `'max_concurrency'` 및 기타 키와 같은 표준 키를 지원합니다.
                자세한 내용은 `RunnableConfig`를 참조하세요.

        Returns:
            `Runnable`의 출력입니다.
        """

    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Output:
        """단일 입력을 출력으로 변환합니다.

        Args:
            input: `Runnable`에 대한 입력입니다.
            config: `Runnable`을 호출할 때 사용할 구성입니다.
                구성은 추적 목적의 `'tags'`, `'metadata'`, 병렬로 수행할 작업의 양을
                제어하는 `'max_concurrency'` 및 기타 키와 같은 표준 키를 지원합니다.
                자세한 내용은 `RunnableConfig`를 참조하세요.

        Returns:
            `Runnable`의 출력입니다.
        """
        return await run_in_executor(config, self.invoke, input, config, **kwargs)

    def batch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        """기본 구현은 스레드 풀 실행자를 사용하여 invoke를 병렬로 실행합니다.

        배치의 기본 구현은 IO 바운드 runnable에 잘 작동합니다.

        하위 클래스는 더 효율적으로 배치를 처리할 수 있는 경우 이 메서드를 오버라이드해야 합니다.
        예를 들어, 기본 `Runnable`이 배치 모드를 지원하는 API를 사용하는 경우입니다.

        Args:
            inputs: `Runnable`에 대한 입력 리스트입니다.
            config: `Runnable`을 호출할 때 사용할 구성입니다. 구성은
                추적 목적의 `'tags'`, `'metadata'`, 병렬로 수행할 작업의 양을
                제어하는 `'max_concurrency'` 및 기타 키와 같은 표준 키를 지원합니다.
                자세한 내용은 `RunnableConfig`를 참조하세요.
            return_exceptions: 예외를 발생시키는 대신 반환할지 여부입니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.

        Returns:
            `Runnable`의 출력 리스트입니다.
        """
        if not inputs:
            return []

        configs = get_config_list(config, len(inputs))

        def invoke(input_: Input, config: RunnableConfig) -> Output | Exception:
            if return_exceptions:
                try:
                    return self.invoke(input_, config, **kwargs)
                except Exception as e:
                    return e
            else:
                return self.invoke(input_, config, **kwargs)

        # 입력이 하나뿐인 경우 executor를 사용하지 않습니다
        if len(inputs) == 1:
            return cast("list[Output]", [invoke(inputs[0], configs[0])])

        with get_executor_for_config(configs[0]) as executor:
            return cast("list[Output]", list(executor.map(invoke, inputs, configs)))

    @overload
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[False] = False,
        **kwargs: Any,
    ) -> Iterator[tuple[int, Output]]: ...

    @overload
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[True],
        **kwargs: Any,
    ) -> Iterator[tuple[int, Output | Exception]]: ...

    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> Iterator[tuple[int, Output | Exception]]:
        """입력 리스트에 대해 병렬로 `invoke`를 실행합니다.

        완료되는 대로 결과를 생성합니다.

        Args:
            inputs: `Runnable`에 대한 입력 리스트입니다.
            config: `Runnable`을 호출할 때 사용할 구성입니다.
                구성은 추적 목적의 `'tags'`, `'metadata'`, 병렬로 수행할 작업의 양을
                제어하는 `'max_concurrency'` 및 기타 키와 같은 표준 키를 지원합니다.
                자세한 내용은 `RunnableConfig`를 참조하세요.
            return_exceptions: 예외를 발생시키는 대신 반환할지 여부입니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.

        Yields:
            입력의 인덱스와 `Runnable`의 출력으로 구성된 튜플입니다.

        """
        if not inputs:
            return

        configs = get_config_list(config, len(inputs))

        def invoke(
            i: int, input_: Input, config: RunnableConfig
        ) -> tuple[int, Output | Exception]:
            if return_exceptions:
                try:
                    out: Output | Exception = self.invoke(input_, config, **kwargs)
                except Exception as e:
                    out = e
            else:
                out = self.invoke(input_, config, **kwargs)

            return (i, out)

        if len(inputs) == 1:
            yield invoke(0, inputs[0], configs[0])
            return

        with get_executor_for_config(configs[0]) as executor:
            futures = {
                executor.submit(invoke, i, input_, config)
                for i, (input_, config) in enumerate(zip(inputs, configs, strict=False))
            }

            try:
                while futures:
                    done, futures = wait(futures, return_when=FIRST_COMPLETED)
                    while done:
                        yield done.pop().result()
            finally:
                for future in futures:
                    future.cancel()

    async def abatch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        """기본 구현은 `asyncio.gather`를 사용하여 `ainvoke`를 병렬로 실행합니다.

        기본 배치 구현은 IO 바운드 runnable에 잘 작동합니다.

        하위 클래스는 더 효율적으로 배치를 처리할 수 있는 경우 이 메서드를 오버라이드해야 합니다.
        예를 들어, 기본 `Runnable`이 배치 모드를 지원하는 API를 사용하는 경우입니다.

        Args:
            inputs: `Runnable`에 대한 입력 리스트입니다.
            config: `Runnable`을 호출할 때 사용할 구성입니다.
                구성은 추적 목적의 `'tags'`, `'metadata'`, 병렬로 수행할 작업의 양을
                제어하는 `'max_concurrency'` 및 기타 키와 같은 표준 키를 지원합니다.
                자세한 내용은 `RunnableConfig`를 참조하세요.
            return_exceptions: 예외를 발생시키는 대신 반환할지 여부입니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.

        Returns:
            `Runnable`의 출력 리스트입니다.

        """
        if not inputs:
            return []

        configs = get_config_list(config, len(inputs))

        async def ainvoke(value: Input, config: RunnableConfig) -> Output | Exception:
            if return_exceptions:
                try:
                    return await self.ainvoke(value, config, **kwargs)
                except Exception as e:
                    return e
            else:
                return await self.ainvoke(value, config, **kwargs)

        coros = map(ainvoke, inputs, configs)
        return await gather_with_concurrency(configs[0].get("max_concurrency"), *coros)

    @overload
    def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[False] = False,
        **kwargs: Any | None,
    ) -> AsyncIterator[tuple[int, Output]]: ...

    @overload
    def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[True],
        **kwargs: Any | None,
    ) -> AsyncIterator[tuple[int, Output | Exception]]: ...

    async def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> AsyncIterator[tuple[int, Output | Exception]]:
        """입력 리스트에 대해 병렬로 `ainvoke`를 실행합니다.

        완료되는 대로 결과를 생성합니다.

        Args:
            inputs: `Runnable`에 대한 입력 리스트입니다.
            config: `Runnable`을 호출할 때 사용할 구성입니다.
                구성은 추적 목적의 `'tags'`, `'metadata'`, 병렬로 수행할 작업의 양을
                제어하는 `'max_concurrency'` 및 기타 키와 같은 표준 키를 지원합니다.
                자세한 내용은 `RunnableConfig`를 참조하세요.
            return_exceptions: 예외를 발생시키는 대신 반환할지 여부입니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.

        Yields:
            입력의 인덱스와 `Runnable`의 출력으로 구성된 튜플입니다.

        """
        if not inputs:
            return

        configs = get_config_list(config, len(inputs))
        # 첫 번째 config에서 max_concurrency를 가져오며, 기본값은 None(무제한)입니다
        max_concurrency = configs[0].get("max_concurrency") if configs else None
        semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency else None

        async def ainvoke_task(
            i: int, input_: Input, config: RunnableConfig
        ) -> tuple[int, Output | Exception]:
            if return_exceptions:
                try:
                    out: Output | Exception = await self.ainvoke(
                        input_, config, **kwargs
                    )
                except Exception as e:
                    out = e
            else:
                out = await self.ainvoke(input_, config, **kwargs)
            return (i, out)

        coros = [
            gated_coro(semaphore, ainvoke_task(i, input_, config))
            if semaphore
            else ainvoke_task(i, input_, config)
            for i, (input_, config) in enumerate(zip(inputs, configs, strict=False))
        ]

        for coro in asyncio.as_completed(coros):
            yield await coro

    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        """`stream`의 기본 구현으로, `invoke`를 호출합니다.

        하위 클래스는 스트리밍 출력을 지원하는 경우 이 메서드를 오버라이드해야 합니다.

        Args:
            input: `Runnable`에 대한 입력입니다.
            config: `Runnable`에 사용할 구성입니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.

        Yields:
            `Runnable`의 출력입니다.

        """
        yield self.invoke(input, config, **kwargs)

    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        """`astream`의 기본 구현으로, `ainvoke`를 호출합니다.

        하위 클래스는 스트리밍 출력을 지원하는 경우 이 메서드를 오버라이드해야 합니다.

        Args:
            input: `Runnable`에 대한 입력입니다.
            config: `Runnable`에 사용할 구성입니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.

        Yields:
            `Runnable`의 출력입니다.

        """
        yield await self.ainvoke(input, config, **kwargs)

    @overload
    def astream_log(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        *,
        diff: Literal[True] = True,
        with_streamed_output_list: bool = True,
        include_names: Sequence[str] | None = None,
        include_types: Sequence[str] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_names: Sequence[str] | None = None,
        exclude_types: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[RunLogPatch]: ...

    @overload
    def astream_log(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        *,
        diff: Literal[False],
        with_streamed_output_list: bool = True,
        include_names: Sequence[str] | None = None,
        include_types: Sequence[str] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_names: Sequence[str] | None = None,
        exclude_types: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[RunLog]: ...

    async def astream_log(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        *,
        diff: bool = True,
        with_streamed_output_list: bool = True,
        include_names: Sequence[str] | None = None,
        include_types: Sequence[str] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_names: Sequence[str] | None = None,
        exclude_types: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[RunLogPatch] | AsyncIterator[RunLog]:
        """콜백 시스템에 보고된 대로 `Runnable`의 모든 출력을 스트리밍합니다.

        LLM, Retriever, Tool 등의 모든 내부 실행을 포함합니다.

        출력은 Log 객체로 스트리밍되며, 각 단계에서 실행 상태가 어떻게 변경되었는지를
        설명하는 Jsonpatch 연산 목록과 실행의 최종 상태를 포함합니다.

        Jsonpatch 연산은 순서대로 적용하여 상태를 구성할 수 있습니다.

        Args:
            input: `Runnable`에 대한 입력입니다.
            config: `Runnable`에 사용할 구성입니다.
            diff: 각 단계 간의 차이를 생성할지 아니면 현재 상태를 생성할지 여부입니다.
            with_streamed_output_list: `streamed_output` 리스트를 생성할지 여부입니다.
            include_names: 이 이름을 가진 로그만 포함합니다.
            include_types: 이 타입을 가진 로그만 포함합니다.
            include_tags: 이 태그를 가진 로그만 포함합니다.
            exclude_names: 이 이름을 가진 로그를 제외합니다.
            exclude_types: 이 타입을 가진 로그를 제외합니다.
            exclude_tags: 이 태그를 가진 로그를 제외합니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.

        Yields:
            `RunLogPatch` 또는 `RunLog` 객체입니다.

        """
        stream = LogStreamCallbackHandler(
            auto_close=False,
            include_names=include_names,
            include_types=include_types,
            include_tags=include_tags,
            exclude_names=exclude_names,
            exclude_types=exclude_types,
            exclude_tags=exclude_tags,
            _schema_format="original",
        )

        # Mypy가 여기서 오버로드를 해결하지 못합니다
        # `self`가 전달되어 Runnable[Input,Output]으로 매핑할 수 없기 때문일 가능성이 높습니다
        async for item in _astream_log_implementation(  # type: ignore[call-overload]
            self,
            input,
            config,
            diff=diff,
            stream=stream,
            with_streamed_output_list=with_streamed_output_list,
            **kwargs,
        ):
            yield item

    async def astream_events(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        *,
        version: Literal["v1", "v2"] = "v2",
        include_names: Sequence[str] | None = None,
        include_types: Sequence[str] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_names: Sequence[str] | None = None,
        exclude_types: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """이벤트 스트림을 생성합니다.

        `Runnable`의 진행 상황에 대한 실시간 정보를 제공하는 `StreamEvent`에 대한 이터레이터를
        생성하는 데 사용합니다. 중간 결과의 `StreamEvent`도 포함됩니다.

        `StreamEvent`는 다음 스키마를 가진 딕셔너리입니다:

        - `event`: 이벤트 이름은 `on_[runnable_type]_(start|stream|end)` 형식입니다.
        - `name`: 이벤트를 생성한 `Runnable`의 이름입니다.
        - `run_id`: 이벤트를 발생시킨 `Runnable`의 주어진 실행과 관련된 무작위 생성 ID입니다.
            부모 `Runnable`의 실행의 일부로 호출되는 자식 `Runnable`은 자체 고유 ID가 할당됩니다.
        - `parent_ids`: 이벤트를 생성한 부모 runnable의 ID입니다.
            루트 `Runnable`은 빈 리스트를 가집니다. 부모 ID의 순서는 루트에서 직계 부모까지입니다.
            API의 v2 버전에서만 사용할 수 있습니다.
            API의 v1 버전은 빈 리스트를 반환합니다.
        - `tags`: 이벤트를 생성한 `Runnable`의 태그입니다.
        - `metadata`: 이벤트를 생성한 `Runnable`의 메타데이터입니다.
        - `data`: 이벤트와 관련된 데이터입니다. 이 필드의 내용은 이벤트 타입에 따라 다릅니다.
            자세한 내용은 아래 표를 참조하세요.

        다음은 다양한 체인에서 발생할 수 있는 일부 이벤트를 보여주는 표입니다.
        간결성을 위해 메타데이터 필드는 표에서 생략되었습니다.
        체인 정의는 표 뒤에 포함되어 있습니다.

        !!! note
            이 참조 표는 스키마의 v2 버전에 대한 것입니다.

        | event                  | name                 | chunk                               | input                                             | output                                              |
        | ---------------------- | -------------------- | ----------------------------------- | ------------------------------------------------- | --------------------------------------------------- |
        | `on_chat_model_start`  | `'[model name]'`     |                                     | `{"messages": [[SystemMessage, HumanMessage]]}`   |                                                     |
        | `on_chat_model_stream` | `'[model name]'`     | `AIMessageChunk(content="hello")`   |                                                   |                                                     |
        | `on_chat_model_end`    | `'[model name]'`     |                                     | `{"messages": [[SystemMessage, HumanMessage]]}`   | `AIMessageChunk(content="hello world")`             |
        | `on_llm_start`         | `'[model name]'`     |                                     | `{'input': 'hello'}`                              |                                                     |
        | `on_llm_stream`        | `'[model name]'`     | `'Hello' `                          |                                                   |                                                     |
        | `on_llm_end`           | `'[model name]'`     |                                     | `'Hello human!'`                                  |                                                     |
        | `on_chain_start`       | `'format_docs'`      |                                     |                                                   |                                                     |
        | `on_chain_stream`      | `'format_docs'`      | `'hello world!, goodbye world!'`    |                                                   |                                                     |
        | `on_chain_end`         | `'format_docs'`      |                                     | `[Document(...)]`                                 | `'hello world!, goodbye world!'`                    |
        | `on_tool_start`        | `'some_tool'`        |                                     | `{"x": 1, "y": "2"}`                              |                                                     |
        | `on_tool_end`          | `'some_tool'`        |                                     |                                                   | `{"x": 1, "y": "2"}`                                |
        | `on_retriever_start`   | `'[retriever name]'` |                                     | `{"query": "hello"}`                              |                                                     |
        | `on_retriever_end`     | `'[retriever name]'` |                                     | `{"query": "hello"}`                              | `[Document(...), ..]`                               |
        | `on_prompt_start`      | `'[template_name]'`  |                                     | `{"question": "hello"}`                           |                                                     |
        | `on_prompt_end`        | `'[template_name]'`  |                                     | `{"question": "hello"}`                           | `ChatPromptValue(messages: [SystemMessage, ...])`   |

        표준 이벤트 외에도 사용자는 커스텀 이벤트를 전송할 수 있습니다(아래 예제 참조).

        커스텀 이벤트는 API의 v2 버전에서만 노출됩니다!

        커스텀 이벤트는 다음 형식을 가집니다:

        | Attribute   | Type   | Description                                                                                               |
        | ----------- | ------ | --------------------------------------------------------------------------------------------------------- |
        | `name`      | `str`  | 이벤트에 대한 사용자 정의 이름입니다.                                                                        |
        | `data`      | `Any`  | 이벤트와 관련된 데이터입니다. 무엇이든 될 수 있지만 JSON 직렬화 가능하게 만드는 것을 권장합니다.                  |

        다음은 위에 표시된 표준 이벤트와 관련된 선언입니다:

        `format_docs`:

        ```python
        def format_docs(docs: list[Document]) -> str:
            '''Format the docs.'''
            return ", ".join([doc.page_content for doc in docs])


        format_docs = RunnableLambda(format_docs)
        ```

        `some_tool`:

        ```python
        @tool
        def some_tool(x: int, y: str) -> dict:
            '''Some_tool.'''
            return {"x": x, "y": y}
        ```

        `prompt`:

        ```python
        template = ChatPromptTemplate.from_messages(
            [
                ("system", "You are Cat Agent 007"),
                ("human", "{question}"),
            ]
        ).with_config({"run_name": "my_template", "tags": ["my_template"]})
        ```

        For instance:

        ```python
        from langchain_core.runnables import RunnableLambda


        async def reverse(s: str) -> str:
            return s[::-1]


        chain = RunnableLambda(func=reverse)

        events = [event async for event in chain.astream_events("hello", version="v2")]

        # Will produce the following events
        # (run_id, and parent_ids has been omitted for brevity):
        [
            {
                "data": {"input": "hello"},
                "event": "on_chain_start",
                "metadata": {},
                "name": "reverse",
                "tags": [],
            },
            {
                "data": {"chunk": "olleh"},
                "event": "on_chain_stream",
                "metadata": {},
                "name": "reverse",
                "tags": [],
            },
            {
                "data": {"output": "olleh"},
                "event": "on_chain_end",
                "metadata": {},
                "name": "reverse",
                "tags": [],
            },
        ]
        ```

        ```python title="Example: Dispatch Custom Event"
        from langchain_core.callbacks.manager import (
            adispatch_custom_event,
        )
        from langchain_core.runnables import RunnableLambda, RunnableConfig
        import asyncio


        async def slow_thing(some_input: str, config: RunnableConfig) -> str:
            \"\"\"Do something that takes a long time.\"\"\"
            await asyncio.sleep(1) # Placeholder for some slow operation
            await adispatch_custom_event(
                "progress_event",
                {"message": "Finished step 1 of 3"},
                config=config # Must be included for python < 3.10
            )
            await asyncio.sleep(1) # Placeholder for some slow operation
            await adispatch_custom_event(
                "progress_event",
                {"message": "Finished step 2 of 3"},
                config=config # Must be included for python < 3.10
            )
            await asyncio.sleep(1) # Placeholder for some slow operation
            return "Done"

        slow_thing = RunnableLambda(slow_thing)

        async for event in slow_thing.astream_events("some_input", version="v2"):
            print(event)
        ```

        Args:
            input: `Runnable`에 대한 입력입니다.
            config: `Runnable`에 사용할 구성입니다.
            version: 사용할 스키마 버전으로 `'v2'` 또는 `'v1'`입니다.
                사용자는 `'v2'`를 사용해야 합니다.
                `'v1'`은 하위 호환성을 위한 것이며 `0.4.0`에서 deprecated될 예정입니다.
                API가 안정화될 때까지 기본값이 할당되지 않습니다.
                커스텀 이벤트는 `'v2'`에서만 노출됩니다.
            include_names: 일치하는 이름을 가진 `Runnable` 객체의 이벤트만 포함합니다.
            include_types: 일치하는 타입을 가진 `Runnable` 객체의 이벤트만 포함합니다.
            include_tags: 일치하는 태그를 가진 `Runnable` 객체의 이벤트만 포함합니다.
            exclude_names: 일치하는 이름을 가진 `Runnable` 객체의 이벤트를 제외합니다.
            exclude_types: 일치하는 타입을 가진 `Runnable` 객체의 이벤트를 제외합니다.
            exclude_tags: 일치하는 태그를 가진 `Runnable` 객체의 이벤트를 제외합니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.
                이 `astream_events` 구현은 `astream_log` 위에 구축되므로
                이들은 `astream_log`에 전달됩니다.

        Yields:
            `StreamEvent`의 비동기 스트림입니다.

        Raises:
            NotImplementedError: 버전이 `'v1'` 또는 `'v2'`가 아닌 경우 발생합니다.

        """  # noqa: E501
        if version == "v2":
            event_stream = _astream_events_implementation_v2(
                self,
                input,
                config=config,
                include_names=include_names,
                include_types=include_types,
                include_tags=include_tags,
                exclude_names=exclude_names,
                exclude_types=exclude_types,
                exclude_tags=exclude_tags,
                **kwargs,
            )
        elif version == "v1":
            # astream_log API 위에 구축된 첫 번째 구현입니다
            # 이 구현은 0.2.0부터 deprecated될 예정입니다
            event_stream = _astream_events_implementation_v1(
                self,
                input,
                config=config,
                include_names=include_names,
                include_types=include_types,
                include_tags=include_tags,
                exclude_names=exclude_names,
                exclude_types=exclude_types,
                exclude_tags=exclude_tags,
                **kwargs,
            )
        else:
            msg = 'Only versions "v1" and "v2" of the schema is currently supported.'
            raise NotImplementedError(msg)

        async with aclosing(event_stream):
            async for event in event_stream:
                yield event

    def transform(
        self,
        input: Iterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        """입력을 출력으로 변환합니다.

        기본 transform 구현으로, 입력을 버퍼링하고 `stream`을 호출합니다.

        입력이 아직 생성되는 동안 출력을 생성할 수 있는 경우 하위 클래스는 이 메서드를
        오버라이드해야 합니다.

        Args:
            input: `Runnable`에 대한 입력의 이터레이터입니다.
            config: `Runnable`에 사용할 구성입니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.

        Yields:
            `Runnable`의 출력입니다.

        """
        final: Input
        got_first_val = False

        for ichunk in input:
            # transform의 기본 구현은 입력을 버퍼링한 후
            # stream을 호출하는 것입니다.
            # `+` 연산자를 사용하여 모든 입력을 하나의 청크로 모으려고 시도합니다.
            # 입력이 더할 수 없는 경우, 마지막 청크에서만 작동할 수 있다고 가정하고
            # 마지막 청크를 얻을 때까지 반복합니다.
            if not got_first_val:
                final = ichunk
                got_first_val = True
            else:
                try:
                    final = final + ichunk  # type: ignore[operator]
                except TypeError:
                    final = ichunk

        if got_first_val:
            yield from self.stream(final, config, **kwargs)

    async def atransform(
        self,
        input: AsyncIterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        """입력을 출력으로 변환합니다.

        기본 atransform 구현으로, 입력을 버퍼링하고 `astream`을 호출합니다.

        입력이 아직 생성되는 동안 출력을 생성할 수 있는 경우 하위 클래스는 이 메서드를
        오버라이드해야 합니다.

        Args:
            input: `Runnable`에 대한 입력의 비동기 이터레이터입니다.
            config: `Runnable`에 사용할 구성입니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.

        Yields:
            `Runnable`의 출력입니다.

        """
        final: Input
        got_first_val = False

        async for ichunk in input:
            # transform의 기본 구현은 입력을 버퍼링한 후
            # stream을 호출하는 것입니다.
            # `+` 연산자를 사용하여 모든 입력을 하나의 청크로 모으려고 시도합니다.
            # 입력이 더할 수 없는 경우, 마지막 청크에서만 작동할 수 있다고 가정하고
            # 마지막 청크를 얻을 때까지 반복합니다.
            if not got_first_val:
                final = ichunk
                got_first_val = True
            else:
                try:
                    final = final + ichunk  # type: ignore[operator]
                except TypeError:
                    final = ichunk

        if got_first_val:
            async for output in self.astream(final, config, **kwargs):
                yield output

    def bind(self, **kwargs: Any) -> Runnable[Input, Output]:
        """`Runnable`에 인수를 바인딩하여 새로운 `Runnable`을 반환합니다.

        체인의 `Runnable`이 이전 `Runnable`의 출력이나 사용자 입력에 포함되지 않은
        인수를 필요로 할 때 유용합니다.

        Args:
            **kwargs: `Runnable`에 바인딩할 인수입니다.

        Returns:
            인수가 바인딩된 새로운 `Runnable`입니다.

        Example:
            ```python
            from langchain_ollama import ChatOllama
            from langchain_core.output_parsers import StrOutputParser

            model = ChatOllama(model="llama3.1")

            # bind 없이
            chain = model | StrOutputParser()

            chain.invoke("Repeat quoted words exactly: 'One two three four five.'")
            # 출력은 'One two three four five.'

            # bind 사용
            chain = model.bind(stop=["three"]) | StrOutputParser()

            chain.invoke("Repeat quoted words exactly: 'One two three four five.'")
            # 출력은 'One two'
            ```
        """
        return RunnableBinding(bound=self, kwargs=kwargs, config={})

    def with_config(
        self,
        config: RunnableConfig | None = None,
        # Sadly Unpack is not well-supported by mypy so this will have to be untyped
        **kwargs: Any,
    ) -> Runnable[Input, Output]:
        """`Runnable`에 구성을 바인딩하여 새로운 `Runnable`을 반환합니다.

        Args:
            config: `Runnable`에 바인딩할 구성입니다.
            **kwargs: `Runnable`에 전달할 추가 키워드 인수입니다.

        Returns:
            구성이 바인딩된 새로운 `Runnable`입니다.

        """
        return RunnableBinding(
            bound=self,
            config=cast(
                "RunnableConfig",
                {**(config or {}), **kwargs},
            ),
            kwargs={},
        )

    def with_listeners(
        self,
        *,
        on_start: Callable[[Run], None]
        | Callable[[Run, RunnableConfig], None]
        | None = None,
        on_end: Callable[[Run], None]
        | Callable[[Run, RunnableConfig], None]
        | None = None,
        on_error: Callable[[Run], None]
        | Callable[[Run, RunnableConfig], None]
        | None = None,
    ) -> Runnable[Input, Output]:
        """`Runnable`에 라이프사이클 리스너를 바인딩하여 새로운 `Runnable`을 반환합니다.

        Run 객체에는 실행에 대한 정보가 포함되며, 여기에는 `id`, `type`, `input`, `output`,
        `error`, `start_time`, `end_time` 및 실행에 추가된 태그나 메타데이터가 포함됩니다.

        Args:
            on_start: `Runnable`이 실행을 시작하기 전에 `Run` 객체와 함께 호출됩니다.
            on_end: `Runnable`이 실행을 완료한 후 `Run` 객체와 함께 호출됩니다.
            on_error: `Runnable`이 오류를 발생시킬 경우 `Run` 객체와 함께 호출됩니다.

        Returns:
            리스너가 바인딩된 새로운 `Runnable`입니다.

        Example:
            ```python
            from langchain_core.runnables import RunnableLambda
            from langchain_core.tracers.schemas import Run

            import time


            def test_runnable(time_to_sleep: int):
                time.sleep(time_to_sleep)


            def fn_start(run_obj: Run):
                print("start_time:", run_obj.start_time)


            def fn_end(run_obj: Run):
                print("end_time:", run_obj.end_time)


            chain = RunnableLambda(test_runnable).with_listeners(
                on_start=fn_start, on_end=fn_end
            )
            chain.invoke(2)
            ```
        """
        return RunnableBinding(
            bound=self,
            config_factories=[
                lambda config: {
                    "callbacks": [
                        RootListenersTracer(
                            config=config,
                            on_start=on_start,
                            on_end=on_end,
                            on_error=on_error,
                        )
                    ],
                }
            ],
        )

    def with_alisteners(
        self,
        *,
        on_start: AsyncListener | None = None,
        on_end: AsyncListener | None = None,
        on_error: AsyncListener | None = None,
    ) -> Runnable[Input, Output]:
        """`Runnable`에 비동기 라이프사이클 리스너를 바인딩합니다.

        새로운 `Runnable`을 반환합니다.

        Run 객체에는 실행에 대한 정보가 포함되며, 여기에는 `id`, `type`, `input`, `output`,
        `error`, `start_time`, `end_time` 및 실행에 추가된 태그나 메타데이터가 포함됩니다.

        Args:
            on_start: `Runnable`이 실행을 시작하기 전에 `Run` 객체와 함께 비동기로
                호출됩니다.
            on_end: `Runnable`이 실행을 완료한 후 `Run` 객체와 함께 비동기로 호출됩니다.
            on_error: `Runnable`이 오류를 발생시킬 경우 `Run` 객체와 함께 비동기로
                호출됩니다.

        Returns:
            리스너가 바인딩된 새로운 `Runnable`입니다.

        Example:
            ```python
            from langchain_core.runnables import RunnableLambda, Runnable
            from datetime import datetime, timezone
            import time
            import asyncio

            def format_t(timestamp: float) -> str:
                return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()

            async def test_runnable(time_to_sleep: int):
                print(f"Runnable[{time_to_sleep}s]: starts at {format_t(time.time())}")
                await asyncio.sleep(time_to_sleep)
                print(f"Runnable[{time_to_sleep}s]: ends at {format_t(time.time())}")

            async def fn_start(run_obj: Runnable):
                print(f"on start callback starts at {format_t(time.time())}")
                await asyncio.sleep(3)
                print(f"on start callback ends at {format_t(time.time())}")

            async def fn_end(run_obj: Runnable):
                print(f"on end callback starts at {format_t(time.time())}")
                await asyncio.sleep(2)
                print(f"on end callback ends at {format_t(time.time())}")

            runnable = RunnableLambda(test_runnable).with_alisteners(
                on_start=fn_start,
                on_end=fn_end
            )
            async def concurrent_runs():
                await asyncio.gather(runnable.ainvoke(2), runnable.ainvoke(3))

            asyncio.run(concurrent_runs())
            Result:
            on start callback starts at 2025-03-01T07:05:22.875378+00:00
            on start callback starts at 2025-03-01T07:05:22.875495+00:00
            on start callback ends at 2025-03-01T07:05:25.878862+00:00
            on start callback ends at 2025-03-01T07:05:25.878947+00:00
            Runnable[2s]: starts at 2025-03-01T07:05:25.879392+00:00
            Runnable[3s]: starts at 2025-03-01T07:05:25.879804+00:00
            Runnable[2s]: ends at 2025-03-01T07:05:27.881998+00:00
            on end callback starts at 2025-03-01T07:05:27.882360+00:00
            Runnable[3s]: ends at 2025-03-01T07:05:28.881737+00:00
            on end callback starts at 2025-03-01T07:05:28.882428+00:00
            on end callback ends at 2025-03-01T07:05:29.883893+00:00
            on end callback ends at 2025-03-01T07:05:30.884831+00:00

            ```
        """
        return RunnableBinding(
            bound=self,
            config_factories=[
                lambda config: {
                    "callbacks": [
                        AsyncRootListenersTracer(
                            config=config,
                            on_start=on_start,
                            on_end=on_end,
                            on_error=on_error,
                        )
                    ],
                }
            ],
        )

    def with_types(
        self,
        *,
        input_type: type[Input] | None = None,
        output_type: type[Output] | None = None,
    ) -> Runnable[Input, Output]:
        """`Runnable`에 입력 및 출력 타입을 바인딩하여 새로운 `Runnable`을 반환합니다.

        Args:
            input_type: `Runnable`에 바인딩할 입력 타입입니다.
            output_type: `Runnable`에 바인딩할 출력 타입입니다.

        Returns:
            타입이 바인딩된 새로운 `Runnable`입니다.
        """
        return RunnableBinding(
            bound=self,
            custom_input_type=input_type,
            custom_output_type=output_type,
            kwargs={},
        )

    def with_retry(
        self,
        *,
        retry_if_exception_type: tuple[type[BaseException], ...] = (Exception,),
        wait_exponential_jitter: bool = True,
        exponential_jitter_params: ExponentialJitterParams | None = None,
        stop_after_attempt: int = 3,
    ) -> Runnable[Input, Output]:
        """예외 발생 시 원본 `Runnable`을 재시도하는 새로운 `Runnable`을 생성합니다.

        Args:
            retry_if_exception_type: 재시도할 예외 타입의 튜플입니다.
            wait_exponential_jitter: 재시도 사이의 대기 시간에 지터를 추가할지 여부입니다.
            stop_after_attempt: 포기하기 전 최대 시도 횟수입니다.
            exponential_jitter_params: `tenacity.wait_exponential_jitter`에 대한
                매개변수입니다. 즉: `initial`, `max`, `exp_base`, `jitter` (모두 `float` 값).

        Returns:
            예외 발생 시 원본 Runnable을 재시도하는 새로운 Runnable입니다.

        Example:
            ```python
            from langchain_core.runnables import RunnableLambda

            count = 0


            def _lambda(x: int) -> None:
                global count
                count = count + 1
                if x == 1:
                    raise ValueError("x is 1")
                else:
                    pass


            runnable = RunnableLambda(_lambda)
            try:
                runnable.with_retry(
                    stop_after_attempt=2,
                    retry_if_exception_type=(ValueError,),
                ).invoke(1)
            except ValueError:
                pass

            assert count == 2
            ```
        """
        # Import locally to prevent circular import
        from langchain_core.runnables.retry import RunnableRetry  # noqa: PLC0415

        return RunnableRetry(
            bound=self,
            kwargs={},
            config={},
            retry_exception_types=retry_if_exception_type,
            wait_exponential_jitter=wait_exponential_jitter,
            max_attempt_number=stop_after_attempt,
            exponential_jitter_params=exponential_jitter_params,
        )

    def map(self) -> Runnable[list[Input], list[Output]]:
        """입력 리스트를 출력 리스트로 매핑하는 새로운 `Runnable`을 반환합니다.

        각 입력에 대해 `invoke`를 호출합니다.

        Returns:
            입력 리스트를 출력 리스트로 매핑하는 새로운 `Runnable`입니다.

        Example:
            ```python
            from langchain_core.runnables import RunnableLambda


            def _lambda(x: int) -> int:
                return x + 1


            runnable = RunnableLambda(_lambda)
            print(runnable.map().invoke([1, 2, 3]))  # [2, 3, 4]
            ```
        """
        return RunnableEach(bound=self)

    def with_fallbacks(
        self,
        fallbacks: Sequence[Runnable[Input, Output]],
        *,
        exceptions_to_handle: tuple[type[BaseException], ...] = (Exception,),
        exception_key: str | None = None,
    ) -> RunnableWithFallbacksT[Input, Output]:
        """`Runnable`에 대체 동작을 추가하여 새로운 `Runnable`을 반환합니다.

        새로운 `Runnable`은 원본 `Runnable`을 시도하고, 실패 시 각 대체 동작을 순서대로
        시도합니다.

        Args:
            fallbacks: 원본 `Runnable`이 실패할 경우 시도할 runnable의 시퀀스입니다.
            exceptions_to_handle: 처리할 예외 타입의 튜플입니다.
            exception_key: `string`이 지정되면 처리된 예외가 지정된 키 아래 입력의
                일부로 대체 동작에 전달됩니다.
                `None`이면 예외가 대체 동작에 전달되지 않습니다.
                사용되는 경우, 기본 `Runnable`과 그 대체 동작은 딕셔너리를 입력으로
                받아야 합니다.

        Returns:
            원본 `Runnable`을 시도하고, 실패 시 각 대체 동작을 순서대로 시도하는 새로운
                `Runnable`입니다.

        Example:
            ```python
            from typing import Iterator

            from langchain_core.runnables import RunnableGenerator


            def _generate_immediate_error(input: Iterator) -> Iterator[str]:
                raise ValueError()
                yield ""


            def _generate(input: Iterator) -> Iterator[str]:
                yield from "foo bar"


            runnable = RunnableGenerator(_generate_immediate_error).with_fallbacks(
                [RunnableGenerator(_generate)]
            )
            print("".join(runnable.stream({})))  # foo bar
            ```

        Args:
            fallbacks: 원본 `Runnable`이 실패할 경우 시도할 runnable의 시퀀스입니다.
            exceptions_to_handle: 처리할 예외 타입의 튜플입니다.
            exception_key: `string`이 지정되면 처리된 예외가 지정된 키 아래 입력의
                일부로 대체 동작에 전달됩니다.
                `None`이면 예외가 대체 동작에 전달되지 않습니다.
                사용되는 경우, 기본 `Runnable`과 그 대체 동작은 딕셔너리를 입력으로
                받아야 합니다.

        Returns:
            원본 `Runnable`을 시도하고, 실패 시 각 대체 동작을 순서대로 시도하는 새로운
                `Runnable`입니다.
        """
        # Import locally to prevent circular import
        from langchain_core.runnables.fallbacks import (  # noqa: PLC0415
            RunnableWithFallbacks,
        )

        return RunnableWithFallbacks(
            runnable=self,
            fallbacks=fallbacks,
            exceptions_to_handle=exceptions_to_handle,
            exception_key=exception_key,
        )

    """ --- Helper methods for Subclasses --- """

    def _call_with_config(
        self,
        func: Callable[[Input], Output]
        | Callable[[Input, CallbackManagerForChainRun], Output]
        | Callable[[Input, CallbackManagerForChainRun, RunnableConfig], Output],
        input_: Input,
        config: RunnableConfig | None,
        run_type: str | None = None,
        serialized: dict[str, Any] | None = None,
        **kwargs: Any | None,
    ) -> Output:
        """config와 함께 호출합니다.

        콜백과 함께 `Input` 값을 `Output` 값으로 변환하는 헬퍼 메서드입니다.

        서브클래스에서 `invoke`를 구현할 때 이 메서드를 사용하세요.

        """
        config = ensure_config(config)
        callback_manager = get_callback_manager_for_config(config)
        run_manager = callback_manager.on_chain_start(
            serialized,
            input_,
            run_type=run_type,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        try:
            child_config = patch_config(config, callbacks=run_manager.get_child())
            with set_config_context(child_config) as context:
                output = cast(
                    "Output",
                    context.run(
                        call_func_with_variable_args,  # type: ignore[arg-type]
                        func,
                        input_,
                        config,
                        run_manager,
                        **kwargs,
                    ),
                )
        except BaseException as e:
            run_manager.on_chain_error(e)
            raise
        else:
            run_manager.on_chain_end(output)
            return output

    async def _acall_with_config(
        self,
        func: Callable[[Input], Awaitable[Output]]
        | Callable[[Input, AsyncCallbackManagerForChainRun], Awaitable[Output]]
        | Callable[
            [Input, AsyncCallbackManagerForChainRun, RunnableConfig], Awaitable[Output]
        ],
        input_: Input,
        config: RunnableConfig | None,
        run_type: str | None = None,
        serialized: dict[str, Any] | None = None,
        **kwargs: Any | None,
    ) -> Output:
        """config와 함께 비동기 호출합니다.

        콜백과 함께 `Input` 값을 `Output` 값으로 변환하는 헬퍼 메서드입니다.

        서브클래스에서 `ainvoke`를 구현할 때 이 메서드를 사용하세요.
        """
        config = ensure_config(config)
        callback_manager = get_async_callback_manager_for_config(config)
        run_manager = await callback_manager.on_chain_start(
            serialized,
            input_,
            run_type=run_type,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        try:
            child_config = patch_config(config, callbacks=run_manager.get_child())
            with set_config_context(child_config) as context:
                coro = acall_func_with_variable_args(
                    func, input_, config, run_manager, **kwargs
                )
                output: Output = await coro_with_context(coro, context)
        except BaseException as e:
            await run_manager.on_chain_error(e)
            raise
        else:
            await run_manager.on_chain_end(output)
            return output

    def _batch_with_config(
        self,
        func: Callable[[list[Input]], list[Exception | Output]]
        | Callable[
            [list[Input], list[CallbackManagerForChainRun]], list[Exception | Output]
        ]
        | Callable[
            [list[Input], list[CallbackManagerForChainRun], list[RunnableConfig]],
            list[Exception | Output],
        ],
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        run_type: str | None = None,
        **kwargs: Any | None,
    ) -> list[Output]:
        """콜백과 함께 입력 리스트를 출력 리스트로 변환합니다.

        콜백과 함께 `Input` 값을 `Output` 값으로 변환하는 헬퍼 메서드입니다.
        서브클래스에서 `invoke`를 구현할 때 이 메서드를 사용하세요.

        """
        if not inputs:
            return []

        configs = get_config_list(config, len(inputs))
        callback_managers = [get_callback_manager_for_config(c) for c in configs]
        run_managers = [
            callback_manager.on_chain_start(
                None,
                input_,
                run_type=run_type,
                name=config.get("run_name") or self.get_name(),
                run_id=config.pop("run_id", None),
            )
            for callback_manager, input_, config in zip(
                callback_managers, inputs, configs, strict=False
            )
        ]
        try:
            if accepts_config(func):
                kwargs["config"] = [
                    patch_config(c, callbacks=rm.get_child())
                    for c, rm in zip(configs, run_managers, strict=False)
                ]
            if accepts_run_manager(func):
                kwargs["run_manager"] = run_managers
            output = func(inputs, **kwargs)  # type: ignore[call-arg]
        except BaseException as e:
            for run_manager in run_managers:
                run_manager.on_chain_error(e)
            if return_exceptions:
                return cast("list[Output]", [e for _ in inputs])
            raise
        else:
            first_exception: Exception | None = None
            for run_manager, out in zip(run_managers, output, strict=False):
                if isinstance(out, Exception):
                    first_exception = first_exception or out
                    run_manager.on_chain_error(out)
                else:
                    run_manager.on_chain_end(out)
            if return_exceptions or first_exception is None:
                return cast("list[Output]", output)
            raise first_exception

    async def _abatch_with_config(
        self,
        func: Callable[[list[Input]], Awaitable[list[Exception | Output]]]
        | Callable[
            [list[Input], list[AsyncCallbackManagerForChainRun]],
            Awaitable[list[Exception | Output]],
        ]
        | Callable[
            [list[Input], list[AsyncCallbackManagerForChainRun], list[RunnableConfig]],
            Awaitable[list[Exception | Output]],
        ],
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        run_type: str | None = None,
        **kwargs: Any | None,
    ) -> list[Output]:
        """콜백과 함께 입력 리스트를 출력 리스트로 변환합니다.

        콜백과 함께 `Input` 값을 `Output` 값으로 변환하는 헬퍼 메서드입니다.

        서브클래스에서 `invoke`를 구현할 때 이 메서드를 사용하세요.

        """
        if not inputs:
            return []

        configs = get_config_list(config, len(inputs))
        callback_managers = [get_async_callback_manager_for_config(c) for c in configs]
        run_managers: list[AsyncCallbackManagerForChainRun] = await asyncio.gather(
            *(
                callback_manager.on_chain_start(
                    None,
                    input_,
                    run_type=run_type,
                    name=config.get("run_name") or self.get_name(),
                    run_id=config.pop("run_id", None),
                )
                for callback_manager, input_, config in zip(
                    callback_managers, inputs, configs, strict=False
                )
            )
        )
        try:
            if accepts_config(func):
                kwargs["config"] = [
                    patch_config(c, callbacks=rm.get_child())
                    for c, rm in zip(configs, run_managers, strict=False)
                ]
            if accepts_run_manager(func):
                kwargs["run_manager"] = run_managers
            output = await func(inputs, **kwargs)  # type: ignore[call-arg]
        except BaseException as e:
            await asyncio.gather(
                *(run_manager.on_chain_error(e) for run_manager in run_managers)
            )
            if return_exceptions:
                return cast("list[Output]", [e for _ in inputs])
            raise
        else:
            first_exception: Exception | None = None
            coros: list[Awaitable[None]] = []
            for run_manager, out in zip(run_managers, output, strict=False):
                if isinstance(out, Exception):
                    first_exception = first_exception or out
                    coros.append(run_manager.on_chain_error(out))
                else:
                    coros.append(run_manager.on_chain_end(out))
            await asyncio.gather(*coros)
            if return_exceptions or first_exception is None:
                return cast("list[Output]", output)
            raise first_exception

    def _transform_stream_with_config(
        self,
        inputs: Iterator[Input],
        transformer: Callable[[Iterator[Input]], Iterator[Output]]
        | Callable[[Iterator[Input], CallbackManagerForChainRun], Iterator[Output]]
        | Callable[
            [Iterator[Input], CallbackManagerForChainRun, RunnableConfig],
            Iterator[Output],
        ],
        config: RunnableConfig | None,
        run_type: str | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        """config와 함께 스트림을 변환합니다.

        콜백과 함께 `Input` 값의 `Iterator`를 `Output` 값의 `Iterator`로
        변환하는 헬퍼 메서드입니다.

        `Runnable` 서브클래스에서 `stream` 또는 `transform`을 구현할 때 사용하세요.

        """
        # 입력을 tee하여 두 번 반복할 수 있도록 합니다
        input_for_tracing, input_for_transform = tee(inputs, 2)
        # 입력 Runnable이 이것보다 먼저 시작하도록 입력 이터레이터를 시작합니다
        final_input: Input | None = next(input_for_tracing, None)
        final_input_supported = True
        final_output: Output | None = None
        final_output_supported = True

        config = ensure_config(config)
        callback_manager = get_callback_manager_for_config(config)
        run_manager = callback_manager.on_chain_start(
            None,
            {"input": ""},
            run_type=run_type,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        try:
            child_config = patch_config(config, callbacks=run_manager.get_child())
            if accepts_config(transformer):
                kwargs["config"] = child_config
            if accepts_run_manager(transformer):
                kwargs["run_manager"] = run_manager
            with set_config_context(child_config) as context:
                iterator = context.run(transformer, input_for_transform, **kwargs)  # type: ignore[arg-type]
                if stream_handler := next(
                    (
                        cast("_StreamingCallbackHandler", h)
                        for h in run_manager.handlers
                        # 여기서 인스턴스 체크는 문제없습니다, mixin이기 때문입니다
                        if isinstance(h, _StreamingCallbackHandler)
                    ),
                    None,
                ):
                    # 필요한 경우 astream_log() 출력에서 streamed_output을 채웁니다
                    iterator = stream_handler.tap_output_iter(
                        run_manager.run_id, iterator
                    )
                try:
                    while True:
                        chunk: Output = context.run(next, iterator)
                        yield chunk
                        if final_output_supported:
                            if final_output is None:
                                final_output = chunk
                            else:
                                try:
                                    final_output = final_output + chunk  # type: ignore[operator]
                                except TypeError:
                                    final_output = chunk
                                    final_output_supported = False
                        else:
                            final_output = chunk
                except (StopIteration, GeneratorExit):
                    pass
                for ichunk in input_for_tracing:
                    if final_input_supported:
                        if final_input is None:
                            final_input = ichunk
                        else:
                            try:
                                final_input = final_input + ichunk  # type: ignore[operator]
                            except TypeError:
                                final_input = ichunk
                                final_input_supported = False
                    else:
                        final_input = ichunk
        except BaseException as e:
            run_manager.on_chain_error(e, inputs=final_input)
            raise
        else:
            run_manager.on_chain_end(final_output, inputs=final_input)

    async def _atransform_stream_with_config(
        self,
        inputs: AsyncIterator[Input],
        transformer: Callable[[AsyncIterator[Input]], AsyncIterator[Output]]
        | Callable[
            [AsyncIterator[Input], AsyncCallbackManagerForChainRun],
            AsyncIterator[Output],
        ]
        | Callable[
            [AsyncIterator[Input], AsyncCallbackManagerForChainRun, RunnableConfig],
            AsyncIterator[Output],
        ],
        config: RunnableConfig | None,
        run_type: str | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        """config와 함께 스트림을 변환합니다.

        콜백과 함께 `Input` 값의 비동기 `Iterator`를 `Output` 값의
        비동기 `Iterator`로 변환하는 헬퍼 메서드입니다.

        `Runnable` 서브클래스에서 `astream` 또는 `atransform`을 구현할 때 사용하세요.

        """
        # 입력을 tee하여 두 번 반복할 수 있도록 합니다
        input_for_tracing, input_for_transform = atee(inputs, 2)
        # 입력 Runnable이 이것보다 먼저 시작하도록 입력 이터레이터를 시작합니다
        final_input: Input | None = await py_anext(input_for_tracing, None)
        final_input_supported = True
        final_output: Output | None = None
        final_output_supported = True

        config = ensure_config(config)
        callback_manager = get_async_callback_manager_for_config(config)
        run_manager = await callback_manager.on_chain_start(
            None,
            {"input": ""},
            run_type=run_type,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        try:
            child_config = patch_config(config, callbacks=run_manager.get_child())
            if accepts_config(transformer):
                kwargs["config"] = child_config
            if accepts_run_manager(transformer):
                kwargs["run_manager"] = run_manager
            with set_config_context(child_config) as context:
                iterator_ = context.run(transformer, input_for_transform, **kwargs)  # type: ignore[arg-type]

                if stream_handler := next(
                    (
                        cast("_StreamingCallbackHandler", h)
                        for h in run_manager.handlers
                        # 여기서 인스턴스 체크는 문제없습니다, mixin이기 때문입니다
                        if isinstance(h, _StreamingCallbackHandler)
                    ),
                    None,
                ):
                    # 필요한 경우 astream_log() 출력에서 streamed_output을 채웁니다
                    iterator = stream_handler.tap_output_aiter(
                        run_manager.run_id, iterator_
                    )
                else:
                    iterator = iterator_
                try:
                    while True:
                        chunk = await coro_with_context(py_anext(iterator), context)
                        yield chunk
                        if final_output_supported:
                            if final_output is None:
                                final_output = chunk
                            else:
                                try:
                                    final_output = final_output + chunk
                                except TypeError:
                                    final_output = chunk
                                    final_output_supported = False
                        else:
                            final_output = chunk
                except StopAsyncIteration:
                    pass
                async for ichunk in input_for_tracing:
                    if final_input_supported:
                        if final_input is None:
                            final_input = ichunk
                        else:
                            try:
                                final_input = final_input + ichunk  # type: ignore[operator]
                            except TypeError:
                                final_input = ichunk
                                final_input_supported = False
                    else:
                        final_input = ichunk
        except BaseException as e:
            await run_manager.on_chain_error(e, inputs=final_input)
            raise
        else:
            await run_manager.on_chain_end(final_output, inputs=final_input)
        finally:
            if iterator_ is not None and hasattr(iterator_, "aclose"):
                await iterator_.aclose()

    @beta_decorator.beta(message="이 API는 베타 버전이며 향후 변경될 수 있습니다.")
    def as_tool(
        self,
        args_schema: type[BaseModel] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        arg_types: dict[str, type] | None = None,
    ) -> BaseTool:
        """`Runnable`에서 `BaseTool`을 생성합니다.

        `as_tool`은 `Runnable`에서 이름, 설명 및 `args_schema`를 가진 `BaseTool`을
        인스턴스화합니다. 가능한 경우 스키마는 `runnable.get_input_schema`에서 추론됩니다.
        또는 (`Runnable`이 dict를 입력으로 받고 특정 dict 키가 타입 지정되지 않은 경우 등)
        스키마를 `args_schema`로 직접 지정할 수 있습니다. 필수 인수와 그 타입만 지정하려면
        `arg_types`를 전달할 수도 있습니다.

        Args:
            args_schema: 도구의 스키마입니다.
            name: 도구의 이름입니다.
            description: 도구의 설명입니다.
            arg_types: 인수 이름과 타입의 딕셔너리입니다.

        Returns:
            `BaseTool` 인스턴스입니다.

        Typed dict input:

        ```python
        from typing_extensions import TypedDict
        from langchain_core.runnables import RunnableLambda


        class Args(TypedDict):
            a: int
            b: list[int]


        def f(x: Args) -> str:
            return str(x["a"] * max(x["b"]))


        runnable = RunnableLambda(f)
        as_tool = runnable.as_tool()
        as_tool.invoke({"a": 3, "b": [1, 2]})
        ```

        `dict` input, specifying schema via `args_schema`:

        ```python
        from typing import Any
        from pydantic import BaseModel, Field
        from langchain_core.runnables import RunnableLambda

        def f(x: dict[str, Any]) -> str:
            return str(x["a"] * max(x["b"]))

        class FSchema(BaseModel):
            \"\"\"Apply a function to an integer and list of integers.\"\"\"

            a: int = Field(..., description="Integer")
            b: list[int] = Field(..., description="List of ints")

        runnable = RunnableLambda(f)
        as_tool = runnable.as_tool(FSchema)
        as_tool.invoke({"a": 3, "b": [1, 2]})
        ```

        `dict` input, specifying schema via `arg_types`:

        ```python
        from typing import Any
        from langchain_core.runnables import RunnableLambda


        def f(x: dict[str, Any]) -> str:
            return str(x["a"] * max(x["b"]))


        runnable = RunnableLambda(f)
        as_tool = runnable.as_tool(arg_types={"a": int, "b": list[int]})
        as_tool.invoke({"a": 3, "b": [1, 2]})
        ```

        String input:

        ```python
        from langchain_core.runnables import RunnableLambda


        def f(x: str) -> str:
            return x + "a"


        def g(x: str) -> str:
            return x + "z"


        runnable = RunnableLambda(f) | g
        as_tool = runnable.as_tool()
        as_tool.invoke("b")
        ```
        """
        # 순환 임포트를 방지합니다
        from langchain_core.tools import convert_runnable_to_tool  # noqa: PLC0415

        return convert_runnable_to_tool(
            self,
            args_schema=args_schema,
            name=name,
            description=description,
            arg_types=arg_types,
        )


class RunnableSerializable(Serializable, Runnable[Input, Output]):
    """JSON으로 직렬화할 수 있는 Runnable입니다."""

    name: str | None = None

    model_config = ConfigDict(
        # pydantic protected namespace 경고를 억제합니다
        # (예: `model_`)
        protected_namespaces=(),
    )

    @override
    def to_json(self) -> SerializedConstructor | SerializedNotImplemented:
        """`Runnable`을 JSON으로 직렬화합니다.

        Returns:
            `Runnable`의 JSON 직렬화 가능한 표현입니다.

        """
        dumped = super().to_json()
        with contextlib.suppress(Exception):
            dumped["name"] = self.get_name()
        return dumped

    def configurable_fields(
        self, **kwargs: AnyConfigurableField
    ) -> RunnableSerializable[Input, Output]:
        """런타임에 특정 `Runnable` 필드를 구성합니다.

        Args:
            **kwargs: 구성할 `ConfigurableField` 인스턴스의 딕셔너리입니다.

        Raises:
            ValueError: `Runnable`에서 구성 키를 찾을 수 없는 경우 발생합니다.

        Returns:
            필드가 구성된 새로운 `Runnable`입니다.

        ```python
        from langchain_core.runnables import ConfigurableField
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(max_tokens=20).configurable_fields(
            max_tokens=ConfigurableField(
                id="output_token_number",
                name="Max tokens in the output",
                description="The maximum number of tokens in the output",
            )
        )

        # max_tokens = 20
        print("max_tokens_20: ", model.invoke("tell me something about chess").content)

        # max_tokens = 200
        print(
            "max_tokens_200: ",
            model.with_config(configurable={"output_token_number": 200})
            .invoke("tell me something about chess")
            .content,
        )
        ```
        """
        # 순환 임포트를 방지하기 위해 로컬에서 임포트합니다
        from langchain_core.runnables.configurable import (  # noqa: PLC0415
            RunnableConfigurableFields,
        )

        model_fields = type(self).model_fields
        for key in kwargs:
            if key not in model_fields:
                msg = (
                    f"Configuration key {key} not found in {self}: "
                    f"available keys are {model_fields.keys()}"
                )
                raise ValueError(msg)

        return RunnableConfigurableFields(default=self, fields=kwargs)

    def configurable_alternatives(
        self,
        which: ConfigurableField,
        *,
        default_key: str = "default",
        prefix_keys: bool = False,
        **kwargs: Runnable[Input, Output] | Callable[[], Runnable[Input, Output]],
    ) -> RunnableSerializable[Input, Output]:
        """런타임에 설정할 수 있는 `Runnable` 객체의 대안을 구성합니다.

        Args:
            which: 대안을 선택하는 데 사용될 `ConfigurableField` 인스턴스입니다.
            default_key: 대안이 선택되지 않은 경우 사용할 기본 키입니다.
            prefix_keys: `ConfigurableField` id로 키에 접두사를 붙일지 여부입니다.
            **kwargs: 키에서 `Runnable` 인스턴스 또는 `Runnable` 인스턴스를 반환하는
                호출 가능 객체로의 딕셔너리입니다.

        Returns:
            대안이 구성된 새로운 `Runnable`입니다.

        ```python
        from langchain_anthropic import ChatAnthropic
        from langchain_core.runnables.utils import ConfigurableField
        from langchain_openai import ChatOpenAI

        model = ChatAnthropic(
            model_name="claude-3-7-sonnet-20250219"
        ).configurable_alternatives(
            ConfigurableField(id="llm"),
            default_key="anthropic",
            openai=ChatOpenAI(),
        )

        # uses the default model ChatAnthropic
        print(model.invoke("which organization created you?").content)

        # uses ChatOpenAI
        print(
            model.with_config(configurable={"llm": "openai"})
            .invoke("which organization created you?")
            .content
        )
        ```
        """
        # 순환 임포트를 방지하기 위해 로컬에서 임포트합니다
        from langchain_core.runnables.configurable import (  # noqa: PLC0415
            RunnableConfigurableAlternatives,
        )

        return RunnableConfigurableAlternatives(
            which=which,
            default=self,
            alternatives=kwargs,
            default_key=default_key,
            prefix_keys=prefix_keys,
        )


def _seq_input_schema(
    steps: list[Runnable[Any, Any]], config: RunnableConfig | None
) -> type[BaseModel]:
    # 순환 임포트를 방지하기 위해 로컬에서 임포트합니다
    from langchain_core.runnables.passthrough import (  # noqa: PLC0415
        RunnableAssign,
        RunnablePick,
    )

    first = steps[0]
    if len(steps) == 1:
        return first.get_input_schema(config)
    if isinstance(first, RunnableAssign):
        next_input_schema = _seq_input_schema(steps[1:], config)
        if not issubclass(next_input_schema, RootModel):
            # 예상대로 dict입니다
            return create_model_v2(
                "RunnableSequenceInput",
                field_definitions={
                    k: (v.annotation, v.default)
                    for k, v in next_input_schema.model_fields.items()
                    if k not in first.mapper.steps__
                },
            )
    elif isinstance(first, RunnablePick):
        return _seq_input_schema(steps[1:], config)

    return first.get_input_schema(config)


def _seq_output_schema(
    steps: list[Runnable[Any, Any]], config: RunnableConfig | None
) -> type[BaseModel]:
    # 순환 임포트를 방지하기 위해 로컬에서 임포트합니다
    from langchain_core.runnables.passthrough import (  # noqa: PLC0415
        RunnableAssign,
        RunnablePick,
    )

    last = steps[-1]
    if len(steps) == 1:
        return last.get_input_schema(config)
    if isinstance(last, RunnableAssign):
        mapper_output_schema = last.mapper.get_output_schema(config)
        prev_output_schema = _seq_output_schema(steps[:-1], config)
        if not issubclass(prev_output_schema, RootModel):
            # 예상대로 dict입니다
            return create_model_v2(
                "RunnableSequenceOutput",
                field_definitions={
                    **{
                        k: (v.annotation, v.default)
                        for k, v in prev_output_schema.model_fields.items()
                    },
                    **{
                        k: (v.annotation, v.default)
                        for k, v in mapper_output_schema.model_fields.items()
                    },
                },
            )
    elif isinstance(last, RunnablePick):
        prev_output_schema = _seq_output_schema(steps[:-1], config)
        if not issubclass(prev_output_schema, RootModel):
            # it's a dict as expected
            if isinstance(last.keys, list):
                return create_model_v2(
                    "RunnableSequenceOutput",
                    field_definitions={
                        k: (v.annotation, v.default)
                        for k, v in prev_output_schema.model_fields.items()
                        if k in last.keys
                    },
                )
            field = prev_output_schema.model_fields[last.keys]
            return create_model_v2(
                "RunnableSequenceOutput", root=(field.annotation, field.default)
            )

    return last.get_output_schema(config)


class RunnableSequence(RunnableSerializable[Input, Output]):
    """하나의 출력이 다음의 입력이 되는 `Runnable` 객체들의 시퀀스입니다.

    **`RunnableSequence`**는 LangChain에서 가장 중요한 조합 연산자로,
    거의 모든 체인에서 사용됩니다.

    `RunnableSequence`는 직접 인스턴스화하거나, 더 일반적으로는 왼쪽 또는 오른쪽 피연산자
    (또는 둘 다)가 `Runnable`이어야 하는 `|` 연산자를 사용하여 생성할 수 있습니다.

    모든 `RunnableSequence`는 자동으로 동기, 비동기, 배치를 지원합니다.

    `batch` 및 `abatch`의 기본 구현은 스레드 풀과 asyncio gather를 활용하며,
    IO 바운드 `Runnable`에 대해 순진한 `invoke` 또는 `ainvoke` 호출보다 빠릅니다.

    배치는 `RunnableSequence`의 각 구성 요소에서 배치 메서드를 순서대로 호출하여
    구현됩니다.

    `RunnableSequence`는 구성 요소의 스트리밍 속성을 보존합니다. 따라서 시퀀스의 모든
    구성 요소가 `transform` 메서드(스트리밍 입력을 스트리밍 출력으로 매핑하는 로직을
    구현하는 메서드)를 구현하면 시퀀스가 입력을 출력으로 스트리밍할 수 있습니다!

    시퀀스의 구성 요소 중 하나라도 transform을 구현하지 않으면 이 구성 요소가 실행된
    후에만 스트리밍이 시작됩니다. 여러 개의 블로킹 구성 요소가 있는 경우 마지막 구성
    요소 이후에 스트리밍이 시작됩니다.

    !!! note
        `RunnableLambdas`는 기본적으로 `transform`을 지원하지 않습니다! 따라서
        `RunnableLambdas`를 사용해야 하는 경우 (`stream`/`astream` 메서드를 사용해야
        하는 경우) `RunnableSequence`에서 배치하는 위치에 주의하세요.

        임의의 로직이 필요하고 스트리밍이 필요한 경우 Runnable을 서브클래싱하고
        필요한 로직에 대해 `transform`을 구현할 수 있습니다.

    다음은 `RunnableSequence`의 사용을 설명하기 위해 간단한 함수를 사용하는 예제입니다:

        ```python
        from langchain_core.runnables import RunnableLambda


        def add_one(x: int) -> int:
            return x + 1


        def mul_two(x: int) -> int:
            return x * 2


        runnable_1 = RunnableLambda(add_one)
        runnable_2 = RunnableLambda(mul_two)
        sequence = runnable_1 | runnable_2
        # Or equivalently:
        # sequence = RunnableSequence(first=runnable_1, last=runnable_2)
        sequence.invoke(1)
        await sequence.ainvoke(1)

        sequence.batch([1, 2, 3])
        await sequence.abatch([1, 2, 3])
        ```

    다음은 LLM이 생성한 JSON 출력을 스트리밍하는 예제입니다:

        ```python
        from langchain_core.output_parsers.json import SimpleJsonOutputParser
        from langchain_openai import ChatOpenAI

        prompt = PromptTemplate.from_template(
            "In JSON format, give me a list of {topic} and their "
            "corresponding names in French, Spanish and in a "
            "Cat Language."
        )

        model = ChatOpenAI()
        chain = prompt | model | SimpleJsonOutputParser()

        async for chunk in chain.astream({"topic": "colors"}):
            print("-")  # noqa: T201
            print(chunk, sep="", flush=True)  # noqa: T201
        ```
    """

    # The steps are broken into first, middle and last, solely for type checking
    # purposes. It allows specifying the `Input` on the first type, the `Output` of
    # the last type.
    first: Runnable[Input, Any]
    """시퀀스의 첫 번째 `Runnable`입니다."""
    middle: list[Runnable[Any, Any]] = Field(default_factory=list)
    """시퀀스의 중간 `Runnable`입니다."""
    last: Runnable[Any, Output]
    """시퀀스의 마지막 `Runnable`입니다."""

    def __init__(
        self,
        *steps: RunnableLike,
        name: str | None = None,
        first: Runnable[Any, Any] | None = None,
        middle: list[Runnable[Any, Any]] | None = None,
        last: Runnable[Any, Any] | None = None,
    ) -> None:
        """Create a new `RunnableSequence`.

        Args:
            steps: The steps to include in the sequence.
            name: The name of the `Runnable`.
            first: The first `Runnable` in the sequence.
            middle: The middle `Runnable` objects in the sequence.
            last: The last Runnable in the sequence.

        Raises:
            ValueError: If the sequence has less than 2 steps.
        """
        steps_flat: list[Runnable] = []
        if not steps and first is not None and last is not None:
            steps_flat = [first] + (middle or []) + [last]
        for step in steps:
            if isinstance(step, RunnableSequence):
                steps_flat.extend(step.steps)
            else:
                steps_flat.append(coerce_to_runnable(step))
        if len(steps_flat) < 2:
            msg = f"RunnableSequence must have at least 2 steps, got {len(steps_flat)}"
            raise ValueError(msg)
        super().__init__(
            first=steps_flat[0],
            middle=list(steps_flat[1:-1]),
            last=steps_flat[-1],
            name=name,
        )

    @classmethod
    @override
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "schema", "runnable"]`
        """
        return ["langchain", "schema", "runnable"]

    @property
    def steps(self) -> list[Runnable[Any, Any]]:
        """All the `Runnable`s that make up the sequence in order.

        Returns:
            A list of `Runnable`s.
        """
        return [self.first, *self.middle, self.last]

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        """이 클래스가 직렬화 가능하므로 True를 반환합니다."""
        return True

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @property
    @override
    def InputType(self) -> type[Input]:
        """`Runnable`의 입력 타입입니다."""
        return self.first.InputType

    @property
    @override
    def OutputType(self) -> type[Output]:
        """The type of the output of the `Runnable`."""
        return self.last.OutputType

    @override
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        """`Runnable`의 입력 스키마를 가져옵니다.

        Args:
            config: 사용할 config입니다.

        Returns:
            `Runnable`의 입력 스키마입니다.

        """
        return _seq_input_schema(self.steps, config)

    @override
    def get_output_schema(
        self, config: RunnableConfig | None = None
    ) -> type[BaseModel]:
        """`Runnable`의 출력 스키마를 가져옵니다.

        Args:
            config: 사용할 config입니다.

        Returns:
            `Runnable`의 출력 스키마입니다.

        """
        return _seq_output_schema(self.steps, config)

    @property
    @override
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        """`Runnable`의 config 스펙을 가져옵니다.

        Returns:
            `Runnable`의 config 스펙입니다.

        """
        # Import locally to prevent circular import
        return get_unique_config_specs(
            [spec for step in self.steps for spec in step.config_specs]
        )

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        """`Runnable`의 그래프 표현을 가져옵니다.

        Args:
            config: 사용할 config입니다.

        Returns:
            `Runnable`의 그래프 표현입니다.

        Raises:
            ValueError: `Runnable`에 첫 번째 또는 마지막 노드가 없는 경우 발생합니다.

        """
        # 순환 임포트를 방지하기 위해 로컬에서 임포트합니다
        from langchain_core.runnables.graph import Graph  # noqa: PLC0415

        graph = Graph()
        for step in self.steps:
            current_last_node = graph.last_node()
            step_graph = step.get_graph(config)
            if step is not self.first:
                step_graph.trim_first_node()
            if step is not self.last:
                step_graph.trim_last_node()
            step_first_node, _ = graph.extend(step_graph)
            if not step_first_node:
                msg = f"Runnable {step} has no first node"
                raise ValueError(msg)
            if current_last_node:
                graph.add_edge(current_last_node, step_first_node)

        return graph

    @override
    def __repr__(self) -> str:
        return "\n| ".join(
            repr(s) if i == 0 else indent_lines_after_first(repr(s), "| ")
            for i, s in enumerate(self.steps)
        )

    @override
    def __or__(
        self,
        other: Runnable[Any, Other]
        | Callable[[Iterator[Any]], Iterator[Other]]
        | Callable[[AsyncIterator[Any]], AsyncIterator[Other]]
        | Callable[[Any], Other]
        | Mapping[str, Runnable[Any, Other] | Callable[[Any], Other] | Any],
    ) -> RunnableSerializable[Input, Other]:
        if isinstance(other, RunnableSequence):
            return RunnableSequence(
                self.first,
                *self.middle,
                self.last,
                other.first,
                *other.middle,
                other.last,
                name=self.name or other.name,
            )
        return RunnableSequence(
            self.first,
            *self.middle,
            self.last,
            coerce_to_runnable(other),
            name=self.name,
        )

    @override
    def __ror__(
        self,
        other: Runnable[Other, Any]
        | Callable[[Iterator[Other]], Iterator[Any]]
        | Callable[[AsyncIterator[Other]], AsyncIterator[Any]]
        | Callable[[Other], Any]
        | Mapping[str, Runnable[Other, Any] | Callable[[Other], Any] | Any],
    ) -> RunnableSerializable[Other, Output]:
        if isinstance(other, RunnableSequence):
            return RunnableSequence(
                other.first,
                *other.middle,
                other.last,
                self.first,
                *self.middle,
                self.last,
                name=other.name or self.name,
            )
        return RunnableSequence(
            coerce_to_runnable(other),
            self.first,
            *self.middle,
            self.last,
            name=self.name,
        )

    @override
    def invoke(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Output:
        # 콜백과 컨텍스트를 설정합니다
        config = ensure_config(config)
        callback_manager = get_callback_manager_for_config(config)
        # 루트 실행을 시작합니다
        run_manager = callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        input_ = input

        # 모든 단계를 순서대로 호출합니다
        try:
            for i, step in enumerate(self.steps):
                # 각 단계를 자식 실행으로 표시합니다
                config = patch_config(
                    config, callbacks=run_manager.get_child(f"seq:step:{i + 1}")
                )
                with set_config_context(config) as context:
                    if i == 0:
                        input_ = context.run(step.invoke, input_, config, **kwargs)
                    else:
                        input_ = context.run(step.invoke, input_, config)
        # 루트 실행을 종료합니다
        except BaseException as e:
            run_manager.on_chain_error(e)
            raise
        else:
            run_manager.on_chain_end(input_)
            return cast("Output", input_)

    @override
    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Output:
        # 콜백과 컨텍스트를 설정합니다
        config = ensure_config(config)
        callback_manager = get_async_callback_manager_for_config(config)
        # 루트 실행을 시작합니다
        run_manager = await callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        input_ = input

        # 모든 단계를 순서대로 호출합니다
        try:
            for i, step in enumerate(self.steps):
                # 각 단계를 자식 실행으로 표시합니다
                config = patch_config(
                    config, callbacks=run_manager.get_child(f"seq:step:{i + 1}")
                )
                with set_config_context(config) as context:
                    if i == 0:
                        part = functools.partial(step.ainvoke, input_, config, **kwargs)
                    else:
                        part = functools.partial(step.ainvoke, input_, config)
                    input_ = await coro_with_context(part(), context, create_task=True)
            # 루트 실행을 종료합니다
        except BaseException as e:
            await run_manager.on_chain_error(e)
            raise
        else:
            await run_manager.on_chain_end(input_)
            return cast("Output", input_)

    @override
    def batch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        if not inputs:
            return []

        # 콜백과 컨텍스트를 설정합니다
        configs = get_config_list(config, len(inputs))
        callback_managers = [
            CallbackManager.configure(
                inheritable_callbacks=config.get("callbacks"),
                local_callbacks=None,
                verbose=False,
                inheritable_tags=config.get("tags"),
                local_tags=None,
                inheritable_metadata=config.get("metadata"),
                local_metadata=None,
            )
            for config in configs
        ]
        # 각 입력에 대해 하나씩 루트 실행을 시작합니다
        run_managers = [
            cm.on_chain_start(
                None,
                input_,
                name=config.get("run_name") or self.get_name(),
                run_id=config.pop("run_id", None),
            )
            for cm, input_, config in zip(
                callback_managers, inputs, configs, strict=False
            )
        ]

        # 호출합니다
        try:
            if return_exceptions:
                # 지금까지 실패한 입력(인덱스별)을 추적합니다
                # 입력이 실패한 경우 이 맵에 존재하며,
                # 값은 발생한 예외입니다.
                failed_inputs_map: dict[int, Exception] = {}
                for stepidx, step in enumerate(self.steps):
                    # 남은 입력의 원래 인덱스를 조합합니다
                    # (즉, 아직 실패하지 않은 입력들)
                    remaining_idxs = [
                        i for i in range(len(configs)) if i not in failed_inputs_map
                    ]
                    # 남은 입력에 대해 단계를 호출합니다
                    inputs = step.batch(
                        [
                            inp
                            for i, inp in zip(remaining_idxs, inputs, strict=False)
                            if i not in failed_inputs_map
                        ],
                        [
                            # 각 단계는 해당 루트 실행의 자식 실행입니다
                            patch_config(
                                config,
                                callbacks=rm.get_child(f"seq:step:{stepidx + 1}"),
                            )
                            for i, (rm, config) in enumerate(
                                zip(run_managers, configs, strict=False)
                            )
                            if i not in failed_inputs_map
                        ],
                        return_exceptions=return_exceptions,
                        **(kwargs if stepidx == 0 else {}),
                    )
                    # 입력이 실패한 경우 맵에 추가합니다
                    failed_inputs_map.update(
                        {
                            i: inp
                            for i, inp in zip(remaining_idxs, inputs, strict=False)
                            if isinstance(inp, Exception)
                        }
                    )
                    inputs = [inp for inp in inputs if not isinstance(inp, Exception)]
                    # 모든 입력이 실패한 경우 처리를 중지합니다
                    if len(failed_inputs_map) == len(configs):
                        break

                # 실패한 입력에 대한 Exception을 삽입하여 출력을 재조합합니다
                inputs_copy = inputs.copy()
                inputs = []
                for i in range(len(configs)):
                    if i in failed_inputs_map:
                        inputs.append(cast("Input", failed_inputs_map[i]))
                    else:
                        inputs.append(inputs_copy.pop(0))
            else:
                for i, step in enumerate(self.steps):
                    inputs = step.batch(
                        inputs,
                        [
                            # 각 단계는 해당 루트 실행의 자식 실행입니다
                            patch_config(
                                config, callbacks=rm.get_child(f"seq:step:{i + 1}")
                            )
                            for rm, config in zip(run_managers, configs, strict=False)
                        ],
                        return_exceptions=return_exceptions,
                        **(kwargs if i == 0 else {}),
                    )

        # 루트 실행을 종료합니다
        except BaseException as e:
            for rm in run_managers:
                rm.on_chain_error(e)
            if return_exceptions:
                return cast("list[Output]", [e for _ in inputs])
            raise
        else:
            first_exception: Exception | None = None
            for run_manager, out in zip(run_managers, inputs, strict=False):
                if isinstance(out, Exception):
                    first_exception = first_exception or out
                    run_manager.on_chain_error(out)
                else:
                    run_manager.on_chain_end(out)
            if return_exceptions or first_exception is None:
                return cast("list[Output]", inputs)
            raise first_exception

    @override
    async def abatch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        if not inputs:
            return []

        # 콜백과 컨텍스트를 설정합니다
        configs = get_config_list(config, len(inputs))
        callback_managers = [
            AsyncCallbackManager.configure(
                inheritable_callbacks=config.get("callbacks"),
                local_callbacks=None,
                verbose=False,
                inheritable_tags=config.get("tags"),
                local_tags=None,
                inheritable_metadata=config.get("metadata"),
                local_metadata=None,
            )
            for config in configs
        ]
        # 각 입력에 대해 하나씩 루트 실행을 시작합니다
        run_managers: list[AsyncCallbackManagerForChainRun] = await asyncio.gather(
            *(
                cm.on_chain_start(
                    None,
                    input_,
                    name=config.get("run_name") or self.get_name(),
                    run_id=config.pop("run_id", None),
                )
                for cm, input_, config in zip(
                    callback_managers, inputs, configs, strict=False
                )
            )
        )

        # 각 단계에서 .batch()를 호출합니다
        # 이는 LLM과 같은 Runnable 서브클래스의 배칭 최적화를 사용합니다
        try:
            if return_exceptions:
                # 지금까지 실패한 입력(인덱스별)을 추적합니다
                # 입력이 실패한 경우 이 맵에 존재하며,
                # 값은 발생한 예외입니다.
                failed_inputs_map: dict[int, Exception] = {}
                for stepidx, step in enumerate(self.steps):
                    # 남은 입력의 원래 인덱스를 조합합니다
                    # (즉, 아직 실패하지 않은 입력들)
                    remaining_idxs = [
                        i for i in range(len(configs)) if i not in failed_inputs_map
                    ]
                    # 남은 입력에 대해 단계를 호출합니다
                    inputs = await step.abatch(
                        [
                            inp
                            for i, inp in zip(remaining_idxs, inputs, strict=False)
                            if i not in failed_inputs_map
                        ],
                        [
                            # 각 단계는 해당 루트 실행의 자식 실행입니다
                            patch_config(
                                config,
                                callbacks=rm.get_child(f"seq:step:{stepidx + 1}"),
                            )
                            for i, (rm, config) in enumerate(
                                zip(run_managers, configs, strict=False)
                            )
                            if i not in failed_inputs_map
                        ],
                        return_exceptions=return_exceptions,
                        **(kwargs if stepidx == 0 else {}),
                    )
                    # 입력이 실패한 경우 맵에 추가합니다
                    failed_inputs_map.update(
                        {
                            i: inp
                            for i, inp in zip(remaining_idxs, inputs, strict=False)
                            if isinstance(inp, Exception)
                        }
                    )
                    inputs = [inp for inp in inputs if not isinstance(inp, Exception)]
                    # 모든 입력이 실패한 경우 처리를 중지합니다
                    if len(failed_inputs_map) == len(configs):
                        break

                # 실패한 입력에 대한 Exception을 삽입하여 출력을 재조합합니다
                inputs_copy = inputs.copy()
                inputs = []
                for i in range(len(configs)):
                    if i in failed_inputs_map:
                        inputs.append(cast("Input", failed_inputs_map[i]))
                    else:
                        inputs.append(inputs_copy.pop(0))
            else:
                for i, step in enumerate(self.steps):
                    inputs = await step.abatch(
                        inputs,
                        [
                            # 각 단계는 해당 루트 실행의 자식 실행입니다
                            patch_config(
                                config, callbacks=rm.get_child(f"seq:step:{i + 1}")
                            )
                            for rm, config in zip(run_managers, configs, strict=False)
                        ],
                        return_exceptions=return_exceptions,
                        **(kwargs if i == 0 else {}),
                    )
        # 루트 실행을 종료합니다
        except BaseException as e:
            await asyncio.gather(*(rm.on_chain_error(e) for rm in run_managers))
            if return_exceptions:
                return cast("list[Output]", [e for _ in inputs])
            raise
        else:
            first_exception: Exception | None = None
            coros: list[Awaitable[None]] = []
            for run_manager, out in zip(run_managers, inputs, strict=False):
                if isinstance(out, Exception):
                    first_exception = first_exception or out
                    coros.append(run_manager.on_chain_error(out))
                else:
                    coros.append(run_manager.on_chain_end(out))
            await asyncio.gather(*coros)
            if return_exceptions or first_exception is None:
                return cast("list[Output]", inputs)
            raise first_exception

    def _transform(
        self,
        inputs: Iterator[Input],
        run_manager: CallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Iterator[Output]:
        steps = [self.first, *self.middle, self.last]
        # 각 단계의 입력 스트림을 다음 단계로 변환합니다
        # 입력 스트림 변환을 기본적으로 지원하지 않는 단계는
        # 모든 입력이 사용 가능할 때까지 메모리에 버퍼링한 후 출력을 내보내기 시작합니다
        final_pipeline = cast("Iterator[Output]", inputs)
        for idx, step in enumerate(steps):
            config = patch_config(
                config, callbacks=run_manager.get_child(f"seq:step:{idx + 1}")
            )
            if idx == 0:
                final_pipeline = step.transform(final_pipeline, config, **kwargs)
            else:
                final_pipeline = step.transform(final_pipeline, config)

        yield from final_pipeline

    async def _atransform(
        self,
        inputs: AsyncIterator[Input],
        run_manager: AsyncCallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        steps = [self.first, *self.middle, self.last]
        # 마지막 단계를 스트리밍합니다
        # 각 단계의 입력 스트림을 다음 단계로 변환합니다
        # 입력 스트림 변환을 기본적으로 지원하지 않는 단계는
        # 모든 입력이 사용 가능할 때까지 메모리에 버퍼링한 후 출력을 내보내기 시작합니다
        final_pipeline = cast("AsyncIterator[Output]", inputs)
        for idx, step in enumerate(steps):
            config = patch_config(
                config,
                callbacks=run_manager.get_child(f"seq:step:{idx + 1}"),
            )
            if idx == 0:
                final_pipeline = step.atransform(final_pipeline, config, **kwargs)
            else:
                final_pipeline = step.atransform(final_pipeline, config)
        async for output in final_pipeline:
            yield output

    @override
    def transform(
        self,
        input: Iterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        yield from self._transform_stream_with_config(
            input,
            self._transform,
            patch_config(config, run_name=(config or {}).get("run_name") or self.name),
            **kwargs,
        )

    @override
    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        yield from self.transform(iter([input]), config, **kwargs)

    @override
    async def atransform(
        self,
        input: AsyncIterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        async for chunk in self._atransform_stream_with_config(
            input,
            self._atransform,
            patch_config(config, run_name=(config or {}).get("run_name") or self.name),
            **kwargs,
        ):
            yield chunk

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        async def input_aiter() -> AsyncIterator[Input]:
            yield input

        async for chunk in self.atransform(input_aiter(), config, **kwargs):
            yield chunk


class RunnableParallel(RunnableSerializable[Input, dict[str, Any]]):
    """`Runnable`의 매핑을 병렬로 실행하는 Runnable입니다.

    출력의 매핑을 반환합니다.

    `RunnableParallel`은 `RunnableSequence`와 함께 LCEL의 두 가지 주요 조합 기본 요소 중
    하나입니다. `Runnable`을 동시에 호출하며, 각각에 동일한 입력을 제공합니다.

    `RunnableParallel`은 직접 인스턴스화하거나 시퀀스 내에서 dict 리터럴을 사용하여
    만들 수 있습니다.

    다음은 `RunnableParallel`의 사용을 보여주기 위해 함수를 사용하는 간단한 예제입니다:

        ```python
        from langchain_core.runnables import RunnableLambda


        def add_one(x: int) -> int:
            return x + 1


        def mul_two(x: int) -> int:
            return x * 2


        def mul_three(x: int) -> int:
            return x * 3


        runnable_1 = RunnableLambda(add_one)
        runnable_2 = RunnableLambda(mul_two)
        runnable_3 = RunnableLambda(mul_three)

        sequence = runnable_1 | {  # this dict is coerced to a RunnableParallel
            "mul_two": runnable_2,
            "mul_three": runnable_3,
        }
        # Or equivalently:
        # sequence = runnable_1 | RunnableParallel(
        #     {"mul_two": runnable_2, "mul_three": runnable_3}
        # )
        # Also equivalently:
        # sequence = runnable_1 | RunnableParallel(
        #     mul_two=runnable_2,
        #     mul_three=runnable_3,
        # )

        sequence.invoke(1)
        await sequence.ainvoke(1)

        sequence.batch([1, 2, 3])
        await sequence.abatch([1, 2, 3])
        ```

    `RunnableParallel`을 사용하면 `Runnable`을 병렬로 쉽게 실행할 수 있습니다. 아래 예제에서는
    두 개의 다른 `Runnable` 객체에서 동시에 출력을 스트리밍합니다:

        ```python
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnableParallel
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI()
        joke_chain = (
            ChatPromptTemplate.from_template("tell me a joke about {topic}") | model
        )
        poem_chain = (
            ChatPromptTemplate.from_template("write a 2-line poem about {topic}")
            | model
        )

        runnable = RunnableParallel(joke=joke_chain, poem=poem_chain)

        # Display stream
        output = {key: "" for key, _ in runnable.output_schema()}
        for chunk in runnable.stream({"topic": "bear"}):
            for key in chunk:
                output[key] = output[key] + chunk[key].content
            print(output)  # noqa: T201
        ```
    """

    steps__: Mapping[str, Runnable[Input, Any]]

    def __init__(
        self,
        steps__: Mapping[
            str,
            Runnable[Input, Any]
            | Callable[[Input], Any]
            | Mapping[str, Runnable[Input, Any] | Callable[[Input], Any]],
        ]
        | None = None,
        **kwargs: Runnable[Input, Any]
        | Callable[[Input], Any]
        | Mapping[str, Runnable[Input, Any] | Callable[[Input], Any]],
    ) -> None:
        """`RunnableParallel`을 생성합니다.

        Args:
            steps__: 포함할 단계입니다.
            **kwargs: 포함할 추가 단계입니다.

        """
        merged = {**steps__} if steps__ is not None else {}
        merged.update(kwargs)
        super().__init__(
            steps__={key: coerce_to_runnable(r) for key, r in merged.items()}
        )

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        """이 클래스가 직렬화 가능하므로 True를 반환합니다."""
        return True

    @classmethod
    @override
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "schema", "runnable"]`
        """
        return ["langchain", "schema", "runnable"]

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @override
    def get_name(self, suffix: str | None = None, *, name: str | None = None) -> str:
        """`Runnable`의 이름을 가져옵니다.

        Args:
            suffix: 사용할 접미사입니다.
            name: 사용할 이름입니다.

        Returns:
            `Runnable`의 이름입니다.

        """
        name = name or self.name or f"RunnableParallel<{','.join(self.steps__.keys())}>"
        return super().get_name(suffix, name=name)

    @property
    @override
    def InputType(self) -> Any:
        """`Runnable`의 입력 타입입니다."""
        for step in self.steps__.values():
            if step.InputType:
                return step.InputType

        return Any

    @override
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        """`Runnable`의 입력 스키마를 가져옵니다.

        Args:
            config: 사용할 config입니다.

        Returns:
            `Runnable`의 입력 스키마입니다.

        """
        if all(
            s.get_input_schema(config).model_json_schema().get("type", "object")
            == "object"
            for s in self.steps__.values()
        ):
            # 이것은 정확하지만, pydantic 타이핑/mypy는 그렇게 생각하지 않습니다.
            return create_model_v2(
                self.get_name("Input"),
                field_definitions={
                    k: (v.annotation, v.default)
                    for step in self.steps__.values()
                    for k, v in step.get_input_schema(config).model_fields.items()
                    if k != "__root__"
                },
            )

        return super().get_input_schema(config)

    @override
    def get_output_schema(
        self, config: RunnableConfig | None = None
    ) -> type[BaseModel]:
        """`Runnable`의 출력 스키마를 가져옵니다.

        Args:
            config: 사용할 config입니다.

        Returns:
            `Runnable`의 출력 스키마입니다.

        """
        fields = {k: (v.OutputType, ...) for k, v in self.steps__.items()}
        return create_model_v2(self.get_name("Output"), field_definitions=fields)

    @property
    @override
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        """`Runnable`의 config 스펙을 가져옵니다.

        Returns:
            `Runnable`의 config 스펙입니다.

        """
        return get_unique_config_specs(
            spec for step in self.steps__.values() for spec in step.config_specs
        )

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        """`Runnable`의 그래프 표현을 가져옵니다.

        Args:
            config: 사용할 config입니다.

        Returns:
            `Runnable`의 그래프 표현입니다.

        Raises:
            ValueError: `Runnable`에 첫 번째 또는 마지막 노드가 없는 경우 발생합니다.

        """
        # 순환 임포트를 방지하기 위해 로컬에서 임포트합니다
        from langchain_core.runnables.graph import Graph  # noqa: PLC0415

        graph = Graph()
        input_node = graph.add_node(self.get_input_schema(config))
        output_node = graph.add_node(self.get_output_schema(config))
        for step in self.steps__.values():
            step_graph = step.get_graph()
            step_graph.trim_first_node()
            step_graph.trim_last_node()
            if not step_graph:
                graph.add_edge(input_node, output_node)
            else:
                step_first_node, step_last_node = graph.extend(step_graph)
                if not step_first_node:
                    msg = f"Runnable {step} has no first node"
                    raise ValueError(msg)
                if not step_last_node:
                    msg = f"Runnable {step} has no last node"
                    raise ValueError(msg)
                graph.add_edge(input_node, step_first_node)
                graph.add_edge(step_last_node, output_node)

        return graph

    @override
    def __repr__(self) -> str:
        map_for_repr = ",\n  ".join(
            f"{k}: {indent_lines_after_first(repr(v), '  ' + k + ': ')}"
            for k, v in self.steps__.items()
        )
        return "{\n  " + map_for_repr + "\n}"

    @override
    def invoke(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        # 콜백을 설정합니다
        config = ensure_config(config)
        callback_manager = CallbackManager.configure(
            inheritable_callbacks=config.get("callbacks"),
            local_callbacks=None,
            verbose=False,
            inheritable_tags=config.get("tags"),
            local_tags=None,
            inheritable_metadata=config.get("metadata"),
            local_metadata=None,
        )
        # 루트 실행을 시작합니다
        run_manager = callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )

        def _invoke_step(
            step: Runnable[Input, Any], input_: Input, config: RunnableConfig, key: str
        ) -> Any:
            child_config = patch_config(
                config,
                # 각 단계를 자식 실행으로 표시합니다
                callbacks=run_manager.get_child(f"map:key:{key}"),
            )
            with set_config_context(child_config) as context:
                return context.run(
                    step.invoke,
                    input_,
                    child_config,
                )

        # 모든 단계의 결과를 수집합니다
        try:
            # invoke() 중에 호출자가 단계를 변경하는 문제를 방지하기 위해 복사합니다
            steps = dict(self.steps__)

            with get_executor_for_config(config) as executor:
                futures = [
                    executor.submit(_invoke_step, step, input, config, key)
                    for key, step in steps.items()
                ]
                output = {
                    key: future.result()
                    for key, future in zip(steps, futures, strict=False)
                }
        # finish the root run
        except BaseException as e:
            run_manager.on_chain_error(e)
            raise
        else:
            run_manager.on_chain_end(output)
            return output

    @override
    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> dict[str, Any]:
        # 콜백을 설정합니다
        config = ensure_config(config)
        callback_manager = get_async_callback_manager_for_config(config)
        # 루트 실행을 시작합니다
        run_manager = await callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )

        async def _ainvoke_step(
            step: Runnable[Input, Any], input_: Input, config: RunnableConfig, key: str
        ) -> Any:
            child_config = patch_config(
                config,
                callbacks=run_manager.get_child(f"map:key:{key}"),
            )
            with set_config_context(child_config) as context:
                return await coro_with_context(
                    step.ainvoke(input_, child_config), context, create_task=True
                )

        # 모든 단계의 결과를 수집합니다
        try:
            # invoke() 중에 호출자가 단계를 변경하는 문제를 방지하기 위해 복사합니다
            steps = dict(self.steps__)
            results = await asyncio.gather(
                *(
                    _ainvoke_step(
                        step,
                        input,
                        # 각 단계를 자식 실행으로 표시합니다
                        config,
                        key,
                    )
                    for key, step in steps.items()
                )
            )
            output = dict(zip(steps, results, strict=False))
        # finish the root run
        except BaseException as e:
            await run_manager.on_chain_error(e)
            raise
        else:
            await run_manager.on_chain_end(output)
            return output

    def _transform(
        self,
        inputs: Iterator[Input],
        run_manager: CallbackManagerForChainRun,
        config: RunnableConfig,
    ) -> Iterator[AddableDict]:
        # 진행 중 변경 사항을 무시하기 위해 단계를 얕은 복사합니다
        steps = dict(self.steps__)
        # 각 단계는 입력 이터레이터의 복사본을 받으며,
        # 이는 별도의 스레드에서 병렬로 소비됩니다.
        input_copies = list(safetee(inputs, len(steps), lock=threading.Lock()))
        with get_executor_for_config(config) as executor:
            # 각 단계에 대한 transform() 생성기를 생성합니다
            named_generators = [
                (
                    name,
                    step.transform(
                        input_copies.pop(),
                        patch_config(
                            config, callbacks=run_manager.get_child(f"map:key:{name}")
                        ),
                    ),
                )
                for name, step in steps.items()
            ]
            # 각 생성기의 첫 번째 반복을 시작합니다
            futures = {
                executor.submit(next, generator): (step_name, generator)
                for step_name, generator in named_generators
            }
            # 사용 가능해지면 각각에서 청크를 생성하고,
            # 이를 생성한 생성기의 다음 반복을 시작합니다.
            # 모든 생성기가 소진되면 중지합니다.
            while futures:
                completed_futures, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed_futures:
                    (step_name, generator) = futures.pop(future)
                    try:
                        chunk = AddableDict({step_name: future.result()})
                        yield chunk
                        futures[executor.submit(next, generator)] = (
                            step_name,
                            generator,
                        )
                    except StopIteration:
                        pass

    @override
    def transform(
        self,
        input: Iterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        yield from self._transform_stream_with_config(
            input, self._transform, config, **kwargs
        )

    @override
    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[dict[str, Any]]:
        yield from self.transform(iter([input]), config)

    async def _atransform(
        self,
        inputs: AsyncIterator[Input],
        run_manager: AsyncCallbackManagerForChainRun,
        config: RunnableConfig,
    ) -> AsyncIterator[AddableDict]:
        # 진행 중 변경 사항을 무시하기 위해 단계를 얕은 복사합니다
        steps = dict(self.steps__)
        # 각 단계는 입력 이터레이터의 복사본을 받으며,
        # 이는 별도의 스레드에서 병렬로 소비됩니다.
        input_copies = list(atee(inputs, len(steps), lock=asyncio.Lock()))
        # Create the transform() generator for each step
        named_generators = [
            (
                name,
                step.atransform(
                    input_copies.pop(),
                    patch_config(
                        config, callbacks=run_manager.get_child(f"map:key:{name}")
                    ),
                ),
            )
            for name, step in steps.items()
        ]

        # 린터를 만족시키기 위해 코루틴으로 래핑합니다
        async def get_next_chunk(generator: AsyncIterator) -> Output | None:
            return await py_anext(generator)

        # Start the first iteration of each generator
        tasks = {
            asyncio.create_task(get_next_chunk(generator)): (step_name, generator)
            for step_name, generator in named_generators
        }
        # 사용 가능해지면 각각에서 청크를 생성하고,
        # 이를 생성한 생성기의 다음 반복을 시작합니다.
        # 모든 생성기가 소진되면 중지합니다.
        while tasks:
            completed_tasks, _ = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            for task in completed_tasks:
                (step_name, generator) = tasks.pop(task)
                try:
                    chunk = AddableDict({step_name: task.result()})
                    yield chunk
                    new_task = asyncio.create_task(get_next_chunk(generator))
                    tasks[new_task] = (step_name, generator)
                except StopAsyncIteration:
                    pass

    @override
    async def atransform(
        self,
        input: AsyncIterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        async for chunk in self._atransform_stream_with_config(
            input, self._atransform, config, **kwargs
        ):
            yield chunk

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[dict[str, Any]]:
        async def input_aiter() -> AsyncIterator[Input]:
            yield input

        async for chunk in self.atransform(input_aiter(), config):
            yield chunk


# 두 이름 모두 지원합니다
RunnableMap = RunnableParallel


class RunnableGenerator(Runnable[Input, Output]):
    """`Runnable` that runs a generator function.

    `RunnableGenerator`s can be instantiated directly or by using a generator within
    a sequence.

    `RunnableGenerator`s can be used to implement custom behavior, such as custom
    output parsers, while preserving streaming capabilities. Given a generator function
    with a signature `Iterator[A] -> Iterator[B]`, wrapping it in a
    `RunnableGenerator` allows it to emit output chunks as soon as they are streamed
    in from the previous step.

    !!! note
        If a generator function has a `signature A -> Iterator[B]`, such that it
        requires its input from the previous step to be completed before emitting chunks
        (e.g., most LLMs need the entire prompt available to start generating), it can
        instead be wrapped in a `RunnableLambda`.

    Here is an example to show the basic mechanics of a `RunnableGenerator`:

        ```python
        from typing import Any, AsyncIterator, Iterator

        from langchain_core.runnables import RunnableGenerator


        def gen(input: Iterator[Any]) -> Iterator[str]:
            for token in ["Have", " a", " nice", " day"]:
                yield token


        runnable = RunnableGenerator(gen)
        runnable.invoke(None)  # "Have a nice day"
        list(runnable.stream(None))  # ["Have", " a", " nice", " day"]
        runnable.batch([None, None])  # ["Have a nice day", "Have a nice day"]


        # Async version:
        async def agen(input: AsyncIterator[Any]) -> AsyncIterator[str]:
            for token in ["Have", " a", " nice", " day"]:
                yield token


        runnable = RunnableGenerator(agen)
        await runnable.ainvoke(None)  # "Have a nice day"
        [p async for p in runnable.astream(None)]  # ["Have", " a", " nice", " day"]
        ```

    `RunnableGenerator` makes it easy to implement custom behavior within a streaming
    context. Below we show an example:

        ```python
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnableGenerator, RunnableLambda
        from langchain_openai import ChatOpenAI
        from langchain_core.output_parsers import StrOutputParser


        model = ChatOpenAI()
        chant_chain = (
            ChatPromptTemplate.from_template("Give me a 3 word chant about {topic}")
            | model
            | StrOutputParser()
        )


        def character_generator(input: Iterator[str]) -> Iterator[str]:
            for token in input:
                if "," in token or "." in token:
                    yield "👏" + token
                else:
                    yield token


        runnable = chant_chain | character_generator
        assert type(runnable.last) is RunnableGenerator
        "".join(runnable.stream({"topic": "waste"}))  # Reduce👏, Reuse👏, Recycle👏.


        # Note that RunnableLambda can be used to delay streaming of one step in a
        # sequence until the previous step is finished:
        def reverse_generator(input: str) -> Iterator[str]:
            # Yield characters of input in reverse order.
            for character in input[::-1]:
                yield character


        runnable = chant_chain | RunnableLambda(reverse_generator)
        "".join(runnable.stream({"topic": "waste"}))  # ".elcycer ,esuer ,ecudeR"
        ```
    """

    def __init__(
        self,
        transform: Callable[[Iterator[Input]], Iterator[Output]]
        | Callable[[AsyncIterator[Input]], AsyncIterator[Output]],
        atransform: Callable[[AsyncIterator[Input]], AsyncIterator[Output]]
        | None = None,
        *,
        name: str | None = None,
    ) -> None:
        """`RunnableGenerator`를 초기화합니다.

        Args:
            transform: 변환 함수입니다.
            atransform: 비동기 변환 함수입니다.
            name: `Runnable`의 이름입니다.

        Raises:
            TypeError: 변환이 생성기 함수가 아닌 경우 발생합니다.

        """
        if atransform is not None:
            self._atransform = atransform
            func_for_name: Callable = atransform

        if is_async_generator(transform):
            self._atransform = transform
            func_for_name = transform
        elif inspect.isgeneratorfunction(transform):
            self._transform = transform
            func_for_name = transform
        else:
            msg = (
                "Expected a generator function type for `transform`."
                f"Instead got an unsupported type: {type(transform)}"
            )
            raise TypeError(msg)

        try:
            self.name = name or func_for_name.__name__
        except AttributeError:
            self.name = "RunnableGenerator"

    @property
    @override
    def InputType(self) -> Any:
        func = getattr(self, "_transform", None) or self._atransform
        try:
            params = inspect.signature(func).parameters
            first_param = next(iter(params.values()), None)
            if first_param and first_param.annotation != inspect.Parameter.empty:
                return getattr(first_param.annotation, "__args__", (Any,))[0]
        except ValueError:
            pass
        return Any

    @override
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        # 기본 구현을 재정의합니다.
        # runnable generator의 경우 모델을 생성할 때
        # 기본 함수의 모듈을 제공해야 합니다.
        root_type = self.InputType

        func = getattr(self, "_transform", None) or self._atransform
        module = getattr(func, "__module__", None)

        if (
            inspect.isclass(root_type)
            and not isinstance(root_type, GenericAlias)
            and issubclass(root_type, BaseModel)
        ):
            return root_type

        return create_model_v2(
            self.get_name("Input"),
            root=root_type,
            # 스키마를 생성하려면 기본 함수가 정의된
            # 모듈을 제공해야 합니다.
            # 이를 통해 pydantic이 타입 어노테이션을 적절하게 해결할 수 있습니다.
            module_name=module,
        )

    @property
    @override
    def OutputType(self) -> Any:
        func = getattr(self, "_transform", None) or self._atransform
        try:
            sig = inspect.signature(func)
            return (
                getattr(sig.return_annotation, "__args__", (Any,))[0]
                if sig.return_annotation != inspect.Signature.empty
                else Any
            )
        except ValueError:
            return Any

    @override
    def get_output_schema(
        self, config: RunnableConfig | None = None
    ) -> type[BaseModel]:
        # 기본 구현을 재정의합니다.
        # runnable generator의 경우 모델을 생성할 때
        # 기본 함수의 모듈을 제공해야 합니다.
        root_type = self.OutputType
        func = getattr(self, "_transform", None) or self._atransform
        module = getattr(func, "__module__", None)

        if (
            inspect.isclass(root_type)
            and not isinstance(root_type, GenericAlias)
            and issubclass(root_type, BaseModel)
        ):
            return root_type

        return create_model_v2(
            self.get_name("Output"),
            root=root_type,
            # 스키마를 생성하려면 기본 함수가 정의된
            # 모듈을 제공해야 합니다.
            # 이를 통해 pydantic이 타입 어노테이션을 적절하게 해결할 수 있습니다.
            module_name=module,
        )

    @override
    def __eq__(self, other: object) -> bool:
        if isinstance(other, RunnableGenerator):
            if hasattr(self, "_transform") and hasattr(other, "_transform"):
                return self._transform == other._transform
            if hasattr(self, "_atransform") and hasattr(other, "_atransform"):
                return self._atransform == other._atransform
            return False
        return False

    __hash__ = None  # type: ignore[assignment]

    @override
    def __repr__(self) -> str:
        return f"RunnableGenerator({self.name})"

    @override
    def transform(
        self,
        input: Iterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[Output]:
        if not hasattr(self, "_transform"):
            msg = f"{self!r} only supports async methods."
            raise NotImplementedError(msg)
        return self._transform_stream_with_config(
            input,
            self._transform,  # type: ignore[arg-type]
            config,
            **kwargs,
        )

    @override
    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[Output]:
        return self.transform(iter([input]), config, **kwargs)

    @override
    def invoke(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Output:
        final: Output | None = None
        for output in self.stream(input, config, **kwargs):
            final = output if final is None else final + output  # type: ignore[operator]
        return cast("Output", final)

    @override
    def atransform(
        self,
        input: AsyncIterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        if not hasattr(self, "_atransform"):
            msg = f"{self!r} only supports sync methods."
            raise NotImplementedError(msg)

        return self._atransform_stream_with_config(
            input, self._atransform, config, **kwargs
        )

    @override
    def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        async def input_aiter() -> AsyncIterator[Input]:
            yield input

        return self.atransform(input_aiter(), config, **kwargs)

    @override
    async def ainvoke(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Output:
        final: Output | None = None
        async for output in self.astream(input, config, **kwargs):
            final = output if final is None else final + output  # type: ignore[operator]
        return cast("Output", final)


class RunnableLambda(Runnable[Input, Output]):
    """`RunnableLambda` converts a python callable into a `Runnable`.

    Wrapping a callable in a `RunnableLambda` makes the callable usable
    within either a sync or async context.

    `RunnableLambda` can be composed as any other `Runnable` and provides
    seamless integration with LangChain tracing.

    `RunnableLambda` is best suited for code that does not need to support
    streaming. If you need to support streaming (i.e., be able to operate
    on chunks of inputs and yield chunks of outputs), use `RunnableGenerator`
    instead.

    Note that if a `RunnableLambda` returns an instance of `Runnable`, that
    instance is invoked (or streamed) during execution.

    Examples:
        ```python
        # This is a RunnableLambda
        from langchain_core.runnables import RunnableLambda


        def add_one(x: int) -> int:
            return x + 1


        runnable = RunnableLambda(add_one)

        runnable.invoke(1)  # returns 2
        runnable.batch([1, 2, 3])  # returns [2, 3, 4]

        # Async is supported by default by delegating to the sync implementation
        await runnable.ainvoke(1)  # returns 2
        await runnable.abatch([1, 2, 3])  # returns [2, 3, 4]


        # Alternatively, can provide both synd and sync implementations
        async def add_one_async(x: int) -> int:
            return x + 1


        runnable = RunnableLambda(add_one, afunc=add_one_async)
        runnable.invoke(1)  # Uses add_one
        await runnable.ainvoke(1)  # Uses add_one_async
        ```
    """

    def __init__(
        self,
        func: Callable[[Input], Iterator[Output]]
        | Callable[[Input], Runnable[Input, Output]]
        | Callable[[Input], Output]
        | Callable[[Input, RunnableConfig], Output]
        | Callable[[Input, CallbackManagerForChainRun], Output]
        | Callable[[Input, CallbackManagerForChainRun, RunnableConfig], Output]
        | Callable[[Input], Awaitable[Output]]
        | Callable[[Input], AsyncIterator[Output]]
        | Callable[[Input, RunnableConfig], Awaitable[Output]]
        | Callable[[Input, AsyncCallbackManagerForChainRun], Awaitable[Output]]
        | Callable[
            [Input, AsyncCallbackManagerForChainRun, RunnableConfig], Awaitable[Output]
        ],
        afunc: Callable[[Input], Awaitable[Output]]
        | Callable[[Input], AsyncIterator[Output]]
        | Callable[[Input, RunnableConfig], Awaitable[Output]]
        | Callable[[Input, AsyncCallbackManagerForChainRun], Awaitable[Output]]
        | Callable[
            [Input, AsyncCallbackManagerForChainRun, RunnableConfig], Awaitable[Output]
        ]
        | None = None,
        name: str | None = None,
    ) -> None:
        """호출 가능 객체, 비동기 호출 가능 객체 또는 둘 다에서 `RunnableLambda`를 생성합니다.

        동기 및 비동기 실행을 위한 효율적인 구현을 제공할 수 있도록
        동기 및 비동기 변형을 모두 허용합니다.

        Args:
            func: 동기 또는 비동기 호출 가능 객체입니다.
            afunc: 입력을 받아 출력을 반환하는 비동기 호출 가능 객체입니다.

            name: `Runnable`의 이름입니다.

        Raises:
            TypeError: `func`가 호출 가능 타입이 아닌 경우 발생합니다.
            TypeError: `func`와 `afunc`가 모두 제공된 경우 발생합니다.

        """
        if afunc is not None:
            self.afunc = afunc
            func_for_name: Callable = afunc

        if is_async_callable(func) or is_async_generator(func):
            if afunc is not None:
                msg = (
                    "Func was provided as a coroutine function, but afunc was "
                    "also provided. If providing both, func should be a regular "
                    "function to avoid ambiguity."
                )
                raise TypeError(msg)
            self.afunc = func
            func_for_name = func
        elif callable(func):
            self.func = cast("Callable[[Input], Output]", func)
            func_for_name = func
        else:
            msg = (
                "Expected a callable type for `func`."
                f"Instead got an unsupported type: {type(func)}"
            )
            raise TypeError(msg)

        try:
            if name is not None:
                self.name = name
            elif func_for_name.__name__ != "<lambda>":
                self.name = func_for_name.__name__
        except AttributeError:
            pass

        self._repr: str | None = None

    @property
    @override
    def InputType(self) -> Any:
        """The type of the input to this `Runnable`."""
        func = getattr(self, "func", None) or self.afunc
        try:
            params = inspect.signature(func).parameters
            first_param = next(iter(params.values()), None)
            if first_param and first_param.annotation != inspect.Parameter.empty:
                return first_param.annotation
        except ValueError:
            pass
        return Any

    @override
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        """이 `Runnable`의 입력에 대한 Pydantic 스키마입니다.

        Args:
            config: 사용할 config입니다.

        Returns:
            이 `Runnable`의 입력 스키마입니다.

        """
        func = getattr(self, "func", None) or self.afunc

        if isinstance(func, itemgetter):
            # 이것은 끔찍하지만, itemgetter 객체에서 _items에
            # 접근할 수 없으므로 repr을 파싱해야 합니다
            items = str(func).replace("operator.itemgetter(", "")[:-1].split(", ")
            if all(
                item[0] == "'" and item[-1] == "'" and len(item) > 2 for item in items
            ):
                fields = {item[1:-1]: (Any, ...) for item in items}
                # dict입니다, lol
                return create_model_v2(self.get_name("Input"), field_definitions=fields)
            module = getattr(func, "__module__", None)
            return create_model_v2(
                self.get_name("Input"),
                root=list[Any],
                # To create the schema, we need to provide the module
                # where the underlying function is defined.
                # This allows pydantic to resolve type annotations appropriately.
                module_name=module,
            )

        if self.InputType != Any:
            return super().get_input_schema(config)

        if dict_keys := get_function_first_arg_dict_keys(func):
            return create_model_v2(
                self.get_name("Input"),
                field_definitions=dict.fromkeys(dict_keys, (Any, ...)),
            )

        return super().get_input_schema(config)

    @property
    @override
    def OutputType(self) -> Any:
        """타입 어노테이션으로서 이 `Runnable`의 출력 타입입니다.

        Returns:
            이 `Runnable`의 출력 타입입니다.

        """
        func = getattr(self, "func", None) or self.afunc
        try:
            sig = inspect.signature(func)
            if sig.return_annotation != inspect.Signature.empty:
                # 이터레이터 타입을 언래핑합니다
                if getattr(sig.return_annotation, "__origin__", None) in {
                    collections.abc.Iterator,
                    collections.abc.AsyncIterator,
                }:
                    return getattr(sig.return_annotation, "__args__", (Any,))[0]
                return sig.return_annotation
        except ValueError:
            pass
        return Any

    @override
    def get_output_schema(
        self, config: RunnableConfig | None = None
    ) -> type[BaseModel]:
        # 기본 구현을 재정의합니다.
        # runnable lambda의 경우 모델을 생성할 때
        # 기본 함수의 모듈을 제공해야 합니다.
        root_type = self.OutputType
        func = getattr(self, "func", None) or self.afunc
        module = getattr(func, "__module__", None)

        if (
            inspect.isclass(root_type)
            and not isinstance(root_type, GenericAlias)
            and issubclass(root_type, BaseModel)
        ):
            return root_type

        return create_model_v2(
            self.get_name("Output"),
            root=root_type,
            # 스키마를 생성하려면 기본 함수가 정의된
            # 모듈을 제공해야 합니다.
            # 이를 통해 pydantic이 타입 어노테이션을 적절하게 해결할 수 있습니다.
            module_name=module,
        )

    @functools.cached_property
    def deps(self) -> list[Runnable]:
        """이 `Runnable`의 의존성입니다.

        Returns:
            이 `Runnable`의 의존성입니다. 함수에 `Runnable`인 nonlocal
            변수가 있는 경우 의존성으로 간주됩니다.

        """
        if hasattr(self, "func"):
            objects = get_function_nonlocals(self.func)
        elif hasattr(self, "afunc"):
            objects = get_function_nonlocals(self.afunc)
        else:
            objects = []

        deps: list[Runnable] = []
        for obj in objects:
            if isinstance(obj, Runnable):
                deps.append(obj)
            elif isinstance(getattr(obj, "__self__", None), Runnable):
                deps.append(obj.__self__)
        return deps

    @property
    @override
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        return get_unique_config_specs(
            spec for dep in self.deps for spec in dep.config_specs
        )

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        if deps := self.deps:
            # Import locally to prevent circular import
            from langchain_core.runnables.graph import Graph  # noqa: PLC0415

            graph = Graph()
            input_node = graph.add_node(self.get_input_schema(config))
            output_node = graph.add_node(self.get_output_schema(config))
            for dep in deps:
                dep_graph = dep.get_graph()
                dep_graph.trim_first_node()
                dep_graph.trim_last_node()
                if not dep_graph:
                    graph.add_edge(input_node, output_node)
                else:
                    dep_first_node, dep_last_node = graph.extend(dep_graph)
                    if not dep_first_node:
                        msg = f"Runnable {dep} has no first node"
                        raise ValueError(msg)
                    if not dep_last_node:
                        msg = f"Runnable {dep} has no last node"
                        raise ValueError(msg)
                    graph.add_edge(input_node, dep_first_node)
                    graph.add_edge(dep_last_node, output_node)
        else:
            graph = super().get_graph(config)

        return graph

    @override
    def __eq__(self, other: object) -> bool:
        if isinstance(other, RunnableLambda):
            if hasattr(self, "func") and hasattr(other, "func"):
                return self.func == other.func
            if hasattr(self, "afunc") and hasattr(other, "afunc"):
                return self.afunc == other.afunc
            return False
        return False

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        """이 `Runnable`의 문자열 표현을 반환합니다."""
        if self._repr is None:
            if hasattr(self, "func") and isinstance(self.func, itemgetter):
                self._repr = f"RunnableLambda({str(self.func)[len('operator.') :]})"
            elif hasattr(self, "func"):
                self._repr = f"RunnableLambda({get_lambda_source(self.func) or '...'})"
            elif hasattr(self, "afunc"):
                self._repr = (
                    f"RunnableLambda(afunc={get_lambda_source(self.afunc) or '...'})"
                )
            else:
                self._repr = "RunnableLambda(...)"
        return self._repr

    def _invoke(
        self,
        input_: Input,
        run_manager: CallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Output:
        if inspect.isgeneratorfunction(self.func):
            output: Output | None = None
            for chunk in call_func_with_variable_args(
                cast("Callable[[Input], Iterator[Output]]", self.func),
                input_,
                config,
                run_manager,
                **kwargs,
            ):
                if output is None:
                    output = chunk
                else:
                    try:
                        output = output + chunk  # type: ignore[operator]
                    except TypeError:
                        output = chunk
        else:
            output = call_func_with_variable_args(
                self.func, input_, config, run_manager, **kwargs
            )
        # 출력이 Runnable인 경우 호출합니다
        if isinstance(output, Runnable):
            recursion_limit = config["recursion_limit"]
            if recursion_limit <= 0:
                msg = (
                    f"Recursion limit reached when invoking {self} with input {input_}."
                )
                raise RecursionError(msg)
            output = output.invoke(
                input_,
                patch_config(
                    config,
                    callbacks=run_manager.get_child(),
                    recursion_limit=recursion_limit - 1,
                ),
            )
        return cast("Output", output)

    async def _ainvoke(
        self,
        value: Input,
        run_manager: AsyncCallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Output:
        if hasattr(self, "afunc"):
            afunc = self.afunc
        else:
            if inspect.isgeneratorfunction(self.func):

                def func(
                    value: Input,
                    run_manager: AsyncCallbackManagerForChainRun,
                    config: RunnableConfig,
                    **kwargs: Any,
                ) -> Output:
                    output: Output | None = None
                    for chunk in call_func_with_variable_args(
                        cast("Callable[[Input], Iterator[Output]]", self.func),
                        value,
                        config,
                        run_manager.get_sync(),
                        **kwargs,
                    ):
                        if output is None:
                            output = chunk
                        else:
                            try:
                                output = output + chunk  # type: ignore[operator]
                            except TypeError:
                                output = chunk
                    return cast("Output", output)

            else:

                def func(
                    value: Input,
                    run_manager: AsyncCallbackManagerForChainRun,
                    config: RunnableConfig,
                    **kwargs: Any,
                ) -> Output:
                    return call_func_with_variable_args(
                        self.func, value, config, run_manager.get_sync(), **kwargs
                    )

            @wraps(func)
            async def f(*args: Any, **kwargs: Any) -> Any:
                return await run_in_executor(config, func, *args, **kwargs)

            afunc = f

        if is_async_generator(afunc):
            output: Output | None = None
            async with aclosing(
                cast(
                    "AsyncGenerator[Any, Any]",
                    acall_func_with_variable_args(
                        cast("Callable", afunc),
                        value,
                        config,
                        run_manager,
                        **kwargs,
                    ),
                )
            ) as stream:
                async for chunk in cast(
                    "AsyncIterator[Output]",
                    stream,
                ):
                    if output is None:
                        output = chunk
                    else:
                        try:
                            output = output + chunk  # type: ignore[operator]
                        except TypeError:
                            output = chunk
        else:
            output = await acall_func_with_variable_args(
                cast("Callable", afunc), value, config, run_manager, **kwargs
            )
        # 출력이 Runnable인 경우 호출합니다
        if isinstance(output, Runnable):
            recursion_limit = config["recursion_limit"]
            if recursion_limit <= 0:
                msg = (
                    f"Recursion limit reached when invoking {self} with input {value}."
                )
                raise RecursionError(msg)
            output = await output.ainvoke(
                value,
                patch_config(
                    config,
                    callbacks=run_manager.get_child(),
                    recursion_limit=recursion_limit - 1,
                ),
            )
        return cast("Output", output)

    @override
    def invoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Output:
        """이 `Runnable`을 동기적으로 호출합니다.

        Args:
            input: 이 `Runnable`의 입력입니다.
            config: 사용할 config입니다.
            **kwargs: 추가 키워드 인수입니다.

        Returns:
            이 `Runnable`의 출력입니다.

        Raises:
            TypeError: `Runnable`이 코루틴 함수인 경우 발생합니다.

        """
        if hasattr(self, "func"):
            return self._call_with_config(
                self._invoke,
                input,
                ensure_config(config),
                **kwargs,
            )
        msg = "Cannot invoke a coroutine function synchronously.Use `ainvoke` instead."
        raise TypeError(msg)

    @override
    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Output:
        """이 `Runnable`을 비동기적으로 호출합니다.

        Args:
            input: 이 `Runnable`의 입력입니다.
            config: 사용할 config입니다.
            **kwargs: 추가 키워드 인수입니다.

        Returns:
            이 `Runnable`의 출력입니다.

        """
        return await self._acall_with_config(
            self._ainvoke,
            input,
            ensure_config(config),
            **kwargs,
        )

    def _transform(
        self,
        chunks: Iterator[Input],
        run_manager: CallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Iterator[Output]:
        final: Input
        got_first_val = False
        for ichunk in chunks:
            # 정의상 RunnableLambda는 출력을 내보내기 전에 모든 입력을 소비합니다.
            # 입력이 더할 수 없는 경우, 마지막 청크에서만 작동할 수 있다고 가정합니다.
            # 따라서 마지막 청크에 도달할 때까지 반복합니다!
            if not got_first_val:
                final = ichunk
                got_first_val = True
            else:
                try:
                    final = final + ichunk  # type: ignore[operator]
                except TypeError:
                    final = ichunk

        if inspect.isgeneratorfunction(self.func):
            output: Output | None = None
            for chunk in call_func_with_variable_args(
                self.func, final, config, run_manager, **kwargs
            ):
                yield chunk
                if output is None:
                    output = chunk
                else:
                    try:
                        output = output + chunk
                    except TypeError:
                        output = chunk
        else:
            output = call_func_with_variable_args(
                self.func, final, config, run_manager, **kwargs
            )

        # 출력이 Runnable인 경우 해당 스트림 출력을 사용합니다
        if isinstance(output, Runnable):
            recursion_limit = config["recursion_limit"]
            if recursion_limit <= 0:
                msg = (
                    f"Recursion limit reached when invoking {self} with input {final}."
                )
                raise RecursionError(msg)
            for chunk in output.stream(
                final,
                patch_config(
                    config,
                    callbacks=run_manager.get_child(),
                    recursion_limit=recursion_limit - 1,
                ),
            ):
                yield chunk
        elif not inspect.isgeneratorfunction(self.func):
            # 그렇지 않으면 그냥 생성합니다
            yield cast("Output", output)

    @override
    def transform(
        self,
        input: Iterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        if hasattr(self, "func"):
            yield from self._transform_stream_with_config(
                input,
                self._transform,
                ensure_config(config),
                **kwargs,
            )
        else:
            msg = (
                "Cannot stream a coroutine function synchronously."
                "Use `astream` instead."
            )
            raise TypeError(msg)

    @override
    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        return self.transform(iter([input]), config, **kwargs)

    async def _atransform(
        self,
        chunks: AsyncIterator[Input],
        run_manager: AsyncCallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        final: Input
        got_first_val = False
        async for ichunk in chunks:
            # 정의상 RunnableLambda는 출력을 내보내기 전에 모든 입력을 소비합니다.
            # 입력이 더할 수 없는 경우, 마지막 청크에서만 작동할 수 있다고 가정합니다.
            # 따라서 마지막 청크에 도달할 때까지 반복합니다!
            if not got_first_val:
                final = ichunk
                got_first_val = True
            else:
                try:
                    final = final + ichunk  # type: ignore[operator]
                except TypeError:
                    final = ichunk

        if hasattr(self, "afunc"):
            afunc = self.afunc
        else:
            if inspect.isgeneratorfunction(self.func):
                msg = (
                    "Cannot stream from a generator function asynchronously."
                    "Use .stream() instead."
                )
                raise TypeError(msg)

            def func(
                input_: Input,
                run_manager: AsyncCallbackManagerForChainRun,
                config: RunnableConfig,
                **kwargs: Any,
            ) -> Output:
                return call_func_with_variable_args(
                    self.func, input_, config, run_manager.get_sync(), **kwargs
                )

            @wraps(func)
            async def f(*args: Any, **kwargs: Any) -> Any:
                return await run_in_executor(config, func, *args, **kwargs)

            afunc = f

        if is_async_generator(afunc):
            output: Output | None = None
            async for chunk in cast(
                "AsyncIterator[Output]",
                acall_func_with_variable_args(
                    cast("Callable", afunc),
                    final,
                    config,
                    run_manager,
                    **kwargs,
                ),
            ):
                yield chunk
                if output is None:
                    output = chunk
                else:
                    try:
                        output = output + chunk  # type: ignore[operator]
                    except TypeError:
                        output = chunk
        else:
            output = await acall_func_with_variable_args(
                cast("Callable", afunc),
                final,
                config,
                run_manager,
                **kwargs,
            )

        # 출력이 Runnable인 경우 해당 astream 출력을 사용합니다
        if isinstance(output, Runnable):
            recursion_limit = config["recursion_limit"]
            if recursion_limit <= 0:
                msg = (
                    f"Recursion limit reached when invoking {self} with input {final}."
                )
                raise RecursionError(msg)
            async for chunk in output.astream(
                final,
                patch_config(
                    config,
                    callbacks=run_manager.get_child(),
                    recursion_limit=recursion_limit - 1,
                ),
            ):
                yield chunk
        elif not is_async_generator(afunc):
            # 그렇지 않으면 그냥 생성합니다
            yield cast("Output", output)

    @override
    async def atransform(
        self,
        input: AsyncIterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        async for output in self._atransform_stream_with_config(
            input,
            self._atransform,
            ensure_config(config),
            **kwargs,
        ):
            yield output

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        async def input_aiter() -> AsyncIterator[Input]:
            yield input

        async for chunk in self.atransform(input_aiter(), config, **kwargs):
            yield chunk


class RunnableEachBase(RunnableSerializable[list[Input], list[Output]]):
    """RunnableEachBase class.

    `Runnable` that calls another `Runnable` for each element of the input sequence.

    Use only if creating a new `RunnableEach` subclass with different `__init__`
    args.

    See documentation for `RunnableEach` for more details.

    """

    bound: Runnable[Input, Output]

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @property
    @override
    def InputType(self) -> Any:
        return list[self.bound.InputType]  # type: ignore[name-defined]

    @override
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        return create_model_v2(
            self.get_name("Input"),
            root=(
                list[self.bound.get_input_schema(config)],  # type: ignore[misc]
                None,
            ),
            # create model은 Pydantic 모델을 구성하기 위해
            # 적절한 타입 어노테이션에 접근해야 합니다.
            # 모델을 생성할 때 모델이 생성되는 네임스페이스에 대한
            # 정보를 전달하여 타입 어노테이션도 올바르게 해결될 수 있도록 합니다.
            # self.__class__.__module__은 Runnable이 다른 모듈에서
            # 서브클래싱되는 경우를 처리합니다.
            module_name=self.__class__.__module__,
        )

    @property
    @override
    def OutputType(self) -> type[list[Output]]:
        return list[self.bound.OutputType]  # type: ignore[name-defined]

    @override
    def get_output_schema(
        self, config: RunnableConfig | None = None
    ) -> type[BaseModel]:
        schema = self.bound.get_output_schema(config)
        return create_model_v2(
            self.get_name("Output"),
            root=list[schema],  # type: ignore[valid-type]
            # create model은 Pydantic 모델을 구성하기 위해
            # 적절한 타입 어노테이션에 접근해야 합니다.
            # 모델을 생성할 때 모델이 생성되는 네임스페이스에 대한
            # 정보를 전달하여 타입 어노테이션도 올바르게 해결될 수 있도록 합니다.
            # self.__class__.__module__은 Runnable이 다른 모듈에서
            # 서브클래싱되는 경우를 처리합니다.
            module_name=self.__class__.__module__,
        )

    @property
    @override
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        return self.bound.config_specs

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        return self.bound.get_graph(config)

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        """이 클래스가 직렬화 가능하므로 True를 반환합니다."""
        return True

    @classmethod
    @override
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "schema", "runnable"]`
        """
        return ["langchain", "schema", "runnable"]

    def _invoke(
        self,
        inputs: list[Input],
        run_manager: CallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> list[Output]:
        configs = [
            patch_config(config, callbacks=run_manager.get_child()) for _ in inputs
        ]
        return self.bound.batch(inputs, configs, **kwargs)

    @override
    def invoke(
        self, input: list[Input], config: RunnableConfig | None = None, **kwargs: Any
    ) -> list[Output]:
        return self._call_with_config(self._invoke, input, config, **kwargs)

    async def _ainvoke(
        self,
        inputs: list[Input],
        run_manager: AsyncCallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> list[Output]:
        configs = [
            patch_config(config, callbacks=run_manager.get_child()) for _ in inputs
        ]
        return await self.bound.abatch(inputs, configs, **kwargs)

    @override
    async def ainvoke(
        self, input: list[Input], config: RunnableConfig | None = None, **kwargs: Any
    ) -> list[Output]:
        return await self._acall_with_config(self._ainvoke, input, config, **kwargs)

    @override
    async def astream_events(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[StreamEvent]:
        def _error_stream_event(message: str) -> StreamEvent:
            raise NotImplementedError(message)

        for _ in range(1):
            yield _error_stream_event(
                "RunnableEach does not support astream_events yet."
            )


class RunnableEach(RunnableEachBase[Input, Output]):
    """RunnableEach class.

    `Runnable` that calls another `Runnable` for each element of the input sequence.

    It allows you to call multiple inputs with the bounded `Runnable`.

    `RunnableEach` makes it easy to run multiple inputs for the `Runnable`.
    In the below example, we associate and run three inputs
    with a `Runnable`:

        ```python
        from langchain_core.runnables.base import RunnableEach
        from langchain_openai import ChatOpenAI
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        prompt = ChatPromptTemplate.from_template("Tell me a short joke about
        {topic}")
        model = ChatOpenAI()
        output_parser = StrOutputParser()
        runnable = prompt | model | output_parser
        runnable_each = RunnableEach(bound=runnable)
        output = runnable_each.invoke([{'topic':'Computer Science'},
                                    {'topic':'Art'},
                                    {'topic':'Biology'}])
        print(output)  # noqa: T201

        ```
    """

    @override
    def get_name(self, suffix: str | None = None, *, name: str | None = None) -> str:
        name = name or self.name or f"RunnableEach<{self.bound.get_name()}>"
        return super().get_name(suffix, name=name)

    @override
    def bind(self, **kwargs: Any) -> RunnableEach[Input, Output]:
        return RunnableEach(bound=self.bound.bind(**kwargs))

    @override
    def with_config(
        self, config: RunnableConfig | None = None, **kwargs: Any
    ) -> RunnableEach[Input, Output]:
        return RunnableEach(bound=self.bound.with_config(config, **kwargs))

    @override
    def with_listeners(
        self,
        *,
        on_start: Callable[[Run], None]
        | Callable[[Run, RunnableConfig], None]
        | None = None,
        on_end: Callable[[Run], None]
        | Callable[[Run, RunnableConfig], None]
        | None = None,
        on_error: Callable[[Run], None]
        | Callable[[Run, RunnableConfig], None]
        | None = None,
    ) -> RunnableEach[Input, Output]:
        """`Runnable`에 라이프사이클 리스너를 바인딩하여 새로운 `Runnable`을 반환합니다.

        `Run` 객체는 실행에 대한 정보를 포함하며, `id`, `type`, `input`, `output`,
        `error`, `start_time`, `end_time` 및 실행에 추가된 태그나 메타데이터를 담고 있습니다.

        Args:
            on_start: `Runnable`이 실행을 시작하기 전에 `Run` 객체와 함께 호출됩니다.
            on_end: `Runnable`이 실행을 완료한 후에 `Run` 객체와 함께 호출됩니다.
            on_error: `Runnable`이 에러를 발생시키면 `Run` 객체와 함께 호출됩니다.

        Returns:
            리스너가 바인딩된 새로운 `Runnable`입니다.

        """
        return RunnableEach(
            bound=self.bound.with_listeners(
                on_start=on_start, on_end=on_end, on_error=on_error
            )
        )

    def with_alisteners(
        self,
        *,
        on_start: AsyncListener | None = None,
        on_end: AsyncListener | None = None,
        on_error: AsyncListener | None = None,
    ) -> RunnableEach[Input, Output]:
        """`Runnable`에 비동기 라이프사이클 리스너를 바인딩합니다.

        새로운 `Runnable`을 반환합니다.

        `Run` 객체는 실행에 대한 정보를 포함하며, `id`, `type`, `input`, `output`,
        `error`, `start_time`, `end_time` 및 실행에 추가된 태그나 메타데이터를 담고 있습니다.

        Args:
            on_start: `Runnable`이 실행을 시작하기 전에 `Run` 객체와 함께
                비동기적으로 호출됩니다.
            on_end: `Runnable`이 실행을 완료한 후에 `Run` 객체와 함께
                비동기적으로 호출됩니다.
            on_error: `Runnable`이 에러를 발생시키면 `Run` 객체와 함께
                비동기적으로 호출됩니다.

        Returns:
            리스너가 바인딩된 새로운 `Runnable`입니다.

        """
        return RunnableEach(
            bound=self.bound.with_alisteners(
                on_start=on_start, on_end=on_end, on_error=on_error
            )
        )


class RunnableBindingBase(RunnableSerializable[Input, Output]):  # type: ignore[no-redef]
    """`Runnable` that delegates calls to another `Runnable` with a set of kwargs.

    Use only if creating a new `RunnableBinding` subclass with different `__init__`
    args.

    See documentation for `RunnableBinding` for more details.

    """

    bound: Runnable[Input, Output]
    """The underlying `Runnable` that this `Runnable` delegates to."""

    kwargs: Mapping[str, Any] = Field(default_factory=dict)
    """kwargs to pass to the underlying `Runnable` when running.

    For example, when the `Runnable` binding is invoked the underlying
    `Runnable` will be invoked with the same input but with these additional
    kwargs.

    """

    config: RunnableConfig = Field(default_factory=RunnableConfig)
    """The config to bind to the underlying `Runnable`."""

    config_factories: list[Callable[[RunnableConfig], RunnableConfig]] = Field(
        default_factory=list
    )
    """The config factories to bind to the underlying `Runnable`."""

    # Union[Type[Input], BaseModel] + things like list[str]
    custom_input_type: Any | None = None
    """Override the input type of the underlying `Runnable` with a custom type.

    The type can be a Pydantic model, or a type annotation (e.g., `list[str]`).
    """
    # Union[Type[Output], BaseModel] + things like list[str]
    custom_output_type: Any | None = None
    """Override the output type of the underlying `Runnable` with a custom type.

    The type can be a Pydantic model, or a type annotation (e.g., `list[str]`).
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    def __init__(
        self,
        *,
        bound: Runnable[Input, Output],
        kwargs: Mapping[str, Any] | None = None,
        config: RunnableConfig | None = None,
        config_factories: list[Callable[[RunnableConfig], RunnableConfig]]
        | None = None,
        custom_input_type: type[Input] | BaseModel | None = None,
        custom_output_type: type[Output] | BaseModel | None = None,
        **other_kwargs: Any,
    ) -> None:
        """`Runnable`과 kwargs에서 `RunnableBinding`을 생성합니다.

        Args:
            bound: 이 `Runnable`이 호출을 위임하는 기본 `Runnable`입니다.
            kwargs: 기본 `Runnable`을 실행할 때 (예: `invoke`, `batch`,
                `transform`, `stream` 또는 비동기 변형을 통해) 기본 `Runnable`에
                전달할 선택적 kwargs입니다.

            config: 기본 `Runnable`에 바인딩할 선택적 config입니다.

            config_factories: 기본 `Runnable`에 바인딩하기 전에 config에 적용할
                선택적 config 팩토리 리스트입니다.

            custom_input_type: 기본 `Runnable`의 입력 타입을 사용자 정의 타입으로
                재정의하려면 지정합니다.
            custom_output_type: 기본 `Runnable`의 출력 타입을 사용자 정의 타입으로
                재정의하려면 지정합니다.
            **other_kwargs: 기본 클래스로 언팩됩니다.
        """
        super().__init__(
            bound=bound,
            kwargs=kwargs or {},
            config=config or {},
            config_factories=config_factories or [],
            custom_input_type=custom_input_type,
            custom_output_type=custom_output_type,
            **other_kwargs,
        )
        # 여기서 config를 TypedDict로 명시적으로 설정하지 않으면,
        # typed dict에 total=False가 있음에도 불구하고 위의 pydantic init이
        # "extra" 필드를 모두 제거합니다.
        self.config = config or {}

    @override
    def get_name(self, suffix: str | None = None, *, name: str | None = None) -> str:
        return self.bound.get_name(suffix, name=name)

    @property
    @override
    def InputType(self) -> type[Input]:
        return (
            cast("type[Input]", self.custom_input_type)
            if self.custom_input_type is not None
            else self.bound.InputType
        )

    @property
    @override
    def OutputType(self) -> type[Output]:
        return (
            cast("type[Output]", self.custom_output_type)
            if self.custom_output_type is not None
            else self.bound.OutputType
        )

    @override
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        if self.custom_input_type is not None:
            return super().get_input_schema(config)
        return self.bound.get_input_schema(merge_configs(self.config, config))

    @override
    def get_output_schema(
        self, config: RunnableConfig | None = None
    ) -> type[BaseModel]:
        if self.custom_output_type is not None:
            return super().get_output_schema(config)
        return self.bound.get_output_schema(merge_configs(self.config, config))

    @property
    @override
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        return self.bound.config_specs

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        return self.bound.get_graph(self._merge_configs(config))

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        """이 클래스가 직렬화 가능하므로 True를 반환합니다."""
        return True

    @classmethod
    @override
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "schema", "runnable"]`
        """
        return ["langchain", "schema", "runnable"]

    def _merge_configs(self, *configs: RunnableConfig | None) -> RunnableConfig:
        config = merge_configs(self.config, *configs)
        return merge_configs(config, *(f(config) for f in self.config_factories))

    @override
    def invoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Output:
        return self.bound.invoke(
            input,
            self._merge_configs(config),
            **{**self.kwargs, **kwargs},
        )

    @override
    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Output:
        return await self.bound.ainvoke(
            input,
            self._merge_configs(config),
            **{**self.kwargs, **kwargs},
        )

    @override
    def batch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        if isinstance(config, list):
            configs = cast(
                "list[RunnableConfig]",
                [self._merge_configs(conf) for conf in config],
            )
        else:
            configs = [self._merge_configs(config) for _ in range(len(inputs))]
        return self.bound.batch(
            inputs,
            configs,
            return_exceptions=return_exceptions,
            **{**self.kwargs, **kwargs},
        )

    @override
    async def abatch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        if isinstance(config, list):
            configs = cast(
                "list[RunnableConfig]",
                [self._merge_configs(conf) for conf in config],
            )
        else:
            configs = [self._merge_configs(config) for _ in range(len(inputs))]
        return await self.bound.abatch(
            inputs,
            configs,
            return_exceptions=return_exceptions,
            **{**self.kwargs, **kwargs},
        )

    @overload
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[False] = False,
        **kwargs: Any,
    ) -> Iterator[tuple[int, Output]]: ...

    @overload
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[True],
        **kwargs: Any,
    ) -> Iterator[tuple[int, Output | Exception]]: ...

    @override
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> Iterator[tuple[int, Output | Exception]]:
        if isinstance(config, Sequence):
            configs = cast(
                "list[RunnableConfig]",
                [self._merge_configs(conf) for conf in config],
            )
        else:
            configs = [self._merge_configs(config) for _ in range(len(inputs))]
        # lol mypy
        if return_exceptions:
            yield from self.bound.batch_as_completed(
                inputs,
                configs,
                return_exceptions=return_exceptions,
                **{**self.kwargs, **kwargs},
            )
        else:
            yield from self.bound.batch_as_completed(
                inputs,
                configs,
                return_exceptions=return_exceptions,
                **{**self.kwargs, **kwargs},
            )

    @overload
    def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[False] = False,
        **kwargs: Any | None,
    ) -> AsyncIterator[tuple[int, Output]]: ...

    @overload
    def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[True],
        **kwargs: Any | None,
    ) -> AsyncIterator[tuple[int, Output | Exception]]: ...

    @override
    async def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> AsyncIterator[tuple[int, Output | Exception]]:
        if isinstance(config, Sequence):
            configs = cast(
                "list[RunnableConfig]",
                [self._merge_configs(conf) for conf in config],
            )
        else:
            configs = [self._merge_configs(config) for _ in range(len(inputs))]
        if return_exceptions:
            async for item in self.bound.abatch_as_completed(
                inputs,
                configs,
                return_exceptions=return_exceptions,
                **{**self.kwargs, **kwargs},
            ):
                yield item
        else:
            async for item in self.bound.abatch_as_completed(
                inputs,
                configs,
                return_exceptions=return_exceptions,
                **{**self.kwargs, **kwargs},
            ):
                yield item

    @override
    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        yield from self.bound.stream(
            input,
            self._merge_configs(config),
            **{**self.kwargs, **kwargs},
        )

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        async for item in self.bound.astream(
            input,
            self._merge_configs(config),
            **{**self.kwargs, **kwargs},
        ):
            yield item

    @override
    async def astream_events(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[StreamEvent]:
        async for item in self.bound.astream_events(
            input, self._merge_configs(config), **{**self.kwargs, **kwargs}
        ):
            yield item

    @override
    def transform(
        self,
        input: Iterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[Output]:
        yield from self.bound.transform(
            input,
            self._merge_configs(config),
            **{**self.kwargs, **kwargs},
        )

    @override
    async def atransform(
        self,
        input: AsyncIterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        async for item in self.bound.atransform(
            input,
            self._merge_configs(config),
            **{**self.kwargs, **kwargs},
        ):
            yield item


class RunnableBinding(RunnableBindingBase[Input, Output]):  # type: ignore[no-redef]
    """Wrap a `Runnable` with additional functionality.

    A `RunnableBinding` can be thought of as a "runnable decorator" that
    preserves the essential features of `Runnable`; i.e., batching, streaming,
    and async support, while adding additional functionality.

    Any class that inherits from `Runnable` can be bound to a `RunnableBinding`.
    Runnables expose a standard set of methods for creating `RunnableBindings`
    or sub-classes of `RunnableBindings` (e.g., `RunnableRetry`,
    `RunnableWithFallbacks`) that add additional functionality.

    These methods include:

    - `bind`: Bind kwargs to pass to the underlying `Runnable` when running it.
    - `with_config`: Bind config to pass to the underlying `Runnable` when running
        it.
    - `with_listeners`:  Bind lifecycle listeners to the underlying `Runnable`.
    - `with_types`: Override the input and output types of the underlying
        `Runnable`.
    - `with_retry`: Bind a retry policy to the underlying `Runnable`.
    - `with_fallbacks`: Bind a fallback policy to the underlying `Runnable`.

    Example:
    `bind`: Bind kwargs to pass to the underlying `Runnable` when running it.

        ```python
        # Create a Runnable binding that invokes the chat model with the
        # additional kwarg `stop=['-']` when running it.
        from langchain_community.chat_models import ChatOpenAI

        model = ChatOpenAI()
        model.invoke('Say "Parrot-MAGIC"', stop=["-"])  # Should return `Parrot`
        # Using it the easy way via `bind` method which returns a new
        # RunnableBinding
        runnable_binding = model.bind(stop=["-"])
        runnable_binding.invoke('Say "Parrot-MAGIC"')  # Should return `Parrot`
        ```
        Can also be done by instantiating a `RunnableBinding` directly (not
        recommended):

        ```python
        from langchain_core.runnables import RunnableBinding

        runnable_binding = RunnableBinding(
            bound=model,
            kwargs={"stop": ["-"]},  # <-- Note the additional kwargs
        )
        runnable_binding.invoke('Say "Parrot-MAGIC"')  # Should return `Parrot`
        ```
    """

    @override
    def bind(self, **kwargs: Any) -> Runnable[Input, Output]:
        """`Runnable`에 추가 kwargs를 바인딩하여 새로운 `Runnable`을 반환합니다.

        Args:
            **kwargs: `Runnable`에 바인딩할 kwargs입니다.

        Returns:
            원본과 동일한 타입 및 config를 가지지만
            추가 kwargs가 바인딩된 새로운 `Runnable`입니다.

        """
        return self.__class__(
            bound=self.bound,
            config=self.config,
            config_factories=self.config_factories,
            kwargs={**self.kwargs, **kwargs},
            custom_input_type=self.custom_input_type,
            custom_output_type=self.custom_output_type,
        )

    @override
    def with_config(
        self,
        config: RunnableConfig | None = None,
        # Sadly Unpack is not well supported by mypy so this will have to be untyped
        **kwargs: Any,
    ) -> Runnable[Input, Output]:
        return self.__class__(
            bound=self.bound,
            kwargs=self.kwargs,
            config=cast("RunnableConfig", {**self.config, **(config or {}), **kwargs}),
            config_factories=self.config_factories,
            custom_input_type=self.custom_input_type,
            custom_output_type=self.custom_output_type,
        )

    @override
    def with_listeners(
        self,
        *,
        on_start: Callable[[Run], None]
        | Callable[[Run, RunnableConfig], None]
        | None = None,
        on_end: Callable[[Run], None]
        | Callable[[Run, RunnableConfig], None]
        | None = None,
        on_error: Callable[[Run], None]
        | Callable[[Run, RunnableConfig], None]
        | None = None,
    ) -> Runnable[Input, Output]:
        """Bind lifecycle listeners to a `Runnable`, returning a new `Runnable`.

        The `Run` object contains information about the run, including its `id`,
        `type`, `input`, `output`, `error`, `start_time`, `end_time`, and
        any tags or metadata added to the run.

        Args:
            on_start: Called before the `Runnable` starts running, with the `Run`
                object.
            on_end: Called after the `Runnable` finishes running, with the `Run`
                object.
            on_error: Called if the `Runnable` throws an error, with the `Run`
                object.

        Returns:
            A new `Runnable` with the listeners bound.
        """

        def listener_config_factory(config: RunnableConfig) -> RunnableConfig:
            return {
                "callbacks": [
                    RootListenersTracer(
                        config=config,
                        on_start=on_start,
                        on_end=on_end,
                        on_error=on_error,
                    )
                ],
            }

        return self.__class__(
            bound=self.bound,
            kwargs=self.kwargs,
            config=self.config,
            config_factories=[listener_config_factory, *self.config_factories],
            custom_input_type=self.custom_input_type,
            custom_output_type=self.custom_output_type,
        )

    @override
    def with_types(
        self,
        input_type: type[Input] | BaseModel | None = None,
        output_type: type[Output] | BaseModel | None = None,
    ) -> Runnable[Input, Output]:
        return self.__class__(
            bound=self.bound,
            kwargs=self.kwargs,
            config=self.config,
            config_factories=self.config_factories,
            custom_input_type=(
                input_type if input_type is not None else self.custom_input_type
            ),
            custom_output_type=(
                output_type if output_type is not None else self.custom_output_type
            ),
        )

    @override
    def with_retry(self, **kwargs: Any) -> Runnable[Input, Output]:
        return self.__class__(
            bound=self.bound.with_retry(**kwargs),
            kwargs=self.kwargs,
            config=self.config,
            config_factories=self.config_factories,
        )

    @override
    def __getattr__(self, name: str) -> Any:  # type: ignore[misc]
        attr = getattr(self.bound, name)

        if callable(attr) and (
            config_param := inspect.signature(attr).parameters.get("config")
        ):
            if config_param.kind == inspect.Parameter.KEYWORD_ONLY:

                @wraps(attr)
                def wrapper(*args: Any, **kwargs: Any) -> Any:
                    return attr(
                        *args,
                        config=merge_configs(self.config, kwargs.pop("config", None)),
                        **kwargs,
                    )

                return wrapper
            if config_param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
                idx = list(inspect.signature(attr).parameters).index("config")

                @wraps(attr)
                def wrapper(*args: Any, **kwargs: Any) -> Any:
                    if len(args) >= idx + 1:
                        argsl = list(args)
                        argsl[idx] = merge_configs(self.config, argsl[idx])
                        return attr(*argsl, **kwargs)
                    return attr(
                        *args,
                        config=merge_configs(self.config, kwargs.pop("config", None)),
                        **kwargs,
                    )

                return wrapper

        return attr


class _RunnableCallableSync(Protocol[Input, Output]):
    def __call__(self, _in: Input, /, *, config: RunnableConfig) -> Output: ...


class _RunnableCallableAsync(Protocol[Input, Output]):
    def __call__(
        self, _in: Input, /, *, config: RunnableConfig
    ) -> Awaitable[Output]: ...


class _RunnableCallableIterator(Protocol[Input, Output]):
    def __call__(
        self, _in: Iterator[Input], /, *, config: RunnableConfig
    ) -> Iterator[Output]: ...


class _RunnableCallableAsyncIterator(Protocol[Input, Output]):
    def __call__(
        self, _in: AsyncIterator[Input], /, *, config: RunnableConfig
    ) -> AsyncIterator[Output]: ...


RunnableLike = (
    Runnable[Input, Output]
    | Callable[[Input], Output]
    | Callable[[Input], Awaitable[Output]]
    | Callable[[Iterator[Input]], Iterator[Output]]
    | Callable[[AsyncIterator[Input]], AsyncIterator[Output]]
    | _RunnableCallableSync[Input, Output]
    | _RunnableCallableAsync[Input, Output]
    | _RunnableCallableIterator[Input, Output]
    | _RunnableCallableAsyncIterator[Input, Output]
    | Mapping[str, Any]
)


def coerce_to_runnable(thing: RunnableLike) -> Runnable[Input, Output]:
    """`Runnable`과 유사한 객체를 `Runnable`로 강제 변환합니다.

    Args:
        thing: `Runnable`과 유사한 객체입니다.

    Returns:
        `Runnable`입니다.

    Raises:
        TypeError: 객체가 `Runnable`과 유사하지 않은 경우 발생합니다.
    """
    if isinstance(thing, Runnable):
        return thing
    if is_async_generator(thing) or inspect.isgeneratorfunction(thing):
        return RunnableGenerator(thing)
    if callable(thing):
        return RunnableLambda(cast("Callable[[Input], Output]", thing))
    if isinstance(thing, dict):
        return cast("Runnable[Input, Output]", RunnableParallel(thing))
    msg = (
        f"Expected a Runnable, callable or dict."
        f"Instead got an unsupported type: {type(thing)}"
    )
    raise TypeError(msg)


@overload
def chain(
    func: Callable[[Input], Coroutine[Any, Any, Output]],
) -> Runnable[Input, Output]: ...


@overload
def chain(
    func: Callable[[Input], Iterator[Output]],
) -> Runnable[Input, Output]: ...


@overload
def chain(
    func: Callable[[Input], AsyncIterator[Output]],
) -> Runnable[Input, Output]: ...


@overload
def chain(
    func: Callable[[Input], Output],
) -> Runnable[Input, Output]: ...


def chain(
    func: Callable[[Input], Output]
    | Callable[[Input], Iterator[Output]]
    | Callable[[Input], Coroutine[Any, Any, Output]]
    | Callable[[Input], AsyncIterator[Output]],
) -> Runnable[Input, Output]:
    """함수를 데코레이트하여 `Runnable`로 만듭니다.

    `Runnable`의 이름을 함수 이름으로 설정합니다.
    함수에서 호출된 모든 runnable은 의존성으로 추적됩니다.

    Args:
        func: `Callable`입니다.

    Returns:
        `Runnable`입니다.

    Example:
        ```python
        from langchain_core.runnables import chain
        from langchain_core.prompts import PromptTemplate
        from langchain_openai import OpenAI


        @chain
        def my_func(fields):
            prompt = PromptTemplate("Hello, {name}!")
            model = OpenAI()
            formatted = prompt.invoke(**fields)

            for chunk in model.stream(formatted):
                yield chunk
        ```
    """
    return RunnableLambda(func)
