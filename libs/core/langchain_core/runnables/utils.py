"""Runnable을 위한 유틸리티 코드입니다."""

from __future__ import annotations

import ast
import asyncio
import inspect
import sys
import textwrap
from collections.abc import Callable, Mapping, Sequence
from contextvars import Context
from functools import lru_cache
from inspect import signature
from itertools import groupby
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Protocol,
    TypeGuard,
    TypeVar,
)

from typing_extensions import override

# 하위 호환성을 위해 create-model을 재내보내기합니다
from langchain_core.utils.pydantic import create_model  # noqa: F401

if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterable,
        AsyncIterator,
        Awaitable,
        Coroutine,
        Iterable,
    )

    from langchain_core.runnables.schema import StreamEvent

Input = TypeVar("Input", contravariant=True)  # noqa: PLC0105
# Output 타입은 str, list, dict처럼 __concat__를 구현해야 합니다
Output = TypeVar("Output", covariant=True)  # noqa: PLC0105


async def gated_coro(semaphore: asyncio.Semaphore, coro: Coroutine) -> Any:
    """세마포어와 함께 코루틴을 실행합니다.

    Args:
        semaphore: 사용할 세마포어입니다.
        coro: 실행할 코루틴입니다.

    Returns:
        코루틴의 결과입니다.
    """
    async with semaphore:
        return await coro


async def gather_with_concurrency(n: int | None, *coros: Coroutine) -> list:
    """동시 코루틴 수를 제한하여 코루틴들을 수집합니다.

    Args:
        n: 동시에 실행할 코루틴의 수입니다.
        *coros: 실행할 코루틴들입니다.

    Returns:
        코루틴들의 결과입니다.
    """
    if n is None:
        return await asyncio.gather(*coros)

    semaphore = asyncio.Semaphore(n)

    return await asyncio.gather(*(gated_coro(semaphore, c) for c in coros))


def accepts_run_manager(callable: Callable[..., Any]) -> bool:  # noqa: A002
    """호출 가능한 객체가 run_manager 인수를 받는지 확인합니다.

    Args:
        callable: 확인할 호출 가능한 객체입니다.

    Returns:
        호출 가능한 객체가 run_manager 인수를 받으면 `True`, 그렇지 않으면 `False`입니다.
    """
    try:
        return signature(callable).parameters.get("run_manager") is not None
    except ValueError:
        return False


def accepts_config(callable: Callable[..., Any]) -> bool:  # noqa: A002
    """호출 가능한 객체가 config 인수를 받는지 확인합니다.

    Args:
        callable: 확인할 호출 가능한 객체입니다.

    Returns:
        호출 가능한 객체가 config 인수를 받으면 `True`, 그렇지 않으면 `False`입니다.
    """
    try:
        return signature(callable).parameters.get("config") is not None
    except ValueError:
        return False


def accepts_context(callable: Callable[..., Any]) -> bool:  # noqa: A002
    """호출 가능한 객체가 context 인수를 받는지 확인합니다.

    Args:
        callable: 확인할 호출 가능한 객체입니다.

    Returns:
        호출 가능한 객체가 context 인수를 받으면 `True`, 그렇지 않으면 `False`입니다.
    """
    try:
        return signature(callable).parameters.get("context") is not None
    except ValueError:
        return False


def asyncio_accepts_context() -> bool:
    """asyncio.create_task가 `context` 인수를 받는지 확인합니다.

    Returns:
        `asyncio.create_task`가 context 인수를 받으면 True, 그렇지 않으면 `False`입니다.
    """
    return sys.version_info >= (3, 11)


def coro_with_context(
    coro: Awaitable[Any], context: Context, *, create_task: bool = False
) -> Awaitable[Any]:
    """컨텍스트와 함께 코루틴을 await합니다.

    Args:
        coro: await할 코루틴입니다.
        context: 사용할 컨텍스트입니다.
        create_task: 태스크를 생성할지 여부입니다.

    Returns:
        컨텍스트가 포함된 코루틴입니다.
    """
    if asyncio_accepts_context():
        return asyncio.create_task(coro, context=context)  # type: ignore[arg-type,call-arg,unused-ignore]
    if create_task:
        return asyncio.create_task(coro)  # type: ignore[arg-type]
    return coro


class IsLocalDict(ast.NodeVisitor):
    """이름이 로컬 딕셔너리인지 확인합니다."""

    def __init__(self, name: str, keys: set[str]) -> None:
        """방문자를 초기화합니다.

        Args:
            name: 확인할 이름입니다.
            keys: 채울 키들입니다.
        """
        self.name = name
        self.keys = keys

    @override
    def visit_Subscript(self, node: ast.Subscript) -> None:
        """서브스크립트 노드를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        if (
            isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id == self.name
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            # 찾고 있는 이름에 대한 서브스크립트 접근을 찾았습니다
            self.keys.add(node.slice.value)

    @override
    def visit_Call(self, node: ast.Call) -> None:
        """호출 노드를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == self.name
            and node.func.attr == "get"
            and len(node.args) in {1, 2}
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            # 찾고 있는 이름에 대한 .get() 호출을 찾았습니다
            self.keys.add(node.args[0].value)


class IsFunctionArgDict(ast.NodeVisitor):
    """함수의 첫 번째 인수가 딕셔너리인지 확인합니다."""

    def __init__(self) -> None:
        """IsFunctionArgDict 방문자를 생성합니다."""
        self.keys: set[str] = set()

    @override
    def visit_Lambda(self, node: ast.Lambda) -> None:
        """람다 함수를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        if not node.args.args:
            return
        input_arg_name = node.args.args[0].arg
        IsLocalDict(input_arg_name, self.keys).visit(node.body)

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """함수 정의를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        if not node.args.args:
            return
        input_arg_name = node.args.args[0].arg
        IsLocalDict(input_arg_name, self.keys).visit(node)

    @override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """비동기 함수 정의를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        if not node.args.args:
            return
        input_arg_name = node.args.args[0].arg
        IsLocalDict(input_arg_name, self.keys).visit(node)


class NonLocals(ast.NodeVisitor):
    """접근된 비로컬 변수를 가져옵니다."""

    def __init__(self) -> None:
        """NonLocals 방문자를 생성합니다."""
        self.loads: set[str] = set()
        self.stores: set[str] = set()

    @override
    def visit_Name(self, node: ast.Name) -> None:
        """이름 노드를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        if isinstance(node.ctx, ast.Load):
            self.loads.add(node.id)
        elif isinstance(node.ctx, ast.Store):
            self.stores.add(node.id)

    @override
    def visit_Attribute(self, node: ast.Attribute) -> None:
        """속성 노드를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        if isinstance(node.ctx, ast.Load):
            parent = node.value
            attr_expr = node.attr
            while isinstance(parent, ast.Attribute):
                attr_expr = parent.attr + "." + attr_expr
                parent = parent.value
            if isinstance(parent, ast.Name):
                self.loads.add(parent.id + "." + attr_expr)
                self.loads.discard(parent.id)
            elif isinstance(parent, ast.Call):
                if isinstance(parent.func, ast.Name):
                    self.loads.add(parent.func.id)
                else:
                    parent = parent.func
                    attr_expr = ""
                    while isinstance(parent, ast.Attribute):
                        if attr_expr:
                            attr_expr = parent.attr + "." + attr_expr
                        else:
                            attr_expr = parent.attr
                        parent = parent.value
                    if isinstance(parent, ast.Name):
                        self.loads.add(parent.id + "." + attr_expr)


class FunctionNonLocals(ast.NodeVisitor):
    """함수에서 접근된 비로컬 변수를 가져옵니다."""

    def __init__(self) -> None:
        """FunctionNonLocals 방문자를 생성합니다."""
        self.nonlocals: set[str] = set()

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """함수 정의를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        visitor = NonLocals()
        visitor.visit(node)
        self.nonlocals.update(visitor.loads - visitor.stores)

    @override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """비동기 함수 정의를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        visitor = NonLocals()
        visitor.visit(node)
        self.nonlocals.update(visitor.loads - visitor.stores)

    @override
    def visit_Lambda(self, node: ast.Lambda) -> None:
        """람다 함수를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        visitor = NonLocals()
        visitor.visit(node)
        self.nonlocals.update(visitor.loads - visitor.stores)


class GetLambdaSource(ast.NodeVisitor):
    """람다 함수의 소스 코드를 가져옵니다."""

    def __init__(self) -> None:
        """방문자를 초기화합니다."""
        self.source: str | None = None
        self.count = 0

    @override
    def visit_Lambda(self, node: ast.Lambda) -> None:
        """람다 함수를 방문합니다.

        Args:
            node: 방문할 노드입니다.
        """
        self.count += 1
        if hasattr(ast, "unparse"):
            self.source = ast.unparse(node)


def get_function_first_arg_dict_keys(func: Callable) -> list[str] | None:
    """함수의 첫 번째 인수가 딕셔너리인 경우 키를 가져옵니다.

    Args:
        func: 확인할 함수입니다.

    Returns:
        첫 번째 인수가 딕셔너리인 경우 키, 그렇지 않으면 None입니다.
    """
    try:
        code = inspect.getsource(func)
        tree = ast.parse(textwrap.dedent(code))
        visitor = IsFunctionArgDict()
        visitor.visit(tree)
        return sorted(visitor.keys) if visitor.keys else None
    except (SyntaxError, TypeError, OSError, SystemError):
        return None


def get_lambda_source(func: Callable) -> str | None:
    """람다 함수의 소스 코드를 가져옵니다.

    Args:
        func: 람다 함수일 수 있는 호출 가능한 객체입니다.

    Returns:
        람다 함수의 소스 코드입니다.
    """
    try:
        name = func.__name__ if func.__name__ != "<lambda>" else None
    except AttributeError:
        name = None
    try:
        code = inspect.getsource(func)
        tree = ast.parse(textwrap.dedent(code))
        visitor = GetLambdaSource()
        visitor.visit(tree)
    except (SyntaxError, TypeError, OSError, SystemError):
        return name
    return visitor.source if visitor.count == 1 else name


@lru_cache(maxsize=256)
def get_function_nonlocals(func: Callable) -> list[Any]:
    """함수에서 접근된 비로컬 변수를 가져옵니다.

    Args:
        func: 확인할 함수입니다.

    Returns:
        함수에서 접근된 비로컬 변수입니다.
    """
    try:
        code = inspect.getsource(func)
        tree = ast.parse(textwrap.dedent(code))
        visitor = FunctionNonLocals()
        visitor.visit(tree)
        values: list[Any] = []
        closure = (
            inspect.getclosurevars(func.__wrapped__)
            if hasattr(func, "__wrapped__") and callable(func.__wrapped__)
            else inspect.getclosurevars(func)
        )
        candidates = {**closure.globals, **closure.nonlocals}
        for k, v in candidates.items():
            if k in visitor.nonlocals:
                values.append(v)
            for kk in visitor.nonlocals:
                if "." in kk and kk.startswith(k):
                    vv = v
                    for part in kk.split(".")[1:]:
                        if vv is None:
                            break
                        try:
                            vv = getattr(vv, part)
                        except AttributeError:
                            break
                    else:
                        values.append(vv)
    except (SyntaxError, TypeError, OSError, SystemError):
        return []

    return values


def indent_lines_after_first(text: str, prefix: str) -> str:
    """첫 번째 줄 이후의 모든 텍스트 줄을 들여쓰기합니다.

    Args:
        text: 들여쓰기할 텍스트입니다.
        prefix: 들여쓰기할 공백 수를 결정하는 데 사용됩니다.

    Returns:
        들여쓰기된 텍스트입니다.
    """
    n_spaces = len(prefix)
    spaces = " " * n_spaces
    lines = text.splitlines()
    return "\n".join([lines[0]] + [spaces + line for line in lines[1:]])


class AddableDict(dict[str, Any]):
    """다른 딕셔너리에 추가할 수 있는 딕셔너리입니다."""

    def __add__(self, other: AddableDict) -> AddableDict:
        """이 딕셔너리에 다른 딕셔너리를 추가합니다.

        Args:
            other: 추가할 다른 딕셔너리입니다.

        Returns:
            두 딕셔너리를 더한 결과 딕셔너리입니다.
        """
        chunk = AddableDict(self)
        for key in other:
            if key not in chunk or chunk[key] is None:
                chunk[key] = other[key]
            elif other[key] is not None:
                try:
                    added = chunk[key] + other[key]
                except TypeError:
                    added = other[key]
                chunk[key] = added
        return chunk

    def __radd__(self, other: AddableDict) -> AddableDict:
        """다른 딕셔너리에 이 딕셔너리를 추가합니다.

        Args:
            other: 추가될 다른 딕셔너리입니다.

        Returns:
            두 딕셔너리를 더한 결과 딕셔너리입니다.
        """
        chunk = AddableDict(other)
        for key in self:
            if key not in chunk or chunk[key] is None:
                chunk[key] = self[key]
            elif self[key] is not None:
                try:
                    added = chunk[key] + self[key]
                except TypeError:
                    added = self[key]
                chunk[key] = added
        return chunk


_T_co = TypeVar("_T_co", covariant=True)
_T_contra = TypeVar("_T_contra", contravariant=True)


class SupportsAdd(Protocol[_T_contra, _T_co]):
    """덧셈을 지원하는 객체에 대한 프로토콜입니다."""

    def __add__(self, x: _T_contra, /) -> _T_co:
        """이 객체를 다른 객체에 추가합니다."""


Addable = TypeVar("Addable", bound=SupportsAdd[Any, Any])


def add(addables: Iterable[Addable]) -> Addable | None:
    """덧셈 가능한 객체들의 시퀀스를 더합니다.

    Args:
        addables: 더할 덧셈 가능한 객체들입니다.

    Returns:
        덧셈 가능한 객체들을 더한 결과입니다.
    """
    final: Addable | None = None
    for chunk in addables:
        final = chunk if final is None else final + chunk
    return final


async def aadd(addables: AsyncIterable[Addable]) -> Addable | None:
    """덧셈 가능한 객체들의 시퀀스를 비동기적으로 더합니다.

    Args:
        addables: 더할 덧셈 가능한 객체들입니다.

    Returns:
        덧셈 가능한 객체들을 더한 결과입니다.
    """
    final: Addable | None = None
    async for chunk in addables:
        final = chunk if final is None else final + chunk
    return final


class ConfigurableField(NamedTuple):
    """사용자가 구성할 수 있는 필드입니다."""

    id: str
    """필드의 고유 식별자입니다."""
    name: str | None = None
    """필드의 이름입니다. """
    description: str | None = None
    """필드의 설명입니다. """
    annotation: Any | None = None
    """필드의 주석입니다. """
    is_shared: bool = False
    """필드가 공유되는지 여부입니다."""

    @override
    def __hash__(self) -> int:
        return hash((self.id, self.annotation))


class ConfigurableFieldSingleOption(NamedTuple):
    """기본값이 있는 사용자가 구성할 수 있는 필드입니다."""

    id: str
    """필드의 고유 식별자입니다."""
    options: Mapping[str, Any]
    """필드의 옵션입니다."""
    default: str
    """필드의 기본값입니다."""
    name: str | None = None
    """필드의 이름입니다. """
    description: str | None = None
    """필드의 설명입니다. """
    is_shared: bool = False
    """필드가 공유되는지 여부입니다."""

    @override
    def __hash__(self) -> int:
        return hash((self.id, tuple(self.options.keys()), self.default))


class ConfigurableFieldMultiOption(NamedTuple):
    """여러 기본값이 있는 사용자가 구성할 수 있는 필드입니다."""

    id: str
    """필드의 고유 식별자입니다."""
    options: Mapping[str, Any]
    """필드의 옵션입니다."""
    default: Sequence[str]
    """필드의 기본값들입니다."""
    name: str | None = None
    """필드의 이름입니다. """
    description: str | None = None
    """필드의 설명입니다. """
    is_shared: bool = False
    """필드가 공유되는지 여부입니다."""

    @override
    def __hash__(self) -> int:
        return hash((self.id, tuple(self.options.keys()), tuple(self.default)))


AnyConfigurableField = (
    ConfigurableField | ConfigurableFieldSingleOption | ConfigurableFieldMultiOption
)


class ConfigurableFieldSpec(NamedTuple):
    """사용자가 구성할 수 있는 필드입니다. 필드의 명세입니다."""

    id: str
    """필드의 고유 식별자입니다."""
    annotation: Any
    """필드의 주석입니다."""
    name: str | None = None
    """필드의 이름입니다. """
    description: str | None = None
    """필드의 설명입니다. """
    default: Any = None
    """필드의 기본값입니다. """
    is_shared: bool = False
    """필드가 공유되는지 여부입니다."""
    dependencies: list[str] | None = None
    """필드의 의존성입니다. """


def get_unique_config_specs(
    specs: Iterable[ConfigurableFieldSpec],
) -> list[ConfigurableFieldSpec]:
    """설정 명세 시퀀스에서 고유한 설정 명세를 가져옵니다.

    Args:
        specs: 설정 명세들입니다.

    Returns:
        고유한 설정 명세입니다.

    Raises:
        ValueError: Runnable 시퀀스에 충돌하는 설정 명세가 포함된 경우입니다.
    """
    grouped = groupby(
        sorted(specs, key=lambda s: (s.id, *(s.dependencies or []))), lambda s: s.id
    )
    unique: list[ConfigurableFieldSpec] = []
    for spec_id, dupes in grouped:
        first = next(dupes)
        others = list(dupes)
        if len(others) == 0 or all(o == first for o in others):
            unique.append(first)
        else:
            msg = (
                "RunnableSequence contains conflicting config specs"
                f"for {spec_id}: {[first, *others]}"
            )
            raise ValueError(msg)
    return unique


class _RootEventFilter:
    def __init__(
        self,
        *,
        include_names: Sequence[str] | None = None,
        include_types: Sequence[str] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_names: Sequence[str] | None = None,
        exclude_types: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
    ) -> None:
        """astream_events 구현에서 루트 이벤트를 필터링하는 유틸리티입니다.

        이것은 단순히 인수를 네임스페이스에 바인딩하여 astream_events 구현에서
        타이핑을 약간 절약합니다.
        """
        self.include_names = include_names
        self.include_types = include_types
        self.include_tags = include_tags
        self.exclude_names = exclude_names
        self.exclude_types = exclude_types
        self.exclude_tags = exclude_tags

    def include_event(self, event: StreamEvent, root_type: str) -> bool:
        """이벤트를 포함할지 여부를 결정합니다."""
        if (
            self.include_names is None
            and self.include_types is None
            and self.include_tags is None
        ):
            include = True
        else:
            include = False

        event_tags = event.get("tags") or []

        if self.include_names is not None:
            include = include or event["name"] in self.include_names
        if self.include_types is not None:
            include = include or root_type in self.include_types
        if self.include_tags is not None:
            include = include or any(tag in self.include_tags for tag in event_tags)

        if self.exclude_names is not None:
            include = include and event["name"] not in self.exclude_names
        if self.exclude_types is not None:
            include = include and root_type not in self.exclude_types
        if self.exclude_tags is not None:
            include = include and all(
                tag not in self.exclude_tags for tag in event_tags
            )

        return include


def is_async_generator(
    func: Any,
) -> TypeGuard[Callable[..., AsyncIterator]]:
    """함수가 비동기 제너레이터인지 확인합니다.

    Args:
        func: 확인할 함수입니다.

    Returns:
        함수가 비동기 제너레이터이면 `True`, 그렇지 않으면 `False`입니다.
    """
    return inspect.isasyncgenfunction(func) or (
        hasattr(func, "__call__")  # noqa: B004
        and inspect.isasyncgenfunction(func.__call__)
    )


def is_async_callable(
    func: Any,
) -> TypeGuard[Callable[..., Awaitable]]:
    """함수가 비동기인지 확인합니다.

    Args:
        func: 확인할 함수입니다.

    Returns:
        함수가 비동기이면 `True`, 그렇지 않으면 `False`입니다.
    """
    return asyncio.iscoroutinefunction(func) or (
        hasattr(func, "__call__")  # noqa: B004
        and asyncio.iscoroutinefunction(func.__call__)
    )
