"""LangChain API의 일부를 베타로 표시하기 위한 헬퍼 함수입니다.

이 모듈은 matplotlib의 _api/deprecation.py 모듈에서 느슨하게 각색되었습니다:

https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/_api/deprecation.py

!!! warning

    이 모듈은 내부 용도로만 사용됩니다. 자신의 코드에서 사용하지 마세요.
    사전 경고 없이 언제든지 API를 변경할 수 있습니다.
"""

import contextlib
import functools
import inspect
import warnings
from collections.abc import Callable, Generator
from typing import Any, TypeVar, cast

from langchain_core._api.internal import is_caller_internal


class LangChainBetaWarning(DeprecationWarning):
    """LangChain 사용자에게 베타 경고를 발행하기 위한 클래스입니다."""


# PUBLIC API


T = TypeVar("T", bound=Callable[..., Any] | type)


def beta(
    *,
    message: str = "",
    name: str = "",
    obj_type: str = "",
    addendum: str = "",
) -> Callable[[T], T]:
    """함수, 클래스 또는 프로퍼티를 베타로 표시하는 데코레이터입니다.

    classmethod, staticmethod 또는 property를 표시할 때
    `@beta` 데코레이터는 `@classmethod` 및 `@staticmethod` *아래에*
    (즉, `beta`는 기본 호출 가능 객체를 직접 데코레이트해야 함),
    하지만 `@property` *위에* 위치해야 합니다.

    다중 상속 계층 구조에서 기본 클래스로 사용될 클래스 `C`를 표시할 때,
    `C`는 `__init__` 메서드를 정의*해야* 합니다
    (`C`가 자체 기본 클래스에서 `__init__`을 상속받은 경우,
    `@beta`는 자체(주석을 생성하는) `C.__init__`을 설치할 때
    `__init__` 상속을 망칠 수 있습니다).

    Args:
        message:
            기본 베타 메시지를 재정의합니다. %(since)s,
            %(name)s, %(alternative)s, %(obj_type)s, %(addendum)s,
            및 %(removal)s 형식 지정자는 이 함수에 전달된
            각 인수의 값으로 대체됩니다.
        name:
            베타 객체의 이름입니다.
        obj_type:
            베타로 지정되는 객체 유형입니다.
        addendum:
            최종 메시지에 직접 추가되는 추가 텍스트입니다.

    Returns:
        함수나 클래스를 베타로 표시하는 데 사용할 수 있는 데코레이터입니다.

    ```python
    @beta
    def the_function_to_annotate():
        pass
    ```
    """

    def beta(
        obj: T,
        *,
        _obj_type: str = obj_type,
        _name: str = name,
        _message: str = message,
        _addendum: str = addendum,
    ) -> T:
        """`beta`가 반환하는 데코레이터의 구현입니다."""

        def emit_warning() -> None:
            """경고를 발행합니다."""
            warn_beta(
                message=_message,
                name=_name,
                obj_type=_obj_type,
                addendum=_addendum,
            )

        warned = False

        def warning_emitting_wrapper(*args: Any, **kwargs: Any) -> Any:
            """경고를 발행하는 원래 래핑된 호출 가능 객체의 래퍼입니다.

            Args:
                *args: 함수에 대한 위치 인수입니다.
                **kwargs: 함수에 대한 키워드 인수입니다.

            Returns:
                래핑되는 함수의 반환 값입니다.
            """
            nonlocal warned
            if not warned and not is_caller_internal():
                warned = True
                emit_warning()
            return wrapped(*args, **kwargs)

        async def awarning_emitting_wrapper(*args: Any, **kwargs: Any) -> Any:
            """warning_emitting_wrapper와 동일하지만 비동기 함수용입니다."""
            nonlocal warned
            if not warned and not is_caller_internal():
                warned = True
                emit_warning()
            return await wrapped(*args, **kwargs)

        if isinstance(obj, type):
            if not _obj_type:
                _obj_type = "class"
            wrapped = obj.__init__  # type: ignore[misc]
            _name = _name or obj.__qualname__
            old_doc = obj.__doc__

            def finalize(wrapper: Callable[..., Any], new_doc: str) -> T:  # noqa: ARG001
                """클래스의 주석을 완료합니다."""
                # 일부 확장 객체에는 new_doc을 설정할 수 없습니다.
                with contextlib.suppress(AttributeError):
                    obj.__doc__ = new_doc

                def warn_if_direct_instance(
                    self: Any, *args: Any, **kwargs: Any
                ) -> Any:
                    """클래스가 베타 상태임을 경고합니다."""
                    nonlocal warned
                    if not warned and type(self) is obj and not is_caller_internal():
                        warned = True
                        emit_warning()
                    return wrapped(self, *args, **kwargs)

                obj.__init__ = functools.wraps(obj.__init__)(  # type: ignore[misc]
                    warn_if_direct_instance
                )
                return obj

        elif isinstance(obj, property):
            if not _obj_type:
                _obj_type = "attribute"
            wrapped = None
            _name = _name or obj.fget.__qualname__
            old_doc = obj.__doc__

            def _fget(instance: Any) -> Any:
                if instance is not None:
                    emit_warning()
                return obj.fget(instance)

            def _fset(instance: Any, value: Any) -> None:
                if instance is not None:
                    emit_warning()
                obj.fset(instance, value)

            def _fdel(instance: Any) -> None:
                if instance is not None:
                    emit_warning()
                obj.fdel(instance)

            def finalize(_wrapper: Callable[..., Any], new_doc: str) -> Any:
                """프로퍼티를 완료합니다."""
                return property(fget=_fget, fset=_fset, fdel=_fdel, doc=new_doc)

        else:
            _name = _name or obj.__qualname__
            if not _obj_type:
                # 엣지 케이스: 함수가 다른 함수 내에 있을 때,
                # 테스트 내에서는 "function"이 아닌 "method"로 호출됩니다.
                _obj_type = "function" if "." not in _name else "method"
            wrapped = obj
            old_doc = wrapped.__doc__

            def finalize(wrapper: Callable[..., Any], new_doc: str) -> T:
                """래퍼를 사용하여 래핑된 함수를 래핑하고 docstring을 업데이트합니다.

                Args:
                    wrapper: 래퍼 함수입니다.
                    new_doc: 새 docstring입니다.

                Returns:
                    래핑된 함수입니다.
                """
                wrapper = functools.wraps(wrapped)(wrapper)
                wrapper.__doc__ = new_doc
                return cast("T", wrapper)

        old_doc = inspect.cleandoc(old_doc or "").strip("\n") or ""
        components = [message, addendum]
        details = " ".join([component.strip() for component in components if component])
        new_doc = f".. beta::\n   {details}\n\n{old_doc}\n"

        if inspect.iscoroutinefunction(obj):
            return finalize(awarning_emitting_wrapper, new_doc)
        return finalize(warning_emitting_wrapper, new_doc)

    return beta


@contextlib.contextmanager
def suppress_langchain_beta_warning() -> Generator[None, None, None]:
    """LangChainDeprecationWarning을 억제하는 컨텍스트 관리자입니다."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LangChainBetaWarning)
        yield


def warn_beta(
    *,
    message: str = "",
    name: str = "",
    obj_type: str = "",
    addendum: str = "",
) -> None:
    """표준화된 베타 주석을 표시합니다.

    Args:
        message:
            기본 베타 메시지를 재정의합니다.
            %(name)s, %(obj_type)s, %(addendum)s
            형식 지정자는 이 함수에 전달된
            각 인수의 값으로 대체됩니다.
        name:
            주석이 달린 객체의 이름입니다.
        obj_type:
            주석이 달리는 객체 유형입니다.
        addendum:
            최종 메시지에 직접 추가되는 추가 텍스트입니다.
    """
    if not message:
        message = ""

        if obj_type:
            message += f"The {obj_type} `{name}`"
        else:
            message += f"`{name}`"

        message += " is in beta. It is actively being worked on, so the API may change."

        if addendum:
            message += f" {addendum}"

    warning = LangChainBetaWarning(message)
    warnings.warn(warning, category=LangChainBetaWarning, stacklevel=4)


def surface_langchain_beta_warnings() -> None:
    """LangChain 베타 경고의 음소거를 해제합니다."""
    warnings.filterwarnings(
        "default",
        category=LangChainBetaWarning,
    )
