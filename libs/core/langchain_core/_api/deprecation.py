"""LangChain API의 일부를 더 이상 사용하지 않도록 표시하기 위한 헬퍼 함수입니다.

이 모듈은 matplotlib의 _api/deprecation.py 모듈에서 각색되었습니다:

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
from typing import (
    Any,
    ParamSpec,
    TypeVar,
    cast,
)

from pydantic.fields import FieldInfo
from pydantic.v1.fields import FieldInfo as FieldInfoV1

from langchain_core._api.internal import is_caller_internal


class LangChainDeprecationWarning(DeprecationWarning):
    """LangChain 사용자에게 더 이상 사용되지 않음 경고를 발행하기 위한 클래스입니다."""


class LangChainPendingDeprecationWarning(PendingDeprecationWarning):
    """LangChain 사용자에게 더 이상 사용되지 않음 경고를 발행하기 위한 클래스입니다."""


# PUBLIC API


# Last Any should be FieldInfoV1 but this leads to circular imports
T = TypeVar("T", bound=type | Callable[..., Any] | Any)


def _validate_deprecation_params(
    removal: str,
    alternative: str,
    alternative_import: str,
    *,
    pending: bool,
) -> None:
    """더 이상 사용되지 않음 매개변수의 유효성을 검사합니다."""
    if pending and removal:
        msg = "A pending deprecation cannot have a scheduled removal"
        raise ValueError(msg)
    if alternative and alternative_import:
        msg = "Cannot specify both alternative and alternative_import"
        raise ValueError(msg)

    if alternative_import and "." not in alternative_import:
        msg = (
            "alternative_import must be a fully qualified module path. Got "
            f" {alternative_import}"
        )
        raise ValueError(msg)


def deprecated(
    since: str,
    *,
    message: str = "",
    name: str = "",
    alternative: str = "",
    alternative_import: str = "",
    pending: bool = False,
    obj_type: str = "",
    addendum: str = "",
    removal: str = "",
    package: str = "",
) -> Callable[[T], T]:
    """함수, 클래스 또는 프로퍼티를 더 이상 사용되지 않음으로 표시하는 데코레이터입니다.

    classmethod, staticmethod 또는 property를 더 이상 사용하지 않도록 표시할 때
    `@deprecated` 데코레이터는 `@classmethod` 및 `@staticmethod` *아래에*
    (즉, `deprecated`는 기본 호출 가능 객체를 직접 데코레이트해야 함),
    하지만 `@property` *위에* 위치해야 합니다.

    다중 상속 계층 구조에서 기본 클래스로 사용될 클래스 `C`를 더 이상 사용하지 않도록 표시할 때,
    `C`는 `__init__` 메서드를 정의*해야* 합니다
    (`C`가 자체 기본 클래스에서 `__init__`을 상속받은 경우,
    `@deprecated`는 자체(더 이상 사용되지 않음을 생성하는) `C.__init__`을 설치할 때
    `__init__` 상속을 망칠 수 있습니다).

    매개변수는 `warn_deprecated`와 동일하지만, *obj_type*은
    클래스를 데코레이트하는 경우 'class', 프로퍼티를 데코레이트하는 경우 'attribute',
    그 외의 경우 'function'으로 기본 설정됩니다.

    Args:
        since:
            이 API가 더 이상 사용되지 않게 된 릴리스입니다.
        message:
            기본 더 이상 사용되지 않음 메시지를 재정의합니다. %(since)s,
            %(name)s, %(alternative)s, %(obj_type)s, %(addendum)s,
            및 %(removal)s 형식 지정자는 이 함수에 전달된
            각 인수의 값으로 대체됩니다.
        name:
            더 이상 사용되지 않는 객체의 이름입니다.
        alternative:
            사용자가 더 이상 사용되지 않는 API 대신 사용할 수 있는
            대체 API입니다. 제공된 경우 더 이상 사용되지 않음 경고가
            사용자에게 이 대안을 알려줍니다.
        alternative_import:
            사용자가 대신 사용할 수 있는 대체 import입니다.
        pending:
            `True`인 경우 DeprecationWarning 대신 `PendingDeprecationWarning`을
            사용합니다. removal과 함께 사용할 수 없습니다.
        obj_type:
            더 이상 사용되지 않는 객체 유형입니다.
        addendum:
            최종 메시지에 직접 추가되는 추가 텍스트입니다.
        removal:
            예상되는 제거 버전입니다. 기본값(빈 문자열)을 사용하면
            제거 버전이 since에서 자동으로 계산됩니다.
            제거 날짜를 예약하지 않으려면 다른 Falsy 값으로 설정하세요.
            pending과 함께 사용할 수 없습니다.
        package:
            더 이상 사용되지 않는 객체의 패키지입니다.

    Returns:
        함수나 클래스를 더 이상 사용되지 않음으로 표시하는 데코레이터입니다.

    ```python
    @deprecated("1.4.0")
    def the_function_to_deprecate():
        pass
    ```
    """
    _validate_deprecation_params(
        removal, alternative, alternative_import, pending=pending
    )

    def deprecate(
        obj: T,
        *,
        _obj_type: str = obj_type,
        _name: str = name,
        _message: str = message,
        _alternative: str = alternative,
        _alternative_import: str = alternative_import,
        _pending: bool = pending,
        _addendum: str = addendum,
        _package: str = package,
    ) -> T:
        """`deprecated`가 반환하는 데코레이터의 구현입니다."""

        def emit_warning() -> None:
            """경고를 발행합니다."""
            warn_deprecated(
                since,
                message=_message,
                name=_name,
                alternative=_alternative,
                alternative_import=_alternative_import,
                pending=_pending,
                obj_type=_obj_type,
                addendum=_addendum,
                removal=removal,
                package=_package,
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

        _package = _package or obj.__module__.split(".")[0].replace("_", "-")

        if isinstance(obj, type):
            if not _obj_type:
                _obj_type = "class"
            wrapped = obj.__init__  # type: ignore[misc]
            _name = _name or obj.__qualname__
            old_doc = obj.__doc__

            def finalize(wrapper: Callable[..., Any], new_doc: str) -> T:  # noqa: ARG001
                """클래스의 더 이상 사용되지 않음을 완료합니다."""
                # 일부 확장 객체에는 new_doc을 설정할 수 없습니다.
                with contextlib.suppress(AttributeError):
                    obj.__doc__ = new_doc

                def warn_if_direct_instance(
                    self: Any, *args: Any, **kwargs: Any
                ) -> Any:
                    """클래스가 더 이상 사용되지 않음을 경고합니다."""
                    nonlocal warned
                    if not warned and type(self) is obj and not is_caller_internal():
                        warned = True
                        emit_warning()
                    return wrapped(self, *args, **kwargs)

                obj.__init__ = functools.wraps(obj.__init__)(  # type: ignore[misc]
                    warn_if_direct_instance
                )
                return obj

        elif isinstance(obj, FieldInfoV1):
            wrapped = None
            if not _obj_type:
                _obj_type = "attribute"
            if not _name:
                msg = f"Field {obj} must have a name to be deprecated."
                raise ValueError(msg)
            old_doc = obj.description

            def finalize(wrapper: Callable[..., Any], new_doc: str) -> T:  # noqa: ARG001
                return cast(
                    "T",
                    FieldInfoV1(
                        default=obj.default,
                        default_factory=obj.default_factory,
                        description=new_doc,
                        alias=obj.alias,
                        exclude=obj.exclude,
                    ),
                )

        elif isinstance(obj, FieldInfo):
            wrapped = None
            if not _obj_type:
                _obj_type = "attribute"
            if not _name:
                msg = f"Field {obj} must have a name to be deprecated."
                raise ValueError(msg)
            old_doc = obj.description

            def finalize(wrapper: Callable[..., Any], new_doc: str) -> T:  # noqa: ARG001
                return cast(
                    "T",
                    FieldInfo(
                        default=obj.default,
                        default_factory=obj.default_factory,
                        description=new_doc,
                        alias=obj.alias,
                        exclude=obj.exclude,
                    ),
                )

        elif isinstance(obj, property):
            if not _obj_type:
                _obj_type = "attribute"
            wrapped = None
            _name = _name or cast("type | Callable", obj.fget).__qualname__
            old_doc = obj.__doc__

            class _DeprecatedProperty(property):
                """더 이상 사용되지 않는 프로퍼티입니다."""

                def __init__(
                    self,
                    fget: Callable[[Any], Any] | None = None,
                    fset: Callable[[Any, Any], None] | None = None,
                    fdel: Callable[[Any], None] | None = None,
                    doc: str | None = None,
                ) -> None:
                    super().__init__(fget, fset, fdel, doc)
                    self.__orig_fget = fget
                    self.__orig_fset = fset
                    self.__orig_fdel = fdel

                def __get__(self, instance: Any, owner: type | None = None) -> Any:
                    if instance is not None or owner is not None:
                        emit_warning()
                    if self.fget is None:
                        return None
                    return self.fget(instance)

                def __set__(self, instance: Any, value: Any) -> None:
                    if instance is not None:
                        emit_warning()
                    if self.fset is not None:
                        self.fset(instance, value)

                def __delete__(self, instance: Any) -> None:
                    if instance is not None:
                        emit_warning()
                    if self.fdel is not None:
                        self.fdel(instance)

                def __set_name__(self, owner: type | None, set_name: str) -> None:
                    nonlocal _name
                    if _name == "<lambda>":
                        _name = set_name

            def finalize(wrapper: Callable[..., Any], new_doc: str) -> T:  # noqa: ARG001
                """프로퍼티를 완료합니다."""
                return cast(
                    "T",
                    _DeprecatedProperty(
                        fget=obj.fget, fset=obj.fset, fdel=obj.fdel, doc=new_doc
                    ),
                )

        else:
            _name = _name or cast("type | Callable", obj).__qualname__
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

        old_doc = inspect.cleandoc(old_doc or "").strip("\n")

        # old_doc은 None일 수 있습니다
        if not old_doc:
            old_doc = ""

        # docstring을 수정하여 더 이상 사용되지 않음 표시를 포함합니다.
        if (
            _alternative
            and _alternative.rsplit(".", maxsplit=1)[-1].lower()
            == _alternative.rsplit(".", maxsplit=1)[-1]
        ) or _alternative:
            _alternative = f"`{_alternative}`"

        if (
            _alternative_import
            and _alternative_import.rsplit(".", maxsplit=1)[-1].lower()
            == _alternative_import.rsplit(".", maxsplit=1)[-1]
        ) or _alternative_import:
            _alternative_import = f"`{_alternative_import}`"

        components = [
            _message,
            f"Use {_alternative} instead." if _alternative else "",
            f"Use `{_alternative_import}` instead." if _alternative_import else "",
            _addendum,
        ]
        details = " ".join([component.strip() for component in components if component])
        package = _package or (
            _name.split(".")[0].replace("_", "-") if "." in _name else None
        )
        if removal:
            if removal.startswith("1.") and package and package.startswith("langchain"):
                removal_str = f"It will not be removed until {package}=={removal}."
            else:
                removal_str = f"It will be removed in {package}=={removal}."
        else:
            removal_str = ""
        new_doc = f"""\
!!! deprecated "{since} {details} {removal_str}"

{old_doc}\
"""

        if inspect.iscoroutinefunction(obj):
            return finalize(awarning_emitting_wrapper, new_doc)
        return finalize(warning_emitting_wrapper, new_doc)

    return deprecate


@contextlib.contextmanager
def suppress_langchain_deprecation_warning() -> Generator[None, None, None]:
    """LangChainDeprecationWarning을 억제하는 컨텍스트 관리자입니다."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LangChainDeprecationWarning)
        warnings.simplefilter("ignore", LangChainPendingDeprecationWarning)
        yield


def warn_deprecated(
    since: str,
    *,
    message: str = "",
    name: str = "",
    alternative: str = "",
    alternative_import: str = "",
    pending: bool = False,
    obj_type: str = "",
    addendum: str = "",
    removal: str = "",
    package: str = "",
) -> None:
    """표준화된 더 이상 사용되지 않음 경고를 표시합니다.

    Args:
        since:
            이 API가 더 이상 사용되지 않게 된 릴리스입니다.
        message:
            기본 더 이상 사용되지 않음 메시지를 재정의합니다. %(since)s,
            %(name)s, %(alternative)s, %(obj_type)s, %(addendum)s,
            및 %(removal)s 형식 지정자는 이 함수에 전달된
            각 인수의 값으로 대체됩니다.
        name:
            더 이상 사용되지 않는 객체의 이름입니다.
        alternative:
            사용자가 더 이상 사용되지 않는 API 대신 사용할 수 있는
            대체 API입니다. 제공된 경우 더 이상 사용되지 않음 경고가
            사용자에게 이 대안을 알려줍니다.
        alternative_import:
            사용자가 대신 사용할 수 있는 대체 import입니다.
        pending:
            `True`인 경우 DeprecationWarning 대신 `PendingDeprecationWarning`을
            사용합니다. removal과 함께 사용할 수 없습니다.
        obj_type:
            더 이상 사용되지 않는 객체 유형입니다.
        addendum:
            최종 메시지에 직접 추가되는 추가 텍스트입니다.
        removal:
            예상되는 제거 버전입니다. 기본값(빈 문자열)을 사용하면
            제거 버전이 since에서 자동으로 계산됩니다.
            제거 날짜를 예약하지 않으려면 다른 Falsy 값으로 설정하세요.
            pending과 함께 사용할 수 없습니다.
        package:
            더 이상 사용되지 않는 객체의 패키지입니다.
    """
    if not pending:
        if not removal:
            removal = f"in {removal}" if removal else "within ?? minor releases"
            msg = (
                f"Need to determine which default deprecation schedule to use. "
                f"{removal}"
            )
            raise NotImplementedError(msg)
        removal = f"in {removal}"

    if not message:
        message = ""
        package_ = (
            package or name.split(".", maxsplit=1)[0].replace("_", "-")
            if "." in name
            else "LangChain"
        )

        if obj_type:
            message += f"The {obj_type} `{name}`"
        else:
            message += f"`{name}`"

        if pending:
            message += " will be deprecated in a future version"
        else:
            message += f" was deprecated in {package_} {since}"

            if removal:
                message += f" and will be removed {removal}"

        if alternative_import:
            alt_package = alternative_import.split(".", maxsplit=1)[0].replace("_", "-")
            if alt_package == package_:
                message += f". Use {alternative_import} instead."
            else:
                alt_module, alt_name = alternative_import.rsplit(".", 1)
                message += (
                    f". An updated version of the {obj_type} exists in the "
                    f"{alt_package} package and should be used instead. To use it run "
                    f"`pip install -U {alt_package}` and import as "
                    f"`from {alt_module} import {alt_name}`."
                )
        elif alternative:
            message += f". Use {alternative} instead."

        if addendum:
            message += f" {addendum}"

    warning_cls = (
        LangChainPendingDeprecationWarning if pending else LangChainDeprecationWarning
    )
    warning = warning_cls(message)
    warnings.warn(warning, category=LangChainDeprecationWarning, stacklevel=4)


def surface_langchain_deprecation_warnings() -> None:
    """LangChain 더 이상 사용되지 않음 경고의 음소거를 해제합니다."""
    warnings.filterwarnings(
        "default",
        category=LangChainPendingDeprecationWarning,
    )

    warnings.filterwarnings(
        "default",
        category=LangChainDeprecationWarning,
    )


_P = ParamSpec("_P")
_R = TypeVar("_R")


def rename_parameter(
    *,
    since: str,
    removal: str,
    old: str,
    new: str,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """*func*의 매개변수 *old*가 *new*로 이름이 변경되었음을 나타내는 데코레이터입니다.

    *func*의 실제 구현은 *old*가 아닌 *new*를 사용해야 합니다. *old*가 *func*에 전달되면
    DeprecationWarning이 발행되고, *new*가 키워드로 전달되어도 *old*의 값이 사용됩니다.

    Args:
        since: 매개변수의 이름이 변경된 버전입니다.
        removal: 이전 매개변수가 제거될 버전입니다.
        old: 이전 매개변수 이름입니다.
        new: 새 매개변수 이름입니다.

    Returns:
        매개변수의 이름이 변경되었음을 나타내는 데코레이터입니다.

    Example:
        ```python
        @_api.rename_parameter("3.1", "bad_name", "good_name")
        def func(good_name): ...
        ```
    """

    def decorator(f: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(f)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            if new in kwargs and old in kwargs:
                msg = f"{f.__name__}() got multiple values for argument {new!r}"
                raise TypeError(msg)
            if old in kwargs:
                warn_deprecated(
                    since,
                    removal=removal,
                    message=f"The parameter `{old}` of `{f.__name__}` was "
                    f"deprecated in {since} and will be removed "
                    f"in {removal} Use `{new}` instead.",
                )
                kwargs[new] = kwargs.pop(old)
            return f(*args, **kwargs)

        return wrapper

    return decorator
