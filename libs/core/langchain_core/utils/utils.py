"""범용 유틸리티 함수."""

import contextlib
import datetime
import functools
import importlib
import os
import warnings
from collections.abc import Callable, Iterator, Sequence
from importlib.metadata import version
from typing import Any, overload
from uuid import uuid4

from packaging.version import parse
from pydantic import SecretStr
from requests import HTTPError, Response
from typing_extensions import override

from langchain_core.utils.pydantic import (
    is_pydantic_v1_subclass,
)


def xor_args(*arg_groups: tuple[str, ...]) -> Callable:
    """지정된 키워드 인자가 상호 배타적인지 검증합니다.

    Args:
        *arg_groups: 상호 배타적인 키워드 인자의 그룹.

    Returns:
        지정된 키워드 인자가 상호 배타적인지 검증하는 데코레이터.
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """각 그룹에서 정확히 하나의 인자가 None이 아닌지 검증합니다."""
            counts = [
                sum(1 for arg in arg_group if kwargs.get(arg) is not None)
                for arg_group in arg_groups
            ]
            invalid_groups = [i for i, count in enumerate(counts) if count != 1]
            if invalid_groups:
                invalid_group_names = [", ".join(arg_groups[i]) for i in invalid_groups]
                msg = (
                    "Exactly one argument in each of the following"
                    " groups must be defined:"
                    f" {', '.join(invalid_group_names)}"
                )
                raise ValueError(msg)
            return func(*args, **kwargs)

        return wrapper

    return decorator


def raise_for_status_with_text(response: Response) -> None:
    """응답 텍스트와 함께 에러를 발생시킵니다.

    Args:
        response: 에러를 확인할 응답.

    Raises:
        ValueError: 응답에 에러 상태 코드가 있는 경우.
    """
    try:
        response.raise_for_status()
    except HTTPError as e:
        raise ValueError(response.text) from e


@contextlib.contextmanager
def mock_now(dt_value: datetime.datetime) -> Iterator[type]:
    """유닛 테스트에서 datetime.now()를 모킹하기 위한 컨텍스트 매니저.

    Args:
        dt_value: datetime.now()에 사용할 datetime 값.

    Yields:
        모킹된 datetime 클래스.

    Example:
        ```python
        with mock_now(datetime.datetime(2011, 2, 3, 10, 11)):
            assert datetime.datetime.now() == datetime.datetime(2011, 2, 3, 10, 11)
        ```
    """

    class MockDateTime(datetime.datetime):
        """고정된 datetime으로 datetime.datetime.now()를 모킹합니다."""

        @classmethod
        @override
        def now(cls, tz: datetime.tzinfo | None = None) -> "MockDateTime":
            # Create a copy of dt_value.
            return MockDateTime(
                dt_value.year,
                dt_value.month,
                dt_value.day,
                dt_value.hour,
                dt_value.minute,
                dt_value.second,
                dt_value.microsecond,
                dt_value.tzinfo,
            )

    real_datetime = datetime.datetime
    datetime.datetime = MockDateTime  # type: ignore[misc]
    try:
        yield datetime.datetime
    finally:
        datetime.datetime = real_datetime  # type: ignore[misc]


def guard_import(
    module_name: str, *, pip_name: str | None = None, package: str | None = None
) -> Any:
    """모듈을 동적으로 임포트합니다.

    모듈이 설치되지 않은 경우 예외를 발생시킵니다.

    Args:
        module_name: 임포트할 모듈의 이름.
        pip_name: pip로 설치할 모듈의 이름.
        package: 모듈을 임포트할 패키지.

    Returns:
        임포트된 모듈.

    Raises:
        ImportError: 모듈이 설치되지 않은 경우.
    """
    try:
        module = importlib.import_module(module_name, package)
    except (ImportError, ModuleNotFoundError) as e:
        pip_name = pip_name or module_name.split(".", maxsplit=1)[0].replace("_", "-")
        msg = (
            f"Could not import {module_name} python package. "
            f"Please install it with `pip install {pip_name}`."
        )
        raise ImportError(msg) from e
    return module


def check_package_version(
    package: str,
    lt_version: str | None = None,
    lte_version: str | None = None,
    gt_version: str | None = None,
    gte_version: str | None = None,
) -> None:
    """패키지의 버전을 확인합니다.

    Args:
        package: 패키지의 이름.
        lt_version: 버전이 이보다 작아야 합니다.
        lte_version: 버전이 이보다 작거나 같아야 합니다.
        gt_version: 버전이 이보다 커야 합니다.
        gte_version: 버전이 이보다 크거나 같아야 합니다.


    Raises:
        ValueError: 패키지 버전이 요구 사항을 충족하지 않는 경우.
    """
    imported_version = parse(version(package))
    if lt_version is not None and imported_version >= parse(lt_version):
        msg = (
            f"Expected {package} version to be < {lt_version}. Received "
            f"{imported_version}."
        )
        raise ValueError(msg)
    if lte_version is not None and imported_version > parse(lte_version):
        msg = (
            f"Expected {package} version to be <= {lte_version}. Received "
            f"{imported_version}."
        )
        raise ValueError(msg)
    if gt_version is not None and imported_version <= parse(gt_version):
        msg = (
            f"Expected {package} version to be > {gt_version}. Received "
            f"{imported_version}."
        )
        raise ValueError(msg)
    if gte_version is not None and imported_version < parse(gte_version):
        msg = (
            f"Expected {package} version to be >= {gte_version}. Received "
            f"{imported_version}."
        )
        raise ValueError(msg)


def get_pydantic_field_names(pydantic_cls: Any) -> set[str]:
    """pydantic 클래스의 필드 이름(별칭 포함)을 가져옵니다.

    Args:
        pydantic_cls: Pydantic 클래스.

    Returns:
        필드 이름.
    """
    all_required_field_names = set()
    if is_pydantic_v1_subclass(pydantic_cls):
        for field in pydantic_cls.__fields__.values():
            all_required_field_names.add(field.name)
            if field.has_alias:
                all_required_field_names.add(field.alias)
    else:  # Assuming pydantic 2 for now
        for name, field in pydantic_cls.model_fields.items():
            all_required_field_names.add(name)
            if field.alias:
                all_required_field_names.add(field.alias)
    return all_required_field_names


def _build_model_kwargs(
    values: dict[str, Any],
    all_required_field_names: set[str],
) -> dict[str, Any]:
    """Build "model_kwargs" param from Pydantic constructor values.

    Args:
        values: All init args passed in by user.
        all_required_field_names: All required field names for the pydantic class.

    Returns:
        Extra kwargs.

    Raises:
        ValueError: If a field is specified in both values and extra_kwargs.
        ValueError: If a field is specified in model_kwargs.
    """
    extra_kwargs = values.get("model_kwargs", {})
    for field_name in list(values):
        if field_name in extra_kwargs:
            msg = f"Found {field_name} supplied twice."
            raise ValueError(msg)
        if field_name not in all_required_field_names:
            warnings.warn(
                f"""WARNING! {field_name} is not default parameter.
                {field_name} was transferred to model_kwargs.
                Please confirm that {field_name} is what you intended.""",
                stacklevel=7,
            )
            extra_kwargs[field_name] = values.pop(field_name)

    invalid_model_kwargs = all_required_field_names.intersection(extra_kwargs.keys())
    if invalid_model_kwargs:
        warnings.warn(
            f"Parameters {invalid_model_kwargs} should be specified explicitly. "
            f"Instead they were passed in as part of `model_kwargs` parameter.",
            stacklevel=7,
        )
        for k in invalid_model_kwargs:
            values[k] = extra_kwargs.pop(k)

    values["model_kwargs"] = extra_kwargs
    return values


# DON'T USE! Kept for backwards-compatibility but should never have been public.
def build_extra_kwargs(
    extra_kwargs: dict[str, Any],
    values: dict[str, Any],
    all_required_field_names: set[str],
) -> dict[str, Any]:
    """Build extra kwargs from values and extra_kwargs.

    Args:
        extra_kwargs: Extra kwargs passed in by user.
        values: Values passed in by user.
        all_required_field_names: All required field names for the pydantic class.

    Returns:
        Extra kwargs.

    Raises:
        ValueError: If a field is specified in both values and extra_kwargs.
        ValueError: If a field is specified in model_kwargs.
    """
    for field_name in list(values):
        if field_name in extra_kwargs:
            msg = f"Found {field_name} supplied twice."
            raise ValueError(msg)
        if field_name not in all_required_field_names:
            warnings.warn(
                f"""WARNING! {field_name} is not default parameter.
                {field_name} was transferred to model_kwargs.
                Please confirm that {field_name} is what you intended.""",
                stacklevel=7,
            )
            extra_kwargs[field_name] = values.pop(field_name)

    invalid_model_kwargs = all_required_field_names.intersection(extra_kwargs.keys())
    if invalid_model_kwargs:
        msg = (
            f"Parameters {invalid_model_kwargs} should be specified explicitly. "
            f"Instead they were passed in as part of `model_kwargs` parameter."
        )
        raise ValueError(msg)

    return extra_kwargs


def convert_to_secret_str(value: SecretStr | str) -> SecretStr:
    """필요한 경우 문자열을 SecretStr로 변환합니다.

    Args:
        value: 변환할 값.

    Returns:
        SecretStr 값.
    """
    if isinstance(value, SecretStr):
        return value
    return SecretStr(value)


class _NoDefaultType:
    """Type to indicate no default value is provided."""


_NoDefault = _NoDefaultType()


@overload
def from_env(key: str, /) -> Callable[[], str]: ...


@overload
def from_env(key: str, /, *, default: str) -> Callable[[], str]: ...


@overload
def from_env(key: Sequence[str], /, *, default: str) -> Callable[[], str]: ...


@overload
def from_env(key: str, /, *, error_message: str) -> Callable[[], str]: ...


@overload
def from_env(
    key: str | Sequence[str], /, *, default: str, error_message: str | None
) -> Callable[[], str]: ...


@overload
def from_env(
    key: str, /, *, default: None, error_message: str | None
) -> Callable[[], str | None]: ...


@overload
def from_env(
    key: str | Sequence[str], /, *, default: None
) -> Callable[[], str | None]: ...


def from_env(
    key: str | Sequence[str],
    /,
    *,
    default: str | _NoDefaultType | None = _NoDefault,
    error_message: str | None = None,
) -> Callable[[], str] | Callable[[], str | None]:
    """환경 변수에서 값을 가져오는 팩토리 메서드를 생성합니다.

    Args:
        key: 찾을 환경 변수. 키의 리스트가 제공된 경우,
            환경에서 발견된 첫 번째 키가 사용됩니다.
            키를 찾을 수 없는 경우 기본값이 설정되어 있으면 사용되고,
            그렇지 않으면 에러가 발생합니다.
        default: 환경 변수가 설정되지 않은 경우 반환할 기본값.
        error_message: 키를 찾을 수 없고 기본값이 제공되지 않은 경우
            발생시킬 에러 메시지.
            ValueError로 발생됩니다.

    Returns:
        환경에서 값을 찾는 팩토리 메서드.
    """

    def get_from_env_fn() -> str | None:
        """환경 변수에서 값을 가져옵니다.

        Raises:
            ValueError: 환경 변수가 설정되지 않고 기본값이 제공되지 않은 경우.

        Returns:
            환경에서 가져온 값.
        """
        if isinstance(key, (list, tuple)):
            for k in key:
                if k in os.environ:
                    return os.environ[k]
        if isinstance(key, str) and key in os.environ:
            return os.environ[key]

        if isinstance(default, (str, type(None))):
            return default
        if error_message:
            raise ValueError(error_message)
        msg = (
            f"Did not find {key}, please add an environment variable"
            f" `{key}` which contains it, or pass"
            f" `{key}` as a named parameter."
        )
        raise ValueError(msg)

    return get_from_env_fn


@overload
def secret_from_env(key: str | Sequence[str], /) -> Callable[[], SecretStr]: ...


@overload
def secret_from_env(key: str, /, *, default: str) -> Callable[[], SecretStr]: ...


@overload
def secret_from_env(
    key: str | Sequence[str], /, *, default: None
) -> Callable[[], SecretStr | None]: ...


@overload
def secret_from_env(key: str, /, *, error_message: str) -> Callable[[], SecretStr]: ...


def secret_from_env(
    key: str | Sequence[str],
    /,
    *,
    default: str | _NoDefaultType | None = _NoDefault,
    error_message: str | None = None,
) -> Callable[[], SecretStr | None] | Callable[[], SecretStr]:
    """환경 변수에서 시크릿을 가져옵니다.

    Args:
        key: 찾을 환경 변수.
        default: 환경 변수가 설정되지 않은 경우 반환할 기본값.
        error_message: 키를 찾을 수 없고 기본값이 제공되지 않은 경우
            발생시킬 에러 메시지.
            ValueError로 발생됩니다.

    Returns:
        환경에서 시크릿을 찾는 팩토리 메서드.
    """

    def get_secret_from_env() -> SecretStr | None:
        """환경 변수에서 값을 가져옵니다.

        Raises:
            ValueError: 환경 변수가 설정되지 않고 기본값이 제공되지 않은 경우.

        Returns:
            환경에서 가져온 시크릿.
        """
        if isinstance(key, (list, tuple)):
            for k in key:
                if k in os.environ:
                    return SecretStr(os.environ[k])
        if isinstance(key, str) and key in os.environ:
            return SecretStr(os.environ[key])
        if isinstance(default, str):
            return SecretStr(default)
        if default is None:
            return None
        if error_message:
            raise ValueError(error_message)
        msg = (
            f"Did not find {key}, please add an environment variable"
            f" `{key}` which contains it, or pass"
            f" `{key}` as a named parameter."
        )
        raise ValueError(msg)

    return get_secret_from_env


LC_AUTO_PREFIX = "lc_"
"""메시지 및 콘텐츠 블록을 위한 LangChain 자동 생성 ID 접두사."""

LC_ID_PREFIX = "lc_run-"
"""내부 추적/콜백 시스템 식별자.

사용처:
- 추적. 모든 LangChain 작업 (LLM 호출, 체인 실행, 도구 사용 등)은
  고유한 run_id (UUID)를 얻습니다
- 작업 간 부모-자식 관계 추적을 가능하게 합니다
"""


def ensure_id(id_val: str | None) -> str:
    """ID가 유효한 문자열인지 확인하고, 제공되지 않은 경우 새 UUID를 생성합니다.

    자동 생성된 UUID는 LangChain에서 생성된 ID임을 나타내기 위해
    `'lc_'` 접두사가 붙습니다.

    Args:
        id_val: 검증할 선택적 문자열 ID 값.

    Returns:
        문자열 ID, 검증된 제공 값이거나 새로 생성된 UUID4.
    """
    return id_val or f"{LC_AUTO_PREFIX}{uuid4()}"
