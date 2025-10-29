"""직렬화 가능한 기본 클래스입니다."""

import contextlib
import logging
from abc import ABC
from typing import (
    Any,
    Literal,
    TypedDict,
    cast,
)

from pydantic import BaseModel, ConfigDict
from pydantic.fields import FieldInfo
from typing_extensions import NotRequired, override

logger = logging.getLogger(__name__)


class BaseSerialized(TypedDict):
    """직렬화된 객체의 기본 클래스입니다."""

    lc: int
    """직렬화 형식의 버전입니다."""
    id: list[str]
    """객체의 고유 식별자입니다."""
    name: NotRequired[str]
    """객체의 이름입니다."""
    graph: NotRequired[dict[str, Any]]
    """객체의 그래프입니다."""


class SerializedConstructor(BaseSerialized):
    """직렬화된 생성자입니다."""

    type: Literal["constructor"]
    """객체의 타입입니다. `'constructor'`여야 합니다."""
    kwargs: dict[str, Any]
    """생성자 인자입니다."""


class SerializedSecret(BaseSerialized):
    """직렬화된 시크릿입니다."""

    type: Literal["secret"]
    """객체의 타입입니다. `'secret'`이어야 합니다."""


class SerializedNotImplemented(BaseSerialized):
    """직렬화되지 않은 구현입니다."""

    type: Literal["not_implemented"]
    """객체의 타입입니다. `'not_implemented'`여야 합니다."""
    repr: str | None
    """객체의 표현입니다."""


def try_neq_default(value: Any, key: str, model: BaseModel) -> bool:
    """값이 기본값과 다른지 확인을 시도합니다.

    Args:
        value: 값입니다.
        key: 키입니다.
        model: Pydantic 모델입니다.

    Returns:
        값이 기본값과 다른지 여부입니다.
    """
    field = type(model).model_fields[key]
    return _try_neq_default(value, field)


def _try_neq_default(value: Any, field: FieldInfo) -> bool:
    # Handle edge case: inequality of two objects does not evaluate to a bool (e.g. two
    # Pandas DataFrames).
    try:
        return bool(field.get_default() != value)
    except Exception as _:
        try:
            return all(field.get_default() != value)
        except Exception as _:
            try:
                return value is not field.default
            except Exception as _:
                return False


class Serializable(BaseModel, ABC):
    """직렬화 가능한 기본 클래스입니다.

    이 클래스는 객체를 JSON으로 직렬화하는 데 사용됩니다.

    다음 메서드와 속성에 의존합니다:

    - `is_lc_serializable`: 이 클래스는 직렬화 가능한가요?
        설계상, 클래스가 `Serializable`을 상속하더라도 기본적으로는
        직렬화할 수 없습니다. 이는 직렬화되지 말아야 할 객체가 실수로
        직렬화되는 것을 방지하기 위함입니다.
    - `get_lc_namespace`: LangChain 객체의 네임스페이스를 가져옵니다.
        역직렬화 중에 이 네임스페이스는 인스턴스화할 올바른 클래스를
        식별하는 데 사용됩니다.
        자세한 내용은 `langchain_core.load.load`의 `Reviver` 클래스를 참조하세요.
        역직렬화 중에 추가 매핑은 패키지 버전 간에 이동되거나
        이름이 변경된 클래스를 처리합니다.
    - `lc_secrets`: 생성자 인자 이름과 시크릿 ID의 맵입니다.
    - `lc_attributes`: 직렬화된 표현의 일부로 포함되어야 하는
        추가 속성 이름 목록입니다.
    """

    # Remove default BaseModel init docstring.
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """"""  # noqa: D419  # Intentional blank docstring
        super().__init__(*args, **kwargs)

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스는 직렬화 가능한가요?

        설계상, 클래스가 `Serializable`을 상속하더라도 기본적으로는
        직렬화할 수 없습니다. 이는 직렬화되지 말아야 할 객체가 실수로
        직렬화되는 것을 방지하기 위함입니다.

        Returns:
            클래스가 직렬화 가능한지 여부입니다. 기본값은 `False`입니다.
        """
        return False

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        예를 들어, 클래스가 `langchain.llms.openai.OpenAI`인 경우,
        네임스페이스는 `["langchain", "llms", "openai"]`입니다.

        Returns:
            네임스페이스입니다.
        """
        return cls.__module__.split(".")

    @property
    def lc_secrets(self) -> dict[str, str]:
        """생성자 인자 이름과 시크릿 ID의 맵입니다.

        예를 들어, `{"openai_api_key": "OPENAI_API_KEY"}`
        """
        return {}

    @property
    def lc_attributes(self) -> dict:
        """직렬화된 kwargs에 포함되어야 하는 속성 이름 목록입니다.

        이러한 속성은 생성자에서 허용되어야 합니다.

        기본값은 빈 딕셔너리입니다.
        """
        return {}

    @classmethod
    def lc_id(cls) -> list[str]:
        """직렬화 목적으로 이 클래스의 고유 식별자를 반환합니다.

        고유 식별자는 객체의 경로를 설명하는 문자열 목록입니다.

        예를 들어, `langchain.llms.openai.OpenAI` 클래스의 경우,
        ID는 `["langchain", "llms", "openai", "OpenAI"]`입니다.
        """
        # Pydantic generics change the class name. So we need to do the following
        if (
            "origin" in cls.__pydantic_generic_metadata__
            and cls.__pydantic_generic_metadata__["origin"] is not None
        ):
            original_name = cls.__pydantic_generic_metadata__["origin"].__name__
        else:
            original_name = cls.__name__
        return [*cls.get_lc_namespace(), original_name]

    model_config = ConfigDict(
        extra="ignore",
    )

    @override
    def __repr_args__(self) -> Any:
        return [
            (k, v)
            for k, v in super().__repr_args__()
            if (k not in type(self).model_fields or try_neq_default(v, k, self))
        ]

    def to_json(self) -> SerializedConstructor | SerializedNotImplemented:
        """객체를 JSON으로 직렬화합니다.

        Raises:
            ValueError: 클래스에 사용 중단된 속성이 있는 경우 발생합니다.

        Returns:
            JSON 직렬화 가능한 객체 또는 `SerializedNotImplemented` 객체입니다.
        """
        if not self.is_lc_serializable():
            return self.to_json_not_implemented()

        model_fields = type(self).model_fields
        secrets = {}
        # Get latest values for kwargs if there is an attribute with same name
        lc_kwargs = {}
        for k, v in self:
            if not _is_field_useful(self, k, v):
                continue
            # Do nothing if the field is excluded
            if k in model_fields and model_fields[k].exclude:
                continue

            lc_kwargs[k] = getattr(self, k, v)

        # Merge the lc_secrets and lc_attributes from every class in the MRO
        for cls in [None, *self.__class__.mro()]:
            # Once we get to Serializable, we're done
            if cls is Serializable:
                break

            if cls:
                deprecated_attributes = [
                    "lc_namespace",
                    "lc_serializable",
                ]

                for attr in deprecated_attributes:
                    if hasattr(cls, attr):
                        msg = (
                            f"Class {self.__class__} has a deprecated "
                            f"attribute {attr}. Please use the corresponding "
                            f"classmethod instead."
                        )
                        raise ValueError(msg)

            # Get a reference to self bound to each class in the MRO
            this = cast("Serializable", self if cls is None else super(cls, self))

            secrets.update(this.lc_secrets)
            # Now also add the aliases for the secrets
            # This ensures known secret aliases are hidden.
            # Note: this does NOT hide any other extra kwargs
            # that are not present in the fields.
            for key in list(secrets):
                value = secrets[key]
                if (key in model_fields) and (
                    alias := model_fields[key].alias
                ) is not None:
                    secrets[alias] = value
            lc_kwargs.update(this.lc_attributes)

        # include all secrets, even if not specified in kwargs
        # as these secrets may be passed as an environment variable instead
        for key in secrets:
            secret_value = getattr(self, key, None) or lc_kwargs.get(key)
            if secret_value is not None:
                lc_kwargs.update({key: secret_value})

        return {
            "lc": 1,
            "type": "constructor",
            "id": self.lc_id(),
            "kwargs": lc_kwargs
            if not secrets
            else _replace_secrets(lc_kwargs, secrets),
        }

    def to_json_not_implemented(self) -> SerializedNotImplemented:
        """'구현되지 않음' 객체를 직렬화합니다.

        Returns:
            `SerializedNotImplemented`입니다.
        """
        return to_json_not_implemented(self)


def _is_field_useful(inst: Serializable, key: str, value: Any) -> bool:
    """필드가 생성자 인자로 유용한지 확인합니다.

    Args:
        inst: 인스턴스입니다.
        key: 키입니다.
        value: 값입니다.

    Returns:
        필드가 유용한지 여부입니다. 필드가 필수인 경우 유용합니다.
        필드가 필수가 아닌 경우, 값이 `None`이 아니면 유용합니다.
        필드가 필수가 아니고 값이 `None`인 경우, 기본값이 값과
        다르면 유용합니다.
    """
    field = type(inst).model_fields.get(key)
    if not field:
        return False

    if field.is_required():
        return True

    # Handle edge case: a value cannot be converted to a boolean (e.g. a
    # Pandas DataFrame).
    try:
        value_is_truthy = bool(value)
    except Exception as _:
        value_is_truthy = False

    if value_is_truthy:
        return True

    # Value is still falsy here!
    if field.default_factory is dict and isinstance(value, dict):
        return False

    # Value is still falsy here!
    if field.default_factory is list and isinstance(value, list):
        return False

    value_neq_default = _try_neq_default(value, field)

    # If value is falsy and does not match the default
    return value_is_truthy or value_neq_default


def _replace_secrets(
    root: dict[Any, Any], secrets_map: dict[str, str]
) -> dict[Any, Any]:
    result = root.copy()
    for path, secret_id in secrets_map.items():
        [*parts, last] = path.split(".")
        current = result
        for part in parts:
            if part not in current:
                break
            current[part] = current[part].copy()
            current = current[part]
        if last in current:
            current[last] = {
                "lc": 1,
                "type": "secret",
                "id": [secret_id],
            }
    return result


def to_json_not_implemented(obj: object) -> SerializedNotImplemented:
    """'구현되지 않음' 객체를 직렬화합니다.

    Args:
        obj: 직렬화할 객체입니다.

    Returns:
        `SerializedNotImplemented`입니다.
    """
    id_: list[str] = []
    try:
        if hasattr(obj, "__name__"):
            id_ = [*obj.__module__.split("."), obj.__name__]
        elif hasattr(obj, "__class__"):
            id_ = [*obj.__class__.__module__.split("."), obj.__class__.__name__]
    except Exception:
        logger.debug("Failed to serialize object", exc_info=True)

    result: SerializedNotImplemented = {
        "lc": 1,
        "type": "not_implemented",
        "id": id_,
        "repr": None,
    }
    with contextlib.suppress(Exception):
        result["repr"] = repr(obj)
    return result
