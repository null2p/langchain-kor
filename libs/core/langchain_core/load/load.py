"""JSON 문자열 또는 객체로부터 LangChain 객체를 로드합니다."""

import importlib
import json
import os
from typing import Any

from langchain_core._api import beta
from langchain_core.load.mapping import (
    _JS_SERIALIZABLE_MAPPING,
    _OG_SERIALIZABLE_MAPPING,
    OLD_CORE_NAMESPACES_MAPPING,
    SERIALIZABLE_MAPPING,
)
from langchain_core.load.serializable import Serializable

DEFAULT_NAMESPACES = [
    "langchain",
    "langchain_core",
    "langchain_community",
    "langchain_anthropic",
    "langchain_groq",
    "langchain_google_genai",
    "langchain_aws",
    "langchain_openai",
    "langchain_google_vertexai",
    "langchain_mistralai",
    "langchain_fireworks",
    "langchain_xai",
    "langchain_sambanova",
    "langchain_perplexity",
]
# Namespaces for which only deserializing via the SERIALIZABLE_MAPPING is allowed.
# Load by path is not allowed.
DISALLOW_LOAD_FROM_PATH = [
    "langchain_community",
    "langchain",
]

ALL_SERIALIZABLE_MAPPINGS = {
    **SERIALIZABLE_MAPPING,
    **OLD_CORE_NAMESPACES_MAPPING,
    **_OG_SERIALIZABLE_MAPPING,
    **_JS_SERIALIZABLE_MAPPING,
}


class Reviver:
    """JSON 객체용 복원기입니다."""

    def __init__(
        self,
        secrets_map: dict[str, str] | None = None,
        valid_namespaces: list[str] | None = None,
        secrets_from_env: bool = True,  # noqa: FBT001,FBT002
        additional_import_mappings: dict[tuple[str, ...], tuple[str, ...]]
        | None = None,
        *,
        ignore_unserializable_fields: bool = False,
    ) -> None:
        """복원기를 초기화합니다.

        Args:
            secrets_map: 로드할 시크릿의 맵입니다. 시크릿이 맵에서 발견되지 않으면
                `secrets_from_env`가 True일 때 환경 변수에서 로드됩니다.
            valid_namespaces: 역직렬화를 허용할 추가 네임스페이스(모듈) 목록입니다.
            secrets_from_env: 환경 변수에서 시크릿을 로드할지 여부입니다.
            additional_import_mappings: 추가 네임스페이스 매핑 딕셔너리입니다.
                기본 매핑을 재정의하거나 새 매핑을 추가하는 데 사용할 수 있습니다.
            ignore_unserializable_fields: 직렬화할 수 없는 필드를 무시할지 여부입니다.
        """
        self.secrets_from_env = secrets_from_env
        self.secrets_map = secrets_map or {}
        # By default, only support langchain, but user can pass in additional namespaces
        self.valid_namespaces = (
            [*DEFAULT_NAMESPACES, *valid_namespaces]
            if valid_namespaces
            else DEFAULT_NAMESPACES
        )
        self.additional_import_mappings = additional_import_mappings or {}
        self.import_mappings = (
            {
                **ALL_SERIALIZABLE_MAPPINGS,
                **self.additional_import_mappings,
            }
            if self.additional_import_mappings
            else ALL_SERIALIZABLE_MAPPINGS
        )
        self.ignore_unserializable_fields = ignore_unserializable_fields

    def __call__(self, value: dict[str, Any]) -> Any:
        """값을 복원합니다.

        Args:
            value: 복원할 값입니다.

        Returns:
            복원된 값입니다.

        Raises:
            ValueError: 네임스페이스가 유효하지 않은 경우 발생합니다.
            ValueError: 현재 버전의 langchain-core에서 역직렬화할 수 없는 것을
                역직렬화하려고 시도하는 경우 발생합니다.
            NotImplementedError: 객체가 구현되지 않았고
                `ignore_unserializable_fields`가 False인 경우 발생합니다.
        """
        if (
            value.get("lc") == 1
            and value.get("type") == "secret"
            and value.get("id") is not None
        ):
            [key] = value["id"]
            if key in self.secrets_map:
                return self.secrets_map[key]
            if self.secrets_from_env and key in os.environ and os.environ[key]:
                return os.environ[key]
            return None

        if (
            value.get("lc") == 1
            and value.get("type") == "not_implemented"
            and value.get("id") is not None
        ):
            if self.ignore_unserializable_fields:
                return None
            msg = (
                "Trying to load an object that doesn't implement "
                f"serialization: {value}"
            )
            raise NotImplementedError(msg)

        if (
            value.get("lc") == 1
            and value.get("type") == "constructor"
            and value.get("id") is not None
        ):
            [*namespace, name] = value["id"]
            mapping_key = tuple(value["id"])

            if (
                namespace[0] not in self.valid_namespaces
                # The root namespace ["langchain"] is not a valid identifier.
                or namespace == ["langchain"]
            ):
                msg = f"Invalid namespace: {value}"
                raise ValueError(msg)
            # Has explicit import path.
            if mapping_key in self.import_mappings:
                import_path = self.import_mappings[mapping_key]
                # Split into module and name
                import_dir, name = import_path[:-1], import_path[-1]
                # Import module
                mod = importlib.import_module(".".join(import_dir))
            elif namespace[0] in DISALLOW_LOAD_FROM_PATH:
                msg = (
                    "Trying to deserialize something that cannot "
                    "be deserialized in current version of langchain-core: "
                    f"{mapping_key}."
                )
                raise ValueError(msg)
            # Otherwise, treat namespace as path.
            else:
                mod = importlib.import_module(".".join(namespace))

            cls = getattr(mod, name)

            # The class must be a subclass of Serializable.
            if not issubclass(cls, Serializable):
                msg = f"Invalid namespace: {value}"
                raise ValueError(msg)

            # We don't need to recurse on kwargs
            # as json.loads will do that for us.
            kwargs = value.get("kwargs", {})
            return cls(**kwargs)

        return value


@beta()
def loads(
    text: str,
    *,
    secrets_map: dict[str, str] | None = None,
    valid_namespaces: list[str] | None = None,
    secrets_from_env: bool = True,
    additional_import_mappings: dict[tuple[str, ...], tuple[str, ...]] | None = None,
    ignore_unserializable_fields: bool = False,
) -> Any:
    """JSON 문자열로부터 LangChain 클래스를 복원합니다.

    `load(json.loads(text))`와 동일합니다.

    Args:
        text: 로드할 문자열입니다.
        secrets_map: 로드할 시크릿의 맵입니다. 시크릿이 맵에서 발견되지 않으면
            `secrets_from_env`가 True일 때 환경 변수에서 로드됩니다.
        valid_namespaces: 역직렬화를 허용할 추가 네임스페이스(모듈) 목록입니다.
        secrets_from_env: 환경 변수에서 시크릿을 로드할지 여부입니다.
        additional_import_mappings: 추가 네임스페이스 매핑 딕셔너리입니다.
            기본 매핑을 재정의하거나 새 매핑을 추가하는 데 사용할 수 있습니다.
        ignore_unserializable_fields: 직렬화할 수 없는 필드를 무시할지 여부입니다.

    Returns:
        복원된 LangChain 객체입니다.
    """
    return json.loads(
        text,
        object_hook=Reviver(
            secrets_map,
            valid_namespaces,
            secrets_from_env,
            additional_import_mappings,
            ignore_unserializable_fields=ignore_unserializable_fields,
        ),
    )


@beta()
def load(
    obj: Any,
    *,
    secrets_map: dict[str, str] | None = None,
    valid_namespaces: list[str] | None = None,
    secrets_from_env: bool = True,
    additional_import_mappings: dict[tuple[str, ...], tuple[str, ...]] | None = None,
    ignore_unserializable_fields: bool = False,
) -> Any:
    """JSON 객체로부터 LangChain 클래스를 복원합니다.

    이미 파싱된 JSON 객체가 있는 경우 사용합니다.
    예: `json.load` 또는 `orjson.loads`를 통해 얻은 경우.

    Args:
        obj: 로드할 객체입니다.
        secrets_map: 로드할 시크릿의 맵입니다. 시크릿이 맵에서 발견되지 않으면
            `secrets_from_env`가 True일 때 환경 변수에서 로드됩니다.
        valid_namespaces: 역직렬화를 허용할 추가 네임스페이스(모듈) 목록입니다.
        secrets_from_env: 환경 변수에서 시크릿을 로드할지 여부입니다.
        additional_import_mappings: 추가 네임스페이스 매핑 딕셔너리입니다.
            기본 매핑을 재정의하거나 새 매핑을 추가하는 데 사용할 수 있습니다.
        ignore_unserializable_fields: 직렬화할 수 없는 필드를 무시할지 여부입니다.

    Returns:
        복원된 LangChain 객체입니다.
    """
    reviver = Reviver(
        secrets_map,
        valid_namespaces,
        secrets_from_env,
        additional_import_mappings,
        ignore_unserializable_fields=ignore_unserializable_fields,
    )

    def _load(obj: Any) -> Any:
        if isinstance(obj, dict):
            # Need to revive leaf nodes before reviving this node
            loaded_obj = {k: _load(v) for k, v in obj.items()}
            return reviver(loaded_obj)
        if isinstance(obj, list):
            return [_load(o) for o in obj]
        return obj

    return _load(obj)
