"""환경 변수 유틸리티."""

from __future__ import annotations

import os
from typing import Any


def env_var_is_set(env_var: str) -> bool:
    """환경 변수가 설정되어 있는지 확인합니다.

    Args:
        env_var: 환경 변수의 이름.

    Returns:
        환경 변수가 설정되어 있으면 `True`, 그렇지 않으면 `False`.
    """
    return env_var in os.environ and os.environ[env_var] not in {
        "",
        "0",
        "false",
        "False",
    }


def get_from_dict_or_env(
    data: dict[str, Any],
    key: str | list[str],
    env_key: str,
    default: str | None = None,
) -> str:
    """딕셔너리 또는 환경 변수에서 값을 가져옵니다.

    Args:
        data: 키를 찾을 딕셔너리.
        key: 딕셔너리에서 찾을 키. 순서대로 시도할 키의 리스트일 수 있습니다.
        env_key: 키가 딕셔너리에 없을 경우 찾을 환경 변수.
        default: 키가 딕셔너리나 환경 변수에 없을 경우 반환할 기본값.

    Returns:
        딕셔너리 값 또는 환경 변수 값.
    """
    if isinstance(key, (list, tuple)):
        for k in key:
            if value := data.get(k):
                return value

    if isinstance(key, str) and key in data and data[key]:
        return data[key]

    key_for_err = key[0] if isinstance(key, (list, tuple)) else key

    return get_from_env(key_for_err, env_key, default=default)


def get_from_env(key: str, env_key: str, default: str | None = None) -> str:
    """딕셔너리 또는 환경 변수에서 값을 가져옵니다.

    Args:
        key: 딕셔너리에서 찾을 키.
        env_key: 키가 딕셔너리에 없을 경우 찾을 환경 변수.
        default: 키가 딕셔너리나 환경 변수에 없을 경우 반환할 기본값.

    Returns:
        키의 값.

    Raises:
        ValueError: 키가 딕셔너리에 없고 기본값이 제공되지 않았거나
            환경 변수가 설정되지 않은 경우.
    """
    if env_value := os.getenv(env_key):
        return env_value
    if default is not None:
        return default
    msg = (
        f"Did not find {key}, please add an environment variable"
        f" `{env_key}` which contains it, or pass"
        f" `{key}` as a named parameter."
    )
    raise ValueError(msg)
