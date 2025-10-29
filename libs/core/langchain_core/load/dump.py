"""객체를 JSON으로 덤프합니다."""

import json
from typing import Any

from pydantic import BaseModel

from langchain_core.load.serializable import Serializable, to_json_not_implemented
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration


def default(obj: Any) -> Any:
    """객체의 기본값을 반환합니다.

    Args:
        obj: Serializable 객체인 경우 JSON으로 직렬화할 객체입니다.

    Returns:
        JSON 직렬화 가능한 객체 또는 SerializedNotImplemented 객체입니다.
    """
    if isinstance(obj, Serializable):
        return obj.to_json()
    return to_json_not_implemented(obj)


def _dump_pydantic_models(obj: Any) -> Any:
    if (
        isinstance(obj, ChatGeneration)
        and isinstance(obj.message, AIMessage)
        and (parsed := obj.message.additional_kwargs.get("parsed"))
        and isinstance(parsed, BaseModel)
    ):
        obj_copy = obj.model_copy(deep=True)
        obj_copy.message.additional_kwargs["parsed"] = parsed.model_dump()
        return obj_copy
    return obj


def dumps(obj: Any, *, pretty: bool = False, **kwargs: Any) -> str:
    """객체의 JSON 문자열 표현을 반환합니다.

    Args:
        obj: 덤프할 객체입니다.
        pretty: JSON을 보기 좋게 출력할지 여부입니다. `True`인 경우, JSON이
            2칸 들여쓰기됩니다(`kwargs`의 일부로 indent가 제공되지 않은 경우).
        **kwargs: `json.dumps`에 전달할 추가 인자입니다.

    Returns:
        객체의 JSON 문자열 표현입니다.

    Raises:
        ValueError: `default`가 kwarg로 전달된 경우 발생합니다.
    """
    if "default" in kwargs:
        msg = "`default` should not be passed to dumps"
        raise ValueError(msg)
    try:
        obj = _dump_pydantic_models(obj)
        if pretty:
            indent = kwargs.pop("indent", 2)
            return json.dumps(obj, default=default, indent=indent, **kwargs)
        return json.dumps(obj, default=default, **kwargs)
    except TypeError:
        if pretty:
            indent = kwargs.pop("indent", 2)
            return json.dumps(to_json_not_implemented(obj), indent=indent, **kwargs)
        return json.dumps(to_json_not_implemented(obj), **kwargs)


def dumpd(obj: Any) -> Any:
    """객체의 딕셔너리 표현을 반환합니다.

    Args:
        obj: 덤프할 객체입니다.

    Returns:
        `json.dumps`를 사용하여 JSON으로 직렬화할 수 있는 딕셔너리입니다.
    """
    # Unfortunately this function is not as efficient as it could be because it first
    # dumps the object to a json string and then loads it back into a dictionary.
    return json.loads(dumps(obj))
