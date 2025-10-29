"""JSON 스키마 유틸리티."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence


def _retrieve_ref(path: str, schema: dict) -> list | dict:
    components = path.split("/")
    if components[0] != "#":
        msg = (
            "ref paths are expected to be URI fragments, meaning they should start "
            "with #."
        )
        raise ValueError(msg)
    out: list | dict = schema
    for component in components[1:]:
        if component in out:
            if isinstance(out, list):
                msg = f"Reference '{path}' not found."
                raise KeyError(msg)
            out = out[component]
        elif component.isdigit():
            index = int(component)
            if (isinstance(out, list) and 0 <= index < len(out)) or (
                isinstance(out, dict) and index in out
            ):
                out = out[index]
            else:
                msg = f"Reference '{path}' not found."
                raise KeyError(msg)
        else:
            msg = f"Reference '{path}' not found."
            raise KeyError(msg)
    return deepcopy(out)


def _process_dict_properties(
    properties: dict[str, Any],
    full_schema: dict[str, Any],
    processed_refs: set[str],
    skip_keys: Sequence[str],
    *,
    shallow_refs: bool,
) -> dict[str, Any]:
    """중첩된 구조로 재귀하면서 딕셔너리 속성을 처리합니다."""
    result: dict[str, Any] = {}
    for key, value in properties.items():
        if key in skip_keys:
            # Skip recursion for specified keys, just copy the value as-is
            result[key] = deepcopy(value)
        elif isinstance(value, (dict, list)):
            # Recursively process nested objects and arrays
            result[key] = _dereference_refs_helper(
                value, full_schema, processed_refs, skip_keys, shallow_refs
            )
        else:
            # Copy primitive values directly
            result[key] = value
    return result


def _dereference_refs_helper(
    obj: Any,
    full_schema: dict[str, Any],
    processed_refs: set[str] | None,
    skip_keys: Sequence[str],
    shallow_refs: bool,  # noqa: FBT001
) -> Any:
    """순수 및 혼합 참조를 모두 처리하면서 JSON 스키마 $ref 객체의 참조를 해제합니다.

    이 함수는 $ref 속성을 포함하는 JSON 스키마 객체를 처리하여
    참조를 해결하고 추가 속성을 병합합니다. 다음을 처리합니다:

    - 순수 $ref 객체: {"$ref": "#/path/to/definition"}
    - 혼합 $ref 객체: {"$ref": "#/path", "title": "Custom Title", ...}
    - 순환 참조를 중단하고 비참조 속성을 보존

    Args:
        obj: 처리할 객체 (dict, list 또는 primitive 가능)
        full_schema: 모든 정의를 포함하는 전체 스키마
        processed_refs: 현재 처리 중인 참조를 추적하는 집합 (순환 감지용)
        skip_keys: 재귀를 건너뛸 키
        shallow_refs: `True`인 경우 순환만 중단, False인 경우 모든 참조를 깊게 인라인

    Returns:
        $ref 속성이 해결되고 다른 속성과 병합된 객체.
    """
    if processed_refs is None:
        processed_refs = set()

    # Case 1: Object contains a $ref property (pure or mixed with additional properties)
    if isinstance(obj, dict) and "$ref" in obj:
        ref_path = obj["$ref"]
        additional_properties = {
            key: value for key, value in obj.items() if key != "$ref"
        }

        # Detect circular reference: if we're already processing this $ref,
        # return only the additional properties to break the cycle
        if ref_path in processed_refs:
            return _process_dict_properties(
                additional_properties,
                full_schema,
                processed_refs,
                skip_keys,
                shallow_refs=shallow_refs,
            )

        # Mark this reference as being processed (for cycle detection)
        processed_refs.add(ref_path)

        # Fetch and recursively resolve the referenced object
        referenced_object = deepcopy(_retrieve_ref(ref_path, full_schema))
        resolved_reference = _dereference_refs_helper(
            referenced_object, full_schema, processed_refs, skip_keys, shallow_refs
        )

        # Clean up: remove from processing set before returning
        processed_refs.remove(ref_path)

        # Pure $ref case: no additional properties, return resolved reference directly
        if not additional_properties:
            return resolved_reference

        # Mixed $ref case: merge resolved reference with additional properties
        # Additional properties take precedence over resolved properties
        merged_result = {}
        if isinstance(resolved_reference, dict):
            merged_result.update(resolved_reference)

        # Process additional properties and merge them (they override resolved ones)
        processed_additional = _process_dict_properties(
            additional_properties,
            full_schema,
            processed_refs,
            skip_keys,
            shallow_refs=shallow_refs,
        )
        merged_result.update(processed_additional)

        return merged_result

    # Case 2: Regular dictionary without $ref - process all properties
    if isinstance(obj, dict):
        return _process_dict_properties(
            obj, full_schema, processed_refs, skip_keys, shallow_refs=shallow_refs
        )

    # Case 3: List - recursively process each item
    if isinstance(obj, list):
        return [
            _dereference_refs_helper(
                item, full_schema, processed_refs, skip_keys, shallow_refs
            )
            for item in obj
        ]

    # Case 4: Primitive value (string, number, boolean, null) - return unchanged
    return obj


def dereference_refs(
    schema_obj: dict,
    *,
    full_schema: dict | None = None,
    skip_keys: Sequence[str] | None = None,
) -> dict:
    """스키마 객체에서 JSON 스키마 $ref 참조를 해결하고 인라인합니다.

    이 함수는 JSON 스키마를 처리하고 모든 $ref 참조를 실제 참조된 내용으로
    대체하여 해결합니다. 단순 참조와 순환 참조 및 $ref와 함께 추가 속성을
    포함하는 혼합 $ref 객체와 같은 복잡한 경우를 모두 처리합니다.

    Args:
        schema_obj: 처리할 JSON 스키마 객체 또는 단편. 완전한 스키마이거나
            그 일부일 수 있습니다.
        full_schema: $ref가 가리킬 수 있는 모든 정의를 포함하는 전체 스키마.
            제공되지 않으면 schema_obj로 기본 설정됩니다 (스키마가
            자체 포함된 경우 유용).
        skip_keys: 재귀 동작 및 참조 해결 깊이를 제어합니다:
            - `None` (기본값): '$defs' 아래에서만 재귀하고 얕은 참조
              해결 사용 (순환 중단하지만 중첩된 참조를 깊게 인라인하지 않음)
            - 제공된 경우 ([] 포함): 모든 키 아래에서 재귀하고 깊은 참조
              해결 사용 (모든 중첩된 참조를 완전히 인라인)

    Returns:
        모든 $ref 참조가 해결되고 인라인된 새로운 딕셔너리. 원본
        schema_obj는 수정되지 않습니다.

    Examples:
        기본 참조 해결:
        >>> schema = {
        ...     "type": "object",
        ...     "properties": {"name": {"$ref": "#/$defs/string_type"}},
        ...     "$defs": {"string_type": {"type": "string"}},
        ... }
        >>> result = dereference_refs(schema)
        >>> result["properties"]["name"]  # {"type": "string"}

        추가 속성이 있는 혼합 $ref:
        >>> schema = {
        ...     "properties": {
        ...         "name": {"$ref": "#/$defs/base", "description": "User name"}
        ...     },
        ...     "$defs": {"base": {"type": "string", "minLength": 1}},
        ... }
        >>> result = dereference_refs(schema)
        >>> result["properties"]["name"]
        # {"type": "string", "minLength": 1, "description": "User name"}

        순환 참조 처리:
        >>> schema = {
        ...     "properties": {"user": {"$ref": "#/$defs/User"}},
        ...     "$defs": {
        ...         "User": {
        ...             "type": "object",
        ...             "properties": {"friend": {"$ref": "#/$defs/User"}},
        ...         }
        ...     },
        ... }
        >>> result = dereference_refs(schema)  # 무한 재귀를 일으키지 않음

    !!! note
        - 순환 참조는 순환을 중단하여 우아하게 처리됩니다
        - 혼합 $ref 객체 ($ref와 다른 속성 모두 포함)가 지원됩니다
        - 혼합 $ref의 추가 속성은 해결된 속성을 재정의합니다
        - $defs 섹션은 기본적으로 출력에 보존됩니다
    """
    full = full_schema or schema_obj
    keys_to_skip = list(skip_keys) if skip_keys is not None else ["$defs"]
    shallow = skip_keys is None
    return _dereference_refs_helper(schema_obj, full, None, keys_to_skip, shallow)
