"""제공자 콘텐츠로부터 표준 콘텐츠 블록 파생.

`AIMessage`는 메시지의 `response_metadata`에 `model_provider`가 설정된 경우
먼저 제공자별 변환기 사용을 시도합니다. 따라서 각 제공자 변환기는
텍스트를 포함한 해당 제공자의 모든 가능한 콘텐츠 응답 유형을 처리해야 합니다.

제공자가 설정되지 않았거나 제공자에 등록된 변환기가 없는 경우,
`AIMessage`는 `BaseMessage`의 구현을 사용하여 콘텐츠를 블록으로
최선의 노력으로 파싱합니다.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langchain_core.messages import content as types

# Provider to translator mapping
PROVIDER_TRANSLATORS: dict[str, dict[str, Callable[..., list[types.ContentBlock]]]] = {}
"""모델 제공자 이름을 변환기 함수에 매핑.

이 딕셔너리는 제공자 이름(예: `'openai'`, `'anthropic'`)을 두 개의 키가 있는
다른 딕셔너리에 매핑합니다:
- `'translate_content'`: `AIMessage` 콘텐츠를 변환하는 함수.
- `'translate_content_chunk'`: `AIMessageChunk` 콘텐츠를 변환하는 함수.

`AIMessage` 또는 `AIMessageChunk`에서 `content_blocks`를 호출할 때,
`response_metadata`에 `model_provider`가 설정되어 있으면 해당 변환기 함수가
콘텐츠를 블록으로 파싱하는 데 사용됩니다. 그렇지 않으면 `BaseMessage`의
최선의 노력 파싱이 사용됩니다.
"""


def register_translator(
    provider: str,
    translate_content: Callable[[AIMessage], list[types.ContentBlock]],
    translate_content_chunk: Callable[[AIMessageChunk], list[types.ContentBlock]],
) -> None:
    """제공자의 콘텐츠 변환기를 `PROVIDER_TRANSLATORS`에 등록.

    Args:
        provider: 모델 제공자 이름 (예: `'openai'`, `'anthropic'`).
        translate_content: `AIMessage` 콘텐츠를 변환하는 함수.
        translate_content_chunk: `AIMessageChunk` 콘텐츠를 변환하는 함수.
    """
    PROVIDER_TRANSLATORS[provider] = {
        "translate_content": translate_content,
        "translate_content_chunk": translate_content_chunk,
    }


def get_translator(
    provider: str,
) -> dict[str, Callable[..., list[types.ContentBlock]]] | None:
    """제공자의 변환기 함수를 가져옴.

    Args:
        provider: 모델 제공자 이름.

    Returns:
        `'translate_content'` 및 `'translate_content_chunk'` 함수가 있는 딕셔너리.
        제공자에 등록된 변환기가 없는 경우 None. 이 경우 `BaseMessage`의
        최선의 노력 파싱이 사용됩니다.
    """
    return PROVIDER_TRANSLATORS.get(provider)


def _register_translators() -> None:
    """langchain-core의 모든 변환기를 등록.

    단위 테스트는 `block_translators`의 모든 모듈이 여기에 표현되도록 보장합니다.

    langchain-core 외부에 구현된 변환기의 경우, 통합 패키지 내에서
    `register_translator`를 호출하여 등록할 수 있습니다.
    """
    from langchain_core.messages.block_translators.anthropic import (  # noqa: PLC0415
        _register_anthropic_translator,
    )
    from langchain_core.messages.block_translators.bedrock import (  # noqa: PLC0415
        _register_bedrock_translator,
    )
    from langchain_core.messages.block_translators.bedrock_converse import (  # noqa: PLC0415
        _register_bedrock_converse_translator,
    )
    from langchain_core.messages.block_translators.google_genai import (  # noqa: PLC0415
        _register_google_genai_translator,
    )
    from langchain_core.messages.block_translators.google_vertexai import (  # noqa: PLC0415
        _register_google_vertexai_translator,
    )
    from langchain_core.messages.block_translators.groq import (  # noqa: PLC0415
        _register_groq_translator,
    )
    from langchain_core.messages.block_translators.openai import (  # noqa: PLC0415
        _register_openai_translator,
    )

    _register_bedrock_translator()
    _register_bedrock_converse_translator()
    _register_anthropic_translator()
    _register_google_genai_translator()
    _register_google_vertexai_translator()
    _register_groq_translator()
    _register_openai_translator()


_register_translators()
