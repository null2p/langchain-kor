"""Google (VertexAI) 콘텐츠로부터 표준 콘텐츠 블록 변환."""

from langchain_core.messages.block_translators.google_genai import (
    translate_content,
    translate_content_chunk,
)


def _register_google_vertexai_translator() -> None:
    """중앙 레지스트리에 Google (VertexAI) 변환기를 등록합니다.

    모듈이 임포트될 때 자동으로 실행됩니다.
    """
    from langchain_core.messages.block_translators import (  # noqa: PLC0415
        register_translator,
    )

    register_translator("google_vertexai", translate_content, translate_content_chunk)


_register_google_vertexai_translator()
