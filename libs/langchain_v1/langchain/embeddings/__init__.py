"""임베딩.

!!! warning "레퍼런스 문서"
    이 페이지는 임베딩에 대한 **레퍼런스 문서**를 포함하고 있습니다.
    개념 가이드, 튜토리얼, 임베딩 사용 예제는
    [문서](https://docs.langchain.com/oss/python/langchain/retrieval#embedding-models)를 참조하세요.

!!! warning "모듈 이동"
    `langchain 1.0.0` 릴리스와 함께 여러 임베딩 모듈이
    `langchain-classic`으로 이동되었습니다. 예를 들어 `CacheBackedEmbeddings`와
    모든 커뮤니티 임베딩이 해당됩니다. 마이그레이션을 위해
    이동된 모듈의 [목록](https://github.com/langchain-ai/langchain/blob/bdf1cd383ce36dc18381a3bf3fb0a579337a32b5/libs/langchain/langchain/embeddings/__init__.py)을 참조하세요.
"""

from langchain_core.embeddings import Embeddings

from langchain.embeddings.base import init_embeddings

__all__ = [
    "Embeddings",
    "init_embeddings",
]
