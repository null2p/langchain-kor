"""__ModuleName__ 문서 로더."""

from typing import Iterator

from langchain_core.document_loaders.base import BaseLoader
from langchain_core.documents import Document


class __ModuleName__Loader(BaseLoader):
    # TODO: docstring의 모든 TODO를 교체하세요. 예제 docstring 참조:
    # https://github.com/langchain-ai/langchain/blob/869523ad728e6b76d77f170cce13925b4ebc3c1e/libs/community/langchain_community/document_loaders/recursive_url_loader.py#L54
    """
    __ModuleName__ 문서 로더 통합

    # TODO: 관련 패키지, 환경 변수로 교체하세요.
    Setup:
        `__package_name__`을 설치하고 환경 변수
        `__MODULE_NAME___API_KEY`를 설정합니다.

        ```bash
        pip install -U __package_name__
        export __MODULE_NAME___API_KEY="your-api-key"
        ```

    # TODO: 관련 초기화 매개변수로 교체하세요.
    Instantiate:
        ```python
        from langchain_community.document_loaders import __ModuleName__Loader

        loader = __ModuleName__Loader(
            # required params = ...
            # other params = ...
        )
        ```

    Lazy load:
        ```python
        docs = []
        docs_lazy = loader.lazy_load()

        # async variant:
        # docs_lazy = await loader.alazy_load()

        for doc in docs_lazy:
            docs.append(doc)
        print(docs[0].page_content[:100])
        print(docs[0].metadata)
        ```

        ```python
        TODO: 예제 출력
        ```

    # TODO: async load가 구현되지 않은 경우 삭제하세요
    Async load:
        ```python
        docs = await loader.aload()
        print(docs[0].page_content[:100])
        print(docs[0].metadata)
        ```

        ```python
        TODO: 예제 출력

        ```
    """

    # TODO: 이 메서드는 문서를 로드하기 위해 반드시 구현되어야 합니다.
    # load()를 구현하지 마세요. 기본 구현이 이미 제공됩니다.
    def lazy_load(self) -> Iterator[Document]:
        raise NotImplementedError()

    # TODO: 기본 BaseLoader 구현을 변경하려면 구현하세요
    # async def alazy_load(self) -> AsyncIterator[Document]:
