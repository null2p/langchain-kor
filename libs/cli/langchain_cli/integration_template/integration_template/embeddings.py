from typing import List

from langchain_core.embeddings import Embeddings


class __ModuleName__Embeddings(Embeddings):
    """__ModuleName__ 임베딩 모델 통합.

    # TODO: 관련 패키지, 환경 변수로 교체하세요.
    Setup:
        `__package_name__`을 설치하고 환경 변수
        `__MODULE_NAME___API_KEY`를 설정합니다.

        ```bash
        pip install -U __package_name__
        export __MODULE_NAME___API_KEY="your-api-key"
        ```

    # TODO: 관련 매개변수로 채우세요.
    Key init args — completion params:
        model: str
            사용할 __ModuleName__ 모델의 이름.

    params 섹션에서 지원되는 초기화 인수 및 설명의 전체 목록을 참조하세요.

    # TODO: 관련 초기화 매개변수로 교체하세요.
    Instantiate:
        ```python
        from __module_name__ import __ModuleName__Embeddings

        embed = __ModuleName__Embeddings(
            model="...",
            # api_key="...",
            # other params...
        )
        ```

    Embed single text:
        ```python
        input_text = "The meaning of life is 42"
        embed.embed_query(input_text)
        ```

        ```python
        # TODO: 예제 출력.
        ```

    # TODO: 토큰 수준 스트리밍이 지원되지 않는 경우 삭제하세요.
    Embed multiple text:
        ```python
        input_texts = ["Document 1...", "Document 2..."]
        embed.embed_documents(input_texts)
        ```

        ```python
        # TODO: 예제 출력.
        ```

    # TODO: 네이티브 async가 지원되지 않는 경우 삭제하세요.
    Async:
        ```python
        await embed.aembed_query(input_text)

        # multiple:
        # await embed.aembed_documents(input_texts)
        ```

        ```python
        # TODO: 예제 출력.

        ```
    """

    def __init__(self, model: str):
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """검색 문서를 임베딩합니다."""
        return [[0.5, 0.6, 0.7] for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        """쿼리 텍스트를 임베딩합니다."""
        return self.embed_documents([text])[0]

    # optional: 여기에 사용자 정의 async 구현을 추가하세요
    # 이것들을 삭제할 수도 있으며, 기본 클래스는
    # async executor에서 동기 버전을 호출하는 기본 구현을 사용합니다:

    # async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
    #     """비동기적으로 검색 문서를 임베딩합니다."""
    #     ...

    # async def aembed_query(self, text: str) -> List[float]:
    #     """비동기적으로 쿼리 텍스트를 임베딩합니다."""
    #     ...
