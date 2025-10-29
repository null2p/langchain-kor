"""임베딩을 위한 통합 테스트."""

from langchain_core.embeddings import Embeddings

from langchain_tests.unit_tests.embeddings import EmbeddingsTests


class EmbeddingsIntegrationTests(EmbeddingsTests):
    """임베딩 통합 테스트를 위한 기본 클래스.

    테스트 서브클래스는 테스트할 임베딩 모델을 지정하기 위해 `embeddings_class` 속성을
    구현해야 합니다. 초기화 매개변수를 지정하기 위해 `embedding_model_params` 속성을
    오버라이드할 수도 있습니다.

    ```python
    from typing import Type

    from langchain_tests.integration_tests import EmbeddingsIntegrationTests
    from my_package.embeddings import MyEmbeddingsModel


    class TestMyEmbeddingsModelIntegration(EmbeddingsIntegrationTests):
        @property
        def embeddings_class(self) -> Type[MyEmbeddingsModel]:
            # 여기에서 테스트할 임베딩 모델 클래스를 반환합니다
            return MyEmbeddingsModel

        @property
        def embedding_model_params(self) -> dict:
            # 모델에 대한 초기화 매개변수를 반환합니다.
            return {"model": "model-001"}
    ```

    !!! note
        개별 테스트 메서드에 대한 API 참조에는 문제 해결 팁이 포함되어 있습니다.

    """

    def test_embed_query(self, model: Embeddings) -> None:
        """문자열 쿼리를 임베딩하는 것을 테스트합니다.

        ??? note "문제 해결"

            이 테스트가 실패하면 다음을 확인하세요:

            1. 모델이 문자열에 대해 `.embed_query`를 호출할 때 float 리스트를 생성하는지 확인합니다.
            2. 리스트의 길이가 다른 입력에 대해 일관성이 있는지 확인합니다.
        """
        embedding_1 = model.embed_query("foo")

        assert isinstance(embedding_1, list)
        assert isinstance(embedding_1[0], float)

        embedding_2 = model.embed_query("bar")

        assert len(embedding_1) > 0
        assert len(embedding_1) == len(embedding_2)

    def test_embed_documents(self, model: Embeddings) -> None:
        """문자열 리스트를 임베딩하는 것을 테스트합니다.

        ??? note "문제 해결"

            이 테스트가 실패하면 다음을 확인하세요:

            1. 모델이 문자열 리스트에 대해 `.embed_documents`를 호출할 때 float 리스트의 리스트를 생성하는지 확인합니다.
            2. 각 리스트의 길이가 동일한지 확인합니다.
        """
        documents = ["foo", "bar", "baz"]
        embeddings = model.embed_documents(documents)

        assert len(embeddings) == len(documents)
        assert all(isinstance(embedding, list) for embedding in embeddings)
        assert all(isinstance(embedding[0], float) for embedding in embeddings)
        assert len(embeddings[0]) > 0
        assert all(len(embedding) == len(embeddings[0]) for embedding in embeddings)

    async def test_aembed_query(self, model: Embeddings) -> None:
        """비동기로 문자열 쿼리를 임베딩하는 것을 테스트합니다.

        ??? note "문제 해결"

            이 테스트가 실패하면 다음을 확인하세요:

            1. 모델이 문자열에 대해 `.aembed_query`를 호출할 때 float 리스트를 생성하는지 확인합니다.
            2. 리스트의 길이가 다른 입력에 대해 일관성이 있는지 확인합니다.
        """
        embedding_1 = await model.aembed_query("foo")

        assert isinstance(embedding_1, list)
        assert isinstance(embedding_1[0], float)

        embedding_2 = await model.aembed_query("bar")

        assert len(embedding_1) > 0
        assert len(embedding_1) == len(embedding_2)

    async def test_aembed_documents(self, model: Embeddings) -> None:
        """비동기로 문자열 리스트를 임베딩하는 것을 테스트합니다.

        ??? note "문제 해결"

            이 테스트가 실패하면 다음을 확인하세요:

            1. 모델이 문자열 리스트에 대해 `.aembed_documents`를 호출할 때 float 리스트의 리스트를 생성하는지 확인합니다.
            2. 각 리스트의 길이가 동일한지 확인합니다.
        """
        documents = ["foo", "bar", "baz"]
        embeddings = await model.aembed_documents(documents)

        assert len(embeddings) == len(documents)
        assert all(isinstance(embedding, list) for embedding in embeddings)
        assert all(isinstance(embedding[0], float) for embedding in embeddings)
        assert len(embeddings[0]) > 0
        assert all(len(embedding) == len(embeddings[0]) for embedding in embeddings)
