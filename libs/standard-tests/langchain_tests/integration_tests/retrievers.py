"""리트리버 통합 테스트."""

from abc import abstractmethod

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from langchain_tests.base import BaseStandardTests


class RetrieversIntegrationTests(BaseStandardTests):
    """리트리버 통합 테스트의 기본 클래스."""

    @property
    @abstractmethod
    def retriever_constructor(self) -> type[BaseRetriever]:
        """테스트할 `BaseRetriever` 서브클래스."""
        ...

    @property
    def retriever_constructor_params(self) -> dict:
        """리트리버 생성자에 전달할 매개변수 딕셔너리를 반환합니다."""
        return {}

    @property
    @abstractmethod
    def retriever_query_example(self) -> str:
        """예제 리트리버 호출의 `query`를 나타내는 문자열을 반환합니다."""

    @property
    def num_results_arg_name(self) -> str:
        """반환되는 결과 수에 대한 매개변수의 이름을 반환합니다.

        일반적으로 `k` 또는 `top_k`와 같은 형태입니다.

        """
        return "k"

    @pytest.fixture
    def retriever(self) -> BaseRetriever:
        """리트리버 픽스처를 반환합니다."""
        return self.retriever_constructor(**self.retriever_constructor_params)

    def test_k_constructor_param(self) -> None:
        """결과 수 생성자 매개변수를 테스트합니다.

        리트리버 생성자가 반환할 문서 수를 나타내는 매개변수를 받는지 테스트합니다.

        기본적으로 테스트되는 매개변수의 이름은 `k`이지만, `num_results_arg_name`
        속성을 설정하여 재정의할 수 있습니다.

        !!! note
            리트리버가 생성자를 통한 반환 결과 수 설정을 지원하지 않는 경우,
            테스트 클래스에서 pytest `xfail`을 사용하여 이 테스트를 건너뛸 수 있습니다:

            ```python
            @pytest.mark.xfail(
                reason="This retriever doesn't support setting "
                "the number of results via the constructor."
            )
            def test_k_constructor_param(self) -> None:
                raise NotImplementedError
            ```

        ??? note "문제 해결"

            이 테스트가 실패하면 리트리버 생성자가 결과 수 매개변수를 받지 않거나,
            리트리버가 설정된 (`num_results_arg_name`에 지정된) 올바른 문서 수를
            반환하지 않는 것입니다.

            예를 들어, 다음과 같은 리트리버는

            ```python
            MyRetriever(k=3).invoke("query")
            ```

            쿼리로 호출될 때 3개의 문서를 반환해야 합니다.

        """
        params = {
            k: v
            for k, v in self.retriever_constructor_params.items()
            if k != self.num_results_arg_name
        }
        params_3 = {**params, self.num_results_arg_name: 3}
        retriever_3 = self.retriever_constructor(**params_3)
        result_3 = retriever_3.invoke(self.retriever_query_example)
        assert len(result_3) == 3
        assert all(isinstance(doc, Document) for doc in result_3)

        params_1 = {**params, self.num_results_arg_name: 1}
        retriever_1 = self.retriever_constructor(**params_1)
        result_1 = retriever_1.invoke(self.retriever_query_example)
        assert len(result_1) == 1
        assert all(isinstance(doc, Document) for doc in result_1)

    def test_invoke_with_k_kwarg(self, retriever: BaseRetriever) -> None:
        """`invoke`에서 결과 수 매개변수를 테스트합니다.

        invoke 메서드가 반환할 문서 수를 나타내는 매개변수를 받는지 테스트합니다.

        기본적으로 매개변수의 이름은 정해져 있지만, `num_results_arg_name` 속성을
        설정하여 재정의할 수 있습니다.

        !!! note
            리트리버가 invoke 메서드를 통한 반환 결과 수 설정을 지원하지 않는 경우,
            테스트 클래스에서 pytest `xfail`을 사용하여 이 테스트를 건너뛸 수 있습니다:

            ```python
            @pytest.mark.xfail(
                reason="This retriever doesn't support setting "
                "the number of results in the invoke method."
            )
            def test_invoke_with_k_kwarg(self) -> None:
                raise NotImplementedError
            ```

        ??? note "문제 해결"

            이 테스트가 실패하면 리트리버의 invoke 메서드가 결과 수 매개변수를 받지
            않거나, 리트리버가 설정된 (`num_results_arg_name`에 지정된) 올바른 문서 수를
            반환하지 않는 것입니다.

            예를 들어, 다음과 같은 리트리버는

            ```python
            MyRetriever().invoke("query", k=3)
            ```

            쿼리로 호출될 때 3개의 문서를 반환해야 합니다.

        """
        result_1 = retriever.invoke(
            self.retriever_query_example, None, **{self.num_results_arg_name: 1}
        )
        assert len(result_1) == 1
        assert all(isinstance(doc, Document) for doc in result_1)

        result_3 = retriever.invoke(
            self.retriever_query_example, None, **{self.num_results_arg_name: 3}
        )
        assert len(result_3) == 3
        assert all(isinstance(doc, Document) for doc in result_3)

    def test_invoke_returns_documents(self, retriever: BaseRetriever) -> None:
        """invoke가 문서를 반환하는지 테스트합니다.

        예제 매개변수로 호출하면 리트리버는 문서 목록을 반환해야 합니다.

        ??? note "문제 해결"

            이 테스트가 실패하면 리트리버의 invoke 메서드가 `Document` 객체 목록을
            반환하지 않는 것입니다. `_get_relevant_documents` 메서드가 `Document`
            객체 목록을 반환하는지 확인하세요.
        """
        result = retriever.invoke(self.retriever_query_example)

        assert isinstance(result, list)
        assert all(isinstance(doc, Document) for doc in result)

    async def test_ainvoke_returns_documents(self, retriever: BaseRetriever) -> None:
        """ainvoke가 문서를 반환하는지 테스트합니다.

        예제 매개변수로 ainvoke를 호출하면 리트리버는 문서 목록을 반환해야 합니다.

        문제 해결에 대한 자세한 내용은 `test_invoke_returns_documents`를 참조하세요.
        """
        result = await retriever.ainvoke(self.retriever_query_example)

        assert isinstance(result, list)
        assert all(isinstance(doc, Document) for doc in result)
