"""__ModuleName__ 리트리버."""

from typing import Any, List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class __ModuleName__Retriever(BaseRetriever):
    # TODO: docstring의 모든 TODO를 교체하세요. 예제 docstring 참조:
    # https://github.com/langchain-ai/langchain/blob/master/libs/community/langchain_community/retrievers/tavily_search_api.py#L17
    """__ModuleName__ retriever.

    # TODO: 관련 패키지, 환경 변수 등으로 교체하세요.
    Setup:
        `__package_name__`을 설치하고 환경 변수
        `__MODULE_NAME___API_KEY`를 설정합니다.

        ```bash
        pip install -U __package_name__
        export __MODULE_NAME___API_KEY="your-api-key"
        ```

    # TODO: 관련 매개변수로 채우세요.
    Key init args:
        arg 1: type
            description
        arg 2: type
            description

    # TODO: 관련 초기화 매개변수로 교체하세요.
    Instantiate:
        ```python
        from __package_name__ import __ModuleName__Retriever

        retriever = __ModuleName__Retriever(
            # ...
        )
        ```

    Usage:
        ```python
        query = "..."

        retriever.invoke(query)
        ```

        ```txt
        # TODO: 예제 출력.
        ```

    체인 내에서 사용:
        ```python
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnablePassthrough
        from langchain_openai import ChatOpenAI

        prompt = ChatPromptTemplate.from_template(
            \"\"\"Answer the question based only on the context provided.

        Context: {context}

        Question: {question}\"\"\"
        )

        model = ChatOpenAI(model="gpt-3.5-turbo-0125")

        def format_docs(docs):
            return "\\n\\n".join(doc.page_content for doc in docs)

        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | model
            | StrOutputParser()
        )

        chain.invoke("...")
        ```

        ```
        # TODO: 예제 출력.
        ```

    """

    k: int = 3

    # TODO: 이 메서드는 문서를 검색하기 위해 반드시 구현되어야 합니다.
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun, **kwargs: Any
    ) -> List[Document]:
        k = kwargs.get("k", self.k)
        return [
            Document(page_content=f"Result {i} for query: {query}") for i in range(k)
        ]

    # optional: 여기에 사용자 정의 async 구현을 추가하세요
    # async def _aget_relevant_documents(
    #     self,
    #     query: str,
    #     *,
    #     run_manager: AsyncCallbackManagerForRetrieverRun,
    #     **kwargs: Any,
    # ) -> List[Document]: ...
