"""LangChain에서 [채팅 모델](https://docs.langchain.com/oss/python/langchain/models)을 사용하기 위한 진입점입니다.

!!! warning "레퍼런스 문서"
    이 페이지는 채팅 모델에 대한 **레퍼런스 문서**를 포함하고 있습니다.
    개념 가이드, 튜토리얼, 채팅 모델 사용 예제는
    [문서](https://docs.langchain.com/oss/python/langchain/models)를 참조하세요.
"""  # noqa: E501

from langchain_core.language_models import BaseChatModel

from langchain.chat_models.base import init_chat_model

__all__ = ["BaseChatModel", "init_chat_model"]
