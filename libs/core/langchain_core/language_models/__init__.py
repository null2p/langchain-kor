"""언어 모델.

LangChain은 언어 모델을 다루기 위한 두 가지 주요 클래스가 있습니다: 채팅 모델과
"구식" LLM.

**채팅 모델**

메시지 시퀀스를 입력으로 사용하고 채팅 메시지를 출력으로 반환하는 언어 모델입니다
(일반 텍스트를 사용하는 것과 대조적으로). 채팅 모델은 대화 메시지에 고유한 역할을
할당하는 것을 지원하여 AI, 사용자, 시스템 메시지와 같은 지시사항의 메시지를
구별하는 데 도움이 됩니다.

채팅 모델의 핵심 추상화는 `BaseChatModel`입니다. 구현은
이 클래스를 상속해야 합니다.

기존 [채팅 모델 통합](https://docs.langchain.com/oss/python/integrations/chat)을 참조하세요.

**LLMs**

문자열을 입력으로 받아 문자열을 반환하는 언어 모델입니다.
이들은 전통적으로 오래된 모델입니다 (새로운 모델은 일반적으로 채팅 모델입니다).

기본 모델은 문자열 입력, 문자열 출력이지만, LangChain 래퍼는 이러한 모델이
메시지를 입력으로 받을 수 있도록 합니다. 이는 채팅 모델과 동일한 인터페이스를
제공합니다. 메시지가 입력으로 전달되면, 기본 모델에 전달되기 전에 내부적으로
문자열로 포맷됩니다.
"""

from typing import TYPE_CHECKING

from langchain_core._import_utils import import_attr
from langchain_core.language_models._utils import is_openai_data_block

if TYPE_CHECKING:
    from langchain_core.language_models.base import (
        BaseLanguageModel,
        LangSmithParams,
        LanguageModelInput,
        LanguageModelLike,
        LanguageModelOutput,
        get_tokenizer,
    )
    from langchain_core.language_models.chat_models import (
        BaseChatModel,
        SimpleChatModel,
    )
    from langchain_core.language_models.fake import FakeListLLM, FakeStreamingListLLM
    from langchain_core.language_models.fake_chat_models import (
        FakeListChatModel,
        FakeMessagesListChatModel,
        GenericFakeChatModel,
        ParrotFakeChatModel,
    )
    from langchain_core.language_models.llms import LLM, BaseLLM

__all__ = (
    "LLM",
    "BaseChatModel",
    "BaseLLM",
    "BaseLanguageModel",
    "FakeListChatModel",
    "FakeListLLM",
    "FakeMessagesListChatModel",
    "FakeStreamingListLLM",
    "GenericFakeChatModel",
    "LangSmithParams",
    "LanguageModelInput",
    "LanguageModelLike",
    "LanguageModelOutput",
    "ParrotFakeChatModel",
    "SimpleChatModel",
    "get_tokenizer",
    "is_openai_data_block",
)

_dynamic_imports = {
    "BaseLanguageModel": "base",
    "LangSmithParams": "base",
    "LanguageModelInput": "base",
    "LanguageModelLike": "base",
    "LanguageModelOutput": "base",
    "get_tokenizer": "base",
    "BaseChatModel": "chat_models",
    "SimpleChatModel": "chat_models",
    "FakeListLLM": "fake",
    "FakeStreamingListLLM": "fake",
    "FakeListChatModel": "fake_chat_models",
    "FakeMessagesListChatModel": "fake_chat_models",
    "GenericFakeChatModel": "fake_chat_models",
    "ParrotFakeChatModel": "fake_chat_models",
    "LLM": "llms",
    "BaseLLM": "llms",
    "is_openai_data_block": "_utils",
}


def __getattr__(attr_name: str) -> object:
    module_name = _dynamic_imports.get(attr_name)
    result = import_attr(attr_name, module_name, __spec__.parent)
    globals()[attr_name] = result
    return result


def __dir__() -> list[str]:
    return list(__all__)
