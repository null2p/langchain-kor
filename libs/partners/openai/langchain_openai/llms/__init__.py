"""OpenAI 대규모 언어 모델을 위한 모듈. 채팅 모델은 `chat_models/`에 있습니다."""

from langchain_openai.llms.azure import AzureOpenAI
from langchain_openai.llms.base import OpenAI

__all__ = ["AzureOpenAI", "OpenAI"]
