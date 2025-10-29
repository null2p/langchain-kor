"""OpenAI 임베딩을 위한 모듈."""

from langchain_openai.embeddings.azure import AzureOpenAIEmbeddings
from langchain_openai.embeddings.base import OpenAIEmbeddings

__all__ = ["AzureOpenAIEmbeddings", "OpenAIEmbeddings"]
