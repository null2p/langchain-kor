# langchain-prompty

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-prompty?label=%20)](https://pypi.org/project/langchain-prompty/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langchain-prompty)](https://opensource.org/licenses/MIT)
[![PyPI - Downloads](https://img.shields.io/pepy/dt/langchain-prompty)](https://pypistats.org/packages/langchain-prompty)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/langchainai.svg?style=social&label=Follow%20%40LangChainAI)](https://twitter.com/langchainai)

JS/TS 버전을 찾고 계신가요? [LangChain.js](https://github.com/langchain-ai/langchainjs)를 확인해보세요.

## 빠른 설치

```bash
pip install langchain-prompty
```

## 🤔 이게 뭔가요?

이 패키지는 Microsoft Prompty와의 LangChain 통합을 포함하고 있습니다.

## 📖 문서

자세한 내용은 [문서](https://docs.langchain.com/oss/python/integrations/providers/microsoft)를 참조하세요.

## 사용법

`create_chat_prompt` 함수를 사용하여 `prompty` 파일을 프롬프트로 로드합니다.

```python
from langchain_prompty import create_chat_prompt

prompt = create_chat_prompt('<your .prompty file path>')
```

그런 다음 다음 단계에 프롬프트를 사용할 수 있습니다.

다음은 .prompty 파일 예시입니다:

```prompty
---
name: Basic Prompt
description: A basic prompt that uses the GPT-3 chat API to answer questions
authors:
  - author_1
  - author_2
model:
  api: chat
  configuration:
    azure_deployment: gpt-35-turbo
sample:
  firstName: Jane
  lastName: Doe
  question: What is the meaning of life?
  chat_history: []
---
system:
You are an AI assistant who helps people find information.
As the assistant, you answer questions briefly, succinctly,
and in a personable manner using markdown and even add some personal flair with appropriate emojis.

{% for item in chat_history %}
{{item.role}}:
{{item.content}}
{% endfor %}


user:
{{input}}

```
