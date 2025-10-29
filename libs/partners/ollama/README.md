# langchain-ollama

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-ollama?label=%20)](https://pypi.org/project/langchain-ollama/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langchain-ollama)](https://opensource.org/licenses/MIT)
[![PyPI - Downloads](https://img.shields.io/pepy/dt/langchain-ollama)](https://pypistats.org/packages/langchain-ollama)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/langchainai.svg?style=social&label=Follow%20%40LangChainAI)](https://twitter.com/langchainai)

JS/TS 버전을 찾고 계신가요? [LangChain.js](https://github.com/langchain-ai/langchainjs)를 확인해보세요.

## 빠른 설치

```bash
pip install langchain-ollama
```

## 🤔 이게 뭔가요?

이 패키지는 Ollama와의 LangChain 통합을 포함하고 있습니다.

## 📖 문서

자세한 내용은 [문서](https://docs.langchain.com/oss/python/integrations/providers/ollama)를 참조하세요.

## 개발

### 테스트 실행

통합 테스트(`make integration_tests`)를 실행하려면 Ollama 서버에 다음 모델이 설치되어 있어야 합니다:

- `llama3.1`
- `deepseek-r1:1.5b`
- `gpt-oss:20b`

다음 명령으로 이러한 모델을 설치하세요:

```bash
ollama pull <name-of-model>
```
