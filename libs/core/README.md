# 🦜🍎️ LangChain Core

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-core?label=%20)](https://pypi.org/project/langchain-core/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langchain-core)](https://opensource.org/licenses/MIT)
[![PyPI - Downloads](https://img.shields.io/pepy/dt/langchain-core)](https://pypistats.org/packages/langchain-core)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/langchainai.svg?style=social&label=Follow%20%40LangChainAI)](https://twitter.com/langchainai)

JS/TS 버전을 찾고 계신가요? [LangChain.js](https://github.com/langchain-ai/langchainjs)를 확인해보세요.

LangChain 앱을 더 빠르게 프로덕션에 배포하려면 [LangSmith](https://smith.langchain.com)를 사용해보세요.
[LangSmith](https://smith.langchain.com)는 LLM 애플리케이션을 구축, 테스트, 모니터링할 수 있는 통합 개발자 플랫폼입니다.

## 빠른 설치

```bash
pip install langchain-core
```

## 🤔 이게 뭔가요?

LangChain Core는 LangChain 생태계를 구동하는 기본 추상화를 포함하고 있습니다.

이러한 추상화는 가능한 한 모듈화되고 단순하게 설계되었습니다.

이러한 추상화의 장점은 모든 제공자가 필요한 인터페이스를 구현하기만 하면 LangChain 생태계의 나머지 부분에서 쉽게 사용할 수 있다는 것입니다.

## ⛰️ 왜 LangChain Core 위에 구축해야 할까요?

LangChain 생태계는 `langchain-core` 위에 구축되어 있습니다. 몇 가지 이점:

- **모듈성**: Core는 서로 독립적이며 특정 모델 제공자에 종속되지 않는 추상화를 중심으로 설계했습니다.
- **안정성**: 안정적인 버전 관리 체계를 유지하며, 모든 주요 변경 사항은 사전 공지와 버전 업데이트를 통해 전달합니다.
- **검증됨**: Core 컴포넌트는 LLM 생태계에서 가장 큰 설치 기반을 보유하고 있으며, 많은 기업의 프로덕션 환경에서 사용되고 있습니다.

## 📖 문서

전체 문서는 [API 레퍼런스](https://reference.langchain.com/python/langchain_core/)를 참조하세요.

## 📕 릴리스 및 버전 관리

[릴리스](https://docs.langchain.com/oss/python/release-policy) 및 [버전 관리](https://docs.langchain.com/oss/python/versioning) 정책을 확인하세요.

## 💁 기여하기

빠르게 발전하는 분야의 오픈소스 프로젝트로서, 우리는 새로운 기능, 개선된 인프라, 더 나은 문서 등 어떤 형태로든 기여를 매우 환영합니다.

기여 방법에 대한 자세한 내용은 [기여 가이드](https://docs.langchain.com/oss/python/contributing/overview)를 참조하세요.
