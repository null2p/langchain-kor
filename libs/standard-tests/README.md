# 🦜️🔗 langchain-tests

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-tests?label=%20)](https://pypi.org/project/langchain-tests/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langchain-tests)](https://opensource.org/licenses/MIT)
[![PyPI - Downloads](https://img.shields.io/pepy/dt/langchain-tests)](https://pypistats.org/packages/langchain-tests)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/langchainai.svg?style=social&label=Follow%20%40LangChainAI)](https://twitter.com/langchainai)

JS/TS 버전을 찾고 계신가요? [LangChain.js](https://github.com/langchain-ai/langchainjs)를 확인해보세요.

## 빠른 설치

```bash
pip install langchain-tests
```

## 🤔 이게 뭔가요?

LangChain 통합을 위한 테스트 라이브러리입니다. 표준 테스트 세트를 위한 기본 클래스를 포함하고 있습니다.

## 📖 문서

전체 문서는 [API 레퍼런스](https://reference.langchain.com/python/langchain)를 참조하세요.

## 📕 릴리스 및 버전 관리

[릴리스](https://docs.langchain.com/oss/python/release-policy) 및 [버전 관리](https://docs.langchain.com/oss/python/versioning) 정책을 확인하세요.

새로운 테스트를 배포할 때 CI가 중단되는 것을 방지하기 위해 특정 버전으로 고정하는 것을 권장합니다. 최신 테스트를 사용할 수 있도록 주기적으로 최신 버전으로 업그레이드하는 것을 추천합니다.

버전을 고정하지 않으면 항상 최신 테스트를 사용할 수 있지만, 통합이 통과하지 못하는 테스트를 도입할 경우 CI가 중단될 수 있습니다.

## 💁 기여하기

빠르게 발전하는 분야의 오픈소스 프로젝트로서, 우리는 새로운 기능, 개선된 인프라, 더 나은 문서 등 어떤 형태로든 기여를 매우 환영합니다.

기여 방법에 대한 자세한 내용은 [기여 가이드](https://docs.langchain.com/oss/python/contributing/overview)를 참조하세요.

## 사용법

통합 패키지(예: chat model)에 표준 테스트를 추가하려면 다음을 생성해야 합니다:

1. `ChatModelUnitTests`를 상속하는 unit test 클래스
2. `ChatModelIntegrationTests`를 상속하는 integration test 클래스

`tests/unit_tests/test_standard.py`:

```python
"""Standard LangChain interface tests"""

from typing import Type

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_parrot_chain import ChatParrotChain


class TestParrotChainStandard(ChatModelUnitTests):
    @pytest.fixture
    def chat_model_class(self) -> Type[BaseChatModel]:
        return ChatParrotChain
```

`tests/integration_tests/test_standard.py`:

```python
"""Standard LangChain interface tests"""

from typing import Type

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_tests.integration_tests import ChatModelIntegrationTests

from langchain_parrot_chain import ChatParrotChain


class TestParrotChainStandard(ChatModelIntegrationTests):
    @pytest.fixture
    def chat_model_class(self) -> Type[BaseChatModel]:
        return ChatParrotChain
```

## 레퍼런스

다음 fixture들은 테스트 클래스에서 설정할 수 있습니다. required로 표시되지 않은 것은 모두 선택사항입니다.

- `chat_model_class` (required): 테스트할 chat model의 클래스
- `chat_model_params`: chat model 생성자에 전달할 키워드 인자
- `chat_model_has_tool_calling`: chat model이 도구를 호출할 수 있는지 여부. 기본값은 `hasattr(chat_model_class, 'bind_tools)`로 설정됩니다.
- `chat_model_has_structured_output`: chat model이 구조화된 출력을 할 수 있는지 여부. 기본값은 `hasattr(chat_model_class, 'with_structured_output')`로 설정됩니다.
