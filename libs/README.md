# 패키지

> [!IMPORTANT]
> [**모든 LangChain 통합 패키지 보기**](https://docs.langchain.com/oss/python/integrations/providers)

이 레포지토리는 모노레포 구조로 되어 있으며, 다양한 패키지가 `libs/` 디렉토리에 있습니다. 이 디렉토리의 주요 패키지는 다음과 같습니다:

```txt
core/             # LangChain의 핵심 원시 타입 및 추상화
langchain/        # langchain-classic
langchain_v1/     # langchain
partners/         # 특정 서드파티 제공자 통합 (아래 참조)
standard-tests/   # 통합을 위한 표준화된 테스트
text-splitters/   # 텍스트 분할 유틸리티
```

(각 패키지에는 해당 패키지에 대한 구체적인 세부 사항이 포함된 자체 `README.md` 파일이 있습니다.)

## 통합 (`partners/`)

`partners/` 디렉토리에는 LangChain 팀이 직접 유지 관리하는 서드파티 제공자 통합의 일부가 포함되어 있습니다. 여기에는 다음이 포함되지만 이에 국한되지 않습니다:

* [OpenAI](https://pypi.org/project/langchain-openai/)
* [Anthropic](https://pypi.org/project/langchain-anthropic/)
* [Ollama](https://pypi.org/project/langchain-ollama/)
* [DeepSeek](https://pypi.org/project/langchain-deepseek/)
* [xAI](https://pypi.org/project/langchain-xai/)
* 그 외 다수

대부분의 통합은 향상된 버전 관리, 의존성 관리, 협업 및 테스트를 위해 자체 레포지토리로 이동되었습니다. 여기에는 [Google](https://github.com/langchain-ai/langchain-google) 및 [AWS](https://github.com/langchain-ai/langchain-aws)와 같은 인기 제공자의 패키지가 포함됩니다. 많은 서드파티 제공자가 자체 LangChain 통합 패키지를 유지 관리합니다.

모든 LangChain 통합의 전체 목록은 [LangChain 통합 문서](https://docs.langchain.com/oss/python/integrations/providers)를 참조하세요.
