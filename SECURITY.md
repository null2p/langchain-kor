# 보안 정책

LangChain은 로컬 및 원격 파일 시스템, API, 데이터베이스와 같은 다양한 외부 리소스와의 통합 생태계를 보유하고 있습니다. 이러한 통합을 통해 개발자는 LLM의 능력과 외부 리소스에 접근하고, 상호작용하며, 조작할 수 있는 능력을 결합한 다양한 애플리케이션을 만들 수 있습니다.

## 모범 사례

이러한 애플리케이션을 구축할 때 개발자는 좋은 보안 관행을 따라야 합니다:

* [**권한 제한**](https://en.wikipedia.org/wiki/Principle_of_least_privilege): 애플리케이션의 필요에 맞게 권한을 구체적으로 범위 지정하세요. 광범위하거나 과도한 권한을 부여하면 심각한 보안 취약점이 발생할 수 있습니다. 이러한 취약점을 피하려면 읽기 전용 자격 증명 사용, 민감한 리소스에 대한 접근 차단, 샌드박싱 기법 사용(예: 컨테이너 내에서 실행), 외부 요청을 제어하기 위한 프록시 구성 지정 등을 애플리케이션에 적절하게 고려하세요.
* **잠재적 오용 예상**: 인간이 실수할 수 있듯이 Large Language Models (LLMs)도 실수할 수 있습니다. 시스템 접근 권한이나 자격 증명이 할당된 권한이 허용하는 모든 방식으로 사용될 수 있다고 항상 가정하세요. 예를 들어, 데이터베이스 자격 증명이 데이터 삭제를 허용한다면, 해당 자격 증명을 사용할 수 있는 모든 LLM이 실제로 데이터를 삭제할 수 있다고 가정하는 것이 가장 안전합니다.
* [**심층 방어**](https://en.wikipedia.org/wiki/Defense_in_depth_(computing)): 완벽한 보안 기술은 없습니다. Fine-tuning과 좋은 chain 설계는 Large Language Model (LLM)이 실수할 가능성을 줄일 수 있지만 완전히 제거할 수는 없습니다. 보안을 보장하기 위해 단일 방어 계층에 의존하기보다는 여러 계층의 보안 접근 방식을 결합하는 것이 가장 좋습니다. 예를 들어: LLM이 명시적으로 사용하도록 의도된 데이터에만 접근할 수 있도록 읽기 전용 권한과 샌드박싱을 모두 사용하세요.

이를 따르지 않을 경우의 위험에는 다음이 포함되지만 이에 국한되지 않습니다:

* 데이터 손상 또는 손실
* 기밀 정보에 대한 무단 접근
* 중요한 리소스의 성능 저하 또는 가용성 손상

완화 전략이 포함된 예시 시나리오:

* 사용자가 파일 시스템에 접근할 수 있는 agent에게 삭제해서는 안 되는 파일을 삭제하거나 민감한 정보가 포함된 파일의 내용을 읽도록 요청할 수 있습니다. 완화하려면 agent가 특정 디렉토리만 사용하도록 제한하고 읽거나 쓰기에 안전한 파일만 읽거나 쓸 수 있도록 허용하세요. 컨테이너 내에서 agent를 실행하여 추가로 샌드박싱하는 것을 고려하세요.
* 사용자가 외부 API에 쓰기 접근 권한이 있는 agent에게 API에 악의적인 데이터를 쓰거나 해당 API에서 데이터를 삭제하도록 요청할 수 있습니다. 완화하려면 agent에게 읽기 전용 API 키를 제공하거나 이러한 오용에 이미 저항력이 있는 엔드포인트만 사용하도록 제한하세요.
* 사용자가 데이터베이스에 접근할 수 있는 agent에게 테이블을 삭제하거나 스키마를 변경하도록 요청할 수 있습니다. 완화하려면 agent가 접근해야 하는 테이블로만 자격 증명 범위를 지정하고 READ-ONLY 자격 증명 발급을 고려하세요.

파일 시스템, API 또는 데이터베이스와 같은 외부 리소스에 접근하는 애플리케이션을 구축하는 경우, 회사의 보안 팀과 상담하여 애플리케이션을 가장 잘 설계하고 보호하는 방법을 결정하는 것을 고려하세요.

## OSS 취약점 보고

LangChain은 오픈소스 프로젝트를 위한 버그 바운티 프로그램을 제공하기 위해 [huntr by Protect AI](https://huntr.com/)와 파트너십을 맺고 있습니다.

LangChain 오픈소스 프로젝트와 관련된 보안 취약점은 [huntr](https://huntr.com/bounties/disclose/?target=https%3A%2F%2Fgithub.com%2Flangchain-ai%2Flangchain&validSearch=true)에 보고해주세요.

취약점을 보고하기 전에 다음을 검토하세요:

1) 아래의 범위 내 대상 및 범위 외 대상
2) [langchain-ai/langchain](https://docs.langchain.com/oss/python/contributing/code#repository-structure) monorepo 구조
3) 보안 취약점과 개발자 책임을 구분하기 위한 위의 [모범 사례](#모범-사례)

### 범위 내 대상

다음 패키지와 레포지토리는 버그 바운티 대상입니다:

* langchain-core
* langchain (예외 사항 참조)
* langchain-community (예외 사항 참조)
* langgraph
* langserve

### 범위 외 대상

huntr에서 정의한 모든 범위 외 대상 및 다음:

* **langchain-experimental**: 이 레포지토리는 실험적 코드를 위한 것이며 버그 바운티 대상이 아닙니다([패키지 경고](https://pypi.org/project/langchain-experimental/) 참조). 이에 대한 버그 보고는 흥미롭거나 시간 낭비로 표시되며 바운티 없이 게시됩니다.
* **tools**: langchain 또는 langchain-community의 Tools는 버그 바운티 대상이 아닙니다. 여기에는 다음 디렉토리가 포함됩니다
  * libs/langchain/langchain/tools
  * libs/community/langchain_community/tools
  * 자세한 내용은 [모범 사례](#모범-사례)를 검토하세요. 일반적으로 tools는 실제 세계와 상호작용합니다. 개발자는 코드의 보안 영향을 이해하고 tools의 보안에 책임을 져야 합니다.
* 보안 공지로 문서화된 코드. 이는 사례별로 결정되지만, 코드가 이미 애플리케이션을 안전하게 만들기 위해 따라야 할 개발자용 가이드라인으로 문서화되어 있으므로 바운티 대상이 아닐 가능성이 높습니다.
* LangSmith 관련 레포지토리 또는 API ([LangSmith 취약점 보고](#langsmith-취약점-보고) 참조)

## LangSmith 취약점 보고

LangSmith와 관련된 보안 취약점은 `security@langchain.dev`로 이메일을 보내 보고해주세요.

* LangSmith 사이트: [https://smith.langchain.com](https://smith.langchain.com)
* SDK 클라이언트: [https://github.com/langchain-ai/langsmith-sdk](https://github.com/langchain-ai/langsmith-sdk)

### 기타 보안 우려 사항

기타 보안 우려 사항이 있으시면 `security@langchain.dev`로 문의해주세요.
