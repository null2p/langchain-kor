<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset=".github/images/logo-dark.svg">
    <source media="(prefers-color-scheme: dark)" srcset=".github/images/logo-light.svg">
    <img alt="LangChain Logo" src=".github/images/logo-dark.svg" width="80%">
  </picture>
</p>

<p align="center">
    신뢰할 수 있는 agents를 위한 플랫폼
</p>

<p align="center">
  <a href="https://opensource.org/licenses/MIT" target="_blank">
      <img src="https://img.shields.io/pypi/l/langchain" alt="PyPI - License">
  </a>
  <a href="https://pypistats.org/packages/langchain" target="_blank">
      <img src="https://img.shields.io/pepy/dt/langchain" alt="PyPI - Downloads">
  </a>
  <a href="https://pypi.org/project/langchain/#history" target="_blank">
      <img src="https://img.shields.io/pypi/v/langchain?label=%20" alt="Version">
  </a>
  <a href="https://vscode.dev/redirect?url=vscode://ms-vscode-remote.remote-containers/cloneInVolume?url=https://github.com/langchain-ai/langchain" target="_blank">
      <img src="https://img.shields.io/static/v1?label=Dev%20Containers&message=Open&color=blue&logo=visualstudiocode" alt="Open in Dev Containers">
  </a>
  <a href="https://codespaces.new/langchain-ai/langchain" target="_blank">
      <img src="https://github.com/codespaces/badge.svg" alt="Open in Github Codespace" title="Open in Github Codespace" width="150" height="20">
  </a>
  <a href="https://codspeed.io/langchain-ai/langchain" target="_blank">
      <img src="https://img.shields.io/endpoint?url=https://codspeed.io/badge.json" alt="CodSpeed Badge">
  </a>
  <a href="https://twitter.com/langchainai" target="_blank">
      <img src="https://img.shields.io/twitter/url/https/twitter.com/langchainai.svg?style=social&label=Follow%20%40LangChainAI" alt="Twitter / X">
  </a>
</p>

LangChain은 LLM 기반 애플리케이션을 구축하기 위한 프레임워크입니다. 상호 운용 가능한 컴포넌트와 서드파티 통합을 연결하여 AI 애플리케이션 개발을 단순화하며, 기반 기술이 발전함에 따라 미래에도 대비할 수 있도록 도와줍니다.

```bash
pip install langchain
```

---

**문서**: LangChain에 대해 더 알아보려면 [문서](https://docs.langchain.com/oss/python/langchain/overview)를 확인하세요.

더 고급 커스터마이징이나 agent orchestration을 찾고 계신다면, 제어 가능한 agent workflows를 구축하기 위한 프레임워크인 [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)를 확인해보세요.

> [!NOTE]
> JS/TS 라이브러리를 찾고 계신가요? [LangChain.js](https://github.com/langchain-ai/langchainjs)를 확인해보세요.

## 왜 LangChain을 사용하나요?

LangChain은 models, embeddings, vector stores 등을 위한 표준 인터페이스를 통해 개발자가 LLM 기반 애플리케이션을 구축할 수 있도록 도와줍니다.

LangChain 사용처:

- **실시간 데이터 증강**. model providers, tools, vector stores, retrievers 등과의 방대한 통합 라이브러리를 활용하여 LLM을 다양한 데이터 소스 및 외부/내부 시스템에 쉽게 연결할 수 있습니다.
- **Model 상호 운용성**. 엔지니어링 팀이 애플리케이션 요구사항에 가장 적합한 선택을 찾기 위해 실험하면서 models을 자유롭게 교체할 수 있습니다. 업계 최전선이 발전함에 따라 빠르게 적응하세요 — LangChain의 추상화는 추진력을 잃지 않고 계속 나아갈 수 있게 합니다.

## LangChain 생태계

LangChain 프레임워크는 독립적으로 사용할 수 있지만, 모든 LangChain 제품과 원활하게 통합되어 LLM 애플리케이션을 구축할 때 개발자에게 완전한 도구 세트를 제공합니다.

LLM 애플리케이션 개발을 향상시키려면 LangChain과 함께 다음을 사용하세요:

- [LangSmith](https://www.langchain.com/langsmith) - agent 평가 및 observability에 유용합니다. 성능이 낮은 LLM 앱 실행을 디버깅하고, agent trajectories를 평가하며, 프로덕션에서 가시성을 확보하고, 시간이 지남에 따라 성능을 개선할 수 있습니다.
- [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) - 복잡한 작업을 안정적으로 처리할 수 있는 agents를 구축하세요. 저수준 agent orchestration 프레임워크인 LangGraph는 커스터마이징 가능한 아키텍처, long-term memory, human-in-the-loop workflows를 제공하며, LinkedIn, Uber, Klarna, GitLab과 같은 기업의 프로덕션 환경에서 신뢰받고 있습니다.
- [LangGraph Platform](https://docs.langchain.com/langgraph-platform) - 장기 실행되는 stateful workflows를 위해 특별히 제작된 배포 플랫폼으로 agents를 손쉽게 배포하고 확장하세요. 팀 간에 agents를 검색하고, 재사용하고, 구성하고, 공유하며 — [LangGraph Studio](https://langchain-ai.github.io/langgraph/concepts/langgraph_studio)에서 시각적 프로토타이핑을 통해 빠르게 반복할 수 있습니다.

## 추가 리소스

- [Learn](https://docs.langchain.com/oss/python/learn): 사용 사례, 개념 개요 등.
- [API Reference](https://reference.langchain.com/python): LangChain의 기본 패키지 및 통합 탐색에 대한 상세한 레퍼런스.
- [Contributing Guide](https://docs.langchain.com/oss/python/contributing/overview): LangChain에 기여하는 방법을 배우고 좋은 첫 이슈를 찾아보세요.
- [LangChain Forum](https://forum.langchain.com): 커뮤니티와 연결하고 모든 기술적 질문, 아이디어, 피드백을 공유하세요.
- [Chat LangChain](https://chat.langchain.com): 질문하고 문서와 채팅하세요.
