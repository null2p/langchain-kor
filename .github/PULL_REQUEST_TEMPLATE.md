(이 전체 텍스트 블록을 교체하세요)

LangChain에 기여해 주셔서 감사합니다! Pull Request를 리뷰 준비 상태로 표시하려면 다음 단계를 따르세요. **이러한 단계 중 하나라도 완료되지 않으면 PR은 리뷰 대상으로 고려되지 않습니다.**

- [ ] **PR 제목**: 다음 형식을 따릅니다: {TYPE}({SCOPE}): {DESCRIPTION}
  - 예시:
    - feat(core): add multi-tenant support
    - fix(cli): resolve flag parsing error
    - docs(openai): update API usage examples
  - 허용되는 `{TYPE}` 값:
    - feat, fix, docs, style, refactor, perf, test, build, ci, chore, revert, release
  - 허용되는 `{SCOPE}` 값 (선택사항):
    - core, cli, langchain, standard-tests, text-splitters, docs, anthropic, chroma, deepseek, exa, fireworks, groq, huggingface, mistralai, nomic, ollama, openai, perplexity, prompty, qdrant, xai, infra
  - 제목을 작성한 후에는 이 체크리스트 항목을 삭제하세요. PR에 포함하지 마세요.

- [ ] **PR 메시지**: ***이 전체 체크리스트를 삭제***하고 다음으로 교체하세요
  - **설명:** 변경 사항에 대한 설명. 관련 이슈가 있는 경우 [종료 키워드](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/linking-a-pull-request-to-an-issue#linking-a-pull-request-to-an-issue-using-a-keyword)를 포함하세요.
  - **이슈:** 수정하는 이슈 번호 (해당하는 경우, 예: Fixes #123)
  - **의존성:** 이 변경에 필요한 모든 의존성

- [ ] **린트 및 테스트**: 수정한 패키지의 루트에서 `make format`, `make lint` 및 `make test`를 실행하세요. **이 세 가지가 CI에서 통과하지 않으면 PR을 고려하지 않습니다.** 자세한 내용은 [기여 가이드라인](https://docs.langchain.com/oss/python/contributing)을 참조하세요.

추가 가이드라인:

- 대부분의 PR은 하나 이상의 패키지를 건드려서는 안 됩니다.
- 유닛 테스트에 **필수적**이지 않은 한, `pyproject.toml` 파일에 의존성을 추가하지 마세요(선택적 의존성도 포함). 마찬가지로, 필수 의존성을 추가하는 경우가 아니면 `uv.lock` 파일을 업데이트하지 마세요.
- 변경 사항은 하위 호환성을 유지해야 합니다.
- 선택적 의존성은 함수 내에서 임포트되도록 하세요.
