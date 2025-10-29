# LangChain 프로젝트 전역 개발 가이드라인

## 핵심 개발 원칙

### 1. 안정적인 공개 인터페이스 유지 ⚠️ 매우 중요

**공개/내보내는 메서드의 함수 시그니처, 인자 위치, 이름을 항상 유지하도록 노력하세요.**

❌ **나쁜 예 - 호환성을 깨뜨리는 변경:**

```python
def get_user(id, verbose=False):  # `user_id`에서 변경됨
    pass
```

✅ **좋은 예 - 안정적인 인터페이스:**

```python
def get_user(user_id: str, verbose: bool = False) -> User:
    """Retrieve user by ID with optional verbose output."""
    pass
```

**공개 API를 변경하기 전에:**

- 함수/클래스가 `__init__.py`에서 내보내지는지 확인
- 테스트와 예제에서 기존 사용 패턴 찾아보기
- 새 매개변수에는 키워드 전용 인자 사용: `*, new_param: str = "default"`
- 실험적 기능은 docstring 경고로 명확히 표시 (MkDocs Material admonitions 사용, 예: `!!! warning`)

🧠 *스스로에게 물어보세요:* "이 변경이 지난주에 사용했던 누군가의 코드를 깨뜨릴까요?"

### 2. 코드 품질 기준

**모든 Python 코드는 타입 힌트와 반환 타입을 반드시 포함해야 합니다.**

❌ **나쁜 예:**

```python
def p(u, d):
    return [x for x in u if x not in d]
```

✅ **좋은 예:**

```python
def filter_unknown_users(users: list[str], known_users: set[str]) -> list[str]:
    """Filter out users that are not in the known users set.

    Args:
        users: List of user identifiers to filter.
        known_users: Set of known/valid user identifiers.

    Returns:
        List of users that are not in the known_users set.
    """
    return [user for user in users if user not in known_users]
```

**스타일 요구사항:**

- **자기 설명적인** 설명적인 변수명을 사용하세요. 지나치게 짧거나 모호한 식별자는 피하세요.
- 복잡한 함수(>20줄)는 가능한 경우 더 작고 집중된 함수로 분해하세요
- 불필요한 추상화나 성급한 최적화를 피하세요
- 수정 중인 코드베이스의 기존 패턴을 따르세요

### 3. 테스트 요구사항

**모든 새 기능이나 버그 수정은 반드시 유닛 테스트로 커버되어야 합니다.**

**테스트 구조:**

- 유닛 테스트: `tests/unit_tests/` (네트워크 호출 불가)
- 통합 테스트: `tests/integration_tests/` (네트워크 호출 허용)
- 테스트 프레임워크로 `pytest` 사용

**테스트 품질 체크리스트:**

- [ ] 새로운 로직이 깨졌을 때 테스트가 실패하는가
- [ ] Happy path가 커버되는가
- [ ] 엣지 케이스와 에러 조건이 테스트되는가
- [ ] 외부 의존성에 fixtures/mocks를 사용하는가
- [ ] 테스트가 결정적인가 (불안정한 테스트 없음)

체크리스트 질문:

- [ ] 새로운 로직이 깨졌을 때 테스트 스위트가 실패하는가?
- [ ] 모든 예상 동작이 실행되는가 (happy path, 잘못된 입력 등)?
- [ ] 테스트가 필요한 곳에 fixtures나 mocks를 사용하는가?

```python
def test_filter_unknown_users():
    """Test filtering unknown users from a list."""
    users = ["alice", "bob", "charlie"]
    known_users = {"alice", "bob"}

    result = filter_unknown_users(users, known_users)

    assert result == ["charlie"]
    assert len(result) == 1
```

### 4. 보안 및 위험 평가

**보안 체크리스트:**

- 사용자 제어 입력에 `eval()`, `exec()`, `pickle` 사용 금지
- 적절한 예외 처리 (bare `except:` 금지) 및 에러 메시지에 `msg` 변수 사용
- 커밋 전 도달 불가능한 코드/주석 처리된 코드 제거
- 경쟁 조건이나 리소스 누수 (파일 핸들, 소켓, 스레드) 확인
- 적절한 리소스 정리 보장 (파일 핸들, 연결)

❌ **나쁜 예:**

```python
def load_config(path):
    with open(path) as f:
        return eval(f.read())  # ⚠️ 절대 config에 eval 사용 금지
```

✅ **좋은 예:**

```python
import json

def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
```

### 5. 문서화 기준

**모든 공개 함수에 Args 섹션을 포함한 Google 스타일 docstring을 사용하세요.**

❌ **불충분한 문서화:**

```python
def send_email(to, msg):
    """Send an email to a recipient."""
```

✅ **완전한 문서화:**

```python
def send_email(to: str, msg: str, *, priority: str = "normal") -> bool:
    """
    Send an email to a recipient with specified priority.

    Args:
        to: The email address of the recipient.
        msg: The message body to send.
        priority: Email priority level (`'low'`, `'normal'`, `'high'`).

    Returns:
        `True` if email was sent successfully, `False` otherwise.

    Raises:
        `InvalidEmailError`: If the email address format is invalid.
        `SMTPConnectionError`: If unable to connect to email server.
    """
```

**문서화 가이드라인:**

- 타입은 함수 시그니처에 작성하고, docstring에는 작성하지 않음
  - 기본값이 있는 경우, 후처리나 조건부 설정이 있지 않는 한 docstring에 반복하지 않음
- 설명에서 "무엇을"보다 "왜"에 집중
- 모든 매개변수, 반환값, 예외를 문서화
- 설명을 간결하되 명확하게 유지
- 미국식 영어 철자 사용 (예: "behavior", "behaviour" 아님)

📌 *팁:* 설명을 간결하되 명확하게 유지하세요. 자명하지 않은 경우에만 반환값을 문서화하세요.

### 6. 아키텍처 개선

**개선할 수 있는 코드를 발견하면 더 나은 설계를 제안하세요:**

❌ **나쁜 설계:**

```python
def process_data(data, db_conn, email_client, logger):
    # 너무 많은 일을 하는 함수
    validated = validate_data(data)
    result = db_conn.save(validated)
    email_client.send_notification(result)
    logger.log(f"Processed {len(data)} items")
    return result
```

✅ **더 나은 설계:**

```python
@dataclass
class ProcessingResult:
    """Result of data processing operation."""
    items_processed: int
    success: bool
    errors: List[str] = field(default_factory=list)

class DataProcessor:
    """Handles data validation, storage, and notification."""

    def __init__(self, db_conn: Database, email_client: EmailClient):
        self.db = db_conn
        self.email = email_client

    def process(self, data: List[dict]) -> ProcessingResult:
        """Process and store data with notifications."""
        validated = self._validate_data(data)
        result = self.db.save(validated)
        self._notify_completion(result)
        return result
```

**설계 개선 영역:**

**더 깔끔하고**, **더 확장 가능하고**, **더 단순한** 설계가 있다면, 다음을 수행할 개선 사항을 강조하고 제안하세요:

- 공유 유틸리티를 통한 코드 중복 감소
- 유닛 테스트를 더 쉽게 만들기
- 관심사의 분리 개선 (단일 책임)
- 의존성 주입을 통해 유닛 테스트를 더 쉽게 만들기
- 복잡성을 추가하지 않으면서 명확성 추가
- 구조화된 데이터에는 dataclass 선호

## 개발 도구 및 명령어

### 패키지 관리

```bash
# 패키지 추가
uv add package-name

# 프로젝트 의존성 동기화
uv sync
uv lock
```

### 테스팅

```bash
# 유닛 테스트 실행 (네트워크 없음)
make test

# 통합 테스트는 실행하지 마세요. API 키가 설정되어야 합니다

# 특정 테스트 파일 실행
uv run --group test pytest tests/unit_tests/test_specific.py
```

### 코드 품질

```bash
# 코드 린트
make lint

# 코드 포맷
make format

# 타입 체킹
uv run --group lint mypy .
```

### 의존성 관리 패턴

**로컬 개발 의존성:**

```toml
[tool.uv.sources]
langchain-core = { path = "../core", editable = true }
langchain-tests = { path = "../standard-tests", editable = true }
```

**도구의 경우, `langchain_core.tools`의 `@tool` 데코레이터를 사용하세요:**

```python
from langchain_core.tools import tool

@tool
def search_database(query: str) -> str:
    """Search the database for relevant information.

    Args:
        query: The search query string.
    """
    # Implementation here
    return results
```

## 커밋 표준

**PR 제목에 Conventional Commits 형식을 사용하세요:**

- `feat(core): add multi-tenant support`
- `fix(cli): resolve flag parsing error`
- `docs: update API usage examples`
- `docs(openai): update API usage examples`

## 프레임워크별 가이드라인

- 기본 추상화를 위해 `langchain-core`의 기존 패턴을 따르세요
- 실행 추적을 위해 `langchain_core.callbacks` 사용
- 적용 가능한 곳에 적절한 스트리밍 지원 구현
- 레거시 `LLMChain`과 같은 deprecated 컴포넌트 피하기

### 파트너 통합

- 기존 파트너 라이브러리에 확립된 패턴 따르기
- 표준 인터페이스 구현 (`BaseChatModel`, `BaseEmbeddings` 등)
- 포괄적인 통합 테스트 포함
- API 키 요구사항 및 인증 문서화

---

## 빠른 참조 체크리스트

코드 변경을 제출하기 전에:

- [ ] **호환성 깨짐**: 공개 API 변경 사항이 없는지 확인
- [ ] **타입 힌트**: 모든 함수에 완전한 타입 어노테이션 포함
- [ ] **테스트**: 새 기능이 완전히 테스트됨
- [ ] **보안**: 위험한 패턴 없음 (eval, 조용한 실패 등)
- [ ] **문서화**: 공개 함수에 Google 스타일 docstring 포함
- [ ] **코드 품질**: `make lint` 및 `make format` 통과
- [ ] **아키텍처**: 해당되는 경우 개선 사항 제안
- [ ] **커밋 메시지**: Conventional Commits 형식 준수
