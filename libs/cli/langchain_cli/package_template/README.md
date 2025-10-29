# __package_name__

TODO: What does this package do

## 환경 설정

TODO: What environment variables need to be set (if any)

## 사용법

이 패키지를 사용하려면 먼저 LangChain CLI가 설치되어 있어야 합니다:

```shell
pip install -U langchain-cli
```

새로운 LangChain 프로젝트를 생성하고 이 패키지만 설치하려면 다음과 같이 하세요:

```shell
langchain app new my-app --package __package_name__
```

기존 프로젝트에 추가하려면 다음을 실행하세요:

```shell
langchain app add __package_name__
```

그리고 `server.py` 파일에 다음 코드를 추가하세요:

```python
__app_route_code__
```

(선택사항) 이제 LangSmith를 구성해봅시다.
LangSmith는 LangChain 애플리케이션을 추적, 모니터링 및 디버깅하는 데 도움을 줍니다.
LangSmith에 가입하려면 [여기](https://smith.langchain.com/)를 방문하세요.
액세스 권한이 없다면 이 섹션을 건너뛰어도 됩니다.

```shell
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=<your-api-key>
export LANGSMITH_PROJECT=<your-project>  # if not specified, defaults to "default"
```

이 디렉토리 안에 있다면 다음 명령으로 LangServe 인스턴스를 직접 시작할 수 있습니다:

```shell
langchain serve
```

이렇게 하면 FastAPI 앱이 시작되고 서버가 로컬에서 실행됩니다.
[http://localhost:8000](http://localhost:8000)

모든 템플릿은 [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)에서 확인할 수 있습니다.
플레이그라운드는 [http://127.0.0.1:8000/__package_name__/playground](http://127.0.0.1:8000/__package_name__/playground)에서 접근할 수 있습니다.

코드에서 템플릿에 접근하려면:

```python
from langserve.client import RemoteRunnable

runnable = RemoteRunnable("http://localhost:8000/__package_name__")
```
