# __app_name__

## 설치

아직 설치하지 않았다면 LangChain CLI를 설치하세요.

```bash
pip install -U langchain-cli
```

## 패키지 추가

```bash
# https://github.com/langchain-ai/langchain/tree/master/templates 에서 패키지 추가
langchain app add $PROJECT_NAME

# 커스텀 GitHub 레포지토리 패키지 추가
langchain app add --repo $OWNER/$REPO
# 또는 전체 git 문자열로 (다른 git 제공자 지원):
# langchain app add git+https://github.com/hwchase17/chain-of-verification

# 커스텀 API 마운트 포인트 사용 (기본값은 `/{package_name}`)
langchain app add $PROJECT_NAME --api_path=/my/custom/path/rag
```

참고: 패키지는 API 경로로 제거합니다.

```bash
langchain app remove my/custom/path/rag
```

## LangSmith 설정 (선택사항)

LangSmith는 LangChain 애플리케이션을 추적, 모니터링 및 디버깅하는 데 도움을 줍니다.
LangSmith에 가입하려면 [여기](https://smith.langchain.com/)를 방문하세요.
액세스 권한이 없다면 이 섹션을 건너뛰어도 됩니다.

```shell
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=<your-api-key>
export LANGSMITH_PROJECT=<your-project>  # if not specified, defaults to "default"
```

## LangServe 실행

```bash
langchain serve
```

## Docker에서 실행

이 프로젝트 폴더에는 LangServe 앱을 쉽게 빌드하고 호스팅할 수 있는 Dockerfile이 포함되어 있습니다.

### 이미지 빌드

이미지를 빌드하려면 다음과 같이 하세요:

```shell
docker build . -t my-langserve-app
```

`my-langserve-app` 이외의 다른 이름으로 이미지를 태그한 경우,
다음 단계에서 사용할 수 있도록 메모해두세요.

### 로컬에서 이미지 실행

이미지를 실행하려면 애플리케이션에 필요한 모든 환경 변수를 포함해야 합니다.

아래 예시에서는 로컬 환경에 설정된 값으로 `OPENAI_API_KEY` 환경 변수를 주입합니다
(`$OPENAI_API_KEY`).

또한 `-p 8080:8080` 옵션으로 8080 포트를 노출합니다.

```shell
docker run -e OPENAI_API_KEY=$OPENAI_API_KEY -p 8080:8080 my-langserve-app
```
