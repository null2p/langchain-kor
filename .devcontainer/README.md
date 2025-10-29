# Dev container

이 프로젝트는 컨테이너를 완전한 기능을 갖춘 개발 환경으로 사용할 수 있게 해주는 [dev container](https://containers.dev/)를 포함하고 있습니다.

이 폴더의 dev container 구성을 사용하면 도구를 로컬에 설치할 필요 없이 앱을 빌드하고 실행할 수 있습니다! [GitHub Codespaces](https://github.com/features/codespaces)나 [VS Code Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)에서 사용할 수 있습니다.

## GitHub Codespaces

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/langchain-ai/langchain)

위의 버튼을 사용하거나, 다음 단계를 따라 이 저장소를 Codespace에서 열 수 있습니다:

1. <https://github.com/langchain-ai/langchain> 상단의 **Code** 드롭다운 메뉴를 클릭합니다.
1. **Codespaces** 탭을 클릭합니다.
1. **Create codespace on master**를 클릭합니다.

자세한 정보는 [GitHub 문서](https://docs.github.com/en/free-pro-team@latest/github/developing-online-with-codespaces/creating-a-codespace#creating-a-codespace)를 확인하세요.

## VS Code Dev Containers

[![Open in Dev Containers](https://img.shields.io/static/v1?label=Dev%20Containers&message=Open&color=blue&logo=visualstudiocode)](https://vscode.dev/redirect?url=vscode://ms-vscode-remote.remote-containers/cloneInVolume?url=https://github.com/langchain-ai/langchain)

> [!NOTE]
> 위 링크를 클릭하면 로컬에 클론된 저장소가 *아닌* 메인 저장소(`langchain-ai/langchain`)가 열립니다. 라이브러리를 실행하고 테스트만 하려면 괜찮지만, 기여하려면 아래 링크를 사용하고 사용자 이름과 클론된 저장소 이름으로 교체하세요:

```txt
https://vscode.dev/redirect?url=vscode://ms-vscode-remote.remote-containers/cloneInVolume?url=https://github.com/&lt;YOUR_USERNAME&gt;/&lt;YOUR_CLONED_REPO_NAME&gt;
```

그러면 기여하고 풀 리퀘스트를 생성할 수 있는 로컬 클론 저장소를 갖게 됩니다.

VS Code와 Docker가 이미 설치되어 있다면, 위의 버튼을 사용하여 시작할 수 있습니다. 이는 VSCode를 사용하여 필요한 경우 Dev Containers 확장 프로그램을 자동으로 설치하고, 소스 코드를 컨테이너 볼륨에 클론하고, 사용할 dev container를 시작합니다.

또는 다음 단계를 따라 VS Code Dev Containers 확장 프로그램을 사용하여 컨테이너에서 이 저장소를 열 수도 있습니다:

1. 개발 컨테이너를 처음 사용하는 경우, [시작 단계](https://aka.ms/vscode-remote/containers/getting-started)에서 시스템이 사전 요구 사항(예: Docker 설치)을 충족하는지 확인하세요.

2. 로컬에 클론된 코드 사본을 엽니다:

   - 이 저장소를 로컬 파일 시스템에 Fork하고 Clone합니다.
   - <kbd>F1</kbd>을 누르고 **Dev Containers: Open Folder in Container...** 명령을 선택합니다.
   - 이 폴더의 클론된 사본을 선택하고, 컨테이너가 시작될 때까지 기다린 후 사용해보세요!

[Dev Containers 문서](https://code.visualstudio.com/docs/devcontainers/containers)에서 자세히 알아볼 수 있습니다.

## 팁과 요령

- 컨테이너와 Windows에서 동일한 저장소 폴더로 작업하는 경우, 일관된 줄 끝(line endings)을 원할 것입니다 (그렇지 않으면 SCM 뷰에서 수백 개의 변경 사항을 볼 수 있습니다). 이 저장소의 루트에 있는 `.gitattributes` 파일은 줄 끝 변환을 비활성화하여 이를 방지합니다. 자세한 정보는 [팁과 요령](https://code.visualstudio.com/docs/devcontainers/tips-and-tricks#_resolving-git-line-ending-issues-in-containers-resulting-in-many-modified-files)을 참조하세요.
- 이 dev container에서 사용된 이미지의 내용을 검토하려면, [devcontainers/images](https://github.com/devcontainers/images/tree/main/src/python) 저장소에서 확인할 수 있습니다.
