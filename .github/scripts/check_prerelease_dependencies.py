"""프리릴리스를 릴리스하는 경우가 아니라면 프리릴리스를 허용하는 의존성이 없는지 확인합니다."""

import sys

import tomllib

if __name__ == "__main__":
    # 명령줄 인자에서 TOML 파일 경로 가져오기
    toml_file = sys.argv[1]

    with open(toml_file, "rb") as file:
        toml_data = tomllib.load(file)

    # rc 또는 dev 버전을 릴리스하는지 확인
    version = toml_data["project"]["version"]
    releasing_rc = "rc" in version or "dev" in version

    # 그렇지 않은 경우, 의존성을 순회하며 프리릴리스를 허용하는 것이 없는지 확인
    if not releasing_rc:
        dependencies = toml_data["project"]["dependencies"]
        for dep_version in dependencies:
            dep_version_string = (
                dep_version["version"] if isinstance(dep_version, dict) else dep_version
            )

            if "rc" in dep_version_string:
                raise ValueError(
                    f"의존성 {dep_version}에 프리릴리스 버전이 있습니다. 이를 제거하세요."
                )

            if isinstance(dep_version, dict) and dep_version.get(
                "allow-prereleases", False
            ):
                raise ValueError(
                    f"의존성 {dep_version}의 allow-prereleases가 true로 설정되어 있습니다. 이를 제거하세요."
                )
