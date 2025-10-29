"""pyproject.toml 파일에서 의존성의 최소 버전을 가져옵니다."""

import sys
from collections import defaultdict

if sys.version_info >= (3, 11):
    import tomllib
else:
    # stdlib tomllib이 없는 Python 3.10 이하용
    import tomli as tomllib

import re
from typing import List

import requests
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version, parse

MIN_VERSION_LIBS = [
    "langchain-core",
    "langchain",
    "langchain-text-splitters",
    "numpy",
    "SQLAlchemy",
]

# 일부 라이브러리는 여러 라이브러리의 동시 변경으로 인해
# 릴리스 시에만 확인됩니다
SKIP_IF_PULL_REQUEST = [
    "langchain-core",
    "langchain-text-splitters",
    "langchain",
]


def get_pypi_versions(package_name: str) -> List[str]:
    """PyPI에서 패키지의 사용 가능한 모든 버전을 가져옵니다.

    Args:
        package_name: 패키지 이름

    Returns:
        사용 가능한 모든 버전 목록

    Raises:
        requests.exceptions.RequestException: PyPI API 요청이 실패한 경우
        KeyError: 패키지를 찾을 수 없거나 응답 형식이 예상과 다른 경우
    """
    pypi_url = f"https://pypi.org/pypi/{package_name}/json"
    response = requests.get(pypi_url)
    response.raise_for_status()
    return list(response.json()["releases"].keys())


def get_minimum_version(package_name: str, spec_string: str) -> str | None:
    """주어진 제약 조건을 만족하는 최소 게시된 버전을 찾습니다.

    Args:
        package_name: 패키지 이름
        spec_string: 버전 사양 문자열(예: ">=0.2.43,<0.4.0,!=0.3.0")

    Returns:
        최소 호환 버전 또는 호환 버전을 찾을 수 없는 경우 None
    """
    # ^0.0.z를 0.0.z로 재작성(제약 조건 문자열의 어디에나 있을 수 있음)
    spec_string = re.sub(r"\^0\.0\.(\d+)", r"0.0.\1", spec_string)
    # ^0.y.z를 >=0.y.z,<0.y+1로 재작성(제약 조건 문자열의 어디에나 있을 수 있음)
    for y in range(1, 10):
        spec_string = re.sub(
            rf"\^0\.{y}\.(\d+)", rf">=0.{y}.\1,<0.{y + 1}", spec_string
        )
    # ^x.y.z를 >=x.y.z,<x+1.0.0으로 재작성(제약 조건 문자열의 어디에나 있을 수 있음)
    for x in range(1, 10):
        spec_string = re.sub(
            rf"\^{x}\.(\d+)\.(\d+)", rf">={x}.\1.\2,<{x + 1}", spec_string
        )

    spec_set = SpecifierSet(spec_string)
    all_versions = get_pypi_versions(package_name)

    valid_versions = []
    for version_str in all_versions:
        try:
            version = parse(version_str)
            if spec_set.contains(version):
                valid_versions.append(version)
        except ValueError:
            continue

    return str(min(valid_versions)) if valid_versions else None


def _check_python_version_from_requirement(
    requirement: Requirement, python_version: str
) -> bool:
    if not requirement.marker:
        return True
    else:
        marker_str = str(requirement.marker)
        if "python_version" or "python_full_version" in marker_str:
            python_version_str = "".join(
                char
                for char in marker_str
                if char.isdigit() or char in (".", "<", ">", "=", ",")
            )
            return check_python_version(python_version, python_version_str)
        return True


def get_min_version_from_toml(
    toml_path: str,
    versions_for: str,
    python_version: str,
    *,
    include: list | None = None,
):
    # TOML 파일 파싱
    with open(toml_path, "rb") as file:
        toml_data = tomllib.load(file)

    dependencies = defaultdict(list)
    for dep in toml_data["project"]["dependencies"]:
        requirement = Requirement(dep)
        dependencies[requirement.name].append(requirement)

    # 최소 버전을 저장할 딕셔너리 초기화
    min_versions = {}

    # MIN_VERSION_LIBS의 라이브러리에 대해 반복
    for lib in set(MIN_VERSION_LIBS + (include or [])):
        if versions_for == "pull_request" and lib in SKIP_IF_PULL_REQUEST:
            # 일부 라이브러리는 여러 라이브러리의 동시 변경으로 인해
            # 릴리스 시에만 확인됩니다
            continue
        # 의존성에 라이브러리가 있는지 확인
        if lib in dependencies:
            if include and lib not in include:
                continue
            requirements = dependencies[lib]
            for requirement in requirements:
                if _check_python_version_from_requirement(requirement, python_version):
                    version_string = str(requirement.specifier)
                    break

            # parse_version을 사용하여 version_string에서 최소 지원 버전 가져오기
            min_version = get_minimum_version(lib, version_string)

            # min_versions 딕셔너리에 최소 버전 저장
            min_versions[lib] = min_version

    return min_versions


def check_python_version(version_string, constraint_string):
    """주어진 Python 버전이 주어진 제약 조건과 일치하는지 확인합니다.

    Args:
        version_string: Python 버전을 나타내는 문자열(예: "3.8.5").
        constraint_string: 패키지의 Python 버전 제약 조건을 나타내는 문자열
            (예: ">=3.6, <4.0").

    Returns:
        버전이 제약 조건과 일치하면 True
    """

    # ^0.0.z를 0.0.z로 재작성(제약 조건 문자열의 어디에나 있을 수 있음)
    constraint_string = re.sub(r"\^0\.0\.(\d+)", r"0.0.\1", constraint_string)
    # ^0.y.z를 >=0.y.z,<0.y+1.0으로 재작성(제약 조건 문자열의 어디에나 있을 수 있음)
    for y in range(1, 10):
        constraint_string = re.sub(
            rf"\^0\.{y}\.(\d+)", rf">=0.{y}.\1,<0.{y + 1}.0", constraint_string
        )
    # ^x.y.z를 >=x.y.z,<x+1.0.0으로 재작성(제약 조건 문자열의 어디에나 있을 수 있음)
    for x in range(1, 10):
        constraint_string = re.sub(
            rf"\^{x}\.0\.(\d+)", rf">={x}.0.\1,<{x + 1}.0.0", constraint_string
        )

    try:
        version = Version(version_string)
        constraints = SpecifierSet(constraint_string)
        return version in constraints
    except Exception as e:
        print(f"오류: {e}")
        return False


if __name__ == "__main__":
    # 명령줄 인자에서 TOML 파일 경로 가져오기
    toml_file = sys.argv[1]
    versions_for = sys.argv[2]
    python_version = sys.argv[3]
    assert versions_for in ["release", "pull_request"]

    # 함수를 호출하여 최소 버전 가져오기
    min_versions = get_min_version_from_toml(toml_file, versions_for, python_version)

    print(" ".join([f"{lib}=={version}" for lib, version in min_versions.items()]))
