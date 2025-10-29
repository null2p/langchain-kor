"""git diff를 분석하여 어떤 디렉토리를 테스트해야 하는지 결정합니다.

변경 사항을 기반으로 어떤 LangChain 패키지 및 디렉토리를 테스트, 린트 또는 빌드해야 하는지
지능적으로 결정합니다. 패키지 간 의존성 관계를 처리하고, 파일 변경 사항을 적절한 CI 작업
구성에 매핑하며, GitHub Actions를 위한 JSON 구성을 출력합니다.

- 변경된 파일을 영향을 받는 패키지 디렉토리에 매핑(libs/core, libs/partners/*, 등)
- 핵심 컴포넌트가 변경될 때 의존 패키지를 포함하도록 의존성 그래프 구축
- 적절한 Python 버전으로 테스트 매트릭스 구성 생성
- Pydantic 버전 테스트 및 성능 벤치마크에 대한 특별 케이스 처리

check_diffs 워크플로의 일부로 사용됩니다.
"""

import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import tomllib
from get_min_versions import get_min_version_from_toml
from packaging.requirements import Requirement

LANGCHAIN_DIRS = [
    "libs/core",
    "libs/text-splitters",
    "libs/langchain",
    "libs/langchain_v1",
]

# True로 설정하면 core 의존성을 무시합니다
# core에 의존하는 각 개별 패키지의 CI를 통과시킬 수 있도록
# 예: core를 건드리면 textsplitters 등을 CI에 추가하지 않습니다
IGNORE_CORE_DEPENDENTS = False

# 무시된 파트너는 의존성에서 제거되지만
# 직접 편집된 경우에는 여전히 실행됩니다
IGNORED_PARTNERS = [
    # CI 불안정성으로 인해 의존성에서 huggingface 제거
    # 특히 huggingface 작업에서
    # https://github.com/langchain-ai/langchain/issues/25558
    "huggingface",
    # prompty는 Python 3.13에서 numpy 문제 발생
    # https://github.com/langchain-ai/langchain/actions/runs/12651104685/job/35251034969?pr=29065
    "prompty",
]


def all_package_dirs() -> Set[str]:
    return {
        "/".join(path.split("/")[:-1]).lstrip("./")
        for path in glob.glob("./libs/**/pyproject.toml", recursive=True)
        if "libs/cli" not in path and "libs/standard-tests" not in path
    }


def dependents_graph() -> dict:
    """패키지 -> 의존성의 매핑을 구성합니다

    패키지가 변경될 때 해당 패키지의 모든 의존성에 대해 테스트를 실행할 수 있도록 합니다.
    """
    dependents = defaultdict(set)

    for path in glob.glob("./libs/**/pyproject.toml", recursive=True):
        if "template" in path:
            continue

        # pyproject.toml에서 정규 및 테스트 의존성 로드
        with open(path, "rb") as f:
            pyproject = tomllib.load(f)

        pkg_dir = "libs" + "/".join(path.split("libs")[1].split("/")[:-1])
        for dep in [
            *pyproject["project"]["dependencies"],
            *pyproject["dependency-groups"]["test"],
        ]:
            requirement = Requirement(dep)
            package_name = requirement.name
            if "langchain" in dep:
                dependents[package_name].add(pkg_dir)
                continue

        # extended_testing_deps.txt에서 확장 의존성 로드
        package_path = Path(path).parent
        extended_requirement_path = package_path / "extended_testing_deps.txt"
        if extended_requirement_path.exists():
            with open(extended_requirement_path, "r") as f:
                extended_deps = f.read().splitlines()
                for depline in extended_deps:
                    if depline.startswith("-e "):
                        # 편집 가능한 의존성
                        assert depline.startswith("-e ../partners/"), (
                            "확장 테스트 의존성은 파트너 패키지만 편집 가능하게 설치해야 합니다"
                        )
                        partner = depline.split("partners/")[1]
                        dep = f"langchain-{partner}"
                    else:
                        dep = depline.split("==")[0]

                    if "langchain" in dep:
                        dependents[dep].add(pkg_dir)

    for k in dependents:
        for partner in IGNORED_PARTNERS:
            if f"libs/partners/{partner}" in dependents[k]:
                dependents[k].remove(f"libs/partners/{partner}")
    return dependents


def add_dependents(dirs_to_eval: Set[str], dependents: dict) -> List[str]:
    updated = set()
    for dir_ in dirs_to_eval:
        # core는 의존성이 매우 많으므로 수동으로 처리
        if "core" in dir_:
            updated.add(dir_)
            continue
        pkg = "langchain-" + dir_.split("/")[-1]
        updated.update(dependents[pkg])
        updated.add(dir_)
    return list(updated)


def _get_configs_for_single_dir(job: str, dir_: str) -> List[Dict[str, str]]:
    if job == "test-pydantic":
        return _get_pydantic_test_configs(dir_)

    if job == "codspeed":
        py_versions = ["3.13"]
    elif dir_ == "libs/core":
        py_versions = ["3.10", "3.11", "3.12", "3.13", "3.14"]
    # 특정 디렉토리에 대한 커스텀 로직
    elif dir_ in {"libs/partners/chroma", "libs/partners/nomic"}:
        py_versions = ["3.10", "3.13"]
    else:
        py_versions = ["3.10", "3.14"]

    return [{"working-directory": dir_, "python-version": py_v} for py_v in py_versions]


def _get_pydantic_test_configs(
    dir_: str, *, python_version: str = "3.12"
) -> List[Dict[str, str]]:
    with open("./libs/core/uv.lock", "rb") as f:
        core_uv_lock_data = tomllib.load(f)
    for package in core_uv_lock_data["package"]:
        if package["name"] == "pydantic":
            core_max_pydantic_minor = package["version"].split(".")[1]
            break

    with open(f"./{dir_}/uv.lock", "rb") as f:
        dir_uv_lock_data = tomllib.load(f)

    for package in dir_uv_lock_data["package"]:
        if package["name"] == "pydantic":
            dir_max_pydantic_minor = package["version"].split(".")[1]
            break

    core_min_pydantic_version = get_min_version_from_toml(
        "./libs/core/pyproject.toml", "release", python_version, include=["pydantic"]
    )["pydantic"]
    core_min_pydantic_minor = (
        core_min_pydantic_version.split(".")[1]
        if "." in core_min_pydantic_version
        else "0"
    )
    dir_min_pydantic_version = get_min_version_from_toml(
        f"./{dir_}/pyproject.toml", "release", python_version, include=["pydantic"]
    ).get("pydantic", "0.0.0")
    dir_min_pydantic_minor = (
        dir_min_pydantic_version.split(".")[1]
        if "." in dir_min_pydantic_version
        else "0"
    )

    max_pydantic_minor = min(
        int(dir_max_pydantic_minor),
        int(core_max_pydantic_minor),
    )
    min_pydantic_minor = max(
        int(dir_min_pydantic_minor),
        int(core_min_pydantic_minor),
    )

    configs = [
        {
            "working-directory": dir_,
            "pydantic-version": f"2.{v}.0",
            "python-version": python_version,
        }
        for v in range(min_pydantic_minor, max_pydantic_minor + 1)
    ]
    return configs


def _get_configs_for_multi_dirs(
    job: str, dirs_to_run: Dict[str, Set[str]], dependents: dict
) -> List[Dict[str, str]]:
    if job == "lint":
        dirs = add_dependents(
            dirs_to_run["lint"] | dirs_to_run["test"] | dirs_to_run["extended-test"],
            dependents,
        )
    elif job in ["test", "compile-integration-tests", "dependencies", "test-pydantic"]:
        dirs = add_dependents(
            dirs_to_run["test"] | dirs_to_run["extended-test"], dependents
        )
    elif job == "extended-tests":
        dirs = list(dirs_to_run["extended-test"])
    elif job == "codspeed":
        dirs = list(dirs_to_run["codspeed"])
    else:
        raise ValueError(f"알 수 없는 작업: {job}")

    return [
        config for dir_ in dirs for config in _get_configs_for_single_dir(job, dir_)
    ]


if __name__ == "__main__":
    files = sys.argv[1:]

    dirs_to_run: Dict[str, set] = {
        "lint": set(),
        "test": set(),
        "extended-test": set(),
        "codspeed": set(),
    }
    docs_edited = False

    if len(files) >= 300:
        # 최대 diff 길이는 300개 파일 - 누락된 파일이 있을 가능성이 있습니다
        dirs_to_run["lint"] = all_package_dirs()
        dirs_to_run["test"] = all_package_dirs()
        dirs_to_run["extended-test"] = set(LANGCHAIN_DIRS)

    for file in files:
        if any(
            file.startswith(dir_)
            for dir_ in (
                ".github/workflows",
                ".github/tools",
                ".github/actions",
                ".github/scripts/check_diff.py",
            )
        ):
            # 인프라 변경 사항(워크플로, 액션, CI 스크립트)은 안전 조치로
            # 모든 핵심 패키지에 대한 테스트를 트리거합니다. 이는 CI/CD
            # 인프라 변경이 변경 사항이 무관해 보이더라도(예: 문서 빌드 워크플로)
            # 패키지 테스트를 실수로 중단하지 않도록 보장합니다. 이는 의도적으로
            # 보수적이며 워크플로 수정으로 인한 예상치 못한 부작용을 포착합니다.
            #
            # 예시: .github/workflows/api_doc_build.yml을 수정하는 PR은
            # libs/core, libs/text-splitters, libs/langchain 및
            # libs/langchain_v1에 대한 lint/test 작업을 트리거합니다.
            # 워크플로가 문서에만 영향을 미칠 수 있더라도.
            dirs_to_run["extended-test"].update(LANGCHAIN_DIRS)

        if file.startswith("libs/core"):
            dirs_to_run["codspeed"].add("libs/core")
        if any(file.startswith(dir_) for dir_ in LANGCHAIN_DIRS):
            # 해당 디렉토리와 LANGCHAIN_DIRS의 모든 디렉토리를
            # 확장 테스트에 추가

            found = False
            for dir_ in LANGCHAIN_DIRS:
                if dir_ == "libs/core" and IGNORE_CORE_DEPENDENTS:
                    dirs_to_run["extended-test"].add(dir_)
                    continue
                if file.startswith(dir_):
                    found = True
                if found:
                    dirs_to_run["extended-test"].add(dir_)
        elif file.startswith("libs/standard-tests"):
            # TODO: standard-tests에 의존하는 모든 패키지를 포함하도록 업데이트(모든 파트너 패키지)
            # 참고: 외부 저장소 파트너에서는 실행되지 않습니다
            dirs_to_run["lint"].add("libs/standard-tests")
            dirs_to_run["test"].add("libs/standard-tests")
            dirs_to_run["test"].add("libs/partners/mistralai")
            dirs_to_run["test"].add("libs/partners/openai")
            dirs_to_run["test"].add("libs/partners/anthropic")
            dirs_to_run["test"].add("libs/partners/fireworks")
            dirs_to_run["test"].add("libs/partners/groq")

        elif file.startswith("libs/cli"):
            dirs_to_run["lint"].add("libs/cli")
            dirs_to_run["test"].add("libs/cli")

        elif file.startswith("libs/partners"):
            partner_dir = file.split("/")[2]
            if os.path.isdir(f"libs/partners/{partner_dir}") and [
                filename
                for filename in os.listdir(f"libs/partners/{partner_dir}")
                if not filename.startswith(".")
            ] != ["README.md"]:
                dirs_to_run["test"].add(f"libs/partners/{partner_dir}")
                # IGNORED_PARTNERS에 있거나 벤치마크가 없는 파트너는 codspeed 건너뛰기
                if partner_dir not in IGNORED_PARTNERS:
                    dirs_to_run["codspeed"].add(f"libs/partners/{partner_dir}")
            # 디렉토리가 삭제되었거나 tombstone readme만 있는 경우 건너뛰기
        elif file.startswith("libs/"):
            # libs/의 루트 수준 파일인지 확인(예: libs/README.md)
            file_parts = file.split("/")
            if len(file_parts) == 2:
                # libs/의 루트 수준 파일, 건너뛰기(테스트 불필요)
                continue
            raise ValueError(
                f"알 수 없는 lib: {file}. check_diff.py는 "
                "이 새로운 라이브러리에 대한 업데이트가 필요할 수 있습니다!"
            )
        elif file in [
            "pyproject.toml",
            "uv.lock",
        ]:  # 루트 uv 파일
            docs_edited = True

    dependents = dependents_graph()

    # 이제 dirs_by_job이 있습니다
    # todo: 이것을 정리해야 합니다
    map_job_to_configs = {
        job: _get_configs_for_multi_dirs(job, dirs_to_run, dependents)
        for job in [
            "lint",
            "test",
            "extended-tests",
            "compile-integration-tests",
            "dependencies",
            "test-pydantic",
            "codspeed",
        ]
    }

    for key, value in map_job_to_configs.items():
        json_output = json.dumps(value)
        print(f"{key}={json_output}")
