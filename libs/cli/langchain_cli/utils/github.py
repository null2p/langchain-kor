"""GitHub 유틸리티."""

from __future__ import annotations

import http.client
import json


def list_packages(*, contains: str | None = None) -> list[str]:
    """langchain 저장소 templates 디렉토리의 모든 패키지를 나열합니다.

    Args:
        contains: 패키지 이름에 포함되어야 하는 선택적 부분 문자열.

    Returns:
        패키지 이름의 리스트.
    """
    conn = http.client.HTTPSConnection("api.github.com")
    try:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "langchain-cli",
        }

        conn.request(
            "GET",
            "/repos/langchain-ai/langchain/contents/templates",
            headers=headers,
        )
        res = conn.getresponse()

        res_str = res.read()

        data = json.loads(res_str)
        package_names = [
            p["name"] for p in data if p["type"] == "dir" and p["name"] != "docs"
        ]
        return (
            [p for p in package_names if contains in p] if contains else package_names
        )
    finally:
        conn.close()
