"""Pytest conftest."""

from __future__ import annotations

import gzip
from os import PathLike
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from vcr import VCR
from vcr.persisters.filesystem import CassetteNotFoundError
from vcr.request import Request


class CustomSerializer:
    """YAML 및 gzip을 사용하는 VCR 카세트용 커스텀 직렬화기.

    신뢰할 수 없는 입력에 대해 안전하게 설계되지 않은 VCR의 기본 yaml 직렬화기를
    사용하지 않기 위해 커스텀 직렬화기를 사용합니다.

    이 단계는 카세트 파일이 압축된 YAML 형식이기 때문에 개발 또는 디버깅 중에
    내용을 검사하기 더 어려워질 수 있어 필요한 추가 예방 조치입니다.
    """

    @staticmethod
    def serialize(cassette_dict: dict) -> bytes:
        """카세트를 YAML로 변환하고 압축합니다."""
        cassette_dict["requests"] = [
            {
                "method": request.method,
                "uri": request.uri,
                "body": request.body,
                "headers": {k: [v] for k, v in request.headers.items()},
            }
            for request in cassette_dict["requests"]
        ]
        yml = yaml.safe_dump(cassette_dict)
        return gzip.compress(yml.encode("utf-8"))

    @staticmethod
    def deserialize(data: bytes) -> dict:
        """데이터를 압축 해제하고 YAML에서 변환합니다."""
        decoded_yaml = gzip.decompress(data).decode("utf-8")
        cassette = cast("dict[str, Any]", yaml.safe_load(decoded_yaml))
        cassette["requests"] = [Request(**request) for request in cassette["requests"]]
        return cassette


class CustomPersister:
    """`CustomSerializer`를 사용하는 VCR용 커스텀 영속성 관리자."""

    @classmethod
    def load_cassette(
        cls,
        cassette_path: str | PathLike[str],
        serializer: CustomSerializer,
    ) -> tuple[dict, dict]:
        """파일에서 카세트를 로드합니다."""
        # If cassette path is already Path this is a no-op
        cassette_path = Path(cassette_path)
        if not cassette_path.is_file():
            msg = f"Cassette file {cassette_path} does not exist."
            raise CassetteNotFoundError(msg)
        with cassette_path.open(mode="rb") as f:
            data = f.read()
        deser = serializer.deserialize(data)
        return deser["requests"], deser["responses"]

    @staticmethod
    def save_cassette(
        cassette_path: str | PathLike[str],
        cassette_dict: dict,
        serializer: CustomSerializer,
    ) -> None:
        """카세트를 파일에 저장합니다."""
        data = serializer.serialize(cassette_dict)
        # if cassette path is already Path this is no operation
        cassette_path = Path(cassette_path)
        cassette_folder = cassette_path.parent
        if not cassette_folder.exists():
            cassette_folder.mkdir(parents=True)
        with cassette_path.open("wb") as f:
            f.write(data)


# A list of headers that should be filtered out of the cassettes.
# These are typically associated with sensitive information and should
# not be stored in cassettes.
_BASE_FILTER_HEADERS = [
    ("authorization", "PLACEHOLDER"),
    ("x-api-key", "PLACEHOLDER"),
    ("api-key", "PLACEHOLDER"),
]


@pytest.fixture(scope="session")
def _base_vcr_config() -> dict:
    """모든 카세트가 받을 VCR 구성을 반환합니다.

    (`vcr.VCR(**kwargs)`에서 허용되는 모든 항목을 여기에 넣을 수 있습니다.)
    """
    return {
        "record_mode": "once",
        "filter_headers": _BASE_FILTER_HEADERS.copy(),
        "match_on": ["method", "uri", "body"],
        "allow_playback_repeats": True,
        "decode_compressed_response": True,
        "cassette_library_dir": "tests/cassettes",
        "path_transformer": VCR.ensure_suffix(".yaml"),
    }


@pytest.fixture(scope="session")
def vcr_config(_base_vcr_config: dict) -> dict:
    """VCR 구성 픽스처."""
    return _base_vcr_config
