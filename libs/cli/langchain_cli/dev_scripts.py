"""템플릿 패키지를 위한 개발 스크립트."""

from collections.abc import Sequence
from typing import Literal

from fastapi import FastAPI
from langserve import add_routes

from langchain_cli.utils.packages import get_langserve_export, get_package_root


def create_demo_server(
    *,
    config_keys: Sequence[str] = (),
    playground_type: Literal["default", "chat"] = "default",
) -> FastAPI:
    """현재 템플릿을 위한 데모 서버를 생성합니다.

    Args:
        config_keys: playground에 노출할 구성 키의 선택적 시퀀스.
        playground_type: 사용할 playground 타입.

    Returns:
        데모 서버.

    Raises:
        KeyError: `pyproject.toml` 파일에 필수 필드가 누락된 경우.
        ImportError: `pyproject.toml`에 정의된 모듈을 가져올 수 없는 경우.
    """
    app = FastAPI()
    package_root = get_package_root()
    pyproject = package_root / "pyproject.toml"
    try:
        package = get_langserve_export(pyproject)

        mod = __import__(package["module"], fromlist=[package["attr"]])

        chain = getattr(mod, package["attr"])
        add_routes(
            app,
            chain,
            config_keys=config_keys,
            playground_type=playground_type,
        )
    except KeyError as e:
        msg = "Missing fields from pyproject.toml"
        raise KeyError(msg) from e
    except ImportError as e:
        msg = "Could not import module defined in pyproject.toml"
        raise ImportError(msg) from e

    return app


def create_demo_server_configurable() -> FastAPI:
    """구성 가능한 데모 서버를 생성합니다.

    Returns:
        구성 가능한 데모 서버.
    """
    return create_demo_server(config_keys=["configurable"])


def create_demo_server_chat() -> FastAPI:
    """채팅 데모 서버를 생성합니다.

    Returns:
        채팅 데모 서버.
    """
    return create_demo_server(playground_type="chat")
