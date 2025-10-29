"""임베딩 유닛 테스트."""

import os
from abc import abstractmethod
from unittest import mock

import pytest
from langchain_core.embeddings import Embeddings
from pydantic import SecretStr

from langchain_tests.base import BaseStandardTests


class EmbeddingsTests(BaseStandardTests):
    """임베딩 테스트 기본 클래스."""

    @property
    @abstractmethod
    def embeddings_class(self) -> type[Embeddings]:
        """임베딩 클래스."""

    @property
    def embedding_model_params(self) -> dict:
        """임베딩 모델 매개변수."""
        return {}

    @pytest.fixture
    def model(self) -> Embeddings:
        """임베딩 모델 픽스처."""
        return self.embeddings_class(**self.embedding_model_params)


class EmbeddingsUnitTests(EmbeddingsTests):
    """임베딩 유닛 테스트를 위한 기본 클래스.

    테스트 서브클래스는 테스트할 임베딩 모델을 지정하기 위해 `embeddings_class` 속성을
    구현해야 합니다. 초기화 매개변수를 지정하기 위해 `embedding_model_params` 속성을
    오버라이드할 수도 있습니다.

    ```python
    from typing import Type

    from langchain_tests.unit_tests import EmbeddingsUnitTests
    from my_package.embeddings import MyEmbeddingsModel


    class TestMyEmbeddingsModelUnit(EmbeddingsUnitTests):
        @property
        def embeddings_class(self) -> Type[MyEmbeddingsModel]:
            # 여기에서 테스트할 임베딩 모델 클래스를 반환합니다
            return MyEmbeddingsModel

        @property
        def embedding_model_params(self) -> dict:
            # 모델에 대한 초기화 매개변수를 반환합니다.
            return {"model": "model-001"}
    ```
    !!! note
        개별 테스트 메서드에 대한 API 참조에는 문제 해결 팁이 포함되어 있습니다.

    환경 변수로부터의 초기화 테스트
        `init_from_env_params` 속성을 오버라이드하면 환경 변수로부터의 초기화에 대한
        추가 테스트가 활성화됩니다. 자세한 내용은 아래를 참조하세요.

        ??? note "`init_from_env_params`"

            이 속성은 유닛 테스트에서 환경 변수로부터의 초기화를 테스트하는 데 사용됩니다.
            환경 변수, 추가 초기화 인수, 확인할 예상 인스턴스 속성을 지정하는 세 개의
            딕셔너리 튜플을 반환해야 합니다.

            기본값은 빈 딕셔너리입니다. 오버라이드되지 않으면 테스트가 건너뜁니다.

            ```python
            @property
            def init_from_env_params(self) -> Tuple[dict, dict, dict]:
                return (
                    {
                        "MY_API_KEY": "api_key",
                    },
                    {
                        "model": "model-001",
                    },
                    {
                        "my_api_key": "api_key",
                    },
                )
            ```
    """

    def test_init(self) -> None:
        """모델 초기화를 테스트합니다.

        ??? note "문제 해결"

            이 테스트가 실패하면 `embedding_model_params`가 지정되었는지 그리고
            해당 매개변수로 모델을 초기화할 수 있는지 확인하세요.
        """
        model = self.embeddings_class(**self.embedding_model_params)
        assert model is not None

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        """환경 변수로부터의 초기화 매개변수.

        이 속성은 유닛 테스트에서 환경 변수로부터의 초기화를 테스트하는 데 사용됩니다.
        환경 변수, 추가 초기화 인수, 확인할 예상 인스턴스 속성을 지정하는 세 개의
        딕셔너리 튜플을 반환해야 합니다.
        """
        return {}, {}, {}

    def test_init_from_env(self) -> None:
        """환경 변수로부터의 초기화를 테스트합니다.

        `init_from_env_params` 속성에 의존합니다.
        해당 속성이 설정되지 않으면 테스트가 건너뜁니다.

        ??? note "문제 해결"

            이 테스트가 실패하면 `init_from_env_params`가 올바르게 지정되었는지 그리고
            초기화 중에 환경 변수로부터 모델 매개변수가 올바르게 설정되는지 확인하세요.
        """
        env_params, embeddings_params, expected_attrs = self.init_from_env_params
        if env_params:
            with mock.patch.dict(os.environ, env_params):
                model = self.embeddings_class(**embeddings_params)
            assert model is not None
            for k, expected in expected_attrs.items():
                actual = getattr(model, k)
                if isinstance(actual, SecretStr):
                    actual = actual.get_secret_value()
                assert actual == expected
