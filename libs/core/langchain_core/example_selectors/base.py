"""프롬프트에 포함할 예제를 선택하기 위한 인터페이스."""

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.runnables import run_in_executor


class BaseExampleSelector(ABC):
    """프롬프트에 포함할 예제를 선택하기 위한 인터페이스."""

    @abstractmethod
    def add_example(self, example: dict[str, str]) -> Any:
        """스토어에 새로운 예제를 추가합니다.

        Args:
            example: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.

        Returns:
            임의의 반환 값.
        """

    async def aadd_example(self, example: dict[str, str]) -> Any:
        """스토어에 새로운 예제를 비동기로 추가합니다.

        Args:
            example: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.

        Returns:
            임의의 반환 값.
        """
        return await run_in_executor(None, self.add_example, example)

    @abstractmethod
    def select_examples(self, input_variables: dict[str, str]) -> list[dict]:
        """입력을 기반으로 사용할 예제를 선택합니다.

        Args:
            input_variables: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.

        Returns:
            예제 목록.
        """

    async def aselect_examples(self, input_variables: dict[str, str]) -> list[dict]:
        """입력을 기반으로 사용할 예제를 비동기로 선택합니다.

        Args:
            input_variables: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.

        Returns:
            예제 목록.
        """
        return await run_in_executor(None, self.select_examples, input_variables)
