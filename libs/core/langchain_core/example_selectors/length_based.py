"""길이를 기반으로 예제를 선택합니다."""

import re
from collections.abc import Callable

from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

from langchain_core.example_selectors.base import BaseExampleSelector
from langchain_core.prompts.prompt import PromptTemplate


def _get_length_based(text: str) -> int:
    return len(re.split("\n| ", text))


class LengthBasedExampleSelector(BaseExampleSelector, BaseModel):
    """길이를 기반으로 예제를 선택합니다."""

    examples: list[dict]
    """프롬프트 템플릿이 기대하는 예제 목록."""

    example_prompt: PromptTemplate
    """예제를 포맷하는 데 사용되는 프롬프트 템플릿."""

    get_text_length: Callable[[str], int] = _get_length_based
    """프롬프트 길이를 측정하는 함수. 기본값은 단어 수."""

    max_length: int = 2048
    """프롬프트의 최대 길이. 이를 초과하면 예제가 잘립니다."""

    example_text_lengths: list[int] = Field(default_factory=list)  # :meta private:
    """각 예제의 길이."""

    def add_example(self, example: dict[str, str]) -> None:
        """목록에 새로운 예제를 추가합니다.

        Args:
            example: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.
        """
        self.examples.append(example)
        string_example = self.example_prompt.format(**example)
        self.example_text_lengths.append(self.get_text_length(string_example))

    async def aadd_example(self, example: dict[str, str]) -> None:
        """목록에 새로운 예제를 비동기로 추가합니다.

        Args:
            example: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.
        """
        self.add_example(example)

    @model_validator(mode="after")
    def post_init(self) -> Self:
        """예제가 올바르게 포맷되었는지 검증합니다."""
        if self.example_text_lengths:
            return self
        string_examples = [self.example_prompt.format(**eg) for eg in self.examples]
        self.example_text_lengths = [self.get_text_length(eg) for eg in string_examples]
        return self

    def select_examples(self, input_variables: dict[str, str]) -> list[dict]:
        """입력 길이를 기반으로 사용할 예제를 선택합니다.

        Args:
            input_variables: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.

        Returns:
            프롬프트에 포함할 예제 목록.
        """
        inputs = " ".join(input_variables.values())
        remaining_length = self.max_length - self.get_text_length(inputs)
        i = 0
        examples = []
        while remaining_length > 0 and i < len(self.examples):
            new_length = remaining_length - self.example_text_lengths[i]
            if new_length < 0:
                break
            examples.append(self.examples[i])
            remaining_length = new_length
            i += 1
        return examples

    async def aselect_examples(self, input_variables: dict[str, str]) -> list[dict]:
        """입력 길이를 기반으로 사용할 예제를 비동기로 선택합니다.

        Args:
            input_variables: 입력 변수를 키로, 해당 값을 값으로 하는 딕셔너리.

        Returns:
            프롬프트에 포함할 예제 목록.
        """
        return self.select_examples(input_variables)
