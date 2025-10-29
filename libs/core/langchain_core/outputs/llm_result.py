"""LLMResult 클래스입니다."""

from __future__ import annotations

from copy import deepcopy
from typing import Literal

from pydantic import BaseModel

from langchain_core.outputs.chat_generation import ChatGeneration, ChatGenerationChunk
from langchain_core.outputs.generation import Generation, GenerationChunk
from langchain_core.outputs.run_info import RunInfo


class LLMResult(BaseModel):
    """LLM 호출 결과를 담는 컨테이너입니다.

    채팅 모델과 LLM 모두 LLMResult 객체를 생성합니다. 이 객체는 생성된 출력과
    모델 제공자가 반환하려는 모든 추가 정보를 포함합니다.
    """

    generations: list[
        list[Generation | ChatGeneration | GenerationChunk | ChatGenerationChunk]
    ]
    """생성된 출력입니다.

    리스트의 첫 번째 차원은 서로 다른 입력 프롬프트에 대한 완성을 나타냅니다.

    리스트의 두 번째 차원은 주어진 프롬프트에 대한 서로 다른 후보 생성을 나타냅니다.

    - **LLM**에서 반환될 때 타입은 `list[list[Generation]]`입니다.
    - **채팅 모델**에서 반환될 때 타입은 `list[list[ChatGeneration]]`입니다.

    ChatGeneration은 구조화된 채팅 메시지를 위한 필드를 가진 Generation의 하위 클래스입니다.
    """
    llm_output: dict | None = None
    """임의의 LLM 제공자별 출력입니다.

    이 딕셔너리는 제공자가 반환하려는 모든 정보를 포함할 수 있는 자유 형식 딕셔너리입니다.
    표준화되어 있지 않으며 제공자별로 다릅니다.

    사용자는 일반적으로 이 필드에 의존하지 말고 AIMessage에 있는 표준화된 필드에서
    관련 정보에 접근해야 합니다.
    """
    run: list[RunInfo] | None = None
    """각 입력에 대한 모델 호출의 메타데이터 정보 리스트입니다.

    자세한 내용은 `langchain_core.outputs.run_info.RunInfo`를 참조하세요.
    """

    type: Literal["LLMResult"] = "LLMResult"
    """타입은 직렬화 목적으로만 사용됩니다."""

    def flatten(self) -> list[LLMResult]:
        """생성을 단일 리스트로 평탄화합니다.

        list[list[Generation]] -> list[LLMResult]로 언팩하며, 반환된 각 LLMResult는
        단일 Generation만 포함합니다. 토큰 사용 정보가 사용 가능한 경우, 다운스트림에서 토큰
        사용량을 과다 집계하지 않도록 최상위 선택 Generation에 해당하는 LLMResult에만
        유지됩니다.

        Returns:
            각 LLMResult가 단일 Generation을 포함하는 LLMResult의 리스트입니다.
        """
        llm_results = []
        for i, gen_list in enumerate(self.generations):
            # Avoid double counting tokens in OpenAICallback
            if i == 0:
                llm_results.append(
                    LLMResult(
                        generations=[gen_list],
                        llm_output=self.llm_output,
                    )
                )
            else:
                if self.llm_output is not None:
                    llm_output = deepcopy(self.llm_output)
                    llm_output["token_usage"] = {}
                else:
                    llm_output = None
                llm_results.append(
                    LLMResult(
                        generations=[gen_list],
                        llm_output=llm_output,
                    )
                )
        return llm_results

    def __eq__(self, other: object) -> bool:
        """실행 관련 메타데이터를 무시하고 `LLMResult` 동등성을 확인합니다.

        Args:
            other: 비교할 다른 `LLMResult` 객체입니다.

        Returns:
            generations와 `llm_output`이 동일하면 `True`, 그렇지 않으면 `False`입니다.
        """
        if not isinstance(other, LLMResult):
            return NotImplemented
        return (
            self.generations == other.generations
            and self.llm_output == other.llm_output
        )

    __hash__ = None  # type: ignore[assignment]
