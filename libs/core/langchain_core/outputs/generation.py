"""생성 출력 스키마입니다."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.load import Serializable
from langchain_core.utils._merge import merge_dicts


class Generation(Serializable):
    """단일 텍스트 생성 출력입니다.

    Generation은 일반 텍스트(채팅 메시지가 아닌)를 생성하는
    `"구식" LLM <https://python.langchain.com/docs/concepts/text_llms/>__`의 응답을
    나타냅니다.

    이 모델은 채팅 모델에서 내부적으로 사용되며, 최종적으로 보다 일반적인 `LLMResult` 객체로
    매핑된 다음 `AIMessage` 객체로 투영됩니다.

    채팅 모델을 사용하는 LangChain 사용자는 일반적으로 `AIMessage`(실행 가능한 인터페이스에서
    반환됨) 또는 `LLMResult`(콜백을 통해 사용 가능)를 통해 정보에 접근합니다. 자세한 내용은
    `AIMessage`와 `LLMResult` 스키마 문서를 참조하세요.
    """

    text: str
    """생성된 텍스트 출력입니다."""

    generation_info: dict[str, Any] | None = None
    """제공자의 원시 응답입니다.

    종료 이유나 토큰 로그 확률과 같은 것들을 포함할 수 있습니다.
    """
    type: Literal["Generation"] = "Generation"
    """타입은 직렬화 목적으로만 사용됩니다.
    이 클래스의 경우 "Generation"으로 설정됩니다."""

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스가 직렬화 가능하므로 True를 반환합니다."""
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "schema", "output"]`
        """
        return ["langchain", "schema", "output"]


class GenerationChunk(Generation):
    """다른 Generation 청크와 연결될 수 있는 Generation 청크입니다."""

    def __add__(self, other: GenerationChunk) -> GenerationChunk:
        """두 개의 `GenerationChunk`를 연결합니다.

        Args:
            other: 연결할 다른 `GenerationChunk`입니다.

        Raises:
            TypeError: other가 `GenerationChunk`가 아닌 경우 발생합니다.

        Returns:
            self와 other로부터 연결된 새로운 `GenerationChunk`입니다.
        """
        if isinstance(other, GenerationChunk):
            generation_info = merge_dicts(
                self.generation_info or {},
                other.generation_info or {},
            )
            return GenerationChunk(
                text=self.text + other.text,
                generation_info=generation_info or None,
            )
        msg = f"unsupported operand type(s) for +: '{type(self)}' and '{type(other)}'"
        raise TypeError(msg)
