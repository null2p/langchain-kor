"""문자열 출력 파서."""

from typing_extensions import override

from langchain_core.output_parsers.transform import BaseTransformOutputParser


class StrOutputParser(BaseTransformOutputParser[str]):
    """LLMResult를 가장 가능성 높은 문자열로 파싱하는 OutputParser입니다."""

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """StrOutputParser가 직렬화 가능한지 여부입니다.

        Returns:
            True
        """
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "schema", "output_parser"]`
        """
        return ["langchain", "schema", "output_parser"]

    @property
    def _type(self) -> str:
        """직렬화를 위한 출력 파서 타입을 반환합니다."""
        return "default"

    @override
    def parse(self, text: str) -> str:
        """입력 텍스트를 변경 없이 반환합니다."""
        return text
