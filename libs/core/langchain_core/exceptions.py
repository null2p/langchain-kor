"""LangChain을 위한 커스텀 **예외**입니다."""

from enum import Enum
from typing import Any


class LangChainException(Exception):  # noqa: N818
    """일반 LangChain 예외입니다."""


class TracerException(LangChainException):
    """tracers 모듈의 예외를 위한 기본 클래스입니다."""


class OutputParserException(ValueError, LangChainException):  # noqa: N818
    """출력 파서가 파싱 오류를 나타내기 위해 발생시켜야 하는 예외입니다.

    이는 출력 파서 내에서 발생할 수 있는 다른 코드나 실행 오류와 파싱 오류를 구분하기 위해
    존재합니다. `OutputParserException`은 파싱 오류를 수정하는 방식으로 catch하고 처리할 수 있으며,
    다른 오류는 발생됩니다.
    """

    def __init__(
        self,
        error: Any,
        observation: str | None = None,
        llm_output: str | None = None,
        send_to_llm: bool = False,  # noqa: FBT001,FBT002
    ):
        """`OutputParserException`을 생성합니다.

        Args:
            error: 다시 발생되는 오류 또는 오류 메시지
            observation: 문제를 해결하기 위해 모델에 전달할 수 있는
                오류에 대한 문자열 설명
            llm_output: 오류가 발생한 문자열 모델 출력

            send_to_llm: `OutputParserException`이 발생한 후
                observation과 llm_output을 에이전트로 다시 전송할지 여부.
                이는 에이전트를 구동하는 기본 모델에게 이전 출력이 잘못 구조화되었다는
                컨텍스트를 제공하여, 올바른 형식으로 출력을 업데이트하기를 기대합니다.

        Raises:
            ValueError: `send_to_llm`이 True이지만 observation 또는
                `llm_output`이 제공되지 않은 경우
        """
        if isinstance(error, str):
            error = create_message(
                message=error, error_code=ErrorCode.OUTPUT_PARSING_FAILURE
            )
        super().__init__(error)
        if send_to_llm and (observation is None or llm_output is None):
            msg = (
                "Arguments 'observation' & 'llm_output'"
                " are required if 'send_to_llm' is True"
            )
            raise ValueError(msg)
        self.observation = observation
        self.llm_output = llm_output
        self.send_to_llm = send_to_llm


class ErrorCode(Enum):
    """오류 코드입니다."""

    INVALID_PROMPT_INPUT = "INVALID_PROMPT_INPUT"
    INVALID_TOOL_RESULTS = "INVALID_TOOL_RESULTS"
    MESSAGE_COERCION_FAILURE = "MESSAGE_COERCION_FAILURE"
    MODEL_AUTHENTICATION = "MODEL_AUTHENTICATION"
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    MODEL_RATE_LIMIT = "MODEL_RATE_LIMIT"
    OUTPUT_PARSING_FAILURE = "OUTPUT_PARSING_FAILURE"


def create_message(*, message: str, error_code: ErrorCode) -> str:
    """LangChain 문제 해결 가이드 링크가 포함된 메시지를 생성합니다.

    Args:
        message: 표시할 메시지
        error_code: 표시할 오류 코드

    Returns:
        문제 해결 링크가 포함된 전체 메시지
    """
    return (
        f"{message}\n"
        "For troubleshooting, visit: https://python.langchain.com/docs/"
        f"troubleshooting/errors/{error_code.value} "
    )
