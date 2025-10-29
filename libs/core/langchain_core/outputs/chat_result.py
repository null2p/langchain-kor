"""채팅 결과 스키마입니다."""

from pydantic import BaseModel

from langchain_core.outputs.chat_generation import ChatGeneration


class ChatResult(BaseModel):
    """단일 프롬프트를 사용한 채팅 모델 호출의 결과를 나타냅니다.

    이 컨테이너는 일부 채팅 모델 구현에서 내부적으로 사용되며,
    최종적으로 보다 일반적인 `LLMResult` 객체로 매핑된 다음
    `AIMessage` 객체로 투영됩니다.

    채팅 모델을 사용하는 LangChain 사용자는 일반적으로 `AIMessage`(실행 가능한 인터페이스에서
    반환됨) 또는 `LLMResult`(콜백을 통해 사용 가능)를 통해 정보에 접근합니다. 자세한 내용은
    `AIMessage`와 `LLMResult` 스키마 문서를 참조하세요.
    """

    generations: list[ChatGeneration]
    """채팅 생성의 리스트입니다.

    Generations는 단일 입력 프롬프트에 대한 여러 후보 생성을 허용하기 위한 리스트입니다.
    """
    llm_output: dict | None = None
    """임의의 LLM 제공자별 출력입니다.

    이 딕셔너리는 제공자가 반환하려는 모든 정보를 포함할 수 있는 자유 형식 딕셔너리입니다.
    표준화되어 있지 않으며 제공자별로 다릅니다.

    사용자는 일반적으로 이 필드에 의존하지 말고 AIMessage에 있는 표준화된 필드에서
    관련 정보에 접근해야 합니다.
    """
