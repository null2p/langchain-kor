"""**채팅 세션**은 메시지와 함수 호출의 모음입니다."""

from collections.abc import Sequence
from typing import TypedDict

from langchain_core.messages import BaseMessage


class ChatSession(TypedDict, total=False):
    """채팅 세션입니다.

    채팅 세션은 단일 대화, 채널 또는 기타 메시지 그룹을 나타냅니다.
    """

    messages: Sequence[BaseMessage]
    """소스에서 로드한 LangChain 채팅 메시지의 시퀀스입니다."""
    functions: Sequence[dict]
    """메시지에 대한 함수 호출 사양의 시퀀스입니다."""
