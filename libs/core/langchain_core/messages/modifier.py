"""다른 메시지를 삭제하는 역할을 하는 메시지."""

from typing import Any, Literal

from langchain_core.messages.base import BaseMessage


class RemoveMessage(BaseMessage):
    """다른 메시지를 삭제하는 역할을 하는 메시지."""

    type: Literal["remove"] = "remove"
    """메시지의 타입 (직렬화에 사용)."""

    def __init__(
        self,
        id: str,
        **kwargs: Any,
    ) -> None:
        """RemoveMessage를 생성합니다.

        Args:
            id: 제거할 메시지의 ID.
            **kwargs: 메시지에 전달할 추가 필드.

        Raises:
            ValueError: kwargs에 'content' 필드가 전달된 경우.

        """
        if kwargs.pop("content", None):
            msg = "RemoveMessage does not support 'content' field."
            raise ValueError(msg)

        super().__init__("", id=id, **kwargs)
