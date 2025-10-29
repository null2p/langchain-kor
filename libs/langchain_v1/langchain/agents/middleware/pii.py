"""에이전트를 위한 PII 탐지 및 처리 미들웨어."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from langchain.agents.middleware._redaction import (
    PIIDetectionError,
    PIIMatch,
    RedactionRule,
    ResolvedRedactionRule,
    apply_strategy,
    detect_credit_card,
    detect_email,
    detect_ip,
    detect_mac_address,
    detect_url,
)
from langchain.agents.middleware.types import AgentMiddleware, AgentState, hook_config

if TYPE_CHECKING:
    from collections.abc import Callable

    from langgraph.runtime import Runtime


class PIIMiddleware(AgentMiddleware):
    """에이전트 대화에서 개인 식별 정보(PII)를 탐지하고 처리합니다.

    이 미들웨어는 일반적인 PII 유형을 탐지하고 이를 처리하기 위해 구성 가능한
    전략을 적용합니다. 사용자 입력과 에이전트 출력 모두에서 이메일, 신용카드,
    IP 주소, MAC 주소 및 URL을 탐지할 수 있습니다.

    내장 PII 유형:
        - `email`: 이메일 주소
        - `credit_card`: 신용카드 번호 (Luhn 알고리즘으로 검증됨)
        - `ip`: IP 주소 (표준 라이브러리로 검증됨)
        - `mac_address`: MAC 주소
        - `url`: URL (`http`/`https` 및 기본 URL 모두)

    전략:
        - `block`: PII가 탐지되면 예외 발생
        - `redact`: PII를 `[REDACTED_TYPE]` 플레이스홀더로 교체
        - `mask`: PII를 부분적으로 마스킹 (예: 신용카드의 경우 `****-****-****-1234`)
        - `hash`: PII를 결정적 해시로 교체 (예: `<email_hash:a1b2c3d4>`)

    전략 선택 가이드:

    | 전략     | 신원 보존 여부?     | 최적 사용                             |
    | -------- | ------------------- | --------------------------------------- |
    | `block`  | N/A                 | PII 완전히 회피                        |
    | `redact` | 아니오              | 일반 규정 준수, 로그 정화               |
    | `mask`   | 아니오              | 인간 가독성, 고객 서비스 UI             |
    | `hash`   | 예 (가명화)         | 분석, 디버깅                           |

    Example:
        ```python
        from langchain.agents.middleware import PIIMiddleware
        from langchain.agents import create_agent

        # Redact all emails in user input
        agent = create_agent(
            "openai:gpt-5",
            middleware=[
                PIIMiddleware("email", strategy="redact"),
            ],
        )

        # Use different strategies for different PII types
        agent = create_agent(
            "openai:gpt-4o",
            middleware=[
                PIIMiddleware("credit_card", strategy="mask"),
                PIIMiddleware("url", strategy="redact"),
                PIIMiddleware("ip", strategy="hash"),
            ],
        )

        # Custom PII type with regex
        agent = create_agent(
            "openai:gpt-5",
            middleware=[
                PIIMiddleware("api_key", detector=r"sk-[a-zA-Z0-9]{32}", strategy="block"),
            ],
        )
        ```
    """

    def __init__(
        self,
        pii_type: Literal["email", "credit_card", "ip", "mac_address", "url"] | str,  # noqa: PYI051
        *,
        strategy: Literal["block", "redact", "mask", "hash"] = "redact",
        detector: Callable[[str], list[PIIMatch]] | str | None = None,
        apply_to_input: bool = True,
        apply_to_output: bool = False,
        apply_to_tool_results: bool = False,
    ) -> None:
        """PII 탐지 미들웨어를 초기화합니다.

        Args:
            pii_type: 탐지할 PII 유형. 내장 유형
                (`email`, `credit_card`, `ip`, `mac_address`, `url`)
                또는 사용자 정의 유형 이름일 수 있습니다.
            strategy: 탐지된 PII를 처리하는 방법:

                * `block`: PII가 탐지되면 PIIDetectionError 발생
                * `redact`: `[REDACTED_TYPE]` 플레이스홀더로 교체
                * `mask`: PII를 부분적으로 마스킹 (마지막 몇 문자만 표시)
                * `hash`: 결정적 해시로 교체 (형식: `<type_hash:digest>`)

            detector: 사용자 정의 탐지기 함수 또는 정규식 패턴.

                * `Callable`인 경우: 콘텐츠 문자열을 받아
                    PIIMatch 객체 목록을 반환하는 함수
                * `str`인 경우: PII와 일치하는 정규식 패턴
                * `None`인 경우: pii_type에 대한 내장 탐지기 사용

            apply_to_input: 모델 호출 전에 사용자 메시지를 확인할지 여부.
            apply_to_output: 모델 호출 후에 AI 메시지를 확인할지 여부.
            apply_to_tool_results: 도구 실행 후에 도구 결과 메시지를 확인할지 여부.

        Raises:
            ValueError: pii_type이 내장 유형이 아니고 탐지기가 제공되지 않은 경우.
        """
        super().__init__()

        self.apply_to_input = apply_to_input
        self.apply_to_output = apply_to_output
        self.apply_to_tool_results = apply_to_tool_results

        self._resolved_rule: ResolvedRedactionRule = RedactionRule(
            pii_type=pii_type,
            strategy=strategy,
            detector=detector,
        ).resolve()
        self.pii_type = self._resolved_rule.pii_type
        self.strategy = self._resolved_rule.strategy
        self.detector = self._resolved_rule.detector

    @property
    def name(self) -> str:
        """미들웨어의 이름."""
        return f"{self.__class__.__name__}[{self.pii_type}]"

    def _process_content(self, content: str) -> tuple[str, list[PIIMatch]]:
        """제공된 콘텐츠에 구성된 교정 규칙을 적용합니다."""
        matches = self.detector(content)
        if not matches:
            return content, []
        sanitized = apply_strategy(content, matches, self.strategy)
        return sanitized, matches

    @hook_config(can_jump_to=["end"])
    def before_model(
        self,
        state: AgentState,
        runtime: Runtime,  # noqa: ARG002
    ) -> dict[str, Any] | None:
        """모델 호출 전에 사용자 메시지와 도구 결과에서 PII를 확인합니다.

        Args:
            state: 현재 에이전트 상태.
            runtime: langgraph 런타임.

        Returns:
            전략에 따라 PII가 처리된 업데이트된 상태, 또는 PII가 탐지되지 않으면 None.

        Raises:
            PIIDetectionError: PII가 탐지되고 전략이 "block"인 경우.
        """
        if not self.apply_to_input and not self.apply_to_tool_results:
            return None

        messages = state["messages"]
        if not messages:
            return None

        new_messages = list(messages)
        any_modified = False

        # 활성화된 경우 사용자 입력 확인
        if self.apply_to_input:
            # 마지막 사용자 메시지 가져오기
            last_user_msg = None
            last_user_idx = None
            for i in range(len(messages) - 1, -1, -1):
                if isinstance(messages[i], HumanMessage):
                    last_user_msg = messages[i]
                    last_user_idx = i
                    break

            if last_user_idx is not None and last_user_msg and last_user_msg.content:
                # 메시지 콘텐츠에서 PII 탐지
                content = str(last_user_msg.content)
                new_content, matches = self._process_content(content)

                if matches:
                    updated_message: AnyMessage = HumanMessage(
                        content=new_content,
                        id=last_user_msg.id,
                        name=last_user_msg.name,
                    )

                    new_messages[last_user_idx] = updated_message
                    any_modified = True

        # 활성화된 경우 도구 결과 확인
        if self.apply_to_tool_results:
            # 마지막 AIMessage를 찾고, 그 후의 모든 `ToolMessage` 객체 처리
            last_ai_idx = None
            for i in range(len(messages) - 1, -1, -1):
                if isinstance(messages[i], AIMessage):
                    last_ai_idx = i
                    break

            if last_ai_idx is not None:
                # 마지막 AI 메시지 이후의 모든 도구 메시지 가져오기
                for i in range(last_ai_idx + 1, len(messages)):
                    msg = messages[i]
                    if isinstance(msg, ToolMessage):
                        tool_msg = msg
                        if not tool_msg.content:
                            continue

                        content = str(tool_msg.content)
                        new_content, matches = self._process_content(content)

                        if not matches:
                            continue

                        # 업데이트된 도구 메시지 생성
                        updated_message = ToolMessage(
                            content=new_content,
                            id=tool_msg.id,
                            name=tool_msg.name,
                            tool_call_id=tool_msg.tool_call_id,
                        )

                        new_messages[i] = updated_message
                        any_modified = True

        if any_modified:
            return {"messages": new_messages}

        return None

    def after_model(
        self,
        state: AgentState,
        runtime: Runtime,  # noqa: ARG002
    ) -> dict[str, Any] | None:
        """모델 호출 후에 AI 메시지에서 PII를 확인합니다.

        Args:
            state: 현재 에이전트 상태.
            runtime: langgraph 런타임.

        Returns:
            전략에 따라 PII가 처리된 업데이트된 상태, 또는 PII가 탐지되지 않으면 None.

        Raises:
            PIIDetectionError: PII가 탐지되고 전략이 "block"인 경우.
        """
        if not self.apply_to_output:
            return None

        messages = state["messages"]
        if not messages:
            return None

        # 마지막 AI 메시지 가져오기
        last_ai_msg = None
        last_ai_idx = None
        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            if isinstance(msg, AIMessage):
                last_ai_msg = msg
                last_ai_idx = i
                break

        if last_ai_idx is None or not last_ai_msg or not last_ai_msg.content:
            return None

        # 메시지 콘텐츠에서 PII 탐지
        content = str(last_ai_msg.content)
        new_content, matches = self._process_content(content)

        if not matches:
            return None

        # 업데이트된 메시지 생성
        updated_message = AIMessage(
            content=new_content,
            id=last_ai_msg.id,
            name=last_ai_msg.name,
            tool_calls=last_ai_msg.tool_calls,
        )

        # 업데이트된 메시지 반환
        new_messages = list(messages)
        new_messages[last_ai_idx] = updated_message

        return {"messages": new_messages}


__all__ = [
    "PIIDetectionError",
    "PIIMiddleware",
    "detect_credit_card",
    "detect_email",
    "detect_ip",
    "detect_mac_address",
    "detect_url",
]
