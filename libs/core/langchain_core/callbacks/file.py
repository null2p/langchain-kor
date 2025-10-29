"""파일에 기록하는 콜백 핸들러입니다."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

from typing_extensions import Self, override

from langchain_core._api import warn_deprecated
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.utils.input import print_text

if TYPE_CHECKING:
    from langchain_core.agents import AgentAction, AgentFinish


_GLOBAL_DEPRECATION_WARNED = False


class FileCallbackHandler(BaseCallbackHandler):
    """파일에 기록하는 콜백 핸들러입니다.

    이 핸들러는 하위 호환성을 위해 컨텍스트 관리자 사용(권장)과
    직접 인스턴스화(더 이상 사용되지 않음)를 모두 지원합니다.

    Examples:
        컨텍스트 관리자로 사용(권장):

        ```python
        with FileCallbackHandler("output.txt") as handler:
            # chain/agent와 함께 핸들러 사용
            chain.invoke(inputs, config={"callbacks": [handler]})
        ```

        직접 인스턴스화(더 이상 사용되지 않음):

        ```python
        handler = FileCallbackHandler("output.txt")
        # 핸들러가 가비지 수집될 때까지 파일이 열린 상태로 유지됨
        try:
            chain.invoke(inputs, config={"callbacks": [handler]})
        finally:
            handler.close()  # 명시적 정리 권장
        ```

    Args:
        filename: 쓸 파일 경로입니다.
        mode: 파일 열기 모드입니다.
        color: 텍스트 출력의 기본 색상입니다.

    !!! note
        컨텍스트 관리자로 사용하지 않으면 첫 사용 시 더 이상 사용되지 않음 경고가 발행됩니다.
        파일은 `__init__`에서 즉시 열리고 `__del__`에서 또는 `close()`가 명시적으로
        호출될 때 닫힙니다.

    """

    def __init__(
        self, filename: str, mode: str = "a", color: str | None = None
    ) -> None:
        """파일 콜백 핸들러를 초기화합니다.

        Args:
            filename: 출력 파일의 경로입니다.
            mode: 파일 열기 모드(예: `'w'`, `'a'`, `'x'`)입니다.
            color: 출력의 기본 텍스트 색상입니다.

        """
        self.filename = filename
        self.mode = mode
        self.color = color
        self._file_opened_in_context = False
        self.file: TextIO = cast(
            "TextIO",
            # Open the file in the specified mode with UTF-8 encoding.
            Path(self.filename).open(self.mode, encoding="utf-8"),  # noqa: SIM115
        )

    def __enter__(self) -> Self:
        """컨텍스트 관리자에 진입합니다.

        Returns:
            FileCallbackHandler 인스턴스입니다.

        !!! note
            파일은 이미 `__init__`에서 열려 있으므로, 핸들러가 컨텍스트 관리자로
            사용되고 있음을 표시하기만 합니다.

        """
        self._file_opened_in_context = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """컨텍스트 관리자를 종료하고 파일을 닫습니다.

        Args:
            exc_type: 예외가 발생한 경우 예외 유형입니다.
            exc_val: 예외가 발생한 경우 예외 값입니다.
            exc_tb: 예외가 발생한 경우 예외 traceback입니다.

        """
        self.close()

    def __del__(self) -> None:
        """완료 시 정리하는 소멸자입니다."""
        self.close()

    def close(self) -> None:
        """파일이 열려 있으면 닫습니다.

        이 메서드는 여러 번 호출해도 안전하며 현재 열려 있는 경우에만
        파일을 닫습니다.

        """
        if hasattr(self, "file") and self.file and not self.file.closed:
            self.file.close()

    def _write(
        self,
        text: str,
        color: str | None = None,
        end: str = "",
    ) -> None:
        """필요한 경우 더 이상 사용되지 않음 경고와 함께 파일에 텍스트를 씁니다.

        Args:
            text: 파일에 쓸 텍스트입니다.
            color: 텍스트의 선택적 색상입니다.
            end: 텍스트 뒤에 추가되는 문자열입니다.
            file: 쓸 선택적 파일입니다.

        Raises:
            RuntimeError: 파일이 닫혀 있거나 사용할 수 없는 경우 발생합니다.

        """
        global _GLOBAL_DEPRECATION_WARNED  # noqa: PLW0603
        if not self._file_opened_in_context and not _GLOBAL_DEPRECATION_WARNED:
            warn_deprecated(
                since="0.3.67",
                pending=True,
                message=(
                    "Using FileCallbackHandler without a context manager is "
                    "deprecated. Use 'with FileCallbackHandler(...) as "
                    "handler:' instead."
                ),
            )
            _GLOBAL_DEPRECATION_WARNED = True

        if not hasattr(self, "file") or self.file is None or self.file.closed:
            msg = "File is not open. Use FileCallbackHandler as a context manager."
            raise RuntimeError(msg)

        print_text(text, file=self.file, color=color, end=end)

    @override
    def on_chain_start(
        self, serialized: dict[str, Any], inputs: dict[str, Any], **kwargs: Any
    ) -> None:
        """chain에 진입하고 있음을 출력합니다.

        Args:
            serialized: 직렬화된 chain 정보입니다.
            inputs: chain에 대한 입력입니다.
            **kwargs: `'name'`을 포함할 수 있는 추가 키워드 인수입니다.

        """
        name = (
            kwargs.get("name")
            or serialized.get("name", serialized.get("id", ["<unknown>"])[-1])
            or "<unknown>"
        )
        self._write(f"\n\n> Entering new {name} chain...", end="\n")

    @override
    def on_chain_end(self, outputs: dict[str, Any], **kwargs: Any) -> None:
        """chain을 완료했음을 출력합니다.

        Args:
            outputs: chain의 출력입니다.
            **kwargs: 추가 키워드 인수입니다.

        """
        self._write("\n> Finished chain.", end="\n")

    @override
    def on_agent_action(
        self, action: AgentAction, color: str | None = None, **kwargs: Any
    ) -> Any:
        """액션 로그를 작성하여 에이전트 액션을 처리합니다.

        Args:
            action: 쓸 로그를 포함하는 에이전트 액션입니다.
            color: 이 특정 출력의 색상 재정의입니다. `None`이면 `self.color`를 사용합니다.
            **kwargs: 추가 키워드 인수입니다.

        """
        self._write(action.log, color=color or self.color)

    @override
    def on_tool_end(
        self,
        output: str,
        color: str | None = None,
        observation_prefix: str | None = None,
        llm_prefix: str | None = None,
        **kwargs: Any,
    ) -> None:
        """선택적 접두사와 함께 출력을 작성하여 도구 종료를 처리합니다.

        Args:
            output: 쓸 도구 출력입니다.
            color: 이 특정 출력의 색상 재정의입니다. `None`이면 `self.color`를 사용합니다.
            observation_prefix: 출력 전에 쓸 선택적 접두사입니다.
            llm_prefix: 출력 후에 쓸 선택적 접두사입니다.
            **kwargs: 추가 키워드 인수입니다.

        """
        if observation_prefix is not None:
            self._write(f"\n{observation_prefix}")
        self._write(output)
        if llm_prefix is not None:
            self._write(f"\n{llm_prefix}")

    @override
    def on_text(
        self, text: str, color: str | None = None, end: str = "", **kwargs: Any
    ) -> None:
        """텍스트 출력을 처리합니다.

        Args:
            text: 쓸 텍스트입니다.
            color: 이 특정 출력의 색상 재정의입니다. `None`이면 `self.color`를 사용합니다.
            end: 텍스트 뒤에 추가되는 문자열입니다.
            **kwargs: 추가 키워드 인수입니다.

        """
        self._write(text, color=color or self.color, end=end)

    @override
    def on_agent_finish(
        self, finish: AgentFinish, color: str | None = None, **kwargs: Any
    ) -> None:
        """완료 로그를 작성하여 에이전트 완료를 처리합니다.

        Args:
            finish: 쓸 로그를 포함하는 에이전트 완료 객체입니다.
            color: 이 특정 출력의 색상 재정의입니다. `None`이면 `self.color`를 사용합니다.
            **kwargs: 추가 키워드 인수입니다.

        """
        self._write(finish.log, color=color or self.color, end="\n")
