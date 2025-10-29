"""출력 클래스입니다.

언어 모델 호출의 출력과 채팅의 출력을 표현하는 데 사용됩니다.

정보의 최상위 컨테이너는 `LLMResult` 객체입니다. `LLMResult`는 채팅 모델과 LLM 모두에서
사용됩니다. 이 객체는 언어 모델의 출력과 모델 제공자가 반환하려는 모든 추가 정보를
포함합니다.

표준 실행 가능한 메서드(예: invoke, batch 등)를 통해 모델을 호출할 때:

- 채팅 모델은 `AIMessage` 객체를 반환합니다.
- LLM은 일반 텍스트 문자열을 반환합니다.

또한, 사용자는 콜백을 통해 LLM 또는 채팅 모델의 원시 출력에 접근할 수 있습니다.
`on_chat_model_end`와 `on_llm_end` 콜백은 생성된 출력과 모델 제공자가 반환한
모든 추가 정보를 포함하는 LLMResult 객체를 반환합니다.

일반적으로 정보가 이미 AIMessage 객체에서 사용 가능한 경우, `LLMResult` 객체보다는
AIMessage 객체에서 접근하는 것이 권장됩니다.
"""

from typing import TYPE_CHECKING

from langchain_core._import_utils import import_attr

if TYPE_CHECKING:
    from langchain_core.outputs.chat_generation import (
        ChatGeneration,
        ChatGenerationChunk,
    )
    from langchain_core.outputs.chat_result import ChatResult
    from langchain_core.outputs.generation import Generation, GenerationChunk
    from langchain_core.outputs.llm_result import LLMResult
    from langchain_core.outputs.run_info import RunInfo

__all__ = (
    "ChatGeneration",
    "ChatGenerationChunk",
    "ChatResult",
    "Generation",
    "GenerationChunk",
    "LLMResult",
    "RunInfo",
)

_dynamic_imports = {
    "ChatGeneration": "chat_generation",
    "ChatGenerationChunk": "chat_generation",
    "ChatResult": "chat_result",
    "Generation": "generation",
    "GenerationChunk": "generation",
    "LLMResult": "llm_result",
    "RunInfo": "run_info",
}


def __getattr__(attr_name: str) -> object:
    module_name = _dynamic_imports.get(attr_name)
    result = import_attr(attr_name, module_name, __spec__.parent)
    globals()[attr_name] = result
    return result


def __dir__() -> list[str]:
    return list(__all__)
