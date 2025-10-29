"""`langchain-core`는 LangChain 생태계를 위한 기본 추상화를 정의합니다.

채팅 모델, LLM, 벡터 저장소, 리트리버 등의 핵심 컴포넌트를 위한 인터페이스가
여기에 정의되어 있습니다. 범용 호출 프로토콜(Runnables)과
컴포넌트를 결합하기 위한 문법(LangChain Expression Language)도 여기에 정의되어 있습니다.

**서드파티 통합은 여기에 정의되지 않습니다.** 의존성은 의도적으로
매우 가볍게 유지됩니다.
"""

from langchain_core._api import (
    surface_langchain_beta_warnings,
    surface_langchain_deprecation_warnings,
)
from langchain_core.version import VERSION

__version__ = VERSION

surface_langchain_deprecation_warnings()
surface_langchain_beta_warnings()
