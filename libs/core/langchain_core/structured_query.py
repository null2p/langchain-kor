"""구조화된 쿼리 언어의 내부 표현입니다."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Sequence


class Visitor(ABC):
    """방문자 패턴을 사용한 IR 변환 인터페이스를 정의합니다."""

    allowed_comparators: Sequence[Comparator] | None = None
    """방문자에 허용된 비교 연산자입니다."""
    allowed_operators: Sequence[Operator] | None = None
    """방문자에 허용된 논리 연산자입니다."""

    def _validate_func(self, func: Operator | Comparator) -> None:
        if (
            isinstance(func, Operator)
            and self.allowed_operators is not None
            and func not in self.allowed_operators
        ):
            msg = (
                f"Received disallowed operator {func}. Allowed "
                f"comparators are {self.allowed_operators}"
            )
            raise ValueError(msg)
        if (
            isinstance(func, Comparator)
            and self.allowed_comparators is not None
            and func not in self.allowed_comparators
        ):
            msg = (
                f"Received disallowed comparator {func}. Allowed "
                f"comparators are {self.allowed_comparators}"
            )
            raise ValueError(msg)

    @abstractmethod
    def visit_operation(self, operation: Operation) -> Any:
        """Operation을 변환합니다.

        Args:
            operation: 변환할 Operation입니다.
        """

    @abstractmethod
    def visit_comparison(self, comparison: Comparison) -> Any:
        """Comparison을 변환합니다.

        Args:
            comparison: 변환할 Comparison입니다.
        """

    @abstractmethod
    def visit_structured_query(self, structured_query: StructuredQuery) -> Any:
        """StructuredQuery를 변환합니다.

        Args:
            structured_query: 변환할 StructuredQuery입니다.
        """


def _to_snake_case(name: str) -> str:
    """이름을 snake_case로 변환합니다."""
    snake_case = ""
    for i, char in enumerate(name):
        if char.isupper() and i != 0:
            snake_case += "_" + char.lower()
        else:
            snake_case += char.lower()
    return snake_case


class Expr(BaseModel):
    """모든 표현식의 기본 클래스입니다."""

    def accept(self, visitor: Visitor) -> Any:
        """방문자를 수락합니다.

        Args:
            visitor: 수락할 방문자입니다.

        Returns:
            방문 결과입니다.
        """
        return getattr(visitor, f"visit_{_to_snake_case(self.__class__.__name__)}")(
            self
        )


class Operator(str, Enum):
    """연산자의 열거형입니다."""

    AND = "and"
    OR = "or"
    NOT = "not"


class Comparator(str, Enum):
    """비교 연산자의 열거형입니다."""

    EQ = "eq"
    NE = "ne"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    CONTAIN = "contain"
    LIKE = "like"
    IN = "in"
    NIN = "nin"


class FilterDirective(Expr, ABC):
    """필터링 표현식입니다."""


class Comparison(FilterDirective):
    """값에 대한 비교입니다."""

    comparator: Comparator
    """사용할 비교 연산자입니다."""
    attribute: str
    """비교할 속성입니다."""
    value: Any
    """비교할 값입니다."""

    def __init__(
        self, comparator: Comparator, attribute: str, value: Any, **kwargs: Any
    ) -> None:
        """Comparison을 생성합니다.

        Args:
            comparator: 사용할 비교 연산자입니다.
            attribute: 비교할 속성입니다.
            value: 비교할 값입니다.
        """
        # super exists from BaseModel
        super().__init__(
            comparator=comparator, attribute=attribute, value=value, **kwargs
        )


class Operation(FilterDirective):
    """다른 지시문에 대한 논리 연산입니다."""

    operator: Operator
    """사용할 연산자입니다."""
    arguments: list[FilterDirective]
    """연산자의 인수입니다."""

    def __init__(
        self, operator: Operator, arguments: list[FilterDirective], **kwargs: Any
    ) -> None:
        """Operation을 생성합니다.

        Args:
            operator: 사용할 연산자입니다.
            arguments: 연산자의 인수입니다.
        """
        # super exists from BaseModel
        super().__init__(operator=operator, arguments=arguments, **kwargs)


class StructuredQuery(Expr):
    """구조화된 쿼리입니다."""

    query: str
    """쿼리 문자열입니다."""
    filter: FilterDirective | None
    """필터링 표현식입니다."""
    limit: int | None
    """결과 수의 제한입니다."""

    def __init__(
        self,
        query: str,
        filter: FilterDirective | None,  # noqa: A002
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        """StructuredQuery를 생성합니다.

        Args:
            query: 쿼리 문자열입니다.
            filter: 필터링 표현식입니다.
            limit: 결과 수의 제한입니다.
        """
        # super exists from BaseModel
        super().__init__(query=query, filter=filter, limit=limit, **kwargs)
