"""문자열 포맷팅 유틸리티."""

from collections.abc import Mapping, Sequence
from string import Formatter
from typing import Any


class StrictFormatter(Formatter):
    """추가 키를 확인하는 포매터."""

    def vformat(
        self, format_string: str, args: Sequence, kwargs: Mapping[str, Any]
    ) -> str:
        """인자가 제공되지 않았는지 확인합니다.

        Args:
            format_string: 포맷 문자열.
            args: 인자.
            kwargs: 키워드 인자.

        Returns:
            포맷팅된 문자열.

        Raises:
            ValueError: 인자가 제공된 경우.
        """
        if len(args) > 0:
            msg = (
                "No arguments should be provided, "
                "everything should be passed as keyword arguments."
            )
            raise ValueError(msg)
        return super().vformat(format_string, args, kwargs)

    def validate_input_variables(
        self, format_string: str, input_variables: list[str]
    ) -> None:
        """모든 입력 변수가 포맷 문자열에 사용되었는지 확인합니다.

        Args:
            format_string: 포맷 문자열.
            input_variables: 입력 변수.

        Raises:
            ValueError: 입력 변수 중 포맷 문자열에 사용되지 않은 것이 있는 경우.
        """
        dummy_inputs = dict.fromkeys(input_variables, "foo")
        super().format(format_string, **dummy_inputs)


formatter = StrictFormatter()
