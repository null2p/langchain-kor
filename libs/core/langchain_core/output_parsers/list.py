"""리스트 출력을 위한 파서."""

from __future__ import annotations

import csv
import re
from abc import abstractmethod
from collections import deque
from io import StringIO
from typing import TYPE_CHECKING, TypeVar

from typing_extensions import override

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers.transform import BaseTransformOutputParser

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

T = TypeVar("T")


def droplastn(
    iter: Iterator[T],  # noqa: A002
    n: int,
) -> Iterator[T]:
    """이터레이터의 마지막 n개 요소를 제거합니다.

    Args:
        iter: 요소를 제거할 이터레이터입니다.
        n: 제거할 요소의 개수입니다.

    Yields:
        마지막 n개 요소를 제외한 이터레이터의 요소들입니다.
    """
    buffer: deque[T] = deque()
    for item in iter:
        buffer.append(item)
        if len(buffer) > n:
            yield buffer.popleft()


class ListOutputParser(BaseTransformOutputParser[list[str]]):
    """LLM 호출의 출력을 리스트로 파싱합니다."""

    @property
    def _type(self) -> str:
        return "list"

    @abstractmethod
    def parse(self, text: str) -> list[str]:
        """LLM 호출의 출력을 파싱합니다.

        Args:
            text: LLM 호출의 출력입니다.

        Returns:
            문자열 리스트입니다.
        """

    def parse_iter(self, text: str) -> Iterator[re.Match]:
        """LLM 호출의 출력을 파싱합니다.

        Args:
            text: LLM 호출의 출력입니다.

        Yields:
            출력의 각 부분에 대한 매치 객체입니다.
        """
        raise NotImplementedError

    @override
    def _transform(self, input: Iterator[str | BaseMessage]) -> Iterator[list[str]]:
        buffer = ""
        for chunk in input:
            if isinstance(chunk, BaseMessage):
                # extract text
                chunk_content = chunk.content
                if not isinstance(chunk_content, str):
                    continue
                buffer += chunk_content
            else:
                # add current chunk to buffer
                buffer += chunk
            # parse buffer into a list of parts
            try:
                done_idx = 0
                # yield only complete parts
                for m in droplastn(self.parse_iter(buffer), 1):
                    done_idx = m.end()
                    yield [m.group(1)]
                buffer = buffer[done_idx:]
            except NotImplementedError:
                parts = self.parse(buffer)
                # yield only complete parts
                if len(parts) > 1:
                    for part in parts[:-1]:
                        yield [part]
                    buffer = parts[-1]
        # yield the last part
        for part in self.parse(buffer):
            yield [part]

    @override
    async def _atransform(
        self, input: AsyncIterator[str | BaseMessage]
    ) -> AsyncIterator[list[str]]:
        buffer = ""
        async for chunk in input:
            if isinstance(chunk, BaseMessage):
                # extract text
                chunk_content = chunk.content
                if not isinstance(chunk_content, str):
                    continue
                buffer += chunk_content
            else:
                # add current chunk to buffer
                buffer += chunk
            # parse buffer into a list of parts
            try:
                done_idx = 0
                # yield only complete parts
                for m in droplastn(self.parse_iter(buffer), 1):
                    done_idx = m.end()
                    yield [m.group(1)]
                buffer = buffer[done_idx:]
            except NotImplementedError:
                parts = self.parse(buffer)
                # yield only complete parts
                if len(parts) > 1:
                    for part in parts[:-1]:
                        yield [part]
                    buffer = parts[-1]
        # yield the last part
        for part in self.parse(buffer):
            yield [part]


class CommaSeparatedListOutputParser(ListOutputParser):
    """LLM 호출의 출력을 쉼표로 구분된 리스트로 파싱합니다."""

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스가 직렬화 가능한지 여부를 반환합니다."""
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            `["langchain", "output_parsers", "list"]`
        """
        return ["langchain", "output_parsers", "list"]

    @override
    def get_format_instructions(self) -> str:
        """쉼표로 구분된 리스트 출력에 대한 형식 지침을 반환합니다."""
        return (
            "Your response should be a list of comma separated values, "
            "eg: `foo, bar, baz` or `foo,bar,baz`"
        )

    @override
    def parse(self, text: str) -> list[str]:
        """LLM 호출의 출력을 파싱합니다.

        Args:
            text: LLM 호출의 출력입니다.

        Returns:
            문자열 리스트입니다.
        """
        try:
            reader = csv.reader(
                StringIO(text), quotechar='"', delimiter=",", skipinitialspace=True
            )
            return [item for sublist in reader for item in sublist]
        except csv.Error:
            # keep old logic for backup
            return [part.strip() for part in text.split(",")]

    @property
    def _type(self) -> str:
        return "comma-separated-list"


class NumberedListOutputParser(ListOutputParser):
    """번호가 매겨진 리스트를 파싱합니다."""

    pattern: str = r"\d+\.\s([^\n]+)"
    """번호가 매겨진 리스트 항목을 매칭하는 패턴입니다."""

    @override
    def get_format_instructions(self) -> str:
        return (
            "Your response should be a numbered list with each item on a new line. "
            "For example: \n\n1. foo\n\n2. bar\n\n3. baz"
        )

    def parse(self, text: str) -> list[str]:
        """LLM 호출의 출력을 파싱합니다.

        Args:
            text: LLM 호출의 출력입니다.

        Returns:
            문자열 리스트입니다.
        """
        return re.findall(self.pattern, text)

    @override
    def parse_iter(self, text: str) -> Iterator[re.Match]:
        return re.finditer(self.pattern, text)

    @property
    def _type(self) -> str:
        return "numbered-list"


class MarkdownListOutputParser(ListOutputParser):
    """Markdown 리스트를 파싱합니다."""

    pattern: str = r"^\s*[-*]\s([^\n]+)$"
    """Markdown 리스트 항목을 매칭하는 패턴입니다."""

    @override
    def get_format_instructions(self) -> str:
        """Markdown 리스트 출력에 대한 형식 지침을 반환합니다."""
        return "Your response should be a markdown list, eg: `- foo\n- bar\n- baz`"

    def parse(self, text: str) -> list[str]:
        """LLM 호출의 출력을 파싱합니다.

        Args:
            text: LLM 호출의 출력입니다.

        Returns:
            문자열 리스트입니다.
        """
        return re.findall(self.pattern, text, re.MULTILINE)

    @override
    def parse_iter(self, text: str) -> Iterator[re.Match]:
        return re.finditer(self.pattern, text, re.MULTILINE)

    @property
    def _type(self) -> str:
        return "markdown-list"
