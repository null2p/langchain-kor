"""XML 형식을 위한 출력 파서."""

import contextlib
import re
import xml
import xml.etree.ElementTree as ET
from collections.abc import AsyncIterator, Iterator
from typing import Any, Literal
from xml.etree.ElementTree import TreeBuilder

from typing_extensions import override

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers.transform import BaseTransformOutputParser
from langchain_core.runnables.utils import AddableDict

try:
    from defusedxml import ElementTree  # type: ignore[import-untyped]
    from defusedxml.ElementTree import XMLParser  # type: ignore[import-untyped]

    _HAS_DEFUSEDXML = True
except ImportError:
    _HAS_DEFUSEDXML = False

XML_FORMAT_INSTRUCTIONS = """The output should be formatted as a XML file.
1. Output should conform to the tags below.
2. If tags are not given, make them on your own.
3. Remember to always open and close all the tags.

As an example, for the tags ["foo", "bar", "baz"]:
1. String "<foo>\n   <bar>\n      <baz></baz>\n   </bar>\n</foo>" is a well-formatted instance of the schema.
2. String "<foo>\n   <bar>\n   </foo>" is a badly-formatted instance.
3. String "<foo>\n   <tag>\n   </tag>\n</foo>" is a badly-formatted instance.

Here are the output tags:
```
{tags}
```"""  # noqa: E501


class _StreamingParser:
    """XML을 위한 스트리밍 파서입니다.

    이 구현은 XMLOutputParser의 transform과 atransform 사이의
    구현 차이를 방지하기 위해 클래스로 분리되었습니다.
    """

    def __init__(self, parser: Literal["defusedxml", "xml"]) -> None:
        """스트리밍 파서를 초기화합니다.

        Args:
            parser: XML 파싱에 사용할 파서입니다. 'defusedxml' 또는 'xml'이 될 수 있습니다.
              자세한 내용은 XMLOutputParser의 문서를 참조하세요.

        Raises:
            ImportError: defusedxml이 설치되지 않았는데 defusedxml
                파서가 요청된 경우 발생합니다.
        """
        if parser == "defusedxml":
            if not _HAS_DEFUSEDXML:
                msg = (
                    "defusedxml is not installed. "
                    "Please install it to use the defusedxml parser."
                    "You can install it with `pip install defusedxml` "
                )
                raise ImportError(msg)
            parser_ = XMLParser(target=TreeBuilder())
        else:
            parser_ = None
        self.pull_parser = ET.XMLPullParser(["start", "end"], _parser=parser_)
        self.xml_start_re = re.compile(r"<[a-zA-Z:_]")
        self.current_path: list[str] = []
        self.current_path_has_children = False
        self.buffer = ""
        self.xml_started = False

    def parse(self, chunk: str | BaseMessage) -> Iterator[AddableDict]:
        """텍스트 청크를 파싱합니다.

        Args:
            chunk: 파싱할 텍스트 청크입니다. 문자열 또는 BaseMessage가 될 수 있습니다.

        Yields:
            파싱된 XML 요소를 나타내는 딕셔너리입니다.

        Raises:
            xml.etree.ElementTree.ParseError: XML이 올바른 형식이 아닌 경우 발생합니다.
        """
        if isinstance(chunk, BaseMessage):
            # extract text
            chunk_content = chunk.content
            if not isinstance(chunk_content, str):
                # ignore non-string messages (e.g., function calls)
                return
            chunk = chunk_content
        # add chunk to buffer of unprocessed text
        self.buffer += chunk
        # if xml string hasn't started yet, continue to next chunk
        if not self.xml_started:
            if match := self.xml_start_re.search(self.buffer):
                # if xml string has started, remove all text before it
                self.buffer = self.buffer[match.start() :]
                self.xml_started = True
            else:
                return
        # feed buffer to parser
        self.pull_parser.feed(self.buffer)
        self.buffer = ""
        # yield all events
        try:
            events = self.pull_parser.read_events()
            for event, elem in events:  # type: ignore[misc]
                if event == "start":
                    # update current path
                    self.current_path.append(elem.tag)  # type: ignore[union-attr]
                    self.current_path_has_children = False
                elif event == "end":
                    # remove last element from current path
                    #
                    self.current_path.pop()
                    # yield element
                    if not self.current_path_has_children:
                        yield nested_element(self.current_path, elem)  # type: ignore[arg-type]
                    # prevent yielding of parent element
                    if self.current_path:
                        self.current_path_has_children = True
                    else:
                        self.xml_started = False
        except xml.etree.ElementTree.ParseError:
            # This might be junk at the end of the XML input.
            # Let's check whether the current path is empty.
            if not self.current_path:
                # If it is empty, we can ignore this error.
                return
            else:
                raise

    def close(self) -> None:
        """파서를 닫습니다.

        모든 청크가 파싱된 후에 호출되어야 합니다.
        """
        # Ignore ParseError. This will ignore any incomplete XML at the end of the input
        with contextlib.suppress(xml.etree.ElementTree.ParseError):
            self.pull_parser.close()


class XMLOutputParser(BaseTransformOutputParser):
    """xml 형식을 사용하여 출력을 파싱합니다."""

    tags: list[str] | None = None
    """LLM이 XML 출력에서 기대할 태그들입니다.

    LLM 구현에 따라 완벽하지 않을 수 있습니다.

    예를 들어, tags=["foo", "bar", "baz"]인 경우:

    1. 올바른 형식의 XML 인스턴스:
       "<foo>\n   <bar>\n      <baz></baz>\n   </bar>\n</foo>"

    2. 잘못된 형식의 XML 인스턴스 ('bar'의 닫는 태그 누락):
       "<foo>\n   <bar>\n   </foo>"

    3. 잘못된 형식의 XML 인스턴스 (예상치 못한 'tag' 요소):
       "<foo>\n   <tag>\n   </tag>\n</foo>"
    """
    encoding_matcher: re.Pattern = re.compile(
        r"<([^>]*encoding[^>]*)>\n(.*)", re.MULTILINE | re.DOTALL
    )
    parser: Literal["defusedxml", "xml"] = "defusedxml"
    """XML 파싱에 사용할 파서입니다. 'defusedxml' 또는 'xml'이 될 수 있습니다.

    * 'defusedxml'은 기본 파서이며 Python 표준 라이브러리 xml의 일부 배포판에
       존재하는 XML 취약점을 방지하는 데 사용됩니다.
       `defusedxml`은 보안 기본값으로 파서를 설정하는
       표준 라이브러리 파서의 래퍼입니다.
    * 'xml'은 표준 라이브러리 파서입니다.

    표준 라이브러리의 배포판이 XML 취약점에 취약하지 않다고 확신하는 경우에만
    `xml`을 사용하세요.

    자세한 내용은 다음 리소스를 참조하세요:

    * https://docs.python.org/3/library/xml.html#xml-vulnerabilities
    * https://github.com/tiran/defusedxml

    표준 라이브러리는 XML 파싱에 libexpat을 사용합니다:
    https://github.com/libexpat/libexpat
    """

    def get_format_instructions(self) -> str:
        """XML 출력에 대한 형식 지침을 반환합니다."""
        return XML_FORMAT_INSTRUCTIONS.format(tags=self.tags)

    def parse(self, text: str) -> dict[str, str | list[Any]]:
        """LLM 호출의 출력을 파싱합니다.

        Args:
            text: LLM 호출의 출력입니다.

        Returns:
            파싱된 XML을 나타내는 딕셔너리입니다.

        Raises:
            OutputParserException: XML이 올바른 형식이 아닌 경우 발생합니다.
            ImportError: defusedxml이 설치되지 않았는데 defusedxml
                파서가 요청된 경우 발생합니다.
        """
        # Try to find XML string within triple backticks
        # Imports are temporarily placed here to avoid issue with caching on CI
        # likely if you're reading this you can move them to the top of the file
        if self.parser == "defusedxml":
            if not _HAS_DEFUSEDXML:
                msg = (
                    "defusedxml is not installed. "
                    "Please install it to use the defusedxml parser."
                    "You can install it with `pip install defusedxml`"
                    "See https://github.com/tiran/defusedxml for more details"
                )
                raise ImportError(msg)
            et = ElementTree  # Use the defusedxml parser
        else:
            et = ET  # Use the standard library parser

        match = re.search(r"```(xml)?(.*)```", text, re.DOTALL)
        if match is not None:
            # If match found, use the content within the backticks
            text = match.group(2)
        encoding_match = self.encoding_matcher.search(text)
        if encoding_match:
            text = encoding_match.group(2)

        text = text.strip()
        try:
            root = et.fromstring(text)
            return self._root_to_dict(root)
        except et.ParseError as e:
            msg = f"Failed to parse XML format from completion {text}. Got: {e}"
            raise OutputParserException(msg, llm_output=text) from e

    @override
    def _transform(self, input: Iterator[str | BaseMessage]) -> Iterator[AddableDict]:
        streaming_parser = _StreamingParser(self.parser)
        for chunk in input:
            yield from streaming_parser.parse(chunk)
        streaming_parser.close()

    @override
    async def _atransform(
        self, input: AsyncIterator[str | BaseMessage]
    ) -> AsyncIterator[AddableDict]:
        streaming_parser = _StreamingParser(self.parser)
        async for chunk in input:
            for output in streaming_parser.parse(chunk):
                yield output
        streaming_parser.close()

    def _root_to_dict(self, root: ET.Element) -> dict[str, str | list[Any]]:
        """xml 트리를 파이썬 딕셔너리로 변환합니다."""
        if root.text and bool(re.search(r"\S", root.text)):
            # If root text contains any non-whitespace character it
            # returns {root.tag: root.text}
            return {root.tag: root.text}
        result: dict = {root.tag: []}
        for child in root:
            if len(child) == 0:
                result[root.tag].append({child.tag: child.text})
            else:
                result[root.tag].append(self._root_to_dict(child))
        return result

    @property
    def _type(self) -> str:
        return "xml"


def nested_element(path: list[str], elem: ET.Element) -> Any:
    """경로에서 중첩된 요소를 가져옵니다.

    Args:
        path: 요소에 대한 경로입니다.
        elem: 추출할 요소입니다.

    Returns:
        중첩된 요소입니다.
    """
    if len(path) == 0:
        return AddableDict({elem.tag: elem.text})
    return AddableDict({path[0]: [nested_element(path[1:], elem)]})
