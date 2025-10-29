"""HTML 텍스트 분할기."""

from __future__ import annotations

import copy
import pathlib
import re
from collections.abc import Iterator
from io import StringIO
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Literal,
    TypedDict,
    cast,
)

import requests
from langchain_core._api import beta
from langchain_core.documents import BaseDocumentTransformer, Document
from typing_extensions import override

from langchain_text_splitters.character import RecursiveCharacterTextSplitter

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from bs4.element import ResultSet

try:
    import nltk

    _HAS_NLTK = True
except ImportError:
    _HAS_NLTK = False

try:
    from bs4 import BeautifulSoup, Tag
    from bs4.element import NavigableString, PageElement

    _HAS_BS4 = True
except ImportError:
    _HAS_BS4 = False

try:
    from lxml import etree

    _HAS_LXML = True
except ImportError:
    _HAS_LXML = False


class ElementType(TypedDict):
    """타입이 지정된 딕셔너리로서의 요소 타입."""

    url: str
    xpath: str
    content: str
    metadata: dict[str, str]


# Unfortunately, BeautifulSoup doesn't define overloads for Tag.find_all.
# So doing the type resolution ourselves.


def _find_all_strings(
    tag: Tag,
    *,
    recursive: bool = True,
) -> ResultSet[NavigableString]:
    return tag.find_all(string=True, recursive=recursive)


def _find_all_tags(
    tag: Tag,
    *,
    name: bool | str | list[str] | None = None,
    recursive: bool = True,
) -> ResultSet[Tag]:
    return tag.find_all(name, recursive=recursive)


class HTMLHeaderTextSplitter:
    """지정된 헤더를 기반으로 HTML 콘텐츠를 구조화된 Document로 분할합니다.

    지정된 헤더 태그를 감지하여 HTML 콘텐츠를 분할하고
    원본 콘텐츠의 의미론적 구조를 반영하는 계층적 `Document` 객체를 생성합니다.
    식별된 각 섹션에 대해 분할기는 추출된 텍스트를
    발견된 헤더에 해당하는 메타데이터와 연결합니다.

    지정된 헤더가 없는 경우 전체 콘텐츠가 단일 `Document`로 반환됩니다.
    이를 통해 HTML 입력을 유연하게 처리하여
    정보가 의미론적 헤더에 따라 구성되도록 합니다.

    분할기는 각 HTML 요소를 별도의 `Document`로 반환하거나
    의미론적으로 의미 있는 청크로 집계하는 옵션을 제공합니다. 또한
    여러 수준의 중첩된 헤더를 우아하게 처리하여
    콘텐츠의 풍부하고 계층적인 표현을 생성합니다.

    Example:
        ```python
        from langchain_text_splitters.html_header_text_splitter import (
            HTMLHeaderTextSplitter,
        )

        # Define headers for splitting on h1 and h2 tags.
        headers_to_split_on = [("h1", "Main Topic"), ("h2", "Sub Topic")]

        splitter = HTMLHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            return_each_element=False
        )

        html_content = \"\"\"
        <html>
            <body>
                <h1>Introduction</h1>
                <p>Welcome to the introduction section.</p>
                <h2>Background</h2>
                <p>Some background details here.</p>
                <h1>Conclusion</h1>
                <p>Final thoughts.</p>
            </body>
        </html>
        \"\"\"

        documents = splitter.split_text(html_content)

        # 'documents' now contains Document objects reflecting the hierarchy:
        # - Document with metadata={"Main Topic": "Introduction"} and
        #   content="Introduction"
        # - Document with metadata={"Main Topic": "Introduction"} and
        #   content="Welcome to the introduction section."
        # - Document with metadata={"Main Topic": "Introduction",
        #   "Sub Topic": "Background"} and content="Background"
        # - Document with metadata={"Main Topic": "Introduction",
        #   "Sub Topic": "Background"} and content="Some background details here."
        # - Document with metadata={"Main Topic": "Conclusion"} and
        #   content="Conclusion"
        # - Document with metadata={"Main Topic": "Conclusion"} and
        #   content="Final thoughts."
        ```
    """

    def __init__(
        self,
        headers_to_split_on: list[tuple[str, str]],
        return_each_element: bool = False,  # noqa: FBT001,FBT002
    ) -> None:
        """분할할 헤더로 초기화합니다.

        Args:
            headers_to_split_on: 분할 경계를 정의하는 헤더를 나타내는
                `(header_tag, header_name)` 쌍의 목록. 예를 들어,
                `[("h1", "Header 1"), ("h2", "Header 2")]`는
                `h1` 및 `h2` 태그로 콘텐츠를 분할하고
                텍스트 내용을 `Document` 메타데이터에 할당합니다.
            return_each_element: `True`인 경우 발견된 모든 HTML 요소
                (헤더, 단락 등 포함)가 별도의 `Document`로 반환됩니다.
                `False`인 경우 동일한 헤더 계층 구조 아래의 콘텐츠가
                더 적은 수의 `Document` 객체로 집계됩니다.
        """
        # Sort headers by their numeric level so that h1 < h2 < h3...
        self.headers_to_split_on = sorted(
            headers_to_split_on, key=lambda x: int(x[0][1:])
        )
        self.header_mapping = dict(self.headers_to_split_on)
        self.header_tags = [tag for tag, _ in self.headers_to_split_on]
        self.return_each_element = return_each_element

    def split_text(self, text: str) -> list[Document]:
        """주어진 텍스트를 `Document` 객체 목록으로 분할합니다.

        Args:
            text: 분할할 HTML 텍스트.

        Returns:
            분할된 Document 객체 목록. 각 `Document`에는
                추출된 텍스트를 담고 있는 `page_content`와 헤더 계층 구조를
                해당 제목에 매핑하는 `metadata`가 포함됩니다.
        """
        return self.split_text_from_file(StringIO(text))

    def split_text_from_url(
        self, url: str, timeout: int = 10, **kwargs: Any
    ) -> list[Document]:
        """URL에서 텍스트 콘텐츠를 가져와 문서로 분할합니다.

        Args:
            url: 콘텐츠를 가져올 URL.
            timeout: 요청에 대한 타임아웃.
            **kwargs: 요청에 대한 추가 키워드 인수.

        Returns:
            분할된 Document 객체 목록. 각 `Document`에는
                추출된 텍스트를 담고 있는 `page_content`와 헤더 계층 구조를
                해당 제목에 매핑하는 `metadata`가 포함됩니다.

        Raises:
            `requests.RequestException`: HTTP 요청이 실패하는 경우.
        """
        response = requests.get(url, timeout=timeout, **kwargs)
        response.raise_for_status()
        return self.split_text(response.text)

    def split_text_from_file(self, file: str | IO[str]) -> list[Document]:
        """파일에서 HTML 콘텐츠를 `Document` 객체 목록으로 분할합니다.

        Args:
            file: HTML 콘텐츠를 포함하는 파일 경로 또는 파일 유사 객체.

        Returns:
            분할된 Document 객체 목록. 각 `Document`에는
                추출된 텍스트를 담고 있는 `page_content`와 헤더 계층 구조를
                해당 제목에 매핑하는 `metadata`가 포함됩니다.
        """
        if isinstance(file, str):
            html_content = pathlib.Path(file).read_text(encoding="utf-8")
        else:
            html_content = file.read()
        return list(self._generate_documents(html_content))

    def _generate_documents(self, html_content: str) -> Iterator[Document]:
        """DOM에 대해 DFS 순회를 수행하고 생성하는 비공개 메서드.

        Document 객체를 즉시 생성합니다. 이 접근 방식은 코드에서 명시적으로 DOM을 탐색하면서
        동일한 분할 논리(헤더 대 비헤더, 청킹 등)를 유지합니다.

        Args:
            html_content: 원시 HTML 콘텐츠.

        Yields:
            생성된 Document 객체.
        """
        if not _HAS_BS4:
            msg = (
                "Unable to import BeautifulSoup. Please install via `pip install bs4`."
            )
            raise ImportError(msg)

        soup = BeautifulSoup(html_content, "html.parser")
        body = soup.body or soup

        # Dictionary of active headers:
        #   key = user-defined header name (e.g. "Header 1")
        #   value = tuple of header_text, level, dom_depth
        active_headers: dict[str, tuple[str, int, int]] = {}
        current_chunk: list[str] = []

        def finalize_chunk() -> Document | None:
            """Finalize the accumulated chunk into a single Document."""
            if not current_chunk:
                return None

            final_text = "  \n".join(line for line in current_chunk if line.strip())
            current_chunk.clear()
            if not final_text.strip():
                return None

            final_meta = {k: v[0] for k, v in active_headers.items()}
            return Document(page_content=final_text, metadata=final_meta)

        # We'll use a stack for DFS traversal
        stack = [body]
        while stack:
            node = stack.pop()
            children = list(node.children)

            stack.extend(
                child for child in reversed(children) if isinstance(child, Tag)
            )

            tag = getattr(node, "name", None)
            if not tag:
                continue

            text_elements = [
                str(child).strip() for child in _find_all_strings(node, recursive=False)
            ]
            node_text = " ".join(elem for elem in text_elements if elem)
            if not node_text:
                continue

            dom_depth = len(list(node.parents))

            # If this node is one of our headers
            if tag in self.header_tags:
                # If we're aggregating, finalize whatever chunk we had
                if not self.return_each_element:
                    doc = finalize_chunk()
                    if doc:
                        yield doc

                # Determine numeric level (h1->1, h2->2, etc.)
                try:
                    level = int(tag[1:])
                except ValueError:
                    level = 9999

                # Remove any active headers that are at or deeper than this new level
                headers_to_remove = [
                    k for k, (_, lvl, d) in active_headers.items() if lvl >= level
                ]
                for key in headers_to_remove:
                    del active_headers[key]

                # Add/Update the active header
                header_name = self.header_mapping[tag]
                active_headers[header_name] = (node_text, level, dom_depth)

                # Always yield a Document for the header
                header_meta = {k: v[0] for k, v in active_headers.items()}
                yield Document(page_content=node_text, metadata=header_meta)

            else:
                headers_out_of_scope = [
                    k for k, (_, _, d) in active_headers.items() if dom_depth < d
                ]
                for key in headers_out_of_scope:
                    del active_headers[key]

                if self.return_each_element:
                    # Yield each element's text as its own Document
                    meta = {k: v[0] for k, v in active_headers.items()}
                    yield Document(page_content=node_text, metadata=meta)
                else:
                    # Accumulate text in our chunk
                    current_chunk.append(node_text)

        # If we're aggregating and have leftover chunk, yield it
        if not self.return_each_element:
            doc = finalize_chunk()
            if doc:
                yield doc


class HTMLSectionSplitter:
    """지정된 태그 및 글꼴 크기를 기반으로 HTML 파일을 분할합니다.

    `lxml` 패키지가 필요합니다.
    """

    def __init__(
        self,
        headers_to_split_on: list[tuple[str, str]],
        **kwargs: Any,
    ) -> None:
        """새로운 `HTMLSectionSplitter`를 생성합니다.

        Args:
            headers_to_split_on: 추적하려는 헤더를 메타데이터의 (임의) 키에 매핑한 튜플 목록.
                허용되는 헤더 값: `h1`, `h2`, `h3`, `h4`, `h5`, `h6`
                예: `[("h1", "Header 1"), ("h2", "Header 2"]`.
            **kwargs: 사용자 정의를 위한 추가 선택적 인수.

        """
        self.headers_to_split_on = dict(headers_to_split_on)
        self.xslt_path = (
            pathlib.Path(__file__).parent / "xsl/converting_to_header.xslt"
        ).absolute()
        self.kwargs = kwargs

    def split_documents(self, documents: Iterable[Document]) -> list[Document]:
        """문서를 분할합니다."""
        texts, metadatas = [], []
        for doc in documents:
            texts.append(doc.page_content)
            metadatas.append(doc.metadata)
        results = self.create_documents(texts, metadatas=metadatas)

        text_splitter = RecursiveCharacterTextSplitter(**self.kwargs)

        return text_splitter.split_documents(results)

    def split_text(self, text: str) -> list[Document]:
        """HTML 텍스트 문자열을 분할합니다.

        Args:
            text: HTML 텍스트
        """
        return self.split_text_from_file(StringIO(text))

    def create_documents(
        self, texts: list[str], metadatas: list[dict[Any, Any]] | None = None
    ) -> list[Document]:
        """텍스트 목록에서 `Document` 객체 목록을 생성합니다."""
        metadatas_ = metadatas or [{}] * len(texts)
        documents = []
        for i, text in enumerate(texts):
            for chunk in self.split_text(text):
                metadata = copy.deepcopy(metadatas_[i])

                for key in chunk.metadata:
                    if chunk.metadata[key] == "#TITLE#":
                        chunk.metadata[key] = metadata["Title"]
                metadata = {**metadata, **chunk.metadata}
                new_doc = Document(page_content=chunk.page_content, metadata=metadata)
                documents.append(new_doc)
        return documents

    def split_html_by_headers(self, html_doc: str) -> list[dict[str, str | None]]:
        """지정된 헤더 태그를 기반으로 HTML 문서를 섹션으로 분할합니다.

        이 메서드는 BeautifulSoup을 사용하여 HTML 콘텐츠를 파싱하고
        `headers_to_split_on`에 정의된 헤더를 기반으로 섹션으로 나눕니다. 각 섹션에는
        헤더 텍스트, 헤더 아래의 콘텐츠 및 태그 이름이 포함됩니다.

        Args:
            html_doc: 섹션으로 분할할 HTML 문서.

        Returns:
            섹션을 나타내는 딕셔너리 목록. 각 딕셔너리에는 다음이 포함됩니다:

                * `'header'`: 헤더 텍스트 또는 첫 번째 섹션의 기본 제목.
                * `'content'`: 헤더 아래의 콘텐츠.
                * `'tag_name'`: 헤더 태그 이름(예: `h1`, `h2`).
        """
        if not _HAS_BS4:
            msg = "Unable to import BeautifulSoup/PageElement, \
                    please install with `pip install \
                    bs4`."
            raise ImportError(msg)

        soup = BeautifulSoup(html_doc, "html.parser")
        header_names = list(self.headers_to_split_on.keys())
        sections: list[dict[str, str | None]] = []

        headers = _find_all_tags(soup, name=["body", *header_names])

        for i, header in enumerate(headers):
            if i == 0:
                current_header = "#TITLE#"
                current_header_tag = "h1"
                section_content: list[str] = []
            else:
                current_header = header.text.strip()
                current_header_tag = header.name
                section_content = []
            for element in header.next_elements:
                if i + 1 < len(headers) and element == headers[i + 1]:
                    break
                if isinstance(element, str):
                    section_content.append(element)
            content = " ".join(section_content).strip()

            if content:
                sections.append(
                    {
                        "header": current_header,
                        "content": content,
                        "tag_name": current_header_tag,
                    }
                )

        return sections

    def convert_possible_tags_to_header(self, html_content: str) -> str:
        """XSLT 변환을 사용하여 특정 HTML 태그를 헤더로 변환합니다.

        이 메서드는 XSLT 파일을 사용하여 HTML 콘텐츠를 변환하고
        더 쉬운 파싱을 위해 특정 태그를 헤더로 변환합니다. XSLT 경로가 제공되지 않으면
        HTML 콘텐츠가 변경되지 않고 반환됩니다.

        Args:
            html_content: 변환할 HTML 콘텐츠.

        Returns:
            변환된 HTML 콘텐츠 문자열.
        """
        if not _HAS_LXML:
            msg = "Unable to import lxml, please install with `pip install lxml`."
            raise ImportError(msg)
        # use lxml library to parse html document and return xml ElementTree
        # Create secure parsers to prevent XXE attacks
        html_parser = etree.HTMLParser(no_network=True)
        xslt_parser = etree.XMLParser(
            resolve_entities=False, no_network=True, load_dtd=False
        )

        # Apply XSLT access control to prevent file/network access
        # DENY_ALL is a predefined access control that blocks all file/network access
        # Type ignore needed due to incomplete lxml type stubs
        ac = etree.XSLTAccessControl.DENY_ALL  # type: ignore[attr-defined]

        tree = etree.parse(StringIO(html_content), html_parser)
        xslt_tree = etree.parse(self.xslt_path, xslt_parser)
        transform = etree.XSLT(xslt_tree, access_control=ac)
        result = transform(tree)
        return str(result)

    def split_text_from_file(self, file: StringIO) -> list[Document]:
        """파일에서 HTML 콘텐츠를 `Document` 객체 목록으로 분할합니다.

        Args:
            file: HTML 콘텐츠를 포함하는 파일 경로 또는 파일 유사 객체.

        Returns:
            분할된 Document 객체 목록.
        """
        file_content = file.getvalue()
        file_content = self.convert_possible_tags_to_header(file_content)
        sections = self.split_html_by_headers(file_content)

        return [
            Document(
                cast("str", section["content"]),
                metadata={
                    self.headers_to_split_on[str(section["tag_name"])]: section[
                        "header"
                    ]
                },
            )
            for section in sections
        ]


@beta()
class HTMLSemanticPreservingSplitter(BaseDocumentTransformer):
    """의미론적 구조를 보존하면서 HTML 콘텐츠를 분할합니다.

    의미론적 구조를 보존하면서 헤더별로 HTML 콘텐츠를 일반화된 청크로 분할합니다.
    청크가 최대 청크 크기를 초과하면
    추가 분할을 위해 RecursiveCharacterTextSplitter를 사용합니다.

    분할기는 전체 HTML 요소를 보존하고 링크를 Markdown 유사 링크로 변환합니다.
    이미지, 비디오 및 오디오 요소를 Markdown 형식으로 변환하여 보존할 수도 있습니다.
    의미론적 무결성을 유지하기 위해 일부 청크가 최대 크기를 초과할 수 있습니다.

    !!! version-added "Added in version 0.3.5"

    Example:
        ```python
        from langchain_text_splitters.html import HTMLSemanticPreservingSplitter

        def custom_iframe_extractor(iframe_tag):
            ```
            Custom handler function to extract the 'src' attribute from an <iframe> tag.
            Converts the iframe to a Markdown-like link: [iframe:<src>](src).

            Args:
                iframe_tag (bs4.element.Tag): The <iframe> tag to be processed.

            Returns:
                str: A formatted string representing the iframe in Markdown-like format.
            ```
            iframe_src = iframe_tag.get('src', '')
            return f"[iframe:{iframe_src}]({iframe_src})"

        text_splitter = HTMLSemanticPreservingSplitter(
            headers_to_split_on=[("h1", "Header 1"), ("h2", "Header 2")],
            max_chunk_size=500,
            preserve_links=True,
            preserve_images=True,
            custom_handlers={"iframe": custom_iframe_extractor}
        )
        ```
    """  # noqa: D214

    def __init__(
        self,
        headers_to_split_on: list[tuple[str, str]],
        *,
        max_chunk_size: int = 1000,
        chunk_overlap: int = 0,
        separators: list[str] | None = None,
        elements_to_preserve: list[str] | None = None,
        preserve_links: bool = False,
        preserve_images: bool = False,
        preserve_videos: bool = False,
        preserve_audio: bool = False,
        custom_handlers: dict[str, Callable[[Tag], str]] | None = None,
        stopword_removal: bool = False,
        stopword_lang: str = "english",
        normalize_text: bool = False,
        external_metadata: dict[str, str] | None = None,
        allowlist_tags: list[str] | None = None,
        denylist_tags: list[str] | None = None,
        preserve_parent_metadata: bool = False,
        keep_separator: bool | Literal["start", "end"] = True,
    ) -> None:
        """분할기를 초기화합니다.

        Args:
            headers_to_split_on: 콘텐츠 섹션을 정의하는
                HTML 헤더(예: `h1`, `h2`).
            max_chunk_size: 각 청크의 최대 크기. 의미론을 보존하기 위해
                이 제한을 초과할 수 있습니다.
            chunk_overlap: 컨텍스트 연속성을 보장하기 위해
                청크 간 중복되는 문자 수.
            separators: 추가 분할을 위해 `RecursiveCharacterTextSplitter`가
                사용하는 구분자.
            elements_to_preserve: 분할 중 그대로 유지될
                HTML 태그(예: `table`, `ul`).
            preserve_links: `a` 태그를 Markdown 링크(`[text](url)`)로 변환합니다.
            preserve_images: `img` 태그를 Markdown 이미지(`![alt](src)`)로 변환합니다.
            preserve_videos: `video` 태그를 Markdown
                비디오 링크(`![video](src)`)로 변환합니다.
            preserve_audio: `audio` 태그를 Markdown
                오디오 링크(`![audio](src)`)로 변환합니다.
            custom_handlers: 맞춤형 추출 또는 처리를 허용하는
                특정 HTML 태그에 대한 선택적 사용자 정의 핸들러.
            stopword_removal: 선택적으로 텍스트에서 불용어를 제거합니다.
            stopword_lang: 제거할 불용어의 언어.
            normalize_text: 선택적으로 텍스트를 정규화합니다
                (예: 소문자화, 구두점 제거).
            external_metadata: Document 객체에 첨부할
                추가 메타데이터.
            allowlist_tags: HTML에서 이러한 태그만
                유지됩니다.
            denylist_tags: 이러한 태그는 HTML에서 제거됩니다.
            preserve_parent_metadata: `transform_documents/atransform_documents()`를
                호출할 때 상위 문서 메타데이터를 분할된 문서에 전달할지 여부.
            keep_separator: 구분자가 청크의 시작, 끝 또는
                전혀 없어야 하는지 여부.
        """
        if not _HAS_BS4:
            msg = (
                "Could not import BeautifulSoup. "
                "Please install it with 'pip install bs4'."
            )
            raise ImportError(msg)

        self._headers_to_split_on = sorted(headers_to_split_on)
        self._max_chunk_size = max_chunk_size
        self._elements_to_preserve = elements_to_preserve or []
        self._preserve_links = preserve_links
        self._preserve_images = preserve_images
        self._preserve_videos = preserve_videos
        self._preserve_audio = preserve_audio
        self._custom_handlers = custom_handlers or {}
        self._stopword_removal = stopword_removal
        self._stopword_lang = stopword_lang
        self._normalize_text = normalize_text
        self._external_metadata = external_metadata or {}
        self._allowlist_tags = allowlist_tags
        self._preserve_parent_metadata = preserve_parent_metadata
        self._keep_separator = keep_separator
        if allowlist_tags:
            self._allowlist_tags = list(
                set(allowlist_tags + [header[0] for header in headers_to_split_on])
            )
        self._denylist_tags = denylist_tags
        if denylist_tags:
            self._denylist_tags = [
                tag
                for tag in denylist_tags
                if tag not in [header[0] for header in headers_to_split_on]
            ]
        if separators:
            self._recursive_splitter = RecursiveCharacterTextSplitter(
                separators=separators,
                keep_separator=keep_separator,
                chunk_size=max_chunk_size,
                chunk_overlap=chunk_overlap,
            )
        else:
            self._recursive_splitter = RecursiveCharacterTextSplitter(
                keep_separator=keep_separator,
                chunk_size=max_chunk_size,
                chunk_overlap=chunk_overlap,
            )

        if self._stopword_removal:
            if not _HAS_NLTK:
                msg = (
                    "Could not import nltk. Please install it with 'pip install nltk'."
                )
                raise ImportError(msg)
            nltk.download("stopwords")
            self._stopwords = set(nltk.corpus.stopwords.words(self._stopword_lang))

    def split_text(self, text: str) -> list[Document]:
        """구성에 따라 제공된 HTML 텍스트를 더 작은 청크로 분할합니다.

        Args:
            text: 분할할 HTML 콘텐츠.

        Returns:
            분할된 콘텐츠를 포함하는 `Document` 객체 목록.
        """
        soup = BeautifulSoup(text, "html.parser")

        self._process_media(soup)

        if self._preserve_links:
            self._process_links(soup)

        if self._allowlist_tags or self._denylist_tags:
            self._filter_tags(soup)

        return self._process_html(soup)

    @override
    def transform_documents(
        self, documents: Sequence[Document], **kwargs: Any
    ) -> list[Document]:
        """문서 시퀀스를 분할하여 변환합니다."""
        transformed = []
        for doc in documents:
            splits = self.split_text(doc.page_content)
            if self._preserve_parent_metadata:
                splits = [
                    Document(
                        page_content=split_doc.page_content,
                        metadata={**doc.metadata, **split_doc.metadata},
                    )
                    for split_doc in splits
                ]
            transformed.extend(splits)
        return transformed

    def _process_media(self, soup: BeautifulSoup) -> None:
        """미디어 요소를 처리합니다.

        HTML 콘텐츠의 요소를 <media-wrapper> 태그로 래핑하고
        Markdown 형식으로 변환하여 처리합니다.

        Args:
            soup: BeautifulSoup을 사용하여 파싱된 HTML 콘텐츠.
        """
        if self._preserve_images:
            for img_tag in _find_all_tags(soup, name="img"):
                img_src = img_tag.get("src", "")
                markdown_img = f"![image:{img_src}]({img_src})"
                wrapper = soup.new_tag("media-wrapper")
                wrapper.string = markdown_img
                img_tag.replace_with(wrapper)

        if self._preserve_videos:
            for video_tag in _find_all_tags(soup, name="video"):
                video_src = video_tag.get("src", "")
                markdown_video = f"![video:{video_src}]({video_src})"
                wrapper = soup.new_tag("media-wrapper")
                wrapper.string = markdown_video
                video_tag.replace_with(wrapper)

        if self._preserve_audio:
            for audio_tag in _find_all_tags(soup, name="audio"):
                audio_src = audio_tag.get("src", "")
                markdown_audio = f"![audio:{audio_src}]({audio_src})"
                wrapper = soup.new_tag("media-wrapper")
                wrapper.string = markdown_audio
                audio_tag.replace_with(wrapper)

    def _process_links(self, soup: BeautifulSoup) -> None:
        """HTML 콘텐츠의 링크를 처리합니다.

        Args:
            soup: BeautifulSoup을 사용하여 파싱된 HTML 콘텐츠.
        """
        for a_tag in _find_all_tags(soup, name="a"):
            a_href = a_tag.get("href", "")
            a_text = a_tag.get_text(strip=True)
            markdown_link = f"[{a_text}]({a_href})"
            wrapper = soup.new_tag("link-wrapper")
            wrapper.string = markdown_link
            a_tag.replace_with(NavigableString(markdown_link))

    def _filter_tags(self, soup: BeautifulSoup) -> None:
        """허용 목록 및 거부 목록 태그를 기반으로 HTML 콘텐츠를 필터링합니다.

        Args:
            soup: BeautifulSoup을 사용하여 파싱된 HTML 콘텐츠.
        """
        if self._allowlist_tags:
            for tag in _find_all_tags(soup, name=True):
                if tag.name not in self._allowlist_tags:
                    tag.decompose()

        if self._denylist_tags:
            for tag in _find_all_tags(soup, name=self._denylist_tags):
                tag.decompose()

    def _normalize_and_clean_text(self, text: str) -> str:
        """추가 공백과 줄 바꿈을 제거하여 텍스트를 정규화합니다.

        Args:
            text: 정규화할 텍스트.

        Returns:
            정규화된 텍스트.
        """
        if self._normalize_text:
            text = text.lower()
            text = re.sub(r"[^\w\s]", "", text)
            text = re.sub(r"\s+", " ", text).strip()

        if self._stopword_removal:
            text = " ".join(
                [word for word in text.split() if word not in self._stopwords]
            )

        return text

    def _process_html(self, soup: BeautifulSoup) -> list[Document]:
        """BeautifulSoup을 사용하여 HTML 콘텐츠를 처리하고 헤더를 사용하여 분할합니다.

        Args:
            soup: BeautifulSoup을 사용하여 파싱된 HTML 콘텐츠.

        Returns:
            분할된 콘텐츠를 포함하는 `Document` 객체 목록.
        """
        documents: list[Document] = []
        current_headers: dict[str, str] = {}
        current_content: list[str] = []
        preserved_elements: dict[str, str] = {}
        placeholder_count: int = 0

        def _get_element_text(element: PageElement) -> str:
            """Recursively extracts and processes the text of an element.

            Applies custom handlers where applicable, and ensures correct spacing.

            Args:
                element: The HTML element to process.

            Returns:
                The processed text of the element.
            """
            element = cast("Tag | NavigableString", element)
            if element.name in self._custom_handlers:
                return self._custom_handlers[element.name](element)

            text = ""

            if element.name is not None:
                for child in element.children:
                    child_text = _get_element_text(child).strip()
                    if text and child_text:
                        text += " "
                    text += child_text
            elif element.string:
                text += element.string

            return self._normalize_and_clean_text(text)

        elements = _find_all_tags(soup, recursive=False)

        def _process_element(
            element: ResultSet[Tag],
            documents: list[Document],
            current_headers: dict[str, str],
            current_content: list[str],
            preserved_elements: dict[str, str],
            placeholder_count: int,
        ) -> tuple[list[Document], dict[str, str], list[str], dict[str, str], int]:
            for elem in element:
                if elem.name.lower() in {"html", "body", "div", "main"}:
                    children = _find_all_tags(elem, recursive=False)
                    (
                        documents,
                        current_headers,
                        current_content,
                        preserved_elements,
                        placeholder_count,
                    ) = _process_element(
                        children,
                        documents,
                        current_headers,
                        current_content,
                        preserved_elements,
                        placeholder_count,
                    )
                    content = " ".join(_find_all_strings(elem, recursive=False))
                    if content:
                        content = self._normalize_and_clean_text(content)
                        current_content.append(content)
                    continue

                if elem.name in [h[0] for h in self._headers_to_split_on]:
                    if current_content:
                        documents.extend(
                            self._create_documents(
                                current_headers,
                                " ".join(current_content),
                                preserved_elements,
                            )
                        )
                        current_content.clear()
                        preserved_elements.clear()
                    header_name = elem.get_text(strip=True)
                    current_headers = {
                        dict(self._headers_to_split_on)[elem.name]: header_name
                    }
                elif elem.name in self._elements_to_preserve:
                    placeholder = f"PRESERVED_{placeholder_count}"
                    preserved_elements[placeholder] = _get_element_text(elem)
                    current_content.append(placeholder)
                    placeholder_count += 1
                else:
                    content = _get_element_text(elem)
                    if content:
                        current_content.append(content)

            return (
                documents,
                current_headers,
                current_content,
                preserved_elements,
                placeholder_count,
            )

        # Process the elements
        (
            documents,
            current_headers,
            current_content,
            preserved_elements,
            placeholder_count,
        ) = _process_element(
            elements,
            documents,
            current_headers,
            current_content,
            preserved_elements,
            placeholder_count,
        )

        # Handle any remaining content
        if current_content:
            documents.extend(
                self._create_documents(
                    current_headers,
                    " ".join(current_content),
                    preserved_elements,
                )
            )

        return documents

    def _create_documents(
        self, headers: dict[str, str], content: str, preserved_elements: dict[str, str]
    ) -> list[Document]:
        """제공된 헤더, 콘텐츠 및 요소에서 Document 객체를 생성합니다.

        Args:
            headers: Document에 메타데이터로 첨부할 헤더.
            content: Document의 콘텐츠.
            preserved_elements: 콘텐츠에 다시 삽입될 보존된 요소.

        Returns:
            `Document` 객체 목록.
        """
        content = re.sub(r"\s+", " ", content).strip()

        metadata = {**headers, **self._external_metadata}

        if len(content) <= self._max_chunk_size:
            page_content = self._reinsert_preserved_elements(
                content, preserved_elements
            )
            return [Document(page_content=page_content, metadata=metadata)]
        return self._further_split_chunk(content, metadata, preserved_elements)

    def _further_split_chunk(
        self, content: str, metadata: dict[Any, Any], preserved_elements: dict[str, str]
    ) -> list[Document]:
        """콘텐츠를 더 작은 청크로 추가 분할합니다.

        Args:
            content: 분할할 콘텐츠.
            metadata: 각 청크에 첨부할 메타데이터.
            preserved_elements: 각 청크에 다시 삽입될 보존된 요소.

        Returns:
            분할된 콘텐츠를 포함하는 `Document` 객체 목록.
        """
        splits = self._recursive_splitter.split_text(content)
        result = []

        for split in splits:
            split_with_preserved = self._reinsert_preserved_elements(
                split, preserved_elements
            )
            if split_with_preserved.strip():
                result.append(
                    Document(
                        page_content=split_with_preserved.strip(),
                        metadata=metadata,
                    )
                )

        return result

    def _reinsert_preserved_elements(
        self, content: str, preserved_elements: dict[str, str]
    ) -> str:
        """보존된 요소를 원래 위치의 콘텐츠에 다시 삽입합니다.

        Args:
            content: 플레이스홀더를 교체해야 하는 콘텐츠.
            preserved_elements: 다시 삽입될 보존된 요소.

        Returns:
            플레이스홀더가 보존된 요소로 교체된 콘텐츠.
        """
        for placeholder, preserved_content in preserved_elements.items():
            content = content.replace(placeholder, preserved_content.strip())
        return content


# %%
