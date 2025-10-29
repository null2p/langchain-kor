"""미디어 및 문서를 위한 기본 클래스입니다."""

from __future__ import annotations

import contextlib
import mimetypes
from io import BufferedReader, BytesIO
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import ConfigDict, Field, model_validator

from langchain_core.load.serializable import Serializable

if TYPE_CHECKING:
    from collections.abc import Generator

PathLike = str | PurePath


class BaseMedia(Serializable):
    """미디어 콘텐츠를 표현하는 데 사용됩니다.

    미디어 객체는 텍스트나 바이너리 데이터와 같은 원시 데이터를 표현하는 데 사용할 수 있습니다.

    LangChain 미디어 객체를 사용하면 콘텐츠에 메타데이터와 선택적 식별자를 연결할 수 있습니다.

    ID와 메타데이터가 있으면 구조화된 방식으로 콘텐츠를 저장, 인덱싱 및 검색하기가 더 쉬워집니다.
    """

    # The ID field is optional at the moment.
    # It will likely become required in a future major release after
    # it has been adopted by enough vectorstore implementations.
    id: str | None = Field(default=None, coerce_numbers_to_str=True)
    """문서의 선택적 식별자입니다.

    이상적으로는 문서 컬렉션 전체에서 고유해야 하며 UUID 형식이어야 하지만,
    이는 강제되지 않습니다.
    """

    metadata: dict = Field(default_factory=dict)
    """콘텐츠와 연결된 임의의 메타데이터입니다."""


class Blob(BaseMedia):
    """Blob은 참조 또는 값으로 원시 데이터를 나타냅니다.

    blob을 다양한 표현으로 구체화하는 인터페이스를 제공하며,
    데이터 로더 개발과 원시 데이터의 다운스트림 파싱을 분리하는 데 도움을 줍니다.

    영감을 받음: https://developer.mozilla.org/en-US/docs/Web/API/Blob

    Example: 메모리 내 데이터에서 blob 초기화

    ```python
    from langchain_core.documents import Blob

    blob = Blob.from_data("Hello, world!")

    # Read the blob as a string
    print(blob.as_string())

    # Read the blob as bytes
    print(blob.as_bytes())

    # Read the blob as a byte stream
    with blob.as_bytes_io() as f:
        print(f.read())
    ```

    Example: 메모리에서 로드하고 mime-type과 메타데이터 지정

    ```python
    from langchain_core.documents import Blob

    blob = Blob.from_data(
        data="Hello, world!",
        mime_type="text/plain",
        metadata={"source": "https://example.com"},
    )
    ```

    Example: 파일에서 blob 로드

    ```python
    from langchain_core.documents import Blob

    blob = Blob.from_path("path/to/file.txt")

    # Read the blob as a string
    print(blob.as_string())

    # Read the blob as bytes
    print(blob.as_bytes())

    # Read the blob as a byte stream
    with blob.as_bytes_io() as f:
        print(f.read())
    ```
    """

    data: bytes | str | None = None
    """blob과 연결된 원시 데이터입니다."""
    mimetype: str | None = None
    """파일 확장자와 혼동하지 않도록 주의해야 하는 MimeType입니다."""
    encoding: str = "utf-8"
    """바이트를 문자열로 디코딩할 때 사용할 인코딩입니다.

    문자열로 디코딩할 때 기본 인코딩으로 `utf-8`을 사용합니다.
    """
    path: PathLike | None = None
    """원본 콘텐츠가 발견된 위치입니다."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        frozen=True,
    )

    @property
    def source(self) -> str | None:
        """알려진 경우 blob의 소스 위치를 문자열로 반환하고, 그렇지 않으면 none을 반환합니다.

        blob과 경로가 연결되어 있으면 기본적으로 경로 위치를 사용합니다.

        `"source"`라는 메타데이터 필드를 통해 명시적으로 설정된 경우,
        해당 값이 대신 사용됩니다.
        """
        if self.metadata and "source" in self.metadata:
            return cast("str | None", self.metadata["source"])
        return str(self.path) if self.path else None

    @model_validator(mode="before")
    @classmethod
    def check_blob_is_valid(cls, values: dict[str, Any]) -> Any:
        """data 또는 path 중 하나가 제공되었는지 확인합니다."""
        if "data" not in values and "path" not in values:
            msg = "Either data or path must be provided"
            raise ValueError(msg)
        return values

    def as_string(self) -> str:
        """데이터를 문자열로 읽습니다.

        Raises:
            ValueError: blob을 문자열로 표현할 수 없는 경우

        Returns:
            문자열로 변환된 데이터
        """
        if self.data is None and self.path:
            return Path(self.path).read_text(encoding=self.encoding)
        if isinstance(self.data, bytes):
            return self.data.decode(self.encoding)
        if isinstance(self.data, str):
            return self.data
        msg = f"Unable to get string for blob {self}"
        raise ValueError(msg)

    def as_bytes(self) -> bytes:
        """데이터를 바이트로 읽습니다.

        Raises:
            ValueError: blob을 바이트로 표현할 수 없는 경우

        Returns:
            바이트로 변환된 데이터
        """
        if isinstance(self.data, bytes):
            return self.data
        if isinstance(self.data, str):
            return self.data.encode(self.encoding)
        if self.data is None and self.path:
            return Path(self.path).read_bytes()
        msg = f"Unable to get bytes for blob {self}"
        raise ValueError(msg)

    @contextlib.contextmanager
    def as_bytes_io(self) -> Generator[BytesIO | BufferedReader, None, None]:
        """데이터를 바이트 스트림으로 읽습니다.

        Raises:
            NotImplementedError: blob을 바이트 스트림으로 표현할 수 없는 경우

        Yields:
            바이트 스트림으로 변환된 데이터
        """
        if isinstance(self.data, bytes):
            yield BytesIO(self.data)
        elif self.data is None and self.path:
            with Path(self.path).open("rb") as f:
                yield f
        else:
            msg = f"Unable to convert blob {self}"
            raise NotImplementedError(msg)

    @classmethod
    def from_path(
        cls,
        path: PathLike,
        *,
        encoding: str = "utf-8",
        mime_type: str | None = None,
        guess_type: bool = True,
        metadata: dict | None = None,
    ) -> Blob:
        """경로와 유사한 객체에서 blob을 로드합니다.

        Args:
            path: 읽을 파일의 경로와 유사한 객체
            encoding: 바이트를 문자열로 디코딩할 때 사용할 인코딩
            mime_type: 제공되면 데이터의 mime-type으로 설정됨
            guess_type: `True`이면 mime-type이 제공되지 않은 경우
                파일 확장자에서 mimetype을 추측함
            metadata: blob과 연결할 메타데이터

        Returns:
            Blob 인스턴스
        """
        if mime_type is None and guess_type:
            mimetype = mimetypes.guess_type(path)[0] if guess_type else None
        else:
            mimetype = mime_type
        # We do not load the data immediately, instead we treat the blob as a
        # reference to the underlying data.
        return cls(
            data=None,
            mimetype=mimetype,
            encoding=encoding,
            path=path,
            metadata=metadata if metadata is not None else {},
        )

    @classmethod
    def from_data(
        cls,
        data: str | bytes,
        *,
        encoding: str = "utf-8",
        mime_type: str | None = None,
        path: str | None = None,
        metadata: dict | None = None,
    ) -> Blob:
        """메모리 내 데이터에서 blob을 초기화합니다.

        Args:
            data: blob과 연결된 메모리 내 데이터
            encoding: 바이트를 문자열로 디코딩할 때 사용할 인코딩
            mime_type: 제공되면 데이터의 mime-type으로 설정됨
            path: 제공되면 데이터가 온 소스로 설정됨
            metadata: blob과 연결할 메타데이터

        Returns:
            Blob 인스턴스
        """
        return cls(
            data=data,
            mimetype=mime_type,
            encoding=encoding,
            path=path,
            metadata=metadata if metadata is not None else {},
        )

    def __repr__(self) -> str:
        """blob 표현을 반환합니다."""
        str_repr = f"Blob {id(self)}"
        if self.source:
            str_repr += f" {self.source}"
        return str_repr


class Document(BaseMedia):
    """텍스트 조각과 관련 메타데이터를 저장하는 클래스입니다.

    Example:
        ```python
        from langchain_core.documents import Document

        document = Document(
            page_content="Hello, world!", metadata={"source": "https://example.com"}
        )
        ```
    """

    page_content: str
    """문자열 텍스트입니다."""
    type: Literal["Document"] = "Document"

    def __init__(self, page_content: str, **kwargs: Any) -> None:
        """page_content를 위치 인자 또는 명명된 인자로 전달합니다."""
        # my-py is complaining that page_content is not defined on the base class.
        # Here, we're relying on pydantic base class to handle the validation.
        super().__init__(page_content=page_content, **kwargs)

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """이 클래스는 직렬화 가능하므로 True를 반환합니다."""
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """LangChain 객체의 네임스페이스를 가져옵니다.

        Returns:
            ["langchain", "schema", "document"]
        """
        return ["langchain", "schema", "document"]

    def __str__(self) -> str:
        """__str__을 재정의하여 page_content와 metadata로 제한합니다.

        Returns:
            Document의 문자열 표현
        """
        # The format matches pydantic format for __str__.
        #
        # The purpose of this change is to make sure that user code that
        # feeds Document objects directly into prompts remains unchanged
        # due to the addition of the id field (or any other fields in the future).
        #
        # This override will likely be removed in the future in favor of
        # a more general solution of formatting content directly inside the prompts.
        if self.metadata:
            return f"page_content='{self.page_content}' metadata={self.metadata}"
        return f"page_content='{self.page_content}'"
