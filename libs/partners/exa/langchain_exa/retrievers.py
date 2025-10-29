"""Exa Search API를 사용하는 리트리버."""

from __future__ import annotations

from typing import Any, Literal

from exa_py import Exa  # type: ignore[untyped-import]
from exa_py.api import (
    HighlightsContentsOptions,  # type: ignore[untyped-import]
    TextContentsOptions,  # type: ignore[untyped-import]
)
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field, SecretStr, model_validator

from langchain_exa._utilities import initialize_client


def _get_metadata(result: Any) -> dict[str, Any]:
    """결과 객체에서 메타데이터를 가져옴."""
    metadata = {
        "title": result.title,
        "url": result.url,
        "id": result.id,
        "score": result.score,
        "published_date": result.published_date,
        "author": result.author,
    }
    if getattr(result, "highlights"):
        metadata["highlights"] = result.highlights
    if getattr(result, "highlight_scores"):
        metadata["highlight_scores"] = result.highlight_scores
    if getattr(result, "summary"):
        metadata["summary"] = result.summary
    return metadata


class ExaSearchRetriever(BaseRetriever):
    """Exa Search 리트리버."""

    k: int = 10  # num_results
    """반환할 검색 결과 수 (1에서 100 사이)."""
    include_domains: list[str] | None = None
    """검색에 포함할 도메인 목록."""
    exclude_domains: list[str] | None = None
    """검색에서 제외할 도메인 목록."""
    start_crawl_date: str | None = None
    """크롤링 시작 날짜 (YYYY-MM-DD 형식)."""
    end_crawl_date: str | None = None
    """크롤링 종료 날짜 (YYYY-MM-DD 형식)."""
    start_published_date: str | None = None
    """문서 게시 시작 날짜 (YYYY-MM-DD 형식)."""
    end_published_date: str | None = None
    """문서 게시 종료 날짜 (YYYY-MM-DD 형식)."""
    use_autoprompt: bool | None = None
    """검색에 자동 프롬프트를 사용할지 여부."""
    type: str = "neural"
    """검색 유형: 'keyword', 'neural', 또는 'auto'. 기본값: neural"""
    highlights: HighlightsContentsOptions | bool | None = None
    """페이지 콘텐츠를 결과의 하이라이트로 설정할지 여부."""
    text_contents_options: TextContentsOptions | dict[str, Any] | Literal[True] = True
    """결과의 페이지 콘텐츠를 설정하는 방법. True 또는 max_characters와 같은
    옵션이 있는 딕셔너리일 수 있습니다."""
    livecrawl: Literal["always", "fallback", "never"] | None = None
    """콘텐츠가 인덱스에 없는 경우 라이브 웹페이지를 크롤링하는 옵션.
    옵션: "always", "fallback", "never"."""
    summary: bool | dict[str, str] | None = None
    """콘텐츠 요약을 포함할지 여부. 부울 또는 사용자 정의 쿼리가 있는 딕셔너리일 수 있습니다."""

    client: Exa = Field(default=None)  # type: ignore[assignment]
    exa_api_key: SecretStr = Field(default=SecretStr(""))
    exa_base_url: str | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_environment(cls, values: dict) -> Any:
        """환경을 검증."""
        return initialize_client(values)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        response = self.client.search_and_contents(  # type: ignore[call-overload]
            query,
            num_results=self.k,
            text=self.text_contents_options,
            highlights=self.highlights,
            include_domains=self.include_domains,
            exclude_domains=self.exclude_domains,
            start_crawl_date=self.start_crawl_date,
            end_crawl_date=self.end_crawl_date,
            start_published_date=self.start_published_date,
            end_published_date=self.end_published_date,
            use_autoprompt=self.use_autoprompt,
            livecrawl=self.livecrawl,
            summary=self.summary,
            type=self.type,
        )  # type: ignore[call-overload, misc]

        results = response.results

        return [
            Document(
                page_content=(result.text),
                metadata=_get_metadata(result),
            )
            for result in results
        ]
