"""문자 텍스트 분할기."""

from __future__ import annotations

import re
from typing import Any, Literal

from langchain_text_splitters.base import Language, TextSplitter


class CharacterTextSplitter(TextSplitter):
    """문자를 기준으로 텍스트를 분할합니다."""

    def __init__(
        self,
        separator: str = "\n\n",
        is_separator_regex: bool = False,  # noqa: FBT001,FBT002
        **kwargs: Any,
    ) -> None:
        """새로운 TextSplitter를 생성합니다."""
        super().__init__(**kwargs)
        self._separator = separator
        self._is_separator_regex = is_separator_regex

    def split_text(self, text: str) -> list[str]:
        """룩어라운드 구분자를 다시 삽입하지 않고 청크로 분할합니다."""
        # 1. 분할 패턴을 결정합니다: 원시 정규식 또는 이스케이프된 리터럴
        sep_pattern = (
            self._separator if self._is_separator_regex else re.escape(self._separator)
        )

        # 2. 초기 분할 (요청된 경우 구분자를 유지)
        splits = _split_text_with_regex(
            text, sep_pattern, keep_separator=self._keep_separator
        )

        # 3. 너비가 0인 전후방탐색을 감지하여 다시 삽입하지 않도록 합니다
        lookaround_prefixes = ("(?=", "(?<!", "(?<=", "(?!")
        is_lookaround = self._is_separator_regex and any(
            self._separator.startswith(p) for p in lookaround_prefixes
        )

        # 4. 병합 구분자를 결정합니다:
        #    - keep_separator 또는 lookaround인 경우 -> 다시 삽입하지 않음
        #    - 그렇지 않은 경우 -> 리터럴 구분자를 다시 삽입
        merge_sep = ""
        if not (self._keep_separator or is_lookaround):
            merge_sep = self._separator

        # 5. 인접한 분할을 병합하고 반환합니다
        return self._merge_splits(splits, merge_sep)


def _split_text_with_regex(
    text: str, separator: str, *, keep_separator: bool | Literal["start", "end"]
) -> list[str]:
    # 구분자가 있으면 텍스트를 분할합니다
    if separator:
        if keep_separator:
            # 패턴의 괄호는 구분자를 결과에 유지합니다.
            splits_ = re.split(f"({separator})", text)
            splits = (
                ([splits_[i] + splits_[i + 1] for i in range(0, len(splits_) - 1, 2)])
                if keep_separator == "end"
                else ([splits_[i] + splits_[i + 1] for i in range(1, len(splits_), 2)])
            )
            if len(splits_) % 2 == 0:
                splits += splits_[-1:]
            splits = (
                ([*splits, splits_[-1]])
                if keep_separator == "end"
                else ([splits_[0], *splits])
            )
        else:
            splits = re.split(separator, text)
    else:
        splits = list(text)
    return [s for s in splits if s]


class RecursiveCharacterTextSplitter(TextSplitter):
    """재귀적으로 문자를 검사하여 텍스트를 분할합니다.

    작동하는 구분자를 찾기 위해 재귀적으로 다양한 문자로 분할을 시도합니다.
    """

    def __init__(
        self,
        separators: list[str] | None = None,
        keep_separator: bool | Literal["start", "end"] = True,  # noqa: FBT001,FBT002
        is_separator_regex: bool = False,  # noqa: FBT001,FBT002
        **kwargs: Any,
    ) -> None:
        """새로운 TextSplitter를 생성합니다."""
        super().__init__(keep_separator=keep_separator, **kwargs)
        self._separators = separators or ["\n\n", "\n", " ", ""]
        self._is_separator_regex = is_separator_regex

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """입력 텍스트를 분할하고 청크를 반환합니다."""
        final_chunks = []
        # 사용할 적절한 구분자를 가져옵니다
        separator = separators[-1]
        new_separators = []
        for i, _s in enumerate(separators):
            separator_ = _s if self._is_separator_regex else re.escape(_s)
            if not _s:
                separator = _s
                break
            if re.search(separator_, text):
                separator = _s
                new_separators = separators[i + 1 :]
                break

        separator_ = separator if self._is_separator_regex else re.escape(separator)
        splits = _split_text_with_regex(
            text, separator_, keep_separator=self._keep_separator
        )

        # 이제 병합을 진행하고, 더 긴 텍스트는 재귀적으로 분할합니다.
        good_splits = []
        separator_ = "" if self._keep_separator else separator
        for s in splits:
            if self._length_function(s) < self._chunk_size:
                good_splits.append(s)
            else:
                if good_splits:
                    merged_text = self._merge_splits(good_splits, separator_)
                    final_chunks.extend(merged_text)
                    good_splits = []
                if not new_separators:
                    final_chunks.append(s)
                else:
                    other_info = self._split_text(s, new_separators)
                    final_chunks.extend(other_info)
        if good_splits:
            merged_text = self._merge_splits(good_splits, separator_)
            final_chunks.extend(merged_text)
        return final_chunks

    def split_text(self, text: str) -> list[str]:
        """미리 정의된 구분자를 기반으로 입력 텍스트를 더 작은 청크로 분할합니다.

        Args:
            text: 분할할 입력 텍스트.

        Returns:
            분할 후 얻은 텍스트 청크 목록.
        """
        return self._split_text(text, self._separators)

    @classmethod
    def from_language(
        cls, language: Language, **kwargs: Any
    ) -> RecursiveCharacterTextSplitter:
        """특정 언어를 기반으로 이 클래스의 인스턴스를 반환합니다.

        이 메서드는 언어별 구분자로 텍스트 분할기를 초기화합니다.

        Args:
            language: 텍스트 분할기를 구성할 언어.
            **kwargs: 분할기를 사용자 정의하기 위한 추가 키워드 인수.

        Returns:
            지정된 언어에 대해 구성된 텍스트 분할기 인스턴스.
        """
        separators = cls.get_separators_for_language(language)
        return cls(separators=separators, is_separator_regex=True, **kwargs)

    @staticmethod
    def get_separators_for_language(language: Language) -> list[str]:
        """주어진 언어에 특정한 구분자 목록을 검색합니다.

        Args:
            language: 구분자를 가져올 언어.

        Returns:
            지정된 언어에 적합한 구분자 목록.
        """
        if language in {Language.C, Language.CPP}:
            return [
                # 클래스 정의를 따라 분할
                "\nclass ",
                # 함수 정의를 따라 분할
                "\nvoid ",
                "\nint ",
                "\nfloat ",
                "\ndouble ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nswitch ",
                "\ncase ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.GO:
            return [
                # 함수 정의를 따라 분할
                "\nfunc ",
                "\nvar ",
                "\nconst ",
                "\ntype ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nfor ",
                "\nswitch ",
                "\ncase ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.JAVA:
            return [
                # 클래스 정의를 따라 분할
                "\nclass ",
                # 메서드 정의를 따라 분할
                "\npublic ",
                "\nprotected ",
                "\nprivate ",
                "\nstatic ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nswitch ",
                "\ncase ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.KOTLIN:
            return [
                # 클래스 정의를 따라 분할
                "\nclass ",
                # 메서드 정의를 따라 분할
                "\npublic ",
                "\nprotected ",
                "\nprivate ",
                "\ninternal ",
                "\ncompanion ",
                "\nfun ",
                "\nval ",
                "\nvar ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nwhen ",
                "\ncase ",
                "\nelse ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.JS:
            return [
                # 함수 정의를 따라 분할
                "\nfunction ",
                "\nconst ",
                "\nlet ",
                "\nvar ",
                "\nclass ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nswitch ",
                "\ncase ",
                "\ndefault ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.TS:
            return [
                "\nenum ",
                "\ninterface ",
                "\nnamespace ",
                "\ntype ",
                # 클래스 정의를 따라 분할
                "\nclass ",
                # 함수 정의를 따라 분할
                "\nfunction ",
                "\nconst ",
                "\nlet ",
                "\nvar ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nswitch ",
                "\ncase ",
                "\ndefault ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.PHP:
            return [
                # 함수 정의를 따라 분할
                "\nfunction ",
                # 클래스 정의를 따라 분할
                "\nclass ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nforeach ",
                "\nwhile ",
                "\ndo ",
                "\nswitch ",
                "\ncase ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.PROTO:
            return [
                # 메시지 정의를 따라 분할
                "\nmessage ",
                # 서비스 정의를 따라 분할
                "\nservice ",
                # enum 정의를 따라 분할
                "\nenum ",
                # option 정의를 따라 분할
                "\noption ",
                # import 문을 따라 분할
                "\nimport ",
                # syntax 선언을 따라 분할
                "\nsyntax ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.PYTHON:
            return [
                # 먼저 클래스 정의를 따라 분할을 시도합니다
                "\nclass ",
                "\ndef ",
                "\n\tdef ",
                # 이제 일반적인 줄 유형으로 분할합니다
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.RST:
            return [
                # 섹션 제목을 따라 분할
                "\n=+\n",
                "\n-+\n",
                "\n\\*+\n",
                # 지시어 마커를 따라 분할
                "\n\n.. *\n\n",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.RUBY:
            return [
                # 메서드 정의를 따라 분할
                "\ndef ",
                "\nclass ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nunless ",
                "\nwhile ",
                "\nfor ",
                "\ndo ",
                "\nbegin ",
                "\nrescue ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.ELIXIR:
            return [
                # 메서드 함수 및 모듈 정의를 따라 분할
                "\ndef ",
                "\ndefp ",
                "\ndefmodule ",
                "\ndefprotocol ",
                "\ndefmacro ",
                "\ndefmacrop ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nunless ",
                "\nwhile ",
                "\ncase ",
                "\ncond ",
                "\nwith ",
                "\nfor ",
                "\ndo ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.RUST:
            return [
                # 함수 정의를 따라 분할
                "\nfn ",
                "\nconst ",
                "\nlet ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nwhile ",
                "\nfor ",
                "\nloop ",
                "\nmatch ",
                "\nconst ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.SCALA:
            return [
                # 클래스 정의를 따라 분할
                "\nclass ",
                "\nobject ",
                # 메서드 정의를 따라 분할
                "\ndef ",
                "\nval ",
                "\nvar ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nmatch ",
                "\ncase ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.SWIFT:
            return [
                # 함수 정의를 따라 분할
                "\nfunc ",
                # 클래스 정의를 따라 분할
                "\nclass ",
                "\nstruct ",
                "\nenum ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\ndo ",
                "\nswitch ",
                "\ncase ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.MARKDOWN:
            return [
                # 먼저 Markdown 제목을 따라 분할을 시도합니다 (레벨 2부터 시작)
                "\n#{1,6} ",
                # 제목에 대한 대체 구문(아래)은 여기서 처리되지 않습니다
                # 제목 레벨 2
                # ---------------
                # 코드 블록 끝
                "```\n",
                # 수평선
                "\n\\*\\*\\*+\n",
                "\n---+\n",
                "\n___+\n",
                # 이 분할기는 ***, ---, 또는 ___의 *3개 이상*으로 정의된
                # 수평선을 처리하지 않습니다
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.LATEX:
            return [
                # 먼저 Latex 섹션을 따라 분할을 시도합니다
                "\n\\\\chapter{",
                "\n\\\\section{",
                "\n\\\\subsection{",
                "\n\\\\subsubsection{",
                # 이제 환경별로 분할합니다
                "\n\\\\begin{enumerate}",
                "\n\\\\begin{itemize}",
                "\n\\\\begin{description}",
                "\n\\\\begin{list}",
                "\n\\\\begin{quote}",
                "\n\\\\begin{quotation}",
                "\n\\\\begin{verse}",
                "\n\\\\begin{verbatim}",
                # 이제 수식 환경별로 분할합니다
                "\n\\\\begin{align}",
                "$$",
                "$",
                # 이제 일반적인 줄 유형으로 분할합니다
                " ",
                "",
            ]
        if language == Language.HTML:
            return [
                # 먼저 HTML 태그를 따라 분할을 시도합니다
                "<body",
                "<div",
                "<p",
                "<br",
                "<li",
                "<h1",
                "<h2",
                "<h3",
                "<h4",
                "<h5",
                "<h6",
                "<span",
                "<table",
                "<tr",
                "<td",
                "<th",
                "<ul",
                "<ol",
                "<header",
                "<footer",
                "<nav",
                # Head
                "<head",
                "<style",
                "<script",
                "<meta",
                "<title",
                "",
            ]
        if language == Language.CSHARP:
            return [
                "\ninterface ",
                "\nenum ",
                "\nimplements ",
                "\ndelegate ",
                "\nevent ",
                # 클래스 정의를 따라 분할
                "\nclass ",
                "\nabstract ",
                # 메서드 정의를 따라 분할
                "\npublic ",
                "\nprotected ",
                "\nprivate ",
                "\nstatic ",
                "\nreturn ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\ncontinue ",
                "\nfor ",
                "\nforeach ",
                "\nwhile ",
                "\nswitch ",
                "\nbreak ",
                "\ncase ",
                "\nelse ",
                # 예외별로 분할
                "\ntry ",
                "\nthrow ",
                "\nfinally ",
                "\ncatch ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.SOL:
            return [
                # 컴파일러 정보 정의를 따라 분할
                "\npragma ",
                "\nusing ",
                # 컨트랙트 정의를 따라 분할
                "\ncontract ",
                "\ninterface ",
                "\nlibrary ",
                # 메서드 정의를 따라 분할
                "\nconstructor ",
                "\ntype ",
                "\nfunction ",
                "\nevent ",
                "\nmodifier ",
                "\nerror ",
                "\nstruct ",
                "\nenum ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\ndo while ",
                "\nassembly ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.COBOL:
            return [
                # DIVISION을 따라 분할
                "\nIDENTIFICATION DIVISION.",
                "\nENVIRONMENT DIVISION.",
                "\nDATA DIVISION.",
                "\nPROCEDURE DIVISION.",
                # DATA DIVISION 내의 섹션을 따라 분할
                "\nWORKING-STORAGE SECTION.",
                "\nLINKAGE SECTION.",
                "\nFILE SECTION.",
                # PROCEDURE DIVISION 내의 섹션을 따라 분할
                "\nINPUT-OUTPUT SECTION.",
                # 단락 및 일반적인 문을 따라 분할
                "\nOPEN ",
                "\nCLOSE ",
                "\nREAD ",
                "\nWRITE ",
                "\nIF ",
                "\nELSE ",
                "\nMOVE ",
                "\nPERFORM ",
                "\nUNTIL ",
                "\nVARYING ",
                "\nACCEPT ",
                "\nDISPLAY ",
                "\nSTOP RUN.",
                # 일반적인 줄 유형으로 분할
                "\n",
                " ",
                "",
            ]
        if language == Language.LUA:
            return [
                # 변수 및 테이블 정의를 따라 분할
                "\nlocal ",
                # 함수 정의를 따라 분할
                "\nfunction ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nrepeat ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.HASKELL:
            return [
                # 함수 정의를 따라 분할
                "\nmain :: ",
                "\nmain = ",
                "\nlet ",
                "\nin ",
                "\ndo ",
                "\nwhere ",
                "\n:: ",
                "\n= ",
                # 타입 선언을 따라 분할
                "\ndata ",
                "\nnewtype ",
                "\ntype ",
                "\n:: ",
                # 모듈 선언을 따라 분할
                "\nmodule ",
                # import 문을 따라 분할
                "\nimport ",
                "\nqualified ",
                "\nimport qualified ",
                # 타입클래스 선언을 따라 분할
                "\nclass ",
                "\ninstance ",
                # case 표현식을 따라 분할
                "\ncase ",
                # 함수 정의의 가드를 따라 분할
                "\n| ",
                # 레코드 필드 선언을 따라 분할
                "\ndata ",
                "\n= {",
                "\n, ",
                # 일반적인 줄 유형으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.POWERSHELL:
            return [
                # 함수 정의를 따라 분할
                "\nfunction ",
                # 매개변수 선언을 따라 분할 (괄호 이스케이프)
                "\nparam ",
                # 제어 흐름 문을 따라 분할
                "\nif ",
                "\nforeach ",
                "\nfor ",
                "\nwhile ",
                "\nswitch ",
                # 클래스 정의를 따라 분할 (PowerShell 5.0 이상)
                "\nclass ",
                # try-catch-finally 블록을 따라 분할
                "\ntry ",
                "\ncatch ",
                "\nfinally ",
                # 일반 줄 및 빈 공백으로 분할
                "\n\n",
                "\n",
                " ",
                "",
            ]
        if language == Language.VISUALBASIC6:
            vis = r"(?:Public|Private|Friend|Global|Static)\s+"
            return [
                # 정의를 따라 분할
                rf"\n(?!End\s){vis}?Sub\s+",
                rf"\n(?!End\s){vis}?Function\s+",
                rf"\n(?!End\s){vis}?Property\s+(?:Get|Let|Set)\s+",
                rf"\n(?!End\s){vis}?Type\s+",
                rf"\n(?!End\s){vis}?Enum\s+",
                # 제어 흐름 문을 따라 분할
                r"\n(?!End\s)If\s+",
                r"\nElseIf\s+",
                r"\nElse\s+",
                r"\nSelect\s+Case\s+",
                r"\nCase\s+",
                r"\nFor\s+",
                r"\nDo\s+",
                r"\nWhile\s+",
                r"\nWith\s+",
                # 일반적인 줄 유형으로 분할
                r"\n\n",
                r"\n",
                " ",
                "",
            ]

        if language in Language._value2member_map_:
            msg = f"언어 {language}는 아직 구현되지 않았습니다!"
            raise ValueError(msg)
        msg = (
            f"언어 {language}는 지원되지 않습니다! {list(Language)} 중에서 선택하세요"
        )
        raise ValueError(msg)
