"""https://github.com/noahmorrison/chevron에서 수정됨.

MIT License.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
)

if TYPE_CHECKING:
    from typing import TypeAlias

logger = logging.getLogger(__name__)


Scopes: TypeAlias = list[Literal[False, 0] | Mapping[str, Any]]


# 전역 변수
_CURRENT_LINE = 1
_LAST_TAG_LINE = None


class ChevronError(SyntaxError):
    """Chevron 오류를 위한 사용자 정의 예외입니다."""


#
# 헬퍼 함수
#


def grab_literal(template: str, l_del: str) -> tuple[str, str]:
    """템플릿에서 리터럴을 파싱합니다.

    Args:
        template: 파싱할 템플릿.
        l_del: 왼쪽 구분자.

    Returns:
        리터럴과 템플릿.
    """
    global _CURRENT_LINE

    try:
        # 다음 태그를 찾아 템플릿을 이동합니다
        literal, template = template.split(l_del, 1)
        _CURRENT_LINE += literal.count("\n")

    # 템플릿에 더 이상 태그가 없나요?
    except ValueError:
        # 그러면 나머지 템플릿은 리터럴입니다
        return (template, "")

    return (literal, template)


def l_sa_check(
    template: str,  # noqa: ARG001
    literal: str,
    is_standalone: bool,  # noqa: FBT001
) -> bool:
    """태그가 독립형일 수 있는지 예비 검사를 수행합니다.

    Args:
        template: 템플릿. (사용되지 않음.)
        literal: 리터럴.
        is_standalone: 태그가 독립형인지 여부.

    Returns:
        태그가 독립형일 수 있는지 여부.
    """
    # 개행 문자가 있거나 이전 태그가 독립형인 경우
    if literal.find("\n") != -1 or is_standalone:
        padding = literal.rsplit("\n", maxsplit=1)[-1]

        # 마지막 개행 이후의 모든 문자가 공백인 경우
        # 다음 태그가 독립형일 수 있습니다
        # 그렇지 않으면 독립형이 될 수 없습니다
        return padding.isspace() or padding == ""
    return False


def r_sa_check(
    template: str,
    tag_type: str,
    is_standalone: bool,  # noqa: FBT001
) -> bool:
    """태그가 독립형일 수 있는지 최종 검사를 수행합니다.

    Args:
        template: 템플릿.
        tag_type: 태그의 타입.
        is_standalone: 태그가 독립형인지 여부.

    Returns:
        태그가 독립형일 수 있는지 여부.
    """
    # 독립형일 가능성이 있는 경우 오른쪽을 확인합니다
    if is_standalone and tag_type not in {"variable", "no escape"}:
        on_newline = template.split("\n", 1)

        # 우리 오른쪽에 있는 것들이 공백이면 우리는 독립형입니다
        return on_newline[0].isspace() or not on_newline[0]

    # 태그가 독립형이 될 수 없는 경우
    return False


def parse_tag(template: str, l_del: str, r_del: str) -> tuple[tuple[str, str], str]:
    """템플릿에서 태그를 파싱합니다.

    Args:
        template: 템플릿.
        l_del: 왼쪽 구분자.
        r_del: 오른쪽 구분자.

    Returns:
        태그와 템플릿.

    Raises:
        ChevronError: 태그가 닫히지 않은 경우.
        ChevronError: 구분자 설정 태그가 닫히지 않은 경우.
    """
    tag_types = {
        "!": "comment",
        "#": "section",
        "^": "inverted section",
        "/": "end",
        ">": "partial",
        "=": "set delimiter?",
        "{": "no escape?",
        "&": "no escape",
    }

    # 태그를 가져옵니다
    try:
        tag, template = template.split(r_del, 1)
    except ValueError as e:
        msg = f"{_CURRENT_LINE}번째 줄에 닫히지 않은 태그가 있습니다"
        raise ChevronError(msg) from e

    # 빈 태그를 확인합니다
    if not tag.strip():
        msg = f"{_CURRENT_LINE}번째 줄에 빈 태그가 있습니다"
        raise ChevronError(msg)

    # 첫 번째 문자의 타입 의미를 찾습니다
    tag_type = tag_types.get(tag[0], "variable")

    # 타입이 변수가 아닌 경우
    if tag_type != "variable":
        # 첫 번째 문자는 필요하지 않습니다
        tag = tag[1:]

    # 구분자 설정 태그일 가능성이 있는 경우
    if tag_type == "set delimiter?":
        # 실제로 그런지 다시 확인합니다
        if tag.endswith("="):
            tag_type = "set delimiter"
            # 등호를 제거합니다
            tag = tag[:-1]

        # 그렇지 않으면 오류를 발생시켜야 합니다
        else:
            msg = f"{_CURRENT_LINE}번째 줄에 닫히지 않은 구분자 설정 태그가 있습니다"
            raise ChevronError(msg)

    elif (
        # HTML 이스케이프 없음 태그일 가능성이 있는 경우
        tag_type == "no escape?"
        # 그리고 세 번째 중괄호가 있는 경우
        # (그리고 중괄호를 구분자로 사용하는 경우)
        and l_del == "{{"
        and r_del == "}}"
        and template.startswith("}")
    ):
        # 그러면 우리는 HTML 이스케이프 없음 태그입니다
        template = template[1:]
        tag_type = "no escape"

    # 키에서 공백을 제거하고 반환합니다
    return ((tag_type, tag.strip()), template)


#
# 메인 토큰화 함수
#


def tokenize(
    template: str, def_ldel: str = "{{", def_rdel: str = "}}"
) -> Iterator[tuple[str, str]]:
    """Mustache 템플릿을 토큰화합니다.

    파일과 유사한 객체를 사용하여 제너레이터 방식으로 Mustache 템플릿을 토큰화합니다.
    템플릿을 포함하는 문자열도 허용합니다.

    Args:
        template: 파일과 유사한 객체 또는 Mustache 템플릿 문자열
        def_ldel: 기본 왼쪽 구분자
            (사양 준수 Mustache의 경우 기본값 "{{")
        def_rdel: 기본 오른쪽 구분자
            (사양 준수 Mustache의 경우 기본값 "}}")

    Yields:
        (tag_type, tag_key) 형식의 Mustache 태그
        여기서 tag_type은 다음 중 하나입니다:

        * literal
        * section
        * inverted section
        * end
        * partial
        * no escape

        tag_key는 키이거나 리터럴 태그의 경우 리터럴 자체입니다.

    Raises:
        ChevronError: 템플릿에 구문 오류가 있는 경우.
    """
    global _CURRENT_LINE, _LAST_TAG_LINE
    _CURRENT_LINE = 1
    _LAST_TAG_LINE = None

    is_standalone = True
    open_sections = []
    l_del = def_ldel
    r_del = def_rdel

    while template:
        literal, template = grab_literal(template, l_del)

        # 템플릿이 완료된 경우
        if not template:
            # 리터럴을 yield하고 종료합니다
            yield ("literal", literal)
            break

        # 독립형일 수 있는지 첫 번째 검사를 수행합니다
        is_standalone = l_sa_check(template, literal, is_standalone)

        # 태그를 파싱합니다
        tag, template = parse_tag(template, l_del, r_del)
        tag_type, tag_key = tag

        # 특별한 태그 로직

        # 구분자 설정 태그인 경우
        if tag_type == "set delimiter":
            # 구분자를 가져와서 설정합니다
            dels = tag_key.strip().split(" ")
            l_del, r_del = dels[0], dels[-1]

        # 섹션 태그인 경우
        elif tag_type in {"section", "inverted section"}:
            # 새 섹션을 엽니다
            open_sections.append(tag_key)
            _LAST_TAG_LINE = _CURRENT_LINE

        # 종료 태그인 경우
        elif tag_type == "end":
            # 마지막으로 열린 섹션이
            # 우리와 동일한지 확인합니다
            try:
                last_section = open_sections.pop()
            except IndexError as e:
                msg = (
                    f'"{tag_key}" 태그를 닫으려고 시도했지만\n'
                    "열리지 않은 것 같습니다.\n"
                    f"{_CURRENT_LINE + 1}번째 줄"
                )
                raise ChevronError(msg) from e
            if tag_key != last_section:
                # 그렇지 않으면 오류를 발생시켜야 합니다
                msg = (
                    f'"{tag_key}" 태그를 닫으려고 시도했지만\n'
                    f'마지막으로 열린 태그는 "{last_section}"입니다\n'
                    f"{_CURRENT_LINE + 1}번째 줄"
                )
                raise ChevronError(msg)

        # 독립형인지 두 번째 검사를 수행합니다
        is_standalone = r_sa_check(template, tag_type, is_standalone)

        # 독립형인 경우
        if is_standalone:
            # 개행 문자 이전의 내용을 제거합니다
            template = template.split("\n", 1)[-1]

            # 부분 템플릿은 왼쪽의 공백을 유지해야 합니다
            if tag_type != "partial":
                # 하지만 다른 태그는 그렇지 않습니다
                literal = literal.rstrip(" ")

        # yield를 시작합니다
        # 빈 리터럴은 무시합니다
        if literal != "":
            yield ("literal", literal)

        # 주석과 구분자 설정은 무시합니다
        if tag_type not in {"comment", "set delimiter?"}:
            yield (tag_type, tag_key)

    # 완료되었을 때 열려있는 섹션이 있는 경우
    if open_sections:
        # 오류를 발생시켜야 합니다
        msg = (
            "예상치 못한 파일 끝\n"
            f'"{open_sections[-1]}" 태그가 닫히지 않았습니다\n'
            f"{_LAST_TAG_LINE}번째 줄에서 열렸습니다"
        )
        raise ChevronError(msg)


#
# 헬퍼 함수
#


def _html_escape(string: str) -> str:
    """다음 문자들이 이스케이프된 HTML 이스케이프 문자열을 반환합니다: `" & < >`."""
    html_codes = {
        '"': "&quot;",
        "<": "&lt;",
        ">": "&gt;",
    }

    # &는 먼저 처리되어야 합니다
    string = string.replace("&", "&amp;")
    for char, code in html_codes.items():
        string = string.replace(char, code)
    return string


def _get_key(
    key: str,
    scopes: Scopes,
    *,
    warn: bool,
    keep: bool,
    def_ldel: str,
    def_rdel: str,
) -> Any:
    """현재 스코프에서 키를 반환합니다."""
    # 키가 점인 경우
    if key == ".":
        # 현재 스코프를 반환합니다
        return scopes[0]

    # 스코프를 반복합니다
    for scope in scopes:
        try:
            # 거짓인 경우 빈 문자열을 반환하되, 두 가지 예외가 있습니다
            # 0은 0을 반환해야 하고, False는 False를 반환해야 합니다
            if scope in (0, False):
                return scope

            resolved_scope = scope
            # 점으로 구분된 모든 키에 대해
            for child in key.split("."):
                # 거짓인 경우 빈 문자열을 반환하되, 두 가지 예외가 있습니다
                # 0은 0을 반환해야 하고, False는 False를 반환해야 합니다
                if resolved_scope in (0, False):
                    return resolved_scope
                # 스코프로 이동합니다
                try:
                    # 서브스크립팅을 시도합니다 (일반 딕셔너리)
                    resolved_scope = cast("dict[str, Any]", resolved_scope)[child]
                except (TypeError, AttributeError):
                    try:
                        resolved_scope = getattr(resolved_scope, child)
                    except (TypeError, AttributeError):
                        # 리스트로 시도합니다
                        resolved_scope = resolved_scope[int(child)]  # type: ignore[index]

            try:
                # 사용자 정의 거짓 데이터 타입을 허용합니다
                # https://github.com/noahmorrison/chevron/issues/35
                if resolved_scope._CHEVRON_return_scope_when_falsy:  # type: ignore[union-attr] # noqa: SLF001
                    return resolved_scope
            except AttributeError:
                if resolved_scope in (0, False):
                    return resolved_scope
                return resolved_scope or ""
        except (AttributeError, KeyError, IndexError, ValueError):
            # 현재 스코프에서 키를 찾을 수 없습니다
            # 다음 패스에서 다시 시도합니다
            pass

    # 어떤 스코프에서도 키를 찾을 수 없습니다

    if warn:
        logger.warning("'%s' 키를 찾을 수 없습니다", key)

    if keep:
        return f"{def_ldel} {key} {def_rdel}"

    return ""


def _get_partial(name: str, partials_dict: Mapping[str, str]) -> str:
    """부분 템플릿을 로드합니다.

    Returns:
        부분 템플릿.
    """
    try:
        # 부분 템플릿이 딕셔너리에 있을 수 있습니다
        return partials_dict[name]
    except KeyError:
        return ""


#
# 메인 렌더링 함수
#
g_token_cache: dict[str, list[tuple[str, str]]] = {}

EMPTY_DICT: MappingProxyType[str, str] = MappingProxyType({})


def render(
    template: str | list[tuple[str, str]] = "",
    data: Mapping[str, Any] = EMPTY_DICT,
    partials_dict: Mapping[str, str] = EMPTY_DICT,
    padding: str = "",
    def_ldel: str = "{{",
    def_rdel: str = "}}",
    scopes: Scopes | None = None,
    warn: bool = False,  # noqa: FBT001,FBT002
    keep: bool = False,  # noqa: FBT001,FBT002
) -> str:
    """Mustache 템플릿을 렌더링합니다.

    데이터 스코프와 인라인 부분 템플릿 기능으로 Mustache 템플릿을 렌더링합니다.

    Args:
        template: 파일과 유사한 객체 또는 템플릿을 포함하는 문자열.
        data: 데이터 스코프가 포함된 Python 딕셔너리.
        partials_path: 부분 템플릿이 저장된 경로.
             None으로 설정하면 파일 시스템에서 부분 템플릿을 로드하지 않습니다
             (기본값은 '.').
        partials_ext: 파서가 찾을 확장자
            (기본값은 'mustache').
        partials_dict: 파일 시스템보다 먼저 부분 템플릿을 검색할 Python 딕셔너리.
             {'include': 'foo'}는 include.mustache라는 파일과 동일합니다
             (기본값은 {}).
        padding: 부분 템플릿 패딩용이며 사용하지 않아야 합니다
            (정말 원한다면 사용할 수 있음).
        def_ldel: 기본 왼쪽 구분자
             (사양 준수 Mustache의 경우 기본값 "{{").
        def_rdel: 기본 오른쪽 구분자
             (사양 준수 Mustache의 경우 기본값 "}}").
        scopes: get_key가 검색할 스코프 목록.
        warn: 템플릿 치환이 데이터에서 발견되지 않을 때 경고를 기록합니다.
        keep: 치환이 데이터에서 발견되지 않을 때 대체되지 않은 태그를 유지합니다.

    Returns:
        렌더링된 템플릿을 포함하는 문자열.
    """
    # 템플릿이 시퀀스이지만 문자열에서 파생되지 않은 경우
    if isinstance(template, Sequence) and not isinstance(template, str):
        # 토큰화할 필요가 없습니다
        # 하지만 제너레이터여야 합니다
        tokens: Iterator[tuple[str, str]] = (token for token in template)
    elif template in g_token_cache:
        tokens = (token for token in g_token_cache[template])
    else:
        # 그렇지 않으면 제너레이터를 만듭니다
        tokens = tokenize(template, def_ldel, def_rdel)

    output = ""

    if scopes is None:
        scopes = [data]

    # 토큰을 순회합니다
    for tag, key in tokens:
        # 현재 스코프를 설정합니다
        current_scope = scopes[0]

        # 종료 태그인 경우
        if tag == "end":
            # 최근 스코프를 제거합니다
            del scopes[0]

        # 현재 스코프가 거짓이고 유일한 스코프가 아닌 경우
        elif not current_scope and len(scopes) != 1:
            if tag in {"section", "inverted section"}:
                # 가장 최근 스코프를 거짓 값으로 설정합니다
                scopes.insert(0, False)

        # 리터럴 태그인 경우
        elif tag == "literal":
            # 키에 패딩을 추가하고 출력에 추가합니다
            output += key.replace("\n", "\n" + padding)

        # 변수 태그인 경우
        elif tag == "variable":
            # HTML 이스케이프된 키를 출력에 추가합니다
            thing = _get_key(
                key, scopes, warn=warn, keep=keep, def_ldel=def_ldel, def_rdel=def_rdel
            )
            if thing is True and key == ".":
                # 실수로 불리언으로 강제 변환된 경우
                # (반전된 태그가 이렇게 합니다)
                # 강제 변환되지 않은 객체를 가져옵니다 (스택의 다음 항목)
                thing = scopes[1]
            if not isinstance(thing, str):
                thing = str(thing)
            output += _html_escape(thing)

        # HTML 이스케이프 없음 태그인 경우
        elif tag == "no escape":
            # 키를 조회하고 추가합니다
            thing = _get_key(
                key, scopes, warn=warn, keep=keep, def_ldel=def_ldel, def_rdel=def_rdel
            )
            if not isinstance(thing, str):
                thing = str(thing)
            output += thing

        # 섹션 태그인 경우
        elif tag == "section":
            # 섹션의 스코프를 가져옵니다
            scope = _get_key(
                key, scopes, warn=warn, keep=keep, def_ldel=def_ldel, def_rdel=def_rdel
            )

            # 스코프가 호출 가능한 경우 (다음에 설명된 대로
            # https://mustache.github.io/mustache.5.html)
            if callable(scope):
                # 태그에서 템플릿 텍스트를 생성합니다
                text = ""
                tags: list[tuple[str, str]] = []
                for token in tokens:
                    if token == ("end", key):
                        break

                    tags.append(token)
                    tag_type, tag_key = token
                    if tag_type == "literal":
                        text += tag_key
                    elif tag_type == "no escape":
                        text += f"{def_ldel}& {tag_key} {def_rdel}"
                    else:
                        text += "{}{} {}{}".format(
                            def_ldel,
                            {
                                "comment": "!",
                                "section": "#",
                                "inverted section": "^",
                                "end": "/",
                                "partial": ">",
                                "set delimiter": "=",
                                "no escape": "&",
                                "variable": "",
                            }[tag_type],
                            tag_key,
                            def_rdel,
                        )

                g_token_cache[text] = tags

                rend = scope(
                    text,
                    lambda template, data=None: render(
                        template,
                        data={},
                        partials_dict=partials_dict,
                        padding=padding,
                        def_ldel=def_ldel,
                        def_rdel=def_rdel,
                        scopes=(data and [data, *scopes]) or scopes,
                        warn=warn,
                        keep=keep,
                    ),
                )

                output += rend

            # 스코프가 시퀀스, 반복자 또는 제너레이터이지만
            # 문자열에서 파생되지 않은 경우
            elif isinstance(scope, (Sequence, Iterator)) and not isinstance(scope, str):
                # 반복을 수행해야 합니다

                # 섹션 내부의 모든 태그를 수집합니다
                # (동일한 키를 가진 중첩된 종료 태그에 속지 마세요)
                # TODO: 여전히 엣지 케이스가 있는 것 같습니까?
                tags = []
                tags_with_same_key = 0
                for token in tokens:
                    if token == ("section", key):
                        tags_with_same_key += 1
                    if token == ("end", key):
                        tags_with_same_key -= 1
                        if tags_with_same_key < 0:
                            break
                    tags.append(token)

                # 스코프의 모든 항목에 대해
                for thing in scope:
                    # 가장 최근 스코프로 추가하고 렌더링합니다
                    new_scope = [thing, *scopes]
                    rend = render(
                        template=tags,
                        scopes=new_scope,
                        padding=padding,
                        partials_dict=partials_dict,
                        def_ldel=def_ldel,
                        def_rdel=def_rdel,
                        warn=warn,
                        keep=keep,
                    )

                    output += rend

            else:
                # 그렇지 않으면 스코프 섹션일 뿐입니다
                scopes.insert(0, scope)

        # 반전된 섹션인 경우
        elif tag == "inverted section":
            # 뒤집힌 스코프를 스코프에 추가합니다
            scope = _get_key(
                key, scopes, warn=warn, keep=keep, def_ldel=def_ldel, def_rdel=def_rdel
            )
            scopes.insert(0, cast("Literal[False]", not scope))

        # 부분 템플릿인 경우
        elif tag == "partial":
            # 부분 템플릿을 로드합니다
            partial = _get_partial(key, partials_dict)

            # 부분 템플릿에 추가할 패딩을 찾습니다
            left = output.rpartition("\n")[2]
            part_padding = padding
            if left.isspace():
                part_padding += left

            # 부분 템플릿을 렌더링합니다
            part_out = render(
                template=partial,
                partials_dict=partials_dict,
                def_ldel=def_ldel,
                def_rdel=def_rdel,
                padding=part_padding,
                scopes=scopes,
                warn=warn,
                keep=keep,
            )

            # 부분 템플릿이 들여쓰기된 경우
            if left.isspace():
                # 끝의 공백을 제거합니다
                part_out = part_out.rstrip(" \t")

            # 부분 템플릿의 출력을 출력에 추가합니다
            output += part_out

    return output
