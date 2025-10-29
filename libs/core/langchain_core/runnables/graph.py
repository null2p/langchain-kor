"""Runnable에서 사용되는 그래프입니다."""

from __future__ import annotations

import inspect
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Protocol,
    TypedDict,
    overload,
)
from uuid import UUID, uuid4

from langchain_core.load.serializable import to_json_not_implemented
from langchain_core.runnables.base import Runnable, RunnableSerializable
from langchain_core.utils.pydantic import _IgnoreUnserializable, is_basemodel_subclass

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import BaseModel

    from langchain_core.runnables.base import Runnable as RunnableType


class Stringifiable(Protocol):
    """문자열로 변환할 수 있는 객체를 위한 프로토콜입니다."""

    def __str__(self) -> str:
        """객체를 문자열로 변환합니다."""


class LabelsDict(TypedDict):
    """그래프의 노드와 엣지에 대한 레이블 딕셔너리입니다."""

    nodes: dict[str, str]
    """노드에 대한 레이블입니다."""
    edges: dict[str, str]
    """엣지에 대한 레이블입니다."""


def is_uuid(value: str) -> bool:
    """문자열이 유효한 UUID인지 확인합니다.

    Args:
        value: 확인할 문자열입니다.

    Returns:
        문자열이 유효한 UUID이면 `True`, 그렇지 않으면 `False`를 반환합니다.
    """
    try:
        UUID(value)
    except ValueError:
        return False
    return True


class Edge(NamedTuple):
    """그래프의 엣지입니다."""

    source: str
    """출발 노드 ID입니다."""
    target: str
    """도착 노드 ID입니다."""
    data: Stringifiable | None = None
    """엣지와 연관된 선택적 데이터입니다."""
    conditional: bool = False
    """엣지가 조건부인지 여부입니다."""

    def copy(self, *, source: str | None = None, target: str | None = None) -> Edge:
        """선택적으로 새로운 출발 노드와 도착 노드를 가진 엣지의 복사본을 반환합니다.

        Args:
            source: 새로운 출발 노드 ID입니다.
            target: 새로운 도착 노드 ID입니다.

        Returns:
            새로운 출발 노드와 도착 노드를 가진 엣지의 복사본입니다.
        """
        return Edge(
            source=source or self.source,
            target=target or self.target,
            data=self.data,
            conditional=self.conditional,
        )


class Node(NamedTuple):
    """그래프의 노드입니다."""

    id: str
    """노드의 고유 식별자입니다."""
    name: str
    """노드의 이름입니다."""
    data: type[BaseModel] | RunnableType | None
    """노드의 데이터입니다."""
    metadata: dict[str, Any] | None
    """노드에 대한 선택적 메타데이터입니다."""

    def copy(
        self,
        *,
        id: str | None = None,
        name: str | None = None,
    ) -> Node:
        """선택적으로 새로운 ID와 이름을 가진 노드의 복사본을 반환합니다.

        Args:
            id: 새로운 노드 ID입니다.
            name: 새로운 노드 이름입니다.

        Returns:
            새로운 ID와 이름을 가진 노드의 복사본입니다.
        """
        return Node(
            id=id or self.id,
            name=name or self.name,
            data=self.data,
            metadata=self.metadata,
        )


class Branch(NamedTuple):
    """그래프의 분기입니다."""

    condition: Callable[..., str]
    """조건의 문자열 표현을 반환하는 호출 가능 객체입니다."""
    ends: dict[str, str] | None
    """분기의 종료 노드 ID에 대한 선택적 딕셔너리입니다."""


class CurveStyle(Enum):
    """Mermaid에서 지원하는 다양한 곡선 스타일에 대한 열거형입니다."""

    BASIS = "basis"
    BUMP_X = "bumpX"
    BUMP_Y = "bumpY"
    CARDINAL = "cardinal"
    CATMULL_ROM = "catmullRom"
    LINEAR = "linear"
    MONOTONE_X = "monotoneX"
    MONOTONE_Y = "monotoneY"
    NATURAL = "natural"
    STEP = "step"
    STEP_AFTER = "stepAfter"
    STEP_BEFORE = "stepBefore"


@dataclass
class NodeStyles:
    """다양한 노드 유형에 대한 16진수 색상 코드의 스키마입니다.

    Args:
        default: 기본 색상 코드입니다.
        first: 첫 번째 노드의 색상 코드입니다.
        last: 마지막 노드의 색상 코드입니다.
    """

    default: str = "fill:#f2f0ff,line-height:1.2"
    first: str = "fill-opacity:0"
    last: str = "fill:#bfb6fc"


class MermaidDrawMethod(Enum):
    """Mermaid에서 지원하는 다양한 그리기 방법에 대한 열거형입니다."""

    PYPPETEER = "pyppeteer"
    """Pyppeteer를 사용하여 그래프를 렌더링합니다."""
    API = "api"
    """Mermaid.INK API를 사용하여 그래프를 렌더링합니다."""


def node_data_str(
    id: str,
    data: type[BaseModel] | RunnableType | None,
) -> str:
    """노드의 데이터를 문자열로 변환합니다.

    Args:
        id: 노드 ID입니다.
        data: 노드 데이터입니다.

    Returns:
        데이터의 문자열 표현입니다.
    """
    if not is_uuid(id) or data is None:
        return id
    data_str = data.get_name() if isinstance(data, Runnable) else data.__name__
    return data_str if not data_str.startswith("Runnable") else data_str[8:]


def node_data_json(
    node: Node, *, with_schemas: bool = False
) -> dict[str, str | dict[str, Any]]:
    """노드의 데이터를 JSON 직렬화 가능한 형식으로 변환합니다.

    Args:
        node: 변환할 `Node`입니다.
        with_schemas: 데이터가 Pydantic 모델인 경우 스키마를 포함할지 여부입니다.

    Returns:
        데이터의 타입과 데이터 자체를 포함하는 딕셔너리입니다.
    """
    if node.data is None:
        json: dict[str, Any] = {}
    elif isinstance(node.data, RunnableSerializable):
        json = {
            "type": "runnable",
            "data": {
                "id": node.data.lc_id(),
                "name": node_data_str(node.id, node.data),
            },
        }
    elif isinstance(node.data, Runnable):
        json = {
            "type": "runnable",
            "data": {
                "id": to_json_not_implemented(node.data)["id"],
                "name": node_data_str(node.id, node.data),
            },
        }
    elif inspect.isclass(node.data) and is_basemodel_subclass(node.data):
        json = (
            {
                "type": "schema",
                "data": node.data.model_json_schema(
                    schema_generator=_IgnoreUnserializable
                ),
            }
            if with_schemas
            else {
                "type": "schema",
                "data": node_data_str(node.id, node.data),
            }
        )
    else:
        json = {
            "type": "unknown",
            "data": node_data_str(node.id, node.data),
        }
    if node.metadata is not None:
        json["metadata"] = node.metadata
    return json


@dataclass
class Graph:
    """노드와 엣지로 구성된 그래프입니다.

    Args:
        nodes: 그래프의 노드 딕셔너리입니다. 기본값은 빈 딕셔너리입니다.
        edges: 그래프의 엣지 리스트입니다. 기본값은 빈 리스트입니다.
    """

    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)

    def to_json(self, *, with_schemas: bool = False) -> dict[str, list[dict[str, Any]]]:
        """그래프를 JSON 직렬화 가능한 형식으로 변환합니다.

        Args:
            with_schemas: 노드가 Pydantic 모델인 경우 스키마를 포함할지 여부입니다.

        Returns:
            그래프의 노드와 엣지를 포함하는 딕셔너리입니다.
        """
        stable_node_ids = {
            node.id: i if is_uuid(node.id) else node.id
            for i, node in enumerate(self.nodes.values())
        }
        edges: list[dict[str, Any]] = []
        for edge in self.edges:
            edge_dict = {
                "source": stable_node_ids[edge.source],
                "target": stable_node_ids[edge.target],
            }
            if edge.data is not None:
                edge_dict["data"] = edge.data  # type: ignore[assignment]
            if edge.conditional:
                edge_dict["conditional"] = True
            edges.append(edge_dict)

        return {
            "nodes": [
                {
                    "id": stable_node_ids[node.id],
                    **node_data_json(node, with_schemas=with_schemas),
                }
                for node in self.nodes.values()
            ],
            "edges": edges,
        }

    def __bool__(self) -> bool:
        """그래프에 노드가 있는지 여부를 반환합니다."""
        return bool(self.nodes)

    def next_id(self) -> str:
        """그래프에 노드를 추가하는 데 사용할 수 있는 새로운 고유 노드 식별자를 반환합니다."""
        return uuid4().hex

    def add_node(
        self,
        data: type[BaseModel] | RunnableType | None,
        id: str | None = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Node:
        """그래프에 노드를 추가하고 반환합니다.

        Args:
            data: 노드의 데이터입니다.
            id: 노드의 ID입니다.
            metadata: 노드에 대한 선택적 메타데이터입니다.

        Returns:
            그래프에 추가된 노드입니다.

        Raises:
            ValueError: 동일한 ID를 가진 노드가 이미 존재하는 경우 발생합니다.
        """
        if id is not None and id in self.nodes:
            msg = f"Node with id {id} already exists"
            raise ValueError(msg)
        id_ = id or self.next_id()
        node = Node(id=id_, data=data, metadata=metadata, name=node_data_str(id_, data))
        self.nodes[node.id] = node
        return node

    def remove_node(self, node: Node) -> None:
        """그래프에서 노드와 연결된 모든 엣지를 제거합니다.

        Args:
            node: 제거할 노드입니다.
        """
        self.nodes.pop(node.id)
        self.edges = [
            edge for edge in self.edges if node.id not in {edge.source, edge.target}
        ]

    def add_edge(
        self,
        source: Node,
        target: Node,
        data: Stringifiable | None = None,
        conditional: bool = False,  # noqa: FBT001,FBT002
    ) -> Edge:
        """그래프에 엣지를 추가하고 반환합니다.

        Args:
            source: 엣지의 출발 노드입니다.
            target: 엣지의 도착 노드입니다.
            data: 엣지와 연관된 선택적 데이터입니다.
            conditional: 엣지가 조건부인지 여부입니다.

        Returns:
            그래프에 추가된 엣지입니다.

        Raises:
            ValueError: 출발 노드 또는 도착 노드가 그래프에 없는 경우 발생합니다.
        """
        if source.id not in self.nodes:
            msg = f"Source node {source.id} not in graph"
            raise ValueError(msg)
        if target.id not in self.nodes:
            msg = f"Target node {target.id} not in graph"
            raise ValueError(msg)
        edge = Edge(
            source=source.id, target=target.id, data=data, conditional=conditional
        )
        self.edges.append(edge)
        return edge

    def extend(
        self, graph: Graph, *, prefix: str = ""
    ) -> tuple[Node | None, Node | None]:
        """다른 그래프의 모든 노드와 엣지를 추가합니다.

        이 메서드는 중복을 확인하지 않으며 그래프를 연결하지도 않습니다.

        Args:
            graph: 추가할 그래프입니다.
            prefix: 노드 ID에 추가할 접두사입니다.

        Returns:
            하위 그래프의 첫 번째 노드와 마지막 노드의 튜플입니다.
        """
        if all(is_uuid(node.id) for node in graph.nodes.values()):
            prefix = ""

        def prefixed(id_: str) -> str:
            return f"{prefix}:{id_}" if prefix else id_

        # prefix each node
        self.nodes.update(
            {prefixed(k): v.copy(id=prefixed(k)) for k, v in graph.nodes.items()}
        )
        # prefix each edge's source and target
        self.edges.extend(
            [
                edge.copy(source=prefixed(edge.source), target=prefixed(edge.target))
                for edge in graph.edges
            ]
        )
        # return (prefixed) first and last nodes of the subgraph
        first, last = graph.first_node(), graph.last_node()
        return (
            first.copy(id=prefixed(first.id)) if first else None,
            last.copy(id=prefixed(last.id)) if last else None,
        )

    def reid(self) -> Graph:
        """모든 노드가 재식별된 새로운 그래프를 반환합니다.

        가능한 경우 고유하고 읽기 쉬운 이름을 사용합니다.
        """
        node_name_to_ids = defaultdict(list)
        for node in self.nodes.values():
            node_name_to_ids[node.name].append(node.id)

        unique_labels = {
            node_id: node_name if len(node_ids) == 1 else f"{node_name}_{i + 1}"
            for node_name, node_ids in node_name_to_ids.items()
            for i, node_id in enumerate(node_ids)
        }

        def _get_node_id(node_id: str) -> str:
            label = unique_labels[node_id]
            if is_uuid(node_id):
                return label
            return node_id

        return Graph(
            nodes={
                _get_node_id(id_): node.copy(id=_get_node_id(id_))
                for id_, node in self.nodes.items()
            },
            edges=[
                edge.copy(
                    source=_get_node_id(edge.source),
                    target=_get_node_id(edge.target),
                )
                for edge in self.edges
            ],
        )

    def first_node(self) -> Node | None:
        """어떤 엣지의 도착 노드도 아닌 단일 노드를 찾습니다.

        해당 노드가 없거나 여러 개인 경우 `None`을 반환합니다.
        그래프를 그릴 때 이 노드가 시작점이 됩니다.

        Returns:
            첫 번째 노드이거나, 해당 노드가 없거나 여러 후보가 있는 경우 None입니다.
        """
        return _first_node(self)

    def last_node(self) -> Node | None:
        """어떤 엣지의 출발 노드도 아닌 단일 노드를 찾습니다.

        해당 노드가 없거나 여러 개인 경우 `None`을 반환합니다.
        그래프를 그릴 때 이 노드가 도착점이 됩니다.

        Returns:
            마지막 노드이거나, 해당 노드가 없거나 여러 후보가 있는 경우 None입니다.
        """
        return _last_node(self)

    def trim_first_node(self) -> None:
        """첫 번째 노드가 존재하고 단일 나가는 엣지를 가진 경우 제거합니다.

        즉, 제거해도 그래프에 "첫 번째" 노드가 없어지지 않는 경우에만 제거합니다.
        """
        first_node = self.first_node()
        if (
            first_node
            and _first_node(self, exclude=[first_node.id])
            and len({e for e in self.edges if e.source == first_node.id}) == 1
        ):
            self.remove_node(first_node)

    def trim_last_node(self) -> None:
        """마지막 노드가 존재하고 단일 들어오는 엣지를 가진 경우 제거합니다.

        즉, 제거해도 그래프에 "마지막" 노드가 없어지지 않는 경우에만 제거합니다.
        """
        last_node = self.last_node()
        if (
            last_node
            and _last_node(self, exclude=[last_node.id])
            and len({e for e in self.edges if e.target == last_node.id}) == 1
        ):
            self.remove_node(last_node)

    def draw_ascii(self) -> str:
        """그래프를 ASCII 아트 문자열로 그립니다.

        Returns:
            ASCII 아트 문자열입니다.
        """
        # Import locally to prevent circular import
        from langchain_core.runnables.graph_ascii import draw_ascii  # noqa: PLC0415

        return draw_ascii(
            {node.id: node.name for node in self.nodes.values()},
            self.edges,
        )

    def print_ascii(self) -> None:
        """그래프를 ASCII 아트 문자열로 출력합니다."""
        print(self.draw_ascii())  # noqa: T201

    @overload
    def draw_png(
        self,
        output_file_path: str,
        fontname: str | None = None,
        labels: LabelsDict | None = None,
    ) -> None: ...

    @overload
    def draw_png(
        self,
        output_file_path: None,
        fontname: str | None = None,
        labels: LabelsDict | None = None,
    ) -> bytes: ...

    def draw_png(
        self,
        output_file_path: str | None = None,
        fontname: str | None = None,
        labels: LabelsDict | None = None,
    ) -> bytes | None:
        """그래프를 PNG 이미지로 그립니다.

        Args:
            output_file_path: 이미지를 저장할 경로입니다. `None`인 경우 이미지가 저장되지 않습니다.
            fontname: 사용할 폰트의 이름입니다.
            labels: 그래프의 노드와 엣지에 대한 선택적 레이블입니다. 기본값은 `None`입니다.

        Returns:
            output_file_path가 None인 경우 바이트로 된 PNG 이미지이고, 그렇지 않으면 None입니다.
        """
        # Import locally to prevent circular import
        from langchain_core.runnables.graph_png import PngDrawer  # noqa: PLC0415

        default_node_labels = {node.id: node.name for node in self.nodes.values()}

        return PngDrawer(
            fontname,
            LabelsDict(
                nodes={
                    **default_node_labels,
                    **(labels["nodes"] if labels is not None else {}),
                },
                edges=labels["edges"] if labels is not None else {},
            ),
        ).draw(self, output_file_path)

    def draw_mermaid(
        self,
        *,
        with_styles: bool = True,
        curve_style: CurveStyle = CurveStyle.LINEAR,
        node_colors: NodeStyles | None = None,
        wrap_label_n_words: int = 9,
        frontmatter_config: dict[str, Any] | None = None,
    ) -> str:
        """그래프를 Mermaid 구문 문자열로 그립니다.

        Args:
            with_styles: 구문에 스타일을 포함할지 여부입니다.
            curve_style: 엣지의 스타일입니다.
            node_colors: 노드의 색상입니다.
            wrap_label_n_words: 노드 레이블을 줄바꿈할 단어 수입니다.
            frontmatter_config: Mermaid 프론트매터 설정입니다.
                테마와 스타일을 사용자 정의하는 데 사용할 수 있습니다. YAML로 변환되어
                Mermaid 그래프의 시작 부분에 추가됩니다.

                자세한 내용은 https://mermaid.js.org/config/configuration.html을 참조하세요.

                예제 설정:

                ```python
                {
                    "config": {
                        "theme": "neutral",
                        "look": "handDrawn",
                        "themeVariables": {"primaryColor": "#e2e2e2"},
                    }
                }
                ```
        Returns:
            Mermaid 구문 문자열입니다.
        """
        # Import locally to prevent circular import
        from langchain_core.runnables.graph_mermaid import draw_mermaid  # noqa: PLC0415

        graph = self.reid()
        first_node = graph.first_node()
        last_node = graph.last_node()

        return draw_mermaid(
            nodes=graph.nodes,
            edges=graph.edges,
            first_node=first_node.id if first_node else None,
            last_node=last_node.id if last_node else None,
            with_styles=with_styles,
            curve_style=curve_style,
            node_styles=node_colors,
            wrap_label_n_words=wrap_label_n_words,
            frontmatter_config=frontmatter_config,
        )

    def draw_mermaid_png(
        self,
        *,
        curve_style: CurveStyle = CurveStyle.LINEAR,
        node_colors: NodeStyles | None = None,
        wrap_label_n_words: int = 9,
        output_file_path: str | None = None,
        draw_method: MermaidDrawMethod = MermaidDrawMethod.API,
        background_color: str = "white",
        padding: int = 10,
        max_retries: int = 1,
        retry_delay: float = 1.0,
        frontmatter_config: dict[str, Any] | None = None,
        base_url: str | None = None,
    ) -> bytes:
        """Mermaid를 사용하여 그래프를 PNG 이미지로 그립니다.

        Args:
            curve_style: 엣지의 스타일입니다.
            node_colors: 노드의 색상입니다.
            wrap_label_n_words: 노드 레이블을 줄바꿈할 단어 수입니다.
            output_file_path: 이미지를 저장할 경로입니다. `None`인 경우 이미지가 저장되지 않습니다.
            draw_method: 그래프를 그리는 데 사용할 방법입니다.
            background_color: 배경의 색상입니다.
            padding: 그래프 주변의 패딩입니다.
            max_retries: 최대 재시도 횟수입니다 (`MermaidDrawMethod.API`).
            retry_delay: 재시도 사이의 지연 시간입니다 (`MermaidDrawMethod.API`).
            frontmatter_config: Mermaid 프론트매터 설정입니다.
                테마와 스타일을 사용자 정의하는 데 사용할 수 있습니다. YAML로 변환되어
                Mermaid 그래프의 시작 부분에 추가됩니다.

                자세한 내용은 https://mermaid.js.org/config/configuration.html을 참조하세요.

                예제 설정:

                ```python
                {
                    "config": {
                        "theme": "neutral",
                        "look": "handDrawn",
                        "themeVariables": {"primaryColor": "#e2e2e2"},
                    }
                }
                ```
            base_url: API를 통한 렌더링을 위한 Mermaid 서버의 기본 URL입니다.


        Returns:
            바이트로 된 PNG 이미지입니다.

        """
        # Import locally to prevent circular import
        from langchain_core.runnables.graph_mermaid import (  # noqa: PLC0415
            draw_mermaid_png,
        )

        mermaid_syntax = self.draw_mermaid(
            curve_style=curve_style,
            node_colors=node_colors,
            wrap_label_n_words=wrap_label_n_words,
            frontmatter_config=frontmatter_config,
        )
        return draw_mermaid_png(
            mermaid_syntax=mermaid_syntax,
            output_file_path=output_file_path,
            draw_method=draw_method,
            background_color=background_color,
            padding=padding,
            max_retries=max_retries,
            retry_delay=retry_delay,
            base_url=base_url,
        )


def _first_node(graph: Graph, exclude: Sequence[str] = ()) -> Node | None:
    """어떤 엣지의 도착 노드도 아닌 단일 노드를 찾습니다.

    제외 리스트에 있는 ID를 가진 노드/출발점은 제외합니다.
    해당 노드가 없거나 여러 개인 경우 `None`을 반환합니다.
    그래프를 그릴 때 이 노드가 시작점이 됩니다.
    """
    targets = {edge.target for edge in graph.edges if edge.source not in exclude}
    found: list[Node] = [
        node
        for node in graph.nodes.values()
        if node.id not in exclude and node.id not in targets
    ]
    return found[0] if len(found) == 1 else None


def _last_node(graph: Graph, exclude: Sequence[str] = ()) -> Node | None:
    """어떤 엣지의 출발 노드도 아닌 단일 노드를 찾습니다.

    제외 리스트에 있는 ID를 가진 노드/도착점은 제외합니다.
    해당 노드가 없거나 여러 개인 경우 `None`을 반환합니다.
    그래프를 그릴 때 이 노드가 도착점이 됩니다.
    """
    sources = {edge.source for edge in graph.edges if edge.target not in exclude}
    found: list[Node] = [
        node
        for node in graph.nodes.values()
        if node.id not in exclude and node.id not in sources
    ]
    return found[0] if len(found) == 1 else None
