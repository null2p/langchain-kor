"""상태 그래프를 PNG 파일로 그리는 헬퍼 클래스."""

from typing import Any

from langchain_core.runnables.graph import Graph, LabelsDict

try:
    import pygraphviz as pgv  # type: ignore[import-not-found]

    _HAS_PYGRAPHVIZ = True
except ImportError:
    _HAS_PYGRAPHVIZ = False


class PngDrawer:
    """상태 그래프를 PNG 파일로 그리는 헬퍼 클래스.

    `graphviz`와 `pygraphviz`가 설치되어 있어야 합니다.

    Example:
        ```python
        drawer = PngDrawer()
        drawer.draw(state_graph, "graph.png")
        ```
    """

    def __init__(
        self, fontname: str | None = None, labels: LabelsDict | None = None
    ) -> None:
        """PNG 드로어를 초기화합니다.

        Args:
            fontname: 레이블에 사용할 폰트. 기본값은 "arial"입니다.
            labels: 레이블 재정의 딕셔너리. 딕셔너리는
                다음 형식을 가져야 합니다:
                {
                    "nodes": {
                        "node1": "CustomLabel1",
                        "node2": "CustomLabel2",
                        "__end__": "End Node"
                    },
                    "edges": {
                        "continue": "ContinueLabel",
                        "end": "EndLabel"
                    }
                }
                키는 원래 레이블이고, 값은 새 레이블입니다.

        """
        self.fontname = fontname or "arial"
        self.labels = labels or LabelsDict(nodes={}, edges={})

    def get_node_label(self, label: str) -> str:
        """노드에 사용할 레이블을 반환합니다.

        Args:
            label: 원래 레이블.

        Returns:
            새 레이블.
        """
        label = self.labels.get("nodes", {}).get(label, label)
        return f"<<B>{label}</B>>"

    def get_edge_label(self, label: str) -> str:
        """엣지에 사용할 레이블을 반환합니다.

        Args:
            label: 원래 레이블.

        Returns:
            새 레이블.
        """
        label = self.labels.get("edges", {}).get(label, label)
        return f"<<U>{label}</U>>"

    def add_node(self, viz: Any, node: str) -> None:
        """그래프에 노드를 추가합니다.

        Args:
            viz: graphviz 객체.
            node: 추가할 노드.
        """
        viz.add_node(
            node,
            label=self.get_node_label(node),
            style="filled",
            fillcolor="yellow",
            fontsize=15,
            fontname=self.fontname,
        )

    def add_edge(
        self,
        viz: Any,
        source: str,
        target: str,
        label: str | None = None,
        conditional: bool = False,  # noqa: FBT001,FBT002
    ) -> None:
        """그래프에 엣지를 추가합니다.

        Args:
            viz: graphviz 객체.
            source: 소스 노드.
            target: 타겟 노드.
            label: 엣지의 레이블.
            conditional: 엣지가 조건부인지 여부.
        """
        viz.add_edge(
            source,
            target,
            label=self.get_edge_label(label) if label else "",
            fontsize=12,
            fontname=self.fontname,
            style="dotted" if conditional else "solid",
        )

    def draw(self, graph: Graph, output_path: str | None = None) -> bytes | None:
        """주어진 상태 그래프를 PNG 파일로 그립니다.

        `graphviz`와 `pygraphviz`가 설치되어 있어야 합니다.

        Args:
            graph: 그릴 그래프
            output_path: PNG를 저장할 경로. `None`인 경우 PNG 바이트가 반환됩니다.

        Raises:
            ImportError: `pygraphviz`가 설치되지 않은 경우.

        Returns:
            `output_path`가 None인 경우 PNG 바이트, 그렇지 않으면 None.
        """
        if not _HAS_PYGRAPHVIZ:
            msg = "Install pygraphviz to draw graphs: `pip install pygraphviz`."
            raise ImportError(msg)

        # Create a directed graph
        viz = pgv.AGraph(directed=True, nodesep=0.9, ranksep=1.0)

        # Add nodes, conditional edges, and edges to the graph
        self.add_nodes(viz, graph)
        self.add_edges(viz, graph)

        # Update entrypoint and END styles
        self.update_styles(viz, graph)

        # Save the graph as PNG
        try:
            return viz.draw(output_path, format="png", prog="dot")
        finally:
            viz.close()

    def add_nodes(self, viz: Any, graph: Graph) -> None:
        """그래프에 노드를 추가합니다.

        Args:
            viz: graphviz 객체.
            graph: 그릴 그래프.
        """
        for node in graph.nodes:
            self.add_node(viz, node)

    def add_edges(self, viz: Any, graph: Graph) -> None:
        """그래프에 엣지를 추가합니다.

        Args:
            viz: graphviz 객체.
            graph: 그릴 그래프.
        """
        for start, end, data, cond in graph.edges:
            self.add_edge(
                viz, start, end, str(data) if data is not None else None, cond
            )

    def update_styles(self, viz: Any, graph: Graph) -> None:
        """진입점과 END 노드의 스타일을 업데이트합니다.

        Args:
            viz: graphviz 객체.
            graph: 그릴 그래프.
        """
        if first := graph.first_node():
            viz.get_node(first.id).attr.update(fillcolor="lightblue")
        if last := graph.last_node():
            viz.get_node(last.id).attr.update(fillcolor="orange")
