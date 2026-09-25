"""Tensor API 호출을 내부 그래프 IR(Node)로 기록하는 최소 구조.

큰 그림에서 이 파일은 다음 단계에 해당한다.

Tensor API -> Node graph 기록 -> shape/type inference -> MLIR lowering

여기서 `Tensor`는 사용자가 만지는 API 핸들이고, `Node`는 컴파일러가 나중에
순회할 내부 IR이다. 지금 단계에서는 실제 숫자 계산을 하지 않고, "어떤 연산이
어떤 입력에서 만들어졌는가"만 기록한다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any, Literal

Shape = tuple[int, ...]
DataType = Literal["f32", "i32"]
Device = Literal["cpu"]
InputSpecs = dict[str, Shape]


@dataclass(frozen=True)
class Node:
    """그래프 IR의 실제 노드.

    ELI5로 말하면, `Node`는 계산 레시피의 한 줄이다. 예를 들어 `add` 노드는
    "왼쪽 입력과 오른쪽 입력을 더하라"는 기록이다. 값 자체를 저장하는 것이 아니라
    나중에 MLIR로 낮출 수 있는 구조를 저장한다.
    """

    id: int
    op: str
    inputs: tuple[Node, ...] = ()
    shape: Shape = ()
    dtype: DataType = "f32"
    device: Device = "cpu"
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Tensor:
    """사용자가 연산을 작성할 때 만지는 얇은 핸들.

    `Tensor`는 실제 데이터를 들고 즉시 계산하는 eager tensor가 아니다. 내부에
    `Node`를 하나 가리키고 있다가, `x + y`, `relu()` 같은 API 호출이 들어오면
    `NodeGraph`에 "새 Node를 만들고 다시 Tensor 핸들로 감싸 달라"고 요청한다.
    """

    graph: NodeGraph
    node: Node

    @property
    def shape(self) -> Shape:
        return self.node.shape

    @property
    def dtype(self) -> DataType:
        return self.node.dtype

    @property
    def device(self) -> Device:
        return self.node.device

    # Graph capture 진입점이다. Python이 `x + y`를 만나면 `Tensor.__add__`를
    # 호출하고, 우리는 실제 덧셈 대신 NodeGraph에 add 노드를 기록한다. 새로운
    # Python 연산자 문법을 지원하려면 이 근처에 dunder method를 추가한다.
    def __add__(self, other: Tensor | Real) -> Tensor:
        return self.graph.add(self, other)

    def __radd__(self, other: Real) -> Tensor:
        return self.graph.add(other, self)

    # 일반 메서드 호출도 graph capture 경로다. `(x + 1).relu()`는 Python이
    # 이 메서드를 호출하고, 아래 NodeGraph.relu가 relu 노드를 기록한다.
    def relu(self) -> Tensor:
        return self.graph.relu(self)


class NodeGraph:
    """연산 호출 순서대로 `Node`를 쌓는 그래프 컨테이너."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []

    def input(
        self,
        name: str,
        shape: Shape,
        dtype: DataType = "f32",
        device: Device = "cpu",
    ) -> Tensor:
        """외부에서 들어오는 입력 텐서를 그래프 시작 노드로 기록한다."""

        node = self._append_node(
            op="input",
            inputs=(),
            shape=shape,
            dtype=dtype,
            device=device,
            attrs={"name": name},
        )
        return Tensor(graph=self, node=node)

    def constant(
        self,
        value: Real,
        shape: Shape = (),
        dtype: DataType = "f32",
        device: Device = "cpu",
    ) -> Tensor:
        """상수 값을 그래프 노드로 기록한다.

        지금은 `x + 1` 같은 스칼라 상수 기록이 주 목적이다. 실제 메모리 버퍼나
        NumPy 배열은 아직 들고 있지 않고, MLIR lowering 때 쓸 값만 attrs에 둔다.
        """

        node = self._append_node(
            op="constant",
            inputs=(),
            shape=shape,
            dtype=dtype,
            device=device,
            attrs={"value": value},
        )
        return Tensor(graph=self, node=node)

    # -------------------------------------------------------------------------
    # Graph Capture용 fake 연산
    #
    # 이 아래 메서드들은 실제 숫자 계산을 하지 않는다. Tensor API 호출을 받아
    # 내부 Graph IR(Node)로 기록하는 역할만 한다. 새로운 연산을 추가할 때는
    # 보통 다음 항목을 함께 추가한다.
    #
    # 1. Tensor의 사용자 API 또는 dunder method
    # 2. NodeGraph의 fake 연산 기록 메서드
    # 3. interpreter의 reference 실행 규칙
    # 4. 나중 단계의 shape/dtype inference, MLIR lowering, optimization 규칙
    # -------------------------------------------------------------------------

    def add(self, lhs: Tensor | Real, rhs: Tensor | Real) -> Tensor:
        """덧셈 연산을 기록한다. 실제 덧셈 계산은 하지 않는다."""

        # 사용자는 `x + 1`처럼 Python 숫자를 섞어 쓸 수 있다. 그래프 IR에서는
        # 모든 입력이 Node여야 하므로 숫자는 즉시 constant Tensor로 감싼다.
        if not isinstance(lhs, Tensor):
            lhs = self.constant(lhs)
        if not isinstance(rhs, Tensor):
            rhs = self.constant(rhs)

        self._require_same_graph(lhs)
        self._require_same_graph(rhs)

        # 지금은 M1 범위라 최소 shape 규칙만 검사한다. dtype/device 호환성,
        # 더 넓은 broadcasting, 연산별 타입 제약은 M2의 shape/dtype inference에서
        # 별도 규칙으로 확장한다.
        result_shape = _select_elementwise_shape(lhs.shape, rhs.shape)

        node = self._append_node(
            op="add",
            inputs=(lhs.node, rhs.node),
            shape=result_shape,
            dtype=lhs.dtype,
            device=lhs.device,
            attrs={},
        )
        return Tensor(graph=self, node=node)

    def relu(self, value: Tensor) -> Tensor:
        """ReLU 연산을 기록한다. 음수를 0으로 바꾸는 계산은 나중 실행 단계에서 한다."""

        self._require_same_graph(value)
        node = self._append_node(
            op="relu",
            inputs=(value.node,),
            shape=value.shape,
            dtype=value.dtype,
            device=value.device,
            attrs={},
        )
        return Tensor(graph=self, node=node)

    def _append_node(
        self,
        op: str,
        inputs: tuple[Node, ...],
        shape: Shape,
        dtype: DataType,
        device: Device,
        attrs: dict[str, Any],
    ) -> Tensor:
        node = Node(
            id=len(self.nodes),
            op=op,
            inputs=inputs,
            shape=shape,
            dtype=dtype,
            device=device,
            attrs=attrs,
        )
        self.nodes.append(node)
        return node

    def _require_same_graph(self, value: Tensor) -> None:
        if value.graph is not self:
            raise ValueError("Cannot combine tensors from different graphs.")

    def pretty(self) -> str:
        """디버깅용으로 그래프를 사람이 읽기 쉬운 한 줄 IR 목록으로 출력한다."""

        return "\n".join(_format_node(node) for node in self.nodes)

    def save_image(self, path: str | Path) -> None:
        """NetworkX와 matplotlib으로 그래프 이미지를 PNG 등으로 저장한다."""

        import matplotlib
        import networkx as nx

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        graph = nx.DiGraph()
        for node in self.nodes:
            graph.add_node(node.id, label=_node_label(node))
            for input_node in node.inputs:
                graph.add_edge(input_node.id, node.id)

        positions = nx.spring_layout(graph, seed=0)
        labels = nx.get_node_attributes(graph, "label")
        plt.figure(figsize=(max(4, len(self.nodes) * 1.5), 3))
        nx.draw(
            graph,
            positions,
            labels=labels,
            with_labels=True,
            node_color="#f8fafc",
            edgecolors="#334155",
            node_size=2400,
            font_size=8,
            arrows=True,
        )
        plt.savefig(path)
        plt.close()


def _select_elementwise_shape(lhs: Shape, rhs: Shape) -> Shape:
    """최소 elementwise shape 규칙.

    M2에서 제대로 된 broadcasting/shape inference를 만들 예정이므로 지금은
    "같은 shape끼리 더하기"와 "스칼라 상수 더하기"만 허용한다.
    """

    if lhs == rhs:
        return lhs
    if lhs == ():
        return rhs
    if rhs == ():
        return lhs
    raise ValueError(f"Incompatible elementwise shapes: {lhs} and {rhs}")


def _format_node(node: Node) -> str:
    inputs = ", ".join(f"%{input_node.id}" for input_node in node.inputs)
    input_text = f" {inputs}" if inputs else ""
    attrs = _format_attrs(node)
    attr_text = f" {attrs}" if attrs else ""
    return (
        f"%{node.id} = {node.op}{input_text}{attr_text} "
        f"shape={node.shape} dtype={node.dtype} device={node.device}"
    )


def _format_attrs(node: Node) -> str:
    if node.op == "input":
        return f"name={node.attrs['name']}"
    if node.op == "constant":
        return f"value={node.attrs['value']}"
    return ""


def _node_label(node: Node) -> str:
    if node.op == "input":
        return f"%{node.id}\\ninput {node.attrs['name']}"
    if node.op == "constant":
        return f"%{node.id}\\nconstant {node.attrs['value']}"
    return f"%{node.id}\\n{node.op}"


def trace(fn: Callable[..., Tensor], input_specs: InputSpecs) -> tuple[NodeGraph, Tensor]:
    """함수를 fake Tensor로 실행해서 NodeGraph만 기록한다.

    PyTorch Dynamo/FakeTensor 비유로 보면, 실제 숫자 배열 대신 shape만 가진
    `Tensor`를 함수 인자로 넣고 한 번 실행한다. 그러면 Python 연산자 오버로드가
    실제 계산 대신 `Node`를 쌓는다.
    """

    graph = NodeGraph()
    inputs = {name: graph.input(name, shape) for name, shape in input_specs.items()}
    output = fn(**inputs)
    if output.graph is not graph:
        raise ValueError("Traced function returned a tensor from a different graph.")
    return graph, output
