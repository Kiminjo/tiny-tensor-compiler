"""Graph IR 위에서 실행하는 작은 정적 분석들.

큰 그림에서 이 파일은 최적화 직전 단계에 해당한다.

Tensor API -> Node graph -> shape/type inference -> analysis -> optimization -> MLIR

지금은 fusion의 첫 안전 조건인 use-def 분석만 제공한다. 어떤 node가 만든 값을
어떤 node들이 소비하는지 세면, 중간 buffer를 없애도 되는 단일 소비자 경로를
보수적으로 찾을 수 있다.
"""

from __future__ import annotations

from tiny_tensor_compiler.graph import Node, NodeGraph


def consumer_map(graph: NodeGraph) -> dict[int, list[Node]]:
    """각 node id가 어떤 consumer node들에게 쓰이는지 계산한다.

    ELI5로 말하면, 각 계산 결과마다 "이 값을 가져다 쓴 다음 계산들" 목록을 만든다.
    이 목록의 길이가 1이면 fusion 후보로 보기 쉽고, 2 이상이면 함부로 지우기 어렵다.
    """

    consumers = {node.id: [] for node in graph.nodes}
    for node in graph.nodes:
        for input_node in node.inputs:
            consumers[input_node.id].append(node)
    return consumers


def consumer_counts(graph: NodeGraph) -> dict[int, int]:
    """각 node 결과가 몇 번 소비되는지 node id 기준으로 반환한다."""

    return {node_id: len(consumers) for node_id, consumers in consumer_map(graph).items()}


def format_use_def(graph: NodeGraph) -> str:
    """use-def 분석 결과를 MLIR/SSA 덤프에 가까운 블록형 텍스트로 만든다."""

    consumers = consumer_map(graph)
    lines = ["# Use-def analysis (MLIR-style)", ""]
    for node in graph.nodes:
        lines.extend(_format_use_def_block(node, consumers[node.id]))
        lines.append("")
    return "\n".join(lines) + "\n"


def format_use_def_node(graph: NodeGraph, node_id: int) -> str:
    """특정 node 하나의 use-def 블록만 발췌한다."""

    node_by_id = {node.id: node for node in graph.nodes}
    if node_id not in node_by_id:
        raise KeyError(f"unknown node id: {node_id}")

    lines = ["# Use-def excerpt (MLIR-style)", ""]
    lines.extend(_format_use_def_block(node_by_id[node_id], consumer_map(graph)[node_id]))
    return "\n".join(lines) + "\n"


def _format_use_def_block(node: Node, consumers: list[Node]) -> list[str]:
    lines = [_node_definition(node), "  users:"]
    if consumers:
        lines.extend(f"    {_node_definition(consumer)}" for consumer in consumers)
    else:
        lines.append("    <no users>")
    lines.append(f"  use_count = {len(consumers)}")
    return lines


def _node_definition(node: Node) -> str:
    input_text = ", ".join(f"%{input_node.id}" for input_node in node.inputs)
    call_text = f"({input_text})" if node.inputs else ""
    attr_text = _node_attrs(node)
    return f"%{node.id} = tt.{node.op}{call_text}{attr_text} : {_tensor_type(node)}"


def _node_attrs(node: Node) -> str:
    if node.op == "input":
        return f' {{name = "{node.attrs["name"]}"}}'
    if node.op == "constant":
        return f" {{value = {node.attrs['value']}}}"
    return ""


def _tensor_type(node: Node) -> str:
    if node.shape == ():
        return node.dtype
    dims = "x".join(str(dim) for dim in node.shape)
    return f"tensor<{dims}x{node.dtype}>"
