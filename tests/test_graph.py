from __future__ import annotations

from tiny_tensor_compiler.graph import NodeGraph


def test_tensor_operations_record_nodes_without_eager_values() -> None:
    graph = NodeGraph()

    x = graph.input("x", shape=(2, 2))
    y = (x + 1).relu()

    assert [node.op for node in graph.nodes] == ["input", "constant", "add", "relu"]
    assert y.shape == (2, 2)
    assert y.dtype == "f32"
    assert y.device == "cpu"
    assert not hasattr(y, "value")


def test_recorded_nodes_keep_input_edges_for_graph_ir() -> None:
    graph = NodeGraph()

    x = graph.input("x", shape=(2, 2))
    bias = graph.input("bias", shape=(2, 2))
    y = (x + bias).relu()

    add_node = graph.nodes[2]
    relu_node = graph.nodes[3]

    assert add_node.op == "add"
    assert add_node.inputs == (x.node, bias.node)
    assert relu_node.op == "relu"
    assert relu_node.inputs == (add_node,)
    assert y.node is relu_node


def test_shared_tensor_reuses_the_same_node_reference() -> None:
    graph = NodeGraph()

    x = graph.input("x", shape=(2, 2))
    shared = x + x
    y = shared.relu() + shared

    final_add = y.node

    assert [node.op for node in graph.nodes] == ["input", "add", "relu", "add"]
    assert final_add.inputs == (graph.nodes[2], shared.node)
