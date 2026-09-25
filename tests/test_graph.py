from __future__ import annotations

from pathlib import Path

from tiny_tensor_compiler.graph import NodeGraph, trace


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


def test_trace_runs_function_with_fake_tensors_and_returns_graph() -> None:
    def model(x):
        return (x + 1).relu()

    graph, output = trace(model, {"x": (2, 2)})

    assert [node.op for node in graph.nodes] == ["input", "constant", "add", "relu"]
    assert output.node is graph.nodes[-1]
    assert output.shape == (2, 2)


def test_trace_supports_multiple_inputs() -> None:
    def model(x, bias):
        return (x + bias).relu()

    graph, output = trace(model, {"x": (2, 2), "bias": (2, 2)})

    assert [node.attrs.get("name") for node in graph.nodes[:2]] == ["x", "bias"]
    assert [node.op for node in graph.nodes] == ["input", "input", "add", "relu"]
    assert output.node.inputs == (graph.nodes[2],)


def test_pretty_formats_graph_for_debugging() -> None:
    graph, _ = trace(lambda x: (x + 1).relu(), {"x": (2, 2)})

    assert graph.pretty() == (
        "%0 = input name=x shape=(2, 2) dtype=f32 device=cpu\n"
        "%1 = constant value=1 shape=() dtype=f32 device=cpu\n"
        "%2 = add %0, %1 shape=(2, 2) dtype=f32 device=cpu\n"
        "%3 = relu %2 shape=(2, 2) dtype=f32 device=cpu"
    )


def test_save_image_writes_networkx_graph_png(tmp_path: Path) -> None:
    graph, _ = trace(lambda x: (x + 1).relu(), {"x": (2, 2)})
    output_path = tmp_path / "graph.png"

    graph.save_image(output_path)

    assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
