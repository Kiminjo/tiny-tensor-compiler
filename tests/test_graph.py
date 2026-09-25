from __future__ import annotations

from pathlib import Path

import pytest

from tiny_tensor_compiler.graph import NodeGraph, _node_label, _node_positions, trace


def test_tensor_operations_record_nodes_without_eager_values() -> None:
    # `x + 1`은 실제 값을 계산하지 않고 input/constant/add/relu 노드만 기록한다.
    graph = NodeGraph()

    x = graph.input("x", shape=(2, 2))
    y = (x + 1).relu()

    assert [node.op for node in graph.nodes] == ["input", "constant", "add", "relu"]
    assert y.shape == (2, 2)
    assert y.dtype == "f32"
    assert y.device == "cpu"
    assert not hasattr(y, "value")


def test_recorded_nodes_keep_input_edges_for_graph_ir() -> None:
    # add/relu 노드가 이전 노드를 입력 edge로 정확히 참조하는지 확인한다.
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
    # 같은 중간 Tensor를 여러 번 써도 새로 복사하지 않고 같은 Node를 재사용한다.
    graph = NodeGraph()

    x = graph.input("x", shape=(2, 2))
    shared = x + x
    y = shared.relu() + shared

    final_add = y.node

    assert [node.op for node in graph.nodes] == ["input", "add", "relu", "add"]
    assert final_add.inputs == (graph.nodes[2], shared.node)


def test_matmul_operator_records_node_and_result_shape() -> None:
    # `x @ w`는 2D 행렬곱을 뜻한다. graph capture 단계에서는 계산하지 않고,
    # matmul 노드와 결과 metadata만 기록한다.
    graph = NodeGraph()
    x = graph.input("x", shape=(2, 3))
    w = graph.input("w", shape=(3, 4))

    y = x @ w

    assert [node.op for node in graph.nodes] == ["input", "input", "matmul"]
    assert y.shape == (2, 4)
    assert y.dtype == "f32"
    assert y.device == "cpu"
    assert y.node.inputs == (x.node, w.node)


def test_trace_records_relu_matmul_add_pipeline_with_expanded_bias() -> None:
    # PyTorch Linear의 수식은 input @ weight.T + bias다. 지금 컴파일러는 transpose와
    # 1D bias broadcasting을 아직 지원하지 않으므로, weight.T에 해당하는 shape와
    # batch 차원까지 펼친 bias를 넣어 같은 핵심 파이프라인을 먼저 검증한다.
    def model(x, w, b):
        return (x @ w + b).relu()

    graph, output = trace(model, {"x": (2, 3), "w": (3, 4), "b": (2, 4)})

    assert [node.op for node in graph.nodes] == ["input", "input", "input", "matmul", "add", "relu"]
    assert output.shape == (2, 4)


def test_add_supports_2d_tensor_plus_1d_bias_shape() -> None:
    # 제한된 bias broadcasting 규칙이다. Linear 결과 (batch, out_features)에
    # bias (out_features,)를 더하면 결과 shape는 그대로 (batch, out_features)다.
    graph = NodeGraph()
    activations = graph.input("activations", shape=(2, 4))
    bias = graph.input("bias", shape=(4,))

    output = activations + bias

    assert output.shape == (2, 4)


def test_add_supports_1d_bias_plus_2d_tensor_shape() -> None:
    # add는 교환 가능한 연산이므로 bias가 왼쪽에 와도 같은 broadcasting을 허용한다.
    graph = NodeGraph()
    bias = graph.input("bias", shape=(4,))
    activations = graph.input("activations", shape=(2, 4))

    output = bias + activations

    assert output.shape == (2, 4)


def test_trace_runs_function_with_fake_tensors_and_returns_graph() -> None:
    # trace는 fake Tensor로 Python 함수를 실행해서 그래프만 캡처한다.
    # 여기서 `1`은 shape=()인 scalar constant라서 x의 shape=(2, 2)에 허용된다.
    def model(x):
        return (x + 1).relu()

    graph, output = trace(model, {"x": (2, 2)})

    assert [node.op for node in graph.nodes] == ["input", "constant", "add", "relu"]
    assert output.node is graph.nodes[-1]
    assert output.shape == (2, 2)


def test_trace_supports_multiple_inputs() -> None:
    # 여러 입력 인자를 각각 input 노드로 만들고, 함수 호출 인자로 주입한다.
    def model(x, bias):
        return (x + bias).relu()

    graph, output = trace(model, {"x": (2, 2), "bias": (2, 2)})

    assert [node.attrs.get("name") for node in graph.nodes[:2]] == ["x", "bias"]
    assert [node.op for node in graph.nodes] == ["input", "input", "add", "relu"]
    assert output.node.inputs == (graph.nodes[2],)


def test_pretty_formats_graph_for_debugging() -> None:
    # pretty 출력은 사람이 캡처된 Graph IR을 읽기 위한 디버깅 표현이다.
    graph, _ = trace(lambda x: (x + 1).relu(), {"x": (2, 2)})

    assert graph.pretty() == (
        "%0 = input name=x shape=(2, 2) dtype=f32 device=cpu\n"
        "%1 = constant value=1 shape=() dtype=f32 device=cpu\n"
        "%2 = add %0, %1 shape=(2, 2) dtype=f32 device=cpu\n"
        "%3 = relu %2 shape=(2, 2) dtype=f32 device=cpu"
    )


def test_save_image_writes_networkx_graph_png(tmp_path: Path) -> None:
    # save_image는 문서/디버깅용 시각화 파일을 생성한다.
    graph, _ = trace(lambda x: (x + 1).relu(), {"x": (2, 2)})
    output_path = tmp_path / "graph.png"

    graph.save_image(output_path)

    assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_graph_image_labels_use_real_newlines_without_literal_escape_text() -> None:
    # 이미지 라벨은 `%0\ninput x`처럼 실제 줄바꿈을 써야 한다. 문자열 `\\n`이
    # 그대로 들어가면 PNG에 백슬래시-n 텍스트가 찍혀서 그래프를 읽기 어렵다.
    graph = NodeGraph()
    x = graph.input("x", shape=(2, 2))

    label = _node_label(x.node)

    assert label == "%0\ninput x"
    assert "\\n" not in label
    assert label == label.strip()


def test_graph_image_positions_flow_from_inputs_down_to_outputs() -> None:
    # 시각화 좌표는 input 노드를 위쪽에 두고, 연산이 진행될수록 아래로 내려가게 한다.
    # 실패하면 save_image의 레이아웃 helper인 _node_positions를 먼저 확인한다.
    graph, _ = trace(lambda x: (x + 1).relu(), {"x": (2, 2)})

    positions = _node_positions(graph.nodes)

    assert positions[graph.nodes[0].id][1] == 0
    assert positions[graph.nodes[1].id][1] == 0
    assert positions[graph.nodes[2].id][1] == -1
    assert positions[graph.nodes[3].id][1] == -2


def test_add_rejects_non_scalar_shape_mismatch() -> None:
    # 현재 add는 같은 shape 또는 scalar constant만 허용한다.
    graph = NodeGraph()
    x = graph.input("x", shape=(2, 3))
    y = graph.input("y", shape=(3, 2))

    with pytest.raises(ValueError, match=r"add shape mismatch: \(2, 3\) vs \(3, 2\)"):
        x + y


def test_add_rejects_2d_tensor_plus_wrong_1d_bias_shape() -> None:
    # 제한된 bias broadcasting은 마지막 차원이 같을 때만 허용한다.
    # 실패하면 _elementwise_shape의 (M, N) + (N,) 조건을 확인한다.
    graph = NodeGraph()
    activations = graph.input("activations", shape=(2, 4))
    bias = graph.input("bias", shape=(3,))

    with pytest.raises(ValueError, match=r"add shape mismatch: \(2, 4\) vs \(3,\)"):
        activations + bias


def test_add_rejects_dtype_mismatch() -> None:
    # dtype이 다르면 같은 shape이라도 add 의미 규칙에서 거부한다.
    graph = NodeGraph()
    x = graph.input("x", shape=(2, 2), dtype="f32")
    y = graph.input("y", shape=(2, 2), dtype="i32")

    with pytest.raises(ValueError, match="add dtype mismatch: f32 vs i32"):
        x + y


def test_add_rejects_device_mismatch() -> None:
    # device가 다르면 같은 shape/dtype이라도 add 의미 규칙에서 거부한다.
    graph = NodeGraph()
    x = graph.input("x", shape=(2, 2), device="cpu")
    y = graph.input("y", shape=(2, 2), device="gpu")

    with pytest.raises(ValueError, match="add device mismatch: cpu vs gpu"):
        x + y


def test_matmul_rejects_non_2d_inputs() -> None:
    # 이번 단계의 matmul은 교육용 최소 범위로 2D 행렬곱만 지원한다.
    graph = NodeGraph()
    x = graph.input("x", shape=(2, 3, 4))
    w = graph.input("w", shape=(4, 5))

    with pytest.raises(ValueError, match=r"matmul expects 2D inputs: \(2, 3, 4\) vs \(4, 5\)"):
        x @ w


def test_matmul_rejects_inner_dimension_mismatch() -> None:
    # (M, K) @ (K, N)에서 왼쪽 K와 오른쪽 K가 같아야 한다.
    graph = NodeGraph()
    x = graph.input("x", shape=(2, 3))
    w = graph.input("w", shape=(4, 5))

    with pytest.raises(ValueError, match=r"matmul inner dimension mismatch: 3 vs 4"):
        x @ w


def test_matmul_rejects_dtype_mismatch() -> None:
    graph = NodeGraph()
    x = graph.input("x", shape=(2, 3), dtype="f32")
    w = graph.input("w", shape=(3, 4), dtype="i32")

    with pytest.raises(ValueError, match="matmul dtype mismatch: f32 vs i32"):
        x @ w


def test_matmul_rejects_device_mismatch() -> None:
    graph = NodeGraph()
    x = graph.input("x", shape=(2, 3), device="cpu")
    w = graph.input("w", shape=(3, 4), device="gpu")

    with pytest.raises(ValueError, match="matmul device mismatch: cpu vs gpu"):
        x @ w
