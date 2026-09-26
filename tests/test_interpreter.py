from __future__ import annotations

import pytest

from tiny_tensor_compiler import evaluate, trace


def test_evaluate_runs_traced_add_relu_graph() -> None:
    graph, output = trace(lambda x: (x + 1).relu(), {"x": (3,)})

    result = evaluate(graph, output, {"x": [-2.0, 0.5, 3.0]})

    assert result == [0.0, 1.5, 4.0]


def test_evaluate_runs_graph_with_shared_intermediate() -> None:
    def model(x):
        shared = x + x
        return shared.relu() + shared

    graph, output = trace(model, {"x": (3,)})

    result = evaluate(graph, output, {"x": [-1.0, 2.0, 3.0]})

    assert result == [-2.0, 8.0, 12.0]


def test_evaluate_runs_matmul_graph() -> None:
    graph, output = trace(lambda x, w: x @ w, {"x": (2, 3), "w": (3, 2)})

    result = evaluate(
        graph,
        output,
        {
            "x": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            "w": [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
        },
    )

    assert result == [[58.0, 64.0], [139.0, 154.0]]


def test_evaluate_runs_relu_matmul_add_pipeline_with_expanded_bias() -> None:
    def model(x, w, b):
        return (x @ w + b).relu()

    graph, output = trace(model, {"x": (2, 3), "w": (3, 2), "b": (2, 2)})
    result = evaluate(
        graph,
        output,
        {
            "x": [[1.0, -2.0, 3.0], [-1.0, 0.0, 2.0]],
            # PyTorch Linear의 weight.T에 해당하는 layout이다.
            "w": [[2.0, -1.0], [0.5, 4.0], [-3.0, 2.0]],
            # 아직 (out_features,) bias broadcasting은 없으므로 batch별로 펼쳐 둔다.
            "b": [[10.0, -1.0], [10.0, -1.0]],
        },
    )

    assert result == [[2.0, 0.0], [2.0, 4.0]]


def test_evaluate_runs_relu_matmul_add_pipeline_with_1d_bias() -> None:
    # PyTorch Linear에 더 가까운 형태다. matmul 결과는 (batch, out_features)이고,
    # bias는 (out_features,)라서 각 batch row에 같은 bias vector를 더한다.
    def model(x, w, b):
        return (x @ w + b).relu()

    graph, output = trace(model, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    result = evaluate(
        graph,
        output,
        {
            "x": [[1.0, -2.0, 3.0], [-1.0, 0.0, 2.0]],
            "w": [[2.0, -1.0], [0.5, 4.0], [-3.0, 2.0]],
            "b": [10.0, -1.0],
        },
    )

    assert result == [[2.0, 0.0], [2.0, 4.0]]


def test_evaluate_requires_input_values_by_name() -> None:
    graph, output = trace(lambda x: x.relu(), {"x": (1,)})

    with pytest.raises(KeyError, match="x"):
        evaluate(graph, output, {})


# M2 마무리 테스트: 그래프 재사용, 입력 shape 검사, 2층 MLP
# 입력 검사 테스트가 실패하면 `_check_inputs`, `_value_shape`를 확인.
# 제외: dtype 검사, 검사 실패 시 재컴파일


def test_evaluate_reuses_one_graph_for_different_input_values() -> None:
    # 목적: 그래프 하나에 다른 값을 넣어도 다시 trace 없이 각각 맞게 계산되는지
    # model 호출 횟수 = trace 횟수. evaluate 후에도 1이면 다시 trace하지 않은 것
    calls = 0

    def model(x):
        nonlocal calls
        calls += 1
        return (x + 1).relu()

    graph, output = trace(model, {"x": (3,)})

    first = evaluate(graph, output, {"x": [-2.0, 0.5, 3.0]})
    second = evaluate(graph, output, {"x": [1.0, -5.0, 0.0]})

    assert first == [0.0, 1.5, 4.0]
    assert second == [2.0, 0.0, 1.0]
    assert calls == 1
    # evaluate가 그래프에 노드를 추가하거나 바꾸지 않았는지
    assert [node.op for node in graph.nodes] == ["input", "constant", "add", "relu"]


def test_trace_runs_model_again_for_a_different_function() -> None:
    # 목적: 위 테스트의 대조군. 호출 횟수 세기가 실제로 trace를 감지하는지
    # 다른 함수를 trace하면 model이 한 번 더 호출되어 calls가 2가 되어야 한다
    calls = 0

    def model(x):
        nonlocal calls
        calls += 1
        return (x + 1).relu()

    def model_plus_one(x):
        return model(x) + 1

    trace(model, {"x": (3,)})
    graph, output = trace(model_plus_one, {"x": (3,)})

    assert calls == 2
    # 새 trace는 새 그래프를 만든다. 끝에 constant, add가 추가됨
    assert [node.op for node in graph.nodes] == [
        "input",
        "constant",
        "add",
        "relu",
        "constant",
        "add",
    ]
    assert evaluate(graph, output, {"x": [-2.0, 0.5, 3.0]}) == [1.0, 2.5, 5.0]


def test_evaluate_rejects_input_shorter_than_declared_shape() -> None:
    # 목적: (3,)으로 선언했는데 길이 2 값이 들어오면 거절하는지
    graph, output = trace(lambda x: (x + 1).relu(), {"x": (3,)})

    with pytest.raises(ValueError, match=r"input 'x' shape mismatch: expected \(3,\), got \(2,\)"):
        evaluate(graph, output, {"x": [1.0, 2.0]})


def test_evaluate_rejects_input_with_wrong_rank() -> None:
    # 목적: 1D로 선언했는데 2D 값이 들어오면 거절하는지
    graph, output = trace(lambda x: (x + 1).relu(), {"x": (3,)})

    with pytest.raises(
        ValueError, match=r"input 'x' shape mismatch: expected \(3,\), got \(3, 1\)"
    ):
        evaluate(graph, output, {"x": [[1.0], [2.0], [3.0]]})


def test_evaluate_rejects_ragged_nested_list_input() -> None:
    # 목적: 행 길이가 다른 list처럼 shape를 정할 수 없는 값을 거절하는지
    graph, output = trace(lambda x: x.relu(), {"x": (2, 2)})

    with pytest.raises(ValueError, match="input 'x' is ragged"):
        evaluate(graph, output, {"x": [[1.0, 2.0], [3.0]]})


def test_evaluate_reports_missing_input_name() -> None:
    # 목적: 입력 값이 빠졌을 때 어떤 이름이 빠졌는지 알려 주는지
    graph, output = trace(lambda x, w: x @ w, {"x": (1, 1), "w": (1, 1)})

    with pytest.raises(KeyError, match="missing input value: 'w'"):
        evaluate(graph, output, {"x": [[1.0]]})


def test_evaluate_runs_two_layer_mlp() -> None:
    # 목적: Linear+ReLU 두 층을 쌓아도 shape가 이어지고 계산이 맞는지
    # 마지막 층은 relu 없음
    def mlp(x, w1, b1, w2, b2):
        hidden = (x @ w1 + b1).relu()
        return hidden @ w2 + b2

    graph, output = trace(
        mlp,
        {"x": (2, 2), "w1": (2, 3), "b1": (3,), "w2": (3, 1), "b2": (1,)},
    )

    assert output.shape == (2, 1)
    assert [node.op for node in graph.nodes if node.op != "input"] == [
        "matmul",
        "add",
        "relu",
        "matmul",
        "add",
    ]

    result = evaluate(
        graph,
        output,
        {
            "x": [[1.0, 2.0], [-1.0, 1.0]],
            "w1": [[1.0, -1.0, 0.5], [0.0, 1.0, -2.0]],
            "b1": [0.0, 0.0, 1.0],
            "w2": [[1.0], [2.0], [-1.0]],
            "b2": [0.5],
        },
    )

    # hidden = [[1, 1, 0], [0, 2, 0]]
    assert result == [[3.5], [4.5]]
