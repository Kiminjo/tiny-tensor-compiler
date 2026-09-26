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


# 입력 shape 검사 테스트
# 실패하면 `_check_inputs`, `_value_shape`를 확인.
# 제외: dtype 검사, 검사 실패 시 재컴파일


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
