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


def test_evaluate_requires_input_values_by_name() -> None:
    graph, output = trace(lambda x: x.relu(), {"x": (1,)})

    with pytest.raises(KeyError, match="x"):
        evaluate(graph, output, {})
