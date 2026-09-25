"""M1 완료 예제: graph capture, pretty 출력, reference interpreter 확인.

실행:
    uv run python examples/graph_capture/relu_add.py
"""

from __future__ import annotations

from tiny_tensor_compiler import evaluate, trace


def relu_add_model(x):
    return (x + 1).relu()


def shared_intermediate_model(x):
    shared = x + x
    return shared.relu() + shared


def main() -> None:
    graph, output = trace(relu_add_model, {"x": (3,)})
    result = evaluate(graph, output, {"x": [-2.0, 0.5, 3.0]})

    print("=== relu(x + 1) graph ===")
    print(graph.pretty())
    print("result:", result)

    shared_graph, shared_output = trace(shared_intermediate_model, {"x": (3,)})
    shared_result = evaluate(shared_graph, shared_output, {"x": [-1.0, 2.0, 3.0]})

    print()
    print("=== shared intermediate graph ===")
    print(shared_graph.pretty())
    print("result:", shared_result)


if __name__ == "__main__":
    main()
