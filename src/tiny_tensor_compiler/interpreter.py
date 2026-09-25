"""NodeGraph를 Python 값으로 직접 실행하는 기준 인터프리터.

큰 그림에서 이 파일은 컴파일 경로 자체가 아니라, 그래프가 의도한 의미를
가졌는지 확인하는 reference executor다. 나중에 MLIR/native 실행 결과와 이
결과를 비교하면 lowering 버그를 빨리 찾을 수 있다.
"""

from __future__ import annotations

from numbers import Real

from tiny_tensor_compiler.graph import Node, NodeGraph, Tensor

type Value = Real | list[Value]


def evaluate(graph: NodeGraph, output: Tensor, inputs: dict[str, Value]) -> Value:
    """NodeGraph를 순서대로 평가하고 output Tensor의 값을 반환한다."""

    values: dict[int, Value] = {}
    for node in graph.nodes:
        if node.op == "input":
            name = node.attrs["name"]
            values[node.id] = inputs[name]
        elif node.op == "constant":
            values[node.id] = node.attrs["value"]
        elif node.op == "add":
            lhs, rhs = _input_values(node, values)
            values[node.id] = _add(lhs, rhs)
        elif node.op == "matmul":
            lhs, rhs = _input_values(node, values)
            values[node.id] = _matmul(lhs, rhs)
        elif node.op == "relu":
            (value,) = _input_values(node, values)
            values[node.id] = _relu(value)
        else:
            raise NotImplementedError(f"Unsupported op: {node.op}")

    return values[output.node.id]


def _input_values(node: Node, values: dict[int, Value]) -> tuple[Value, ...]:
    return tuple(values[input_node.id] for input_node in node.inputs)


def _add(lhs: Value, rhs: Value) -> Value:
    """Python list로 표현한 텐서 값을 elementwise로 더한다.

    이 단계의 `lhs`와 `rhs`는 Tensor 핸들이 아니라 실제 계산 값이다. list는
    작은 텐서 값을 흉내 내고, 숫자 하나는 스칼라 상수를 뜻한다.
    """

    # 한쪽만 list이면 스칼라를 list 길이에 맞게 broadcast한 것처럼 처리한다.
    # 예: [1, 2, 3] + 10 -> [1, 2, 3] + [10, 10, 10]
    if isinstance(lhs, list) and not isinstance(rhs, list):
        rhs = [rhs for _ in lhs]
    if not isinstance(lhs, list) and isinstance(rhs, list):
        lhs = [lhs for _ in rhs]

    # 제한된 bias broadcasting이다. 2D list의 각 row에 같은 1D bias vector를
    # 더한다. type/shape rule은 이미 op_rules에서 확인하지만, interpreter도
    # 실제 Python 값 구조에 맞춰 같은 의미를 실행해야 한다.
    if _is_2d_value(lhs) and _is_1d_value(rhs):
        return [_add(row, rhs) for row in lhs]
    if _is_1d_value(lhs) and _is_2d_value(rhs):
        return [_add(lhs, row) for row in rhs]

    # 양쪽이 모두 list이면 같은 위치의 원소끼리 재귀적으로 더한다. 재귀를 쓰면
    # [[1, 2], [3, 4]] 같은 2D 값도 같은 규칙으로 처리할 수 있다.
    if isinstance(lhs, list) and isinstance(rhs, list):
        return [_add(left, right) for left, right in zip(lhs, rhs, strict=True)]

    # 여기까지 왔다면 양쪽 모두 스칼라다.
    return lhs + rhs


def _relu(value: Value) -> Value:
    """Python list로 표현한 텐서 값에 ReLU를 elementwise로 적용한다."""

    if isinstance(value, list):
        return [_relu(item) for item in value]
    return max(value, 0)


def _matmul(lhs: Value, rhs: Value) -> Value:
    """Python list로 표현한 2D 행렬곱을 계산한다.

    typecheck 단계에서 이미 shape가 (M, K), (K, N)인지 검증했으므로 여기서는
    reference executor답게 의미가 잘 보이는 3중 반복문만 둔다.
    """

    if not isinstance(lhs, list) or not isinstance(rhs, list):
        raise TypeError("matmul expects 2D list inputs")

    rhs_columns = list(zip(*rhs, strict=True))
    return [
        [sum(left * right for left, right in zip(lhs_row, rhs_column, strict=True)) for rhs_column in rhs_columns]
        for lhs_row in lhs
    ]


def _is_1d_value(value: Value) -> bool:
    return isinstance(value, list) and all(not isinstance(item, list) for item in value)


def _is_2d_value(value: Value) -> bool:
    return isinstance(value, list) and all(_is_1d_value(row) for row in value)
