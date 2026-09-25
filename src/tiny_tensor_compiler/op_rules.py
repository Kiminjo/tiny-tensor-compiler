"""Node별 operator metadata 규칙.

Graph capture는 "어떤 연산이 있었는지"를 기록하고, op rule은 "그 연산이
의미적으로 가능한지와 결과 shape/dtype/device가 무엇인지"를 결정한다.
"""

from __future__ import annotations

from dataclasses import dataclass

from tiny_tensor_compiler.graph import DataType, Device, Shape


@dataclass(frozen=True)
class TensorMeta:
    shape: Shape
    dtype: DataType
    device: Device


# TensorMeta는 shape/dtype/device를 담는 데이터 구조일 뿐이다. add/relu 같은
# 판단은 특정 operator의 의미 규칙이므로, TensorMeta 메서드가 아니라 op별
# 독립 함수로 둔다.
def infer_add(lhs: TensorMeta, rhs: TensorMeta) -> TensorMeta:
    if lhs.dtype != rhs.dtype:
        raise ValueError(f"add dtype mismatch: {lhs.dtype} vs {rhs.dtype}")
    if lhs.device != rhs.device:
        raise ValueError(f"add device mismatch: {lhs.device} vs {rhs.device}")
    return TensorMeta(
        shape=_elementwise_shape("add", lhs.shape, rhs.shape),
        dtype=lhs.dtype,
        device=lhs.device,
    )


def infer_relu(value: TensorMeta) -> TensorMeta:
    return value


def infer_matmul(lhs: TensorMeta, rhs: TensorMeta) -> TensorMeta:
    if lhs.dtype != rhs.dtype:
        raise ValueError(f"matmul dtype mismatch: {lhs.dtype} vs {rhs.dtype}")
    if lhs.device != rhs.device:
        raise ValueError(f"matmul device mismatch: {lhs.device} vs {rhs.device}")
    if len(lhs.shape) != 2 or len(rhs.shape) != 2:
        raise ValueError(f"matmul expects 2D inputs: {lhs.shape} vs {rhs.shape}")

    m, lhs_k = lhs.shape
    rhs_k, n = rhs.shape
    if lhs_k != rhs_k:
        raise ValueError(f"matmul inner dimension mismatch: {lhs_k} vs {rhs_k}")

    # (M, K) @ (K, N) -> (M, N). 지금은 큰 그림 학습을 위해 2D만 지원하고,
    # batch matmul/broadcasting은 나중에 graph-level inference가 필요해질 때 확장한다.
    return TensorMeta(shape=(m, n), dtype=lhs.dtype, device=lhs.device)


def _elementwise_shape(op: str, lhs: Shape, rhs: Shape) -> Shape:
    if lhs == rhs:
        return lhs
    if lhs == ():
        return rhs
    if rhs == ():
        return lhs
    if _is_2d_plus_1d_bias(lhs, rhs):
        return lhs
    if _is_2d_plus_1d_bias(rhs, lhs):
        return rhs
    raise ValueError(f"{op} shape mismatch: {lhs} vs {rhs}")


def _is_2d_plus_1d_bias(matrix: Shape, bias: Shape) -> bool:
    # Linear 계열에서 자주 나오는 최소 broadcasting만 허용한다.
    # (batch, out_features) + (out_features,) -> (batch, out_features)
    return len(matrix) == 2 and len(bias) == 1 and matrix[1] == bias[0]
