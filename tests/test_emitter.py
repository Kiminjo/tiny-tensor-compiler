from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tiny_tensor_compiler import emit_mlir, trace
from tiny_tensor_compiler.toolchain import Toolchain, verify_mlir_text


def test_emit_mlir_lowers_relu_add_graph_to_verifiable_mlir() -> None:
    # 목적: Graph IR의 첫 lowering 단계가 실제 MLIR verifier를 통과하는지 확인한다.
    # 실패하면 production 쪽 `emit_mlir`이 func/scf/arith/memref 텍스트를 잘못 만든 것이다.
    # 제외: matmul, 중간 버퍼, 네이티브 ctypes 호출. 이 테스트는 M3의 첫 발판만 검증한다.
    graph, output = trace(lambda x: (x + 1).relu(), {"x": (3,)})

    mlir_text = emit_mlir(graph, output, function_name="relu_add")

    assert "func.func @relu_add(%x: memref<3xf32>, %out: memref<3xf32>)" in mlir_text
    assert "scf.for" in mlir_text
    assert "memref.load %x[%i0]" in mlir_text
    assert "arith.addf" in mlir_text
    assert "arith.cmpf olt" in mlir_text
    assert "arith.select" in mlir_text
    assert "memref.store" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_rejects_bias_broadcasting_until_indexing_is_implemented() -> None:
    # 목적: 아직 emitter가 구현하지 않은 broadcasting을 잘못된 memref load로 낮추지 않게 한다.
    # 실패하면 production 쪽 `emit_mlir`의 지원 범위 검사가 새 lowering보다 느슨한 것이다.
    graph, output = trace(lambda x, b: x + b, {"x": (2, 3), "b": (3,)})

    with pytest.raises(NotImplementedError, match="same shape"):
        emit_mlir(graph, output)


def test_emit_mlir_lowers_matmul_graph_to_reduction_loop_mlir() -> None:
    # 목적: Graph IR의 matmul 노드가 m/n output loop와 k reduction loop로 낮아지는지 확인한다.
    # 실패하면 production 쪽 `emit_mlir`의 matmul lowering 또는 accumulator 생성 규칙을 확인한다.
    # 제외: bias add, relu, 중간 버퍼. 이 테스트는 matmul 단독 lowering만 검증한다.
    graph, output = trace(lambda x, w: x @ w, {"x": (2, 3), "w": (3, 2)})

    mlir_text = emit_mlir(graph, output, function_name="matmul")

    assert "func.func @matmul(%x: memref<2x3xf32>, %w: memref<3x2xf32>, %out: memref<2x2xf32>)" in mlir_text
    assert "scf.for %m = %c0 to %c2 step %c1" in mlir_text
    assert "scf.for %n = %c0 to %c2 step %c1" in mlir_text
    assert "scf.for %k = %c0 to %c3 step %c1 iter_args(%acc = %zero) -> (f32)" in mlir_text
    assert "memref.load %x[%m, %k] : memref<2x3xf32>" in mlir_text
    assert "memref.load %w[%k, %n] : memref<3x2xf32>" in mlir_text
    assert "arith.mulf" in mlir_text
    assert "arith.addf" in mlir_text
    assert "scf.yield" in mlir_text
    assert "memref.store %sum, %out[%m, %n] : memref<2x2xf32>" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_recognizes_matmul_plus_1d_bias_as_buffer_pipeline() -> None:
    # 목적: output node가 add여도 matmul 결과를 중간 버퍼에 저장하는 lowering 경로로 들어가는지 확인한다.
    # 실패하면 production 쪽 `emit_mlir`의 matmul+bias 패턴 탐지를 확인한다.
    # 제외: relu, 여러 중간 버퍼, 일반 DAG scheduling. 이번 테스트는 첫 buffer pipeline만 검증한다.
    graph, output = trace(lambda x, w, b: x @ w + b, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="linear")

    assert (
        "func.func @linear(%x: memref<2x3xf32>, %w: memref<3x2xf32>, "
        "%b: memref<2xf32>, %out: memref<2x2xf32>)"
    ) in mlir_text
    assert "%temp0 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "memref.store %sum, %temp0[%m, %n] : memref<2x2xf32>" in mlir_text
    assert "%matmul_value = memref.load %temp0[%m, %n] : memref<2x2xf32>" in mlir_text
    assert "%bias_value = memref.load %b[%n] : memref<2xf32>" in mlir_text
    assert "%biased = arith.addf %matmul_value, %bias_value : f32" in mlir_text
    assert "memref.store %biased, %out[%m, %n] : memref<2x2xf32>" in mlir_text
    assert "memref.dealloc %temp0 : memref<2x2xf32>" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_recognizes_1d_bias_plus_matmul_as_buffer_pipeline() -> None:
    # 목적: add의 교환법칙 때문에 bias가 왼쪽에 있어도 같은 lowering을 쓰는지 확인한다.
    # 실패하면 production 쪽 `_find_matmul_bias_add`의 양방향 패턴 탐지를 확인한다.
    graph, output = trace(lambda x, w, b: b + x @ w, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="linear_bias_left")

    assert "%temp0 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "%bias_value = memref.load %b[%n] : memref<2xf32>" in mlir_text
    assert "%biased = arith.addf %matmul_value, %bias_value : f32" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_lowers_relu_after_matmul_bias_as_buffer_pipeline() -> None:
    # 목적: M4의 핵심 모델 조각인 `relu(x @ w + b)`가 MLIR verifier를 통과하는지 확인한다.
    # 실패하면 production 쪽 일반 buffer pipeline의 add 결과 버퍼 또는 relu lowering을 확인한다.
    # 제외: fusion. 이 테스트는 일부러 temp buffer를 남긴 baseline lowering만 검증한다.
    graph, output = trace(lambda x, w, b: (x @ w + b).relu(), {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="linear_relu")

    assert "func.func @linear_relu" in mlir_text
    assert "%temp3 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "%temp4 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "memref.store %sum3, %temp3[%m3, %n3] : memref<2x2xf32>" in mlir_text
    assert "memref.store %biased4, %temp4[%i4_0, %i4_1] : memref<2x2xf32>" in mlir_text
    assert "arith.cmpf olt" in mlir_text
    assert "arith.select" in mlir_text
    assert "memref.store %relu5, %out[%i5_0, %i5_1] : memref<2x2xf32>" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_can_fuse_single_consumer_add_into_relu() -> None:
    # 목적: M5 첫 fusion으로 단일 소비자 `add -> relu`의 add temp buffer가 사라지는지 확인한다.
    # 실패하면 production 쪽 optimize 스위치, use-def 조건, fused add+relu lowering을 확인한다.
    # 제외: matmul까지 한 loop로 합치는 커널 병합. 이번 테스트는 add 결과 temp 제거만 검증한다.
    graph, output = trace(lambda x, w, b: (x @ w + b).relu(), {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="linear_relu_fused", optimize=True)

    assert "func.func @linear_relu_fused" in mlir_text
    assert "%temp3 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "%temp4 = memref.alloc()" not in mlir_text
    assert "memref.store %biased4" not in mlir_text
    assert "%biased5 = arith.addf %lhs5, %rhs5 : f32" in mlir_text
    assert "%relu5 = arith.select %is_negative5, %zero_relu5, %biased5 : f32" in mlir_text
    assert "memref.store %relu5, %out[%i5_0, %i5_1] : memref<2x2xf32>" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_skips_add_relu_fusion_when_add_has_multiple_consumers() -> None:
    # 목적: add 결과가 relu 외에도 쓰이면 temp buffer를 유지하는지 확인한다.
    # 실패하면 production 쪽 use-def 조건이 다중 consumer를 놓친 것이다.
    # 제외: 성능 측정. 이 테스트는 안전한 fusion 생략만 검증한다.
    def model(x, w, b):
        linear = x @ w + b
        return linear.relu() + linear

    graph, output = trace(model, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="shared_add_not_fused", optimize=True)

    assert "%temp4 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "memref.store %biased4, %temp4[%i4_0, %i4_1] : memref<2x2xf32>" in mlir_text
    assert "%value5 = memref.load %temp4[%i5_0, %i5_1] : memref<2x2xf32>" in mlir_text
    assert "%lhs6 = memref.load %temp5[%i6_0, %i6_1] : memref<2x2xf32>" in mlir_text
    assert "%rhs6 = memref.load %temp4[%i6_0, %i6_1] : memref<2x2xf32>" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def _test_toolchain() -> Toolchain:
    """테스트에서는 Homebrew 기본 위치까지 보되, production resolver는 단순하게 둔다."""

    return Toolchain(
        mlir_opt=_resolve_tool("mlir-opt"),
        mlir_translate=_resolve_tool("mlir-translate"),
    )


def _resolve_tool(name: str) -> str:
    tool = shutil.which(name)
    if tool is not None:
        return tool

    homebrew_tool = Path("/opt/homebrew/opt/llvm/bin") / name
    if homebrew_tool.exists():
        return str(homebrew_tool)

    pytest.skip(f"MLIR tool not found: {name}")
