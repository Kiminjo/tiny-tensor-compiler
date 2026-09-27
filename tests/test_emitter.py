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
