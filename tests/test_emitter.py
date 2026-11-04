from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tiny_tensor_compiler import emit_mlir, trace
from tiny_tensor_compiler.toolchain import Toolchain, verify_mlir_text


def test_emit_mlir_lowers_relu_add_graph_to_verifiable_mlir() -> None:
    # 목적: Graph IR의 첫 lowering 단계가 실제 MLIR verifier를 통과하는지 확인한다.
    # 실패하면 production 쪽 `emit_mlir`이 func/scf/arith/memref 텍스트를 잘못 만든 것이다.
    # 제외: matmul, 네이티브 ctypes 호출. 중간 add 결과는 공통 노드 경로의 버퍼에 저장한다.
    graph, output = trace(lambda x: (x + 1).relu(), {"x": (3,)})

    mlir_text = emit_mlir(graph, output, function_name="relu_add")

    assert "func.func @relu_add(%x: memref<3xf32>, %out: memref<3xf32>)" in mlir_text
    assert "scf.for" in mlir_text
    assert "memref.load %x[%i2_0]" in mlir_text
    assert "arith.addf" in mlir_text
    assert "arith.cmpf olt" in mlir_text
    assert "arith.select" in mlir_text
    assert "memref.store" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_lowers_1d_bias_broadcasting_through_node_composition() -> None:
    # add 노드 lowering 단계: 1D bias는 output의 열 인덱스로 읽는다.
    # 실패하면 _pipeline_indices를 확인한다. 임의 rank broadcasting은 제외한다.
    graph, output = trace(lambda x, b: x + b, {"x": (2, 3), "b": (3,)})

    mlir_text = emit_mlir(graph, output)
    assert "memref.load %b[%i2_1]" in mlir_text
    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_lowers_matmul_graph_to_reduction_loop_mlir() -> None:
    # 목적: Graph IR의 matmul 노드가 m/n output loop와 k reduction loop로 낮아지는지 확인한다.
    # 실패하면 production 쪽 `emit_mlir`의 matmul lowering 또는 accumulator 생성 규칙을 확인한다.
    # 제외: bias add, relu, 중간 버퍼. 이 테스트는 matmul 단독 lowering만 검증한다.
    graph, output = trace(lambda x, w: x @ w, {"x": (2, 3), "w": (3, 2)})

    mlir_text = emit_mlir(graph, output, function_name="matmul")

    assert "func.func @matmul(%x: memref<2x3xf32>, %w: memref<3x2xf32>, %out: memref<2x2xf32>)" in mlir_text
    assert "scf.for %m2 = %c0 to %c2 step %c1" in mlir_text
    assert "scf.for %n2 = %c0 to %c2 step %c1" in mlir_text
    assert "scf.for %k2 = %c0 to %c3 step %c1 iter_args(%acc2 = %zero_2) -> (f32)" in mlir_text
    assert "memref.load %x[%m2, %k2] : memref<2x3xf32>" in mlir_text
    assert "memref.load %w[%k2, %n2] : memref<3x2xf32>" in mlir_text
    assert "arith.mulf" in mlir_text
    assert "arith.addf" in mlir_text
    assert "scf.yield" in mlir_text
    assert "memref.store %sum2, %out[%m2, %n2] : memref<2x2xf32>" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_tiles_matmul_with_partial_edge_blocks() -> None:
    # 블록 MatMul lowering: M/N/K가 타일 크기로 나누어떨어지지 않아도 마지막 블록을 처리한다.
    # 실패하면 MatMul의 세 축 경계와 부분 합 저장을 확인한다. 성능 우열은 제외한다.
    graph, output = trace(lambda x, w: x @ w, {"x": (5, 7), "w": (7, 6)})

    mlir_text = emit_mlir(graph, output, function_name="tiled", tile_shape=(4, 3))

    assert "scf.for %m0_2 = %c0 to %c5 step %c4" in mlir_text
    assert "scf.for %n0_2 = %c0 to %c6 step %c3" in mlir_text
    assert "arith.minsi" in mlir_text
    assert "scf.for %k0_2 = %c0 to %c7 step %c3" in mlir_text
    assert "scf.for %k2 = %k0_2 to %k_end2 step %c1" in mlir_text
    assert "%previous2 = memref.load %out[%m2, %n2]" in mlir_text
    verify_mlir_text(mlir_text, _test_toolchain())


def test_tiled_matmul_saves_partial_block_before_next_k_block() -> None:
    # 블록 누적 단계: A00×B00의 부분 합을 C00에 저장하고 A01×B10에서 다시 읽는다.
    # 실패하면 _emit_pipeline_matmul의 초기화·K 블록 순서·load/store를 확인한다.
    graph, output = trace(lambda x, w: x @ w, {"x": (4, 4), "w": (4, 4)})

    mlir_text = emit_mlir(graph, output, tile_shape=(2, 2))

    assert "scf.for %k0_2 = %c0 to %c4 step %c2" in mlir_text
    assert "memref.store %zero_2, %out[%mi2, %ni2]" in mlir_text
    assert "%previous2 = memref.load %out[%m2, %n2]" in mlir_text
    assert "iter_args(%acc2 = %previous2)" in mlir_text
    assert "memref.store %sum2, %out[%m2, %n2]" in mlir_text
    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_rejects_invalid_tile_shape() -> None:
    # 옵션 검증 단계: 0 크기 타일은 무한 루프가 되므로 MLIR 생성 전에 거부한다.
    # 실패하면 emit_mlir의 tile_shape 검증을 확인한다. 자동 타일 크기 선택은 제외한다.
    graph, output = trace(lambda x, w: x @ w, {"x": (2, 3), "w": (3, 2)})

    with pytest.raises(ValueError, match="positive"):
        emit_mlir(graph, output, tile_shape=(0, 4))


def test_emit_mlir_rejects_tile_option_without_matmul() -> None:
    # 옵션 경계: 타일링할 MatMul이 없으면 옵션을 조용히 무시하지 않는다.
    # 실패하면 emit_mlir의 그래프 검사 위치를 확인한다. 다른 연산 타일링은 제외한다.
    graph, output = trace(lambda x: x.relu(), {"x": (3,)})
    with pytest.raises(NotImplementedError, match="MatMul"):
        emit_mlir(graph, output, tile_shape=(2, 2))


def test_emit_mlir_copies_input_output_through_common_pipeline() -> None:
    # 노드 조합 단계: 연산 없는 identity 그래프도 출력 버퍼를 채워야 한다.
    # 실패하면 공통 emitter의 input 출력 저장을 확인한다. 성능은 제외한다.
    graph, output = trace(lambda x: x, {"x": (2, 3)})
    mlir_text = emit_mlir(graph, output)
    assert "memref.load %x[%i0_0, %i0_1]" in mlir_text
    assert "memref.store %copy0, %out[%i0_0, %i0_1]" in mlir_text
    verify_mlir_text(mlir_text, _test_toolchain())


def test_tiling_composes_with_buffered_bias_and_relu() -> None:
    # 노드 조합 단계: MatMul 결과를 버퍼에 쓴 뒤 bias와 ReLU를 이어 붙여도 타일 루프가 유지된다.
    # 실패하면 K 블록 누적이나 노드 저장소 연결을 확인한다. 속도 우열은 제외한다.
    graph, output = trace(
        lambda x, w, b: (x @ w + b).relu(),
        {"x": (5, 7), "w": (7, 6), "b": (6,)},
    )

    mlir_text = emit_mlir(graph, output, tile_shape=(4, 3))

    assert "scf.for %m0_3 = %c0 to %c5 step %c4" in mlir_text
    assert "%temp3 = memref.alloc() : memref<5x6xf32>" in mlir_text
    assert "memref.store %sum3, %temp3" in mlir_text
    assert "memref.load %temp3" in mlir_text
    assert "arith.select" in mlir_text
    verify_mlir_text(mlir_text, _test_toolchain())


def test_tiling_composes_with_two_matmuls_and_add_relu_fusion() -> None:
    # 다층 lowering: 두 MatMul 각각에 타일 루프를 넣고 add→relu fusion도 유지한다.
    # 실패하면 노드별 타일 이름 충돌이나 fusion buffer 생략을 확인한다. 성능은 제외한다.
    graph, output = trace(
        lambda x, w1, b1, w2, b2: (x @ w1 + b1).relu() @ w2 + b2,
        {"x": (5, 7), "w1": (7, 6), "b1": (6,), "w2": (6, 4), "b2": (4,)},
    )

    mlir_text = emit_mlir(graph, output, optimize=True, tile_shape=(4, 3))

    assert "scf.for %m0_5" in mlir_text
    assert "scf.for %m0_8" in mlir_text
    assert "%temp6 = memref.alloc()" not in mlir_text
    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_composes_matmul_plus_1d_bias_with_buffer() -> None:
    # 목적: MatMul 노드 결과를 중간 버퍼에 저장하고 add 노드가 이어서 읽는지 확인한다.
    # 실패하면 공통 MatMul/add 노드 lowering과 버퍼 연결을 확인한다.
    # 제외: relu, 여러 중간 버퍼, 일반 DAG scheduling. 이번 테스트는 첫 buffer pipeline만 검증한다.
    graph, output = trace(lambda x, w, b: x @ w + b, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="linear")

    assert (
        "func.func @linear(%x: memref<2x3xf32>, %w: memref<3x2xf32>, "
        "%b: memref<2xf32>, %out: memref<2x2xf32>)"
    ) in mlir_text
    assert "%temp3 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "memref.store %sum3, %temp3[%m3, %n3] : memref<2x2xf32>" in mlir_text
    assert "%lhs4 = memref.load %temp3[%i4_0, %i4_1] : memref<2x2xf32>" in mlir_text
    assert "%rhs4 = memref.load %b[%i4_1] : memref<2xf32>" in mlir_text
    assert "%biased4 = arith.addf %lhs4, %rhs4 : f32" in mlir_text
    assert "memref.store %biased4, %out[%i4_0, %i4_1] : memref<2x2xf32>" in mlir_text
    assert "memref.dealloc %temp3 : memref<2x2xf32>" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_composes_1d_bias_plus_matmul_with_buffer() -> None:
    # 목적: add의 교환법칙 때문에 bias가 왼쪽에 있어도 같은 lowering을 쓰는지 확인한다.
    # 실패하면 add 노드의 좌우 피연산자 순서와 1D bias 인덱싱을 확인한다.
    graph, output = trace(lambda x, w, b: b + x @ w, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="linear_bias_left")

    assert "%temp3 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "%lhs4 = memref.load %b[%i4_1] : memref<2xf32>" in mlir_text
    assert "%rhs4 = memref.load %temp3[%i4_0, %i4_1] : memref<2x2xf32>" in mlir_text
    assert "%biased4 = arith.addf %lhs4, %rhs4 : f32" in mlir_text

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
