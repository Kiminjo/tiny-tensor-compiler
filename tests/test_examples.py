from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


def test_graph_capture_example_runs() -> None:
    result = subprocess.run(
        ["python", "examples/graph_capture/relu_add.py"],
        text=True,
        capture_output=True,
        check=True,
    )

    assert "=== relu(x + 1) graph ===" in result.stdout
    assert "%2 = add %0, %1 shape=(3,) dtype=f32 device=cpu" in result.stdout
    assert "result: [0, 1.5, 4.0]" in result.stdout
    assert "=== shared intermediate graph ===" in result.stdout
    assert "result: [-2.0, 8.0, 12.0]" in result.stdout


def test_pipeline_relu_add_example_runs_end_to_end() -> None:
    # 목적: 예제 하나가 graph capture부터 emitter, MLIR/LLVM CLI, native ctypes 호출까지 관통하는지 확인한다.
    # 실패하면 examples/pipeline/relu_add_e2e.py의 toolchain 연결 또는 ctypes 호출 규약을 확인한다.
    # 제외: matmul, bias broadcasting, benchmark. 이 예제는 M3의 최소 e2e만 보여준다.
    _skip_if_toolchain_is_missing()

    result = subprocess.run(
        ["python", "examples/pipeline/relu_add_e2e.py"],
        text=True,
        capture_output=True,
        check=True,
    )

    assert "=== Graph IR ===" in result.stdout
    assert "%3 = relu %2 shape=(3,) dtype=f32 device=cpu" in result.stdout
    assert "=== MLIR ===" in result.stdout
    assert "func.func @relu_add" in result.stdout
    assert "=== Toolchain ===" in result.stdout
    assert "[ok] mlir-opt verified emitted MLIR" in result.stdout
    assert "=== LLVM IR preview ===" in result.stdout
    assert "define void @relu_add" in result.stdout
    assert "[build] temporary output directory:" in result.stdout
    assert "[build] shared library:" in result.stdout
    assert "=== Results ===" in result.stdout
    assert "reference: [0, 1.5, 4.0]" in result.stdout
    assert "native: [0.0, 1.5, 4.0]" in result.stdout


def test_pipeline_mlp3_example_runs_end_to_end() -> None:
    # 목적: 3층 MLP 예제가 graph capture부터 native 실행까지 끝까지 관통하는지 확인한다.
    # 실패하면 일반 buffer pipeline lowering, 예제의 ctypes 인자 순서, 또는 도구 경로를 확인한다.
    # 제외: fusion과 benchmark. 이 예제는 M4의 baseline native 연결을 보여준다.
    _skip_if_toolchain_is_missing()

    result = subprocess.run(
        ["python", "examples/pipeline/mlp3_native_e2e.py"],
        text=True,
        capture_output=True,
        check=True,
    )

    assert "=== Graph IR ===" in result.stdout
    assert "%14 = add %13, %6 shape=(2, 2) dtype=f32 device=cpu" in result.stdout
    assert "=== Graph Artifacts ===" in result.stdout
    assert "docs/fusion-baselines/mlp3_buffer_pipeline.graph.txt" in result.stdout
    assert "docs/fusion-baselines/mlp3_buffer_pipeline.graph.png" in result.stdout
    assert "=== MLIR ===" in result.stdout
    assert "func.func @mlp3" in result.stdout
    assert "%temp7 = memref.alloc() : memref<2x4xf32>" in result.stdout
    assert "=== MLIR Artifact ===" in result.stdout
    assert "docs/fusion-baselines/mlp3_buffer_pipeline.mlir" in result.stdout
    assert "[ok] mlir-opt verified emitted MLIR" in result.stdout
    assert "[build] shared library:" in result.stdout
    assert "=== Results ===" in result.stdout
    assert "reference:" in result.stdout
    assert "native:" in result.stdout


def test_analysis_mlp3_use_def_example_writes_artifact() -> None:
    # 목적: M5 준비용 use-def 분석을 사람이 볼 수 있는 산출물로 남기는지 확인한다.
    # 실패하면 examples/analysis/mlp3_use_def.py 또는 `format_use_def` 출력을 확인한다.
    # 제외: fusion 실행. 이 예제는 분석표 출력과 파일 저장만 검증한다.
    result = subprocess.run(
        ["python", "examples/analysis/mlp3_use_def.py"],
        text=True,
        capture_output=True,
        check=True,
    )

    artifact = Path("docs/fusion-baselines/mlp3_use_def.txt")
    reused_b1_artifact = Path("docs/fusion-baselines/mlp3_reused_b1_use_def.txt")
    reused_b1_excerpt = Path("docs/fusion-baselines/mlp3_reused_b1_use_def_excerpt.txt")

    assert "=== 3-layer MLP use-def ===" in result.stdout
    assert "# Use-def analysis (MLIR-style)" in result.stdout
    assert "%7 = tt.matmul(%0, %1) : tensor<2x4xf32>" in result.stdout
    assert "    %8 = tt.add(%7, %2) : tensor<2x4xf32>" in result.stdout
    assert "=== 3-layer MLP with reused b1 use-def ===" in result.stdout
    assert "%2 = tt.input {name = \"b1\"} : tensor<4xf32>" in result.stdout
    assert "    %7 = tt.add(%6, %2) : tensor<2x4xf32>" in result.stdout
    assert "    %10 = tt.add(%9, %2) : tensor<2x4xf32>" in result.stdout
    assert "=== Reused b1 use-def excerpt ===" in result.stdout
    assert "=== Use-def Artifact ===" in result.stdout
    assert str(artifact) in result.stdout
    assert str(reused_b1_artifact) in result.stdout
    assert str(reused_b1_excerpt) in result.stdout
    assert "%2 = tt.input {name = \"b1\"} : tensor<4xf32>" in reused_b1_excerpt.read_text(encoding="utf-8")
    assert "  use_count = 2" in reused_b1_excerpt.read_text(encoding="utf-8")


def test_pipeline_mlp3_fusion_compare_example_writes_artifacts() -> None:
    # 목적: M5 완료 산출물인 최적화 전후 MLIR 비교 파일이 재생성되는지 확인한다.
    # 실패하면 예제 경로, optimize 스위치, 또는 산출물 저장명을 확인한다.
    # 제외: benchmark. fusion 효과는 MLIR 구조 차이로만 검증한다.
    _skip_if_toolchain_is_missing()

    result = subprocess.run(
        ["python", "examples/pipeline/mlp3_fusion_compare.py"],
        text=True,
        capture_output=True,
        check=True,
    )

    baseline = Path("docs/fusion-baselines/mlp3_buffer_pipeline.mlir")
    fused = Path("docs/fusion-baselines/mlp3_add_relu_fused.mlir")

    assert "docs/fusion-baselines/mlp3_buffer_pipeline.mlir" in result.stdout
    assert "docs/fusion-baselines/mlp3_add_relu_fused.mlir" in result.stdout
    assert "baseline temp buffers: 7" in result.stdout
    assert "fused temp buffers: 5" in result.stdout
    assert "removed add temp buffers: 2" in result.stdout
    assert "%temp8 = memref.alloc()" in baseline.read_text(encoding="utf-8")
    assert "%temp11 = memref.alloc()" in baseline.read_text(encoding="utf-8")
    assert "%temp8 = memref.alloc()" not in fused.read_text(encoding="utf-8")
    assert "%temp11 = memref.alloc()" not in fused.read_text(encoding="utf-8")


def _skip_if_toolchain_is_missing() -> None:
    for name in ("mlir-opt", "mlir-translate", "llc", "clang"):
        if shutil.which(name) is not None:
            continue
        if (Path("/opt/homebrew/opt/llvm/bin") / name).exists():
            continue
        pytest.skip(f"required CLI tool not found: {name}")
