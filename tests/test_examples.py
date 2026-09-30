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


def _skip_if_toolchain_is_missing() -> None:
    for name in ("mlir-opt", "mlir-translate", "llc", "clang"):
        if shutil.which(name) is not None:
            continue
        if (Path("/opt/homebrew/opt/llvm/bin") / name).exists():
            continue
        pytest.skip(f"required CLI tool not found: {name}")
