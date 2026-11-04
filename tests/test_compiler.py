"""공개 CPU 컴파일 경계와 산출물 보존을 검증한다."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tiny_tensor_compiler import compile_graph, trace
from tiny_tensor_compiler.toolchain import Toolchain


def _toolchain() -> Toolchain:
    # 통합 경로는 실제 CLI를 사용한다. PATH가 비어 있는 macOS 개발 머신만 Homebrew 경로를 본다.
    homebrew = Path("/opt/homebrew/opt/llvm/bin")
    names = ["mlir-opt", "mlir-translate", "llc", "clang"]
    found = [shutil.which(name) or str(homebrew / name) for name in names]
    if any(not Path(path).exists() for path in found):
        pytest.skip("MLIR/LLVM CLI 도구가 없음")
    return Toolchain(*found)


def test_compiled_program_checks_inputs_before_native_call(tmp_path: Path) -> None:
    # 실행 경계: 잘못된 포인터가 native 코드에 전달되기 전에 입력 계약을 검사한다.
    # 실패하면 compiler.CompiledProgram.__call__의 이름·dtype·shape·연속성 검사를 확인한다.
    # 제외: NaN/Inf 의미, 동적 shape, 비 CPU 장치.
    graph, output = trace(lambda x, w: x @ w, {"x": (2, 3), "w": (3, 2)})
    program = compile_graph(graph, output, tmp_path, toolchain=_toolchain())
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    w = np.arange(6, dtype=np.float32).reshape(3, 2)

    with pytest.raises(ValueError, match="Missing input: w"):
        program(x=x)
    with pytest.raises(ValueError, match="Unexpected input: extra"):
        program(x=x, w=w, extra=x)
    with pytest.raises(TypeError, match="x.*float32"):
        program(x=x.astype(np.float64), w=w)
    with pytest.raises(ValueError, match="x.*shape"):
        program(x=x.reshape(3, 2), w=w)
    with pytest.raises(ValueError, match="x.*C-contiguous"):
        program(x=x[:, ::-1], w=w)

    before = x.copy()
    first = program(x=x, w=w)
    second = program(x=x, w=w)
    np.testing.assert_allclose(first, x @ w)
    assert second == first
    np.testing.assert_array_equal(x, before)
    assert (tmp_path / "graph.txt").exists()
    assert (tmp_path / "module.mlir").exists()
    assert (tmp_path / "module.lowered.mlir").exists()
    assert (tmp_path / "module.ll").exists()
    assert (tmp_path / "toolchain.json").exists()


def test_compile_failure_records_stage_and_diagnostic(tmp_path: Path) -> None:
    # CLI 검증 단계: 도구 오류가 나도 직전 graph/MLIR과 진단을 보존한다.
    # 실패하면 compiler.compile_graph의 단계별 예외 처리와 failure.json 기록을 확인한다.
    # 제외: 네이티브 실행 실패와 도구 복구/재시도.
    graph, output = trace(lambda x: (x + 1).relu(), {"x": (3,)})
    bad = replace(_toolchain(), mlir_opt="/usr/bin/false")

    with pytest.raises(RuntimeError, match="verify"):
        compile_graph(graph, output, tmp_path, toolchain=bad)

    failure = json.loads((tmp_path / "failure.json").read_text())
    assert failure["stage"] == "verify"
    assert failure["error"]
    assert (tmp_path / "graph.txt").exists()
    assert (tmp_path / "module.mlir").exists()


def test_m7_demo_reproduces_full_pipeline(tmp_path: Path) -> None:
    # 재현 단계: 문서의 데모 명령이 Graph IR부터 native 결과까지 산출물을 남긴다.
    # 실패하면 m7_cpu_demo의 입력 준비 또는 compile_graph의 연결을 확인한다.
    # 제외: 성능 측정과 GPU 실행.
    tools = _toolchain()
    env = os.environ.copy()
    env["PATH"] = f"{Path(tools.mlir_opt).parent}:{env['PATH']}"
    script = Path(__file__).resolve().parents[1] / "examples/pipeline/m7_cpu_demo.py"
    subprocess.run(
        [sys.executable, str(script), "--output", str(tmp_path)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["max_abs_error"] < 1e-5
    np.testing.assert_allclose(result["reference"], result["native"], atol=1e-5)
    assert (tmp_path / "module.mlir").exists()
    assert (tmp_path / "module.lowered.mlir").exists()
    assert (tmp_path / "module.ll").exists()
