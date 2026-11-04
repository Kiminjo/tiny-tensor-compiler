from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_experiment_compares_native_paths_and_keeps_ir(tmp_path: Path, monkeypatch) -> None:
    # 비교 실험 전체 경로: 같은 홀수 shape의 baseline/tiled 결과를 검증한 뒤 IR과 측정치를 남긴다.
    # 실패하면 run_experiment의 프로세스 분리·emitter·toolchain을 확인한다. 속도 우열은 검증하지 않는다.
    if shutil.which("mlir-opt") is None:
        homebrew_bin = Path("/opt/homebrew/opt/llvm/bin")
        if not (homebrew_bin / "mlir-opt").exists():
            pytest.skip("MLIR CLI 도구가 없음")
        monkeypatch.setenv("PATH", f"{homebrew_bin}:{os.environ['PATH']}")

    script = Path(__file__).resolve().parents[1] / "examples/benchmark/matmul_tiling.py"
    subprocess.run(
        [
            sys.executable, str(script), "--output", str(tmp_path), "--m", "5", "--k", "7",
            "--n", "6", "--tile-m", "4", "--tile-n", "3", "--repeats", "2", "--warmups", "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads((tmp_path / "summary.json").read_text())

    assert summary["shape"] == [5, 7, 6]
    assert summary["tile_shape"] == [4, 3]
    assert summary["tile_k"] == 3
    for variant in ("baseline", "tiled"):
        result = summary["variants"][variant]
        assert result["status"] == "ok"
        assert result["timing"]["status"] == "ok"
        assert len(result["timing"]["samples_ns"]) == 2
        assert result["timing_preallocated"]["status"] == "ok"
        assert len(result["timing_preallocated"]["samples_ns"]) == 2
        assert result["peak_rss_bytes"] > 0
        assert result["compiler_child_peak_rss_bytes"] > 0
        assert result["artifacts_bytes"]["mlir"] > 0
        assert (tmp_path / variant / "matmul.mlir").exists()
        assert (tmp_path / variant / "matmul.lowered.mlir").exists()
        assert (tmp_path / variant / "matmul.ll").exists()
    assert summary["variants"]["baseline"]["input_sha256"] == summary["variants"]["tiled"]["input_sha256"]
    assert "scf.for %m0" not in (tmp_path / "baseline" / "matmul.mlir").read_text()
    assert "scf.for %m0" in (tmp_path / "tiled" / "matmul.mlir").read_text()
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
