from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from tiny_tensor_compiler.benchmark import (
    check_accuracy,
    expected_result,
    make_case,
    measure,
    prepare_jax,
    prepare_native,
    prepare_torch,
    run_benchmark,
)


def test_common_case_is_reproducible_float32() -> None:
    # 입력 준비 단계: 모든 실행기가 같은 f32 배열을 받는지 확인한다.
    # 실패하면 make_case를 확인한다. 큰 shape의 성능은 여기서 검증하지 않는다.
    first = make_case("matmul", "small", seed=7)
    second = make_case("matmul", "small", seed=7)

    assert first.keys() == second.keys()
    for name in first:
        assert first[name].dtype == np.float32
        assert first[name].flags.c_contiguous
        np.testing.assert_array_equal(first[name], second[name])

    assert not np.array_equal(first["x"], make_case("matmul", "small", seed=8)["x"])


def test_accuracy_rejects_wrong_shape_and_value() -> None:
    # 수치 검증 단계: 틀린 출력은 이후 시간 비교에서 제외되어야 한다.
    # 실패하면 check_accuracy를 확인한다. backend별 성능은 제외한다.
    expected = np.array([0.0, 1.0], dtype=np.float32)
    assert check_accuracy(expected.copy(), expected)["ok"] is True
    assert check_accuracy(np.array([0.0], dtype=np.float32), expected)["ok"] is False
    assert check_accuracy(np.array([0.0, 2.0], dtype=np.float32), expected)["ok"] is False


def test_native_optimization_preserves_mlp_result(tmp_path, monkeypatch) -> None:
    # 컴파일러 전체 경로: 같은 그래프의 fusion on/off가 기준 계산과 일치하는지 확인한다.
    # 실패하면 emitter 또는 ctypes 인자 순서를 확인한다. 속도 우열은 제외한다.
    case = make_case("mlp2", "small", seed=7)
    if shutil.which("mlir-opt") is None:
        homebrew_bin = Path("/opt/homebrew/opt/llvm/bin")
        if not (homebrew_bin / "mlir-opt").exists():
            pytest.skip("MLIR CLI 도구가 없음")
        monkeypatch.setenv("PATH", f"{homebrew_bin}:{os.environ['PATH']}")
    x, w1, b1, w2, b2 = (case[name] for name in ("x", "w1", "b1", "w2", "b2"))
    expected = np.maximum(x @ w1 + b1, 0) @ w2 + b2

    for optimize in (False, True):
        run = prepare_native("mlp2", case, optimize, tmp_path / str(optimize))
        assert check_accuracy(run(), expected)["ok"] is True


def test_measure_checks_result_before_collecting_samples() -> None:
    # 측정 단계: 잘못된 결과를 빠른 실행처럼 기록하지 않는지 확인한다.
    # 실패하면 measure를 확인한다. 실제 CPU 속도와 외부 backend는 제외한다.
    expected = np.array([1.0], dtype=np.float32)
    incorrect = measure(lambda: lambda: np.array([2.0], dtype=np.float32), expected, repeats=3)
    assert incorrect["status"] == "incorrect"
    assert incorrect["samples_ns"] == []

    correct = measure(lambda: lambda: expected.copy(), expected, repeats=3)
    assert correct["status"] == "ok"
    assert len(correct["samples_ns"]) == 3
    assert correct["first_use_ns"] >= 0
    assert correct["batch_size"] > 1


@pytest.mark.parametrize("workload", ["relu_add", "matmul", "mlp2"])
def test_external_cpu_paths_match_common_reference(workload: str) -> None:
    # 비교 실행 단계: eager/JAX가 자체 경로와 같은 계산을 하는지 확인한다.
    # 실패하면 backend별 연산식이나 입력 순서를 의심한다. Inductor 성능은 제외한다.
    pytest.importorskip("torch")
    pytest.importorskip("jax")
    case = make_case(workload, "small", seed=7)
    expected = expected_result(workload, case)

    assert check_accuracy(np.asarray(prepare_torch(workload, case, compiled=False)()), expected)["ok"] is True
    assert check_accuracy(np.asarray(prepare_jax(workload, case)()), expected)["ok"] is True


def test_benchmark_records_native_results(tmp_path, monkeypatch) -> None:
    # 결과 단계: 정확한 자체 off/on 실행만 원시 표본으로 저장하는지 확인한다.
    # 실패하면 run_benchmark의 실행 순서·직렬화를 확인한다. 외부 backend는 제외한다.
    if shutil.which("mlir-opt") is None:
        homebrew_bin = Path("/opt/homebrew/opt/llvm/bin")
        if not (homebrew_bin / "mlir-opt").exists():
            pytest.skip("MLIR CLI 도구가 없음")
        monkeypatch.setenv("PATH", f"{homebrew_bin}:{os.environ['PATH']}")

    result = run_benchmark("mlp2", "small", seed=7, repeats=2, warmups=0, backends=("native_off", "native_on"))
    assert result["workload"] == "mlp2"
    assert result["results"]["native_off"]["status"] == "ok"
    assert result["results"]["native_on"]["status"] == "ok"
    assert len(result["results"]["native_on"]["samples_ns"]) == 2


def test_elementwise_fusion_is_reported_after_compositional_lowering(monkeypatch) -> None:
    # 벤치마크 메타데이터 단계: 공통 emitter가 relu_add에도 add→relu fusion을 적용함을 표시한다.
    # 실패하면 run_benchmark의 fusion_applies 판정을 확인한다. 속도 개선 여부는 제외한다.
    if shutil.which("mlir-opt") is None:
        homebrew_bin = Path("/opt/homebrew/opt/llvm/bin")
        if not (homebrew_bin / "mlir-opt").exists():
            pytest.skip("MLIR CLI 도구가 없음")
        monkeypatch.setenv("PATH", f"{homebrew_bin}:{os.environ['PATH']}")

    result = run_benchmark("relu_add", "small", repeats=1, warmups=0, backends=("native_on",))
    assert result["results"]["native_on"]["status"] == "ok"
    assert result["results"]["native_on"]["fusion_applies"] is True


def test_large_mlp_uses_one_tolerance_for_all_backends(monkeypatch) -> None:
    # 정확성 기준: 긴 f32 누적합의 관찰된 오차를 허용하되 모든 실행기에 같은 기준을 적용한다.
    # 실패하면 run_benchmark의 허용 오차 전달을 확인한다. 속도 비교는 제외한다.
    if shutil.which("mlir-opt") is None:
        homebrew_bin = Path("/opt/homebrew/opt/llvm/bin")
        if not (homebrew_bin / "mlir-opt").exists():
            pytest.skip("MLIR CLI 도구가 없음")
        monkeypatch.setenv("PATH", f"{homebrew_bin}:{os.environ['PATH']}")

    result = run_benchmark("mlp2", "large", repeats=1, warmups=0, backends=("native_off", "native_on"))
    assert result["atol"] == 1.5e-4
    assert result["results"]["native_off"]["status"] == "ok"
    assert result["results"]["native_on"]["status"] == "ok"
