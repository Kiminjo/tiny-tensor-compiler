"""M6 CPU 벤치마크의 공통 입력과 자체 컴파일러 실행 경로."""

from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from argparse import ArgumentParser
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from tiny_tensor_compiler import emit_mlir, trace
from tiny_tensor_compiler.native import build_shared_library_from_llvm_ir
from tiny_tensor_compiler.toolchain import lower_mlir_to_llvm_ir, verify_mlir_text


def make_case(workload: str, size: str, seed: int) -> dict[str, np.ndarray]:
    """한 번 만든 같은 입력을 다섯 실행 경로에 전달한다."""
    dimensions = {"small": (2, 3, 4), "medium": (32, 48, 64), "large": (96, 128, 160)}
    if size not in dimensions:
        raise ValueError(f"Unknown size: {size}")
    rows, depth, width = dimensions[size]
    shapes = {
        "relu_add": {"x": (rows, width), "b": (rows, width)},
        "matmul": {"x": (rows, depth), "w": (depth, width)},
        "mlp2": {
            "x": (rows, depth),
            "w1": (depth, width),
            "b1": (width,),
            "w2": (width, depth),
            "b2": (depth,),
        },
    }
    if workload not in shapes:
        raise ValueError(f"Unknown workload: {workload}")
    generator = np.random.default_rng(seed)
    return {
        name: np.ascontiguousarray(generator.standard_normal(shape), dtype=np.float32)
        for name, shape in shapes[workload].items()
    }


def check_accuracy(
    actual: np.ndarray, expected: np.ndarray, atol: float = 1e-5, rtol: float = 1e-4
) -> dict[str, object]:
    """shape와 값을 함께 검사해 틀린 실행 결과를 성능 비교에서 제외한다."""
    if actual.shape != expected.shape:
        return {"ok": False, "error": f"shape {actual.shape} != {expected.shape}"}
    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    denominator = np.maximum(np.abs(expected.astype(np.float64)), atol)
    return {
        "ok": bool(np.allclose(actual, expected, atol=atol, rtol=rtol)),
        "max_abs_error": float(difference.max(initial=0)),
        "max_rel_error": float((difference / denominator).max(initial=0)),
    }


def _model(workload: str) -> Callable:
    if workload == "relu_add":
        return lambda x, b: (x + b).relu()
    if workload == "matmul":
        return lambda x, w: x @ w
    return lambda x, w1, b1, w2, b2: ((x @ w1 + b1).relu() @ w2) + b2


def expected_result(workload: str, case: dict[str, np.ndarray]) -> np.ndarray:
    """비교 기준값은 동일한 float32 입력의 NumPy 계산으로 만든다."""
    if workload == "relu_add":
        return np.maximum(case["x"] + case["b"], 0)
    if workload == "matmul":
        return case["x"] @ case["w"]
    return np.maximum(case["x"] @ case["w1"] + case["b1"], 0) @ case["w2"] + case["b2"]


def prepare_torch(
    workload: str, case: dict[str, np.ndarray], compiled: bool
) -> Callable[[], object]:
    """입력 변환은 측정 전에 끝내고, Inductor 컴파일은 첫 호출에 포함한다."""
    import torch

    inputs = tuple(torch.from_numpy(value) for value in case.values())

    def model(*values):
        if workload == "relu_add":
            return torch.relu(values[0] + values[1])
        if workload == "matmul":
            return values[0] @ values[1]
        return torch.relu(values[0] @ values[1] + values[2]) @ values[3] + values[4]

    run = None if compiled else model

    def call():
        nonlocal run
        if run is None:
            run = torch.compile(model, backend="inductor", fullgraph=True)
        return run(*inputs)

    return call


def prepare_jax(workload: str, case: dict[str, np.ndarray]) -> Callable[[], object]:
    """JAX 결과 완료를 기다려 비동기 호출 시간만 재는 오류를 피한다."""
    import jax
    import jax.numpy as jnp

    cpu = jax.devices("cpu")[0]
    inputs = tuple(jax.device_put(value, cpu) for value in case.values())

    def model(*values):
        if workload == "relu_add":
            return jnp.maximum(values[0] + values[1], 0)
        if workload == "matmul":
            return values[0] @ values[1]
        return jnp.maximum(values[0] @ values[1] + values[2], 0) @ values[3] + values[4]

    run = None

    def call():
        nonlocal run
        if run is None:
            run = jax.jit(model)
        result = run(*inputs)
        result.block_until_ready()
        return result

    return call


def prepare_native(
    workload: str, case: dict[str, np.ndarray], optimize: bool, output_dir: Path
) -> Callable[[], np.ndarray]:
    """기존 graph→MLIR→LLVM→공유 라이브러리 경로를 그대로 재사용한다."""
    graph, output = trace(_model(workload), {name: value.shape for name, value in case.items()})
    mlir = emit_mlir(graph, output, function_name="bench", optimize=optimize)
    verify_mlir_text(mlir)
    llvm_ir = lower_mlir_to_llvm_ir(mlir)
    library_path = build_shared_library_from_llvm_ir(llvm_ir, output_dir, module_name="bench")
    library = ctypes.CDLL(str(library_path))
    native = library.bench
    native.argtypes = [ctypes.POINTER(ctypes.c_float)] * (len(case) + 1)
    native.restype = None
    inputs = tuple(value.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for value in case.values())

    def run() -> np.ndarray:
        # 반복 측정에는 호출 내부의 출력 버퍼 할당을 포함한다.
        result = np.empty(output.shape, dtype=np.float32)
        native(*inputs, result.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return result

    return run


def measure(
    prepare: Callable[[], Callable[[], np.ndarray]],
    expected: np.ndarray,
    repeats: int = 30,
    warmups: int = 5,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> dict[str, object]:
    """첫 사용과 반복 호출을 분리하고, 정확한 결과만 반복 측정한다."""
    if repeats < 1 or warmups < 0:
        raise ValueError("repeats must be positive and warmups nonnegative")
    started = perf_counter_ns()
    try:
        run = prepare()
        first_result = run()
        first_use_ns = perf_counter_ns() - started
        accuracy = check_accuracy(np.asarray(first_result), expected, atol=atol, rtol=rtol)
        if not accuracy["ok"]:
            return {"status": "incorrect", "accuracy": accuracy, "samples_ns": []}

        for _ in range(warmups):
            run()
        pilot = []
        for _ in range(3):
            started = perf_counter_ns()
            run()
            pilot.append(perf_counter_ns() - started)
        batch_size = min(1000, max(1, math.ceil(2_000_000 / max(np.median(pilot), 1))))
        samples = []
        batch_samples = []
        for _ in range(repeats):
            started = perf_counter_ns()
            for _ in range(batch_size):
                run()
            elapsed = perf_counter_ns() - started
            batch_samples.append(elapsed)
            samples.append(elapsed / batch_size)
        return {
            "status": "ok",
            "accuracy": accuracy,
            "first_use_ns": first_use_ns,
            "batch_size": batch_size,
            "batch_samples_ns": batch_samples,
            "samples_ns": samples,
            "median_ns": float(np.median(samples)),
            "p25_ns": float(np.percentile(samples, 25)),
            "p75_ns": float(np.percentile(samples, 75)),
        }
    except Exception as error:  # noqa: BLE001
        return {"status": "error", "error": f"{type(error).__name__}: {error}", "samples_ns": []}


def run_benchmark(
    workload: str,
    size: str,
    seed: int = 7,
    repeats: int = 30,
    warmups: int = 5,
    backends: tuple[str, ...] = ("native_off", "native_on", "torch_eager", "inductor", "jax_xla"),
) -> dict[str, object]:
    """같은 입력과 허용 오차로 모든 CPU 실행 경로를 판정한다."""
    case = make_case(workload, size, seed)
    expected = expected_result(workload, case)
    atol = 1.5e-4 if workload == "mlp2" and size == "large" else 1e-5
    results = {}
    with tempfile.TemporaryDirectory(prefix="tiny-tensor-m6-") as directory:
        for backend in backends:
            try:
                if backend in {"native_off", "native_on"}:
                    optimize = backend == "native_on"
                    prepare = lambda backend=backend, optimize=optimize: prepare_native(
                        workload, case, optimize, Path(directory) / backend
                    )
                elif backend in {"torch_eager", "inductor"}:
                    run = prepare_torch(workload, case, compiled=backend == "inductor")
                    prepare = lambda run=run: run
                elif backend == "jax_xla":
                    run = prepare_jax(workload, case)
                    prepare = lambda run=run: run
                else:
                    raise ValueError(f"Unknown backend: {backend}")
                results[backend] = measure(
                    prepare, expected, repeats=repeats, warmups=warmups, atol=atol
                )
            except Exception as error:  # noqa: BLE001
                results[backend] = {
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                    "samples_ns": [],
                }
            # 공통 노드 lowering에서는 원소별 add→relu도 같은 fusion 조건을 만족한다.
            results[backend]["fusion_applies"] = backend == "native_on" and workload in {"mlp2", "relu_add"}

    return {
        "workload": workload,
        "size": size,
        "seed": seed,
        "shapes": {name: list(value.shape) for name, value in case.items()},
        "dtype": "float32",
        "atol": atol,
        "rtol": 1e-4,
        "warmups": warmups,
        "repeats": repeats,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "versions": {name: _version(name) for name in ("numpy", "torch", "jax")},
        "mlir_opt": _mlir_version(),
        "cc": os.environ.get("CC"),
        "cxx": os.environ.get("CXX"),
        "thread_request": os.environ.get("OMP_NUM_THREADS"),
        "backend_order": list(backends),
        "cache_condition": "현재 프로세스의 프레임워크 캐시 사용; 최초 시간은 cold-cache 보장 안 됨",
        "results": results,
    }


def _version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _mlir_version() -> str | None:
    try:
        return subprocess.run(
            ["mlir-opt", "--version"], text=True, capture_output=True, check=True
        ).stdout.splitlines()[0]
    except (FileNotFoundError, subprocess.CalledProcessError, IndexError):
        return None


def main() -> None:
    parser = ArgumentParser(description="M6 CPU correctness and timing comparison")
    parser.add_argument("--workload", choices=("relu_add", "matmul", "mlp2"), default="mlp2")
    parser.add_argument("--size", choices=("small", "medium", "large"), default="small")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("docs/benchmarks/m6-cpu.json"))
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    result = run_benchmark(args.workload, args.size, args.seed, args.repeats, args.warmups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for backend, values in result["results"].items():
        detail = f" ({values['error'].splitlines()[0]})" if values["status"] == "error" else ""
        print(f"{backend}: {values['status']}{detail}")
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
