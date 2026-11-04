"""단순 MatMul과 M/N/K 블록 MatMul의 IR·시간·리소스를 비교하는 CPU 실험."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from tiny_tensor_compiler import emit_mlir, trace
from tiny_tensor_compiler.benchmark import check_accuracy, measure
from tiny_tensor_compiler.native import build_shared_library_from_llvm_ir
from tiny_tensor_compiler.toolchain import lower_mlir_to_llvm_ir, verify_mlir_text


def run_experiment(
    output_dir: Path,
    shape: tuple[int, int, int] = (32, 48, 64),
    tile_shape: tuple[int, int] = (16, 16),
    seed: int = 7,
    repeats: int = 30,
    warmups: int = 5,
    reverse: bool = False,
    tile_k: int | None = None,
) -> dict[str, object]:
    """같은 입력을 각자 새 프로세스에서 실행하고 비교 가능한 JSON을 남긴다."""
    if len(shape) != 3 or any(dimension <= 0 for dimension in shape):
        raise ValueError("shape must contain three positive dimensions")
    if len(tile_shape) != 2 or any(size <= 0 for size in tile_shape):
        raise ValueError("tile_shape must contain two positive dimensions")
    if tile_k is not None and tile_k <= 0:
        raise ValueError("tile_k must be positive")
    if repeats < 1 or warmups < 0:
        raise ValueError("repeats must be positive and warmups nonnegative")

    output_dir.mkdir(parents=True, exist_ok=True)
    effective_tile_k = tile_k if tile_k is not None else tile_shape[1]
    order = ("tiled", "baseline") if reverse else ("baseline", "tiled")
    results = {}
    for variant in order:
        variant_dir = output_dir / variant
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            variant,
            "--output",
            str(variant_dir),
            "--m",
            str(shape[0]),
            "--k",
            str(shape[1]),
            "--n",
            str(shape[2]),
            "--tile-m",
            str(tile_shape[0]),
            "--tile-n",
            str(tile_shape[1]),
            "--tile-k",
            str(effective_tile_k),
            "--seed",
            str(seed),
            "--repeats",
            str(repeats),
            "--warmups",
            str(warmups),
        ]
        # RSS 최고치는 프로세스 전체 최고치다. 변형마다 새 프로세스를 써 누적 오염을 막는다.
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"{variant} worker failed:\n{completed.stderr}")
        results[variant] = json.loads((variant_dir / "metrics.json").read_text(encoding="utf-8"))
    if results["baseline"]["input_sha256"] != results["tiled"]["input_sha256"]:
        raise RuntimeError("Variants received different input arrays")

    summary = {
        "shape": list(shape),
        "tile_shape": list(tile_shape),
        "tile_k": effective_tile_k,
        "seed": seed,
        "repeats": repeats,
        "warmups": warmups,
        "order": list(order),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "thread_request": os.environ.get("OMP_NUM_THREADS"),
        "mlir_version": _tool_version("mlir-opt"),
        "llc_version": _tool_version("llc"),
        "clang_version": _tool_version("clang"),
        "variants": results,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def _run_variant(
    variant: str,
    output_dir: Path,
    shape: tuple[int, int, int],
    tile_shape: tuple[int, int],
    seed: int,
    repeats: int,
    warmups: int,
    tile_k: int | None = None,
) -> dict[str, object]:
    """MLIR 생성부터 native 호출까지 한 변형을 측정한다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    m, k, n = shape
    generator = np.random.default_rng(seed)
    x = np.ascontiguousarray(generator.standard_normal((m, k)), dtype=np.float32)
    w = np.ascontiguousarray(generator.standard_normal((k, n)), dtype=np.float32)
    input_hash = hashlib.sha256(x.tobytes() + w.tobytes()).hexdigest()
    expected = x @ w
    graph, output = trace(lambda x, w: x @ w, {"x": x.shape, "w": w.shape})

    started = perf_counter_ns()
    mlir = emit_mlir(
        graph,
        output,
        function_name="matmul",
        tile_shape=tile_shape if variant == "tiled" else None,
        tile_k=tile_k if variant == "tiled" else None,
    )
    emit_ns = perf_counter_ns() - started
    mlir_path = output_dir / "matmul.mlir"
    mlir_path.write_text(mlir, encoding="utf-8")

    started = perf_counter_ns()
    verify_mlir_text(mlir)
    verify_ns = perf_counter_ns() - started
    started = perf_counter_ns()
    llvm_ir = lower_mlir_to_llvm_ir(mlir, lowered_mlir_path=output_dir / "matmul.lowered.mlir")
    lower_ns = perf_counter_ns() - started
    started = perf_counter_ns()
    library_path = build_shared_library_from_llvm_ir(llvm_ir, output_dir, module_name="matmul")
    build_ns = perf_counter_ns() - started
    compiler_usage = resource.getrusage(resource.RUSAGE_CHILDREN)

    library = ctypes.CDLL(str(library_path))
    native = library.matmul
    native.argtypes = [ctypes.POINTER(ctypes.c_float)] * 3
    native.restype = None
    x_pointer = x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    w_pointer = w.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def run() -> np.ndarray:
        # M6 측정기와 동일하게 호출마다 출력 버퍼를 만들고 native 함수를 호출한다.
        result = np.empty((m, n), dtype=np.float32)
        native(x_pointer, w_pointer, result.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return result

    timing = measure(lambda: run, expected, repeats=repeats, warmups=warmups)
    preallocated = np.empty((m, n), dtype=np.float32)
    preallocated_pointer = preallocated.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def run_preallocated() -> np.ndarray:
        # 별도 경계: 출력 할당을 제외하고 같은 버퍼에 다시 쓰는 ctypes 호출을 측정한다.
        native(x_pointer, w_pointer, preallocated_pointer)
        return preallocated

    timing_preallocated = measure(
        lambda: run_preallocated, expected, repeats=repeats, warmups=warmups
    )
    accuracy = check_accuracy(run(), expected)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # macOS는 bytes, Linux는 KiB로 ru_maxrss를 보고한다.
    rss_scale = 1 if platform.system() == "Darwin" else 1024
    artifacts = {
        "mlir": mlir_path.stat().st_size,
        "lowered_mlir": (output_dir / "matmul.lowered.mlir").stat().st_size,
        "llvm_ir": (output_dir / "matmul.ll").stat().st_size,
        "object": (output_dir / "matmul.o").stat().st_size,
        "shared_library": library_path.stat().st_size,
    }
    result = {
        "status": (
            "ok" if timing["status"] == timing_preallocated["status"] == "ok" and accuracy["ok"]
            else "incorrect"
        ),
        "variant": variant,
        "input_sha256": input_hash,
        "accuracy": accuracy,
        "timing": timing,
        "timing_preallocated": timing_preallocated,
        "compile_ns": {"emit": emit_ns, "verify": verify_ns, "lower": lower_ns, "native_build": build_ns},
        "peak_rss_bytes": usage.ru_maxrss * rss_scale,
        "compiler_child_peak_rss_bytes": compiler_usage.ru_maxrss * rss_scale,
        "cpu_user_seconds": usage.ru_utime,
        "cpu_system_seconds": usage.ru_stime,
        "compiler_child_cpu_user_seconds": compiler_usage.ru_utime,
        "compiler_child_cpu_system_seconds": compiler_usage.ru_stime,
        "artifacts_bytes": artifacts,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def _tool_version(name: str) -> str:
    result = subprocess.run([name, "--version"], text=True, capture_output=True, check=True)
    return result.stdout.splitlines()[0]


def main() -> None:
    parser = ArgumentParser(description="Compare baseline and blocked native MatMul")
    parser.add_argument("--output", type=Path, default=Path("build/tiled-matmul"))
    parser.add_argument("--m", type=int, default=32)
    parser.add_argument("--k", type=int, default=48)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--tile-m", type=int, default=16)
    parser.add_argument("--tile-n", type=int, default=16)
    parser.add_argument("--tile-k", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--worker", choices=("baseline", "tiled"), help="internal subprocess mode")
    args = parser.parse_args()
    shape = (args.m, args.k, args.n)
    tile_shape = (args.tile_m, args.tile_n)
    if args.worker:
        result = _run_variant(
            args.worker, args.output, shape, tile_shape, args.seed, args.repeats, args.warmups, args.tile_k
        )
        if result["status"] != "ok":
            raise SystemExit(f"{args.worker}: accuracy failed")
        return
    summary = run_experiment(
        args.output, shape, tile_shape, args.seed, args.repeats, args.warmups, args.reverse, args.tile_k
    )
    for variant, result in summary["variants"].items():
        print(f"{variant}: {result['timing']['median_ns'] / 1000:.1f} us/call, {result['status']}")
    print(f"saved: {args.output / 'summary.json'}")


if __name__ == "__main__":
    main()
