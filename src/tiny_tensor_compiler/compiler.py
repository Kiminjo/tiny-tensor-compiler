"""검증된 Graph IR을 CPU 실행 함수로 연결하는 작은 공개 경계.

Graph IR → MLIR → LLVM IR → 공유 라이브러리 → 입력 검사 → native 호출 순서다.
"""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

from tiny_tensor_compiler.emitter import emit_mlir
from tiny_tensor_compiler.graph import NodeGraph, Shape, Tensor
from tiny_tensor_compiler.native import build_shared_library_from_llvm_ir
from tiny_tensor_compiler.toolchain import Toolchain, lower_mlir_to_llvm_ir, verify_mlir_text


@dataclass
class CompiledProgram:
    """컴파일된 함수를 보유하고, 호출 시 입력 계약을 검사한다."""

    library: ctypes.CDLL
    input_shapes: dict[str, Shape]
    output_shape: Shape

    def __call__(self, **inputs: object) -> list:
        # bare pointer 호출은 shape/dtype 정보를 잃는다. 따라서 포인터를 만들기 전에 검사한다.
        missing = self.input_shapes.keys() - inputs.keys()
        extra = inputs.keys() - self.input_shapes.keys()
        if missing:
            raise ValueError(f"Missing input: {min(missing)}")
        if extra:
            raise ValueError(f"Unexpected input: {min(extra)}")

        arrays = []
        for name, expected_shape in self.input_shapes.items():
            try:
                view = memoryview(inputs[name])
            except TypeError as error:
                raise TypeError(f"{name} must expose a float32 buffer") from error
            if view.format != "f" or view.itemsize != ctypes.sizeof(ctypes.c_float):
                raise TypeError(f"{name} must have float32 dtype")
            if view.shape != expected_shape:
                raise ValueError(f"{name} shape must be {expected_shape}, got {view.shape}")
            if not view.c_contiguous:
                raise ValueError(f"{name} must be C-contiguous")
            # 입력은 복사해서 native 코드가 호출자 배열을 바꿀 수 없게 한다.
            arrays.append((ctypes.c_float * math.prod(expected_shape)).from_buffer_copy(view.tobytes()))

        out = (ctypes.c_float * math.prod(self.output_shape))()
        native = self.library.main
        native.argtypes = [ctypes.POINTER(ctypes.c_float)] * (len(arrays) + 1)
        native.restype = None
        native(*arrays, out)
        # 결과를 Python 리스트로 넘겨 공유 라이브러리의 버퍼 수명과 분리한다.
        if len(self.output_shape) == 1:
            return list(out)
        if len(self.output_shape) == 2:
            columns = self.output_shape[1]
            return [list(out[row * columns : (row + 1) * columns]) for row in range(self.output_shape[0])]
        raise NotImplementedError("CompiledProgram supports vector and matrix outputs only")


def compile_graph(
    graph: NodeGraph,
    output: Tensor,
    artifact_dir: Path,
    *,
    optimize: bool = False,
    toolchain: Toolchain | None = None,
) -> CompiledProgram:
    """기존 파이프라인을 연결하고 각 단계의 산출물 또는 오류를 디스크에 남긴다."""

    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "graph.txt").write_text(graph.pretty() + "\n", encoding="utf-8")
    stage = "toolchain"
    try:
        tools = (toolchain or Toolchain.from_path()).require_native_tools()
        _record_toolchain(artifact_dir, tools)
        stage = "emit"
        mlir = emit_mlir(graph, output, function_name="main", optimize=optimize)
        (artifact_dir / "module.mlir").write_text(mlir, encoding="utf-8")
        stage = "verify"
        verify_mlir_text(mlir, tools)
        stage = "lower"
        llvm_ir = lower_mlir_to_llvm_ir(
            mlir, tools, lowered_mlir_path=artifact_dir / "module.lowered.mlir"
        )
        stage = "build"
        library_path = build_shared_library_from_llvm_ir(
            llvm_ir, artifact_dir, module_name="module", toolchain=tools
        )
        input_shapes = {
            node.attrs["name"]: node.shape for node in graph.nodes if node.op == "input"
        }
        (artifact_dir / "failure.json").unlink(missing_ok=True)
        return CompiledProgram(ctypes.CDLL(str(library_path)), input_shapes, output.shape)
    except Exception as error:
        # 실패한 단계와 CLI stderr를 보존해 사용자가 마지막으로 성공한 IR부터 추적할 수 있게 한다.
        detail = (
            error.stderr or str(error)
            if isinstance(error, subprocess.CalledProcessError)
            else str(error)
        )
        (artifact_dir / "failure.json").write_text(
            json.dumps({"stage": stage, "error": detail}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        raise RuntimeError(f"Compilation failed at {stage}: {detail}") from error


def _record_toolchain(artifact_dir: Path, tools: Toolchain) -> None:
    # 실제 호출한 도구 경로와 버전을 기록한다. 벤치마크 수치 재현에도 같은 정보가 필요하다.
    entries = {}
    for name, path in (
        ("mlir-opt", tools.mlir_opt),
        ("mlir-translate", tools.mlir_translate),
        ("llc", tools.llc),
        ("clang", tools.clang),
    ):
        assert path is not None
        result = subprocess.run([path, "--version"], text=True, capture_output=True, check=False)
        entries[name] = {"path": path, "version": result.stdout.splitlines()[0] if result.stdout else ""}
    (artifact_dir / "toolchain.json").write_text(
        json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
