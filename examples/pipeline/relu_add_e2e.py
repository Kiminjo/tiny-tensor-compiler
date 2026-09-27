"""M3 최소 e2e 예제: Graph IR에서 native 실행까지 한 번 관통한다.

실행:
    uv run python examples/pipeline/relu_add_e2e.py

이 예제의 의도는 "우리가 직접 만든 부분"과 "기존 MLIR/LLVM CLI에 맡기는 부분"의
경계를 눈으로 확인하는 것이다.

직접 구현한 부분:
    trace -> NodeGraph -> emit_mlir

기존 툴체인에 맡기는 부분:
    mlir-opt -> mlir-translate -> llc -> clang
"""

from __future__ import annotations

import ctypes
import shutil
import tempfile
from pathlib import Path

from tiny_tensor_compiler import emit_mlir, evaluate, trace
from tiny_tensor_compiler.native import build_shared_library_from_llvm_ir
from tiny_tensor_compiler.toolchain import Toolchain, lower_mlir_to_llvm_ir, verify_mlir_text


def model(x):
    return (x + 1).relu()


def main() -> None:
    # 1단계: Python 함수를 fake Tensor로 실행해서 우리 Graph IR을 만든다.
    graph, output = trace(model, {"x": (3,)})
    reference = evaluate(graph, output, {"x": [-2.0, 0.5, 3.0]})

    print("=== Graph IR ===")
    print(graph.pretty())

    # 2단계: 우리가 만든 emitter로 Graph IR을 MLIR 텍스트로 낮춘다.
    # 함수 이름은 native shared library에서 ctypes로 찾을 symbol 이름이기도 하다.
    mlir_text = emit_mlir(graph, output, function_name="relu_add")

    print()
    print("=== MLIR ===")
    print(mlir_text, end="")

    # 3단계: 여기부터는 기존 CLI 툴체인에 맡긴다. 이 프로젝트는 MLIR/LLVM 자체를
    # 다시 구현하지 않고, 우리가 만든 MLIR이 실제 backend로 연결되는지만 확인한다.
    toolchain = _toolchain()
    print()
    print("=== Toolchain ===")
    print("mlir-opt:", toolchain.mlir_opt)
    print("mlir-translate:", toolchain.mlir_translate)
    print("llc:", toolchain.llc)
    print("clang:", toolchain.clang)

    verify_mlir_text(mlir_text, toolchain)
    print("[ok] mlir-opt verified emitted MLIR")

    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    print("[ok] mlir-opt lowered MLIR dialects and mlir-translate produced LLVM IR")

    print()
    print("=== LLVM IR preview ===")
    print(_preview_text(llvm_ir, max_lines=24), end="")

    with tempfile.TemporaryDirectory(prefix="tiny-tensor-compiler-") as tmp:
        # build_shared_library_from_llvm_ir는 이 디렉터리에 .ll, .o, .dylib/.so를 쓴다.
        # TemporaryDirectory를 쓰기 때문에 예제 실행이 끝나면 파일은 자동 삭제된다.
        print()
        print("=== Native build ===")
        print("[build] temporary output directory:", tmp)
        library_path = build_shared_library_from_llvm_ir(
            llvm_ir,
            Path(tmp),
            module_name="relu_add",
            toolchain=toolchain,
        )
        print("[build] LLVM IR file:", Path(tmp) / "relu_add.ll")
        print("[build] object file:", Path(tmp) / "relu_add.o")
        print("[build] shared library:", library_path)
        print("[ok] llc compiled LLVM IR and clang linked the shared library")
        native = _run_native_relu_add(library_path)

    print()
    print("=== Results ===")
    print("reference:", reference)
    print("native:", native)


def _run_native_relu_add(library_path: Path) -> list[float]:
    """ctypes로 native 함수 `relu_add(float* x, float* out)`를 호출한다."""

    library = ctypes.CDLL(str(library_path))
    library.relu_add.argtypes = [ctypes.POINTER(ctypes.c_float)] * 2
    library.relu_add.restype = None

    x = (ctypes.c_float * 3)(-2.0, 0.5, 3.0)
    out = (ctypes.c_float * 3)()
    library.relu_add(x, out)
    return list(out)


def _preview_text(text: str, max_lines: int) -> str:
    """긴 LLVM IR 중 앞부분만 보여준다. 전체 파일은 native build 단계에서 임시 저장된다."""

    lines = text.splitlines()
    preview = "\n".join(lines[:max_lines])
    if len(lines) > max_lines:
        preview += f"\n... ({len(lines) - max_lines} more lines)"
    return preview + "\n"


def _toolchain() -> Toolchain:
    """PATH를 우선하되, macOS Homebrew LLVM 기본 위치도 예제 편의를 위해 본다."""

    return Toolchain(
        mlir_opt=_resolve_tool("mlir-opt"),
        mlir_translate=_resolve_tool("mlir-translate"),
        llc=_resolve_tool("llc"),
        clang=_resolve_tool("clang"),
    )


def _resolve_tool(name: str) -> str:
    tool = shutil.which(name)
    if tool is not None:
        return tool

    homebrew_tool = Path("/opt/homebrew/opt/llvm/bin") / name
    if homebrew_tool.exists():
        return str(homebrew_tool)

    raise FileNotFoundError(f"Required CLI tool not found: {name}")


if __name__ == "__main__":
    main()
