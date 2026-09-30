"""M4 예제: 3층 MLP를 Graph IR에서 native 실행까지 관통한다.

실행:
    uv run python examples/pipeline/mlp3_native_e2e.py

이 예제는 fusion 전 baseline이다. 각 Linear/ReLU 결과를 중간 `memref` 버퍼에
저장하고 다음 노드가 다시 읽는다. 그래서 나중에 fusion을 추가하면 어떤 loop와
temp buffer가 사라지는지 비교하기 쉽다.
"""

from __future__ import annotations

import ctypes
import shutil
import tempfile
from pathlib import Path

from tiny_tensor_compiler import emit_mlir, evaluate, trace
from tiny_tensor_compiler.native import build_shared_library_from_llvm_ir
from tiny_tensor_compiler.toolchain import Toolchain, lower_mlir_to_llvm_ir, verify_mlir_text


def model(x, w1, b1, w2, b2, w3, b3):
    hidden1 = (x @ w1 + b1).relu()
    hidden2 = (hidden1 @ w2 + b2).relu()
    return hidden2 @ w3 + b3


def main() -> None:
    input_specs = {
        "x": (2, 3),
        "w1": (3, 4),
        "b1": (4,),
        "w2": (4, 3),
        "b2": (3,),
        "w3": (3, 2),
        "b3": (2,),
    }
    input_values = {
        "x": [[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]],
        "w1": [[0.5, -1.0, 2.0, 0.0], [1.5, 0.25, -0.5, 1.0], [-1.0, 2.0, 0.75, -0.25]],
        "b1": [0.1, -0.2, 0.3, 0.4],
        "w2": [[1.0, -0.5, 0.25], [0.0, 2.0, -1.0], [-1.5, 0.5, 1.0], [0.75, -0.25, 0.5]],
        "b2": [-0.3, 0.2, 0.1],
        "w3": [[1.0, -1.0], [0.5, 0.25], [-0.75, 1.5]],
        "b3": [0.7, -0.4],
    }

    # 1단계: fake Tensor 실행으로 3층 MLP의 Graph IR을 기록한다.
    graph, output = trace(model, input_specs)
    reference = evaluate(graph, output, input_values)

    print("=== Graph IR ===")
    graph_text = graph.pretty()
    print(graph_text)

    artifact_dir = Path("docs/fusion-baselines")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    graph_text_path = artifact_dir / "mlp3_buffer_pipeline.graph.txt"
    graph_image_path = artifact_dir / "mlp3_buffer_pipeline.graph.png"
    graph_text_path.write_text(graph_text + "\n", encoding="utf-8")
    graph.save_image(graph_image_path)
    print()
    print("=== Graph Artifacts ===")
    print(graph_text_path)
    print(graph_image_path)

    # 2단계: 현재 baseline emitter로 전체 MLIR을 출력한다.
    # 여기서는 fusion 없이 각 중간 tensor를 temp memref에 저장한다.
    mlir_text = emit_mlir(graph, output, function_name="mlp3")
    mlir_path = artifact_dir / "mlp3_buffer_pipeline.mlir"
    mlir_path.write_text(mlir_text, encoding="utf-8")

    print()
    print("=== MLIR ===")
    print(mlir_text, end="")
    print("=== MLIR Artifact ===")
    print(mlir_path)

    toolchain = _toolchain()
    print()
    print("=== Toolchain ===")
    print("mlir-opt:", toolchain.mlir_opt)
    print("mlir-translate:", toolchain.mlir_translate)
    print("llc:", toolchain.llc)
    print("clang:", toolchain.clang)

    # 3단계: MLIR verifier, LLVM lowering, shared library build까지 기존 CLI에 맡긴다.
    verify_mlir_text(mlir_text, toolchain)
    print("[ok] mlir-opt verified emitted MLIR")

    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    print("[ok] mlir-opt lowered MLIR dialects and mlir-translate produced LLVM IR")

    with tempfile.TemporaryDirectory(prefix="tiny-tensor-compiler-") as tmp:
        print()
        print("=== Native build ===")
        print("[build] temporary output directory:", tmp)
        library_path = build_shared_library_from_llvm_ir(
            llvm_ir,
            Path(tmp),
            module_name="mlp3",
            toolchain=toolchain,
        )
        print("[build] LLVM IR file:", Path(tmp) / "mlp3.ll")
        print("[build] object file:", Path(tmp) / "mlp3.o")
        print("[build] shared library:", library_path)
        print("[ok] llc compiled LLVM IR and clang linked the shared library")
        native = _run_native_mlp3(library_path, input_values)

    print()
    print("=== Results ===")
    print("reference:", reference)
    print("native:", native)


def _run_native_mlp3(library_path: Path, input_values: dict[str, list]) -> list[float]:
    """빌드된 dylib/shared library 안의 native 함수 `mlp3(..., out)`를 호출한다."""

    # clang이 만든 동적 라이브러리를 현재 Python 프로세스에 로드한다.
    # 여기서부터는 MLIR 텍스트가 아니라 실제 기계어로 컴파일된 함수를 호출한다.
    library = ctypes.CDLL(str(library_path))

    # ELI5: native 함수는 Python list를 직접 받을 줄 모른다.
    # 그래서 "이 배열은 메모리의 여기서 시작해요"라는 주소표를 넘긴다.
    # 그 주소표가 C 세계에서는 `float*`, ctypes에서는 `POINTER(c_float)`다.
    #
    # mlp3 함수는 입력 배열 7개(x, w1, b1, w2, b2, w3, b3)와
    # 결과를 써 넣을 output 배열 1개를 받으므로, 총 8개의 float 배열 주소를 받는다.
    # 이 개수나 순서가 틀리면 native 함수가 엉뚱한 메모리를 읽거나 쓸 수 있다.
    library.mlp3.argtypes = [ctypes.POINTER(ctypes.c_float)] * 8

    # native 함수는 값을 return하지 않고, 마지막 out buffer를 채우는 방식이다.
    # 그래서 Python 관점의 return type은 None으로 둔다.
    library.mlp3.restype = None

    # Python nested list로 들고 있던 입력 텐서를 row-major 1D float 배열로 편다.
    # memref<2x3xf32> 같은 MLIR buffer는 native 호출 경계에서 연속된 float*로 전달된다.
    x = _float_array(_flatten_2d(input_values["x"]))
    w1 = _float_array(_flatten_2d(input_values["w1"]))
    b1 = _float_array(input_values["b1"])
    w2 = _float_array(_flatten_2d(input_values["w2"]))
    b2 = _float_array(input_values["b2"])
    w3 = _float_array(_flatten_2d(input_values["w3"]))
    b3 = _float_array(input_values["b3"])

    # 출력 shape는 (2, 2)이므로 float 4개짜리 빈 buffer를 준비한다.
    # native 함수가 이 배열의 내용을 직접 채우고, Python은 호출 뒤에 값을 읽는다.
    out = (ctypes.c_float * 4)()

    # 실제 native 실행 지점이다. 인자 순서는 MLIR 함수 시그니처와 정확히 같아야 한다.
    # `out`은 마지막 인자로 넘겨지고, 함수 실행이 끝나면 결과가 그 안에 들어 있다.
    library.mlp3(x, w1, b1, w2, b2, w3, b3, out)

    # ctypes 배열을 Python list로 바꿔 reference interpreter 결과와 비교하기 쉽게 만든다.
    return list(out)


def _flatten_2d(values: list[list[float]]) -> list[float]:
    # 2D 표처럼 보이는 값을 native 함수에 넘기기 쉬운 row-major 1D 배열로 편다.
    return [item for row in values for item in row]


def _float_array(values: list[float]):
    # Python list를 C 함수가 `float*`로 받을 수 있는 ctypes float 배열로 바꾼다.
    return (ctypes.c_float * len(values))(*values)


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
