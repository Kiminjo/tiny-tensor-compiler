from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
from pathlib import Path

import pytest

from tiny_tensor_compiler import emit_mlir, evaluate, trace
from tiny_tensor_compiler.native import build_shared_library_from_llvm_ir, shared_library_suffix
from tiny_tensor_compiler.toolchain import Toolchain, lower_mlir_to_llvm_ir, verify_mlir_text

ROOT = Path(__file__).resolve().parents[1]


def test_shared_library_suffix_matches_platform() -> None:
    suffix = shared_library_suffix()

    if platform.system() == "Darwin":
        assert suffix == ".dylib"
    elif platform.system() == "Windows":
        assert suffix == ".dll"
    else:
        assert suffix == ".so"


def test_build_shared_library_requires_native_tools(tmp_path: Path) -> None:
    toolchain = Toolchain(
        mlir_opt="mlir-opt",
        mlir_translate="mlir-translate",
        llc=None,
        clang=None,
    )

    with pytest.raises(FileNotFoundError, match="llc"):
        build_shared_library_from_llvm_ir("define void @main\\(\\) { ret void }", tmp_path, toolchain=toolchain)


def test_run_command_raises_on_failure() -> None:
    from tiny_tensor_compiler.native import _run_command

    with pytest.raises(subprocess.CalledProcessError):
        _run_command(["python", "-c", "raise SystemExit(9)"])


@pytest.mark.skipif(shutil.which("mlir-opt") is None, reason="MLIR/LLVM 도구가 PATH에 없음")
def test_hand_written_add_one_mlir_runs_natively(tmp_path: Path) -> None:
    # 목적: 손으로 쓴 MLIR이 verify → LLVM IR → 공유 라이브러리 → ctypes 호출까지 이어지는지
    # 실패하면 `lower_mlir_to_llvm_ir`의 pass 목록, `build_shared_library_from_llvm_ir`를 확인
    # 제외: emitter 자동 생성(다음 단계), 입력 shape 검사
    mlir_text = (ROOT / "examples" / "mlir" / "add_one.mlir").read_text(encoding="utf-8")

    verify_mlir_text(mlir_text)
    llvm_ir = lower_mlir_to_llvm_ir(mlir_text)
    library_path = build_shared_library_from_llvm_ir(llvm_ir, tmp_path, module_name="add_one")

    # bare pointer 호출 규약이라 memref 하나가 float 포인터 하나로 넘어간다
    library = ctypes.CDLL(str(library_path))
    library.add_one.argtypes = [ctypes.POINTER(ctypes.c_float)] * 2
    library.add_one.restype = None

    x = (ctypes.c_float * 3)(-2.0, 0.5, 3.0)
    out = (ctypes.c_float * 3)()
    library.add_one(x, out)

    assert list(out) == [-1.0, 1.5, 4.0]


def test_emitted_matmul_mlir_runs_natively(tmp_path: Path) -> None:
    # 목적: emitter가 만든 matmul reduction loop가 native 실행에서도 올바른 값을 내는지 확인한다.
    # 실패하면 `emit_mlir`의 matmul 인덱싱, scf.for iter_args, 또는 ctypes 호출 규약을 확인한다.
    # 제외: bias add, relu, 중간 버퍼. 이 테스트는 matmul 단독 lowering의 수치 의미만 검증한다.
    toolchain = _test_toolchain()
    graph, output = trace(lambda x, w: x @ w, {"x": (2, 3), "w": (3, 2)})
    mlir_text = emit_mlir(graph, output, function_name="matmul")

    verify_mlir_text(mlir_text, toolchain)
    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    library_path = build_shared_library_from_llvm_ir(llvm_ir, tmp_path, module_name="matmul", toolchain=toolchain)

    library = ctypes.CDLL(str(library_path))
    library.matmul.argtypes = [ctypes.POINTER(ctypes.c_float)] * 3
    library.matmul.restype = None

    x = (ctypes.c_float * 6)(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    w = (ctypes.c_float * 6)(7.0, 8.0, 9.0, 10.0, 11.0, 12.0)
    out = (ctypes.c_float * 4)()
    library.matmul(x, w, out)

    assert list(out) == [58.0, 64.0, 139.0, 154.0]


def test_emitted_matmul_bias_add_mlir_matches_interpreter_natively(tmp_path: Path) -> None:
    # 목적: `x @ w + b`가 interpreter 기준값과 native 실행에서 같은지 확인한다.
    # 실패하면 `emit_mlir`의 temp buffer 저장/로드, bias `%n` 인덱싱, 또는 memref.dealloc 위치를 확인한다.
    # 제외: relu, 다층 MLP, transpose. 이번 테스트는 buffer 기반 bias add의 수치 의미만 검증한다.
    toolchain = _test_toolchain()
    graph, output = trace(lambda x, w, b: x @ w + b, {"x": (2, 3), "w": (3, 2), "b": (2,)})
    mlir_text = emit_mlir(graph, output, function_name="linear")

    verify_mlir_text(mlir_text, toolchain)
    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    library_path = build_shared_library_from_llvm_ir(llvm_ir, tmp_path, module_name="linear", toolchain=toolchain)

    library = ctypes.CDLL(str(library_path))
    library.linear.argtypes = [ctypes.POINTER(ctypes.c_float)] * 4
    library.linear.restype = None

    x_values = [[1.0, -2.0, 3.0], [-1.0, 0.0, 2.0]]
    w_values = [[2.0, -1.0], [0.5, 4.0], [-3.0, 2.0]]
    b_values = [10.0, -1.0]
    expected = evaluate(graph, output, {"x": x_values, "w": w_values, "b": b_values})

    x = (ctypes.c_float * 6)(1.0, -2.0, 3.0, -1.0, 0.0, 2.0)
    w = (ctypes.c_float * 6)(2.0, -1.0, 0.5, 4.0, -3.0, 2.0)
    b = (ctypes.c_float * 2)(10.0, -1.0)
    out = (ctypes.c_float * 4)()
    library.linear(x, w, b, out)

    assert list(out) == [item for row in expected for item in row]


def test_tiled_matmul_bias_relu_matches_baseline_natively(tmp_path: Path) -> None:
    # 전체 파이프라인: 홀수 shape의 MatMul 타일 루프가 중간 버퍼·bias·ReLU와 함께 정확한지 확인한다.
    # 실패하면 공통 emitter의 노드 연결, 타일 경계 또는 ctypes 인자 순서를 확인한다.
    # 제외: 성능 우열. K 축의 마지막 불완전 블록까지 정확성을 확인한다.
    toolchain = _test_toolchain()
    graph, output = trace(
        lambda x, w, b: (x @ w + b).relu(),
        {"x": (5, 7), "w": (7, 6), "b": (6,)},
    )
    values = {
        "x": [[float((row * 7 + col) % 9 - 4) for col in range(7)] for row in range(5)],
        "w": [[float((depth * 6 + col) % 5 - 2) for col in range(6)] for depth in range(7)],
        "b": [0.5] * 6,
    }
    expected = _flatten_2d(evaluate(graph, output, values))
    outputs = []
    for name, tile_shape in (("baseline", None), ("tiled", (4, 3))):
        mlir_text = emit_mlir(graph, output, function_name="linear_relu", tile_shape=tile_shape)
        verify_mlir_text(mlir_text, toolchain)
        llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
        library_path = build_shared_library_from_llvm_ir(
            llvm_ir, tmp_path / name, module_name=name, toolchain=toolchain
        )
        native = ctypes.CDLL(str(library_path)).linear_relu
        native.argtypes = [ctypes.POINTER(ctypes.c_float)] * 4
        native.restype = None
        result = (ctypes.c_float * 30)()
        inputs = (
            _float_array(_flatten_2d(values["x"])),
            _float_array(_flatten_2d(values["w"])),
            _float_array(values["b"]),
        )
        native(*inputs, result)
        first = list(result)
        # 같은 output 버퍼에 재실행해도 K 블록 누적의 초기화가 누락되지 않아야 한다.
        native(*inputs, result)
        assert list(result) == first
        outputs.append(list(result))

    assert outputs[0] == pytest.approx(expected)
    assert outputs[1] == pytest.approx(expected)
    assert outputs[0] == outputs[1]


def test_emitted_three_layer_mlp_mlir_matches_interpreter_natively(tmp_path: Path) -> None:
    # 목적: M4 목표인 여러 Linear/ReLU 조각이 native 실행까지 이어지는지 확인한다.
    # 실패하면 `emit_mlir`의 일반 buffer pipeline, 중간 버퍼 수명, 또는 ctypes 인자 순서를 확인한다.
    # 제외: fusion과 성능 측정. 여기서는 baseline이 interpreter와 같은 값인지에만 집중한다.
    def model(x, w1, b1, w2, b2, w3, b3):
        hidden1 = (x @ w1 + b1).relu()
        hidden2 = (hidden1 @ w2 + b2).relu()
        return hidden2 @ w3 + b3

    toolchain = _test_toolchain()
    graph, output = trace(
        model,
        {
            "x": (2, 3),
            "w1": (3, 4),
            "b1": (4,),
            "w2": (4, 3),
            "b2": (3,),
            "w3": (3, 2),
            "b3": (2,),
        },
    )
    mlir_text = emit_mlir(graph, output, function_name="mlp3")

    verify_mlir_text(mlir_text, toolchain)
    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    library_path = build_shared_library_from_llvm_ir(llvm_ir, tmp_path, module_name="mlp3", toolchain=toolchain)

    library = ctypes.CDLL(str(library_path))
    library.mlp3.argtypes = [ctypes.POINTER(ctypes.c_float)] * 8
    library.mlp3.restype = None

    input_values = {
        "x": [[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]],
        "w1": [[0.5, -1.0, 2.0, 0.0], [1.5, 0.25, -0.5, 1.0], [-1.0, 2.0, 0.75, -0.25]],
        "b1": [0.1, -0.2, 0.3, 0.4],
        "w2": [[1.0, -0.5, 0.25], [0.0, 2.0, -1.0], [-1.5, 0.5, 1.0], [0.75, -0.25, 0.5]],
        "b2": [-0.3, 0.2, 0.1],
        "w3": [[1.0, -1.0], [0.5, 0.25], [-0.75, 1.5]],
        "b3": [0.7, -0.4],
    }
    expected = evaluate(graph, output, input_values)

    x = _float_array(_flatten_2d(input_values["x"]))
    w1 = _float_array(_flatten_2d(input_values["w1"]))
    b1 = _float_array(input_values["b1"])
    w2 = _float_array(_flatten_2d(input_values["w2"]))
    b2 = _float_array(input_values["b2"])
    w3 = _float_array(_flatten_2d(input_values["w3"]))
    b3 = _float_array(input_values["b3"])
    out = (ctypes.c_float * 4)()

    library.mlp3(x, w1, b1, w2, b2, w3, b3, out)

    assert list(out) == pytest.approx(_flatten_2d(expected))


def test_emitted_three_layer_mlp_can_run_repeatedly_with_reused_output(tmp_path: Path) -> None:
    # 목적: M4 마무리 검증으로 같은 native 함수를 여러 번 호출해도 입력 변경과 output 재사용이 안전한지 확인한다.
    # 실패하면 `emit_mlir`의 temp buffer alloc/dealloc 위치, output store 범위, 또는 ctypes 호출 규약을 확인한다.
    # 제외: fusion과 성능 측정. 여기서는 반복 호출에서 메모리 수명과 결과 오염이 없는지만 검증한다.
    def model(x, w1, b1, w2, b2, w3, b3):
        hidden1 = (x @ w1 + b1).relu()
        hidden2 = (hidden1 @ w2 + b2).relu()
        return hidden2 @ w3 + b3

    toolchain = _test_toolchain()
    graph, output = trace(
        model,
        {
            "x": (2, 3),
            "w1": (3, 4),
            "b1": (4,),
            "w2": (4, 3),
            "b2": (3,),
            "w3": (3, 2),
            "b3": (2,),
        },
    )
    mlir_text = emit_mlir(graph, output, function_name="mlp3_repeat")

    verify_mlir_text(mlir_text, toolchain)
    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    library_path = build_shared_library_from_llvm_ir(
        llvm_ir,
        tmp_path,
        module_name="mlp3_repeat",
        toolchain=toolchain,
    )

    library = ctypes.CDLL(str(library_path))
    library.mlp3_repeat.argtypes = [ctypes.POINTER(ctypes.c_float)] * 8
    library.mlp3_repeat.restype = None

    fixed_weights = {
        "w1": [[0.5, -1.0, 2.0, 0.0], [1.5, 0.25, -0.5, 1.0], [-1.0, 2.0, 0.75, -0.25]],
        "b1": [0.1, -0.2, 0.3, 0.4],
        "w2": [[1.0, -0.5, 0.25], [0.0, 2.0, -1.0], [-1.5, 0.5, 1.0], [0.75, -0.25, 0.5]],
        "b2": [-0.3, 0.2, 0.1],
        "w3": [[1.0, -1.0], [0.5, 0.25], [-0.75, 1.5]],
        "b3": [0.7, -0.4],
    }
    input_runs = [
        {"x": [[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]], **fixed_weights},
        {"x": [[-3.0, 1.0, 2.0], [4.0, -0.5, 0.25]], **fixed_weights},
        {"x": [[0.0, 0.0, 0.0], [2.0, -1.0, 1.0]], **fixed_weights},
    ]

    w1 = _float_array(_flatten_2d(fixed_weights["w1"]))
    b1 = _float_array(fixed_weights["b1"])
    w2 = _float_array(_flatten_2d(fixed_weights["w2"]))
    b2 = _float_array(fixed_weights["b2"])
    w3 = _float_array(_flatten_2d(fixed_weights["w3"]))
    b3 = _float_array(fixed_weights["b3"])
    out = (ctypes.c_float * 4)(999.0, 999.0, 999.0, 999.0)

    for input_values in input_runs * 3:
        expected = _flatten_2d(evaluate(graph, output, input_values))
        x = _float_array(_flatten_2d(input_values["x"]))

        # 더러운 output buffer를 재사용한다. native 함수가 모든 output 원소를
        # 다시 store하지 않으면 999.0 또는 직전 호출 결과가 남아 테스트가 실패한다.
        for index in range(len(out)):
            out[index] = 999.0

        library.mlp3_repeat(x, w1, b1, w2, b2, w3, b3, out)

        assert list(out) == pytest.approx(expected)
        assert 999.0 not in list(out)


def test_optimized_three_layer_mlp_fuses_add_relu_and_matches_interpreter(tmp_path: Path) -> None:
    # 목적: M5 첫 fusion인 단일 소비자 `add -> relu` 제거가 native 결과를 바꾸지 않는지 확인한다.
    # 실패하면 `emit_mlir(optimize=True)`의 use-def 조건, fused add+relu lowering, 또는 ctypes 호출을 확인한다.
    # 제외: matmul까지 포함한 커널 병합과 benchmark. 여기서는 add temp 제거와 수치 일치만 검증한다.
    def model(x, w1, b1, w2, b2, w3, b3):
        hidden1 = (x @ w1 + b1).relu()
        hidden2 = (hidden1 @ w2 + b2).relu()
        return hidden2 @ w3 + b3

    toolchain = _test_toolchain()
    graph, output = trace(
        model,
        {
            "x": (2, 3),
            "w1": (3, 4),
            "b1": (4,),
            "w2": (4, 3),
            "b2": (3,),
            "w3": (3, 2),
            "b3": (2,),
        },
    )
    mlir_text = emit_mlir(graph, output, function_name="mlp3_fused", optimize=True)

    assert "%temp8 = memref.alloc()" not in mlir_text
    assert "%temp11 = memref.alloc()" not in mlir_text
    assert "%biased9 = arith.addf %lhs9, %rhs9 : f32" in mlir_text
    assert "%biased12 = arith.addf %lhs12, %rhs12 : f32" in mlir_text

    verify_mlir_text(mlir_text, toolchain)
    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    library_path = build_shared_library_from_llvm_ir(llvm_ir, tmp_path, module_name="mlp3_fused", toolchain=toolchain)

    library = ctypes.CDLL(str(library_path))
    library.mlp3_fused.argtypes = [ctypes.POINTER(ctypes.c_float)] * 8
    library.mlp3_fused.restype = None

    input_values = {
        "x": [[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]],
        "w1": [[0.5, -1.0, 2.0, 0.0], [1.5, 0.25, -0.5, 1.0], [-1.0, 2.0, 0.75, -0.25]],
        "b1": [0.1, -0.2, 0.3, 0.4],
        "w2": [[1.0, -0.5, 0.25], [0.0, 2.0, -1.0], [-1.5, 0.5, 1.0], [0.75, -0.25, 0.5]],
        "b2": [-0.3, 0.2, 0.1],
        "w3": [[1.0, -1.0], [0.5, 0.25], [-0.75, 1.5]],
        "b3": [0.7, -0.4],
    }
    expected = _flatten_2d(evaluate(graph, output, input_values))

    x = _float_array(_flatten_2d(input_values["x"]))
    w1 = _float_array(_flatten_2d(input_values["w1"]))
    b1 = _float_array(input_values["b1"])
    w2 = _float_array(_flatten_2d(input_values["w2"]))
    b2 = _float_array(input_values["b2"])
    w3 = _float_array(_flatten_2d(input_values["w3"]))
    b3 = _float_array(input_values["b3"])
    out = (ctypes.c_float * 4)()

    library.mlp3_fused(x, w1, b1, w2, b2, w3, b3, out)

    assert list(out) == pytest.approx(expected)


def test_optimized_shared_add_relu_graph_keeps_shared_value_and_matches_interpreter(tmp_path: Path) -> None:
    # 목적: 공유 중간값 때문에 fusion을 생략한 optimized 경로도 native 결과가 맞는지 확인한다.
    # 실패하면 temp 유지 조건, add/relu lowering, 또는 ctypes 호출 순서를 확인한다.
    # 제외: benchmark. 여기서는 안전한 생략과 수치 일치만 본다.
    def model(x, w, b):
        linear = x @ w + b
        return linear.relu() + linear

    toolchain = _test_toolchain()
    graph, output = trace(model, {"x": (2, 3), "w": (3, 2), "b": (2,)})
    mlir_text = emit_mlir(graph, output, function_name="shared_add_not_fused", optimize=True)

    assert "%temp4 = memref.alloc()" in mlir_text

    verify_mlir_text(mlir_text, toolchain)
    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    library_path = build_shared_library_from_llvm_ir(
        llvm_ir,
        tmp_path,
        module_name="shared_add_not_fused",
        toolchain=toolchain,
    )

    library = ctypes.CDLL(str(library_path))
    library.shared_add_not_fused.argtypes = [ctypes.POINTER(ctypes.c_float)] * 4
    library.shared_add_not_fused.restype = None

    input_values = {
        "x": [[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]],
        "w": [[0.5, -1.0], [1.5, 0.25], [-1.0, 2.0]],
        "b": [0.1, -0.2],
    }
    expected = _flatten_2d(evaluate(graph, output, input_values))

    x = _float_array(_flatten_2d(input_values["x"]))
    w = _float_array(_flatten_2d(input_values["w"]))
    b = _float_array(input_values["b"])
    out = (ctypes.c_float * 4)()

    library.shared_add_not_fused(x, w, b, out)

    assert list(out) == pytest.approx(expected)


def _flatten_2d(values: list[list[float]]) -> list[float]:
    return [item for row in values for item in row]


def _float_array(values: list[float]):
    return (ctypes.c_float * len(values))(*values)


def _test_toolchain() -> Toolchain:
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

    pytest.skip(f"required CLI tool not found: {name}")
