from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
from pathlib import Path

import pytest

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
