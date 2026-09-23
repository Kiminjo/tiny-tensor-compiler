from __future__ import annotations

import platform
import subprocess
from pathlib import Path

import pytest

from tiny_tensor_compiler.native import build_shared_library_from_llvm_ir, shared_library_suffix
from tiny_tensor_compiler.toolchain import Toolchain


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
