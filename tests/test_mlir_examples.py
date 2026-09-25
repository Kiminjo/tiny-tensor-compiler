from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "mlir" / "minimal_add.mlir"


def test_minimal_mlir_example_verifies_and_translates_to_llvm_ir() -> None:
    """예제 MLIR 파일이 실제 MLIR CLI에서 검증되고 LLVM IR로 번역되는지 확인한다."""

    mlir_opt = _resolve_tool("mlir-opt")
    mlir_translate = _resolve_tool("mlir-translate")

    mlir_text = EXAMPLE.read_text(encoding="utf-8")
    verified = subprocess.run(
        [mlir_opt, "--verify-diagnostics"],
        input=mlir_text,
        text=True,
        capture_output=True,
        check=True,
    )

    lowered = subprocess.run(
        [
            mlir_opt,
            "--convert-arith-to-llvm",
            "--convert-func-to-llvm",
            "--reconcile-unrealized-casts",
        ],
        input=verified.stdout or mlir_text,
        text=True,
        capture_output=True,
        check=True,
    )

    translated = subprocess.run(
        [mlir_translate, "--mlir-to-llvmir"],
        input=lowered.stdout,
        text=True,
        capture_output=True,
        check=True,
    )

    assert "define" in translated.stdout
    assert "@add_i32" in translated.stdout


def _resolve_tool(name: str) -> str:
    """PATH 또는 Homebrew LLVM 기본 위치에서 예제 실행용 CLI 도구를 찾는다."""

    tool = shutil.which(name)
    if tool is not None:
        return tool

    homebrew_tool = Path("/opt/homebrew/opt/llvm/bin") / name
    if homebrew_tool.exists():
        return str(homebrew_tool)

    raise FileNotFoundError(f"Required executable '{name}' was not found.")
