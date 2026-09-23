from __future__ import annotations

import subprocess

import pytest

from tiny_tensor_compiler.toolchain import _run_text_pipeline


def test_run_text_pipeline_sends_stdin_to_subprocess() -> None:
    result = _run_text_pipeline(
        [
            "python",
            "-c",
            "import sys; print(sys.stdin.read().upper())",
        ],
        "mlir text",
    )

    assert result.stdout == "MLIR TEXT\n"


def test_run_text_pipeline_raises_on_subprocess_failure() -> None:
    with pytest.raises(subprocess.CalledProcessError):
        _run_text_pipeline(["python", "-c", "raise SystemExit(7)"], "")
