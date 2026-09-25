from __future__ import annotations

import subprocess


def test_graph_capture_example_runs() -> None:
    result = subprocess.run(
        ["python", "examples/graph_capture/relu_add.py"],
        text=True,
        capture_output=True,
        check=True,
    )

    assert "=== relu(x + 1) graph ===" in result.stdout
    assert "%2 = add %0, %1 shape=(3,) dtype=f32 device=cpu" in result.stdout
    assert "result: [0, 1.5, 4.0]" in result.stdout
    assert "=== shared intermediate graph ===" in result.stdout
    assert "result: [-2.0, 8.0, 12.0]" in result.stdout
