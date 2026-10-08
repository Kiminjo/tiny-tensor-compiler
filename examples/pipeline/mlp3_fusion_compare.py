"""M5 예제: 3층 MLP의 fusion 전후 MLIR을 나란히 저장한다.

실행:
    uv run python examples/pipeline/mlp3_fusion_compare.py

이 예제는 benchmark가 아니다. M5의 목적은 실행시간 수치보다, 우리가 직접 만든
최적화가 어떤 중간 버퍼를 없앴는지 MLIR 구조로 설명하는 것이다.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from tiny_tensor_compiler import emit_mlir, trace
from tiny_tensor_compiler.toolchain import Toolchain, verify_mlir_text


def model(x, w1, b1, w2, b2, w3, b3):
    """3층 MLP 예제. 첫 두 Linear 뒤의 add->relu가 fusion 후보가 된다."""

    hidden1 = (x @ w1 + b1).relu()
    hidden2 = (hidden1 @ w2 + b2).relu()
    return hidden2 @ w3 + b3


def main() -> None:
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

    # 같은 Graph IR에서 optimize 스위치만 바꿔 MLIR을 생성한다.
    # 이렇게 해야 "그래프가 달라져서 생긴 차이"가 아니라 "우리 최적화 스위치가 만든 차이"만 볼 수 있다.
    baseline_mlir = emit_mlir(graph, output, function_name="mlp3", optimize=False)
    fused_mlir = emit_mlir(graph, output, function_name="mlp3_fused", optimize=True)

    toolchain = _toolchain()
    verify_mlir_text(baseline_mlir, toolchain)
    verify_mlir_text(fused_mlir, toolchain)

    artifact_dir = Path("docs/fusion-baselines")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = artifact_dir / "mlp3_buffer_pipeline.mlir"
    fused_path = artifact_dir / "mlp3_add_relu_fused.mlir"
    baseline_path.write_text(baseline_mlir, encoding="utf-8")
    fused_path.write_text(fused_mlir, encoding="utf-8")

    baseline_temp_count = baseline_mlir.count("memref.alloc()")
    fused_temp_count = fused_mlir.count("memref.alloc()")
    removed_add_temps = _count_removed_add_relu_temps(baseline_mlir, fused_mlir)

    print("=== M5 Fusion Compare ===")
    print("baseline MLIR:", baseline_path)
    print("fused MLIR:", fused_path)
    print("baseline temp buffers:", baseline_temp_count)
    print("fused temp buffers:", fused_temp_count)
    print("removed add temp buffers:", removed_add_temps)
    print("[ok] baseline and fused MLIR verified")


def _count_removed_add_relu_temps(baseline_mlir: str, fused_mlir: str) -> int:
    """이번 M5에서 제거 대상인 add 결과 temp 개수를 센다.

    현재 3층 MLP의 fusion 후보는 첫 두 hidden layer의 bias add 결과다.
    baseline에서는 `%temp8`, `%temp11`에 저장되고, fused lowering에서는 두 temp가
    사라진다. 이 함수는 예제 출력용이라 일반 optimizer 분석으로 확장하지 않는다.
    """

    removed = 0
    for temp_name in ("%temp8", "%temp11"):
        if f"{temp_name} = memref.alloc()" in baseline_mlir and f"{temp_name} = memref.alloc()" not in fused_mlir:
            removed += 1
    return removed


def _toolchain() -> Toolchain:
    """PATH를 우선하되, macOS Homebrew LLVM 기본 위치도 예제 편의를 위해 본다."""

    return Toolchain(
        mlir_opt=_resolve_tool("mlir-opt"),
        mlir_translate=_resolve_tool("mlir-translate"),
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
