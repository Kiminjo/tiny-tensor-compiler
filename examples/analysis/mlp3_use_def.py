"""M5 준비 예제: 3층 MLP Graph IR의 use-def 분석을 출력한다.

실행:
    uv run python examples/analysis/mlp3_use_def.py

이 예제는 아직 fusion을 수행하지 않는다. 각 node 결과가 몇 번 쓰이는지 눈으로
확인해서, 다음 단계에서 어떤 node를 안전하게 합칠 수 있는지 판단하는 재료를 만든다.
"""

from __future__ import annotations

from pathlib import Path

from tiny_tensor_compiler import format_use_def, format_use_def_node, trace


def model(x, w1, b1, w2, b2, w3, b3):
    """기본 3층 MLP. 각 중간 결과가 다음 node 하나에만 쓰이는 깔끔한 chain이다."""

    hidden1 = (x @ w1 + b1).relu()
    hidden2 = (hidden1 @ w2 + b2).relu()
    return hidden2 @ w3 + b3


def model_2(x, w1, b1, w2, w3, b3):
    """첫 번째 bias `b1`을 두 hidden layer에서 재사용하는 use-def 학습용 모델.

    `b1`의 uses가 2가 되므로, 여러 consumer가 있는 값을 fusion 때 어떻게
    조심해야 하는지 보여준다.
    """

    hidden1 = (x @ w1 + b1).relu()
    hidden2 = (hidden1 @ w2 + b1).relu()
    return hidden2 @ w3 + b3


def main() -> None:
    """두 모델의 Graph IR을 만들고 use-def 표를 출력/저장한다."""

    graph, _ = trace(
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
    graph_2, _ = trace(
        model_2,
        {
            "x": (2, 3),
            "w1": (3, 4),
            "b1": (4,),
            "w2": (4, 4),
            "w3": (4, 2),
            "b3": (2,),
        },
    )

    artifact_dir = Path("docs/fusion-baselines")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    _print_and_save_use_def(
        "3-layer MLP use-def",
        graph,
        artifact_dir / "mlp3_use_def.txt",
    )
    _print_and_save_use_def(
        "3-layer MLP with reused b1 use-def",
        graph_2,
        artifact_dir / "mlp3_reused_b1_use_def.txt",
    )
    _print_and_save_use_def_excerpt(
        "Reused b1 use-def excerpt",
        graph_2,
        node_id=2,
        output_path=artifact_dir / "mlp3_reused_b1_use_def_excerpt.txt",
    )


def _print_and_save_use_def(title: str, graph, output_path: Path) -> None:
    """하나의 graph에 대한 use-def 표를 터미널과 파일에 동시에 남긴다."""

    # 이 표는 MLIR/SSA 덤프처럼 "정의된 값(def)" 아래에 "사용자(users)"를 붙인다.
    # uses=1은 fusion 후보, uses=2 이상은 buffer 제거 주의 신호로 읽으면 된다.
    use_def_text = format_use_def(graph)
    output_path.write_text(use_def_text, encoding="utf-8")

    print(f"=== {title} ===")
    print(use_def_text, end="")
    print("=== Use-def Artifact ===")
    print(output_path)
    print()


def _print_and_save_use_def_excerpt(title: str, graph, node_id: int, output_path: Path) -> None:
    """공부하기 좋은 node 하나의 use-def 블록만 따로 발췌한다."""

    use_def_text = format_use_def_node(graph, node_id)
    output_path.write_text(use_def_text, encoding="utf-8")

    print(f"=== {title} ===")
    print(use_def_text, end="")
    print("=== Use-def Excerpt Artifact ===")
    print(output_path)
    print()


if __name__ == "__main__":
    main()
