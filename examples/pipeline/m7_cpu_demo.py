"""M7 재현 예제: Graph IR부터 CPU 결과까지 한 명령으로 확인한다."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from tiny_tensor_compiler import compile_graph, evaluate, trace


def main() -> None:
    parser = ArgumentParser(description="Run the complete tiny tensor CPU pipeline")
    parser.add_argument("--output", type=Path, default=Path("build/m7-cpu-demo"))
    args = parser.parse_args()

    # 같은 Graph IR을 인터프리터와 컴파일러에 전달해 각 단계의 의미 보존을 비교한다.
    graph, output = trace(
        lambda x, w, b: (x @ w + b).relu(),
        {"x": (2, 3), "w": (3, 2), "b": (2,)},
    )
    values = {
        "x": np.array([[1.0, -2.0, 3.0], [-1.0, 0.0, 2.0]], dtype=np.float32),
        "w": np.array([[2.0, -1.0], [0.5, 4.0], [-3.0, 2.0]], dtype=np.float32),
        "b": np.array([10.0, -1.0], dtype=np.float32),
    }
    reference = evaluate(graph, output, {name: value.tolist() for name, value in values.items()})
    program = compile_graph(graph, output, args.output, optimize=True)
    native = program(**values)
    error = float(np.max(np.abs(np.asarray(reference) - np.asarray(native))))
    result = {"reference": reference, "native": native, "max_abs_error": error}
    (args.output / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not np.allclose(reference, native, atol=1e-5, rtol=1e-4):
        raise SystemExit(f"Native result differs from interpreter: max_abs_error={error}")
    print(f"graph → MLIR → LLVM IR → native: ok (max_abs_error={error:g})")
    print(f"artifacts: {args.output}")


if __name__ == "__main__":
    main()
