# MatMul 타일링 실험

같은 입력으로 일반 MatMul과 M/N/K 타일 MatMul을 각각 컴파일하고 실행한다.
두 경로의 정확성, 생성 IR, 컴파일 시간, 호출 시간, 메모리 사용량을 비교한다.

```bash
uv sync --group benchmark
PATH=/opt/homebrew/opt/llvm/bin:$PATH OMP_NUM_THREADS=1 \
  uv run --group benchmark python examples/benchmark/matmul_tiling.py \
  --m 33 --k 47 --n 65 --tile-m 16 --tile-n 16 --tile-k 16 \
  --repeats 30 --warmups 5 --output build/tiled-matmul/33x47x65
```

`build/tiled-matmul/33x47x65/summary.json`에 비교 결과를, 각 변형의 하위
디렉터리에 MLIR·LLVM IR과 개별 측정값을 저장한다. `--reverse`를 추가하면
실행 순서를 뒤집어 순서에 따른 변동을 확인할 수 있다.

- [일반 MatMul 보고서](non-tiled.md)
- [타일 MatMul 보고서](tiled.md)

2026-10-28 측정에서는 두 경로 모두 정확성 검사를 통과했지만, 실행 순서에 따라
시간이 크게 달라졌다. 따라서 이 결과만으로 타일링의 일관된 속도 이득을 주장하지 않는다.
