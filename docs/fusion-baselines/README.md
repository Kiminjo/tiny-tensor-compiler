# Fusion baseline artifacts

이 디렉터리는 나중에 fusion 최적화를 비교하기 위한 기준 산출물을 보관한다.

## `linear_matmul_bias_buffer`

- 그래프: `x @ w + b`
- 입력 shape: `x=(2, 3)`, `w=(3, 2)`, `b=(2,)`
- 출력 shape: `(2, 2)`
- 함수 이름: `linear`

현재 baseline은 `matmul` 결과를 `%temp0` 중간 `memref`에 저장한 뒤, 별도 loop에서
`bias`를 더해 `%out`에 저장한다. Fusion 작업에서는 이 버전과 비교해 중간 버퍼
할당, temp store/load, 두 번째 output loop가 사라지는지 확인하면 된다.

파일 구성은 다음과 같다.

- `linear_matmul_bias_buffer.mlir`: emitter가 생성한 MLIR 텍스트
- `linear_matmul_bias_buffer.graph.txt`: graph capture 결과의 텍스트 IR
- `linear_matmul_bias_buffer.graph.png`: 같은 그래프의 이미지

## `mlp3_buffer_pipeline` / `mlp3_add_relu_fused`

- 그래프: `(x @ w1 + b1).relu() -> (h1 @ w2 + b2).relu() -> h2 @ w3 + b3`
- 입력 shape:
  - `x=(2, 3)`
  - `w1=(3, 4)`, `b1=(4,)`
  - `w2=(4, 3)`, `b2=(3,)`
  - `w3=(3, 2)`, `b3=(2,)`
- 출력 shape: `(2, 2)`
- 생성 예제: `uv run python examples/pipeline/mlp3_fusion_compare.py`

`mlp3_buffer_pipeline.mlir`는 `optimize=False` baseline이다. 각 `matmul`, `add`,
`relu` 결과를 별도 temp buffer에 저장하므로 읽기 쉽지만 메모리 왕복이 많다.

`mlp3_add_relu_fused.mlir`는 `optimize=True` 결과다. 첫 두 hidden layer의
단일 소비자 `add -> relu`에서 add 결과 temp buffer가 사라진다.

M5에서 확인할 핵심 차이는 다음과 같다.

- baseline temp buffer 수: 7개
- fused temp buffer 수: 5개
- 제거된 add temp buffer: `%temp8`, `%temp11`
- 유지되는 buffer: `matmul` 결과 temp와 다음 `matmul`이 읽어야 하는 `relu` 결과 temp

이 비교는 benchmark가 아니다. M5에서는 실행시간보다, 직접 만든 fusion이 생성 MLIR의
buffer allocation, store/load 구조를 어떻게 바꾸는지 설명하는 것이 목적이다.
