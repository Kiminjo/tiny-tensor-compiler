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
