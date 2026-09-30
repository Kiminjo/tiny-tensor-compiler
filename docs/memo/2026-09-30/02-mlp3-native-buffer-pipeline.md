# 3층 MLP native 실행과 buffer pipeline

## 이번 작업 요약

- 3층 MLP 예제 추가
  - 예제 파일: `examples/pipeline/mlp3_native_e2e.py`
  - 모델 구조: `(x @ w1 + b1).relu() -> (h1 @ w2 + b2).relu() -> h2 @ w3 + b3`
  - 실행 흐름: `trace -> Graph IR -> MLIR -> LLVM IR -> native shared library -> ctypes 호출`
- 일반 buffer pipeline lowering 추가
  - 기존에는 `input @ input` 또는 `input @ input + bias` 같은 작은 패턴만 lowering
  - 이제 `matmul`, `add`, `relu` 노드를 순서대로 순회하면서 중간 tensor 결과를 `%temp{id}` memref에 저장
  - output node는 별도 temp가 아니라 `%out` buffer에 직접 저장
- 3층 MLP 산출물 저장
  - `docs/fusion-baselines/mlp3_buffer_pipeline.graph.txt`
  - `docs/fusion-baselines/mlp3_buffer_pipeline.graph.png`
  - `docs/fusion-baselines/mlp3_buffer_pipeline.mlir`
- native 호출 경계 설명 보강
  - Python nested list를 row-major 1D 배열로 flatten
  - `ctypes` float 배열을 native 함수에 `float*` 주소로 전달
  - native 함수는 값을 return하지 않고 마지막 `out` buffer에 결과 저장

## 현재 lowering의 의미

- ELI5 설명
  - 각 layer의 결과를 임시 종이에 적어 둔 뒤, 다음 layer가 그 종이를 다시 읽는 방식
  - 마지막 답안지는 함수가 return으로 돌려주는 것이 아니라, 호출자가 미리 준 `out` 종이에 써 넣는 방식
- 구현 관점
  - `memref.alloc`으로 중간 buffer 생성
  - 각 node별 loop에서 input/temp를 `memref.load`
  - 계산 결과를 temp 또는 `%out`에 `memref.store`
  - 함수 마지막에서 temp buffer를 역순으로 `memref.dealloc`

## 확인한 것

- `relu(x @ w + b)` MLIR verifier 통과
- 3층 MLP native 실행 결과가 interpreter 기준값과 일치
- 3층 MLP 예제가 Graph IR, MLIR, native build 경로, 결과를 모두 출력
- 예제 실행 시 fusion baseline 산출물도 함께 저장

## 아직 비효율적인 점

- 각 중간 node마다 temp buffer 생성
  - `matmul` 결과 저장
  - `bias add` 결과 저장
  - `relu` 결과 저장
- 같은 shape 영역을 여러 번 순회
  - Linear 하나에서도 matmul loop, add loop, relu loop가 분리됨
- fusion 전 baseline으로는 좋지만 성능 관점에서는 메모리 왕복이 많음

## 다음 작업

- M4 마무리
  - 반복 호출에서 입력값을 바꿔도 결과가 오염되지 않는지 확인
  - output buffer를 재사용하거나 미리 더러운 값으로 채운 뒤 native 함수가 전체를 덮어쓰는지 확인
  - 중간 buffer 수명 문제가 없는지 여러 번 호출로 검증
- M5 진입 준비
  - use-def 분석으로 node별 소비자 수 계산
  - 단일 소비자 조건에서만 `add -> relu` 또는 `matmul -> add -> relu` fusion 허용
  - `optimize=False/True` 스위치로 buffer baseline과 fused MLIR을 함께 비교
