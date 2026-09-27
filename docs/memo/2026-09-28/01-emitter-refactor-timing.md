# emitter 리팩터링 타이밍 결정

- 작성일: 2026-09-28
- 맥락: MatMul lowering 구현 후, `matmul`만 별도 emitter 경로로 빠져 있는 구조를 지금 정리할지 논의

## 현재 구조

- elementwise 경로
  - `input`, `constant`, `add`, `relu`
  - output loop 안에서 graph node를 순서대로 SSA 값으로 계산

- matmul 단독 경로
  - `output.node.op == "matmul"`이면 `_emit_matmul_mlir(...)`로 바로 분기
  - `m/n/k` 3중 loop와 accumulator를 직접 생성

## 왜 구조가 약간 비대칭인가

- add/relu는 원소별 연산
  - output index 하나로 input index도 바로 결정됨
  - 예: `out[i] = relu(x[i] + 1)`

- matmul은 reduction 연산
  - output 원소 하나를 만들기 위해 `k` loop와 accumulator가 필요함
  - 예: `out[m][n] = sum_k x[m][k] * w[k][n]`

- 기존 `_emit_node()` 방식은 "node 하나를 loop body 안의 SSA 값 몇 줄로 바꾸는" 구조
- matmul은 node 하나가 자체 loop nest를 열어야 하므로 기존 방식에 자연스럽게 들어가지 않음

## 지금 바로 리팩터링하지 않는 이유

- add/relu도 `_emit_add`, `_emit_relu`로 분리하는 것은 가능함
- 하지만 진짜 필요한 리팩터링은 단순 함수 분리가 아니라 다음 문제와 연결됨
  - matmul 결과를 어디에 저장할 것인가
  - add/relu가 matmul 결과를 어떻게 읽을 것인가
  - 중간 buffer를 언제 만들고 언제 해제할 것인가
  - elementwise op를 temp buffer로 낮출 것인가
  - fusion을 먼저 할 것인가, buffer 기반 lowering을 먼저 할 것인가

- 따라서 지금 함수만 예쁘게 나누면 곧 다시 바꿀 가능성이 큼
- Ponytail 원칙상 지금은 작동하는 최소 구현 유지

## 결정

- 지금은 현재 구조 유지
- `x @ w` 단독 lowering은 별도 `_emit_matmul_mlir` 경로로 둠
- 다음 단계에서 `relu(x @ w + b)` 또는 2층 MLP를 native로 낮추려 할 때 emitter 구조를 재정리

## 다음 리팩터링 타이밍

- 중간 버퍼 도입 시점에 op별 lowering 구조로 정리

예상 방향:

```text
matmul -> temp0
add    -> temp1
relu   -> out
```

- 이 단계에서 고려할 helper
  - `_emit_input`
  - `_emit_constant`
  - `_emit_add`
  - `_emit_relu`
  - `_emit_matmul`
  - temp memref allocation/free
  - node id -> buffer mapping

## 이후 최적화 흐름

- 먼저 중간 버퍼 방식으로 명확하게 구현
- 그 다음 M5에서 fusion 도입

예:

```text
before fusion:
  matmul -> temp0
  add    -> temp1
  relu   -> out

after fusion:
  matmul loop 안에서 bias add와 relu까지 함께 계산
  중간 buffer 일부 제거
```

## 큰 그림

- 지금 구조의 비대칭은 임시적 선택
- 교육용 진행 순서는 다음이 적절함
  1. 원소별 lowering 이해
  2. matmul reduction lowering 이해
  3. 중간 버퍼 기반 graph lowering 이해
  4. fusion으로 중간 버퍼 제거 이해
