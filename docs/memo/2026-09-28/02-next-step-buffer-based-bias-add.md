# 다음 단계: 중간 버퍼 기반 bias add lowering

- 작성일: 2026-09-28
- 맥락: MatMul 단독 lowering 완료 후, `x @ w + b`와 `relu(x @ w + b)`로 확장하기 전 논의 정리

## MatMul lowering에서 indexing의 의미

- MatMul lowering의 indexing은 loop 변수로 각 buffer의 어느 원소를 읽고 쓸지 정하는 것

```python
out[m][n] = sum_k x[m][k] * w[k][n]
```

- MLIR에서는 다음 부분에 해당

```mlir
%lhs = memref.load %x[%m, %k] : memref<2x3xf32>
%rhs = memref.load %w[%k, %n] : memref<3x2xf32>
memref.store %sum, %out[%m, %n] : memref<2x2xf32>
```

- 의미
  - `x`: row = `m`, column = `k`
  - `w`: row = `k`, column = `n`
  - `out`: row = `m`, column = `n`

- 이 indexing이 틀리면 전치된 결과가 나오거나 완전히 잘못된 MatMul 결과가 나옴

## 이미 add가 있는데 bias add lowering이 왜 별도 이슈인가

- 현재 add emitter는 elementwise 경로에서만 동작
- 가능한 예

```python
(x + 1).relu()
```

- 아직 안 되는 예

```python
x @ w + b
```

- 이유
  - 현재 MatMul은 `output.node.op == "matmul"`일 때 별도 경로로 함수 전체를 생성
  - `x @ w + b`의 output node는 `add`
  - 기존 elementwise 경로는 matmul node를 input으로 받아 처리하지 못함
  - 핵심 문제는 `arith.addf` 자체가 아니라 matmul 결과를 add 입력으로 전달할 중간 저장소가 없다는 점

## 선택지

### A. 중간 버퍼 방식

```text
matmul -> temp0
add    -> out
```

예:

```python
temp0[m][n] = sum_k x[m][k] * w[k][n]
out[m][n] = temp0[m][n] + b[n]
```

- 장점
  - graph lowering 구조가 명확함
  - 이후 `matmul -> add -> relu` 연결을 자연스럽게 확장 가능
  - 교육용으로 compiler pipeline 이해에 좋음

- 단점
  - `memref.alloc` 또는 temp buffer 관리가 필요함
  - 메모리 수명과 해제 규칙을 생각해야 함

### B. 특수 케이스/fusion 방식

```python
out[m][n] = sum_k x[m][k] * w[k][n] + b[n]
```

- 장점
  - 구현이 작음
  - 중간 buffer가 필요 없음

- 단점
  - 사실상 fusion에 가까움
  - 중간 버퍼 기반 graph lowering 학습을 건너뜀
  - 나중에 일반 graph lowering으로 다시 구조를 바꿔야 할 가능성이 큼

## 결정

- 다음 작업은 A 방식으로 진행
- 즉, 중간 버퍼를 도입한 뒤 bias add lowering을 구현
- Ponytail 관점에서 특수 케이스가 더 짧지만, 교육 목표상 중간 버퍼를 직접 다루는 편이 더 적절함

## 다음 작업 순서

1. temp memref allocation 설계
   - matmul 결과 shape와 dtype에 맞는 buffer 생성
   - 예: `memref.alloc() : memref<2x2xf32>`

2. matmul node lowering
   - `x @ w` 결과를 `temp0`에 저장

3. bias add node lowering
   - `temp0[m][n] + b[n]`를 계산해 output에 저장
   - bias는 `(N,)` shape의 1D input으로 우선 제한

4. native test 추가
   - `x @ w + b` 결과를 interpreter와 native 실행 결과로 비교

5. 이후 relu 추가
   - `matmul -> temp0`
   - `add -> temp1`
   - `relu -> out`

## 큰 그림

- MatMul 단독 lowering은 loop nest와 reduction 이해 단계
- 다음 단계인 buffer 기반 bias add lowering은 graph node 사이 값 전달과 메모리 수명 이해 단계
- 그 이후 fusion은 중간 buffer를 줄이는 최적화 단계
