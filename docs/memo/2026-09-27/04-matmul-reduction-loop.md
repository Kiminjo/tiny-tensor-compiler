# MatMul lowering과 reduction loop 정리

- 작성일: 2026-09-27
- 맥락: add/relu 원소별 lowering 이후, MatMul lowering을 시작하기 전 개념 정리

## 핵심 결론

- add/relu는 원소별 연산
  - output 원소 하나가 input 원소 하나 또는 같은 위치의 값에서 바로 계산됨

- MatMul은 reduction 연산
  - output 원소 하나를 만들기 위해 여러 곱셈 결과를 더해야 함

## 2중 loop만으로 부족한 이유

예시:

```python
x.shape = (2, 3)
w.shape = (3, 2)
out.shape = (2, 2)
```

`out[m][n]` 하나는 다음처럼 계산됨

```python
out[m][n] = x[m][0] * w[0][n] \
          + x[m][1] * w[1][n] \
          + x[m][2] * w[2][n]
```

- `m` loop
  - output row 선택
- `n` loop
  - output column 선택
- `k` loop
  - 해당 output 칸을 만들기 위해 여러 곱셈 결과를 누적

따라서 기본 MatMul lowering은 보통 3중 loop

```python
for m in range(M):
    for n in range(N):
        acc = 0.0
        for k in range(K):
            acc += x[m][k] * w[k][n]
        out[m][n] = acc
```

## reduction loop의 의미

- reduction은 여러 값을 하나로 줄이는 연산
- `sum`, `max`, `mean`이 대표적인 reduction
- MatMul에서는 K개의 곱셈 결과를 하나의 `out[m][n]` 값으로 줄임

```text
K개의 product
  -> add로 누적
  -> 하나의 output 원소
```

## mul op와 reduction loop의 차이

- `arith.mulf`
  - 곱셈 한 번
  - `x[m][k] * w[k][n]`

- reduction loop
  - `k`를 바꿔가며 곱셈을 여러 번 수행
  - 각 product를 accumulator에 더함

즉 MatMul에는 `arith.mulf`와 `arith.addf`가 둘 다 필요함

```text
product = arith.mulf(lhs, rhs)
acc_next = arith.addf(acc, product)
```

## loop IR과의 관계

- Graph IR에서는 MatMul이 high-level op 하나로 보임

```text
%2 = matmul %0, %1
```

- Lowering 후에는 loop, index, load/store, arithmetic으로 풀림

```text
scf.for m
  scf.for n
    scf.for k
      memref.load
      memref.load
      arith.mulf
      arith.addf
    memref.store
```

- 일반적으로 이런 표현을 loop IR이라고 부를 수 있음
- 이 프로젝트에서는 별도 `LoopIR` 클래스를 만든 것이 아니라 MLIR `scf` dialect로 loop 기반 IR을 생성함

## 다음 구현 범위

- 먼저 `x @ w` 단독 lowering
- 아직 제외할 것
  - `x @ w + b`
  - `relu(x @ w + b)`
  - bias broadcasting
  - 중간 버퍼 관리
  - tiling/vectorization/parallelization

- 이유
  - MatMul 단독으로도 loop nest, reduction, accumulator가 처음 등장하기 때문
  - bias/add/relu까지 한 번에 넣으면 중간 버퍼와 fusion 설계가 섞임
