# MatMul Interpreter 값 흐름

## 배경

- M2 두 번째 항목으로 `matmul` 추가 완료
- 추가 범위
  - `Tensor.__matmul__`
  - `NodeGraph.matmul()`
  - `infer_matmul()`
  - interpreter의 `matmul` 실행
  - graph capture/typecheck/interpreter 테스트

## 핵심 구분

- `trace()` 단계
  - 실제 숫자 계산 없음
  - `Tensor`는 FakeTensor에 가까운 graph capture 핸들
  - `Tensor`는 실제 값을 들고 있지 않고 `Node`, `shape`, `dtype`, `device`만 가짐
  - `x @ w` 실행 시 실제 행렬곱이 아니라 `matmul` 노드 기록

- `evaluate()` 단계
  - 사용자가 넘긴 실제 Python 값으로 그래프 실행
  - 현재 실제 텐서 값 표현은 Python list
  - `lhs`, `rhs`는 `Tensor` 객체가 아니라 실제 계산 값

## 예시

```python
graph, output = trace(lambda x, w: x @ w, {"x": (2, 3), "w": (3, 2)})

result = evaluate(
    graph,
    output,
    {
        "x": [[1, 2, 3], [4, 5, 6]],
        "w": [[7, 8], [9, 10], [11, 12]],
    },
)
```

- `trace()` 안의 `x`, `w`
  - `Tensor`
  - 실제 값 없음
  - shape metadata만 있음

- `evaluate()` 안의 `lhs`, `rhs`
  - 실제 Python list 값
  - `lhs = [[1, 2, 3], [4, 5, 6]]`
  - `rhs = [[7, 8], [9, 10], [11, 12]]`

## `_input_values()`의 역할

- 현재 노드의 입력 edge를 따라가서 이미 계산된 실제 값을 꺼내오는 함수

```python
def _input_values(node: Node, values: dict[int, Value]) -> tuple[Value, ...]:
    return tuple(values[input_node.id] for input_node in node.inputs)
```

- `node.inputs`
  - 현재 노드가 의존하는 이전 `Node` 목록

- `values`
  - node id별 실제 계산 값 저장소
  - input 노드를 만나면 `values[node.id] = inputs[name]`
  - add/matmul/relu 노드를 만나면 이전 결과를 꺼내 새 결과 저장

- `matmul` 노드 실행 시
  - `lhs, rhs = _input_values(node, values)`
  - `lhs`, `rhs`는 FakeTensor가 아니라 실제 list 값

## `rhs_columns`의 역할

- 행렬곱은 왼쪽 행과 오른쪽 열의 dot product
- 오른쪽 행렬은 list에서 행 기준으로 저장되어 있음
- 계산을 쉽게 하기 위해 오른쪽 행렬을 열 기준으로 바꿈

```python
rhs = [
    [7, 8],
    [9, 10],
    [11, 12],
]

rhs_columns = list(zip(*rhs, strict=True))
```

- 예상 값

```python
rhs_columns == [
    (7, 9, 11),
    (8, 10, 12),
]
```

## MatMul 계산 방식

- 원래 코드

```python
return [
    [sum(left * right for left, right in zip(lhs_row, rhs_column, strict=True)) for rhs_column in rhs_columns]
    for lhs_row in lhs
]
```

- 풀어쓴 형태

```python
result = []

for lhs_row in lhs:
    result_row = []

    for rhs_column in rhs_columns:
        total = 0

        for left, right in zip(lhs_row, rhs_column, strict=True):
            total += left * right

        result_row.append(total)

    result.append(result_row)
```

- 첫 번째 결과 원소 계산

```text
lhs_row = [1, 2, 3]
rhs_column = (7, 9, 11)

1 * 7 + 2 * 9 + 3 * 11
= 58
```

- 전체 결과

```python
[
    [58, 64],
    [139, 154],
]
```

## `strict=True`의 의미

- 길이가 다른 list를 조용히 잘라 계산하지 않기 위한 안전장치
- 정상 경로에서는 `infer_matmul()`이 이미 `(M, K) @ (K, N)` 조건 검증
- interpreter에서는 이상한 runtime value가 들어왔을 때 빠르게 실패시키는 보조 장치

## 결정

- 현재 interpreter의 runtime tensor value는 Python list로 표현
- `evaluate()` 내부의 `lhs`, `rhs`는 `Tensor`가 아니라 실제 값으로 이해
- `matmul` 구현은 교육용으로 수식이 보이는 3중 반복문 구조 유지
- 2D matmul만 지원
- batch matmul, NumPy식 broadcasting, NumPy ndarray 기반 실행은 이후 단계에서 검토
