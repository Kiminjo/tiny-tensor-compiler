# 다음 작업 메모: Linear에 가까워지기

- 상태: 보류 — M2~M7 진행 후 재개, `docs/implementation-review.md` 6-1 참고

## 현재 상태

- `matmul` graph capture/typecheck/interpreter 구현 완료
- `relu(x @ w + b)` 통합 테스트 완료
- 제한된 bias broadcasting 구현 완료
  - `(M, N) + (N,) -> (M, N)`
  - `(N,) + (M, N) -> (M, N)`
- interpreter도 2D list + 1D list를 row-wise로 더함

## 지금 커버 가능한 Linear 형태

- 현재 가능한 형태

```python
relu(x @ w + b)
```

- shape

```text
x: (batch, in_features)
w: (in_features, out_features)
b: (out_features,)
```

- 의미
  - PyTorch Linear의 `weight.T`에 해당하는 layout을 미리 넣으면 같은 계산 가능
  - bias는 이제 `(out_features,)` 그대로 사용 가능

## 아직 raw PyTorch Linear와 다른 점

- PyTorch `nn.Linear`의 기본 weight shape

```text
weight: (out_features, in_features)
```

- PyTorch Linear 수식

```python
input @ weight.T + bias
```

- 현재 컴파일러의 부족한 부분
  - transpose 연산 없음
  - 따라서 raw `weight` shape `(out_features, in_features)`를 그대로 넣을 수 없음
  - 현재는 사용자가 미리 transpose된 weight layout `(in_features, out_features)`를 넣어야 함

## 다음 추천 작업

- `transpose` 연산 추가

## Transpose에서 할 일

- `Tensor.T` 또는 `Tensor.transpose()` 추가
  - 우선 2D만 지원
  - PyTorch Linear 수식과 비슷하게 쓰려면 `w.T`가 직관적

- `NodeGraph.transpose()` 추가
  - 실제 계산은 하지 않고 `transpose` 노드 기록
  - 입력 Tensor 하나를 받아 graph edge 구성

- `infer_transpose(value)` 추가
  - 2D tensor만 지원
  - `(M, N) -> (N, M)`
  - dtype/device는 그대로 유지
  - rank가 2가 아니면 거부

- interpreter에 transpose 실행 추가
  - Python list 기반 2D transpose
  - `list(zip(*value, strict=True))`를 쓰되 tuple을 list로 변환

- 테스트 추가
  - `w.T` graph capture 테스트
  - transpose shape 결과 테스트
  - rank mismatch 실패 테스트
  - interpreter transpose 결과 테스트
  - `relu(x @ w.T + b)` 테스트

## 아직 하지 말 일

- 일반 rank transpose
- axis 인자 지원
- permute
- contiguous/layout 모델링
- PyTorch module import 또는 `nn.Linear` 객체 직접 tracing

## 이유

- 지금 큰 그림은 AI 컴파일러 파이프라인의 기본 흐름 이해
- `transpose`는 raw Linear weight layout을 다루기 위한 최소 op
- 일반 transpose/permute/layout까지 들어가면 메모리 layout 주제가 커져서 현재 단계의 초점에서 벗어남

## 이후 후보

- `relu(x @ w.T + b)`를 MLIR lowering 대상으로 확장
- add/matmul/relu/transpose의 pretty 출력과 이미지 확인
- 오류 메시지 정리
- 2층 MLP interpreter 실행
