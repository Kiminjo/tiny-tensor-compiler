# MLIR emitter 이해 정리

- 작성일: 2026-09-27
- 맥락: M3 MLIR emitter 1차 구현 후, `relu(x + 1)` 그래프가 어떤 MLIR로 바뀌는지 질의응답 정리

## 핵심 결론

- `emit_mlir(graph, output, function_name)`의 역할
  - 우리가 만든 `NodeGraph`와 최종 `Tensor`를 MLIR 텍스트로 낮추는 엔트리 포인트
  - 현재 지원 범위: `f32`, 같은 shape의 input/output, `input`, `constant`, `add`, `relu`
  - 아직 제외한 범위: `matmul`, bias broadcasting, 중간 버퍼 관리, dtype별 lowering

- `function_name="relu_add"`의 의미
  - MLIR 함수 이름 지정
  - 그래프 구조에서 자동으로 생긴 fused op 이름이 아님
  - `func.func @relu_add(...)`는 C의 `void relu_add(...)` 같은 함수 정의에 가까움
  - 함수 이름을 `main`, `banana` 등으로 바꿔도 내부 계산 의미는 변하지 않음

- add와 relu의 표현 방식
  - add와 relu가 하나의 새로운 IR op로 합쳐진 것이 아님
  - 하나의 MLIR 함수 body 안에 여러 MLIR operation으로 순서대로 들어간 것
  - 현재 구현은 fusion이 아니라 graph 전체를 하나의 함수로 낮추는 lowering
  - 실제 fusion pass는 이후 M5의 별도 주제

## 생성되는 구조

```text
Graph IR
  %0 = input
  %1 = constant
  %2 = add %0, %1
  %3 = relu %2

MLIR
  module {
    func.func @relu_add(%x: memref<3xf32>, %out: memref<3xf32>) {
      scf.for ... {
        memref.load
        arith.constant
        arith.addf
        arith.cmpf
        arith.select
        memref.store
      }
      return
    }
  }
```

## `scf.for`의 의미

- `scf.for`는 MLIR의 for loop
- 예시:

```mlir
scf.for %i0 = %c0 to %c3 step %c1 {
  ...
}
```

- Python으로 보면 다음과 같은 의미

```python
for i0 in range(0, 3, 1):
    ...
```

- `_emit_loops()`의 역할
  - output shape를 순회하는 loop 시작 줄 생성
  - shape `(3,)`이면 1중 loop
  - shape `(2, 3)`이면 2중 loop 생성

## index constant와 값 constant의 구분

- `%c0`, `%c1`, `%c3`
  - loop 제어용 `index` 타입 상수
  - `range(0, 3, 1)`의 시작값, 끝값, step에 해당

- `%v1 = arith.constant 1.0 : f32`
  - 실제 텐서 계산에 쓰는 `f32` 값 상수
  - `x + 1`의 숫자 1에 해당

- `x + 2`여도 `%c0`, `%c1`은 필요함
  - 덧셈 값 때문이 아니라 output 원소를 순회하는 loop 때문

## SSA의 의미

- SSA: Static Single Assignment
- 한 번 정의한 값 이름을 다시 대입하지 않는 방식
- 예시:

```mlir
%v0 = memref.load %x[%i0] : memref<3xf32>
%v1 = arith.constant 1.0 : f32
%v2 = arith.addf %v0, %v1 : f32
%v3 = arith.constant 0.0 : f32
%v4 = arith.cmpf olt, %v2, %v3 : f32
%v5 = arith.select %v4, %v3, %v2 : f32
```

- `%v0`, `%v1`, `%v2` 등은 각각 한 번만 정의
- 컴파일러가 값 의존 관계를 추적하고 최적화하기 쉬워짐

## dialect별 역할

- `func`
  - 함수 정의
  - 예: `func.func @relu_add(...)`

- `scf`
  - 구조적 제어 흐름
  - 예: `scf.for`

- `memref`
  - 메모리 버퍼 읽기/쓰기
  - 예: `memref.load`, `memref.store`

- `arith`
  - 산술과 비교
  - 예: `arith.constant`, `arith.addf`, `arith.cmpf`, `arith.select`

## ReLU lowering

- 현재 MLIR에 별도 `relu` op를 쓰지 않음
- ReLU를 다음 의미로 분해

```python
relu(x) = 0 if x < 0 else x
```

- MLIR 표현

```mlir
%is_negative = arith.cmpf olt, %x, %zero : f32
%relu = arith.select %is_negative, %zero, %x : f32
```

## 큰 그림에서의 위치

- 지금 구현은 `Graph IR -> MLIR lowering`의 첫 버전
- 직접 구현하는 부분
  - `trace`
  - `NodeGraph`
  - `op_rules`
  - `emit_mlir`

- 기존 툴체인에 맡기는 부분
  - `verify_mlir_text`: `mlir-opt --verify-diagnostics`
  - `lower_mlir_to_llvm_ir`: `mlir-opt`, `mlir-translate`
  - `build_shared_library_from_llvm_ir`: `llc`, `clang`

- 다음 우선순위
  - `relu(x + 1)` 하나로 `Graph IR -> MLIR -> LLVM IR -> native ctypes 호출`까지 단일 예제로 관통하기
