# MLIR/LLVM syntax와 하드웨어 경계 정리

- 작성일: 2026-09-27
- 맥락: `relu(x + 1)` e2e 예제 출력의 MLIR, LLVM IR, native build 로그를 보고 이해한 내용 정리

## 지금 알아야 할 수준

- MLIR과 LLVM IR 문법을 전부 외울 필요 없음
- 지금 단계에서는 "어떤 단계가 어떤 표현으로 바뀌는가"를 읽을 수 있으면 충분함
- 깊게 파지 않아도 되는 부분
  - LLVM IR의 `insertvalue`, `extractvalue` 세부 구조
  - memref descriptor의 내부 표현
  - register allocation, instruction selection, assembly 세부사항

## MLIR 읽는 법

- `module`
  - MLIR 파일 전체를 감싸는 최상위 컨테이너

- `func.func @relu_add(...)`
  - C의 함수 정의와 비슷한 역할
  - `@relu_add`는 함수 이름
  - add와 relu가 하나의 fused op가 된 것이 아니라, 함수 body 안에 여러 op가 들어간 것

- `memref<3xf32>`
  - 길이 3인 `float32` 메모리 버퍼
  - 지금 예제의 `x`와 `out`은 모두 `memref<3xf32>`

- `arith.constant 0 : index`, `arith.constant 1 : index`, `arith.constant 3 : index`
  - loop 제어용 index 상수
  - `range(0, 3, 1)`의 시작값, 끝값, step에 해당

- `scf.for %i0 = %c0 to %c3 step %c1`
  - MLIR의 for loop
  - Python으로 보면 `for i0 in range(0, 3, 1)`

- `memref.load %x[%i0]`
  - input buffer `x`에서 현재 index의 값을 읽음

- `arith.constant 1.0 : f32`
  - 실제 계산에 쓰는 float 상수
  - `x + 1`의 `1`

- `arith.addf`
  - float 덧셈

- `arith.cmpf olt`
  - ordered less-than float 비교
  - 현재 예제에서는 `value < 0.0` 판단

- `arith.select`
  - 조건에 따라 값 선택
  - 현재 예제에서는 ReLU 구현
  - `value < 0 ? 0 : value`

- `memref.store`
  - 계산 결과를 output buffer에 씀

## LLVM IR 읽는 법

- `define void @relu_add(ptr %0, ptr %1)`
  - LLVM IR로 내려온 함수 정의
  - `ptr %0`, `ptr %1`은 input/output buffer 포인터

- `br`
  - branch
  - loop나 조건문이 낮아진 제어 흐름

- label 번호
  - 예: `13:`, `16:`
  - basic block 이름

- `phi`
  - SSA에서 loop 변수를 표현하는 방식
  - 현재 예제에서는 loop index 값이 반복마다 갱신되는 구조

- `icmp`
  - integer comparison
  - loop 종료 조건 등에 사용

- `getelementptr`
  - 포인터 주소 계산
  - 현재 index의 원소 주소를 계산할 때 사용

- `load`, `store`
  - 메모리 읽기/쓰기

- `insertvalue`, `extractvalue`
  - MLIR memref descriptor를 LLVM IR 구조체 값으로 표현하면서 생긴 세부사항
  - 지금 큰 그림에서는 깊게 파지 않아도 됨

## MLIR과 LLVM IR의 관계

- MLIR
  - 아직 tensor/memref/loop 구조가 사람이 읽기 쉬운 편
  - compiler pipeline 중간 표현
  - dialect별로 역할을 나눔

- LLVM IR
  - 하드웨어에 더 가까운 low-level IR
  - pointer, branch, basic block, phi 등이 드러남
  - 이후 `llc`가 object file로 컴파일

## 하드웨어 경계 이해

- LLVM IR로 내려간다고 해서 우리가 직접 하드웨어 커스터마이징을 한 것은 아님
- 현재 작업에서 직접 한 것
  - Graph IR 정의
  - shape/type rule
  - MLIR emitter
  - MLIR/LLVM CLI 파이프라인 연결
  - ctypes로 native shared library 호출

- 현재 작업에서 직접 하지 않은 것
  - CPU instruction selection
  - register allocation
  - vectorization
  - macOS kernel API 직접 호출
  - Apple Silicon에 맞춘 custom backend 구현
  - GPU/NPU/ASIC target 최적화

## "Mac 커널을 쓴 것인가"에 대한 정리

- 지금 실행은 macOS 위에서 돌아감
- shared library는 `clang`으로 링크되고, Python `ctypes`가 그 동적 라이브러리를 로드함
- 실행 시 운영체제의 dynamic loader, 메모리 관리, 프로세스 실행 환경은 macOS가 제공함
- 하지만 `relu_add` 계산 자체는 우리가 만든 native 함수가 CPU에서 실행되는 것
- macOS kernel의 특별한 수치 계산 커널을 호출한 것은 아님
- Accelerate, Metal, MPS 같은 Apple 최적화 라이브러리를 사용한 것도 아님

## "하드웨어에 fit된다"의 의미

- 이번 단계에서는 LLVM이 현재 machine target에 맞는 object code를 생성함
- 즉, `llc`와 `clang`이 로컬 CPU에서 실행 가능한 native code를 만들어 줌
- 하지만 이는 기본 backend 경로를 사용한 것
- 하드웨어 특화 최적화를 직접 설계하거나 커스터마이징한 것은 아님

## 실무 관점

- 많은 실무 컴파일러 작업은 LLVM 자체를 처음부터 고치는 것이 아님
- 흔한 작업
  - graph IR 변환
  - shape/type inference
  - MLIR dialect 사용 또는 추가
  - lowering pass 작성
  - 기존 MLIR/LLVM pass 조합
  - runtime/kernel 호출 연결

- 더 backend에 가까운 팀에서는 LLVM IR, target lowering, assembly까지 깊게 다룸
- AI 컴파일러 포트폴리오에서는 지금처럼 전체 세로 slice를 관통한 뒤, matmul/buffer/fusion을 추가하는 흐름이 적절함

## 현재 상태 평가

- M3의 핵심 목표는 사실상 완료
  - Graph IR 생성
  - MLIR emitter 구현
  - MLIR verifier 통과
  - LLVM IR lowering
  - shared library build
  - ctypes native 호출
  - reference interpreter와 native 결과 비교

- 문서의 M3 마지막 항목인 "통합 장애 기록, 정확한 패스 이름/호출 규약 문서화"는 큰 장애가 없었으므로 별도 장애 기록은 없음
- 대신 이번 메모와 e2e 예제 로그가 호출 규약과 단계별 산출물을 설명하는 역할을 함
