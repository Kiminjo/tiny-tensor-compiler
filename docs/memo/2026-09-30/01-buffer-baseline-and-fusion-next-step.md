# Buffer baseline과 fusion 다음 단계

## 이번 작업 요약

- `x @ w + b` 그래프의 MLIR lowering 구현
  - `matmul` 결과를 `%temp0` 중간 `memref`에 저장
  - 두 번째 `m/n` loop에서 `%temp0`을 다시 읽고 1D bias `b[n]`를 더해 `%out`에 저장
  - 마지막에 `memref.dealloc %temp0`으로 중간 버퍼 수명 종료
- bias 위치 양방향 패턴 처리
  - `x @ w + b`와 `b + x @ w` 모두 같은 buffer pipeline으로 lowering
  - 일반 DAG scheduler가 아닌 `matmul + 1D bias` 한 조각에 대한 최소 패턴 매칭
- native 실행 검증 추가
  - interpreter 기준값과 컴파일된 native 함수 결과 비교
  - temp store/load, bias 인덱싱, dealloc 위치의 수치 의미 검증
- fusion 비교용 산출물 저장
  - `docs/fusion-baselines/linear_matmul_bias_buffer.mlir`
  - `docs/fusion-baselines/linear_matmul_bias_buffer.graph.txt`
  - `docs/fusion-baselines/linear_matmul_bias_buffer.graph.png`

## 저장한 이유

- fusion 전 기준선 보존
  - 이후 최적화가 실제로 무엇을 줄였는지 비교하기 위한 baseline
  - 실행 시간만이 아니라 생성 MLIR 구조 자체를 비교하기 위한 기준
- 교육용 관찰 지점 보존
  - graph node 결과가 SSA 값으로만 이어지는 경우와 `memref` 중간 버퍼로 물질화되는 경우의 차이 확인
  - "연산 그래프"와 "실행 계획/버퍼 계획"이 다르다는 점 확인

## 현재 비효율

- output 영역 두 번 순회
  - 첫 번째 `m/n` loop: matmul 결과 계산 후 `%temp0[m, n]`에 저장
  - 두 번째 `m/n` loop: `%temp0[m, n]`을 다시 읽어 bias를 더하고 `%out[m, n]`에 저장
- 불필요한 중간 메모리 왕복
  - `memref.store %sum, %temp0[...]`
  - `memref.load %temp0[...]`
  - fusion 후에는 두 연산과 `%temp0 = memref.alloc()` 자체가 사라지는 것이 기대 결과
- 아직 남은 한계
  - `relu(x @ w + b)` native 전체 실행은 다음 단계
  - 여러 소비자가 있는 중간값의 안전한 fusion 생략 로직은 다음 단계
  - 최적화 on/off 스위치와 변환 전후 산출물 비교는 다음 단계

## 다음 작업

- `relu(x @ w + b)` lowering 연결
  - 가장 단순한 경로: 현재 bias add 결과를 두 번째 temp 또는 바로 ReLU 처리 단계로 확장
  - 다만 M5 fusion을 생각하면 무작정 temp를 늘리기보다 use-def 분석을 먼저 설계하는 편이 좋음
- use-def 분석 추가
  - 각 node가 몇 번 소비되는지 계산
  - 단일 소비자일 때만 보수적으로 fusion 허용
- 제한적 fusion 구현
  - 우선순위: `matmul -> add(bias) -> relu`
  - 기대 MLIR: matmul reduction 후 같은 `m/n` loop 안에서 bias add와 relu까지 계산해 `%out`에 저장
  - 비교 기준: `docs/fusion-baselines/linear_matmul_bias_buffer.mlir`
- 최적화 스위치 추가
  - `emit_mlir(..., optimize=False)` 또는 별도 compile option으로 baseline과 optimized MLIR을 모두 생성
  - 변환 전후 수치 일치 테스트 추가

## 전체 여정에서의 위치

- 현재 위치
  - M4의 핵심 하위 작업인 MatMul lowering, bias lowering, 중간 버퍼 관리, native 검증 일부에 도달
  - M5의 준비물인 fusion baseline 산출물까지 확보
- 아직 M4 완료라고 말하기 어려운 이유
  - PRD 기준 M4 완료 조건에는 `relu(x @ w + b)`와 2층 MLP의 native 실행이 포함됨
  - 현재는 `x @ w + b` native 실행까지 검증된 상태
- 다음 관문
  - `relu(x @ w + b)` native 실행
  - 2층 MLP 연결
  - 반복 호출, 입력 변경, 출력 오염, 중간 버퍼 수명 검증 강화

## 역량 표현 검토

- 지금 말할 수 있는 것
  - "Python 연산자 오버로드로 작은 Tensor graph를 capture할 수 있음"
  - "shape/dtype 규칙을 분리하고, 지원하지 않는 broadcasting을 컴파일 전에 거절할 수 있음"
  - "Graph IR을 MLIR `func/scf/arith/memref` 텍스트로 낮추고 verifier를 통과시킬 수 있음"
  - "2D matmul을 reduction loop로 lowering하고, `memref.alloc` 기반 중간 버퍼로 bias add를 연결할 수 있음"
  - "생성 MLIR을 LLVM/native shared library까지 내려 ctypes로 호출해 interpreter 결과와 비교할 수 있음"
- 아직 과장하면 안 되는 것
  - "프로덕션급 MLIR compiler를 만들 수 있음"
  - "일반 DAG 전체에 대한 buffer allocation과 scheduling을 구현했음"
  - "Inductor/XLA 수준의 fusion optimizer를 구현했음"
- 더 정확한 자기소개 문장
  - "작은 텐서 컴파일러를 직접 만들며 graph capture, shape inference, MLIR lowering, LLVM/native 실행까지 end-to-end로 연결해 본 엔지니어"
  - "MatMul과 bias add를 loop와 memref 수준으로 낮추고, 중간 버퍼 기반 baseline을 만든 뒤 fusion 최적화로 넘어갈 준비가 된 엔지니어"
