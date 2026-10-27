# M6 CPU Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 자체 컴파일러 최적화 전후와 PyTorch eager/Inductor, JAX/XLA의 동일 CPU 계산을 정확성 검증 후 재현 가능하게 비교한다.

**Architecture:** 고정 seed로 공통 float32 입력을 만들고, 각 실행 경로가 같은 계산을 수행하도록 작은 어댑터를 둔다. 최초 사용 시간과 반복 호출 시간은 별도로 측정하며, 정확성 실패나 실행 불가 상태를 성능 결과로 취급하지 않는다. 결과는 환경 정보와 원시 표본을 포함한 JSON으로 저장한다.

**Tech Stack:** Python 3.12, `uv`, NumPy/PyTorch/JAX(benchmark 전용 의존성), pytest, ruff, 기존 MLIR/LLVM CLI와 `ctypes`.

**Spec:** `docs/product-requirements.md`의 M6 및 8장, `docs/memo/2026-10-08/01-add-relu-fusion.md`의 M6 메모.

## Global Constraints

- CPU, 고정 shape, C-contiguous float32 입력을 주 비교 대상으로 한다.
- 워크로드는 `relu(x + b)`, `x @ w`, `relu(x @ w1 + b1) @ w2 + b2`이다. 첫 워크로드의 `b`는 현재 원소별 emitter가 지원하는 `x`와 같은 shape로 둔다.
- 자체 최적화 off/on의 MLIR·LLVM 공통 변환 설정을 동일하게 둔다.
- 정확성 허용 오차는 우선 `atol=1e-5`, `rtol=1e-4`로 두고, 변경하면 근거를 저장한다.
- 반복 실행은 워밍업 뒤 최소 30회, 중앙값·25/75백분위수·원시 표본을 저장한다.
- Python 프로젝트와 테스트는 `uv` 및 루트 `.venv`를 사용한다.
- 핵심 코드와 테스트에는 단계·의도·제외 범위를 설명하는 한국어 주석을 남긴다.
- 완료 전 `uv run pytest`와 `uv run ruff check .`를 실행한다.

## Review Focus

- 정확성 실패: 실패 대상의 시간은 비교표에서 제외하고 오차와 원인을 기록한다.
- 최초 사용: 입력 준비와 import를 제외하고 컴파일 시작부터 첫 결과 완료까지 잰다.
- 반복 실행: 입력 변환을 제외하되 호출 내부의 출력 버퍼 할당은 포함한다.
- 비동기 완료: JAX 결과에 `block_until_ready()`를 호출한 뒤 시계를 멈춘다.
- 최적화 범위: 현재 `relu(x + b)`와 단독 MatMul 경로는 M5 fusion 대상이 아닐 수 있으므로, on/off를 측정하되 융합 효과로 해석하지 않는다. 2층 MLP의 `add -> relu` 경로를 확인한다.

---

### Task 1: 공통 워크로드와 정확성 계약

**Files:**
- Create: `examples/benchmark/m6_cpu.py` — 실행 진입점, 공통 입력·계산 정의
- Create: `tests/test_benchmark.py` — 입력과 수치 판정 테스트
- Modify: `pyproject.toml`, `uv.lock` — benchmark 전용 의존성 그룹

**Interfaces:**
- Produces: `make_case(workload: str, shape: tuple[int, ...], seed: int) -> dict[str, numpy.ndarray]`
- Produces: `check_accuracy(actual: numpy.ndarray, expected: numpy.ndarray, atol: float, rtol: float) -> dict[str, object]`

- [ ] 테스트에서 같은 seed의 동일 입력, 다른 seed의 다른 입력, `float32`·contiguous 상태를 확인한다.
- [ ] 정확성 테스트에서 허용 범위 통과와 실패, 0 근처 값, shape 불일치를 확인한다. 실패 시 입력 생성 또는 `check_accuracy`를 의심한다. 시간 측정은 제외한다.
- [ ] 같은 shape의 `relu(x + b)`, 직사각형·홀수 차원 MatMul, 2층 MLP의 작은 사례를 정의한다. 큰 shape는 장비 예비 측정 후 고정한다.
- [ ] NumPy, PyTorch, JAX를 benchmark 전용 그룹에 추가하고, 실제 환경에서 세 라이브러리의 CPU import/기본 연산을 스모크 테스트한다.
- [ ] `uv run --group benchmark pytest tests/test_benchmark.py -q`로 확인한다.

### Task 2: 자체 컴파일러 off/on 실행 경로

**Files:**
- Modify: `examples/benchmark/m6_cpu.py`
- Modify: `tests/test_benchmark.py`

**Interfaces:**
- Consumes: Task 1의 공통 입력과 정확성 검사
- Produces: `prepare_native(case: dict[str, numpy.ndarray], optimize: bool, output_dir: Path) -> Callable[[], numpy.ndarray]`

- [ ] 테스트에서 동일 입력을 `optimize=False/True`로 컴파일한 native 결과가 기준값과 일치하는지 확인한다. 실패 시 `emit_mlir`, toolchain, `ctypes` 인자 순서를 확인한다. 속도 우열은 테스트하지 않는다.
- [ ] 기존 `trace`, `emit_mlir`, `verify_mlir_text`, `lower_mlir_to_llvm_ir`, `build_shared_library_from_llvm_ir`를 연결한다. 입력 배열은 호출 전 변환하고, 출력 배열은 매 호출에서 같은 방식으로 준비한다.
- [ ] 두 경로에서 공통 MLIR/LLVM 설정이 같은지 확인하고, 실제 fusion이 나타나는 워크로드와 나타나지 않는 워크로드를 결과에 표시한다.
- [ ] `uv run --group benchmark pytest tests/test_benchmark.py -q`로 확인한다.

### Task 3: 외부 CPU 실행 경로

**Files:**
- Modify: `examples/benchmark/m6_cpu.py`
- Modify: `tests/test_benchmark.py`

**Interfaces:**
- Consumes: Task 1의 공통 입력·기준값
- Produces: `prepare_pytorch(case, compiled: bool)`, `prepare_jax(case, compiled: bool)`의 호출 가능한 실행 경로

- [ ] 동일 계산을 PyTorch eager, `torch.compile`/Inductor, JAX `jit`/XLA로 구현한다. 입력 변환은 측정 밖에 두고, 출력 완료와 결과 추출은 정확성 검사 전에 수행한다.
- [ ] 각 대상의 작은 사례를 기준값과 비교하는 테스트를 추가한다. 설치·backend 문제로 실행 불가한 대상은 실제 오류를 기록하며 다른 실행기로 대신하지 않는다.
- [ ] `uv run --group benchmark pytest tests/test_benchmark.py -q`로 확인한다.

### Task 4: 측정기와 결과 저장

**Files:**
- Modify: `examples/benchmark/m6_cpu.py`
- Modify: `tests/test_benchmark.py`
- Create: `docs/benchmarks/README.md` — 실행 명령과 결과 필드 설명

**Interfaces:**
- Consumes: Tasks 2–3의 실행 경로와 정확성 상태
- Produces: `measure_first_use(...)`, `measure_steady(..., repeats: int)`, JSON 결과 파일

- [ ] 가짜 실행 함수를 사용해 최초 사용과 반복 호출 구간이 분리되고, 실패 대상은 반복 측정하지 않는지 테스트한다. 실패 시 측정기 또는 결과 직렬화를 확인한다. 실제 성능 수치의 크기는 테스트하지 않는다.
- [ ] 입력 준비 뒤 `prepare_native` 또는 외부 backend의 컴파일 시작부터 첫 호출 완료까지 측정한다. 가능하면 새 프로세스·분리된 캐시로 재측정하고, 통제가 불가능한 캐시는 결과에 명시한다.
- [ ] 워밍업 후 30회 이상 `perf_counter_ns` 표본을 수집하고, 짧은 실행은 묶음 반복으로 측정한다. 대상 순서를 여러 차례 바꾼다.
- [ ] OS/CPU, Python·도구·프레임워크 버전, shape, dtype, seed, 스레드/캐시 조건, 정확성 오차, 최초 시간, 원시 표본과 분위수를 JSON에 저장한다.
- [ ] `uv run --group benchmark pytest tests/test_benchmark.py -q`로 확인한다.

### Task 5: 실제 CPU 결과와 M6 완료 판정

**Files:**
- Modify: `docs/benchmarks/README.md`
- Add: `docs/benchmarks/` 아래 측정 조건과 원시 결과 JSON

**Interfaces:**
- Consumes: Task 4의 벤치마크 명령과 JSON
- Produces: 자체 off/on 비교표, 다섯 대상의 워크로드별 결과표, 실행 불가 사유

- [ ] 작은·중간·큰 shape를 짧게 예비 측정한 뒤 고정한다. 실행 가능 여부와 정확성을 먼저 확인한다.
- [ ] CPU 스레드 요청값과 확인 가능한 실제 상태를 기록하고, 자체 off/on과 외부 대상의 호출 경계를 문서화한다.
- [ ] 최초 사용과 반복 실행을 별도 표로 정리한다. 성능 차이의 원인은 증거가 없는 한 가설로 표시한다.
- [ ] `uv run pytest`, `uv run ruff check .`, 벤치마크 재실행을 확인한다. 재실행 때의 변동도 함께 기록한다.

## 실행 순서와 학습 포인트

1. 정확성 계약과 작은 입력: 성능보다 의미 보존이 먼저임을 확인.
2. 자체 off/on: M5의 MLIR 구조 차이와 실제 실행시간 차이를 구분.
3. 외부 비교: 같은 연산이라도 컴파일·호출 경계가 다른 점 확인.
4. 측정·기록: 워밍업, 캐시, 동기화, 반복 변동을 통제·공개.
5. 해석: 측정값과 원인 가설을 분리. 재현 문서와 종합 데모는 M7에서 마무리.
