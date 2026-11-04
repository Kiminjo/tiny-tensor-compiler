# M7 CPU Pipeline Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 검증된 입력으로 그래프를 CPU에서 호출하고, 컴파일 산출물과 오류를 보존하며, 변경된 emitter 기준으로 M6 결과를 재측정한다.

**Architecture:** 공개 `compile_graph`가 기존 emitter → CLI toolchain → native builder를 순서대로 연결한다. 반환된 callable이 buffer protocol 입력을 검사하고 복사한 뒤 `ctypes`로 호출한다. 기존 벤치마크 코드를 그대로 다시 실행해 새 JSON과 해석을 남긴다.

**Tech Stack:** Python 3.12, `uv`, 표준 라이브러리 `ctypes`/`memoryview`, 기존 MLIR/LLVM CLI, pytest, Ruff.

**Spec:** `docs/product-requirements.md` F07/F10, M7; 2026-11-04 사용자 승인.

## Global Constraints

- 핵심 코드·테스트의 의도와 범위를 한국어 주석으로 설명한다.
- MLIR/LLVM Python 바인딩 대신 CLI와 subprocess를 사용한다.
- 새 필수 의존성 없이 기존 `uv` 환경을 사용한다.
- 완료 전에 `uv run pytest`, `uv run ruff check .` 실행.

## Review Focus

- 누락·추가 입력: native 호출 전에 명확한 `ValueError`.
- dtype·shape·C 연속성 오류: 포인터 변환 전에 거절.
- 컴파일 도구 실패: 실패 단계와 stderr를 산출물 디렉터리에 기록.
- 반복 호출: 입력이 수정되지 않고 출력이 새 버퍼에 저장됨.
- 재측정 오류: 정확성 실패나 backend 오류를 정상 시간으로 해석하지 않음.

---

### Task 1: 안전한 CPU 호출 경계

**Files:** Create `src/tiny_tensor_compiler/compiler.py`; modify `src/tiny_tensor_compiler/__init__.py`; create `tests/test_compiler.py`.

**Interfaces:** `compile_graph(graph, output, artifact_dir, *, optimize=False) -> CompiledProgram`; `CompiledProgram(**inputs) -> list`.

- [x] 입력 누락·추가, dtype·shape·연속성, 반복 호출 테스트 작성 후 실패 확인.
- [x] 기존 emitter/toolchain/native 함수 조합과 `memoryview` 검사 구현.
- [x] 통합 테스트 통과 확인.

### Task 2: 파이프라인 산출물과 데모

**Files:** Modify `src/tiny_tensor_compiler/compiler.py`; create `examples/pipeline/m7_cpu_demo.py`; modify `README.md` and `tests/test_compiler.py`.

**Interfaces:** 산출물 `graph.txt`, `module.mlir`, `module.lowered.mlir`, `module.ll`, object/shared library, `toolchain.json`; 실패 시 `failure.json`.

- [x] 도구 실패 테스트 작성 후 실패 확인.
- [x] 단계별 산출물·진단 기록 구현, 데모에서 인터프리터와 native 결과 대조.
- [x] README 명령으로 재현 확인.

### Task 3: M6 재측정과 해석

**Files:** Create `docs/benchmarks/m6-refresh-2026-11-04/*.json`; modify `docs/benchmarks/README.md`; add `docs/memo/2026-11-04/01-m7-priorities.md`.

- [x] 3 workload × 3 size × 기본/역순의 18개 실행. 각 5 backend의 정확성·상태 확인.
- [x] 새 측정 표와 환경, 변동, fusion 범위를 문서화.
- [x] `uv run pytest`, `uv run ruff check .`와 Git 상태 확인.
