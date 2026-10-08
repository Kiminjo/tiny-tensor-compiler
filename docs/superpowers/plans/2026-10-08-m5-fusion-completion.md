# M5 Fusion Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** M5 완료 조건인 사용 관계 분석, bias+ReLU fusion, 중간 버퍼 제거, 최적화 스위치, 공유 중간값 안전 생략, 전후 산출물 비교를 닫는다.

**Architecture:** 현재 구현은 `NodeGraph`를 직접 rewrite하지 않고, MLIR buffer pipeline emission 시점에 fusion 대상 `add` node id를 표시한다. `consumer_counts(graph)`로 단일 소비자 조건을 판단하고, `emit_mlir(..., optimize=True)`일 때만 fused add+relu lowering을 사용한다.

**Tech Stack:** Python 3.12, `uv`, pytest, ruff, MLIR/LLVM CLI(`mlir-opt`, `mlir-translate`, `llc`, `clang`), `ctypes`.

**Spec:** `docs/product-requirements.md`

## Global Constraints

- 답변과 코드 설명은 한국어를 기본으로 한다.
- Python 프로젝트 관리는 `uv`를 사용하고, 가상환경은 루트의 `.venv`를 사용한다.
- MLIR/LLVM은 Python 라이브러리 바인딩이 아니라 CLI + `subprocess` 텍스트 파이프라인을 우선한다.
- 완료 전에는 `uv run pytest`와 `uv run ruff check .`를 실행해 확인한다.
- M5 필수 범위는 사용 관계 분석, bias+ReLU 융합, 중간 버퍼 제거, 최적화 스위치다.
- MatMul 루프 순서 변경과 타일링은 필수가 아니다.

## Review Focus

- 공유 중간값: `add` 결과가 `relu` 외에도 쓰이면 add temp buffer가 유지되어야 한다.
- 기본값 호환성: `emit_mlir(..., optimize=False)` 또는 기본 호출은 기존 baseline 구조를 유지해야 한다.
- 산출물 비교: fusion 발생 여부를 실행시간이 아니라 MLIR의 temp alloc/store/load 차이로 설명해야 한다.
- native 정확성: optimized MLIR에서 컴파일된 함수 결과가 interpreter 기준값과 일치해야 한다.
- 문서 과장 방지: 이번 구현을 Inductor/XLA 수준 fusion optimizer나 일반 DAG optimizer로 설명하지 않아야 한다.

---

### Task 1: 공유 중간값 fusion 생략 테스트

**Files:**
- Modify: `tests/test_emitter.py`
- Modify: `tests/test_native.py`

**Interfaces:**
- Consumes: `emit_mlir(graph, output, function_name="...", optimize=True) -> str`
- Produces: 공유 `add` 결과가 있으면 fusion하지 않는 회귀 테스트

- [ ] **Step 1: emitter 실패 테스트 추가**

```python
def test_emit_mlir_skips_add_relu_fusion_when_add_has_multiple_consumers() -> None:
    # 목적: add 결과가 relu 외에도 쓰이면 temp buffer를 유지하는지 확인한다.
    # 실패하면 production 쪽 use-def 조건이 다중 consumer를 놓친 것이다.
    # 제외: 성능 측정. 이 테스트는 안전한 fusion 생략만 검증한다.
    def model(x, w, b):
        linear = x @ w + b
        return linear.relu() + linear

    graph, output = trace(model, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="shared_add_not_fused", optimize=True)

    assert "%temp4 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "memref.store %biased4, %temp4[%i4_0, %i4_1] : memref<2x2xf32>" in mlir_text
    assert "memref.load %temp4[%i5_0, %i5_1] : memref<2x2xf32>" in mlir_text
    verify_mlir_text(mlir_text, _test_toolchain())
```

- [ ] **Step 2: 테스트 실행**

Run: `uv run pytest tests/test_emitter.py::test_emit_mlir_skips_add_relu_fusion_when_add_has_multiple_consumers -q`

Expected: 현재 구현이 맞으면 PASS. 실패하면 `_fused_add_relu_inputs`의 `consumer_counts` 조건을 수정한다.

- [ ] **Step 3: native 의미 보존 테스트 추가**

```python
def test_optimized_shared_add_relu_graph_keeps_shared_value_and_matches_interpreter(tmp_path: Path) -> None:
    # 목적: 공유 중간값 때문에 fusion을 생략한 optimized 경로도 native 결과가 맞는지 확인한다.
    # 실패하면 temp 유지 조건, add/relu lowering, 또는 ctypes 호출 순서를 확인한다.
    # 제외: benchmark. 여기서는 안전한 생략과 수치 일치만 본다.
    def model(x, w, b):
        linear = x @ w + b
        return linear.relu() + linear

    toolchain = _test_toolchain()
    graph, output = trace(model, {"x": (2, 3), "w": (3, 2), "b": (2,)})
    mlir_text = emit_mlir(graph, output, function_name="shared_add_not_fused", optimize=True)

    assert "%temp4 = memref.alloc()" in mlir_text

    verify_mlir_text(mlir_text, toolchain)
    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    library_path = build_shared_library_from_llvm_ir(llvm_ir, tmp_path, module_name="shared_add_not_fused", toolchain=toolchain)

    library = ctypes.CDLL(str(library_path))
    library.shared_add_not_fused.argtypes = [ctypes.POINTER(ctypes.c_float)] * 4
    library.shared_add_not_fused.restype = None

    input_values = {
        "x": [[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]],
        "w": [[0.5, -1.0], [1.5, 0.25], [-1.0, 2.0]],
        "b": [0.1, -0.2],
    }
    expected = _flatten_2d(evaluate(graph, output, input_values))

    x = _float_array(_flatten_2d(input_values["x"]))
    w = _float_array(_flatten_2d(input_values["w"]))
    b = _float_array(input_values["b"])
    out = (ctypes.c_float * 4)()

    library.shared_add_not_fused(x, w, b, out)

    assert list(out) == pytest.approx(expected)
```

- [ ] **Step 4: native 테스트 실행**

Run: `uv run pytest tests/test_native.py::test_optimized_shared_add_relu_graph_keeps_shared_value_and_matches_interpreter -q`

Expected: PASS.

### Task 2: M5 산출물 비교 예제

**Files:**
- Create: `examples/pipeline/mlp3_fusion_compare.py`
- Modify: `tests/test_examples.py`
- Modify: `docs/fusion-baselines/README.md`

**Interfaces:**
- Consumes: `emit_mlir(..., optimize=False/True)`
- Produces: baseline/fused MLIR 파일과 비교 요약 텍스트

- [ ] **Step 1: 예제 테스트 추가**

```python
def test_mlp3_fusion_compare_example_writes_baseline_and_fused_artifacts() -> None:
    # 목적: M5 완료 산출물인 최적화 전후 MLIR 비교 파일이 재생성되는지 확인한다.
    # 실패하면 예제 경로, optimize 스위치, 또는 산출물 저장명을 확인한다.
    # 제외: benchmark. fusion 효과는 MLIR 구조 차이로만 검증한다.
    result = subprocess.run(
        [sys.executable, "examples/pipeline/mlp3_fusion_compare.py"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "mlp3_buffer_pipeline.mlir" in result.stdout
    assert "mlp3_add_relu_fused.mlir" in result.stdout
    assert "removed add temp buffers: 2" in result.stdout
```

- [ ] **Step 2: 예제 구현**

예제는 3층 MLP를 trace하고 `optimize=False`, `optimize=True` MLIR을 각각 저장한다.

저장 파일:
- `docs/fusion-baselines/mlp3_buffer_pipeline.mlir`
- `docs/fusion-baselines/mlp3_add_relu_fused.mlir`

출력 요약:
- baseline temp alloc 수
- fused temp alloc 수
- 제거된 add temp buffer 수
- fused MLIR의 verifier 통과 여부

- [ ] **Step 3: 예제 테스트 실행**

Run: `uv run pytest tests/test_examples.py::test_mlp3_fusion_compare_example_writes_baseline_and_fused_artifacts -q`

Expected: PASS.

- [ ] **Step 4: README 갱신**

`docs/fusion-baselines/README.md`에 `mlp3_buffer_pipeline`과 `mlp3_add_relu_fused` 설명을 추가한다.

### Task 3: M5 완료 메모와 최종 검증

**Files:**
- Modify: `docs/memo/2026-10-08/01-add-relu-fusion.md`
- Optional Modify: `docs/product-requirements.md` 체크리스트

**Interfaces:**
- Consumes: Task 1/2의 테스트와 산출물
- Produces: M5 완료 조건 설명과 검증 로그

- [ ] **Step 1: 메모 보강**

`docs/memo/2026-10-08/01-add-relu-fusion.md`에 다음을 추가한다.

- 공유 중간값 예제와 fusion 생략 이유
- baseline/fused MLIR 산출물 경로
- M5 완료 조건별 증거
- 다음 M6 벤치마크에서 측정할 항목

- [ ] **Step 2: 전체 검증**

Run: `uv run pytest`

Expected: 전체 테스트 PASS.

- [ ] **Step 3: lint 검증**

Run: `uv run ruff check .`

Expected: `All checks passed!`

- [ ] **Step 4: 최종 상태 확인**

Run: `git status --short`

Expected: 의도한 production/test/docs/example/artifact 변경만 남음.
