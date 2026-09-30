# Buffer-Based Bias Add Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `x @ w + b` 그래프를 중간 `memref.alloc` 버퍼 기반 MLIR로 낮추고 native 실행 결과를 interpreter와 맞춘다.

**Architecture:** 기존 `matmul` 단독 전용 lowering을 한 단계 일반화해서 `matmul -> temp0 -> add -> out`만 지원한다. 이번 단계에서는 완전한 graph scheduler나 buffer allocator를 만들지 않고, `emit_mlir()` 안에서 “최종 출력이 add이고 한쪽 입력이 matmul, 다른 쪽 입력이 1D bias input”인 형태만 명시적으로 낮춘다.

**Tech Stack:** Python 3.13, pytest, ruff, MLIR/LLVM CLI(`mlir-opt`, `mlir-translate`, `llc`, `clang`), ctypes native 실행

**Spec:** `docs/memo/2026-09-28/02-next-step-buffer-based-bias-add.md`

## Global Constraints

- 답변과 코드 설명은 한국어를 기본으로 한다.
- Python 프로젝트 관리는 `uv`를 사용하고, 가상환경은 루트의 `.venv`를 사용한다.
- MLIR/LLVM은 Python 라이브러리 바인딩이 아니라 CLI + `subprocess` 텍스트 파이프라인을 우선한다.
- 완료 전에는 `uv run pytest`와 `uv run ruff check .`를 실행해 확인한다.
- 이번 범위는 2D `input @ input` 결과 `(M, N)`에 1D bias input `(N,)`를 더하는 `x @ w + b`만 포함한다.
- `relu(x @ w + b)`와 여러 matmul이 섞인 일반 DAG lowering은 후속 단계로 둔다.
- 교육용 저장소이므로 핵심 production 코드와 테스트에는 한국어 주석을 남긴다.

## Review Focus

- bias가 왼쪽에 오는 `b + x @ w`: add는 교환 가능하지만 lowering 패턴 탐지는 양방향이어야 한다.
- bias shape가 `(N,)`이 아닌 input: graph rule에서 거르지만 emitter도 잘못된 memref index를 만들지 않아야 한다.
- add의 matmul이 아닌 쪽이 scalar constant인 경우: 이번 lowering 범위 밖이면 명확히 거절해야 한다.
- matmul 입력이 input node가 아닌 경우: 기존 matmul 단독 lowering과 같은 제약을 유지해야 한다.
- `memref.alloc`로 만든 temp buffer: native lowering까지 통과하도록 `memref.dealloc` 위치와 타입이 맞아야 한다.

---

### Task 1: Emitter Pattern Guard

**Files:**
- Modify: `src/tiny_tensor_compiler/emitter.py`
- Test: `tests/test_emitter.py`

**Interfaces:**
- Consumes: `emit_mlir(graph: NodeGraph, output: Tensor, function_name: str = "main") -> str`
- Produces: `_find_matmul_bias_add(output_node: Node) -> tuple[Node, Node] | None`

- [ ] **Step 1: Write the failing tests**

Add these tests to `tests/test_emitter.py`.

```python
def test_emit_mlir_recognizes_matmul_plus_1d_bias_as_buffer_pipeline() -> None:
    # 목적: output node가 add여도 matmul 결과를 중간 버퍼에 저장하는 lowering 경로로 들어가는지 확인한다.
    # 실패하면 production 쪽 `emit_mlir`의 matmul+bias 패턴 탐지를 확인한다.
    # 제외: relu, 여러 중간 버퍼, 일반 DAG scheduling. 이번 테스트는 첫 buffer pipeline만 검증한다.
    graph, output = trace(lambda x, w, b: x @ w + b, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="linear")

    assert "func.func @linear(%x: memref<2x3xf32>, %w: memref<3x2xf32>, %b: memref<2xf32>, %out: memref<2x2xf32>)" in mlir_text
    assert "%temp0 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "memref.store %sum, %temp0[%m, %n] : memref<2x2xf32>" in mlir_text
    assert "%matmul_value = memref.load %temp0[%m, %n] : memref<2x2xf32>" in mlir_text
    assert "%bias_value = memref.load %b[%n] : memref<2xf32>" in mlir_text
    assert "%biased = arith.addf %matmul_value, %bias_value : f32" in mlir_text
    assert "memref.store %biased, %out[%m, %n] : memref<2x2xf32>" in mlir_text
    assert "memref.dealloc %temp0 : memref<2x2xf32>" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())


def test_emit_mlir_recognizes_1d_bias_plus_matmul_as_buffer_pipeline() -> None:
    # 목적: add의 교환법칙 때문에 bias가 왼쪽에 있어도 같은 lowering을 쓰는지 확인한다.
    # 실패하면 production 쪽 `_find_matmul_bias_add`의 양방향 패턴 탐지를 확인한다.
    graph, output = trace(lambda x, w, b: b + x @ w, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="linear_bias_left")

    assert "%temp0 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "%bias_value = memref.load %b[%n] : memref<2xf32>" in mlir_text
    assert "%biased = arith.addf %matmul_value, %bias_value : f32" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
uv run pytest tests/test_emitter.py::test_emit_mlir_recognizes_matmul_plus_1d_bias_as_buffer_pipeline tests/test_emitter.py::test_emit_mlir_recognizes_1d_bias_plus_matmul_as_buffer_pipeline -v
```

Expected: FAIL with the existing `"same shape"` `NotImplementedError` from `_require_elementwise_shapes()`.

- [ ] **Step 3: Add the smallest pattern helper**

In `src/tiny_tensor_compiler/emitter.py`, add a helper near `_emit_matmul_mlir`.

```python
def _find_matmul_bias_add(output_node: Node) -> tuple[Node, Node] | None:
    """이번 단계에서 지원하는 `matmul + 1D bias` 패턴만 찾는다.

    ELI5로 말하면, add의 두 입력 중 하나가 행렬곱 결과이고 다른 하나가
    bias 벡터인지 확인한다. 일반 graph matching이 아니라 Linear 한 조각만
    다루는 최소 패턴 매칭이다.
    """

    if output_node.op != "add":
        return None

    lhs, rhs = output_node.inputs
    candidates = ((lhs, rhs), (rhs, lhs))
    for matmul_node, bias_node in candidates:
        if matmul_node.op == "matmul" and bias_node.op == "input":
            if len(matmul_node.shape) == 2 and bias_node.shape == (matmul_node.shape[1],):
                return matmul_node, bias_node
    return None
```

Then change the dispatch in `emit_mlir()`.

```python
    matmul_bias_add = _find_matmul_bias_add(output.node)
    if matmul_bias_add is not None:
        matmul_node, bias_node = matmul_bias_add
        return _emit_matmul_bias_add_mlir(graph, output, matmul_node, bias_node, function_name)

    if output.node.op == "matmul":
        return _emit_matmul_mlir(graph, output, function_name)
```

- [ ] **Step 4: Run tests to verify the failure moves**

Run:

```bash
uv run pytest tests/test_emitter.py::test_emit_mlir_recognizes_matmul_plus_1d_bias_as_buffer_pipeline -v
```

Expected: FAIL with `NameError` or `NameError`-equivalent because `_emit_matmul_bias_add_mlir` is not implemented yet.

### Task 2: Buffer-Based MLIR Lowering

**Files:**
- Modify: `src/tiny_tensor_compiler/emitter.py`
- Test: `tests/test_emitter.py`

**Interfaces:**
- Consumes: `_find_matmul_bias_add(output_node: Node) -> tuple[Node, Node] | None`
- Produces: `_emit_matmul_bias_add_mlir(graph: NodeGraph, output: Tensor, matmul_node: Node, bias_node: Node, function_name: str) -> str`

- [ ] **Step 1: Implement the minimal lowering function**

Add this function in `src/tiny_tensor_compiler/emitter.py` near `_emit_matmul_mlir`.

```python
def _emit_matmul_bias_add_mlir(
    graph: NodeGraph,
    output: Tensor,
    matmul_node: Node,
    bias_node: Node,
    function_name: str,
) -> str:
    """`x @ w + b`를 `matmul -> temp0 -> add -> out` 두 단계로 낮춘다."""

    lhs, rhs = matmul_node.inputs
    if lhs.op != "input" or rhs.op != "input":
        raise NotImplementedError("MLIR matmul+bias lowering currently supports input @ input only.")
    if len(lhs.shape) != 2 or len(rhs.shape) != 2 or len(output.shape) != 2:
        raise NotImplementedError("MLIR matmul+bias lowering currently supports 2D matmul outputs only.")

    m, k = lhs.shape
    rhs_k, n = rhs.shape
    if rhs_k != k or matmul_node.shape != (m, n) or output.shape != (m, n):
        raise ValueError("MatMul+bias node metadata is inconsistent with its inputs.")
    if bias_node.shape != (n,):
        raise NotImplementedError("MLIR matmul+bias lowering currently supports 1D bias matching the output columns.")

    inputs = [node for node in graph.nodes if node.op == "input"]
    signature = ", ".join([*_format_input_args(inputs), f"%out: {_memref_type(output.shape)}"])
    constants = _index_constants((*output.shape, k))
    lhs_name = lhs.attrs["name"]
    rhs_name = rhs.attrs["name"]
    bias_name = bias_node.attrs["name"]
    lhs_type = _memref_type(lhs.shape)
    rhs_type = _memref_type(rhs.shape)
    bias_type = _memref_type(bias_node.shape)
    out_type = _memref_type(output.shape)

    # temp0는 graph node 사이 값을 넘기는 첫 번째 중간 버퍼다.
    # 최적화 관점에서는 바로 fusion할 수 있지만, 이번 단계의 목적은
    # "노드 결과를 메모리에 저장하고 다음 노드가 다시 읽는다"는 구조를 배우는 것이다.
    lines = [
        "module {",
        f"  func.func @{function_name}({signature}) " + "{",
        *constants,
        f"    %temp0 = memref.alloc() : {out_type}",
        "    %zero = arith.constant 0.0 : f32",
        f"    scf.for %m = %c0 to %c{m} step %c1 " + "{",
        f"      scf.for %n = %c0 to %c{n} step %c1 " + "{",
        f"        %sum = scf.for %k = %c0 to %c{k} step %c1 iter_args(%acc = %zero) -> (f32) "
        + "{",
        f"          %lhs = memref.load %{lhs_name}[%m, %k] : {lhs_type}",
        f"          %rhs = memref.load %{rhs_name}[%k, %n] : {rhs_type}",
        "          %product = arith.mulf %lhs, %rhs : f32",
        "          %next = arith.addf %acc, %product : f32",
        "          scf.yield %next : f32",
        "        }",
        f"        memref.store %sum, %temp0[%m, %n] : {out_type}",
        "      }",
        "    }",
        f"    scf.for %m = %c0 to %c{m} step %c1 " + "{",
        f"      scf.for %n = %c0 to %c{n} step %c1 " + "{",
        f"        %matmul_value = memref.load %temp0[%m, %n] : {out_type}",
        f"        %bias_value = memref.load %{bias_name}[%n] : {bias_type}",
        "        %biased = arith.addf %matmul_value, %bias_value : f32",
        f"        memref.store %biased, %out[%m, %n] : {out_type}",
        "      }",
        "    }",
        f"    memref.dealloc %temp0 : {out_type}",
        "    return",
        "  }",
        "}",
    ]
    return "\n".join(lines) + "\n"
```

- [ ] **Step 2: Run emitter tests**

Run:

```bash
uv run pytest tests/test_emitter.py -v
```

Expected: PASS.

### Task 3: Native Bias Add Verification

**Files:**
- Modify: `tests/test_native.py`

**Interfaces:**
- Consumes: `emit_mlir()`, `lower_mlir_to_llvm_ir()`, `build_shared_library_from_llvm_ir()`
- Produces: native regression coverage for `x @ w + b`

- [ ] **Step 1: Add the failing native test**

Add this test to `tests/test_native.py`.

```python
def test_emitted_matmul_bias_add_mlir_matches_interpreter_natively(tmp_path: Path) -> None:
    # 목적: `x @ w + b`가 interpreter 기준값과 native 실행에서 같은지 확인한다.
    # 실패하면 `emit_mlir`의 temp buffer 저장/로드, bias `%n` 인덱싱, 또는 memref.dealloc 위치를 확인한다.
    # 제외: relu, 다층 MLP, transpose. 이번 테스트는 buffer 기반 bias add의 수치 의미만 검증한다.
    from tiny_tensor_compiler import evaluate

    toolchain = _test_toolchain()
    graph, output = trace(lambda x, w, b: x @ w + b, {"x": (2, 3), "w": (3, 2), "b": (2,)})
    mlir_text = emit_mlir(graph, output, function_name="linear")

    verify_mlir_text(mlir_text, toolchain)
    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    library_path = build_shared_library_from_llvm_ir(llvm_ir, tmp_path, module_name="linear", toolchain=toolchain)

    library = ctypes.CDLL(str(library_path))
    library.linear.argtypes = [ctypes.POINTER(ctypes.c_float)] * 4
    library.linear.restype = None

    x_values = [[1.0, -2.0, 3.0], [-1.0, 0.0, 2.0]]
    w_values = [[2.0, -1.0], [0.5, 4.0], [-3.0, 2.0]]
    b_values = [10.0, -1.0]
    expected = evaluate(graph, output, {"x": x_values, "w": w_values, "b": b_values})

    x = (ctypes.c_float * 6)(1.0, -2.0, 3.0, -1.0, 0.0, 2.0)
    w = (ctypes.c_float * 6)(2.0, -1.0, 0.5, 4.0, -3.0, 2.0)
    b = (ctypes.c_float * 2)(10.0, -1.0)
    out = (ctypes.c_float * 4)()
    library.linear(x, w, b, out)

    assert list(out) == [item for row in expected for item in row]
```

- [ ] **Step 2: Run the native test**

Run:

```bash
uv run pytest tests/test_native.py::test_emitted_matmul_bias_add_mlir_matches_interpreter_natively -v
```

Expected: PASS. If MLIR/LLVM tools are missing, pytest should skip through `_test_toolchain()`.

### Task 4: Final Regression

**Files:**
- Modify: none expected

**Interfaces:**
- Consumes: all changed tests and production code
- Produces: verified working tree state for this task

- [ ] **Step 1: Run all tests**

Run:

```bash
uv run pytest
```

Expected: PASS or documented skips for missing local MLIR/LLVM CLI tools.

- [ ] **Step 2: Run lint**

Run:

```bash
uv run ruff check .
```

Expected: PASS.

- [ ] **Step 3: Review the diff**

Run:

```bash
git diff -- src/tiny_tensor_compiler/emitter.py tests/test_emitter.py tests/test_native.py
```

Expected: diff is limited to the bias-add lowering and its tests. Do not revert unrelated pre-existing changes such as `docs/memo/2026-09-27/01-mlir-emitter-qna.md` or `graph.png`.

## Self-Review

- Spec coverage: the plan implements the memo decision “A. 중간 버퍼 방식” for `x @ w + b`, including `memref.alloc`, matmul-to-temp, bias add to output, and native verification.
- Deliberate gap: `relu(x @ w + b)` is not implemented here because it requires either a second temp buffer or a small extension of the post-matmul pipeline. That is the next plan after this one passes.
- Placeholder scan: no placeholder keywords, generic “handle edge cases” instruction, or undefined future signatures remain.
- Type consistency: `_find_matmul_bias_add()` returns `(matmul_node, bias_node)`, and `_emit_matmul_bias_add_mlir()` consumes those exact names.
- Review Focus mapping: 양방향 bias 위치는 Task 1 테스트, bias shape와 matmul input 제약은 Task 2 guard, native temp/dealloc correctness는 Task 3 테스트가 담당한다.
