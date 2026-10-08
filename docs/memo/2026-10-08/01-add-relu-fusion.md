# 단일 소비자 add-relu fusion 정리

## 한 줄 요약

- 오늘 수정의 핵심은 `optimize=True`일 때 `add -> relu` 사이의 불필요한 중간 버퍼를 없애는 것
- 전체 AI 컴파일러 파이프라인에서는 **Graph IR 이후, MLIR emission 직전/도중의 아주 작은 fusion 최적화**에 해당
- 아직 `matmul`까지 한 loop로 합치는 큰 fusion은 아니며, 이번 단계는 `add` 결과 temp 제거에 집중

## ELI5 설명

- 기존 방식
  - `matmul` 결과를 종이에 적음
  - `add` 결과를 또 다른 종이에 적음
  - `relu`가 그 종이를 읽어 최종 종이에 적음
- 수정한 방식
  - `add` 결과를 따로 적지 않음
  - `relu`가 필요한 자리에서 바로 `add`를 계산하고, 음수면 0으로 바꿔 저장함
- 단, `add` 결과를 여러 곳에서 같이 쓰는 경우는 fusion하지 않음
  - 한 종이를 여러 사람이 봐야 하는데 종이를 없애면 안 되기 때문

## 구현 관점

### 1. 최적화 스위치 추가

`emit_mlir`에 `optimize` 옵션을 추가했다. 기본값은 `False`라서 기존 baseline lowering은 유지된다.

```python
def emit_mlir(
    graph: NodeGraph,
    output: Tensor,
    function_name: str = "main",
    optimize: bool = False,
) -> str:
    ...
```

- `optimize=False`
  - 학습용 baseline
  - 각 node 결과를 temp buffer에 물질화하기 쉬움
  - 생성 MLIR을 읽으면서 pipeline 단계를 따라가기 좋음
- `optimize=True`
  - 제한적 fusion 적용
  - 현재는 단일 소비자 `add -> relu`만 처리
  - 수치 결과는 interpreter/baseline과 같아야 함

### 2. use-def 분석으로 안전 조건 확인

이미 추가된 `consumer_counts(graph)`를 사용해 각 node 결과가 몇 번 소비되는지 확인한다.

```python
def _fused_add_relu_inputs(graph: NodeGraph) -> set[int]:
    """단일 소비자 `add -> relu` 패턴의 add node id를 찾는다."""

    use_counts = consumer_counts(graph)
    fused: set[int] = set()
    for node in graph.nodes:
        if node.op != "relu":
            continue
        (value_node,) = node.inputs
        if value_node.op == "add" and use_counts[value_node.id] == 1 and value_node.shape == node.shape:
            fused.add(value_node.id)
    return fused
```

판단 조건은 세 가지다.

- 소비자가 `relu`여야 함
- `relu`의 입력이 `add`여야 함
- 그 `add` 결과의 소비자 수가 정확히 1이어야 함

`value_node.shape == node.shape`도 확인한다. 지금 lowering은 같은 index 공간에서 `add`와 `relu`를 바로 이어 붙이는 단순한 방식이므로, shape이 같을 때만 허용하는 편이 안전하다.

### 3. add temp buffer 할당 제외

fusion 대상 add node는 temp buffer 목록에서 제외한다.

```python
def _buffer_nodes(graph: NodeGraph, output_node: Node, fused_adds: set[int] | None = None) -> list[Node]:
    """output이 아닌 tensor 결과 노드만 temp buffer 대상으로 고른다."""

    fused_adds = fused_adds or set()
    return [
        node
        for node in graph.nodes
        if node is not output_node
        and node.id not in fused_adds
        and node.op not in {"input", "constant"}
        and node.shape != ()
    ]
```

기존에는 `add` 결과가 `%temp{id}`에 저장됐다. 이제 fusion 대상이면 `%temp{id}` 자체가 생성되지 않는다.

### 4. relu lowering 중 add를 즉시 계산

`relu`를 emit할 때 입력 node가 fusion 대상 add이면, 별도 `memref.load %temp_add[...]`를 하지 않고 add의 양쪽 입력을 읽어 바로 계산한다.

```python
def _emit_pipeline_fused_add_relu(lines: list[str], add_node: Node, relu_node: Node, output_node: Node) -> None:
    """단일 소비자 `add -> relu`를 한 output loop 안에서 계산한다."""

    lhs, rhs = add_node.inputs
    loop_vars = _pipeline_loop_vars(relu_node)
    indent = "    " + "  " * len(relu_node.shape)

    _emit_pipeline_loops(lines, relu_node.shape, loop_vars)
    lhs_value = _emit_pipeline_scalar_load(
        lines,
        indent,
        lhs,
        output_node,
        relu_node.shape,
        loop_vars,
        f"lhs{relu_node.id}",
    )
    rhs_value = _emit_pipeline_scalar_load(
        lines,
        indent,
        rhs,
        output_node,
        relu_node.shape,
        loop_vars,
        f"rhs{relu_node.id}",
    )
    biased = f"%biased{relu_node.id}"
    lines.append(f"{indent}{biased} = arith.addf {lhs_value}, {rhs_value} : f32")
    lines.append(f"{indent}%zero_relu{relu_node.id} = arith.constant 0.0 : f32")
    lines.append(f"{indent}%is_negative{relu_node.id} = arith.cmpf olt, {biased}, %zero_relu{relu_node.id} : f32")
    result = f"%relu{relu_node.id}"
    lines.append(f"{indent}{result} = arith.select %is_negative{relu_node.id}, %zero_relu{relu_node.id}, {biased} : f32")
    lines.append(
        f"{indent}memref.store {result}, {_node_storage(relu_node, output_node)}[{', '.join(loop_vars)}] : "
        f"{_memref_type(relu_node.shape)}"
    )
    _close_loops(lines, relu_node.shape)
```

생성되는 MLIR의 핵심 모양은 다음과 같다.

```mlir
%lhs9 = memref.load %temp7[%i9_0, %i9_1] : memref<2x4xf32>
%rhs9 = memref.load %b1[%i9_1] : memref<4xf32>
%biased9 = arith.addf %lhs9, %rhs9 : f32
%zero_relu9 = arith.constant 0.0 : f32
%is_negative9 = arith.cmpf olt, %biased9, %zero_relu9 : f32
%relu9 = arith.select %is_negative9, %zero_relu9, %biased9 : f32
memref.store %relu9, %temp9[%i9_0, %i9_1] : memref<2x4xf32>
```

여기서 사라진 것은 `add` 결과를 위한 별도 temp다. `relu` 결과 temp는 다음 `matmul`이 읽어야 하므로 아직 남는다.

## 테스트 추가

### emitter 단위 테스트

`tests/test_emitter.py`에는 생성된 MLIR 텍스트가 의도한 구조인지 보는 테스트를 추가했다.

```python
def test_emit_mlir_can_fuse_single_consumer_add_into_relu() -> None:
    # 목적: M5 첫 fusion으로 단일 소비자 `add -> relu`의 add temp buffer가 사라지는지 확인한다.
    # 실패하면 production 쪽 optimize 스위치, use-def 조건, fused add+relu lowering을 확인한다.
    # 제외: matmul까지 한 loop로 합치는 커널 병합. 이번 테스트는 add 결과 temp 제거만 검증한다.
    graph, output = trace(lambda x, w, b: (x @ w + b).relu(), {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="linear_relu_fused", optimize=True)

    assert "func.func @linear_relu_fused" in mlir_text
    assert "%temp3 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "%temp4 = memref.alloc()" not in mlir_text
    assert "memref.store %biased4" not in mlir_text
    assert "%biased5 = arith.addf %lhs5, %rhs5 : f32" in mlir_text
    assert "%relu5 = arith.select %is_negative5, %zero_relu5, %biased5 : f32" in mlir_text
    assert "memref.store %relu5, %out[%i5_0, %i5_1] : memref<2x2xf32>" in mlir_text

    verify_mlir_text(mlir_text, _test_toolchain())
```

이 테스트가 보는 핵심은 세 가지다.

- matmul 결과 temp는 남아 있음
- add 결과 temp는 사라짐
- add와 relu가 같은 loop 안에서 이어짐

### native end-to-end 테스트

`tests/test_native.py`에는 3층 MLP를 실제 native shared library로 내려 실행하는 테스트를 추가했다.

```python
def test_optimized_three_layer_mlp_fuses_add_relu_and_matches_interpreter(tmp_path: Path) -> None:
    # 목적: M5 첫 fusion인 단일 소비자 `add -> relu` 제거가 native 결과를 바꾸지 않는지 확인한다.
    # 실패하면 `emit_mlir(optimize=True)`의 use-def 조건, fused add+relu lowering, 또는 ctypes 호출을 확인한다.
    # 제외: matmul까지 포함한 커널 병합과 benchmark. 여기서는 add temp 제거와 수치 일치만 검증한다.
    def model(x, w1, b1, w2, b2, w3, b3):
        hidden1 = (x @ w1 + b1).relu()
        hidden2 = (hidden1 @ w2 + b2).relu()
        return hidden2 @ w3 + b3

    graph, output = trace(model, ...)
    mlir_text = emit_mlir(graph, output, function_name="mlp3_fused", optimize=True)

    assert "%temp8 = memref.alloc()" not in mlir_text
    assert "%temp11 = memref.alloc()" not in mlir_text

    verify_mlir_text(mlir_text, toolchain)
    llvm_ir = lower_mlir_to_llvm_ir(mlir_text, toolchain)
    library_path = build_shared_library_from_llvm_ir(llvm_ir, tmp_path, module_name="mlp3_fused", toolchain=toolchain)
    ...
    library.mlp3_fused(x, w1, b1, w2, b2, w3, b3, out)

    assert list(out) == pytest.approx(expected)
```

이 테스트는 MLIR 구조만 보는 것이 아니라, 실제 컴파일된 함수의 수치 결과가 interpreter와 같은지도 확인한다. 최적화는 성능을 위해 구조를 바꾸지만, 의미는 바꾸면 안 된다.

## fusion 전후 차이

### 기존 baseline

```mlir
%temp4 = memref.alloc() : memref<2x2xf32>
...
%biased4 = arith.addf %lhs4, %rhs4 : f32
memref.store %biased4, %temp4[%i4_0, %i4_1] : memref<2x2xf32>
...
%value5 = memref.load %temp4[%i5_0, %i5_1] : memref<2x2xf32>
%relu5 = arith.select ...
memref.store %relu5, %out[%i5_0, %i5_1] : memref<2x2xf32>
```

### 수정 후 optimized lowering

```mlir
%lhs5 = memref.load %temp3[%i5_0, %i5_1] : memref<2x2xf32>
%rhs5 = memref.load %b[%i5_1] : memref<2xf32>
%biased5 = arith.addf %lhs5, %rhs5 : f32
%zero_relu5 = arith.constant 0.0 : f32
%is_negative5 = arith.cmpf olt, %biased5, %zero_relu5 : f32
%relu5 = arith.select %is_negative5, %zero_relu5, %biased5 : f32
memref.store %relu5, %out[%i5_0, %i5_1] : memref<2x2xf32>
```

차이는 명확하다.

- `%temp4 = memref.alloc()` 제거
- `add` 결과를 `%temp4`에 저장하는 `memref.store` 제거
- `relu`가 `%temp4`를 다시 읽는 `memref.load` 제거
- 대신 같은 loop 안에서 `addf`와 `select`를 바로 이어서 수행

## 공유 중간값에서는 fusion 생략

fusion을 하면 안 되는 대표 예제는 다음과 같다.

```python
def model(x, w, b):
    linear = x @ w + b
    return linear.relu() + linear
```

여기서 `linear`는 두 번 쓰인다.

- `linear.relu()`의 입력
- 마지막 `+ linear`의 오른쪽 입력

따라서 `linear`를 만드는 `add` 결과 temp buffer를 제거하면, 마지막 add가 읽을 값이
없어진다. 이 경우 `optimize=True`여도 fusion을 생략해야 한다.

테스트에서는 이 조건을 MLIR 구조와 native 수치 결과로 함께 확인한다.

```python
def test_emit_mlir_skips_add_relu_fusion_when_add_has_multiple_consumers() -> None:
    def model(x, w, b):
        linear = x @ w + b
        return linear.relu() + linear

    graph, output = trace(model, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    mlir_text = emit_mlir(graph, output, function_name="shared_add_not_fused", optimize=True)

    assert "%temp4 = memref.alloc() : memref<2x2xf32>" in mlir_text
    assert "memref.store %biased4, %temp4[%i4_0, %i4_1] : memref<2x2xf32>" in mlir_text
    assert "%value5 = memref.load %temp4[%i5_0, %i5_1] : memref<2x2xf32>" in mlir_text
    assert "%rhs6 = memref.load %temp4[%i6_0, %i6_1] : memref<2x2xf32>" in mlir_text
```

이 테스트의 의미는 "최적화를 켰는데도 일부러 최적화하지 않는다"이다. AI 컴파일러에서
최적화는 많이 하는 것보다 **의미를 바꾸지 않는 조건에서만 하는 것**이 더 중요하다.

## 산출물 비교

M5 비교 예제는 다음 명령으로 실행한다.

```bash
uv run python examples/pipeline/mlp3_fusion_compare.py
```

저장되는 파일은 다음과 같다.

- `docs/fusion-baselines/mlp3_buffer_pipeline.mlir`
- `docs/fusion-baselines/mlp3_add_relu_fused.mlir`

현재 3층 MLP 기준 비교 결과는 다음과 같다.

- baseline temp buffer 수: 7개
- fused temp buffer 수: 5개
- 제거된 add temp buffer: `%temp8`, `%temp11`

이 비교는 benchmark가 아니다. M5에서는 실행시간보다, 직접 만든 fusion이 MLIR에서
어떤 `memref.alloc`, `memref.store`, `memref.load`를 없앴는지 보여주는 것이 핵심이다.
실행시간 비교는 M6의 영역이다.

## M5 완료 조건별 증거

- 사용 관계 분석
  - `tiny_tensor_compiler.analysis.consumer_counts`
  - `tests/test_analysis.py`
  - `examples/analysis/mlp3_use_def.py`
- bias+ReLU fusion
  - `emit_mlir(..., optimize=True)`
  - `_fused_add_relu_inputs`
  - `_emit_pipeline_fused_add_relu`
- 중간 버퍼 제거
  - `tests/test_emitter.py::test_emit_mlir_can_fuse_single_consumer_add_into_relu`
  - `tests/test_native.py::test_optimized_three_layer_mlp_fuses_add_relu_and_matches_interpreter`
- 공유 중간값에서 안전한 생략
  - `tests/test_emitter.py::test_emit_mlir_skips_add_relu_fusion_when_add_has_multiple_consumers`
  - `tests/test_native.py::test_optimized_shared_add_relu_graph_keeps_shared_value_and_matches_interpreter`
- 최적화 전후 산출물 비교
  - `examples/pipeline/mlp3_fusion_compare.py`
  - `docs/fusion-baselines/README.md`

## 현재 의도적으로 제외한 범위

- `matmul -> add -> relu` 전체를 하나의 reduction loop로 합치는 것
- 여러 소비자를 가진 `add` node fusion. 이 경우는 안전하지 않아 생략하는 것이 맞음
- 일반적인 graph rewrite pass 구조
- alias analysis, liveness interval, register allocation 같은 더 깊은 compiler 주제

이건 지금 큰 그림에서 중요도가 낮으니 깊게 파고들지 말자. 현재 위치는 **작은 Graph IR을 MLIR buffer pipeline으로 낮춘 뒤, 가장 쉬운 단일 소비자 fusion을 도입하는 단계**다. 먼저 end-to-end 정확성과 관찰 가능한 MLIR 차이를 확보하는 것이 더 중요하다.

## M6에서 볼 것

- 자체 compiler `optimize=False`와 `optimize=True`의 정확성 및 실행시간 비교
- PyTorch eager, Torch Inductor, JAX/XLA 비교 대상 연결
- 최초 실행 시간과 반복 실행 시간 분리 기록
- 성능 차이의 원인을 단정하지 않고 관찰된 산출물과 조건을 함께 저장
