"""NodeGraph의 연산 노드를 조합해 MLIR 텍스트로 낮추는 emitter.

큰 그림에서 이 파일은 다음 단계에 해당한다.

Tensor API -> Node graph -> shape/type inference -> MLIR text -> LLVM/native

지금은 f32 add/relu/matmul 그래프를 지원한다. 그래프의 각 연산 결과는 필요할 때
중간 memref에 저장하고, 블록 MatMul은 M/N/K 세 축을 타일링해 부분 합을 저장한다.

엔트리 포인트는 `emit_mlir(graph, output)`이다. 사용 흐름은 다음과 같다.

1. `trace(...)`가 만든 `NodeGraph`와 최종 `output Tensor`를 받는다.
2. 지원 범위인지 먼저 확인한다. 지금은 f32 출력과 제한된 1D bias broadcast를 받는다.
3. MLIR 함수 시그니처를 만든다. 입력 텐서는 memref 인자, 결과는 `%out` memref다.
4. 중간 결과용 memref를 할당한다.
5. graph node를 순서대로 MLIR 연산과 반복문으로 낮춘다.
6. 최종 노드 결과를 `%out[...]`에 저장하고 중간 memref를 해제한다.
"""

from __future__ import annotations

from tiny_tensor_compiler.analysis import consumer_counts
from tiny_tensor_compiler.graph import Node, NodeGraph, Shape, Tensor


def emit_mlir(
    graph: NodeGraph,
    output: Tensor,
    function_name: str = "main",
    optimize: bool = False,
    tile_shape: tuple[int, int] | None = None,
    tile_k: int | None = None,
) -> str:
    """지원되는 Graph IR을 verifier가 읽을 수 있는 MLIR 텍스트로 만든다.

    각 그래프 노드의 lowering을 하나의 함수 안에서 순서대로 조합한다.
    """

    # 1단계: 공통 Graph IR 경계에서 dtype과 타일 크기를 검사한다.
    if output.graph is not graph:
        raise ValueError("Output tensor must belong to the graph being emitted.")
    if output.dtype != "f32":
        raise NotImplementedError("MLIR emitter currently supports f32 outputs only.")
    if output.shape == ():
        raise NotImplementedError("MLIR emitter currently supports tensor outputs only.")
    if tile_shape is not None and (
        len(tile_shape) != 2 or any(type(size) is not int or size <= 0 for size in tile_shape)
    ):
        raise ValueError("tile_shape must contain two positive integers")
    if tile_shape is not None and not any(node.op == "matmul" for node in graph.nodes):
        raise NotImplementedError("Tiling requires a MatMul node.")
    if tile_k is not None and (type(tile_k) is not int or tile_k <= 0):
        raise ValueError("tile_k must be a positive integer")
    if tile_shape is None and tile_k is not None:
        raise ValueError("tile_k requires tile_shape")
    # (2, 2)라는 블록 크기는 M/N/K 모두 2로 해석한다. 직사각형이면 K는 N 크기를 기본값으로 쓴다.
    effective_tile_k = tile_k if tile_k is not None else (tile_shape[1] if tile_shape else None)

    # 모든 그래프는 같은 함수 껍데기에서 노드를 순서대로 낮춘다.
    # 블록 누적은 MatMul 노드의 루프만 바꾸므로 buffer·bias·ReLU와 조합할 수 있다.
    return _emit_graph_mlir(
        graph, output, function_name, optimize=optimize, tile_shape=tile_shape, tile_k=effective_tile_k
    )


def _format_input_args(inputs: list[Node]) -> list[str]:
    return [f"%{node.attrs['name']}: {_memref_type(node.shape)}" for node in inputs]


def _emit_graph_mlir(
    graph: NodeGraph,
    output: Tensor,
    function_name: str,
    *,
    optimize: bool = False,
    tile_shape: tuple[int, int] | None = None,
    tile_k: int | None = None,
) -> str:
    """`matmul/add/relu` DAG를 노드별 연산과 중간 버퍼의 조합으로 낮춘다.

    기본 경로는 각 tensor node의 결과를 `%temp{id}` memref에 저장한다.
    optimize가 켜지고 add의 소비자가 ReLU 하나뿐이면 그 버퍼를 생략한다.
    """

    inputs = [node for node in graph.nodes if node.op == "input"]
    signature = ", ".join([*_format_input_args(inputs), f"%out: {_memref_type(output.shape)}"])
    tile_dims = (*tile_shape, tile_k) if tile_shape is not None else ()
    constants = _index_constants((*_all_static_dims(graph, output.shape), *tile_dims))
    fused_adds = _fused_add_relu_inputs(graph) if optimize else set()
    buffers = _buffer_nodes(graph, output.node, fused_adds)

    lines = [
        "module {",
        f"  func.func @{function_name}({signature}) " + "{",
        *constants,
    ]
    for node in buffers:
        lines.append(f"    {_node_buffer(node)} = memref.alloc() : {_memref_type(node.shape)}")

    for node in graph.nodes:
        if node.op in {"input", "constant"} or node.id in fused_adds:
            continue
        if node.op == "matmul":
            _emit_pipeline_matmul(lines, node, output.node, tile_shape=tile_shape, tile_k=tile_k)
        elif node.op == "add":
            _emit_pipeline_add(lines, node, output.node)
        elif node.op == "relu":
            value_node = node.inputs[0]
            if value_node.id in fused_adds:
                _emit_pipeline_fused_add_relu(lines, value_node, node, output.node)
            else:
                _emit_pipeline_relu(lines, node, output.node)
        else:
            raise NotImplementedError(f"MLIR emitter does not support op: {node.op}")

    if output.node.op == "input":
        # 연산이 없는 그래프에서도 호출자가 넘긴 out buffer를 채운다.
        loop_vars = _pipeline_loop_vars(output.node)
        _emit_pipeline_loops(lines, output.shape, loop_vars)
        indent = "    " + "  " * len(output.shape)
        indices = ", ".join(loop_vars)
        lines.append(f"{indent}%copy{output.node.id} = memref.load %{output.node.attrs['name']}[{indices}] : {_memref_type(output.shape)}")
        lines.append(f"{indent}memref.store %copy{output.node.id}, %out[{indices}] : {_memref_type(output.shape)}")
        _close_loops(lines, output.shape)

    for node in reversed(buffers):
        lines.append(f"    memref.dealloc {_node_buffer(node)} : {_memref_type(node.shape)}")
    lines.extend(["    return", "  }", "}"])
    return "\n".join(lines) + "\n"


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


def _fused_add_relu_inputs(graph: NodeGraph) -> set[int]:
    """단일 소비자 `add -> relu` 패턴의 add node id를 찾는다.

    ELI5로 말하면, add 결과를 relu 하나만 가져다 쓰면 중간 종이에 적지 않고
    add 계산 직후 relu까지 바로 적용할 수 있다. 여러 곳에서 쓰이면 보수적으로
    fusion하지 않는다.
    """

    use_counts = consumer_counts(graph)
    fused: set[int] = set()
    for node in graph.nodes:
        if node.op != "relu":
            continue
        (value_node,) = node.inputs
        if value_node.op == "add" and use_counts[value_node.id] == 1 and value_node.shape == node.shape:
            fused.add(value_node.id)
    return fused


def _all_static_dims(graph: NodeGraph, output_shape: Shape) -> tuple[int, ...]:
    """scf.for에 필요한 index 상수를 한 번에 모은다."""

    dims: list[int] = []
    for node in graph.nodes:
        dims.extend(node.shape)
    dims.extend(output_shape)
    return tuple(dims)


def _emit_pipeline_matmul(
    lines: list[str],
    node: Node,
    output_node: Node,
    *,
    tile_shape: tuple[int, int] | None = None,
    tile_k: int | None = None,
) -> None:
    lhs, rhs = node.inputs
    if len(lhs.shape) != 2 or len(rhs.shape) != 2 or len(node.shape) != 2:
        raise NotImplementedError("MLIR buffer pipeline currently supports 2D matmul only.")

    m, k = lhs.shape
    rhs_k, n = rhs.shape
    if rhs_k != k or node.shape != (m, n):
        raise ValueError("MatMul node metadata is inconsistent with its inputs.")

    target = _node_storage(node, output_node)
    lhs_ref = _node_storage(lhs, output_node)
    rhs_ref = _node_storage(rhs, output_node)
    m_var, n_var = f"%m{node.id}", f"%n{node.id}"
    lines.append(f"    %zero_{node.id} = arith.constant 0.0 : f32")

    if tile_shape is None:
        lines.extend(
            [
                f"    scf.for {m_var} = %c0 to %c{m} step %c1 " + "{",
                f"      scf.for {n_var} = %c0 to %c{n} step %c1 " + "{",
            ]
        )
        _emit_matmul_reduction(
            lines, node, target, lhs_ref, rhs_ref, m_var, n_var, "%c0", f"%c{k}", f"%zero_{node.id}", "        "
        )
        lines.extend(["      }", "    }"])
        return

    tile_m, tile_n = tile_shape
    assert tile_k is not None  # 공개 진입점에서 tile_shape와 함께 결정된다.
    m0, n0, k0 = f"%m0_{node.id}", f"%n0_{node.id}", f"%k0_{node.id}"
    m_end, n_end, k_end = f"%m_end{node.id}", f"%n_end{node.id}", f"%k_end{node.id}"
    mi, ni = f"%mi{node.id}", f"%ni{node.id}"

    # 한 출력 블록을 0으로 시작한 뒤 K 블록마다 부분 합을 같은 target에 저장한다.
    # target은 최종 MatMul이면 %out, 뒤에 bias/ReLU가 있으면 %temp{id}이다.
    lines.extend(
        [
            f"    scf.for {m0} = %c0 to %c{m} step %c{tile_m} " + "{",
            f"      %m_tile_end{node.id} = arith.addi {m0}, %c{tile_m} : index",
            f"      {m_end} = arith.minsi %m_tile_end{node.id}, %c{m} : index",
            f"      scf.for {n0} = %c0 to %c{n} step %c{tile_n} " + "{",
            f"        %n_tile_end{node.id} = arith.addi {n0}, %c{tile_n} : index",
            f"        {n_end} = arith.minsi %n_tile_end{node.id}, %c{n} : index",
            f"        scf.for {mi} = {m0} to {m_end} step %c1 " + "{",
            f"          scf.for {ni} = {n0} to {n_end} step %c1 " + "{",
            f"            memref.store %zero_{node.id}, {target}[{mi}, {ni}] : {_memref_type(node.shape)}",
            "          }",
            "        }",
            f"        scf.for {k0} = %c0 to %c{k} step %c{tile_k} " + "{",
            f"          %k_tile_end{node.id} = arith.addi {k0}, %c{tile_k} : index",
            f"          {k_end} = arith.minsi %k_tile_end{node.id}, %c{k} : index",
            f"          scf.for {m_var} = {m0} to {m_end} step %c1 " + "{",
            f"            scf.for {n_var} = {n0} to {n_end} step %c1 " + "{",
            f"              %previous{node.id} = memref.load {target}[{m_var}, {n_var}] : {_memref_type(node.shape)}",
        ]
    )
    _emit_matmul_reduction(
        lines, node, target, lhs_ref, rhs_ref, m_var, n_var, k0, k_end, f"%previous{node.id}", "              "
    )
    lines.extend(["            }", "          }", "        }", "      }", "    }"])


def _emit_matmul_reduction(
    lines: list[str],
    node: Node,
    target: str,
    lhs_ref: str,
    rhs_ref: str,
    m_var: str,
    n_var: str,
    k_start: str,
    k_end: str,
    initial: str,
    indent: str,
) -> None:
    """단순·블록 경로가 같은 f32 곱셈/누적/저장 연산을 사용한다."""
    lhs, rhs = node.inputs
    k_var = f"%k{node.id}"
    body_indent = indent + "  "
    lines.extend(
        [
            f"{indent}%sum{node.id} = scf.for {k_var} = {k_start} to {k_end} step %c1 "
            + f"iter_args(%acc{node.id} = {initial}) -> (f32) " + "{",
            f"{body_indent}%lhs{node.id} = memref.load {lhs_ref}[{m_var}, {k_var}] : {_memref_type(lhs.shape)}",
            f"{body_indent}%rhs{node.id} = memref.load {rhs_ref}[{k_var}, {n_var}] : {_memref_type(rhs.shape)}",
            f"{body_indent}%product{node.id} = arith.mulf %lhs{node.id}, %rhs{node.id} : f32",
            f"{body_indent}%next{node.id} = arith.addf %acc{node.id}, %product{node.id} : f32",
            f"{body_indent}scf.yield %next{node.id} : f32",
            f"{indent}" + "}",
            f"{indent}memref.store %sum{node.id}, {target}[{m_var}, {n_var}] : {_memref_type(node.shape)}",
        ]
    )


def _emit_pipeline_add(lines: list[str], node: Node, output_node: Node) -> None:
    lhs, rhs = node.inputs
    loop_vars = _pipeline_loop_vars(node)
    indent = "    " + "  " * len(node.shape)

    _emit_pipeline_loops(lines, node.shape, loop_vars)
    lhs_value = _emit_pipeline_scalar_load(lines, indent, lhs, output_node, node.shape, loop_vars, f"lhs{node.id}")
    rhs_value = _emit_pipeline_scalar_load(lines, indent, rhs, output_node, node.shape, loop_vars, f"rhs{node.id}")
    result = f"%biased{node.id}"
    lines.append(f"{indent}{result} = arith.addf {lhs_value}, {rhs_value} : f32")
    lines.append(
        f"{indent}memref.store {result}, {_node_storage(node, output_node)}[{', '.join(loop_vars)}] : "
        f"{_memref_type(node.shape)}"
    )
    _close_loops(lines, node.shape)


def _emit_pipeline_relu(lines: list[str], node: Node, output_node: Node) -> None:
    (value_node,) = node.inputs
    loop_vars = _pipeline_loop_vars(node)
    indent = "    " + "  " * len(node.shape)

    _emit_pipeline_loops(lines, node.shape, loop_vars)
    value = _emit_pipeline_scalar_load(
        lines,
        indent,
        value_node,
        output_node,
        node.shape,
        loop_vars,
        f"value{node.id}",
    )
    lines.append(f"{indent}%zero_relu{node.id} = arith.constant 0.0 : f32")
    lines.append(f"{indent}%is_negative{node.id} = arith.cmpf olt, {value}, %zero_relu{node.id} : f32")
    result = f"%relu{node.id}"
    lines.append(f"{indent}{result} = arith.select %is_negative{node.id}, %zero_relu{node.id}, {value} : f32")
    lines.append(
        f"{indent}memref.store {result}, {_node_storage(node, output_node)}[{', '.join(loop_vars)}] : "
        f"{_memref_type(node.shape)}"
    )
    _close_loops(lines, node.shape)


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


def _emit_pipeline_loops(lines: list[str], shape: Shape, loop_vars: tuple[str, ...]) -> None:
    for depth, (dim, loop_var) in enumerate(zip(shape, loop_vars, strict=True)):
        indent = "    " + "  " * depth
        lines.append(f"{indent}scf.for {loop_var} = %c0 to %c{dim} step %c1 " + "{")


def _emit_pipeline_scalar_load(
    lines: list[str],
    indent: str,
    node: Node,
    output_node: Node,
    output_shape: Shape,
    loop_vars: tuple[str, ...],
    name: str,
) -> str:
    if node.op == "constant":
        result = f"%{name}"
        literal = f"{float(node.attrs['value']):.1f}"
        lines.append(f"{indent}{result} = arith.constant {literal} : f32")
        return result

    result = f"%{name}"
    indices = _pipeline_indices(node.shape, output_shape, loop_vars)
    lines.append(
        f"{indent}{result} = memref.load {_node_storage(node, output_node)}[{', '.join(indices)}] : "
        f"{_memref_type(node.shape)}"
    )
    return result


def _pipeline_indices(node_shape: Shape, output_shape: Shape, loop_vars: tuple[str, ...]) -> tuple[str, ...]:
    if node_shape == output_shape:
        return loop_vars
    if len(output_shape) == 2 and len(node_shape) == 1 and node_shape[0] == output_shape[1]:
        return (loop_vars[1],)
    raise NotImplementedError("MLIR buffer pipeline currently supports same-shape tensors and 1D bias only.")


def _pipeline_loop_vars(node: Node) -> tuple[str, ...]:
    return tuple(f"%i{node.id}_{axis}" for axis in range(len(node.shape)))


def _node_storage(node: Node, output_node: Node) -> str:
    if node.op == "input":
        return f"%{node.attrs['name']}"
    if node is output_node:
        return "%out"
    return _node_buffer(node)


def _node_buffer(node: Node) -> str:
    return f"%temp{node.id}"


def _memref_type(shape: Shape) -> str:
    dims = "x".join(str(dim) for dim in shape)
    return f"memref<{dims}xf32>"


def _index_constants(shape: Shape) -> list[str]:
    # scf.for에 필요한 index 상수만 한 번 만든다. 같은 extent는 재사용한다.
    constants = ["    %c0 = arith.constant 0 : index", "    %c1 = arith.constant 1 : index"]
    for dim in dict.fromkeys(shape):
        if dim not in (0, 1):
            constants.append(f"    %c{dim} = arith.constant {dim} : index")
    return constants


def _close_loops(lines: list[str], shape: Shape) -> None:
    for depth in reversed(range(len(shape))):
        indent = "    " + "  " * depth
        lines.append(f"{indent}}}")
