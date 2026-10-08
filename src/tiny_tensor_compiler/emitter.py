"""NodeGraph를 MLIR 텍스트로 낮추는 가장 작은 emitter.

큰 그림에서 이 파일은 다음 단계에 해당한다.

Tensor API -> Node graph -> shape/type inference -> MLIR text -> LLVM/native

지금은 원소별 f32 그래프와 matmul 단독 그래프만 지원한다. 중간 버퍼를 만들지
않고 출력의 각 원소를 계산하는 반복문 안에서 graph 노드를 SSA 값으로 바로 계산한다.

엔트리 포인트는 `emit_mlir(graph, output)`이다. 사용 흐름은 다음과 같다.

1. `trace(...)`가 만든 `NodeGraph`와 최종 `output Tensor`를 받는다.
2. 지원 범위인지 먼저 확인한다. 지금은 output과 같은 shape의 f32 입력만 받는다.
3. MLIR 함수 시그니처를 만든다. 입력 텐서는 memref 인자, 결과는 `%out` memref다.
4. output shape 전체를 도는 `scf.for` 반복문을 만든다.
5. 반복문 안에서 graph node를 순서대로 MLIR 연산으로 바꾼다.
6. 최종 output node의 SSA 값을 `%out[...]`에 저장한다.
"""

from __future__ import annotations

from numbers import Real

from tiny_tensor_compiler.analysis import consumer_counts
from tiny_tensor_compiler.graph import Node, NodeGraph, Shape, Tensor


def emit_mlir(graph: NodeGraph, output: Tensor, function_name: str = "main", optimize: bool = False) -> str:
    """지원되는 Graph IR을 verifier가 읽을 수 있는 MLIR 텍스트로 만든다.

    ponytail: 지금은 f32 원소별 그래프와 matmul 단독 그래프만 지원한다. matmul 뒤의
    add/relu는 중간 버퍼 설계가 필요해질 때 추가한다.
    """

    # 1단계: 이 emitter가 실제로 정확하게 낮출 수 있는 범위인지 먼저 확인한다.
    # graph capture 단계는 bias broadcasting도 허용하지만, 이 파일은 아직 같은
    # index를 모든 input에 그대로 쓰는 원소별 lowering만 구현한다.
    if output.graph is not graph:
        raise ValueError("Output tensor must belong to the graph being emitted.")
    if output.dtype != "f32":
        raise NotImplementedError("MLIR emitter currently supports f32 outputs only.")
    if output.shape == ():
        raise NotImplementedError("MLIR emitter currently supports tensor outputs only.")

    matmul_bias_add = _find_matmul_bias_add(output.node)
    if matmul_bias_add is not None:
        matmul_node, bias_node = matmul_bias_add
        lhs, rhs = matmul_node.inputs
        if lhs.op == "input" and rhs.op == "input":
            return _emit_matmul_bias_add_mlir(graph, output, matmul_node, bias_node, function_name)
        return _emit_buffer_pipeline_mlir(graph, output, function_name, optimize=optimize)

    if output.node.op == "matmul":
        lhs, rhs = output.node.inputs
        if lhs.op == "input" and rhs.op == "input":
            return _emit_matmul_mlir(graph, output, function_name)
        return _emit_buffer_pipeline_mlir(graph, output, function_name, optimize=optimize)

    if any(node.op == "matmul" for node in graph.nodes):
        return _emit_buffer_pipeline_mlir(graph, output, function_name, optimize=optimize)

    _require_elementwise_shapes(graph, output.shape)

    # 2단계: MLIR 함수의 바깥 모양을 준비한다.
    #
    # 예: x: (3,)인 그래프를 `function_name="relu_add"`로 낮추면 시그니처는
    #   func.func @relu_add(%x: memref<3xf32>, %out: memref<3xf32>)
    # 가 된다. return 값 대신 out buffer를 인자로 받는 방식은 나중에 ctypes로
    # bare pointer를 넘기기 쉽다.
    inputs = [node for node in graph.nodes if node.op == "input"]
    signature = ", ".join([*_format_input_args(inputs), f"%out: {_memref_type(output.shape)}"])
    index_constants = _index_constants(output.shape)
    loop_vars = tuple(f"%i{axis}" for axis in range(len(output.shape)))

    # 3단계: output tensor의 모든 원소를 순회하는 loop 껍데기를 만든다.
    # shape=(2, 3)이면 i0, i1 두 개의 중첩 scf.for가 생긴다.
    lines = [
        "module {",
        f"  func.func @{function_name}({signature}) " + "{",
        *index_constants,
    ]
    _emit_loops(lines, output.shape, loop_vars)

    # 4단계: loop body 안에서 graph node를 순서대로 MLIR SSA 값으로 바꾼다.
    #
    # `values`는 "Node id -> 그 node를 계산한 MLIR SSA 이름" 표다.
    # 예를 들어 `%2 = add %0, %1` graph node를 낮추면, values[2]에 `%v2` 같은
    # MLIR 이름을 저장한다. 다음 relu node는 이 이름을 꺼내서 입력으로 쓴다.
    # 각 output 원소마다 graph를 순서대로 평가한다. Python interpreter와 같은
    # topological 순서를 쓰기 때문에 별도 scheduling 단계가 필요 없다.
    indent = "    " + "  " * len(output.shape)
    values: dict[int, str] = {}
    counter = 0
    for node in graph.nodes:
        value, counter = _emit_node(lines, indent, node, loop_vars, values, counter)
        values[node.id] = value

    # 5단계: 사용자가 요청한 최종 output node의 값을 output buffer에 쓴다.
    # 이 한 줄 때문에 Python 쪽에서는 나중에 `%out`에 대응하는 ctypes 배열을
    # 넘기고, native 함수가 그 배열을 채우는 형태가 된다.
    lines.append(
        f"{indent}memref.store {values[output.node.id]}, %out[{', '.join(loop_vars)}] : {_memref_type(output.shape)}"
    )
    _close_loops(lines, output.shape)
    lines.extend(["    return", "  }", "}"])
    return "\n".join(lines) + "\n"


def _format_input_args(inputs: list[Node]) -> list[str]:
    return [f"%{node.attrs['name']}: {_memref_type(node.shape)}" for node in inputs]


def _emit_matmul_mlir(graph: NodeGraph, output: Tensor, function_name: str) -> str:
    """2D matmul 하나를 m/n/k 3중 loop MLIR로 낮춘다."""

    lhs, rhs = output.node.inputs
    if lhs.op != "input" or rhs.op != "input":
        raise NotImplementedError("MLIR matmul lowering currently supports input @ input only.")
    if len(lhs.shape) != 2 or len(rhs.shape) != 2 or len(output.shape) != 2:
        raise NotImplementedError("MLIR matmul lowering currently supports 2D matmul only.")

    m, k = lhs.shape
    rhs_k, n = rhs.shape
    if rhs_k != k or output.shape != (m, n):
        raise ValueError("MatMul node metadata is inconsistent with its inputs.")

    inputs = [node for node in graph.nodes if node.op == "input"]
    signature = ", ".join([*_format_input_args(inputs), f"%out: {_memref_type(output.shape)}"])
    constants = _index_constants((*output.shape, k))
    lhs_name = lhs.attrs["name"]
    rhs_name = rhs.attrs["name"]
    lhs_type = _memref_type(lhs.shape)
    rhs_type = _memref_type(rhs.shape)
    out_type = _memref_type(output.shape)

    # MatMul은 output 원소 하나를 만들기 위해 K개의 product를 더하는 reduction이다.
    # scf.for의 iter_args는 "loop가 돌 때마다 acc 값을 다음 반복으로 넘긴다"는 뜻이다.
    lines = [
        "module {",
        f"  func.func @{function_name}({signature}) " + "{",
        *constants,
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
        f"        memref.store %sum, %out[%m, %n] : {out_type}",
        "      }",
        "    }",
        "    return",
        "  }",
        "}",
    ]
    return "\n".join(lines) + "\n"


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


def _emit_buffer_pipeline_mlir(
    graph: NodeGraph,
    output: Tensor,
    function_name: str,
    *,
    optimize: bool = False,
) -> str:
    """`matmul/add/relu` DAG를 노드별 중간 버퍼 pipeline으로 낮춘다.

    이 함수는 fusion 전 baseline이다. 각 tensor node를 계산할 때 결과를 바로
    다음 SSA 값으로 넘기지 않고, output이 아닌 노드는 `%temp{id}` memref에 저장한다.
    그래서 나중에 fusion을 구현하면 어떤 temp와 loop가 사라졌는지 비교하기 쉽다.
    """

    inputs = [node for node in graph.nodes if node.op == "input"]
    signature = ", ".join([*_format_input_args(inputs), f"%out: {_memref_type(output.shape)}"])
    constants = _index_constants(_all_static_dims(graph, output.shape))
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
            _emit_pipeline_matmul(lines, node, output.node)
        elif node.op == "add":
            _emit_pipeline_add(lines, node, output.node)
        elif node.op == "relu":
            value_node = node.inputs[0]
            if value_node.id in fused_adds:
                _emit_pipeline_fused_add_relu(lines, value_node, node, output.node)
            else:
                _emit_pipeline_relu(lines, node, output.node)
        else:
            raise NotImplementedError(f"MLIR buffer pipeline does not support op: {node.op}")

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


def _emit_pipeline_matmul(lines: list[str], node: Node, output_node: Node) -> None:
    lhs, rhs = node.inputs
    if len(lhs.shape) != 2 or len(rhs.shape) != 2 or len(node.shape) != 2:
        raise NotImplementedError("MLIR buffer pipeline currently supports 2D matmul only.")

    m, k = lhs.shape
    rhs_k, n = rhs.shape
    if rhs_k != k or node.shape != (m, n):
        raise ValueError("MatMul node metadata is inconsistent with its inputs.")

    target = _node_storage(node, output_node)
    m_var = f"%m{node.id}"
    n_var = f"%n{node.id}"
    k_var = f"%k{node.id}"
    lhs_ref = _node_storage(lhs, output_node)
    rhs_ref = _node_storage(rhs, output_node)

    lines.extend(
        [
            "    %zero_"
            + str(node.id)
            + " = arith.constant 0.0 : f32",
            f"    scf.for {m_var} = %c0 to %c{m} step %c1 " + "{",
            f"      scf.for {n_var} = %c0 to %c{n} step %c1 " + "{",
            f"        %sum{node.id} = scf.for {k_var} = %c0 to %c{k} step %c1 "
            + f"iter_args(%acc{node.id} = %zero_{node.id}) -> (f32) "
            + "{",
            f"          %lhs{node.id} = memref.load {lhs_ref}[{m_var}, {k_var}] : {_memref_type(lhs.shape)}",
            f"          %rhs{node.id} = memref.load {rhs_ref}[{k_var}, {n_var}] : {_memref_type(rhs.shape)}",
            f"          %product{node.id} = arith.mulf %lhs{node.id}, %rhs{node.id} : f32",
            f"          %next{node.id} = arith.addf %acc{node.id}, %product{node.id} : f32",
            f"          scf.yield %next{node.id} : f32",
            "        }",
            f"        memref.store %sum{node.id}, {target}[{m_var}, {n_var}] : {_memref_type(node.shape)}",
            "      }",
            "    }",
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
        if (
            matmul_node.op == "matmul"
            and bias_node.op == "input"
            and len(matmul_node.shape) == 2
            and bias_node.shape == (matmul_node.shape[1],)
        ):
            return matmul_node, bias_node
    return None


def _require_elementwise_shapes(graph: NodeGraph, output_shape: Shape) -> None:
    # 첫 emitter는 output loop index를 모든 텐서 input에 그대로 쓴다. 따라서
    # input shape가 output shape와 다르면 bias broadcasting용 인덱싱 규칙이
    # 필요하다. 지금은 잘못된 MLIR을 만들지 않고 여기서 멈춘다.
    for node in graph.nodes:
        if node.op == "input" and node.shape != output_shape:
            raise NotImplementedError(
                "MLIR emitter currently supports input tensors with the same shape as the output only."
            )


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


def _emit_loops(lines: list[str], shape: Shape, loop_vars: tuple[str, ...]) -> None:
    for depth, (dim, loop_var) in enumerate(zip(shape, loop_vars, strict=True)):
        indent = "    " + "  " * depth
        lines.append(f"{indent}scf.for {loop_var} = %c0 to %c{dim} step %c1 " + "{")


def _close_loops(lines: list[str], shape: Shape) -> None:
    for depth in reversed(range(len(shape))):
        indent = "    " + "  " * depth
        lines.append(f"{indent}}}")


def _emit_node(
    lines: list[str],
    indent: str,
    node: Node,
    loop_vars: tuple[str, ...],
    values: dict[int, str],
    counter: int,
) -> tuple[str, int]:
    """Node 하나를 loop body 안의 MLIR SSA 계산으로 바꾼다.

    이 함수가 실제 lowering의 핵심이다. Graph IR의 `input`, `constant`, `add`,
    `relu`가 각각 어떤 MLIR 한두 줄이 되는지 여기서 결정한다.
    """

    if node.op == "input":
        result = f"%v{counter}"
        # input node는 외부 memref에서 현재 loop index의 원소를 읽는다.
        # 예: graph의 x 노드 -> `%v0 = memref.load %x[%i0] : memref<3xf32>`
        lines.append(
            f"{indent}{result} = memref.load %{node.attrs['name']}[{', '.join(loop_vars)}] : {_memref_type(node.shape)}"
        )

        return result, counter + 1

    if node.op == "constant":
        # scalar constant는 매 output 원소마다 같은 f32 SSA 값으로 만든다.
        # 지금 `x + 1`에서 1은 tensor buffer가 아니라 `arith.constant 1.0`이다.
        return _emit_constant(lines, indent, node.attrs["value"], counter)

    if node.op == "add":
        lhs, rhs = (values[input_node.id] for input_node in node.inputs)
        result = f"%v{counter}"
        # add node는 앞에서 계산해 둔 두 SSA 값을 더한다.
        # dtype을 f32로 제한했기 때문에 여기서는 `arith.addf`만 쓴다.
        lines.append(f"{indent}{result} = arith.addf {lhs}, {rhs} : f32")

        return result, counter + 1

    if node.op == "relu":
        value = values[node.inputs[0].id]
        zero, counter = _emit_constant(lines, indent, 0.0, counter)
        predicate = f"%v{counter}"
        result = f"%v{counter + 1}"
        # ReLU는 max(x, 0)이다. arith.maximumf 대신 cmp+select를 쓰면 의미가
        # 눈에 잘 보이고, 뒤에서 LLVM으로 낮추는 기본 pass도 안정적으로 처리한다.
        lines.append(f"{indent}{predicate} = arith.cmpf olt, {value}, {zero} : f32")
        lines.append(f"{indent}{result} = arith.select {predicate}, {zero}, {value} : f32")
        return result, counter + 2

    raise NotImplementedError(f"MLIR emitter does not support op: {node.op}")


def _emit_constant(lines: list[str], indent: str, value: Real, counter: int) -> tuple[str, int]:
    result = f"%v{counter}"
    literal = f"{float(value):.1f}"
    lines.append(f"{indent}{result} = arith.constant {literal} : f32")
    return result, counter + 1
