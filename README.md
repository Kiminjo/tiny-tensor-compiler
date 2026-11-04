# tiny-tensor-compiler

A tiny tensor compiler project for learning the path from a Python tensor graph to
MLIR, LLVM IR, and native execution.

## Day 0 Decisions

- Python is pinned to `3.12.4` via `.python-version`.
- The local environment is managed by `uv`; dependencies are installed into the
  repository-local `.venv`.
- MLIR/LLVM integration uses the CLI tools (`mlir-opt`, `mlir-translate`, later
  `llc`/`clang`) through Python `subprocess` calls.
- Native execution uses `llc` to compile LLVM IR into an object file, then
  `clang` to link that object into a shared library loaded from Python with
  `ctypes`.
- Python MLIR bindings are intentionally not used for the first implementation.

## Setup

```bash
uv sync
```

Then activate the local environment if needed:

```bash
source .venv/bin/activate
```

## Toolchain Check

The MLIR/LLVM CLI tools must be available on `PATH`:

```bash
mlir-opt --version
mlir-translate --version
```

On macOS, one practical route is installing LLVM with Homebrew:

```bash
brew install llvm
echo 'export PATH="$(brew --prefix llvm)/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc
```

For this machine, Homebrew installs the relevant tools under:

```bash
/opt/homebrew/opt/llvm/bin/mlir-opt
/opt/homebrew/opt/llvm/bin/mlir-translate
/opt/homebrew/opt/llvm/bin/llc
```

Do not hardcode those paths in the Python package. The compiler code resolves
the tools from `PATH`, while setup docs explain how each machine should expose
its local LLVM/MLIR installation.

On a separate Linux or GPU workstation, install an LLVM/MLIR package that
includes `mlir-opt`, `mlir-translate`, `llc`, and `clang`, then add that
installation's `bin` directory to `PATH`. GPU support is a later project phase;
the current CPU pipeline only needs the LLVM/MLIR command-line tools.

## Native Execution Plan

The first native execution path intentionally avoids `lli` and `llvmlite`.
Instead, it mirrors a production-style compiler flow:

```text
LLVM IR text
  -> llc -filetype=obj
  -> object file
  -> clang -shared
  -> shared library
  -> Python ctypes call
```

On Linux the shared library usually ends in `.so`; on macOS it usually ends in
`.dylib`. In this project, `.so` in the design docs means "shared library" in
the general sense.

## Minimal MLIR Example

A hand-written MLIR example lives outside `src` so it stays separate from the
compiler implementation:

```bash
examples/mlir/minimal_add.mlir
```

Run its integration check with:

```bash
uv run pytest tests/test_mlir_examples.py
```

That test verifies the MLIR text with `mlir-opt`, lowers it toward LLVM dialect,
and translates it to LLVM IR with `mlir-translate`.

## Graph Recording

The first compiler-owned data structure is a tiny graph recorder:

```python
from tiny_tensor_compiler import NodeGraph

graph = NodeGraph()
x = graph.input("x", shape=(2, 2))
y = (x + 1).relu()

print([node.op for node in graph.nodes])
# ["input", "constant", "add", "relu"]
```

`Tensor` is the user-facing handle. It carries shape, dtype, device, and a
reference to one internal `Node`. `Node` is the graph IR object that records the
operation, its inputs, and metadata. These APIs do not run eager numeric
computation yet; they only record the graph that later stages will lower to
MLIR.

For a Dynamo/FakeTensor-style entry point, use `trace`:

```python
from tiny_tensor_compiler import trace

def model(x):
    return (x + 1).relu()

graph, output = trace(model, {"x": (2, 2)})
```

This creates a graph IR without running eager numeric computation. Inspect it
as text:

```python
print(graph.pretty())
```

```text
%0 = input name=x shape=(2, 2) dtype=f32 device=cpu
%1 = constant value=1 shape=() dtype=f32 device=cpu
%2 = add %0, %1 shape=(2, 2) dtype=f32 device=cpu
%3 = relu %2 shape=(2, 2) dtype=f32 device=cpu
```

Or save it as an image:

```python
graph.save_image("assets/graph-recording.png")
```

![Captured graph IR](assets/graph-recording.png)

`trace` runs the Python function with fake tensors that carry metadata only.
It is for graph capture and debugging; numeric execution comes later through
the interpreter and MLIR/native paths.

`add` and `relu` metadata is checked through small operator rules. For now,
`add` accepts equal shapes or scalar constants, and rejects shape, dtype, or
device mismatches.

## Reference Interpreter

Use `evaluate` to run the captured graph directly in Python:

```python
from tiny_tensor_compiler import evaluate, trace

graph, output = trace(lambda x: (x + 1).relu(), {"x": (3,)})
result = evaluate(graph, output, {"x": [-2.0, 0.5, 3.0]})

print(result)
# [0.0, 1.5, 4.0]
```

This interpreter is the reference path. It is not the final compiler backend;
it gives a simple expected result to compare against later MLIR/native
execution.

## M1 Example

Run the end-to-end graph capture example:

```bash
uv run python examples/graph_capture/relu_add.py
```

It captures `relu(x + 1)`, prints the graph IR, evaluates it with the reference
interpreter, and also checks a graph with a shared intermediate value.

## Development

```bash
uv run pytest
```

## M6 CPU Benchmark

Five CPU execution paths are compared with the same inputs: native optimization
off/on, PyTorch eager/Inductor, and JAX/XLA. Accuracy is checked before timing.
Run commands, raw measurements, and the interpretation are in
`docs/benchmarks/README.md`.

## M7 CPU pipeline demo

The complete graph → MLIR → LLVM IR → native path and its reference result can
be reproduced with one command. The output directory keeps intermediate IR,
tool versions, and the result; a failed compile also writes `failure.json`.

```bash
uv sync --group benchmark
PATH=/opt/homebrew/opt/llvm/bin:$PATH \
  uv run --group benchmark python examples/pipeline/m7_cpu_demo.py
```

The public `compile_graph(graph, output, artifact_dir)` entry point returns a
callable that checks float32 dtype, static shape, and C-contiguous layout
before invoking native code.

## MatMul tiling experiment

The baseline and M/N/K-blocked native MatMul paths can be compared using the
same inputs. The experiment saves MLIR, LLVM IR, timing samples, peak RSS,
and artifact sizes. See `docs/experiments/tiled-matmul/README.md`.
