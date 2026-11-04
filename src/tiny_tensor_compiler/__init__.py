"""Tiny tensor compiler package."""

from tiny_tensor_compiler.analysis import (
    consumer_counts,
    consumer_map,
    format_use_def,
    format_use_def_node,
)
from tiny_tensor_compiler.compiler import CompiledProgram, compile_graph
from tiny_tensor_compiler.emitter import emit_mlir
from tiny_tensor_compiler.graph import Node, NodeGraph, Tensor, trace
from tiny_tensor_compiler.interpreter import evaluate

__all__ = [
    "CompiledProgram",
    "Node",
    "NodeGraph",
    "Tensor",
    "__version__",
    "compile_graph",
    "consumer_counts",
    "consumer_map",
    "emit_mlir",
    "evaluate",
    "format_use_def",
    "format_use_def_node",
    "trace",
]

__version__ = "0.1.0"
