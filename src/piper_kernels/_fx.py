"""Internal FX graph-matching, emission, and symbolic-shape helpers.

Shared across compiler passes without importing ``linear``, ``fusions``,
``torch._inductor``, or Triton. Generic schema-binding and metadata primitives
live in :mod:`piper_kernels.compiler`.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.node import Argument

from piper_kernels.compiler import bind_call

_aten = torch.ops.aten
_prims = torch.ops.prims


def same_argument(left: Argument, right: Argument) -> bool:
    """Compare two FX arguments structurally without triggering tensor boolean conversion."""
    if isinstance(left, torch.fx.Node) or isinstance(right, torch.fx.Node):
        return left is right
    if isinstance(left, (int, float, str, bool, type(None))) and isinstance(
        right, (int, float, str, bool, type(None))
    ):
        return left == right
    return False


def is_scalar(value: object, expected: float) -> bool:
    """Return whether ``value`` is a non-boolean numeric scalar equal to ``expected``."""
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) == expected
    )


def binary_args(node: object, target: torch._ops.OpOverload) -> tuple[Argument, Argument] | None:
    """Return ``(self, other)`` for a schema-bound binary op, requiring ``alpha == 1`` on adds."""
    bound = bind_call(node, target)
    if bound is None:
        return None
    if target in (_aten.add.Tensor, _aten.add.Scalar) and not is_scalar(bound.get("alpha"), 1.0):
        return None
    left = bound.get("self")
    right = bound.get("other")
    if left is None or right is None:
        return None
    return left, right


def unary_arg(node: object, target: torch._ops.OpOverload) -> torch.fx.Node | None:
    """Return ``self`` when ``node`` calls unary ``target`` on an FX node."""
    bound = bind_call(node, target)
    if bound is None:
        return None
    source = bound.get("self")
    return source if isinstance(source, torch.fx.Node) else None


def convert_dtype(node: object) -> tuple[torch.fx.Node, torch.dtype] | None:
    """Match ``prims.convert_element_type(a, dtype)`` by schema name."""
    bound = bind_call(node, _prims.convert_element_type.default)
    if bound is None:
        return None
    source = bound.get("a")
    dtype = bound.get("dtype")
    if not isinstance(source, torch.fx.Node) or not isinstance(dtype, torch.dtype):
        return None
    return source, dtype


def match_node_and_scalar(
    node: object, target: torch._ops.OpOverload, scalar: float
) -> torch.fx.Node | None:
    """Match a commutative binary call of one FX node and one numeric scalar."""
    args = binary_args(node, target)
    if args is None:
        return None
    left, right = args
    if isinstance(left, torch.fx.Node) and is_scalar(right, scalar):
        return left
    if isinstance(right, torch.fx.Node) and is_scalar(left, scalar):
        return right
    return None


def emit_tuple_result(
    graph: torch.fx.Graph,
    target: object,
    args: tuple[object, ...],
    values: tuple[torch.Tensor, ...],
    *,
    kwargs: dict[str, object] | None = None,
) -> tuple[torch.fx.Node, ...]:
    """Emit a tuple-returning custom op and metadata-bearing getitems."""
    result = graph.call_function(target, args=args, kwargs=kwargs)  # pyright: ignore[reportArgumentType]
    result.meta["val"] = values
    outputs = []
    for index, value in enumerate(values):
        output = graph.call_function(operator.getitem, args=(result, index))
        output.meta["val"] = value
        outputs.append(output)
    return tuple(outputs)


def ordered_tuple_output_producer(
    outputs: tuple[object, ...],
    target: object,
) -> torch.fx.Node | None:
    """Return the common producer of ordered ``getitem`` tuple outputs."""
    if not outputs or not all(isinstance(output, torch.fx.Node) for output in outputs):
        return None
    nodes = tuple(output for output in outputs if isinstance(output, torch.fx.Node))
    if any(
        node.op != "call_function"
        or node.target is not operator.getitem
        or node.kwargs
        or len(node.args) != 2
        for node in nodes
    ):
        return None
    producer = nodes[0].args[0]
    if (
        not isinstance(producer, torch.fx.Node)
        or producer.op != "call_function"
        or producer.target is not target
        or any(node.args[0] is not producer for node in nodes)
        or tuple(node.args[1] for node in nodes) != tuple(range(len(nodes)))
    ):
        return None
    return producer


def same_dimension(left: int | torch.SymInt, right: int | torch.SymInt) -> bool:
    """Compare two static or symbolic dimensions without adding shape guards."""
    return bool(statically_known_true(left == right))


def same_shape(
    left: Sequence[int | torch.SymInt],
    right: Sequence[int | torch.SymInt],
) -> bool:
    """Compare two static or symbolic shapes without adding shape guards."""
    return len(left) == len(right) and all(
        same_dimension(a, b) for a, b in zip(left, right, strict=True)
    )


def operator_returns_fresh_tensor(node: torch.fx.Node) -> bool:
    """Whether an operator's schema guarantees storage independent of its inputs."""
    if node.op != "call_function":
        return False
    schema = getattr(node.target, "_schema", None)
    return bool(
        schema is not None and len(schema.returns) == 1 and schema.returns[0].alias_info is None
    )


__all__ = [
    "binary_args",
    "convert_dtype",
    "emit_tuple_result",
    "is_scalar",
    "match_node_and_scalar",
    "operator_returns_fresh_tensor",
    "ordered_tuple_output_producer",
    "same_argument",
    "same_dimension",
    "same_shape",
    "unary_arg",
]
