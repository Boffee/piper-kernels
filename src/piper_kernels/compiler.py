"""Shared FX schema-binding helpers and compiler hook registration for Piper Kernels.

Generic FX helpers in this module rely only on PyTorch FX primitives so packages
and model specializations can trace, bind, and emit schemas without eagerly importing
``torch._inductor``, ``triton``, or operator subpackages. Compiler-pass hooks and
``compile_options`` resolve lazily from :mod:`piper_kernels._inductor_options`.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from typing import TYPE_CHECKING

import torch
from torch.fx.node import Argument

if TYPE_CHECKING:
    from piper_kernels._inductor_options import GraphPassHook, add_pre_grad_hook, compile_options


def schema_name(node: object) -> str | None:
    """Return ``namespace::op`` when ``node`` calls a PyTorch ``OpOverload``."""
    if (
        not isinstance(node, torch.fx.Node)
        or node.op != "call_function"
        or not isinstance(node.target, torch._ops.OpOverload)
    ):
        return None
    return node.target._schema.name


def bind_arguments(node: torch.fx.Node) -> dict[str, Argument] | None:
    """Bind positional, keyword, and defaulted arguments by PyTorch operator schema."""
    if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
        return None
    schema = node.target._schema
    positional = [arg for arg in schema.arguments if not arg.kwarg_only]
    if len(node.args) > len(positional):
        return None
    allowed = {arg.name for arg in schema.arguments}
    if not set(node.kwargs).issubset(allowed):
        return None
    values: dict[str, Argument] = {}
    for index, arg in enumerate(positional):
        if index < len(node.args):
            if arg.name in node.kwargs:
                return None
            values[arg.name] = node.args[index]
    values.update(node.kwargs)
    for arg in schema.arguments:
        if arg.name not in values:
            if not arg.has_default_value():
                return None
            default = arg.default_value
            # TorchScript schemas encode non-None ScalarType defaults as C++ enum ints.
            if str(arg.real_type).startswith("ScalarType") and isinstance(default, int):
                continue
            values[arg.name] = default
    return values


def bind_call(node: object, target: torch._ops.OpOverload) -> dict[str, Argument] | None:
    """Bind ``node`` by operator schema when it calls ``target``."""
    if (
        not isinstance(node, torch.fx.Node)
        or node.op != "call_function"
        or node.target is not target
    ):
        return None
    return bind_arguments(node)


def argument_metadata(value: Argument) -> object:
    """Resolve a node's ``val`` metadata or return a non-node argument unchanged."""
    return value.meta.get("val") if isinstance(value, torch.fx.Node) else value


def node_tensor_metadata(value: object, *, pre_grad: bool = False) -> torch.Tensor | None:
    """Return tensor metadata when ``value`` is a metadata-bearing FX node.

    With ``pre_grad=False`` (default), reads post-AOT ``meta["val"]`` only so
    post-grad passes fail closed. With ``pre_grad=True``, prefers pre-grad
    ``meta["example_value"]`` before falling back to ``meta["val"]``.
    """
    if not isinstance(value, torch.fx.Node):
        return None
    metadata = (
        value.meta.get("example_value", value.meta.get("val"))
        if pre_grad
        else value.meta.get("val")
    )
    return metadata if isinstance(metadata, torch.Tensor) else None


def call_in_schema_order(
    graph: torch.fx.Graph,
    target: torch._ops.OpOverload,
    values: Mapping[str, Argument],
    *,
    compute_val: bool = False,
) -> torch.fx.Node:
    """Emit ``target`` placing arguments by schema order and kwarg-only semantics.

    Arguments go positionally in schema order until an omitted argument or kwarg-only
    parameter forces keyword placement. With ``compute_val=True``, evaluates ``target``
    on argument metadata values and stores the fake result on ``node.meta["val"]``.
    """
    args: list[Argument] = []
    kwargs: dict[str, Argument] = {}
    for index, argument in enumerate(target._schema.arguments):
        if argument.name not in values:
            continue
        if argument.kwarg_only or len(args) < index:
            kwargs[argument.name] = values[argument.name]
        else:
            args.append(values[argument.name])
    node = graph.call_function(target, tuple(args), kwargs)
    if compute_val:
        node.meta["val"] = target(
            *(argument_metadata(value) for value in args),
            **{name: argument_metadata(value) for name, value in kwargs.items()},
        )
    return node


def __getattr__(name: str) -> object:
    """Load Inductor options and pre-grad hook helpers lazily on attribute access."""
    if name in ("GraphPassHook", "add_pre_grad_hook", "compile_options"):
        options = import_module("._inductor_options", __package__)
        value = getattr(options, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "GraphPassHook",
    "add_pre_grad_hook",
    "argument_metadata",
    "bind_arguments",
    "bind_call",
    "call_in_schema_order",
    "compile_options",
    "node_tensor_metadata",
    "schema_name",
]
