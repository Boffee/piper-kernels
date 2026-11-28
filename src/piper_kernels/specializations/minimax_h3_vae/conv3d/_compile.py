"""Fuse H3 framewise normalization and residuals after Conv3D padding is lowered.

The matcher proves framewise reshape relationships and exact residual shapes
without specializing activation dimensions to the tracing example.

Fusion retains separate statistics, preparation, and convolution launches, with
a full INT8 activation and small FP32 statistics buffers. Native kernels select
shape-specific schedules independently of Dynamo graph reuse.
"""

import inspect
import operator
from collections.abc import Mapping

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq
from torch.fx.node import Argument
from torch.nn import functional

from piper_kernels import compile_options
from piper_kernels._inductor_options import GraphPassHook, add_pre_grad_hook
from piper_kernels.conv3d.convrot.int8 import _ops as convolution_ops
from piper_kernels.conv3d.convrot.int8._compile import fp16_cast_source, get_tensor_metadata

_CONV = torch.ops.piper_kernels.convrot_int8_conv3d.default
_FUSED = torch.ops.piper_kernels.convrot_int8_group_norm_silu_conv3d.default
_SILU_SIGNATURE = inspect.signature(functional.silu)
_GROUP_NORM_SIGNATURE = inspect.signature(functional.group_norm)
_TORCH_ADD_SIGNATURE = inspect.Signature(
    (
        inspect.Parameter("input", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("other", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("alpha", inspect.Parameter.KEYWORD_ONLY, default=1),
    )
)

type _NormSiluInput = tuple[torch.fx.Node, torch.fx.Node, torch.fx.Node, int, float]


def _bind_python_call(
    node: torch.fx.Node,
    target: object,
    signature: inspect.Signature,
) -> dict[str, object] | None:
    if node.op != "call_function" or node.target is not target:
        return None
    try:
        bound = signature.bind(*node.args, **node.kwargs)
    except TypeError:
        return None
    bound.apply_defaults()
    return dict(bound.arguments)


def _bind_conv(node: torch.fx.Node) -> dict[str, Argument] | None:
    """Bind positional, keyword, and defaulted arguments on ``convrot_int8_conv3d``."""
    if node.op != "call_function" or node.target is not _CONV:
        return None
    schema = _CONV._schema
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
            if str(arg.real_type).startswith("ScalarType") and isinstance(default, int):
                continue
            values[arg.name] = default
    return values


def _emit_op_call(
    graph: torch.fx.Graph,
    target: torch._ops.OpOverload,
    values: Mapping[str, Argument],
) -> torch.fx.Node:
    args: list[Argument] = []
    kwargs: dict[str, Argument] = {}
    for index, argument in enumerate(target._schema.arguments):
        if argument.name not in values:
            continue
        if argument.kwarg_only or len(args) < index:
            kwargs[argument.name] = values[argument.name]
        else:
            args.append(values[argument.name])
    return graph.call_function(target, tuple(args), kwargs)


def _method(node: object, name: str) -> torch.fx.Node | None:
    if (
        isinstance(node, torch.fx.Node)
        and node.op == "call_method"
        and node.target == name
        and not node.kwargs
        and len(node.users) == 1
        and node.args
        and isinstance(node.args[0], torch.fx.Node)
    ):
        return node.args[0]
    return None


def _unpermute(node: object) -> torch.fx.Node | None:
    source = _method(node, "permute")
    if source is not None:
        assert isinstance(node, torch.fx.Node)
        if node.args[1:] == (0, 2, 1, 3, 4):
            return source
    return None


def _framewise_norm_silu(node: object) -> _NormSiluInput | None:  # noqa: PLR0911
    # The fused normalization contract removes intermediate FP16 rounding,
    # including the cast introduced by ordinary Conv3D autocast.
    cast_source = fp16_cast_source(node)
    if cast_source is not None:
        node = cast_source
    if not isinstance(node, torch.fx.Node) or len(node.users) != 1:
        return None
    silu_args = _bind_python_call(node, functional.silu, _SILU_SIGNATURE)
    if silu_args is None or silu_args["inplace"] is not False:
        return None
    restored = _method(silu_args["input"], "contiguous")
    unfolded = _unpermute(restored)
    norm = _method(unfolded, "view")
    if norm is None or len(norm.users) != 1:
        return None
    norm_args = _bind_python_call(norm, functional.group_norm, _GROUP_NORM_SIGNATURE)
    if norm_args is None:
        return None
    folded = norm_args["input"]
    contiguous = _method(folded, "view")
    permuted = _method(contiguous, "contiguous")
    source = _unpermute(permuted)
    source_value = get_tensor_metadata(source)
    folded_value = get_tensor_metadata(folded)
    unfolded_value = get_tensor_metadata(unfolded)
    if source_value is None or folded_value is None or unfolded_value is None:
        return None
    if source_value.ndim != 5:
        return None
    # Prove the framewise layout from existing shape relationships, without
    # specializing activation dimensions to the tracing example.
    batch, channels, frames, height, width = source_value.shape
    if not statically_known_true(
        sym_eq(tuple(folded_value.shape), (batch * frames, channels, 1, height, width))
    ):
        return None
    if not statically_known_true(
        sym_eq(tuple(unfolded_value.shape), (batch, frames, channels, height, width))
    ):
        return None
    assert source is not None
    weight = norm_args["weight"]
    bias = norm_args["bias"]
    epsilon = norm_args["eps"]
    groups = norm_args["num_groups"]
    if (
        not isinstance(weight, torch.fx.Node)
        or not isinstance(bias, torch.fx.Node)
        or type(groups) is not int
        or type(epsilon) is not float
    ):
        return None
    weight_value, bias_value = get_tensor_metadata(weight), get_tensor_metadata(bias)
    if weight_value is None or bias_value is None:
        return None
    try:
        convolution_ops._validate_norm(source_value, weight_value, bias_value, groups, epsilon)
    except ValueError, RuntimeError:
        return None
    return source, weight, bias, groups, epsilon


def _add_operands(consumer: torch.fx.Node) -> tuple[object, object] | None:
    if consumer.op == "call_function" and consumer.target is operator.add:
        return consumer.args if not consumer.kwargs and len(consumer.args) == 2 else None
    if consumer.target is torch.add:
        add_args = _bind_python_call(consumer, torch.add, _TORCH_ADD_SIGNATURE)
        if add_args is None:
            return None
        alpha = add_args["alpha"]
        if isinstance(alpha, (int, float)) and not isinstance(alpha, bool) and alpha == 1:
            return add_args["input"], add_args["other"]
    return None


def _residual(node: torch.fx.Node) -> tuple[torch.fx.Node, torch.fx.Node] | None:
    if len(node.users) != 1:
        return None
    consumer = next(iter(node.users))
    operands = _add_operands(consumer)
    if operands is None:
        return None
    left, right = operands
    if left is node:
        other = right
    elif right is node:
        other = left
    else:
        return None
    value, other_value = get_tensor_metadata(node), get_tensor_metadata(other)
    if (
        not isinstance(other, torch.fx.Node)
        or other is node
        or value is None
        or other_value is None
        or not statically_known_true(sym_eq(tuple(value.shape), tuple(other_value.shape)))
        or value.dtype != other_value.dtype
        or value.device != other_value.device
    ):
        return None
    return consumer, other


def fuse_conv3d(graph: torch.fx.Graph) -> None:
    """Fuse recognized H3 inference boundaries after lowering quantized convolutions."""
    if torch.is_grad_enabled():
        return
    changed = False
    for node in list(graph.nodes):
        bound = _bind_conv(node)
        if bound is None:
            continue
        values = dict(bound)
        norm = _framewise_norm_silu(values["input"])
        target = _CONV
        if norm is not None:
            source, weight, bias, groups, epsilon = norm
            values["input"] = source
            values["norm_weight"] = weight
            values["norm_bias"] = bias
            values["norm_groups"] = groups
            values["norm_epsilon"] = epsilon
            target = _FUSED
        residual = _residual(node) if values["residual"] is None else None
        output = node
        if residual is not None:
            output, values["residual"] = residual
        if target is _CONV and residual is None:
            continue
        # A residual may have been produced after the convolution in graph order.
        with graph.inserting_before(output):
            replacement = _emit_op_call(graph, target, values)
        replacement.meta = output.meta.copy()
        replacement.meta.pop("eager_input_vals", None)
        output.replace_all_uses_with(replacement)
        graph.erase_node(output)
        if output is not node:
            graph.erase_node(node)
        changed = True
    if changed:
        graph.eliminate_dead_code()
        graph.lint()


_HOOK = GraphPassHook(
    key="piper_kernels.specializations.minimax_h3_vae.conv3d",
    apply=fuse_conv3d,
)


def minimax_h3_vae_convrot_int8_conv3d_compile_options(
    options: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Enable Conv3D padding followed by H3 encoder fusion."""
    return add_pre_grad_hook(compile_options(options, linear=False, conv3d=True), _HOOK)


__all__ = ["minimax_h3_vae_convrot_int8_conv3d_compile_options"]
