"""Functional and storage-level ConvRot INT8 linear entrypoints."""

from collections.abc import Callable
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._input_activations import (
    input_activation_width,
    validate_activation_spec,
)
from piper_kernels.ops._linear._dispatch import (
    apply_linear_autocast,
    bind_linear_arguments,
    validate_linear_operands,
)
from piper_kernels.weights._convrot.int8._quantization import (
    validate_activation_scale,
    validate_storage,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import require_untransposed

from . import _ops, dispatch


def _validate_linear(
    input: torch.Tensor,  # noqa: A002
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    bias: torch.Tensor | None,
    expected_features: int,
) -> torch.Tensor | None:
    """Validate one INT8 linear and canonicalize its optional bias."""
    validate_storage(qdata, scale, group_size, dtype)
    return validate_linear_operands(
        input,
        out_features=qdata.shape[0],
        expected_features=expected_features,
        weight_device=qdata.device,
        dtype=dtype,
        scale=scale,
        bias=bias,
    )


def linear(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    bias: torch.Tensor | None = None,
    *,
    activation_fn: str | None = None,
    input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> torch.Tensor:
    """Apply raw ConvRot INT8 storage to a floating-point activation.

    ``qdata`` stores the two-dimensional INT8 weight in its rotated basis,
    and ``scale`` contains one float32 value per output channel. This is the
    internal storage-level ABI. Consumers should call
    :func:`torch.nn.functional.linear` with a ``ConvRotInt8Tensor`` weight.
    """
    if qdata.ndim != 2:
        raise ValueError("ConvRot INT8 linear requires 2-D qdata")
    act = validate_activation_spec(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    validate_activation_scale(input_scale, qdata.device)
    in_features = qdata.shape[1]
    bias = _validate_linear(
        input,
        qdata,
        scale,
        dtype,
        group_size,
        bias,
        in_features * input_activation_width(act.activation_fn),
    )
    if input.device.type == "meta":
        return input.new_empty((*input.shape[:-1], qdata.shape[0]))
    if input.device.type != "cuda":
        raise ValueError(
            f"ConvRot INT8 linear requires a supported CUDA or ROCm GPU, got {input.device}"
        )
    is_compiling = torch.compiler.is_compiling()
    if not is_compiling and isinstance(input, FakeTensor):
        return _ops.linear(
            input,
            qdata,
            scale,
            bias,
            group_size,
            act.activation_fn,
            input_scale,
            act.up_first,
            act.gate_bound,
            act.up_bound,
            act.gate_alpha,
            act.up_bias,
        )
    backend = dispatch.require_linear_backend(input)
    if is_compiling:
        return _ops.linear(
            input,
            qdata,
            scale,
            bias,
            group_size,
            act.activation_fn,
            input_scale,
            act.up_first,
            act.gate_bound,
            act.up_bound,
            act.gate_alpha,
            act.up_bias,
        )
    return backend.linear(
        input,
        qdata,
        scale,
        bias,
        group_size,
        act.activation_fn,
        input_scale,
        up_first=act.up_first,
        gate_bound=act.gate_bound,
        up_bound=act.up_bound,
        gate_alpha=act.gate_alpha,
        up_bias=act.up_bias,
    )


@ConvRotInt8Tensor.implements(torch.ops.aten.linear.default)
@ConvRotInt8Tensor.implements_torch_function(torch.nn.functional.linear)
def linear_dispatch(
    _func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    linear_input, weight, bias = bind_linear_arguments(args, kwargs)
    if not isinstance(linear_input, torch.Tensor) or not isinstance(weight, ConvRotInt8Tensor):
        raise TypeError(
            "ConvRot linear dispatch requires a tensor input and ConvRotInt8Tensor weight"
        )
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError(f"ConvRot linear bias must be a tensor or None, got {type(bias).__name__}")
    weight._require_matrix("linear")
    require_untransposed(weight, "linear")
    converted_input, converted_weight, bias = apply_linear_autocast(linear_input, weight, bias)
    assert isinstance(converted_weight, ConvRotInt8Tensor)
    return linear(
        converted_input,
        converted_weight.qdata,
        converted_weight.scale,
        converted_weight.dtype,
        converted_weight.group_size,
        bias,
        input_scale=converted_weight.act_per_tensor_scale,
    )


__all__ = [
    "linear",
    "linear_dispatch",
]
