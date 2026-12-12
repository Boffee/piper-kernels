"""Pure-Python metadata, storage, and dispatch validation for ConvRot INT8 linear."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from piper_kernels._input_activations import (
    ActivationSpec,
    input_activation_width,
    validate_activation_spec,
)
from piper_kernels._validation import reject_autograd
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


def validate_linear(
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


def validate_linear_storage_call(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    bias: torch.Tensor | None,
    *,
    activation_fn: str | None,
    input_scale: torch.Tensor | None,
    up_first: bool,
    gate_bound: float | None,
    up_bound: float | None,
    gate_alpha: float | None,
    up_bias: float | None,
) -> tuple[ActivationSpec, torch.Tensor | None]:
    """Validate storage-level ConvRot INT8 linear arguments and return ``(spec, bias)``."""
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
    canonical_bias = validate_linear(
        input,
        qdata,
        scale,
        dtype,
        group_size,
        bias,
        in_features * input_activation_width(act.activation_fn),
    )
    return act, canonical_bias


def validate_multi_args(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: Sequence[torch.Tensor],
    weight_scales: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    logical_dtype: torch.dtype,
) -> None:
    """Validate sibling prepared ConvRot INT8 projection arguments and reject autograd."""
    reject_autograd(input_scale, *weight_scales, *biases, operator="ConvRot linear")
    count = len(weight_qdata)
    if count == 0 or len(weight_scales) != count or len(biases) != count:
        raise ValueError(
            "ConvRot INT8 linear_projections requires non-empty matching projection sequences"
        )
    if input_qdata.dtype is not torch.int8:
        raise ValueError(f"Prepared ConvRot INT8 input must be int8, got {input_qdata.dtype}")
    if input_scale.dtype is not torch.float32:
        raise ValueError(
            f"Prepared ConvRot INT8 input_scale must be float32, got {input_scale.dtype}"
        )
    if logical_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            "Prepared ConvRot INT8 linear requires float16, bfloat16, or float32 "
            f"logical_dtype, got {logical_dtype}"
        )


def validate_linear_dispatch_args(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, ConvRotInt8Tensor, torch.Tensor | None]:
    """Bind, validate, and apply autocast to ``F.linear`` / ATen ConvRot INT8 dispatch args."""
    linear_input, weight, bias = bind_linear_arguments(args, kwargs)
    if not isinstance(linear_input, torch.Tensor) or not isinstance(weight, ConvRotInt8Tensor):
        raise TypeError(
            "ConvRot linear dispatch requires a tensor input and ConvRotInt8Tensor weight"
        )
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError(f"ConvRot linear bias must be a tensor or None, got {type(bias).__name__}")
    weight._require_matrix("linear")
    require_untransposed(weight, "linear")
    converted_input, converted_weight, canonical_bias = apply_linear_autocast(
        linear_input, weight, bias
    )
    assert isinstance(converted_weight, ConvRotInt8Tensor)
    return converted_input, converted_weight, canonical_bias


__all__ = [
    "validate_linear",
    "validate_linear_dispatch_args",
    "validate_linear_storage_call",
    "validate_multi_args",
]
