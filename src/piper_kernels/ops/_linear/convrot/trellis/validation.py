"""Pure-Python metadata, storage, and dispatch validation for ConvRot Trellis linear."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from piper_kernels._validation import reject_autograd
from piper_kernels.ops._linear._dispatch import (
    apply_linear_autocast,
    bind_linear_arguments,
    validate_linear_operands,
)
from piper_kernels.weights._convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights._convrot.trellis.tensor import (
    validate_storage as validate_trellis_storage,
)
from piper_kernels.weights._dispatch import require_untransposed


def validate_prepared_linear_args(
    input: torch.Tensor,  # noqa: A002
    logical_dtype: torch.dtype | None,
    *,
    check_input_dtype: bool,
) -> torch.dtype:
    """Validate prepared INT8 input and logical output dtype for ConvRot Trellis linear."""
    if check_input_dtype and input.dtype is not torch.int8:
        raise ValueError(f"Prepared ConvRot Trellis input must be int8, got {input.dtype}")
    if logical_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            "Prepared ConvRot Trellis linear requires float16, bfloat16, or float32 "
            f"logical_dtype, got {logical_dtype}"
        )
    return logical_dtype


def validate_multi_args(
    input: torch.Tensor,  # noqa: A002
    input_scale: torch.Tensor,
    bitstreams: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    logical_dtype: torch.dtype,
) -> None:
    """Validate sibling prepared ConvRot Trellis projection arguments and reject autograd."""
    reject_autograd(input_scale, *scales, *block_scales, *biases, operator="ConvRot linear")
    count = len(bitstreams)
    if (
        count == 0
        or len(block_scales) != count
        or len(scales) != count
        or len(row_offsets) != count
        or len(biases) != count
    ):
        raise ValueError(
            "ConvRot Trellis linear_projections requires non-empty matching projection sequences"
        )
    if input.dtype is not torch.int8:
        raise ValueError(f"Prepared ConvRot Trellis input must be int8, got {input.dtype}")
    if input_scale.dtype is not torch.float32:
        raise ValueError(
            f"Prepared ConvRot Trellis input_scale must be float32, got {input_scale.dtype}"
        )
    if logical_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            "Prepared ConvRot Trellis linear requires float16, bfloat16, or float32 "
            f"logical_dtype, got {logical_dtype}"
        )


def validate_linear_dispatch_args(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, ConvRotTrellisTensor, torch.Tensor | None]:
    """Bind, validate, and apply autocast to ``F.linear`` / ATen ConvRot Trellis dispatch args."""
    linear_input, weight, bias = bind_linear_arguments(args, kwargs)
    if not isinstance(linear_input, torch.Tensor) or not isinstance(weight, ConvRotTrellisTensor):
        raise TypeError(
            "ConvRot Trellis linear requires a tensor input and ConvRotTrellisTensor weight"
        )
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError(f"ConvRot linear bias must be a tensor or None, got {type(bias).__name__}")
    weight._require_matrix("linear")
    require_untransposed(weight, "linear")
    converted_input, converted_weight, bias = apply_linear_autocast(linear_input, weight, bias)
    assert isinstance(converted_weight, ConvRotTrellisTensor)
    out_features, in_features = validate_trellis_storage(
        converted_weight.bitstreams,
        converted_weight.block_scales,
        converted_weight.scale,
        converted_weight.row_offsets,
        converted_weight.block_size,
        converted_weight.group_size,
        converted_weight.dtype,
        act_per_tensor_scale=converted_weight.act_per_tensor_scale,
        require_contiguous=True,
    )
    canonical_bias = validate_linear_operands(
        converted_input,
        out_features=out_features,
        expected_features=in_features,
        weight_device=converted_weight.bitstreams.device,
        dtype=converted_weight.dtype,
        scale=converted_weight.scale,
        bias=bias,
        extra_grad_tensor=converted_weight.block_scales,
    )
    return converted_input, converted_weight, canonical_bias


__all__ = [
    "validate_linear_dispatch_args",
    "validate_multi_args",
    "validate_prepared_linear_args",
]
