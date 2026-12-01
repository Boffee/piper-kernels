"""Functional and tensor-subclass dispatch entrypoints for ConvRot Trellis linear."""

from collections.abc import Callable
from typing import Any

import torch

from piper_kernels.linear._dispatch import (
    apply_linear_autocast,
    bind_linear_arguments,
    validate_linear_operands,
)
from piper_kernels.weights._views import require_untransposed
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights.convrot.trellis.tensor import (
    validate_storage as validate_trellis_storage,
)

from . import _ops


def convrot_trellis_linear(
    input: torch.Tensor,  # noqa: A002
    weight: ConvRotTrellisTensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a ConvRot Trellis linear projection to a floating-point activation.

    Validates input, weight storage, optional bias, and autograd contracts once at
    the boundary without host readbacks. On AMD RDNA4 (``gfx1200``/``gfx1201``),
    all batch sizes execute prescaled rounded INT8 W8A8 matching ``ConvRotInt8``
    (via fused INT8 ``v_dot4_i32_i8`` GEMV for ``M <= 8``, fused Gluon LDS WMMA
    for ``M = 9..512``, or chunked scratch-decoded ConvRot INT8 GEMM above
    ``512``). On other targets, small batches (``M <= 4``) and targets without an
    optimized ConvRot INT8 W8A8 backend run continuous block-scaled accumulation
    (via fused Gluon ``FP16x2`` ``shfl.sync`` GEMV on eligible uniform NVIDIA
    SM12x ``16-bit`` workloads with ``block_size`` in ``(64, 128, 192, 256)``, or
    FP32 GEMV otherwise), while larger batches with an INT8 backend run fused
    Gluon W8A8 tensor-core kernels (on eligible uniform NVIDIA SM12x workloads) or
    chunked scratch-decoded ConvRot INT8 W8A8 GEMM.
    """
    if not isinstance(input, torch.Tensor) or not isinstance(weight, ConvRotTrellisTensor):
        raise TypeError(
            "ConvRot Trellis linear requires a tensor input and ConvRotTrellisTensor weight"
        )
    require_untransposed(weight, "linear")
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError(f"ConvRot linear bias must be a tensor or None, got {type(bias).__name__}")
    converted_input, converted_weight, bias = apply_linear_autocast(input, weight, bias)
    assert isinstance(converted_weight, ConvRotTrellisTensor)
    out_features, in_features, _ = validate_trellis_storage(
        converted_weight.bitstreams,
        converted_weight.block_scales,
        converted_weight.scale,
        converted_weight.block_size,
        converted_weight.group_size,
        converted_weight.dtype,
        row_offsets=converted_weight.row_offsets,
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
    return _ops.linear(
        converted_input,
        converted_weight.bitstreams,
        converted_weight.block_scales,
        converted_weight.scale,
        converted_weight.row_offsets,
        canonical_bias,
        converted_weight.block_size,
        converted_weight.group_size,
    )


def linear_dispatch(
    _func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    linear_input, weight, bias = bind_linear_arguments(args, kwargs)
    if not isinstance(linear_input, torch.Tensor) or not isinstance(weight, ConvRotTrellisTensor):
        raise TypeError(
            "ConvRot Trellis linear requires a tensor input and ConvRotTrellisTensor weight"
        )
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError(f"ConvRot linear bias must be a tensor or None, got {type(bias).__name__}")
    return convrot_trellis_linear(linear_input, weight, bias)


__all__ = ["convrot_trellis_linear", "linear_dispatch"]
