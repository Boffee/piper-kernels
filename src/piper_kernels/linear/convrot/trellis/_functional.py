"""Functional and tensor-subclass dispatch entrypoints for ConvRot Trellis linear."""

from collections.abc import Callable
from typing import Any

import torch

from piper_kernels.linear import _bias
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
    the boundary without host readbacks. On NVIDIA SM80+ and AMD RDNA4
    (``gfx1200``/``gfx1201``), all batch sizes execute prescaled rounded INT8 W8A8
    matching ``ConvRotInt8`` directly from Trellis bitstreams (zero-SMEM Gluon
    ``dp4a`` W8A8 GEMV for ``M = 1..8`` and fused Gluon SMEM ``async_copy`` +
    ``mma_v2`` for ``M = 9..256`` on SM80+; fused ``v_dot4_i32_i8`` GEMV for
    ``M <= 8`` and fused Gluon LDS WMMA for ``M = 9..512`` on RDNA4; chunked
    scratch-decoded ``ConvRotInt8`` GEMM elsewhere). On other targets, small
    batches (``M <= 4``) and targets without an optimized ConvRot INT8 W8A8
    backend run continuous block-scaled FP32 accumulation, while larger batches
    with an INT8 backend run chunked scratch-decoded ConvRot INT8 W8A8 GEMM.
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


def _validate_trellis_prepared_bias(
    bias: torch.Tensor | None,
    *,
    out_features: int,
    device: torch.device,
) -> torch.Tensor | None:
    if bias is None:
        return None
    if not isinstance(bias, torch.Tensor):
        raise TypeError(f"ConvRot linear bias must be a tensor or None, got {type(bias).__name__}")
    if tuple(bias.shape) != (out_features,):
        raise ValueError(
            f"ConvRot linear bias must have shape {(out_features,)}, got {tuple(bias.shape)}"
        )
    if bias.device != device:
        raise ValueError(
            f"ConvRot input, weight, and bias must share a device, got {device}/{bias.device}"
        )
    _bias.validate_dtype(bias, "ConvRot linear")
    if bias.layout is not torch.strided:
        raise ValueError("ConvRot linear bias must use strided layout")
    return bias.contiguous()


def convrot_trellis_linear_prepared(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight: ConvRotTrellisTensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a ConvRot Trellis weight to a rotated, quantized INT8 activation."""
    if not isinstance(input_qdata, torch.Tensor) or not isinstance(input_scale, torch.Tensor):
        raise TypeError("Prepared ConvRot Trellis linear requires tensor input_qdata and scale")
    if not isinstance(weight, ConvRotTrellisTensor):
        raise TypeError("Prepared ConvRot Trellis linear requires a ConvRotTrellisTensor weight")
    require_untransposed(weight, "linear")
    out_features, in_features, _ = validate_trellis_storage(
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        weight.block_size,
        weight.group_size,
        weight.dtype,
        row_offsets=weight.row_offsets,
        act_per_tensor_scale=weight.act_per_tensor_scale,
        require_contiguous=True,
    )
    weight_device = weight.bitstreams.device
    if input_qdata.ndim == 0 or input_qdata.shape[-1] != in_features:
        actual = 0 if input_qdata.ndim == 0 else input_qdata.shape[-1]
        raise ValueError(
            f"Prepared ConvRot Trellis input has {actual} features, expected {in_features}"
        )
    if input_qdata.dtype is not torch.int8 or input_qdata.layout is not torch.strided:
        raise ValueError("Prepared ConvRot Trellis input_qdata must be strided int8")
    if input_scale.dtype is not torch.float32 or input_scale.layout is not torch.strided:
        raise ValueError("Prepared ConvRot Trellis input_scale must be strided float32")
    if tuple(input_scale.shape) != tuple(input_qdata.shape[:-1]):
        raise ValueError(
            f"Prepared ConvRot Trellis input_scale shape {tuple(input_scale.shape)} "
            f"must match leading input shape {tuple(input_qdata.shape[:-1])}"
        )
    if input_qdata.device != weight_device or input_scale.device != weight_device:
        raise ValueError(
            "Prepared ConvRot Trellis input, scale, and weight must share a device, "
            f"got {input_qdata.device}/{input_scale.device}/{weight_device}"
        )
    canonical_bias = _validate_trellis_prepared_bias(
        bias, out_features=out_features, device=weight_device
    )
    if torch.is_grad_enabled() and (
        input_scale.requires_grad
        or weight.scale.requires_grad
        or weight.block_scales.requires_grad
        or (canonical_bias is not None and canonical_bias.requires_grad)
    ):
        raise RuntimeError(
            "ConvRot linear does not support autograd; detach its inputs or use no_grad"
        )
    return _ops.linear(
        input_qdata,
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        weight.row_offsets,
        canonical_bias,
        weight.block_size,
        weight.group_size,
        input_scale,
        weight.dtype,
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


__all__ = ["convrot_trellis_linear", "convrot_trellis_linear_prepared", "linear_dispatch"]
