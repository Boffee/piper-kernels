"""Pure Triton-free storage validation helpers for ConvRot INT8 weights."""

from __future__ import annotations

import torch

from piper_kernels._validation import SUPPORTED_LOGICAL_DTYPES
from piper_kernels.weights._convrot.validation import validate_group_size
from piper_kernels.weights._dispatch import is_slot_contiguous

FUSED_NORM_SINGLE_PASS_MAX_WIDTH = 8192
_FUSED_NORM_SUBGROUP_MAX_WIDTH = 4096


def _next_power_of_2(n: int) -> int:
    # Pure-Python bit smear mirrors ``triton.next_power_of_2`` without importing Triton
    # and stays symbolic under TorchDynamo (``.bit_length()`` specializes SymInts early
    # and triggers PyTorch 2.15's ``TensorVariable._method_size_stride`` SymInt crash).
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    return n + 1


def can_fuse_grouped_in_row(num_groups: int, group_dim: int, group_size: int) -> bool:
    """Return whether grouped-in-row RMSNorm + ConvRot + INT8 fits the single-pass 2-D tile."""
    if num_groups <= 0 or group_dim <= 0 or group_size <= 0:
        return False
    block_g = _next_power_of_2(num_groups)
    block_h = _next_power_of_2(group_dim)
    if group_dim >= group_size:
        return group_dim % group_size == 0 and block_g * block_h <= FUSED_NORM_SINGLE_PASS_MAX_WIDTH
    return (
        block_h == group_dim
        and group_size % group_dim == 0
        and (num_groups * group_dim) % group_size == 0
        and block_g * block_h <= _FUSED_NORM_SUBGROUP_MAX_WIDTH
    )


def validate_conv3d_channels(channels: int) -> None:
    """Validate ConvRot INT8 Conv3D input channel count."""
    # Power-of-two preparation tiles and a bounded 27*C INT32 reduction.
    if channels < 64 or channels > 4096 or channels & (channels - 1):
        raise ValueError("ConvRot INT8 Conv3D requires power-of-two input channels in [64, 4096]")


def validate_storage(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
) -> None:
    """Validate INT8 ConvRot storage and its logical floating-point dtype."""
    validate_group_size(group_size)
    if qdata.dtype is not torch.int8 or qdata.ndim not in (2, 3, 5):
        raise ValueError(
            "ConvRot INT8 qdata must be a 2-D, 3-D, or 5-D int8 tensor, "
            f"got {qdata.dtype} {qdata.shape}"
        )
    if qdata.ndim == 5:
        if tuple(qdata.shape[1:4]) != (3, 3, 3) or qdata.shape[0] <= 0:
            raise ValueError("ConvRot INT8 Conv3D qdata must have shape [out, 3, 3, 3, in]")
        validate_conv3d_channels(qdata.shape[-1])
    if qdata.shape[-1] % group_size:
        raise ValueError(
            f"ConvRot in_features {qdata.shape[-1]} is not divisible by group size {group_size}"
        )
    expected_scale_shape = (
        (qdata.shape[0], qdata.shape[1], 1) if qdata.ndim == 3 else (qdata.shape[0], 1)
    )
    if scale.dtype is not torch.float32 or tuple(scale.shape) != expected_scale_shape:
        raise ValueError(
            f"ConvRot INT8 scale must be float32 with shape {expected_scale_shape}, "
            f"got {scale.dtype} {tuple(scale.shape)} for qdata {tuple(qdata.shape)}"
        )
    if scale.device != qdata.device:
        raise ValueError(
            f"ConvRot INT8 qdata and scale must share a device, got {qdata.device}/{scale.device}"
        )
    if qdata.layout is not torch.strided or scale.layout is not torch.strided:
        raise ValueError("ConvRot INT8 weight storage must use strided layout")
    if qdata.ndim == 3:
        if not torch.compiler.is_compiling() and (
            qdata.is_neg() or qdata.is_conj() or scale.is_neg() or scale.is_conj()
        ):
            raise ValueError("ConvRot INT8 3-D storage must not use negated or conjugated views")
        if not is_slot_contiguous(qdata) or not is_slot_contiguous(scale):
            raise ValueError(
                "ConvRot INT8 3-D qdata and scale must be contiguous per slot; "
                "use from_quantized to canonicalize storage"
            )
    elif not qdata.is_contiguous() or not scale.is_contiguous():
        raise ValueError(
            "ConvRot INT8 qdata and scale must be contiguous; "
            "use from_quantized to canonicalize storage"
        )
    if dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"ConvRot logical dtype must be float16, bfloat16, or float32, got {dtype}"
        )


__all__ = [
    "FUSED_NORM_SINGLE_PASS_MAX_WIDTH",
    "can_fuse_grouped_in_row",
    "validate_conv3d_channels",
    "validate_storage",
]
