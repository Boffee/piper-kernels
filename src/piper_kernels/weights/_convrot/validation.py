"""Pure Triton-free ConvRot group-size, logical-dtype, and activation-scale validation."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch._subclasses.functional_tensor import FunctionalTensor

from piper_kernels._validation import in_fake_mode

SUPPORTED_GROUP_SIZES = (16, 64, 256)
SUPPORTED_LOGICAL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def validate_group_size(group_size: int) -> int:
    """Validate and concretize a regular block-Hadamard group size supported by ConvRot."""
    if not isinstance(group_size, bool):
        for supported in SUPPORTED_GROUP_SIZES:
            if group_size == supported:
                return supported
    supported_list = ", ".join(map(str, SUPPORTED_GROUP_SIZES))
    raise ValueError(f"ConvRot group size must be one of {supported_list}, got {group_size}")


def validate_hp_weight(
    weight: torch.Tensor,
    group_size: int,
    *,
    ndims: tuple[int, ...],
    prefix: str = "ConvRot INT8",
) -> None:
    """Validate a high-precision weight for ConvRot quantization or encoding.

    ``ndims`` lists the accepted ranks: 2 for a linear weight, 3 for a stacked
    slot weight ``[num_slots, out, in]``, and 5 for an OI-DHW convolution weight.
    """
    validate_group_size(group_size)
    if weight.ndim not in ndims:
        rank_labels = [f"{ndim}-D" for ndim in ndims]
        if len(rank_labels) <= 2:
            ranks = " or ".join(rank_labels)
        else:
            ranks = f"{', '.join(rank_labels[:-1])}, or {rank_labels[-1]}"
        raise ValueError(
            f"{prefix} high-precision weight must be {ranks}, got shape {tuple(weight.shape)}"
        )
    if weight.dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"{prefix} high-precision weight must use float16, bfloat16, or float32, "
            f"got {weight.dtype}"
        )
    if weight.layout is not torch.strided:
        raise ValueError(f"{prefix} high-precision weight must use strided layout")
    if weight.device.type == "meta":
        raise ValueError(f"{prefix} cannot quantize a meta tensor without values")
    in_features = weight.shape[2] if weight.ndim == 3 else weight.shape[1]
    if in_features % group_size:
        raise ValueError(
            f"ConvRot in_features {in_features} is not divisible by group size {group_size}"
        )


def validate_activation_scale(
    scale: torch.Tensor | None,
    device: torch.device,
    *,
    prefix: str = "ConvRot INT8",
) -> None:
    """Validate optional static activation storage without reading device values.

    Finite-positive values are a caller precondition; see
    docs/development.md#validation-contract.
    """
    if scale is None:
        return
    if scale.ndim != 0 or scale.dtype is not torch.float32 or scale.layout is not torch.strided:
        raise ValueError(f"{prefix} activation scale must be a strided FP32 scalar")
    if scale.device != device:
        raise ValueError(f"{prefix} activation scale must share the weight device")
    if scale.requires_grad:
        raise ValueError(f"{prefix} activation scale must not require gradients")


def _unwrap_functional(tensor: torch.Tensor) -> torch.Tensor:
    while isinstance(tensor, FunctionalTensor):
        tensor = tensor.elem
    while torch._is_functional_tensor(tensor):
        tensor = torch._from_functional_tensor(tensor)
    return tensor


def _same_act_scale(left: torch.Tensor, right: torch.Tensor) -> bool:
    left, right = _unwrap_functional(left), _unwrap_functional(right)
    if left is right:
        return True
    if left.device.type == "meta" or in_fake_mode((left, right)):
        return bool(
            left.storage_offset() == right.storage_offset()
            and left.untyped_storage()._cdata == right.untyped_storage()._cdata
        )
    return left.data_ptr() == right.data_ptr()


def merge_act_per_tensor_scales(
    scales: Sequence[torch.Tensor | None],
    *,
    prefix: str,
    clone: bool = True,
) -> torch.Tensor | None:
    """Validate shared optional ``act_per_tensor_scale`` storage and optionally clone once."""
    first = scales[0]
    if first is None:
        if any(scale is not None for scale in scales[1:]):
            raise ValueError(
                f"{prefix} cat requires matching act_per_tensor_scale presence across all weights"
            )
        return None
    for scale in scales[1:]:
        if scale is None:
            raise ValueError(
                f"{prefix} cat requires matching act_per_tensor_scale presence across all weights"
            )
        if not _same_act_scale(first, scale):
            raise ValueError(
                f"{prefix} cat requires weights with act_per_tensor_scale to share storage"
            )
    return first.clone(memory_format=torch.contiguous_format) if clone else first


__all__ = [
    "SUPPORTED_GROUP_SIZES",
    "SUPPORTED_LOGICAL_DTYPES",
    "merge_act_per_tensor_scales",
    "validate_activation_scale",
    "validate_group_size",
    "validate_hp_weight",
]
