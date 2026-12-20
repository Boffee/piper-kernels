"""Shared ConvRot quantization, activation-scale, and logical-dtype helpers."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.functional_tensor import FunctionalTensor

from piper_kernels._stochastic_quantization import stochastic_round_to_int
from piper_kernels.weights._convrot._rotation import rotate_groups, validate_group_size

SUPPORTED_LOGICAL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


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
    docs/dev/writing-ops.md#validation-contract.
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
    if (
        left.device.type == "meta"
        or isinstance(left, FakeTensor)
        or isinstance(right, FakeTensor)
        or detect_fake_mode() is not None
    ):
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


def dequantize_weight(
    qdata: torch.Tensor, scale: torch.Tensor, group_size: int, output_dtype: torch.dtype
) -> torch.Tensor:
    """Restore the logical layout using FP32 rescaling and inverse rotation."""
    if output_dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError("ConvRot INT8 dequantization output dtype must be floating point")
    out_shape = (
        (qdata.shape[0], qdata.shape[4], *qdata.shape[1:4]) if qdata.ndim == 5 else qdata.shape
    )
    if qdata.device.type == "meta" or qdata.numel() == 0:
        return qdata.new_empty(out_shape, dtype=output_dtype)
    scale_view = scale.reshape(-1, 1, 1, 1, 1) if qdata.ndim == 5 else scale
    rotated = qdata.float() * scale_view
    result = rotate_groups(rotated, group_size)
    if qdata.ndim == 5:
        result = result.permute(0, 4, 1, 2, 3)
    return result.to(dtype=output_dtype, memory_format=torch.contiguous_format)


def dynamic_quantize_rows(
    value: torch.Tensor,
    *,
    rounding_seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize each row to signed INT8 with a float32 scale."""
    scale = (value.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
    scaled = value.float() / scale
    qdata = scaled.round().clamp(-128, 127).to(torch.int8)
    if rounding_seed is not None:
        stochastic_scaled = value.to(torch.float32) / scale
        qdata = stochastic_round_to_int(
            stochastic_scaled,
            seed=rounding_seed,
            quant_min=-128,
            quant_max=127,
            deterministic=qdata,
        ).to(torch.int8)
    return qdata, scale


__all__ = [
    "SUPPORTED_LOGICAL_DTYPES",
    "dequantize_weight",
    "dynamic_quantize_rows",
    "merge_act_per_tensor_scales",
    "validate_activation_scale",
    "validate_hp_weight",
]
