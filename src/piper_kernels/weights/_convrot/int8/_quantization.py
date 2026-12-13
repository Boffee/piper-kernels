"""Portable ConvRot INT8 weight quantization and storage validation."""

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._stochastic_quantization import stochastic_round_to_int
from piper_kernels.weights._convrot._quantization import (
    SUPPORTED_LOGICAL_DTYPES,
    merge_act_per_tensor_scales,
    validate_activation_scale,
    validate_hp_weight,
)
from piper_kernels.weights._convrot._rotation import rotate_groups, validate_group_size
from piper_kernels.weights._dispatch import is_slot_contiguous


def quantize_weight(
    weight: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a linear, stacked 3-D, or OI-DHW convolution weight per output channel."""
    validate_hp_weight(weight, group_size, ndims=(2, 3, 5))
    if weight.ndim == 3:
        is_concrete = not isinstance(weight, FakeTensor) and detect_fake_mode() is None
        if is_concrete and not bool(torch.isfinite(weight).all()):
            raise ValueError("cannot quantize non-finite ConvRot INT8 weights")
        if weight.numel() == 0:
            return (
                weight.new_empty(weight.shape, dtype=torch.int8),
                weight.new_empty((weight.shape[0], weight.shape[1], 1), dtype=torch.float32),
            )
        with torch.amp.autocast(weight.device.type, enabled=False):
            qdata, scale = dynamic_quantize_rows(rotate_groups(weight.float(), group_size))
        if is_concrete and not bool(torch.isfinite(scale).all()):
            raise ValueError("ConvRot INT8 quantization produced non-finite scales")
        return qdata.contiguous(), scale.contiguous()
    if weight.ndim == 5:
        if tuple(weight.shape[2:]) != (3, 3, 3) or weight.shape[0] <= 0:
            raise ValueError("ConvRot INT8 Conv3D weight must have shape [out, in, 3, 3, 3]")
        _validate_conv3d_channels(weight.shape[1])
        channels_last = weight.permute(0, 2, 3, 4, 1).to(
            dtype=torch.float32, memory_format=torch.contiguous_format
        )
        rotated = rotate_groups(channels_last, group_size)
        qdata, scale = dynamic_quantize_rows(rotated.flatten(1))
        return qdata.view_as(rotated), scale
    return dynamic_quantize_rows(rotate_groups(weight.float(), group_size))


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
        _validate_conv3d_channels(qdata.shape[-1])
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


def _validate_conv3d_channels(channels: int) -> None:
    # Power-of-two preparation tiles and a bounded 27*C INT32 reduction.
    if channels < 64 or channels > 4096 or channels & (channels - 1):
        raise ValueError("ConvRot INT8 Conv3D requires power-of-two input channels in [64, 4096]")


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
    "quantize_weight",
    "validate_activation_scale",
    "validate_hp_weight",
    "validate_storage",
]
