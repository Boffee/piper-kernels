"""FP32 PyTorch reference helpers for ``prepare_for=`` ConvRot activation snapshots."""

from __future__ import annotations

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._validation import autocast_disabled
from piper_kernels.weights._convrot._prepare import wrap_prepared_activation
from piper_kernels.weights._convrot._quantization import dynamic_quantize_rows
from piper_kernels.weights._convrot._rotation import rotate_groups


def prepare_activation_reference(
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    *,
    group_size: int,
    input_scale: torch.Tensor | None = None,
    clone_unquantized: bool = False,
) -> PreparedActivation:
    """Portable FP32 PyTorch reference for ConvRot INT8 / unquantized ``prepare_for=`` snapshots."""
    leading = tuple(input.shape[:-1])
    in_features = input.shape[-1]
    if group_size == 0:
        return wrap_prepared_activation(
            input,
            logical_dtype=input.dtype,
            leading_shape=leading,
            in_features=in_features,
            clone_unquantized=clone_unquantized,
        )
    if input.numel() == 0:
        return wrap_prepared_activation(
            torch.empty((*leading, in_features), dtype=torch.int8, device=input.device),
            logical_dtype=input.dtype,
            leading_shape=leading,
            in_features=in_features,
            group_size=group_size,
            scale=torch.empty(leading, dtype=torch.float32, device=input.device),
            input_scale_source=input_scale,
        )
    with autocast_disabled(input.device):
        x_2d = input.reshape(-1, in_features)
        rotated = rotate_groups(x_2d.to(torch.float32), group_size)
        if input_scale is not None:
            scale = input_scale.to(device=input.device, dtype=torch.float32).reshape(())
            qdata = (rotated / scale).round().clamp(-128, 127).to(torch.int8)
            row_scales = scale.expand(x_2d.shape[0]).contiguous()
        else:
            qdata, row_scales = dynamic_quantize_rows(rotated)
            row_scales = row_scales.squeeze(-1).contiguous()
    return wrap_prepared_activation(
        qdata.reshape((*leading, in_features)).contiguous(),
        logical_dtype=input.dtype,
        leading_shape=leading,
        in_features=in_features,
        group_size=group_size,
        scale=row_scales.reshape(leading).contiguous(),
        input_scale_source=input_scale,
    )


__all__ = ["prepare_activation_reference"]
