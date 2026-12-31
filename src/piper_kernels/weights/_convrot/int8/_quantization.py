"""Portable ConvRot INT8 high-precision weight quantization."""

from __future__ import annotations

import torch

from piper_kernels._validation import all_finite, autocast_disabled, is_fake_or_compiling
from piper_kernels.weights._convrot._quantization import dynamic_quantize_rows
from piper_kernels.weights._convrot._rotation import rotate_groups
from piper_kernels.weights._convrot.int8.validation import validate_conv3d_channels
from piper_kernels.weights._convrot.validation import validate_hp_weight

# 4M elements = 16 MiB FP32 per chunk; keeps ConvRot INT8 from_hp scratch bounded (~16 MiB)
# and L2-hot on GPU while remaining bit-exact with unchunked dynamic_quantize_rows.
_QUANTIZE_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _quantize_rotated_rows_into(
    rotated: torch.Tensor,
    q_out: torch.Tensor,
    s_out: torch.Tensor,
) -> None:
    """Quantize FP32 rotated rows in place into ``q_out`` (int8) and ``s_out`` (float32)."""
    lo, hi = torch.aminmax(rotated, dim=-1, keepdim=True)
    scale = (torch.maximum(hi, -lo) / 127.0).clamp_(min=1e-30)
    rotated.div_(scale).round_().clamp_(-128, 127)
    q_out.copy_(rotated)
    s_out.copy_(scale)


def _quantize_rows_chunked(
    weight: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
) -> None:
    rows, cols = weight.shape
    chunk_rows = max(1, _QUANTIZE_CHUNK_ELEMENTS // cols)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        rot = rotate_groups(weight[r0:r1], group_size, dtype=torch.float32)
        _quantize_rotated_rows_into(rot, qdata[r0:r1], scale[r0:r1])
        del rot


def _quantize_5d(
    weight: torch.Tensor,
    group_size: int,
    *,
    is_symbolic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tuple(weight.shape[2:]) != (3, 3, 3) or weight.shape[0] <= 0:
        raise ValueError("ConvRot INT8 Conv3D weight must have shape [out, in, 3, 3, 3]")
    validate_conv3d_channels(weight.shape[1])
    if is_symbolic:
        rotated = rotate_groups(
            weight.permute(0, 2, 3, 4, 1).contiguous(), group_size, dtype=torch.float32
        )
        qdata, scale = dynamic_quantize_rows(rotated.flatten(1))
        return qdata.view_as(rotated), scale
    out_ch, in_ch = weight.shape[0], weight.shape[1]
    qdata = torch.empty((out_ch, 3, 3, 3, in_ch), dtype=torch.int8, device=weight.device)
    scale = torch.empty((out_ch, 1), dtype=torch.float32, device=weight.device)
    chunk_outs = max(1, _QUANTIZE_CHUNK_ELEMENTS // (27 * in_ch))
    for o0 in range(0, out_ch, chunk_outs):
        o1 = min(out_ch, o0 + chunk_outs)
        rot = rotate_groups(
            weight[o0:o1].permute(0, 2, 3, 4, 1).contiguous(), group_size, dtype=torch.float32
        )
        _quantize_rotated_rows_into(rot.flatten(1), qdata[o0:o1].view(o1 - o0, -1), scale[o0:o1])
        del rot
    return qdata, scale


def quantize_weight(
    weight: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a linear, stacked 3-D, or OI-DHW convolution weight per output channel."""
    validate_hp_weight(weight, group_size, ndims=(2, 3, 5))
    is_symbolic = is_fake_or_compiling((weight,))
    with autocast_disabled(weight.device):
        if weight.ndim == 5:
            return _quantize_5d(weight, group_size, is_symbolic=is_symbolic)
        scale_shape = (*weight.shape[:-1], 1)
        if weight.numel() == 0:
            return (
                weight.new_empty(weight.shape, dtype=torch.int8),
                weight.new_full(scale_shape, 1e-30, dtype=torch.float32),
            )
        if is_symbolic:
            qdata, scale = dynamic_quantize_rows(
                rotate_groups(weight, group_size, dtype=torch.float32)
            )
            return qdata.contiguous(), scale.contiguous()
        if weight.ndim == 3 and not all_finite(weight):
            raise ValueError("cannot quantize non-finite ConvRot INT8 weights")
        qdata = torch.empty(weight.shape, dtype=torch.int8, device=weight.device)
        scale = torch.empty(scale_shape, dtype=torch.float32, device=weight.device)
        if weight.ndim == 2:
            _quantize_rows_chunked(weight, qdata, scale, group_size)
        elif weight.is_contiguous():
            cols = weight.shape[-1]
            _quantize_rows_chunked(
                weight.view(-1, cols), qdata.view(-1, cols), scale.view(-1, 1), group_size
            )
        else:
            for s in range(weight.shape[0]):
                _quantize_rows_chunked(weight[s], qdata[s], scale[s], group_size)
        if weight.ndim == 3 and not all_finite(scale):
            raise ValueError("ConvRot INT8 quantization produced non-finite scales")
        return qdata, scale


__all__ = ["quantize_weight"]
