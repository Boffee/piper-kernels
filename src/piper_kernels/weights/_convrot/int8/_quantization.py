"""Portable ConvRot INT8 high-precision weight quantization."""

from __future__ import annotations

import torch

from piper_kernels._validation import all_finite, autocast_disabled
from piper_kernels.weights._convrot._quantization import dynamic_quantize_rows
from piper_kernels.weights._convrot._rotation import rotate_groups
from piper_kernels.weights._convrot.int8.validation import validate_conv3d_channels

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
    target_device = qdata.device
    chunk_rows = max(1, _QUANTIZE_CHUNK_ELEMENTS // cols)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        chunk = weight[r0:r1]
        if chunk.device != target_device:
            chunk = chunk.to(device=target_device)
        rot = rotate_groups(chunk, group_size, dtype=torch.float32)
        del chunk
        _quantize_rotated_rows_into(rot, qdata[r0:r1], scale[r0:r1])
        del rot


def _quantize_5d(
    weight: torch.Tensor,
    group_size: int,
    *,
    target_device: torch.device,
    is_symbolic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tuple(weight.shape[2:]) != (3, 3, 3) or weight.shape[0] <= 0:
        raise ValueError("ConvRot INT8 Conv3D weight must have shape [out, in, 3, 3, 3]")
    validate_conv3d_channels(weight.shape[1])
    if is_symbolic:
        src = weight.to(device=target_device) if weight.device != target_device else weight
        rotated = rotate_groups(
            src.permute(0, 2, 3, 4, 1).contiguous(), group_size, dtype=torch.float32
        )
        qdata, scale = dynamic_quantize_rows(rotated.flatten(1))
        return qdata.view_as(rotated), scale
    out_ch, in_ch = weight.shape[0], weight.shape[1]
    qdata = torch.empty((out_ch, 3, 3, 3, in_ch), dtype=torch.int8, device=target_device)
    scale = torch.empty((out_ch, 1), dtype=torch.float32, device=target_device)
    chunk_outs = max(1, _QUANTIZE_CHUNK_ELEMENTS // (27 * in_ch))
    for o0 in range(0, out_ch, chunk_outs):
        o1 = min(out_ch, o0 + chunk_outs)
        chunk = weight[o0:o1]
        if chunk.device != target_device:
            chunk = chunk.to(device=target_device)
        rot = rotate_groups(
            chunk.permute(0, 2, 3, 4, 1).contiguous(), group_size, dtype=torch.float32
        )
        del chunk
        _quantize_rotated_rows_into(rot.flatten(1), qdata[o0:o1].view(o1 - o0, -1), scale[o0:o1])
        del rot
    return qdata, scale


def quantize_weight(
    weight: torch.Tensor,
    group_size: int,
    *,
    target_device: torch.device,
    is_symbolic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a validated linear, stacked 3-D, or OI-DHW weight per output channel."""
    with autocast_disabled(target_device):
        if weight.ndim == 5:
            return _quantize_5d(
                weight, group_size, target_device=target_device, is_symbolic=is_symbolic
            )
        scale_shape = (*weight.shape[:-1], 1)
        if weight.numel() == 0:
            return (
                torch.empty(weight.shape, dtype=torch.int8, device=target_device),
                torch.full(scale_shape, 1e-30, dtype=torch.float32, device=target_device),
            )
        if is_symbolic:
            src = weight.to(device=target_device) if weight.device != target_device else weight
            qdata, scale = dynamic_quantize_rows(
                rotate_groups(src, group_size, dtype=torch.float32)
            )
            return qdata.contiguous(), scale.contiguous()
        qdata = torch.empty(weight.shape, dtype=torch.int8, device=target_device)
        scale = torch.empty(scale_shape, dtype=torch.float32, device=target_device)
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
        # Non-finite input elements and rotation overflows both propagate into scale.
        if weight.ndim == 3 and not all_finite(scale):
            raise ValueError("ConvRot INT8 quantization encountered non-finite weights or scales")
        return qdata, scale


__all__ = ["quantize_weight"]
