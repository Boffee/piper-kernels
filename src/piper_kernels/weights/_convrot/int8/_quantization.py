"""Portable ConvRot INT8 high-precision weight quantization."""

from __future__ import annotations

import torch

from piper_kernels._validation import all_finite, autocast_disabled
from piper_kernels.weights._convrot._quantization import dynamic_quantize_rows
from piper_kernels.weights._convrot._rotation import rotate_groups, rotated_chunk_fp32
from piper_kernels.weights._convrot.int8.validation import validate_conv3d_channels
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._storage import RowChunk, iter_slot_row_chunks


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


def _rotated_5d_chunk(
    weight: torch.Tensor,
    group_size: int,
    *,
    row_slice: slice | None,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(weight, QuantizedWeight):
        rot = weight._rotated_chunk_fp32(
            RowChunk(row_slice=row_slice), group_size=group_size, device=device
        )
        if rot is None:
            raise NotImplementedError(
                f"{type(weight).__name__} does not support 5-D ConvRot quantization"
            )
        return rot
    chunk = weight if row_slice is None else weight[row_slice]
    if chunk.device != device:
        chunk = chunk.to(device=device)
    return rotate_groups(chunk.permute(0, 2, 3, 4, 1).contiguous(), group_size, dtype=torch.float32)


def _fake_quantized_outputs(
    weight: torch.Tensor,
    *,
    q_shape: tuple[int, ...],
    s_shape: tuple[int, ...],
    target_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    base = weight._storage_tensors()[0] if isinstance(weight, QuantizedWeight) else weight
    return (
        base.new_empty(q_shape, dtype=torch.int8, device=target_device),
        base.new_empty(s_shape, dtype=torch.float32, device=target_device),
    )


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
    if is_symbolic and not torch.compiler.is_compiling():
        return _fake_quantized_outputs(
            weight,
            q_shape=(weight.shape[0], 3, 3, 3, weight.shape[1]),
            s_shape=(weight.shape[0], 1),
            target_device=target_device,
        )
    if is_symbolic:
        rotated = _rotated_5d_chunk(weight, group_size, row_slice=None, device=target_device)
        qdata, scale = dynamic_quantize_rows(rotated.flatten(1))
        return qdata.view_as(rotated), scale
    out_ch, in_ch = weight.shape[0], weight.shape[1]
    qdata = torch.empty((out_ch, 3, 3, 3, in_ch), dtype=torch.int8, device=target_device)
    scale = torch.empty((out_ch, 1), dtype=torch.float32, device=target_device)
    for _, _, o0, o1 in iter_slot_row_chunks(1, out_ch, 27 * in_ch):
        rot = _rotated_5d_chunk(weight, group_size, row_slice=slice(o0, o1), device=target_device)
        _quantize_rotated_rows_into(rot.flatten(1), qdata[o0:o1].view(o1 - o0, -1), scale[o0:o1])
        del rot
    if not all_finite(scale):
        raise ValueError("ConvRot INT8 quantization encountered non-finite weights or scales")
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
        if is_symbolic and not torch.compiler.is_compiling():
            return _fake_quantized_outputs(
                weight,
                q_shape=tuple(weight.shape),
                s_shape=scale_shape,
                target_device=target_device,
            )
        if weight.numel() == 0:
            return (
                torch.empty(weight.shape, dtype=torch.int8, device=target_device),
                torch.full(scale_shape, 1e-30, dtype=torch.float32, device=target_device),
            )
        if is_symbolic:
            rotated = rotated_chunk_fp32(weight, group_size, device=target_device)
            if weight.ndim == 2:
                rotated = rotated.squeeze(0)
            qdata, scale = dynamic_quantize_rows(rotated)
            return qdata.contiguous(), scale.contiguous()
        is_stacked = weight.ndim == 3
        num_slots = int(weight.shape[0]) if is_stacked else 1
        rows, cols = int(weight.shape[-2]), int(weight.shape[-1])
        qdata = torch.empty(weight.shape, dtype=torch.int8, device=target_device)
        scale = torch.empty(scale_shape, dtype=torch.float32, device=target_device)
        q3 = qdata if is_stacked else qdata.unsqueeze(0)
        s3 = scale if is_stacked else scale.unsqueeze(0)
        for s0, s1, r0, r1 in iter_slot_row_chunks(num_slots, rows, cols):
            chunk = RowChunk(
                slot_slice=slice(s0, s1) if is_stacked else None,
                row_slice=None if (r0 == 0 and r1 == rows) else slice(r0, r1),
            )
            rot = rotated_chunk_fp32(weight, group_size, chunk, device=target_device)
            _quantize_rotated_rows_into(rot, q3[s0:s1, r0:r1], s3[s0:s1, r0:r1])
            del rot
        # Non-finite input elements and rotation overflows both propagate into scale.
        if not all_finite(scale):
            raise ValueError("ConvRot INT8 quantization encountered non-finite weights or scales")
        return qdata, scale


__all__ = ["quantize_weight"]
