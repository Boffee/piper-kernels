"""Host launcher and bounded-chunk CPU/compile dequantization for FP8 weights."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math

import torch

from piper_kernels._triton import runtime
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import select_row_tile_config
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import MAX_GRID_DIM_Y, AcceleratorTarget
from piper_kernels._validation import autocast_disabled, is_fake_or_compiling

from .kernels import fp8_dequantize_kernel
from .validation import Fp8Layout, resolve_fp8_layout

_CPU_DEQUANT_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _decode_fp8_slice(
    q3: torch.Tensor,
    s3: torch.Tensor,
    *,
    block_m: int,
    block_k: int,
    repeat_m: bool,
    repeat_k: bool,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    with autocast_disabled(q3.device):
        vals = q3.to(torch.float32)
        s_f32 = s3.to(torch.float32)
        if repeat_m:
            s_f32 = s_f32.repeat_interleave(block_m, dim=1)[:, : q3.shape[1], :]
        if repeat_k:
            s_f32 = s_f32.repeat_interleave(block_k, dim=2)[:, :, : q3.shape[2]]
        return (vals * s_f32).to(dtype=output_dtype, memory_format=torch.contiguous_format)


def _launch_fp8_gpu(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    layout: Fp8Layout,
) -> None:
    cols = int(layout.cols)
    rows_per_slot = int(layout.rows)
    num_slots = int(layout.num_slots)
    tile_cols, num_warps = select_row_tile_config(cols)
    tiles_per_row = runtime.cdiv(cols, tile_cols)
    q_slot_stride = 0 if qdata.ndim == 2 else int(qdata.stride(0))
    s_slot_stride = 0 if (qdata.ndim == 2 or layout.is_global_scalar) else int(scale.stride(0))
    s_row_stride = 0 if layout.scale_m == 1 else int(layout.scale_k)
    block_k = int(layout.block_k)
    block_k_shift = (
        block_k.bit_length() - 1
        if (layout.scale_k > 1 and block_k > 0 and (block_k & (block_k - 1)) == 0)
        else -1
    )
    q_u8 = qdata.view(torch.uint8)
    target = AcceleratorTarget.from_device(qdata.device)
    fence_opts = lds_only_fence_options(target)
    with device_context(qdata.device):
        for s0 in range(0, num_slots, MAX_GRID_DIM_Y):
            s1 = min(s0 + MAX_GRID_DIM_Y, num_slots)
            fp8_dequantize_kernel[(rows_per_slot, tiles_per_row, s1 - s0)](
                q_u8 if s0 == 0 else q_u8[s0:s1],
                scale if (s0 == 0 or layout.is_global_scalar) else scale[s0:s1],
                out if s0 == 0 else out[s0:s1],
                rows_per_slot,
                cols,
                q_slot_stride,
                s_slot_stride,
                s_row_stride,
                int(layout.block_m),
                block_k,
                tile_cols=tile_cols,
                is_e5m2=(qdata.dtype is torch.float8_e5m2),
                unit_scale_k=(layout.scale_k == 1),
                block_k_shift=block_k_shift,
                native_fp8=target.supports_native_fp8_cvt,
                num_warps=num_warps,
                **fence_opts,
            )


def dequantize_fp8_into(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    *,
    block_shape: tuple[int, int] | None,
) -> None:
    """Dequantize an FP8 weight in place into contiguous ``out`` (0 B GPU scratch)."""
    layout = resolve_fp8_layout(tuple(qdata.shape), tuple(scale.shape), block_shape=block_shape)
    if is_fake_or_compiling((qdata, scale, out)):
        q3 = qdata.unsqueeze(0) if qdata.ndim == 2 else qdata
        s3 = scale.reshape(layout.scale_slots, layout.scale_m, layout.scale_k)
        repeat_m = layout.scale_m > 1 and layout.block_m > 1
        repeat_k = layout.scale_k > 1 and layout.block_k > 1
        decoded = _decode_fp8_slice(
            q3,
            s3,
            block_m=int(layout.block_m) if repeat_m else 1,
            block_k=int(layout.block_k) if repeat_k else 1,
            repeat_m=repeat_m,
            repeat_k=repeat_k,
            output_dtype=out.dtype,
        )
        out.copy_(decoded.squeeze(0) if out.ndim == 2 else decoded)
        return

    if qdata.device.type == "cuda":
        if not runtime.supports_device(qdata.device):
            raise ValueError(
                "FP8 GPU dequantization requires a supported Triton accelerator, "
                f"got {qdata.device}"
            )
        _launch_fp8_gpu(qdata, scale, out, layout)
        return

    q3 = qdata.unsqueeze(0) if qdata.ndim == 2 else qdata
    s3 = scale.reshape(layout.scale_slots, layout.scale_m, layout.scale_k)
    o3 = out.unsqueeze(0) if out.ndim == 2 else out
    num_slots, rows, cols = int(o3.shape[0]), int(o3.shape[1]), int(o3.shape[2])
    bm = rows if layout.scale_m == 1 else int(layout.block_m)
    bk = cols if layout.scale_k == 1 else int(layout.block_k)
    raw_chunk_rows = max(1, _CPU_DEQUANT_CHUNK_ELEMENTS // cols)
    full_end = (rows // bm) * bm
    step = (raw_chunk_rows // bm) * bm
    repeat_k = layout.scale_k > 1 and bk > 1

    for s in range(num_slots):
        s_slot = 0 if layout.scale_slots == 1 else s
        r0 = 0
        while r0 < rows:
            if step > 0:
                r1 = min(r0 + step, full_end) if r0 < full_end else rows
            else:
                r1 = min(r0 + raw_chunk_rows, ((r0 // bm) + 1) * bm, rows)
            t0, t1 = r0 // bm, math.ceil(r1 / bm)
            s_chunk = s3[s_slot : s_slot + 1, t0:t1, :]
            decoded = _decode_fp8_slice(
                q3[s : s + 1, r0:r1, :],
                s_chunk,
                block_m=bm,
                block_k=bk,
                repeat_m=(t1 - t0 > 1 and bm > 1),
                repeat_k=repeat_k,
                output_dtype=out.dtype,
            )
            o3[s, r0:r1, :].copy_(decoded.squeeze(0))
            r0 = r1


__all__ = ["dequantize_fp8_into"]
