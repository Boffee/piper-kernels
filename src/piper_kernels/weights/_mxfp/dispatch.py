"""Host launcher and bounded-chunk CPU/compile dequantization for OCP MXFP4 and MXFP8."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch

from piper_kernels._triton import runtime
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import select_row_tile_config
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import MAX_GRID_DIM_Y, AcceleratorTarget
from piper_kernels._validation import autocast_disabled, is_fake_or_compiling

from .kernels import (
    MXFP_FORMAT_E2M1,
    MXFP_FORMAT_E4M3FN,
    MXFP_FORMAT_E5M2,
    mxfp_dequantize_kernel,
)
from .validation import MXFP_BLOCK_SIZE, UE8M0_NAN_CODE

_CPU_DEQUANT_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _decode_ue8m0_torch(scale: torch.Tensor) -> torch.Tensor:
    exp = (scale.view(torch.uint8) if scale.dtype is torch.float8_e8m0fnu else scale).to(
        torch.int32
    )
    bits = torch.where(
        exp == 0,
        0x00400000,
        torch.where(exp == UE8M0_NAN_CODE, 0x7FC00000, exp << 23),
    )
    return bits.to(torch.int32).view(torch.float32)


def _decode_e2m1_torch(qdata: torch.Tensor) -> torch.Tensor:
    packed = qdata.to(torch.int32)
    nibbles = torch.stack((packed & 0xF, (packed >> 4) & 0xF), dim=-1)
    mag = nibbles & 7
    mag_bits = torch.where(
        mag == 0,
        0,
        torch.where(mag == 1, 0x3F000000, 0x3F000000 + (mag << 22)),
    )
    vals = mag_bits.to(torch.int32).view(torch.float32)
    return torch.where((nibbles & 8) != 0, -vals, vals).flatten(-2)


def _decode_mxfp_chunk(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    is_mxfp4: bool,
) -> torch.Tensor:
    with autocast_disabled(qdata.device):
        values = _decode_e2m1_torch(qdata) if is_mxfp4 else qdata.to(torch.float32)
        scale_f32 = _decode_ue8m0_torch(scale).unsqueeze(-1)
        scaled = values.unflatten(-1, (-1, MXFP_BLOCK_SIZE)) * scale_f32
        return scaled.flatten(-2).to(dtype=output_dtype, memory_format=torch.contiguous_format)


def _launch_mxfp_gpu(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    *,
    is_mxfp4: bool,
) -> None:
    s_row_width = int(scale.shape[-1])
    tile_cols, num_warps = select_row_tile_config(s_row_width * MXFP_BLOCK_SIZE)
    tile_blocks = tile_cols // MXFP_BLOCK_SIZE
    tiles_per_row = runtime.cdiv(s_row_width, tile_blocks)
    if qdata.ndim == 2:
        num_slots = 1
        rows_per_slot = int(qdata.shape[0])
        q_slot_stride = 0
        s_slot_stride = 0
    else:
        num_slots, rows_per_slot = int(qdata.shape[0]), int(qdata.shape[1])
        q_slot_stride = int(qdata.stride(0))
        s_slot_stride = int(scale.stride(0))
    scale_u8 = scale.view(torch.uint8) if scale.dtype is torch.float8_e8m0fnu else scale
    format_code = (
        MXFP_FORMAT_E2M1
        if is_mxfp4
        else (MXFP_FORMAT_E5M2 if qdata.dtype is torch.float8_e5m2 else MXFP_FORMAT_E4M3FN)
    )
    q_src = qdata if is_mxfp4 else qdata.view(torch.uint8)
    pair_aligned = (not is_mxfp4) or (out.data_ptr() % (2 * out.element_size()) == 0)
    target = AcceleratorTarget.from_device(qdata.device)
    fence_opts = lds_only_fence_options(target)
    with device_context(qdata.device):
        for s0 in range(0, num_slots, MAX_GRID_DIM_Y):
            s1 = min(s0 + MAX_GRID_DIM_Y, num_slots)
            mxfp_dequantize_kernel[(rows_per_slot, tiles_per_row, s1 - s0)](
                q_src if s0 == 0 else q_src[s0:s1],
                scale_u8 if s0 == 0 else scale_u8[s0:s1],
                out if s0 == 0 else out[s0:s1],
                s_row_width,
                rows_per_slot,
                q_slot_stride,
                s_slot_stride,
                tile_blocks=tile_blocks,
                format_code=format_code,
                native_fp8=target.supports_native_fp8_cvt,
                pair_aligned=pair_aligned,
                num_warps=num_warps,
                **fence_opts,
            )


def dequantize_mxfp_into(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    *,
    is_mxfp4: bool,
) -> None:
    """Dequantize OCP MXFP4 or MXFP8 storage in place into contiguous ``out`` (0 B GPU scratch)."""
    if is_fake_or_compiling((qdata, scale, out)):
        out.copy_(_decode_mxfp_chunk(qdata, scale, out.dtype, is_mxfp4=is_mxfp4))
        return
    if qdata.device.type == "cuda":
        if not runtime.supports_device(qdata.device):
            fmt = "MXFP4" if is_mxfp4 else "MXFP8"
            raise ValueError(
                f"{fmt} GPU dequantization requires a supported Triton accelerator, "
                f"got {qdata.device}"
            )
        _launch_mxfp_gpu(qdata, scale, out, is_mxfp4=is_mxfp4)
        return

    q3 = qdata.unsqueeze(0) if qdata.ndim == 2 else qdata
    s3 = scale.unsqueeze(0) if scale.ndim == 2 else scale
    o3 = out.unsqueeze(0) if out.ndim == 2 else out
    num_slots, rows, cols = int(o3.shape[0]), int(o3.shape[1]), int(o3.shape[2])
    chunk_rows = max(1, _CPU_DEQUANT_CHUNK_ELEMENTS // cols)
    for s in range(num_slots):
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            o3[s, r0:r1].copy_(
                _decode_mxfp_chunk(q3[s, r0:r1], s3[s, r0:r1], out.dtype, is_mxfp4=is_mxfp4)
            )


__all__ = ["dequantize_mxfp_into"]
