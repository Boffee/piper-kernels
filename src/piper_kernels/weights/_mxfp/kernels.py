"""Pure Triton OCP MXFP4 (E2M1 + UE8M0) and MXFP8 (FP8 + UE8M0) dequantization kernel."""

# Triton's JIT DSL and constexpr arguments are not fully represented in its Python typing surface.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportInvalidTypeForm=false, reportOperatorIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.fp8 import decode_fp8_f32

MXFP_FORMAT_E2M1 = 0
MXFP_FORMAT_E4M3FN = 1
MXFP_FORMAT_E5M2 = 2


@triton.jit
def _decode_ue8m0_f32(scale_u8):
    """Decode OCP UE8M0 byte exponent to exact IEEE-754 FP32 (0 -> 2^-127, 0xFF -> quiet NaN)."""
    exp_u32 = scale_u8.to(tl.uint32)
    bits = tl.where(
        exp_u32 == 0,
        tl.full((), 0x00400000, tl.uint32),
        tl.where(exp_u32 == 0xFF, tl.full((), 0x7FC00000, tl.uint32), exp_u32 << 23),
    )
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _decode_e2m1_f32(nibble_u32):
    """Decode 4-bit OCP E2M1 code to exact IEEE-754 FP32 (preserving -0.0 for code 0x8)."""
    sign = (nibble_u32 & 8) << 28
    mag = nibble_u32 & 7
    mag_bits = tl.where(
        mag == 0,
        tl.full((), 0, tl.uint32),
        tl.where(mag == 1, tl.full((), 0x3F000000, tl.uint32), 0x3F000000 + (mag << 22)),
    )
    return (sign | mag_bits).to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["s_row_width", "rows_per_slot", "tiles_per_row", "s_slot_stride"])
def mxfp_dequantize_kernel(
    qdata_ptr,
    scale_ptr,
    output_ptr,
    s_row_width: tl.int64,
    rows_per_slot: tl.int64,
    tiles_per_row: tl.int64,
    q_slot_stride: tl.int64,
    s_slot_stride: tl.int64,
    tile_blocks: tl.constexpr,
    format_code: tl.constexpr,
    native_fp8: tl.constexpr = False,
    pair_aligned: tl.constexpr = True,
):
    """Dequantize 2-D or 3-D (including outer-strided slabs) OCP MXFP4/MXFP8 into ``output``."""
    pid = tl.program_id(0).to(tl.uint32)
    tiles_u32 = tiles_per_row.to(tl.uint32)
    flat_row_u32 = pid // tiles_u32
    tile_in_row = (pid - flat_row_u32 * tiles_u32).to(tl.int64)
    rows_u32 = rows_per_slot.to(tl.uint32)
    slot_u32 = flat_row_u32 // rows_u32
    row_in_slot = (flat_row_u32 - slot_u32 * rows_u32).to(tl.int64)
    slot = slot_u32.to(tl.int64)
    flat_row = flat_row_u32.to(tl.int64)

    is_mxfp4: tl.constexpr = format_code == 0
    bytes_per_blk: tl.constexpr = 16 if is_mxfp4 else 32
    tile_cols: tl.constexpr = tile_blocks * 32
    q_row_off = slot * q_slot_stride + row_in_slot * (s_row_width * bytes_per_blk)
    s_row_off = slot * s_slot_stride + row_in_slot * s_row_width
    tile_blk_base = tile_in_row * tile_blocks

    if is_mxfp4:
        half_cols: tl.constexpr = tile_blocks * 16
        byte_base = tile_in_row * half_cols
        byte_offs = tl.arange(0, half_cols)
        byte_mask = byte_base + byte_offs < s_row_width * 16
        raw_u8 = tl.load(qdata_ptr + q_row_off + byte_base + byte_offs, mask=byte_mask, other=0)
        scale_u8 = tl.load(
            scale_ptr + s_row_off + tile_blk_base + (byte_offs >> 4),
            mask=byte_mask,
            other=127,
        )
        scale_f32 = _decode_ue8m0_f32(scale_u8)
        packed = raw_u8.to(tl.uint32)
        lo_f32 = _decode_e2m1_f32(packed & 0xF) * scale_f32
        hi_f32 = _decode_e2m1_f32((packed >> 4) & 0xF) * scale_f32
        out_dtype: tl.constexpr = output_ptr.dtype.element_ty
        if pair_aligned:
            out_pair_off = flat_row * (s_row_width * 16) + byte_base
            # Pack each decoded (lo, hi) pair into one wider element (u32 for 16-bit, u64 for fp32)
            # so contiguous 1-D stores stay purely in registers with 0 B shared memory / LDS.
            if out_dtype == tl.float32:
                lo_u = lo_f32.to(tl.uint32, bitcast=True).to(tl.uint64)
                hi_u = hi_f32.to(tl.uint32, bitcast=True).to(tl.uint64)
                out_u64 = tl.cast(output_ptr, tl.pointer_type(tl.uint64), bitcast=True)
                tl.store(out_u64 + out_pair_off + byte_offs, lo_u | (hi_u << 32), mask=byte_mask)
            else:
                lo_u = lo_f32.to(out_dtype).to(tl.uint16, bitcast=True).to(tl.uint32)
                hi_u = hi_f32.to(out_dtype).to(tl.uint16, bitcast=True).to(tl.uint32)
                out_u32 = tl.cast(output_ptr, tl.pointer_type(tl.uint32), bitcast=True)
                tl.store(out_u32 + out_pair_off + byte_offs, lo_u | (hi_u << 16), mask=byte_mask)
        else:
            out_elem_off = flat_row * (s_row_width * 32) + byte_base * 2 + byte_offs * 2
            tl.store(output_ptr + out_elem_off, lo_f32.to(out_dtype), mask=byte_mask)
            tl.store(output_ptr + out_elem_off + 1, hi_f32.to(out_dtype), mask=byte_mask)
    else:
        out_row_width = s_row_width * 32
        col_base = tile_in_row * tile_cols
        offs = tl.arange(0, tile_cols)
        col_mask = col_base + offs < out_row_width
        raw_u8 = tl.load(qdata_ptr + q_row_off + col_base + offs, mask=col_mask, other=0)
        scale_u8 = tl.load(
            scale_ptr + s_row_off + tile_blk_base + (offs >> 5),
            mask=col_mask,
            other=127,
        )
        values = decode_fp8_f32(
            raw_u8, is_e5m2=(format_code == 2), native_fp8=native_fp8
        ) * _decode_ue8m0_f32(scale_u8)
        tl.store(
            output_ptr + flat_row * out_row_width + col_base + offs,
            values.to(output_ptr.dtype.element_ty),
            mask=col_mask,
        )


__all__ = [
    "MXFP_FORMAT_E2M1",
    "MXFP_FORMAT_E4M3FN",
    "MXFP_FORMAT_E5M2",
    "mxfp_dequantize_kernel",
]
