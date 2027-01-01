"""Pure Triton FP8 (E4M3FN / E5M2 + scalar/per-row/blockwise float scale) dequantization kernel."""

# Triton's JIT DSL and constexpr arguments are not fully represented in its Python typing surface.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportInvalidTypeForm=false, reportOperatorIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.fp8 import decode_fp8_f32


@triton.jit(
    do_not_specialize=[
        "rows_per_slot",
        "s_slot_stride",
        "s_row_stride",
        "block_m",
        "block_k",
    ]
)
def fp8_dequantize_kernel(
    qdata_ptr,
    scale_ptr,
    output_ptr,
    rows_per_slot: tl.int64,
    cols: tl.int64,
    q_slot_stride: tl.int64,
    s_slot_stride: tl.int64,
    s_row_stride: tl.int64,
    block_m: tl.int64,
    block_k: tl.int64,
    tile_cols: tl.constexpr,
    is_e5m2: tl.constexpr,
    unit_scale_k: tl.constexpr,
    block_k_shift: tl.constexpr = -1,
    native_fp8: tl.constexpr = False,
):
    """Dequantize 2-D or 3-D (including outer-strided) FP8 weights directly into ``output``."""
    row_in_slot = tl.program_id(0).to(tl.int64)
    tile_in_row = tl.program_id(1).to(tl.int64)
    slot = tl.program_id(2).to(tl.int64)
    flat_row = slot * rows_per_slot + row_in_slot

    col_base = tile_in_row * tile_cols
    offs = tl.arange(0, tile_cols)
    col_mask = col_base + offs < cols
    q_base = qdata_ptr + slot * q_slot_stride + row_in_slot * cols + col_base
    raw_u8 = tl.load(q_base + offs, mask=col_mask, other=0)
    q_vals = decode_fp8_f32(raw_u8, is_e5m2=is_e5m2, native_fp8=native_fp8)

    s_row = row_in_slot // block_m
    s_base = slot * s_slot_stride + s_row * s_row_stride
    if unit_scale_k:
        scale_f32 = tl.load(scale_ptr + s_base).to(tl.float32)
    else:
        col_ids_u32 = col_base.to(tl.uint32) + offs.to(tl.uint32)
        if block_k_shift >= 0:
            s_cols = (col_ids_u32 >> block_k_shift).to(tl.int32)
        else:
            s_cols = (col_ids_u32 // block_k.to(tl.uint32)).to(tl.int32)
        scale_f32 = tl.load(scale_ptr + s_base + s_cols, mask=col_mask, other=1.0).to(tl.float32)

    out_vals = (q_vals * scale_f32).to(output_ptr.dtype.element_ty)
    tl.store(output_ptr + flat_row * cols + col_base + offs, out_vals, mask=col_mask)


__all__ = ["fp8_dequantize_kernel"]
