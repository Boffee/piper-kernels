"""Pure Triton OCP MXFP4 (E2M1 + UE8M0) and MXFP8 (FP8 + UE8M0) dequantization kernel."""

# Triton's JIT DSL and constexpr arguments are not fully represented in its Python typing surface.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportInvalidTypeForm=false, reportOperatorIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import triton
import triton.language as tl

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


@triton.jit
def _decode_fp8_f32(raw_u8, is_e5m2: tl.constexpr):
    """Decode OCP FP8 (E4M3FN or E5M2) raw bytes to exact IEEE-754 FP32 on SM80+ and RDNA4."""
    b = raw_u8.to(tl.uint32)
    sign = (b & 0x80) << 24
    if is_e5m2:
        exp = (b >> 2) & 0x1F
        mant = b & 0x3
        sub = (mant.to(tl.float32) * (1.0 / 65536.0)).to(tl.uint32, bitcast=True)
        special = tl.where(
            mant == 0, tl.full((), 0x7F800000, tl.uint32), tl.full((), 0x7FC00000, tl.uint32)
        )
        normal = ((exp + 112) << 23) | (mant << 21)
        mag_bits = tl.where(exp == 0, sub, tl.where(exp == 31, special, normal))
    else:
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        sub = (mant.to(tl.float32) * (1.0 / 512.0)).to(tl.uint32, bitcast=True)
        normal = ((exp + 120) << 23) | (mant << 20)
        is_nan = (exp == 15) & (mant == 7)
        mag_bits = tl.where(
            exp == 0, sub, tl.where(is_nan, tl.full((), 0x7FC00000, tl.uint32), normal)
        )
    return (sign | mag_bits).to(tl.float32, bitcast=True)


@triton.jit(
    do_not_specialize=[
        "s_row_width",
        "rows_per_slot",
        "tiles_per_row",
        "q_slot_stride",
        "s_slot_stride",
    ]
)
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
):
    """Dequantize 2-D or 3-D (including outer-strided slabs) OCP MXFP4/MXFP8 into ``output``."""
    tile_id = tl.program_id(0).to(tl.int64)
    tile_in_row = tile_id % tiles_per_row
    flat_row = tile_id // tiles_per_row
    slot = flat_row // rows_per_slot
    row_in_slot = flat_row - slot * rows_per_slot

    is_mxfp4: tl.constexpr = format_code == 0
    bytes_per_blk: tl.constexpr = 16 if is_mxfp4 else 32
    out_row_width = s_row_width * 32
    q_row_off = slot * q_slot_stride + row_in_slot * (s_row_width * bytes_per_blk)
    s_row_off = slot * s_slot_stride + row_in_slot * s_row_width
    out_row_off = flat_row * out_row_width

    blk_ids = tile_in_row * tile_blocks + tl.arange(0, tile_blocks).to(tl.int64)
    blk_mask = blk_ids < s_row_width
    byte_in_blk = tl.arange(0, bytes_per_blk).to(tl.int64)
    raw_u8 = tl.load(
        qdata_ptr + q_row_off + blk_ids[:, None] * bytes_per_blk + byte_in_blk[None, :],
        mask=blk_mask[:, None],
        other=0,
    )
    scale_u8 = tl.load(scale_ptr + s_row_off + blk_ids, mask=blk_mask, other=127)
    scale_f32 = _decode_ue8m0_f32(scale_u8)[:, None]

    if is_mxfp4:
        packed = raw_u8.to(tl.uint32)
        lo = _decode_e2m1_f32(packed & 0xF) * scale_f32
        hi = _decode_e2m1_f32((packed >> 4) & 0xF) * scale_f32
        values = tl.reshape(tl.join(lo, hi), (tile_blocks * 32,))
    else:
        values = tl.reshape(
            _decode_fp8_f32(raw_u8, is_e5m2=(format_code == 2)) * scale_f32,
            (tile_blocks * 32,),
        )

    out_cols = tile_in_row * (tile_blocks * 32) + tl.arange(0, tile_blocks * 32).to(tl.int64)
    tl.store(
        output_ptr + out_row_off + out_cols,
        values.to(output_ptr.dtype.element_ty),
        mask=out_cols < out_row_width,
    )


__all__ = [
    "MXFP_FORMAT_E2M1",
    "MXFP_FORMAT_E4M3FN",
    "MXFP_FORMAT_E5M2",
    "mxfp_dequantize_kernel",
]
