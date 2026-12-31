"""Shared FP8 Triton device decoding primitives (E4M3FN and E5M2)."""

# Triton's JIT DSL types are not fully represented in its Python typing surface.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def decode_fp8_f32(raw_u8, is_e5m2: tl.constexpr):
    """Decode raw ``uint8`` FP8 bytes (E4M3FN or E5M2) into exact IEEE-754 ``float32``.

    Explicitly constructs IEEE-754 float32 bit patterns so decoding is bit-exact and portable
    across NVIDIA ``sm80``/``sm86``/``sm89``/``sm120``/``sm121`` and AMD ``gfx1200``/``gfx1201``.
    """
    u32 = raw_u8.to(tl.uint32)
    sign_f32 = (u32 & 0x80) << 24
    if is_e5m2:
        exp = (u32 >> 2) & 0x1F
        mant = u32 & 0x03
        normal_bits = sign_f32 | ((exp + 112) << 23) | (mant << 21)
        special_bits = sign_f32 | 0x7F800000 | (mant << 21)
        sub_val = mant.to(tl.float32) * tl.full([], 2.0**-16, tl.float32)
        sub_bits = sign_f32 | sub_val.to(tl.uint32, bitcast=True)
        bits = tl.where(exp == 0, sub_bits, tl.where(exp == 31, special_bits, normal_bits))
        return bits.to(tl.float32, bitcast=True)
    exp = (u32 >> 3) & 0x0F
    mant = u32 & 0x07
    is_nan = (exp == 15) & (mant == 7)
    normal_bits = sign_f32 | ((exp + 120) << 23) | (mant << 20)
    sub_val = mant.to(tl.float32) * tl.full([], 2.0**-9, tl.float32)
    sub_bits = sign_f32 | sub_val.to(tl.uint32, bitcast=True)
    bits = tl.where(
        is_nan, tl.cast(0x7FC00000, tl.uint32), tl.where(exp == 0, sub_bits, normal_bits)
    )
    return bits.to(tl.float32, bitcast=True)


__all__ = ["decode_fp8_f32"]
