"""Shared FP8 Triton device decoding primitives (E4M3FN and E5M2)."""

# Triton's JIT DSL types are not fully represented in its Python typing surface.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def decode_fp8_f32(raw_u8, is_e5m2: tl.constexpr, native_fp8: tl.constexpr = False):
    """Decode raw ``uint8`` FP8 bytes (E4M3FN or E5M2) into IEEE-754 ``float32``.

    E5M2 always uses Triton's native ``tl.float8e5`` cast (hardware ``cvt.rn.f16x2.e5m2x2``
    on Ada/Blackwell; single shift + ``f16 -> f32`` on Ampere and RDNA4). E4M3FN uses native
    ``tl.float8e4nv`` when ``native_fp8=True`` (Ada/Blackwell) and a compact bit-exact
    decoder otherwise (Ampere lacks FP8; RDNA4 has WMMA-only FP8 whose Triton emulation is
    slower than direct bit-decode).
    """
    if is_e5m2:
        return raw_u8.to(tl.float8e5, bitcast=True).to(tl.float32)
    if native_fp8:
        return raw_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    u32 = raw_u8.to(tl.uint32)
    sign_f32 = (u32 & 0x80) << 24
    abs_u32 = u32 & 0x7F
    normal_bits = sign_f32 | ((abs_u32 << 20) + 0x3C000000)
    sub_val = abs_u32.to(tl.float32) * tl.full([], 2.0**-9, tl.float32)
    sub_bits = sign_f32 | sub_val.to(tl.uint32, bitcast=True)
    bits = tl.where(
        abs_u32 == 0x7F,
        tl.cast(0x7FC00000, tl.uint32),
        tl.where(abs_u32 < 8, sub_bits, normal_bits),
    )
    return bits.to(tl.float32, bitcast=True)


__all__ = ["decode_fp8_f32"]
