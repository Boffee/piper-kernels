"""NVIDIA PTX byte-sum and bitfield ISA primitives for little-endian Trellis decoding."""

# Triton/Gluon's JIT decorator and inline PTX intrinsic signatures are not fully typed.
# ruff: noqa: ANN001, ANN202
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .._layout import CODE_OFFSET, LCG_INCREMENT, LCG_MULTIPLIER, UE4M4_BIAS

if LCG_INCREMENT != 0 or LCG_MULTIPLIER != 0x009E3779 or CODE_OFFSET != 510:
    raise AssertionError(
        f"NVIDIA PTX dp4a ISA hardcodes A=0x009E3779, B=0, offset=510; "
        f"got A={LCG_MULTIPLIER:#x}, B={LCG_INCREMENT}, offset={CODE_OFFSET}"
    )

_UE4M4_EXP_OFFSET = gl.constexpr((127 - UE4M4_BIAS) << 23)


@triton.jit
def dp4a_lcg_numerator_i32(x: tl.tensor) -> tl.tensor:
    """Sum the four unsigned bytes of ``x`` minus 510 via NVIDIA ``dp4a.s32.u32``."""
    return tl.inline_asm_elementwise(
        asm="dp4a.s32.u32 $0, 0x01010101, $1, -510;",
        constraints="=r,r",
        args=[x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def packed32_dp4a_4_numerators_i32(
    w0: tl.tensor,
    w1: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
    d2: tl.tensor,
    d3: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Extract 4 consecutive 16-bit states from ``w0, w1`` and decode dp4a numerators.

    Requires ``d3 = sb3 - sb0 <= 16``, which holds whenever ``block_bits <= 5 * block_size``.
    """
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    d2_b = d2.to(tl.uint32) + zero_u
    d3_b = d3.to(tl.uint32) + zero_u
    return tl.inline_asm_elementwise(
        asm=(
            "shf.r.clamp.b32 $0, $4, $5, $6;\n\t"
            "bfe.u32 $1, $0, $7, 16;\n\t"
            "bfe.u32 $2, $0, $8, 16;\n\t"
            "bfe.u32 $3, $0, $9, 16;\n\t"
            "and.b32 $0, $0, 0xffff;\n\t"
            "mul.lo.u32 $0, $0, 0x009e3779;\n\t"
            "mul.lo.u32 $1, $1, 0x009e3779;\n\t"
            "mul.lo.u32 $2, $2, 0x009e3779;\n\t"
            "mul.lo.u32 $3, $3, 0x009e3779;\n\t"
            "dp4a.s32.u32 $0, 0x01010101, $0, -510;\n\t"
            "dp4a.s32.u32 $1, 0x01010101, $1, -510;\n\t"
            "dp4a.s32.u32 $2, 0x01010101, $2, -510;\n\t"
            "dp4a.s32.u32 $3, 0x01010101, $3, -510;"
        ),
        constraints="=&r,=&r,=&r,=&r,r,r,r,r,r,r",
        args=[w0.to(tl.uint32), w1.to(tl.uint32), rel0_b, d1_b, d2_b, d3_b],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_decode_ue4m4(code):
    """Decode unsigned E4M4 (bias 15) scale bytes into exact finite FP32 multipliers."""
    c = code.to(gl.uint32)
    bits = (c << 19) + _UE4M4_EXP_OFFSET
    val = bits.to(gl.float32, bitcast=True)
    return gl.where(c == 0, 0.0, val)


_PTX_LCG_ROUND_PACK_TAIL = gl.constexpr("""
            mul.lo.u32 $0, $0, 0x009e3779;
            mul.lo.u32 $1, $1, 0x009e3779;
            mul.lo.u32 $2, $2, 0x009e3779;
            mul.lo.u32 $3, $3, 0x009e3779;
            dp4a.u32.u32 $0, 0x01010101, $0, 0x4b3ffe02;
            dp4a.u32.u32 $1, 0x01010101, $1, 0x4b3ffe02;
            dp4a.u32.u32 $2, 0x01010101, $2, 0x4b3ffe02;
            dp4a.u32.u32 $3, 0x01010101, $3, 0x4b3ffe02;
            mov.b32 f0, $0;
            mov.b32 f1, $1;
            mov.b32 f2, $2;
            mov.b32 f3, $3;
            fma.rn.f32 f0, f0, $10, cb;
            fma.rn.f32 f1, f1, $10, cb;
            fma.rn.f32 f2, f2, $10, cb;
            fma.rn.f32 f3, f3, $10, cb;
            max.f32 f0, f0, 0f4B3FFF81;
            max.f32 f1, f1, 0f4B3FFF81;
            max.f32 f2, f2, 0f4B3FFF81;
            max.f32 f3, f3, 0f4B3FFF81;
            min.f32 f0, f0, 0f4B40007F;
            min.f32 f1, f1, 0f4B40007F;
            min.f32 f2, f2, 0f4B40007F;
            min.f32 f3, f3, 0f4B40007F;
            mov.b32 $0, f0;
            mov.b32 $1, f1;
            mov.b32 $2, f2;
            mov.b32 $3, f3;
            prmt.b32 $0, $0, $1, 0x0040;
            prmt.b32 $2, $2, $3, 0x0040;
            prmt.b32 $0, $0, $2, 0x5410;""")


@gluon.jit
def ptx_shfl_decode_4_and_pack_u32_fast(
    w_lane, fw_rel, rel0, d1, d2, d3, b_sc, shfl_c: gl.constexpr
):
    """Shuffle ``(w0, w1)`` across the lane segment, decode 4 LE states, and pack INT8."""
    # Inline c_bias = 12582912.0 - 12582912.0 * b_sc (exact in FP32, <=5 mantissa bits), then
    # dp4a sums bytes + (0x4b400000 - 510) and one FMA multiplies + RNE-rounds without XU/CVT.
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm=f"""
        {{
            .reg .u32 w0, w1, idx1;
            .reg .f32 f0, f1, f2, f3, cb;
            fma.rn.f32 cb, $10, 0fCB400000, 0f4B400000;
            add.u32 idx1, $5, 1;
            shfl.sync.idx.b32 w0, $4, $5, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w1, $4, idx1, {shfl_c}, 0xffffffff;
            shf.r.clamp.b32 $0, w0, w1, $6;
            shr.u32 $1, $0, $7;
            shr.u32 $2, $0, $8;
            shr.u32 $3, $0, $9;
            and.b32 $0, $0, 0xffff;
            and.b32 $1, $1, 0xffff;
            and.b32 $2, $2, 0xffff;
            and.b32 $3, $3, 0xffff;{_PTX_LCG_ROUND_PACK_TAIL}
        }}
        """,
        constraints="=&r,=&r,=&r,=&r,r,r,r,r,r,r,f",
        args=[w_lane, fw_rel, rel0, d1, d2, d3, b_sc],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def ptx_shfl_decode_4_and_pack_u32_wide(
    w_lane, fw_rel, rel0, a1, a2, a3, b_sc, shfl_c: gl.constexpr
):
    """Shuffle ``(w0, w1, w2)`` across the lane segment for >5 bpw, decode, and pack INT8."""
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm=f"""
        {{
            .reg .u32 w0, w1, w2, idx1, idx2, lo1, hi1, sh1;
            .reg .pred p1, p2, p3;
            .reg .f32 f0, f1, f2, f3, cb;
            fma.rn.f32 cb, $10, 0fCB400000, 0f4B400000;
            add.u32 idx1, $5, 1;
            add.u32 idx2, $5, 2;
            shfl.sync.idx.b32 w0, $4, $5, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w1, $4, idx1, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w2, $4, idx2, {shfl_c}, 0xffffffff;
            shf.r.clamp.b32 $0, w0, w1, $6;
            and.b32 $0, $0, 0xffff;
            setp.lt.u32 p1, $7, 32;
            selp.u32 lo1, w0, w1, p1;
            selp.u32 hi1, w1, w2, p1;
            and.b32 sh1, $7, 31;
            shf.r.clamp.b32 $1, lo1, hi1, sh1;
            and.b32 $1, $1, 0xffff;
            setp.lt.u32 p2, $8, 32;
            selp.u32 lo1, w0, w1, p2;
            selp.u32 hi1, w1, w2, p2;
            and.b32 sh1, $8, 31;
            shf.r.clamp.b32 $2, lo1, hi1, sh1;
            and.b32 $2, $2, 0xffff;
            setp.lt.u32 p3, $9, 32;
            selp.u32 lo1, w0, w1, p3;
            selp.u32 hi1, w1, w2, p3;
            and.b32 sh1, $9, 31;
            shf.r.clamp.b32 $3, lo1, hi1, sh1;
            and.b32 $3, $3, 0xffff;{_PTX_LCG_ROUND_PACK_TAIL}
        }}
        """,
        constraints="=&r,=&r,=&r,=&r,r,r,r,r,r,r,f",
        args=[w_lane, fw_rel, rel0, a1, a2, a3, b_sc],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


__all__ = [
    "dp4a_lcg_numerator_i32",
    "gluon_decode_ue4m4",
    "packed32_dp4a_4_numerators_i32",
    "ptx_shfl_decode_4_and_pack_u32_fast",
    "ptx_shfl_decode_4_and_pack_u32_wide",
]
