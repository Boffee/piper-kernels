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


@gluon.jit
def gluon_subtile_meta_shfl(
    sub,
    g_u32,
    step_bits,
    num_wide_steps,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    needs_w2: gl.constexpr,
    k_offset: gl.constexpr = 0,
):
    """Compute warp-segmented bitstream word offsets and bit shifts for one K sub-tile."""
    base_elem = sub * block_k + k_offset
    s0 = base_elem + g_u32 * 4
    sbit0 = step_bits * s0 + ((s0 + 1) * num_wide_steps) // block_size
    sbit1 = step_bits * (s0 + 1) + ((s0 + 2) * num_wide_steps) // block_size
    sbit2 = step_bits * (s0 + 2) + ((s0 + 3) * num_wide_steps) // block_size
    sbit3 = step_bits * (s0 + 3) + ((s0 + 4) * num_wide_steps) // block_size
    fw = sbit0 >> 5
    w_min = (step_bits * base_elem + ((base_elem + 1) * num_wide_steps) // block_size) >> 5
    last_s = base_elem + block_k - 1
    w_max = ((step_bits * last_s + ((last_s + 1) * num_wide_steps) // block_size) + 15) >> 5
    word_off = gl.minimum(w_min + g_u32, w_max)
    bit_bias = -(fw << 5)
    fw_rel = (fw - w_min).to(gl.uint32)
    rel0 = (sbit0 + bit_bias).to(gl.uint32)
    if not needs_w2:
        a1 = (sbit1 - sbit0).to(gl.uint32)
        a2 = (sbit2 - sbit0).to(gl.uint32)
        a3 = (sbit3 - sbit0).to(gl.uint32)
    else:
        a1 = (sbit1 + bit_bias).to(gl.uint32)
        a2 = (sbit2 + bit_bias).to(gl.uint32)
        a3 = (sbit3 + bit_bias).to(gl.uint32)
    return word_off, fw_rel, rel0, a1, a2, a3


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


_PTX_F16X2_PACK_UNBIAS_TAIL = gl.constexpr("""
            mul.lo.u32 s0, s0, 0x009e3779;
            mul.lo.u32 s1, s1, 0x009e3779;
            mul.lo.u32 s2, s2, 0x009e3779;
            mul.lo.u32 s3, s3, 0x009e3779;
            dp4a.u32.u32 s0, 0x01010101, s0, 0x6400;
            dp4a.u32.u32 s1, 0x01010101, s1, 0x6400;
            dp4a.u32.u32 s2, 0x01010101, s2, 0x6400;
            dp4a.u32.u32 s3, 0x01010101, s3, 0x6400;
            prmt.b32 $0, s0, s1, 0x5410;
            prmt.b32 $1, s2, s3, 0x5410;
            mov.b32 h01, $0;
            mov.b32 h23, $1;
            mov.b32 hnb, 0xe5fee5fe;
            add.rn.f16x2 h01, h01, hnb;
            add.rn.f16x2 h23, h23, hnb;
            mov.b32 $0, h01;
            mov.b32 $1, h23;""")


@gluon.jit
def ptx_shfl_decode_4_f16x2_fast(w_lane, fw_rel, rel0, d1, d2, d3, shfl_c: gl.constexpr):
    """Shuffle ``(w0, w1)``, decode 4 LE states, and unpack unbiased ``fp16x2`` pairs."""
    # dp4a adds 0x6400 (fp16 1024.0) so integers in [-510, 510] stay exact after adding -1534.0.
    w01, w23 = gl.inline_asm_elementwise(
        asm=f"""
        {{
            .reg .u32 w0, w1, idx1, s0, s1, s2, s3;
            .reg .f16x2 h01, h23, hnb;
            add.u32 idx1, $3, 1;
            shfl.sync.idx.b32 w0, $2, $3, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w1, $2, idx1, {shfl_c}, 0xffffffff;
            shf.r.clamp.b32 s0, w0, w1, $4;
            shr.u32 s1, s0, $5;
            shr.u32 s2, s0, $6;
            shr.u32 s3, s0, $7;
            and.b32 s0, s0, 0xffff;
            and.b32 s1, s1, 0xffff;
            and.b32 s2, s2, 0xffff;
            and.b32 s3, s3, 0xffff;{_PTX_F16X2_PACK_UNBIAS_TAIL}
        }}
        """,
        constraints="=&r,=&r,r,r,r,r,r,r",
        args=[w_lane, fw_rel, rel0, d1, d2, d3],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return w01, w23


@gluon.jit
def ptx_shfl_decode_4_f16x2_wide(w_lane, fw_rel, rel0, a1, a2, a3, shfl_c: gl.constexpr):
    """Shuffle ``(w0, w1, w2)`` for >5 bpw, decode 4 states, and unpack unbiased ``fp16x2``."""
    w01, w23 = gl.inline_asm_elementwise(
        asm=f"""
        {{
            .reg .u32 w0, w1, w2, idx1, idx2, lo1, hi1, sh1, s0, s1, s2, s3;
            .reg .pred p1, p2, p3;
            .reg .f16x2 h01, h23, hnb;
            add.u32 idx1, $3, 1;
            add.u32 idx2, $3, 2;
            shfl.sync.idx.b32 w0, $2, $3, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w1, $2, idx1, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w2, $2, idx2, {shfl_c}, 0xffffffff;
            shf.r.clamp.b32 s0, w0, w1, $4;
            and.b32 s0, s0, 0xffff;
            setp.lt.u32 p1, $5, 32;
            selp.u32 lo1, w0, w1, p1;
            selp.u32 hi1, w1, w2, p1;
            and.b32 sh1, $5, 31;
            shf.r.clamp.b32 s1, lo1, hi1, sh1;
            and.b32 s1, s1, 0xffff;
            setp.lt.u32 p2, $6, 32;
            selp.u32 lo1, w0, w1, p2;
            selp.u32 hi1, w1, w2, p2;
            and.b32 sh1, $6, 31;
            shf.r.clamp.b32 s2, lo1, hi1, sh1;
            and.b32 s2, s2, 0xffff;
            setp.lt.u32 p3, $7, 32;
            selp.u32 lo1, w0, w1, p3;
            selp.u32 hi1, w1, w2, p3;
            and.b32 sh1, $7, 31;
            shf.r.clamp.b32 s3, lo1, hi1, sh1;
            and.b32 s3, s3, 0xffff;{_PTX_F16X2_PACK_UNBIAS_TAIL}
        }}
        """,
        constraints="=&r,=&r,r,r,r,r,r,r",
        args=[w_lane, fw_rel, rel0, a1, a2, a3],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return w01, w23


@gluon.jit
def ptx_mul_fma_f16x2_x64(w01, w23, x64):
    """Unpack two ``fp16x2`` activations from ``x64`` and return ``w01*x01 + w23*x23``."""
    return gl.inline_asm_elementwise(
        asm="""
        {
            .reg .u32 x01, x23;
            .reg .f16x2 hw0, hw1, hx0, hx1, hd;
            mov.b64 {x01, x23}, $3;
            mov.b32 hw0, $1;
            mov.b32 hw1, $2;
            mov.b32 hx0, x01;
            mov.b32 hx1, x23;
            mul.rn.f16x2 hd, hw0, hx0;
            fma.rn.f16x2 hd, hw1, hx1, hd;
            mov.b32 $0, hd;
        }
        """,
        constraints="=r,r,r,l",
        args=[w01, w23, x64],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def ptx_fma2_f16x2_x64(w01, w23, x64, d_acc):
    """Accumulate ``w01*x01 + w23*x23 + d_acc`` in ``fp16x2`` from packed ``x64``."""
    return gl.inline_asm_elementwise(
        asm="""
        {
            .reg .u32 x01, x23;
            .reg .f16x2 hw0, hw1, hx0, hx1, hd;
            mov.b64 {x01, x23}, $3;
            mov.b32 hw0, $1;
            mov.b32 hw1, $2;
            mov.b32 hx0, x01;
            mov.b32 hx1, x23;
            mov.b32 hd, $4;
            fma.rn.f16x2 hd, hw0, hx0, hd;
            fma.rn.f16x2 hd, hw1, hx1, hd;
            mov.b32 $0, hd;
        }
        """,
        constraints="=r,r,r,l,r",
        args=[w01, w23, x64, d_acc],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def ptx_f16x2_to_f32_sum(d01):
    """Convert both lanes of a packed ``fp16x2`` pair to FP32 and add them."""
    return gl.inline_asm_elementwise(
        asm="""
        {
            .reg .b16 lo, hi;
            .reg .f32 f0, f1;
            mov.b32 {lo, hi}, $1;
            cvt.f32.f16 f0, lo;
            cvt.f32.f16 f1, hi;
            add.rn.f32 $0, f0, f1;
        }
        """,
        constraints="=f,r",
        args=[d01],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


__all__ = [
    "dp4a_lcg_numerator_i32",
    "gluon_decode_ue4m4",
    "gluon_subtile_meta_shfl",
    "packed32_dp4a_4_numerators_i32",
    "ptx_f16x2_to_f32_sum",
    "ptx_fma2_f16x2_x64",
    "ptx_mul_fma_f16x2_x64",
    "ptx_shfl_decode_4_and_pack_u32_fast",
    "ptx_shfl_decode_4_and_pack_u32_wide",
    "ptx_shfl_decode_4_f16x2_fast",
    "ptx_shfl_decode_4_f16x2_wide",
]
