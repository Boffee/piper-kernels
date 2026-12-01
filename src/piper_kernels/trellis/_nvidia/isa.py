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
    fw_rel = (fw - w_min).to(gl.uint32)
    rel0 = (sbit0 - (fw << 5)).to(gl.uint32)
    d1 = (sbit1 - sbit0).to(gl.uint32)
    d2 = (sbit2 - sbit0).to(gl.uint32)
    d3 = (sbit3 - sbit0).to(gl.uint32)
    return word_off, fw_rel, rel0, d1, d2, d3


@gluon.jit
def gluon_pack_subtile_meta_shfl(
    sub: gl.constexpr,
    g_u32,
    step_bits,
    num_wide_steps,
    bit_align,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    k_offset: gl.constexpr = 0,
):
    """Pack per-row subtile decode metadata into 31 bits of one ``uint32`` register.

    Layout: ``rel0[0..4] | fw_rel[5..9] | d1[10..14] | d2[15..19] | d3[20..24] |
    word_off[25..30]``. Placing each 5-bit field on a 5-bit boundary lets
    ``shf.r.wrap.b32`` and ``shfl.sync.idx.b32`` consume shifted fields directly
    without ``bfe.u32`` masking. Covers ``block_size`` in ``(64, 128, 192, 256)``,
    rates up to 6 bpw, and arbitrary byte alignments ``bit_align`` in ``{0, 8, 16, 24}``.
    """
    base_elem: gl.constexpr = sub * block_k + k_offset
    s0 = base_elem + g_u32[None, :] * 4
    sb = step_bits[:, None]
    nw = num_wide_steps[:, None]
    raw0 = sb * s0 + ((s0 + 1) * nw) // block_size
    raw1 = sb * (s0 + 1) + ((s0 + 2) * nw) // block_size
    raw2 = sb * (s0 + 2) + ((s0 + 3) * nw) // block_size
    raw3 = sb * (s0 + 3) + ((s0 + 4) * nw) // block_size
    sbit0 = raw0 + bit_align
    fw = sbit0 >> 5
    w_min = (sb * base_elem + ((base_elem + 1) * nw) // block_size + bit_align) >> 5
    last_s: gl.constexpr = base_elem + block_k - 1
    w_max = ((sb * last_s + ((last_s + 1) * nw) // block_size + bit_align) + 15) >> 5
    word_off = gl.minimum(w_min + g_u32[None, :], w_max).to(gl.uint32)
    fw_rel = (fw - w_min).to(gl.uint32)
    rel0 = (sbit0 & 31).to(gl.uint32)
    d1 = (raw1 - raw0).to(gl.uint32)
    d2 = (raw2 - raw0).to(gl.uint32)
    d3 = (raw3 - raw0).to(gl.uint32)
    return rel0 | (fw_rel << 5) | (d1 << 10) | (d2 << 15) | (d3 << 20) | (word_off << 25)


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

_PTX_LCG_ROUND_PACK_TAIL_PACKED = gl.constexpr(_PTX_LCG_ROUND_PACK_TAIL.value.replace("$10", "$6"))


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
    w_lane, fw_rel, rel0, d1, d2, d3, b_sc, shfl_c: gl.constexpr
):
    """Shuffle ``(w0, w1, w2)`` across the lane segment for up to 6 bpw, decode, and pack INT8."""
    # Funnel-shift (w0, w1, w2) right by rel0 into (lo, hi): d1 <= 6 and d2 <= 12 keep states
    # 0..2 inside lo, and d3 <= 18 keeps state 3 inside (lo, hi) with one branchless shf.r.clamp.
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm=f"""
        {{
            .reg .u32 w0, w1, w2, idx1, idx2, lo, hi;
            .reg .f32 f0, f1, f2, f3, cb;
            fma.rn.f32 cb, $10, 0fCB400000, 0f4B400000;
            add.u32 idx1, $5, 1;
            add.u32 idx2, $5, 2;
            shfl.sync.idx.b32 w0, $4, $5, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w1, $4, idx1, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w2, $4, idx2, {shfl_c}, 0xffffffff;
            shf.r.clamp.b32 lo, w0, w1, $6;
            shf.r.clamp.b32 hi, w1, w2, $6;
            shr.u32 $1, lo, $7;
            shr.u32 $2, lo, $8;
            shf.r.clamp.b32 $3, lo, hi, $9;
            and.b32 $0, lo, 0xffff;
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
def ptx_shfl_decode_4_and_pack_u32_packed(w_lane, packed_meta, b_sc, shfl_c: gl.constexpr):
    """Unpack 31-bit per-row subtile metadata without ``bfe``, shuffle 3 words, and pack INT8."""
    # rel0 sits in bits 0..4 and every shift field sits on a 5-bit boundary, so shf.r.wrap.b32
    # (which masks shift by & 31) and shfl.sync.idx.b32 (which masks lane by & 31, and fw_rel+2
    # <= 27 never carries out of 5 bits) avoid all bfe.u32 instructions inside the K-loop.
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm=f"""
        {{
            .reg .u32 w0, w1, w2, fw_rel, idx1, idx2, d1, d2, d3, lo, hi;
            .reg .f32 f0, f1, f2, f3, cb;
            fma.rn.f32 cb, $6, 0fCB400000, 0f4B400000;
            shr.u32 fw_rel, $5, 5;
            add.u32 idx1, fw_rel, 1;
            add.u32 idx2, fw_rel, 2;
            shfl.sync.idx.b32 w0, $4, fw_rel, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w1, $4, idx1, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w2, $4, idx2, {shfl_c}, 0xffffffff;
            shf.r.wrap.b32 lo, w0, w1, $5;
            shf.r.wrap.b32 hi, w1, w2, $5;
            shr.u32 d1, $5, 10;
            shr.u32 d2, $5, 15;
            shr.u32 d3, $5, 20;
            shf.r.wrap.b32 $1, lo, 0, d1;
            shf.r.wrap.b32 $2, lo, 0, d2;
            shf.r.wrap.b32 $3, lo, hi, d3;
            and.b32 $0, lo, 0xffff;
            and.b32 $1, $1, 0xffff;
            and.b32 $2, $2, 0xffff;
            and.b32 $3, $3, 0xffff;{_PTX_LCG_ROUND_PACK_TAIL_PACKED}
        }}
        """,
        constraints="=&r,=&r,=&r,=&r,r,r,f",
        args=[w_lane, packed_meta, b_sc],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def gluon_load_tail_word(bs_u8_ptr, full_words, bitstreams_bytes):
    """Assemble the partial trailing ``uint32`` word (1..3 bytes) at the end of a bitstream."""
    tail_base = full_words << 2
    tb0 = gl.load(bs_u8_ptr + tail_base, mask=tail_base < bitstreams_bytes, other=0).to(gl.uint32)
    tb1 = gl.load(bs_u8_ptr + tail_base + 1, mask=(tail_base + 1) < bitstreams_bytes, other=0).to(
        gl.uint32
    )
    tb2 = gl.load(bs_u8_ptr + tail_base + 2, mask=(tail_base + 2) < bitstreams_bytes, other=0).to(
        gl.uint32
    )
    return tb0 | (tb1 << 8) | (tb2 << 16)


@gluon.jit
def ptx_dp4a_s32(a_u32, b_u32, c_i32):
    """Accumulate signed 4-way ``int8`` dot product into ``c_i32`` via ``dp4a.s32.s32``."""
    return gl.inline_asm_elementwise(
        asm="dp4a.s32.s32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[a_u32, b_u32, c_i32],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


__all__ = [
    "dp4a_lcg_numerator_i32",
    "gluon_decode_ue4m4",
    "gluon_load_tail_word",
    "gluon_pack_subtile_meta_shfl",
    "gluon_subtile_meta_shfl",
    "packed32_dp4a_4_numerators_i32",
    "ptx_dp4a_s32",
    "ptx_shfl_decode_4_and_pack_u32_fast",
    "ptx_shfl_decode_4_and_pack_u32_packed",
    "ptx_shfl_decode_4_and_pack_u32_wide",
]
