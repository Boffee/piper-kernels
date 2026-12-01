"""NVIDIA PTX byte-sum, bitfield, and Fix8+Rnd ISA primitives for Trellis v4 decoding."""

# Triton/Gluon's JIT decorator and inline PTX intrinsic signatures are not fully typed.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .._layout import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    CODE_OFFSET,
    LCG_INCREMENT,
    LCG_MULTIPLIER,
    LCG_MULTIPLIER_2,
    STATE_BITS,
    VECTOR_DIM,
)

if (
    VECTOR_DIM != 2
    or STATE_BITS != 18
    or LCG_INCREMENT != 0
    or LCG_MULTIPLIER != 0x009E3779
    or LCG_MULTIPLIER_2 != 0x006B43A9
    or CODE_OFFSET != 510
    or BLOCK_SCALE_MASK != 63
    or BLOCK_SCALE_ROUND != 128
):
    raise AssertionError(
        "NVIDIA PTX Trellis v4 ISA hardcodes V=2, L=18, A=0x009E3779, A2=0x006B43A9, "
        f"B=0, offset=510, scale_mask=63, round=128; got V={VECTOR_DIM}, L={STATE_BITS}, "
        f"A={LCG_MULTIPLIER:#x}, A2={LCG_MULTIPLIER_2:#x}, B={LCG_INCREMENT}, offset={CODE_OFFSET}"
    )

_SCALE_MASK_GL = gl.constexpr(BLOCK_SCALE_MASK)


def is_one_win_layout(block_size: int, bytes_per_block: int) -> bool:
    """Whether 4 consecutive V=2 states (8 weights) fit in one 32-bit window (``<= 2.25 bpw``)."""
    return block_size == 256 and bytes_per_block > 0 and (24 * bytes_per_block <= 7 * block_size)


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
def packed32_dp4a_2states_4_numerators_i32(
    w0: tl.tensor,
    w1: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Extract 2 consecutive 18-bit V=2 states from ``(w0, w1)`` and decode 4 dp4a numerators.

    Since ``d1 <= 12`` and ``STATE_BITS == 18``, ``d1 + 18 <= 30 <= 32`` holds across all
    supported rates (2..6 bpw) without a third word.
    """
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    return tl.inline_asm_elementwise(
        asm=(
            "shf.r.clamp.b32 $0, $4, $5, $6;\n\t"
            "bfe.u32 $2, $0, $7, 18;\n\t"
            "and.b32 $0, $0, 0x3ffff;\n\t"
            "mul.lo.u32 $0, $0, 0x009e3779;\n\t"
            "mul.lo.u32 $2, $2, 0x009e3779;\n\t"
            "and.b32 $1, $0, 0xffffff;\n\t"
            "and.b32 $3, $2, 0xffffff;\n\t"
            "mul.lo.u32 $1, $1, 0x006b43a9;\n\t"
            "mul.lo.u32 $3, $3, 0x006b43a9;\n\t"
            "dp4a.s32.u32 $0, 0x01010101, $0, -510;\n\t"
            "dp4a.s32.u32 $1, 0x01010101, $1, -510;\n\t"
            "dp4a.s32.u32 $2, 0x01010101, $2, -510;\n\t"
            "dp4a.s32.u32 $3, 0x01010101, $3, -510;"
        ),
        constraints="=&r,=&r,=&r,=&r,r,r,r,r",
        args=[w0.to(tl.uint32), w1.to(tl.uint32), rel0_b, d1_b],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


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
def gluon_prep_mb_dp4a(b_sc_u8, row_safe, variable_rows: gl.constexpr):
    """Prepare ``(mb_x4, bias)`` to fuse byte-sum and Fix8+Rnd scale into one ``dp4a.s32.u32``.

    For ``m_b = b_sc_u8 & 63`` in ``[0, 63]``, ``mb_x4 = {m_b, m_b, m_b, m_b}`` (signed int8)
    and ``bias = 128 - 510 * m_b``, so ``dp4a.s32.u32(mb_x4, h, bias) == (byte_sum(h) - 510)
    * m_b + 128 == n * m_b + 128`` whose byte 1 is exact ``Fix8+Rnd`` ``q`` in ``[-126, 126]``.
    Masking ``m_b = 0`` for unsafe rows produces ``0 * byte_sum + 128 = 128`` (byte 1 == 0).
    """
    mb = (b_sc_u8 & _SCALE_MASK_GL).to(gl.int32)
    if variable_rows:
        mb = gl.where(row_safe, mb, 0)
    return gl.inline_asm_elementwise(
        asm="prmt.b32 $0, $2, $2, 0x0000;\n\tmad.lo.s32 $1, $2, -510, 128;",
        constraints="=&r,=&r,r",
        args=[mb],
        dtype=(gl.uint32, gl.int32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_shf_r_clamp(lo, hi, shift):
    """Return ``((hi << 32) | lo) >> (shift & 31)`` via ``shf.r.clamp.b32``."""
    lo_u = lo.to(gl.uint32)
    hi_u = hi.to(gl.uint32)
    sh_u = gl.zeros_like(lo_u) + shift.to(gl.uint32)
    return gl.inline_asm_elementwise(
        asm="shf.r.clamp.b32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[lo_u, hi_u, sh_u],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _gluon_load_raw_word(
    bs_u32_ptr,
    word_idx,
    row_safe,
    extra_mask,
    rem_full_words,
    tail_word,
    variable_rows: gl.constexpr,
    has_extra_mask: gl.constexpr,
    has_tail_bytes: gl.constexpr,
):
    """Load one 4-byte-aligned physical ``uint32`` word with minimal masking."""
    if has_tail_bytes:
        m = row_safe if variable_rows else True
        if has_extra_mask:
            m = m & extra_mask
        w = gl.load(
            bs_u32_ptr + word_idx,
            mask=m & (word_idx < rem_full_words),
            other=0,
            eviction_policy="evict_first",
        )
        res = gl.where(m & (word_idx == rem_full_words), tail_word, w)
    elif has_extra_mask:
        res = gl.load(
            bs_u32_ptr + word_idx,
            mask=extra_mask,
            other=0,
            eviction_policy="evict_first",
        )
    else:
        res = gl.load(bs_u32_ptr + word_idx, eviction_policy="evict_first")
    return res


@gluon.jit
def gluon_load_bs_word(
    bs_u32_ptr,
    word_idx,
    row_safe,
    extra_mask,
    rem_full_words,
    tail_word,
    align_bits,
    variable_rows: gl.constexpr,
    has_extra_mask: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
):
    """Load one logical ``uint32`` bitstream word, assembling unaligned 1-D slots before wrap."""
    w0 = _gluon_load_raw_word(
        bs_u32_ptr,
        word_idx,
        row_safe,
        extra_mask,
        rem_full_words,
        tail_word,
        variable_rows,
        has_extra_mask,
        has_tail_bytes,
    )
    if has_align:
        if align_bits != 0:
            w1 = _gluon_load_raw_word(
                bs_u32_ptr,
                word_idx + 1,
                row_safe,
                extra_mask,
                rem_full_words,
                tail_word,
                variable_rows,
                has_extra_mask,
                True,
            )
            res = gluon_shf_r_clamp(w0, w1, align_bits)
        else:
            res = w0
    else:
        res = w0
    return res


@gluon.jit
def gluon_subtile_meta_v2_shfl(
    sub: gl.constexpr,
    g_u32,
    step_bits,
    num_wide_steps,
    wpb,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    k_offset: gl.constexpr = 0,
    whole_block: gl.constexpr = False,
):
    """Compute circular guard-free V=2 subtile word offsets and warp-shuffle decode metadata.

    For whole-block tiles (``block_k == block_size`` or ``whole_block=True`` with ``wpb <= 32``),
    ``wpb <= seg_lanes`` and circular wrap points straight to lane ``0``. For multi-subtile blocks
    (``block_size in (192, 256)``), only the final subtile wraps; because its span is at most
    ``24 <= 31`` (``block_k=128``) or ``12 <= 15`` (``block_k=64``) words, lane ``seg_lanes - 1``
    is always free to hold ``W[0]``.
    """
    num_steps: gl.constexpr = block_size // 2
    ns_is_pow2: gl.constexpr = (num_steps & (num_steps - 1)) == 0
    ns_log2: gl.constexpr = 7 if num_steps == 128 else (6 if num_steps == 64 else 5)
    seg_lanes: gl.constexpr = block_k // 4
    base_step: gl.constexpr = (sub * block_k + k_offset) // 2
    is_whole_block: gl.constexpr = (block_k == block_size) or whole_block
    is_last_subtile: gl.constexpr = (sub * block_k + k_offset + block_k) == block_size

    wpb_u = gl.maximum(wpb, 1).to(gl.uint32)
    s0 = base_step + g_u32 * 2
    s1 = s0 + 1
    if ns_is_pow2:
        sb0 = (step_bits * s0 + (((s0 + 1) * num_wide_steps) >> ns_log2)).to(gl.uint32)
        sb1 = (step_bits * s1 + (((s1 + 1) * num_wide_steps) >> ns_log2)).to(gl.uint32)
        w_min = ((step_bits * base_step + (((base_step + 1) * num_wide_steps) >> ns_log2)) >> 5).to(
            gl.uint32
        )
    else:
        sb0 = (step_bits * s0 + ((s0 + 1) * num_wide_steps) // num_steps).to(gl.uint32)
        sb1 = (step_bits * s1 + ((s1 + 1) * num_wide_steps) // num_steps).to(gl.uint32)
        w_min = ((step_bits * base_step + ((base_step + 1) * num_wide_steps) // num_steps) >> 5).to(
            gl.uint32
        )

    fw0 = sb0 >> 5
    rel0 = sb0 & 31
    d1 = sb1 - sb0
    if is_whole_block:
        word_off = gl.minimum(g_u32, wpb_u - 1).to(gl.int32)
        fw0_rel = fw0
        fw1_rel = gl.where(fw0 + 1 < wpb_u, fw0 + 1, 0)
    elif is_last_subtile:
        wrap_lane: gl.constexpr = seg_lanes - 1
        word_off = gl.where(g_u32 == wrap_lane, 0, gl.minimum(w_min + g_u32, wpb_u - 1)).to(
            gl.int32
        )
        fw0_rel = fw0 - w_min
        fw1_rel = gl.where(fw0 + 1 < wpb_u, fw0_rel + 1, wrap_lane)
    else:
        last_step: gl.constexpr = base_step + block_k // 2 - 1
        if ns_is_pow2:
            last_sb = step_bits * last_step + (((last_step + 1) * num_wide_steps) >> ns_log2)
        else:
            last_sb = step_bits * last_step + ((last_step + 1) * num_wide_steps) // num_steps
        w_max = gl.minimum(((last_sb + 17) >> 5).to(gl.uint32), wpb_u - 1)
        word_off = gl.minimum(w_min + g_u32, w_max).to(gl.int32)
        fw0_rel = fw0 - w_min
        fw1_rel = fw0_rel + 1
    return word_off, fw0_rel, fw1_rel, rel0, d1


@gluon.jit
def gluon_pack_subtile_meta_v2_shfl(
    sub: gl.constexpr,
    g_u32,
    step_bits,
    num_wide_steps,
    wpb,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    k_offset: gl.constexpr = 0,
    whole_block: gl.constexpr = False,
):
    """Pack per-row circular V=2 subtile metadata into 26 bits of one ``uint32`` register.

    Layout: ``rel0[0..4] | fw0_rel[5..9] | fw1_rel[10..14] | d1[15..19] | word_off[20..25]``.
    Every shift and lane-index field sits on a 5-bit boundary so ``shf.r.wrap.b32`` and
    ``shfl.sync.idx.b32`` consume shifted fields directly without ``bfe.u32``.
    """
    word_off, fw0_rel, fw1_rel, rel0, d1 = gluon_subtile_meta_v2_shfl(
        sub,
        g_u32[None, :].to(gl.uint32),
        step_bits[:, None],
        num_wide_steps[:, None],
        wpb,
        block_k=block_k,
        block_size=block_size,
        k_offset=k_offset,
        whole_block=whole_block,
    )
    return rel0 | (fw0_rel << 5) | (fw1_rel << 10) | (d1 << 15) | (word_off.to(gl.uint32) << 20)


@gluon.jit
def gluon_onewin_meta_v2_shfl(g_u32, step_bits, num_wide_steps, wpb):
    """Compute circular 4-state ``one_win`` metadata for ``block_size == 256, <= 2.25 bpw``."""
    wpb_u = gl.maximum(wpb, 1).to(gl.uint32)
    word_off = gl.minimum(g_u32, wpb_u - 1).to(gl.int32)
    s0 = g_u32 * 4
    sb0 = (step_bits * s0 + (((s0 + 1) * num_wide_steps) >> 7)).to(gl.uint32)
    sb1 = (step_bits * (s0 + 1) + (((s0 + 2) * num_wide_steps) >> 7)).to(gl.uint32)
    sb2 = (step_bits * (s0 + 2) + (((s0 + 3) * num_wide_steps) >> 7)).to(gl.uint32)
    sb3 = (step_bits * (s0 + 3) + (((s0 + 4) * num_wide_steps) >> 7)).to(gl.uint32)
    fw0 = sb0 >> 5
    fw1 = gl.where(fw0 + 1 < wpb_u, fw0 + 1, 0)
    rel0 = sb0 & 31
    d123 = (sb1 - sb0) | ((sb2 - sb0) << 5) | ((sb3 - sb0) << 10)
    return word_off, fw0, fw1, rel0, d123


@gluon.jit
def ptx_shfl_decode_v2_4w(w_lane, fw0, fw1, rel0, d1, mb_x4, bias, shfl_c: gl.constexpr):
    """Shuffle ``(w0, w1)`` in segment ``shfl_c``, decode 2 V=2 Fix8+Rnd states -> 4xINT8 u32."""
    return gl.inline_asm_elementwise(
        asm=f"""
        {{
            .reg .u32 w0, w1, s0, s1, h0a, h1a, h0b, h1b;
            shfl.sync.idx.b32 w0, $1, $2, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w1, $1, $3, {shfl_c}, 0xffffffff;
            shf.r.clamp.b32 s0, w0, w1, $4;
            shr.u32 s1, s0, $5;
            and.b32 s0, s0, 0x3ffff;
            and.b32 s1, s1, 0x3ffff;
            mul.lo.u32 h0a, s0, 0x009e3779;
            mul.lo.u32 h0b, s1, 0x009e3779;
            and.b32 h1a, h0a, 0xffffff;
            and.b32 h1b, h0b, 0xffffff;
            mul.lo.u32 h1a, h1a, 0x006b43a9;
            mul.lo.u32 h1b, h1b, 0x006b43a9;
            dp4a.s32.u32 h0a, $6, h0a, $7;
            dp4a.s32.u32 h1a, $6, h1a, $7;
            dp4a.s32.u32 h0b, $6, h0b, $7;
            dp4a.s32.u32 h1b, $6, h1b, $7;
            prmt.b32 h0a, h0a, h1a, 0x0051;
            prmt.b32 h0b, h0b, h1b, 0x0051;
            prmt.b32 $0, h0a, h0b, 0x5410;
        }}
        """,
        constraints="=&r,r,r,r,r,r,r,r",
        args=[w_lane, fw0, fw1, rel0, d1, mb_x4, bias],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def ptx_shfl_decode_v2_4w_packed(w_lane, packed_meta, mb_x4, bias, shfl_c: gl.constexpr):
    """Unpack 26-bit per-row V=2 metadata, shuffle ``(w0, w1)``, and decode 4xINT8 u32."""
    return gl.inline_asm_elementwise(
        asm=f"""
        {{
            .reg .u32 w0, w1, fw0, fw1, d1, s0, s1, h0a, h1a, h0b, h1b;
            shr.u32 fw0, $2, 5;
            shr.u32 fw1, $2, 10;
            shfl.sync.idx.b32 w0, $1, fw0, {shfl_c}, 0xffffffff;
            shfl.sync.idx.b32 w1, $1, fw1, {shfl_c}, 0xffffffff;
            shf.r.wrap.b32 s0, w0, w1, $2;
            shr.u32 d1, $2, 15;
            shf.r.wrap.b32 s1, s0, 0, d1;
            and.b32 s0, s0, 0x3ffff;
            and.b32 s1, s1, 0x3ffff;
            mul.lo.u32 h0a, s0, 0x009e3779;
            mul.lo.u32 h0b, s1, 0x009e3779;
            and.b32 h1a, h0a, 0xffffff;
            and.b32 h1b, h0b, 0xffffff;
            mul.lo.u32 h1a, h1a, 0x006b43a9;
            mul.lo.u32 h1b, h1b, 0x006b43a9;
            dp4a.s32.u32 h0a, $3, h0a, $4;
            dp4a.s32.u32 h1a, $3, h1a, $4;
            dp4a.s32.u32 h0b, $3, h0b, $4;
            dp4a.s32.u32 h1b, $3, h1b, $4;
            prmt.b32 h0a, h0a, h1a, 0x0051;
            prmt.b32 h0b, h0b, h1b, 0x0051;
            prmt.b32 $0, h0a, h0b, 0x5410;
        }}
        """,
        constraints="=&r,r,r,r,r",
        args=[w_lane, packed_meta, mb_x4, bias],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def ptx_shfl_decode_v2_8w_onewin(w_lane, fw0, fw1, rel0, d123, mb_x4, bias):
    """Shuffle ``(w0, w1)`` once, extract 4 V=2 states from one 32-bit window -> two 4xINT8 u32s."""
    return gl.inline_asm_elementwise(
        asm="""
        {
            .reg .u32 w0, w1, win, s0, s1, s2, s3, sh2, sh3;
            .reg .u32 h0a, h1a, h0b, h1b;
            shfl.sync.idx.b32 w0, $2, $3, 31, 0xffffffff;
            shfl.sync.idx.b32 w1, $2, $4, 31, 0xffffffff;
            shf.r.clamp.b32 win, w0, w1, $5;
            shr.u32 sh2, $6, 5;
            shr.u32 sh3, $6, 10;
            and.b32 s0, win, 0x3ffff;
            shf.r.wrap.b32 s1, win, 0, $6;
            shf.r.wrap.b32 s2, win, 0, sh2;
            shf.r.wrap.b32 s3, win, 0, sh3;
            and.b32 s1, s1, 0x3ffff;
            and.b32 s2, s2, 0x3ffff;
            and.b32 s3, s3, 0x3ffff;
            mul.lo.u32 h0a, s0, 0x009e3779;
            mul.lo.u32 h0b, s1, 0x009e3779;
            and.b32 h1a, h0a, 0xffffff;
            and.b32 h1b, h0b, 0xffffff;
            mul.lo.u32 h1a, h1a, 0x006b43a9;
            mul.lo.u32 h1b, h1b, 0x006b43a9;
            dp4a.s32.u32 h0a, $7, h0a, $8;
            dp4a.s32.u32 h1a, $7, h1a, $8;
            dp4a.s32.u32 h0b, $7, h0b, $8;
            dp4a.s32.u32 h1b, $7, h1b, $8;
            prmt.b32 h0a, h0a, h1a, 0x0051;
            prmt.b32 h0b, h0b, h1b, 0x0051;
            prmt.b32 $0, h0a, h0b, 0x5410;
            mul.lo.u32 h0a, s2, 0x009e3779;
            mul.lo.u32 h0b, s3, 0x009e3779;
            and.b32 h1a, h0a, 0xffffff;
            and.b32 h1b, h0b, 0xffffff;
            mul.lo.u32 h1a, h1a, 0x006b43a9;
            mul.lo.u32 h1b, h1b, 0x006b43a9;
            dp4a.s32.u32 h0a, $7, h0a, $8;
            dp4a.s32.u32 h1a, $7, h1a, $8;
            dp4a.s32.u32 h0b, $7, h0b, $8;
            dp4a.s32.u32 h1b, $7, h1b, $8;
            prmt.b32 h0a, h0a, h1a, 0x0051;
            prmt.b32 h0b, h0b, h1b, 0x0051;
            prmt.b32 $1, h0a, h0b, 0x5410;
        }
        """,
        constraints="=&r,=&r,r,r,r,r,r,r,r",
        args=[w_lane, fw0, fw1, rel0, d123, mb_x4, bias],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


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
    "gluon_load_bs_word",
    "gluon_load_tail_word",
    "gluon_onewin_meta_v2_shfl",
    "gluon_pack_subtile_meta_v2_shfl",
    "gluon_prep_mb_dp4a",
    "gluon_shf_r_clamp",
    "gluon_subtile_meta_v2_shfl",
    "is_one_win_layout",
    "packed32_dp4a_2states_4_numerators_i32",
    "ptx_dp4a_s32",
    "ptx_shfl_decode_v2_4w",
    "ptx_shfl_decode_v2_4w_packed",
    "ptx_shfl_decode_v2_8w_onewin",
]
