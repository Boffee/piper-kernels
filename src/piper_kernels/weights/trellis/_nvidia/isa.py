"""NVIDIA PTX byte-sum, bitfield, and Fix8+Rnd ISA primitives for Trellis v4 decoding."""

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
from triton.experimental.gluon.language import _core as gl_core

from .._layout import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    HASH_MULTIPLIER_0,
    HASH_MULTIPLIER_1,
    STATE_BITS,
    VECTOR_DIM,
)

if (
    VECTOR_DIM != 2
    or STATE_BITS != 18
    or HASH_MULTIPLIER_0 != 0x009E3779
    or HASH_MULTIPLIER_1 != 0x00DA9423
    or BLOCK_SCALE_MASK != 63
    or BLOCK_SCALE_ROUND != 128
):
    raise AssertionError(
        "NVIDIA PTX Trellis v4 ISA hardcodes V=2, L=18, M0=0x009E3779, M1=0x00DA9423, "
        f"scale_mask=63, round=128; got V={VECTOR_DIM}, L={STATE_BITS}, "
        f"M0={HASH_MULTIPLIER_0:#x}, M1={HASH_MULTIPLIER_1:#x}"
    )

_SCALE_MASK_GL = gl.constexpr(BLOCK_SCALE_MASK)


@triton.jit
def dp4a_signed_byte_sum_i32(x: tl.tensor) -> tl.tensor:
    """Sum the four signed int8 bytes of ``x`` via NVIDIA ``dp4a.s32.s32``."""
    return tl.inline_asm_elementwise(
        asm="dp4a.s32.s32 $0, 0x01010101, $1, 0;",
        constraints="=r,r",
        args=[x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def packed32_dp4a_2states_4w_int8(
    w0: tl.tensor,
    w1: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
    mb_x4: tl.tensor,
) -> tl.tensor:
    """Extract 2 consecutive 18-bit V=2 states from ``(w0, w1)`` and pack 4 Fix8+Rnd INT8 weights.

    Since ``d1 <= 12`` and ``STATE_BITS == 18``, ``d1 + 18 <= 30 <= 32`` holds across all
    supported rates (2..6 bpw) without a third word.
    """
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    mb_x4_b = mb_x4.to(tl.uint32) + zero_u
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .u32 s0, s1, h0a, h1a, h0b, h1b;
            shf.r.clamp.b32 s0, $1, $2, $3;
            bfe.u32 s1, s0, $4, 18;
            and.b32 s0, s0, 0x3ffff;
            mul.lo.u32 h0a, s0, 0x009e3779;
            mul.lo.u32 h1a, s0, 0x00da9423;
            mul.lo.u32 h0b, s1, 0x009e3779;
            mul.lo.u32 h1b, s1, 0x00da9423;
            dp4a.s32.s32 h0a, $5, h0a, 128;
            dp4a.s32.s32 h1a, $5, h1a, 128;
            dp4a.s32.s32 h0b, $5, h0b, 128;
            dp4a.s32.s32 h1b, $5, h1b, 128;
            prmt.b32 h0a, h0a, h1a, 0x0051;
            prmt.b32 h0b, h0b, h1b, 0x0051;
            prmt.b32 $0, h0a, h0b, 0x5410;
        }
        """,
        constraints="=&r,r,r,r,r,r",
        args=[w0.to(tl.uint32), w1.to(tl.uint32), rel0_b, d1_b, mb_x4_b],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_prep_mb_dp4a(b_sc_u8, row_safe):
    """Prepare ``mb_x4`` to fuse signed byte-sum and Fix8+Rnd scale into one ``dp4a.s32.s32``.

    For ``m_b = b_sc_u8 & 63`` in ``[0, 63]``, ``mb_x4 = {m_b, m_b, m_b, m_b}`` (signed int8),
    so ``dp4a.s32.s32(mb_x4, h, 128) == signed_byte_sum(h) * m_b + 128 == n * m_b + 128``
    whose byte 1 is exact ``Fix8+Rnd`` ``q`` in ``[-126, 125]``. Masking ``m_b = 0`` for unsafe
    rows produces ``0 * signed_byte_sum + 128 = 128`` (byte 1 == 0).
    """
    mb = gl.where(row_safe, (b_sc_u8 & _SCALE_MASK_GL).to(gl.int32), 0)
    return gl.inline_asm_elementwise(
        asm="prmt.b32 $0, $1, $1, 0x0000;",
        constraints="=r,r",
        args=[mb],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_decode_row_bounds(
    row_offsets_ptr,
    rn_safe,
    n_mask,
    blocks_per_row,
    slot_avail_bytes,
    block_size: gl.constexpr,
):
    """Validate Trellis row offsets and return ``(step_bits, safe_1d, safe_2d, row_wb, wpb)``."""
    num_steps: gl.constexpr = block_size // 2
    max_width: gl.constexpr = (6 * block_size) // 8
    base_off = gl.load(row_offsets_ptr).to(gl.int32)
    row_off = gl.load(row_offsets_ptr + rn_safe).to(gl.int32)
    row_next = gl.load(row_offsets_ptr + rn_safe + 1).to(gl.int32)
    valid_off = (base_off >= 0) & (row_off >= base_off) & (row_next >= row_off)
    rel_off = gl.where(valid_off, row_off - base_off, 0)
    rel_end = gl.where(valid_off, row_next - base_off, 0)
    width = gl.where(valid_off, row_next - row_off, 0)
    valid_w = valid_off & (width >= 4) & (width <= max_width)
    safe_width = gl.where(valid_w, width, 0)
    eff_step_bits = (safe_width * 8) // num_steps
    bpr_i64 = blocks_per_row.to(gl.int64)
    row_in_slot_bytes = rel_off.to(gl.int64) * bpr_i64
    row_end_in_slot = rel_end.to(gl.int64) * bpr_i64
    row_safe_1d = valid_w & n_mask & (row_end_in_slot <= slot_avail_bytes)
    row_safe_2d = row_safe_1d[:, None]
    row_wb = gl.where(row_safe_2d, (row_in_slot_bytes >> 2)[:, None], 0).to(gl.int32)
    wpb = gl.where(row_safe_2d, (safe_width >> 2)[:, None], 0)
    return eff_step_bits, row_safe_1d, row_safe_2d, row_wb, wpb


@gluon.jit
def gluon_load_bs_word(
    bs_u32_ptr,
    word_idx,
    extra_mask,
    has_extra_mask: gl.constexpr,
):
    """Load one 4-byte-aligned ``uint32`` bitstream word."""
    if has_extra_mask:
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
def gluon_subtile_meta_v2_shfl(
    sub: gl.constexpr,
    g_u32,
    step_bits,
    wpb,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    whole_block=False,
):
    """Compute circular guard-free V=2 subtile word offsets and warp-shuffle decode metadata.

    For whole-block tiles (``block_k == block_size`` or ``whole_block=True`` with ``wpb <= 32``),
    ``wpb <= seg_lanes`` and circular wrap points straight to lane ``0``. For two-subtile blocks
    (``block_size == 256, block_k == 128``), only the final subtile wraps; because its span is at
    most ``24 <= 31`` words, lane ``seg_lanes - 1`` is always free to hold ``W[0]``. Passing a
    runtime boolean tensor for ``whole_block`` selects per-row without duplicating bit arithmetic.
    """
    seg_lanes: gl.constexpr = block_k // 4
    base_step: gl.constexpr = (sub * block_k) // 2
    dynamic_whole: gl.constexpr = isinstance(whole_block, gl.tensor)
    is_whole_block: gl.constexpr = (not dynamic_whole) and ((block_k == block_size) or whole_block)
    is_last_subtile: gl.constexpr = (sub * block_k + block_k) == block_size

    wpb_u = gl.maximum(wpb, 1).to(gl.uint32)
    s0 = base_step + g_u32 * 2
    sb0 = (step_bits * s0).to(gl.uint32)
    w_min = ((step_bits * base_step) >> 5).to(gl.uint32)

    fw0 = sb0 >> 5
    rel0 = sb0 & 31
    d1 = step_bits.to(gl.uint32) + gl.zeros_like(rel0)
    if dynamic_whole:
        if is_last_subtile:
            wrap_lane: gl.constexpr = seg_lanes - 1
            word_off = gl.where(g_u32 == wrap_lane, 0, gl.minimum(w_min + g_u32, wpb_u - 1)).to(
                gl.int32
            )
            fw0_rel = gl.where(whole_block, fw0, fw0 - w_min)
            fw1_rel = gl.where(fw0 + 1 < wpb_u, fw0_rel + 1, gl.where(whole_block, 0, wrap_lane))
        else:
            last_step: gl.constexpr = base_step + block_k // 2 - 1
            w_max = gl.minimum(((step_bits * last_step + 17) >> 5).to(gl.uint32), wpb_u - 1)
            word_off = gl.minimum(w_min + g_u32, gl.where(whole_block, wpb_u - 1, w_max)).to(
                gl.int32
            )
            fw0_rel = fw0 - w_min
            fw1_rel = gl.where(whole_block & (fw0 + 1 >= wpb_u), 0, fw0_rel + 1)
    elif is_whole_block:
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
        last_sb = step_bits * last_step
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
    wpb,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    whole_block=False,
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
        wpb,
        block_k=block_k,
        block_size=block_size,
        whole_block=whole_block,
    )
    return rel0 | (fw0_rel << 5) | (fw1_rel << 10) | (d1 << 15) | (word_off.to(gl.uint32) << 20)


@gluon.jit
def ptx_shfl_decode_v2_4w_packed(w_lane, packed_meta, mb_x4, shfl_c: gl.constexpr):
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
            mul.lo.u32 h1a, s0, 0x00da9423;
            mul.lo.u32 h0b, s1, 0x009e3779;
            mul.lo.u32 h1b, s1, 0x00da9423;
            dp4a.s32.s32 h0a, $3, h0a, 128;
            dp4a.s32.s32 h1a, $3, h1a, 128;
            dp4a.s32.s32 h0b, $3, h0b, 128;
            dp4a.s32.s32 h1b, $3, h1b, 128;
            prmt.b32 h0a, h0a, h1a, 0x0051;
            prmt.b32 h0b, h0b, h1b, 0x0051;
            prmt.b32 $0, h0a, h0b, 0x5410;
        }}
        """,
        constraints="=&r,r,r,r",
        args=[w_lane, packed_meta, mb_x4],
        dtype=gl.uint32,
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


@gl_core.builtin
def _gl_gdc_wait(_semantic=None):
    assert _semantic is not None
    _semantic.grid_dependency_wait()


@gl_core.builtin
def _gl_gdc_launch_dependents(_semantic=None):
    assert _semantic is not None
    _semantic.grid_dependency_launch_dependents()


@gluon.jit
def gluon_gdc_wait(enabled: gl.constexpr):
    """Wait for the primary PDL grid's global writes to become visible when enabled."""
    if enabled:
        _gl_gdc_wait()


@gluon.jit
def gluon_gdc_launch_dependents(enabled: gl.constexpr):
    """Trigger launch of dependent PDL grids on NVIDIA SM90+/SM100+ GPUs when enabled."""
    if enabled:
        _gl_gdc_launch_dependents()


__all__ = [
    "dp4a_signed_byte_sum_i32",
    "gluon_decode_row_bounds",
    "gluon_gdc_launch_dependents",
    "gluon_gdc_wait",
    "gluon_load_bs_word",
    "gluon_pack_subtile_meta_v2_shfl",
    "gluon_prep_mb_dp4a",
    "gluon_subtile_meta_v2_shfl",
    "packed32_dp4a_2states_4w_int8",
    "ptx_dp4a_s32",
    "ptx_shfl_decode_v2_4w_packed",
]
