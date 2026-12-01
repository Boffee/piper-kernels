"""AMD RDNA4 inline-GCN Trellis v4 decode, INT8 dot4, and Gluon INT8 WMMA primitives."""

# Triton/Gluon inline assembly helpers are typed dynamically by Triton's JIT compiler.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false, reportAttributeAccessIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import rdna4

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options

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
        "AMD RDNA4 Trellis v4 ISA hardcodes V=2, L=18, A=0x009E3779, A2=0x006B43A9, "
        "B=0, offset=510, scale_mask=63, round=128"
    )

_NEG_CODE_OFFSET = tl.constexpr(-CODE_OFFSET)
_ROUND_TL = tl.constexpr(BLOCK_SCALE_ROUND)
_SCALE_MASK_GL = gl.constexpr(BLOCK_SCALE_MASK)


def gluon_w8a8_compiler_options() -> dict[str, object]:
    """Return RDNA4 scheduling and LDS-only barrier attributes for W8A8 Gluon kernels."""
    fence_attrs = lds_only_fence_options(True).get("llvm_fn_attrs", ())
    assert isinstance(fence_attrs, tuple)
    return {
        "llvm_fn_attrs": (
            ("amdgpu-sched-strategy", "iterative-ilp"),
            # Barriers here only guard LDS tile reuse, so prefetches need not drain.
            *fence_attrs,
        )
    }


@triton.jit
def u24_sad_lcg_numerator_pair_i32(state: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    """Compute chained u24 LCG byte-sum numerator pair ``(n0, n1)`` for 18-bit ``state``."""
    offset = tl.full(state.shape, _NEG_CODE_OFFSET, tl.int32)
    return tl.inline_asm_elementwise(
        asm=(
            "v_mul_u32_u24 $0, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $1, 0x6b43a9, $0;\n\t"
            "v_sad_u8 $0, $0, 0, $3;\n\t"
            "v_sad_u8 $1, $1, 0, $3;"
        ),
        constraints="=&v,=&v,v,v",
        args=[state.to(tl.uint32), offset],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def packed32_u24_sad_2states_4_numerators_i32(
    w0: tl.tensor,
    w1: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Extract 2 consecutive 18-bit V=2 states from ``(w0, w1)`` and decode 4 numerators.

    Since ``d1 <= 12`` and ``STATE_BITS == 18``, ``d1 + 18 <= 30 <= 32`` holds across all
    rates (2..6 bpw) without a third word.
    """
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    offset = tl.full(w0.shape, _NEG_CODE_OFFSET, tl.int32)
    return tl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $5, $4, $6;\n\t"
            "v_bfe_u32 $2, $0, $7, 18;\n\t"
            "v_and_b32 $0, 0x3ffff, $0;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $1, 0x6b43a9, $0;\n\t"
            "v_mul_u32_u24 $3, 0x6b43a9, $2;\n\t"
            "v_sad_u8 $0, $0, 0, $8;\n\t"
            "v_sad_u8 $1, $1, 0, $8;\n\t"
            "v_sad_u8 $2, $2, 0, $8;\n\t"
            "v_sad_u8 $3, $3, 0, $8;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[w0.to(tl.uint32), w1.to(tl.uint32), rel0_b, d1_b, offset],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def pack_4_fixedpt_int8_u32(n0, n1, n2, n3, mb_i32):
    """Apply ``q = (n * m_b + 128) >> 8`` (``m_b in [0, 63]``) and pack 4xINT8 via byte-1 perm."""
    zero_i = tl.zeros(n0.shape, dtype=tl.int32)
    mb_v = mb_i32.to(tl.int32) + zero_i
    rnd_v = tl.full(n0.shape, _ROUND_TL, tl.int32)
    p0, p1, p2, p3 = tl.inline_asm_elementwise(
        asm=(
            "v_mad_i32_i24 $0, $4, $8, $9;\n\t"
            "v_mad_i32_i24 $1, $5, $8, $9;\n\t"
            "v_mad_i32_i24 $2, $6, $8, $9;\n\t"
            "v_mad_i32_i24 $3, $7, $8, $9;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=[n0, n1, n2, n3, mb_v, rnd_v],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    packed, _ = tl.inline_asm_elementwise(
        asm=(
            "v_perm_b32 $0, $3, $2, 0x00000501;\n\t"
            "v_perm_b32 $1, $5, $4, 0x00000501;\n\t"
            "v_perm_b32 $0, $1, $0, 0x05040100;"
        ),
        constraints="=&v,=&v,v,v,v,v",
        args=[p0, p1, p2, p3],
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def _gluon_alignbit(hi, lo, shift):
    """Return ``((hi << 32) | lo) >> (shift & 31)`` via single-cycle ``v_alignbit_b32``."""
    return gl.inline_asm_elementwise(
        asm="v_alignbit_b32 $0, $1, $2, $3;",
        constraints="=v,v,v,v",
        args=[hi.to(gl.uint32), lo.to(gl.uint32), shift.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _gluon_pack_byte1_4w(p0, p1, p2, p3):
    """Pack byte 1 of four signed ``n * m_b + 128`` values into one 4xINT8 ``uint32``."""
    packed, _ = gl.inline_asm_elementwise(
        asm=(
            "v_perm_b32 $0, $3, $2, 0x00000501;\n\t"
            "v_perm_b32 $1, $5, $4, 0x00000501;\n\t"
            "v_perm_b32 $0, $1, $0, 0x05040100;"
        ),
        constraints="=&v,=&v,v,v,v,v",
        args=[p0, p1, p2, p3],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def _gluon_pack_byte1_8w(p0, p1, p2, p3, p4, p5, p6, p7):
    """Pack byte 1 of eight signed ``n * m_b + 128`` values into two 4xINT8 ``uint32`` words."""
    pa, pb, _, _ = gl.inline_asm_elementwise(
        asm=(
            "v_perm_b32 $0, $5, $4, 0x00000501;\n\t"
            "v_perm_b32 $2, $7, $6, 0x00000501;\n\t"
            "v_perm_b32 $1, $9, $8, 0x00000501;\n\t"
            "v_perm_b32 $3, $11, $10, 0x00000501;\n\t"
            "v_perm_b32 $0, $2, $0, 0x05040100;\n\t"
            "v_perm_b32 $1, $3, $1, 0x05040100;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v",
        args=[p0, p1, p2, p3, p4, p5, p6, p7],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return pa, pb


@gluon.jit
def gluon_unpack4_states_18(w0, w1, rel0, d1, d2, d3):
    """Unpack 4 consecutive 18-bit states from ``(w0, w1)`` when ``d3 <= 14`` (<= 2.25 bpw)."""
    return gl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $5, $4, $6;\n\t"
            "v_bfe_u32 $1, $0, $7, 18;\n\t"
            "v_bfe_u32 $2, $0, $8, 18;\n\t"
            "v_bfe_u32 $3, $0, $9, 18;\n\t"
            "v_and_b32 $0, 0x3ffff, $0;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=[w0.to(gl.uint32), w1.to(gl.uint32), rel0, d1, d2, d3],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_unpack2_states_18(w0, w1, rel0, d1):
    """Unpack 2 consecutive 18-bit states from ``(w0, w1)`` (valid across 2..6 bpw)."""
    return gl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $3, $2, $4;\n\t"
            "v_bfe_u32 $1, $0, $5, 18;\n\t"
            "v_and_b32 $0, 0x3ffff, $0;"
        ),
        constraints="=&v,=&v,v,v,v,v",
        args=[w0.to(gl.uint32), w1.to(gl.uint32), rel0, d1],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_decode_v2_4w_int8(s0, s1, mb_i32, rnd_v32):
    """Decode 2 18-bit V=2 states into one packed 4xINT8 ``uint32`` via Fix8+Rnd."""
    p0, p1, p2, p3 = gl.inline_asm_elementwise(
        asm=(
            "v_mul_u32_u24 $0, 0x9e3779, $4;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $5;\n\t"
            "v_mul_u32_u24 $1, 0x6b43a9, $0;\n\t"
            "v_mul_u32_u24 $3, 0x6b43a9, $2;\n\t"
            "v_sad_u8 $0, $0, 0, -510;\n\t"
            "v_sad_u8 $1, $1, 0, -510;\n\t"
            "v_sad_u8 $2, $2, 0, -510;\n\t"
            "v_sad_u8 $3, $3, 0, -510;\n\t"
            "v_mad_i32_i24 $0, $0, $6, $7;\n\t"
            "v_mad_i32_i24 $1, $1, $6, $7;\n\t"
            "v_mad_i32_i24 $2, $2, $6, $7;\n\t"
            "v_mad_i32_i24 $3, $3, $6, $7;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,s,v",
        args=[s0, s1, mb_i32, rnd_v32],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return _gluon_pack_byte1_4w(p0, p1, p2, p3)


@gluon.jit
def gluon_decode_v2_8w_int8(s0, s1, s2, s3, mb_i32, rnd_v32):
    """Decode 4 18-bit V=2 states (interleaved h0->h1) into two packed 4xINT8 ``uint32`` words."""
    h0a, h0b, h0c, h0d = gl.inline_asm_elementwise(
        asm=(
            "v_mul_u32_u24 $0, 0x9e3779, $4;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $5;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $6;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $7;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v",
        args=[s0, s1, s2, s3],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    h1a, h1b, h1c, h1d = gl.inline_asm_elementwise(
        asm=(
            "v_mul_u32_u24 $0, 0x6b43a9, $4;\n\t"
            "v_mul_u32_u24 $1, 0x6b43a9, $5;\n\t"
            "v_mul_u32_u24 $2, 0x6b43a9, $6;\n\t"
            "v_mul_u32_u24 $3, 0x6b43a9, $7;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v",
        args=[h0a, h0b, h0c, h0d],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    p0, p1, p2, p3 = gl.inline_asm_elementwise(
        asm=(
            "v_sad_u8 $0, $4, 0, -510;\n\t"
            "v_sad_u8 $1, $5, 0, -510;\n\t"
            "v_sad_u8 $2, $6, 0, -510;\n\t"
            "v_sad_u8 $3, $7, 0, -510;\n\t"
            "v_mad_i32_i24 $0, $0, $8, $9;\n\t"
            "v_mad_i32_i24 $1, $1, $8, $9;\n\t"
            "v_mad_i32_i24 $2, $2, $8, $9;\n\t"
            "v_mad_i32_i24 $3, $3, $8, $9;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,s,v",
        args=[h0a, h1a, h0b, h1b, mb_i32, rnd_v32],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    p4, p5, p6, p7 = gl.inline_asm_elementwise(
        asm=(
            "v_sad_u8 $0, $4, 0, -510;\n\t"
            "v_sad_u8 $1, $5, 0, -510;\n\t"
            "v_sad_u8 $2, $6, 0, -510;\n\t"
            "v_sad_u8 $3, $7, 0, -510;\n\t"
            "v_mad_i32_i24 $0, $0, $8, $9;\n\t"
            "v_mad_i32_i24 $1, $1, $8, $9;\n\t"
            "v_mad_i32_i24 $2, $2, $8, $9;\n\t"
            "v_mad_i32_i24 $3, $3, $8, $9;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,s,v",
        args=[h0c, h1c, h0d, h1d, mb_i32, rnd_v32],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return _gluon_pack_byte1_8w(p0, p1, p2, p3, p4, p5, p6, p7)


@gluon.jit
def _gluon_decode_v2_4w_vec_mb(w0, w1, rel0, d1, mb_v32, rnd_v32):
    """Extract 2 18-bit V=2 states from ``(w0, w1)`` and pack 4xINT8 with per-element ``mb``."""
    p0, p1, p2, p3 = gl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $5, $4, $6;\n\t"
            "v_bfe_u32 $2, $0, $7, 18;\n\t"
            "v_and_b32 $0, 0x3ffff, $0;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $1, 0x6b43a9, $0;\n\t"
            "v_mul_u32_u24 $3, 0x6b43a9, $2;\n\t"
            "v_sad_u8 $0, $0, 0, -510;\n\t"
            "v_sad_u8 $1, $1, 0, -510;\n\t"
            "v_sad_u8 $2, $2, 0, -510;\n\t"
            "v_sad_u8 $3, $3, 0, -510;\n\t"
            "v_mad_i32_i24 $0, $0, $8, $9;\n\t"
            "v_mad_i32_i24 $1, $1, $8, $9;\n\t"
            "v_mad_i32_i24 $2, $2, $8, $9;\n\t"
            "v_mad_i32_i24 $3, $3, $8, $9;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=[w0, w1, rel0, d1, mb_v32, rnd_v32],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return _gluon_pack_byte1_4w(p0, p1, p2, p3)


@gluon.jit
def _gluon_load_circular_pair(
    bs_u32_ptr,
    blk_word_base,
    fw0,
    wpb_step,
    align_bits,
    last_word,
    has_align: gl.constexpr,
    evict_b: gl.constexpr,
):
    """Load circularly wrapped logical block words ``(w0, w1)`` at ``fw0`` and ``(fw0+1)%wpb``."""
    fw1 = gl.where(fw0 + 1 < wpb_step, fw0 + 1, gl.zeros_like(fw0))
    idx0 = blk_word_base + fw0
    idx1 = blk_word_base + fw1
    if not has_align:
        if evict_b:
            w0 = gl.load(bs_u32_ptr + idx0, eviction_policy="evict_first")
            w1 = gl.load(bs_u32_ptr + idx1, eviction_policy="evict_first")
        else:
            w0 = gl.load(bs_u32_ptr + idx0)
            w1 = gl.load(bs_u32_ptr + idx1)
        return w0, w1
    idx0_hi = gl.minimum(idx0 + 1, last_word)
    idx1_hi = gl.minimum(idx1 + 1, last_word)
    if evict_b:
        a0 = gl.load(bs_u32_ptr + idx0, eviction_policy="evict_first")
        b0 = gl.load(bs_u32_ptr + idx0_hi, eviction_policy="evict_first")
        a1 = gl.load(bs_u32_ptr + idx1, eviction_policy="evict_first")
        b1 = gl.load(bs_u32_ptr + idx1_hi, eviction_policy="evict_first")
    else:
        a0 = gl.load(bs_u32_ptr + idx0)
        b0 = gl.load(bs_u32_ptr + idx0_hi)
        a1 = gl.load(bs_u32_ptr + idx1)
        b1 = gl.load(bs_u32_ptr + idx1_hi)
    return _gluon_alignbit(b0, a0, align_bits), _gluon_alignbit(b1, a1, align_bits)


@gluon.jit
def _gluon_v2_bit_params_sub(
    sub,
    gk,
    zero_b,
    row_w,
    step_bits,
    num_wide_steps,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    variable_rows: gl.constexpr,
):
    """Compute logical ``(sbit0, d1)`` for 2-state (4-weight) V=2 groups in ``b_dec_layout``."""
    num_steps: gl.constexpr = block_size // 2
    s0_1d = (sub * (block_k // 2) + gk * 2).to(gl.uint32)
    if variable_rows:
        code_bits = row_w << 3
        sb = (code_bits // num_steps)[:, None]
        wd = (code_bits - (code_bits // num_steps) * num_steps)[:, None]
        s0 = s0_1d[None, :]
        b0 = sb * s0
        p0 = wd * (s0 + 1)
        sbit0 = b0 + (p0 // num_steps)
        sbit1 = b0 + sb + ((p0 + wd) // num_steps)
        return sbit0, sbit1 - sbit0
    sb_u = (gk * 0 + step_bits).to(gl.uint32)
    wd_u = (gk * 0 + num_wide_steps).to(gl.uint32)
    b0 = sb_u * s0_1d
    p0 = wd_u * (s0_1d + 1)
    sbit0 = b0 + (p0 // num_steps)
    sbit1 = b0 + sb_u + ((p0 + wd_u) // num_steps)
    return sbit0[None, :] + zero_b, (sbit1 - sbit0)[None, :] + zero_b


@gluon.jit
def _gluon_pipelined_loop(
    a_ptr,
    bs_u32_ptr,
    b_scale_ptr,
    smem_a,
    smem_b,
    smem_b_u32,
    acc,
    a_off,
    blk_word_base,
    bsc_off,
    gk,
    zero_b,
    row_w,
    wpb_step,
    step_bits,
    num_wide_steps,
    align_bits,
    sbit0_0,
    d1_0,
    chunk_bits,
    last_word,
    total_chunks,
    rnd_b,
    k_chunks: gl.constexpr,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    variable_rows: gl.constexpr,
    has_align: gl.constexpr,
    decode_pos: gl.constexpr,
    evict_b: gl.constexpr,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
):
    """Run a 1-stage VGPR-prefetched LDS WMMA loop for Trellis v4 V=2 Fix8+Rnd."""
    rel0_const = sbit0_0 & 31
    fw0_const = sbit0_0 >> 5
    sbit0_cur = sbit0_0

    # Prologue (chunk 0)
    b_sc_u8 = (
        gl.load(b_scale_ptr + bsc_off, eviction_policy="evict_first")
        if evict_b
        else gl.load(b_scale_ptr + bsc_off)
    )
    if k_chunks == 1:
        fw0 = fw0_const
        rel0 = rel0_const
        d1_cur = d1_0
    else:
        fw0 = sbit0_cur >> 5
        rel0 = sbit0_cur & 31
        d1_cur = d1_0

    w0, w1 = _gluon_load_circular_pair(
        bs_u32_ptr, blk_word_base, fw0, wpb_step, align_bits, last_word, has_align, evict_b
    )
    a_val = gl.load(a_ptr + a_off)
    a_off += block_k

    mb_cur = b_sc_u8.to(gl.int32) & _SCALE_MASK_GL
    packed = _gluon_decode_v2_4w_vec_mb(w0, w1, rel0, d1_cur, mb_cur, rnd_b)
    smem_a.store(a_val)
    smem_b_u32.store(packed)

    sub = 1 if k_chunks > 1 else 0
    if k_chunks == 1:
        blk_word_base += wpb_step
        bsc_off += 1
    elif k_chunks != 3:
        sbit0_cur = sbit0_0 + chunk_bits

    for _ in range(1, total_chunks):
        gl.barrier()
        if sub == 0:
            b_sc_u8 = (
                gl.load(b_scale_ptr + bsc_off, eviction_policy="evict_first")
                if evict_b
                else gl.load(b_scale_ptr + bsc_off)
            )
        if k_chunks == 1:
            fw0 = fw0_const
            rel0 = rel0_const
            d1_cur = d1_0
        elif k_chunks == 3:
            sbit0_sub, d1_cur = _gluon_v2_bit_params_sub(
                sub,
                gk,
                zero_b,
                row_w,
                step_bits,
                num_wide_steps,
                block_size=block_size,
                block_k=block_k,
                variable_rows=variable_rows,
            )
            fw0 = sbit0_sub >> 5
            rel0 = sbit0_sub & 31
        else:
            fw0 = sbit0_cur >> 5
            rel0 = sbit0_cur & 31
            d1_cur = d1_0

        w0, w1 = _gluon_load_circular_pair(
            bs_u32_ptr, blk_word_base, fw0, wpb_step, align_bits, last_word, has_align, evict_b
        )
        a_val = gl.load(a_ptr + a_off)
        a_off += block_k

        if decode_pos == 1 and block_k == 64:
            af0 = smem_a.slice(0, 16, dim=1).load(a_dot_layout)
            bf0 = smem_b.slice(0, 16, dim=1).permute((1, 0)).load(b_dot_layout)
            acc = rdna4.wmma(af0, bf0, acc)
            if sub == 0:
                mb_cur = b_sc_u8.to(gl.int32) & _SCALE_MASK_GL
            packed = _gluon_decode_v2_4w_vec_mb(w0, w1, rel0, d1_cur, mb_cur, rnd_b)
            af1 = smem_a.slice(16, 16, dim=1).load(a_dot_layout)
            bf1 = smem_b.slice(16, 16, dim=1).permute((1, 0)).load(b_dot_layout)
            acc = rdna4.wmma(af1, bf1, acc)
            af2 = smem_a.slice(32, 32, dim=1).load(a_dot_layout)
            bf2 = smem_b.slice(32, 32, dim=1).permute((1, 0)).load(b_dot_layout)
            acc = rdna4.wmma(af2, bf2, acc)
        else:
            af = smem_a.load(a_dot_layout)
            bf = smem_b.permute((1, 0)).load(b_dot_layout)
            acc = rdna4.wmma(af, bf, acc)
            if sub == 0:
                mb_cur = b_sc_u8.to(gl.int32) & _SCALE_MASK_GL
            packed = _gluon_decode_v2_4w_vec_mb(w0, w1, rel0, d1_cur, mb_cur, rnd_b)

        gl.barrier()
        smem_a.store(a_val)
        smem_b_u32.store(packed)

        if k_chunks == 1:
            blk_word_base += wpb_step
            bsc_off += 1
        else:
            sub += 1
            if sub == k_chunks:
                sub = 0
                if k_chunks != 3:
                    sbit0_cur = sbit0_0
                blk_word_base += wpb_step
                bsc_off += 1
            elif k_chunks != 3:
                sbit0_cur = sbit0_cur + chunk_bits

    gl.barrier()
    af = smem_a.load(a_dot_layout)
    bf = smem_b.permute((1, 0)).load(b_dot_layout)
    return rdna4.wmma(af, bf, acc)


@gluon.jit
def _gluon_epilogue_store(
    acc,
    a_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    compact_to_pair_ptr,
    pid_n,
    m_start,
    tile_len,
    out_features,
    top_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    wmma_layout: gl.constexpr,
    has_bias: gl.constexpr,
    accumulator_seed: gl.constexpr,
    write_raw_int32: gl.constexpr,
    gather_free: gl.constexpr,
):
    if accumulator_seed != 0:
        acc = acc - accumulator_seed

    is_32bit: gl.constexpr = write_raw_int32 or (out_ptr.dtype.element_ty == gl.float32)
    store_vec: gl.constexpr = 4 if (is_32bit or block_n < 64) else 8
    out_store_layout: gl.constexpr = gl.BlockedLayout(
        [1, store_vec], [4, 8], [num_warps_cfg, 1], [1, 0]
    )

    if write_raw_int32:
        ep_val = gl.convert_layout(acc, out_store_layout)
    else:
        ep_m = gl.arange(0, block_m, layout=gl.SliceLayout(1, wmma_layout))
        ep_n = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(0, wmma_layout))
        m_mask = ep_m < tile_len
        n_mask = ep_n < out_features
        if gather_free:
            orig_pair_ep = gl.load(compact_to_pair_ptr + m_start + ep_m, mask=m_mask, other=-1)
            pair_valid_ep = m_mask & (orig_pair_ep >= 0)
            safe_pair_ep = gl.where(pair_valid_ep, orig_pair_ep, 0)
            a_sc = gl.load(a_scale_ptr + (safe_pair_ep // top_k), mask=pair_valid_ep, other=0.0)
        else:
            a_sc = gl.load(a_scale_ptr + m_start + ep_m, mask=m_mask, other=0.0)
        r_sc = gl.load(r_scale_ptr + ep_n, mask=n_mask, other=0.0)
        out_f32 = (acc.to(gl.float32) * a_sc[:, None]) * r_sc[None, :]
        if has_bias:
            bias = gl.load(bias_ptr + ep_n, mask=n_mask, other=0.0).to(gl.float32)
            out_f32 = out_f32 + bias[None, :]
        out_typed = out_f32.to(out_ptr.dtype.element_ty)
        ep_val = gl.convert_layout(out_typed, out_store_layout)

    om = gl.arange(0, block_m, layout=gl.SliceLayout(1, out_store_layout))
    on = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(0, out_store_layout))
    o_mask = (om[:, None] < tile_len) & (on[None, :] < out_features)
    out_off = (m_start + om).to(gl.int64)[:, None] * out_features.to(gl.int64) + on.to(gl.int64)[
        None, :
    ]
    gl.store(out_ptr + out_off, ep_val, mask=o_mask)


@gluon.jit
def gluon_w8a8_tile_matmul(
    a_ptr,
    a_scale_ptr,
    bs_u32_ptr,
    b_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    row_offsets_ptr,
    pid_n,
    m_start,
    tile_len,
    out_features,
    blocks_per_row,
    bytes_per_block,
    step_bits,
    num_wide_steps,
    max_words,
    blk_start,
    blk_end,
    compact_to_pair_ptr,
    top_k,
    slot_align_bits,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    accumulator_seed: gl.constexpr,
    variable_rows: gl.constexpr = False,
    has_align: gl.constexpr = False,
    write_raw_int32: gl.constexpr = False,
    gather_free: gl.constexpr = False,
    b_threads_m: gl.constexpr = 2,
    decode_pos: gl.constexpr = 0,
    evict_b: gl.constexpr = False,
):
    """Decode uniform or variable-row Trellis v4 blocks into LDS and accumulate INT8 WMMAs."""
    if tile_len <= 0:
        return

    k_chunks: gl.constexpr = block_size // block_k
    gl.static_assert((k_chunks >= 1) & (k_chunks <= 4))
    b_u32_cols: gl.constexpr = block_k // 4

    if num_warps_cfg == 32:
        warp_bases: gl.constexpr = (
            [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1]]
            if warps_m == 16
            else [[1, 0], [2, 0], [4, 0], [0, 1], [0, 2]]
        )
    elif num_warps_cfg == 16:
        warp_bases: gl.constexpr = (
            [[1, 0], [2, 0], [4, 0], [0, 1]] if warps_m == 8 else [[1, 0], [2, 0], [0, 1], [0, 2]]
        )
    elif num_warps_cfg == 8:
        warp_bases: gl.constexpr = (
            [[1, 0], [2, 0], [0, 1]]
            if warps_m == 4
            else ([[1, 0], [0, 1], [0, 2]] if warps_m == 2 else [[0, 1], [0, 2], [0, 4]])
        )
    elif num_warps_cfg == 4:
        warp_bases: gl.constexpr = [[0, 1], [0, 2]] if warps_m == 1 else [[1, 0], [0, 1]]
    else:
        warp_bases: gl.constexpr = [[0, 1]] if warps_m == 1 else [[1, 0]]

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=2, transposed=True, warp_bases=warp_bases
    )
    a_dot_layout: gl.constexpr = gl.DotOperandLayout(0, wmma_layout, k_width=8)
    b_dot_layout: gl.constexpr = gl.DotOperandLayout(1, wmma_layout, k_width=8)

    per_phase: gl.constexpr = 2 if block_k == 64 else 1
    max_phase: gl.constexpr = 8 if block_k == 64 else 16
    smem_a_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=per_phase, max_phase=max_phase, order=[1, 0]
    )
    smem_b_i8_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=per_phase, max_phase=max_phase, order=[1, 0]
    )
    smem_b_u32_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=2, per_phase=per_phase, max_phase=max_phase, order=[1, 0]
    )

    smem_a = gl.allocate_shared_memory(gl.int8, [block_m, block_k], smem_a_layout)
    smem_b = gl.allocate_shared_memory(gl.int8, [block_n, block_k], smem_b_i8_layout)
    smem_b_u32 = smem_b.reinterpret(gl.uint32, [block_n, b_u32_cols], smem_b_u32_layout)

    a_k_threads: gl.constexpr = block_k // 16
    a_m_threads: gl.constexpr = 32 // a_k_threads
    a_load_layout: gl.constexpr = gl.BlockedLayout(
        [1, 16], [a_m_threads, a_k_threads], [num_warps_cfg, 1], [1, 0]
    )
    b_threads_k: gl.constexpr = 32 // b_threads_m
    k_per_thread: gl.constexpr = b_u32_cols // b_threads_k
    b_dec_layout: gl.constexpr = gl.BlockedLayout(
        [1, k_per_thread], [b_threads_m, b_threads_k], [num_warps_cfg, 1], [1, 0]
    )

    offs_m_a = gl.arange(0, block_m, layout=gl.SliceLayout(1, a_load_layout))
    rk_a = gl.arange(0, block_k, layout=gl.SliceLayout(0, a_load_layout))
    if gather_free:
        m_valid_a = offs_m_a < tile_len
        orig_pair_a = gl.load(compact_to_pair_ptr + m_start + offs_m_a, mask=m_valid_a, other=-1)
        safe_pair_a = gl.where(m_valid_a & (orig_pair_a >= 0), orig_pair_a, 0)
        rm_a_safe = safe_pair_a // top_k
    else:
        rm_a_safe = m_start + gl.minimum(offs_m_a, tile_len - 1)
    bpr_u32 = blocks_per_row.to(gl.uint32)
    blk_start_u32 = gl.full((), blk_start, gl.uint32)
    align_u32 = gl.full((), slot_align_bits, gl.uint32)
    k_stride_u32 = bpr_u32 * block_size
    a_off = (
        rm_a_safe.to(gl.uint32)[:, None] * k_stride_u32
        + rk_a.to(gl.uint32)[None, :]
        + blk_start_u32 * block_size
    )

    rn_b = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_dec_layout))
    rn_b_safe = gl.minimum(rn_b, out_features - 1)
    gk = gl.arange(0, b_u32_cols, layout=gl.SliceLayout(0, b_dec_layout)).to(gl.uint32)
    zero_b = gl.zeros([block_n, b_u32_cols], gl.uint32, layout=b_dec_layout)
    rnd_b = gl.full([block_n, b_u32_cols], 128, gl.int32, layout=b_dec_layout)

    if variable_rows:
        base_off_bytes = gl.load(row_offsets_ptr).to(gl.uint32)
        row_off_bytes = gl.load(row_offsets_ptr + rn_b_safe).to(gl.uint32)
        row_next_bytes = gl.load(row_offsets_ptr + rn_b_safe + 1).to(gl.uint32)
        rel_off_bytes = row_off_bytes - base_off_bytes
        row_w = row_next_bytes - row_off_bytes
        wpb_step = (row_w >> 2)[:, None]
        blk_word_base = ((rel_off_bytes >> 2) * bpr_u32 + blk_start_u32 * (row_w >> 2))[:, None]
    else:
        row_w = gl.full((), bytes_per_block, gl.uint32)
        wpb_step = gl.full((), bytes_per_block >> 2, gl.uint32)
        blk_word_base = ((rn_b_safe.to(gl.uint32) * bpr_u32 + blk_start_u32) * wpb_step)[:, None]

    sbit0_0, d1_0 = _gluon_v2_bit_params_sub(
        0,
        gk,
        zero_b,
        row_w,
        step_bits,
        num_wide_steps,
        block_size=block_size,
        block_k=block_k,
        variable_rows=variable_rows,
    )
    chunk_bits_shift: gl.constexpr = 3 if k_chunks == 1 else (2 if k_chunks == 2 else 1)
    if variable_rows:
        chunk_bits = (row_w << chunk_bits_shift)[:, None]
    else:
        chunk_bits = bytes_per_block.to(gl.uint32) << chunk_bits_shift

    bsc_off = (rn_b_safe.to(gl.uint32) * bpr_u32 + blk_start_u32)[:, None] + zero_b
    acc = gl.full([block_m, block_n], accumulator_seed, gl.int32, layout=wmma_layout)
    last_word = (gl.maximum(max_words, 1) - 1).to(gl.uint32)

    if blk_start < blk_end:
        total_chunks = (blk_end - blk_start) * k_chunks
        if has_align:
            if slot_align_bits == 0:
                acc = _gluon_pipelined_loop(
                    a_ptr, bs_u32_ptr, b_scale_ptr, smem_a, smem_b, smem_b_u32, acc, a_off,
                    blk_word_base, bsc_off, gk, zero_b, row_w, wpb_step, step_bits, num_wide_steps,
                    align_u32, sbit0_0, d1_0, chunk_bits, last_word, total_chunks, rnd_b,
                    k_chunks=k_chunks, block_size=block_size, block_k=block_k,
                    variable_rows=variable_rows, has_align=False, decode_pos=decode_pos,
                    evict_b=evict_b, a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout,
                )  # fmt: skip
            else:
                acc = _gluon_pipelined_loop(
                    a_ptr, bs_u32_ptr, b_scale_ptr, smem_a, smem_b, smem_b_u32, acc, a_off,
                    blk_word_base, bsc_off, gk, zero_b, row_w, wpb_step, step_bits, num_wide_steps,
                    align_u32, sbit0_0, d1_0, chunk_bits, last_word, total_chunks, rnd_b,
                    k_chunks=k_chunks, block_size=block_size, block_k=block_k,
                    variable_rows=variable_rows, has_align=True, decode_pos=decode_pos,
                    evict_b=evict_b, a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout,
                )  # fmt: skip
        else:
            acc = _gluon_pipelined_loop(
                a_ptr, bs_u32_ptr, b_scale_ptr, smem_a, smem_b, smem_b_u32, acc, a_off,
                blk_word_base, bsc_off, gk, zero_b, row_w, wpb_step, step_bits, num_wide_steps,
                align_u32, sbit0_0, d1_0, chunk_bits, last_word, total_chunks, rnd_b,
                k_chunks=k_chunks, block_size=block_size, block_k=block_k,
                variable_rows=variable_rows, has_align=False, decode_pos=decode_pos,
                evict_b=evict_b, a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout,
            )  # fmt: skip

    _gluon_epilogue_store(
        acc,
        a_scale_ptr,
        r_scale_ptr,
        bias_ptr,
        out_ptr,
        compact_to_pair_ptr,
        pid_n,
        m_start,
        tile_len,
        out_features,
        top_k,
        block_m=block_m,
        block_n=block_n,
        num_warps_cfg=num_warps_cfg,
        wmma_layout=wmma_layout,
        has_bias=has_bias,
        accumulator_seed=accumulator_seed,
        write_raw_int32=write_raw_int32,
        gather_free=gather_free,
    )


@gluon.jit
def gluon_bpermute2_1src(src, a0, a1):
    """Batch 2 wave32 cross-lane register reads from 1 source with a single DS wait."""
    return gl.inline_asm_elementwise(
        asm=("ds_bpermute_b32 $0, $3, $2;\n\tds_bpermute_b32 $1, $4, $2;\n\ts_wait_dscnt 0x0;"),
        constraints="=&v,=&v,v,v,v",
        args=[src.to(gl.uint32), a0, a1],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_bpermute2_2row_1src(src0, src1, a0, a1):
    """Batch 4 wave32 cross-lane reads across 2 rows from 1 source each with a single DS wait."""
    return gl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $6, $4;\n\t"
            "ds_bpermute_b32 $1, $7, $4;\n\t"
            "ds_bpermute_b32 $2, $6, $5;\n\t"
            "ds_bpermute_b32 $3, $7, $5;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v",
        args=[src0.to(gl.uint32), src1.to(gl.uint32), a0, a1],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_bpermute4_1src(src, a0, a1, a2, a3):
    """Batch 4 wave32 cross-lane register reads from 1 source with a single DS wait."""
    return gl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $5, $4;\n\t"
            "ds_bpermute_b32 $1, $6, $4;\n\t"
            "ds_bpermute_b32 $2, $7, $4;\n\t"
            "ds_bpermute_b32 $3, $8, $4;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[src.to(gl.uint32), a0, a1, a2, a3],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_bpermute4_2row_1src(src0, src1, a0, a1, a2, a3):
    """Batch 8 wave32 cross-lane reads across 2 rows from 1 source each with a single DS wait."""
    return gl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $10, $8;\n\t"
            "ds_bpermute_b32 $1, $11, $8;\n\t"
            "ds_bpermute_b32 $2, $12, $8;\n\t"
            "ds_bpermute_b32 $3, $13, $8;\n\t"
            "ds_bpermute_b32 $4, $10, $9;\n\t"
            "ds_bpermute_b32 $5, $11, $9;\n\t"
            "ds_bpermute_b32 $6, $12, $9;\n\t"
            "ds_bpermute_b32 $7, $13, $9;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=[src0.to(gl.uint32), src1.to(gl.uint32), a0, a1, a2, a3],
        dtype=(
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
        ),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_bpermute4_2src(we, wo, ae_a, ao_a, ae_b, ao_b):
    """Batch 4 wave32 cross-lane register reads from ``(we, wo)`` with a single DS wait."""
    return gl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $6, $4;\n\t"
            "ds_bpermute_b32 $1, $7, $5;\n\t"
            "ds_bpermute_b32 $2, $8, $4;\n\t"
            "ds_bpermute_b32 $3, $9, $5;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=[we.to(gl.uint32), wo.to(gl.uint32), ae_a, ao_a, ae_b, ao_b],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_dot4_i32_i8(a, b, acc):
    """Accumulate packed 4xINT8 dot product into an INT32 accumulator via ``v_dot4_i32_i8``."""
    return gl.inline_asm_elementwise(
        asm="v_dot4_i32_i8 $0, $1, $2, $3;",
        constraints="=v,v,v,v",
        args=[a, b, acc],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


__all__ = [
    "gluon_bpermute2_1src",
    "gluon_bpermute2_2row_1src",
    "gluon_bpermute4_1src",
    "gluon_bpermute4_2row_1src",
    "gluon_bpermute4_2src",
    "gluon_decode_v2_4w_int8",
    "gluon_decode_v2_8w_int8",
    "gluon_dot4_i32_i8",
    "gluon_unpack2_states_18",
    "gluon_unpack4_states_18",
    "gluon_w8a8_compiler_options",
    "gluon_w8a8_tile_matmul",
    "pack_4_fixedpt_int8_u32",
    "packed32_u24_sad_2states_4_numerators_i32",
    "u24_sad_lcg_numerator_pair_i32",
]
