"""AMD RDNA4 inline-GCN Trellis decode, INT8 dot4, and Gluon INT8 primitives."""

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

from .._layout import CODE_OFFSET, LCG_INCREMENT, LCG_MULTIPLIER, UE4M4_BIAS

if LCG_INCREMENT != 0 or LCG_MULTIPLIER != 0x009E3779 or CODE_OFFSET != 510:
    raise AssertionError(
        f"AMD RDNA4 u24/sad_u8 ISA hardcodes A=0x009E3779, B=0, offset=510; "
        f"got A={LCG_MULTIPLIER:#x}, B={LCG_INCREMENT}, offset={CODE_OFFSET}"
    )

_NEG_CODE_OFFSET = tl.constexpr(-CODE_OFFSET)
_UE4M4_EXP_OFFSET = gl.constexpr((127 - UE4M4_BIAS) << 23)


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
def u24_sad_lcg_numerator_i32(state: tl.tensor) -> tl.tensor:
    """Compute signed u24 LCG byte-sum numerator via ``v_mul_u32_u24`` + ``v_sad_u8``."""
    offset = tl.full(state.shape, _NEG_CODE_OFFSET, tl.int32)
    return tl.inline_asm_elementwise(
        asm="v_mul_u32_u24 $0, 0x9e3779, $1;\n\tv_sad_u8 $0, $0, 0, $2;",
        constraints="=&v,v,v",
        args=[state.to(tl.uint32), offset],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def packed32_u24_sad_4_numerators_i32(
    w0: tl.tensor,
    w1: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
    d2: tl.tensor,
    d3: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Extract 4 consecutive 16-bit states from ``w0, w1`` and decode u24 numerators.

    Requires ``d3 = sb3 - sb0 <= 16``, which holds whenever ``block_bits <= 5 * block_size``.
    """
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    d2_b = d2.to(tl.uint32) + zero_u
    d3_b = d3.to(tl.uint32) + zero_u
    offset = tl.full(w0.shape, _NEG_CODE_OFFSET, tl.int32)
    return tl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $5, $4, $6;\n\t"
            "v_bfe_u32 $1, $0, $7, 16;\n\t"
            "v_bfe_u32 $2, $0, $8, 16;\n\t"
            "v_bfe_u32 $3, $0, $9, 16;\n\t"
            "v_and_b32 $0, 0xffff, $0;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $1;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $3;\n\t"
            "v_sad_u8 $0, $0, 0, $10;\n\t"
            "v_sad_u8 $1, $1, 0, $10;\n\t"
            "v_sad_u8 $2, $2, 0, $10;\n\t"
            "v_sad_u8 $3, $3, 0, $10;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v,v",
        args=[w0.to(tl.uint32), w1.to(tl.uint32), rel0_b, d1_b, d2_b, d3_b, offset],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def packed32_u24_sad_4_numerators_3word_i32(
    w0: tl.tensor,
    w1: tl.tensor,
    w2: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
    d2: tl.tensor,
    rel3: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Extract 4 consecutive 16-bit states across ``(w0, w1, w2)`` in 32-bit ISA (2..6 bpw)."""
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    w0_u = w0.to(tl.uint32)
    w1_u = w1.to(tl.uint32)
    w2_u = w2.to(tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    d2_b = d2.to(tl.uint32) + zero_u
    rel3_b = rel3.to(tl.uint32) + zero_u
    lo3 = tl.where(rel3_b < 32, w0_u, w1_u)
    hi3 = tl.where(rel3_b < 32, w1_u, w2_u)
    offset = tl.full(w0.shape, _NEG_CODE_OFFSET, tl.int32)
    return tl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $5, $4, $6;\n\t"
            "v_bfe_u32 $1, $0, $7, 16;\n\t"
            "v_bfe_u32 $2, $0, $8, 16;\n\t"
            "v_and_b32 $0, 0xffff, $0;\n\t"
            "v_alignbit_b32 $3, $10, $9, $11;\n\t"
            "v_and_b32 $3, 0xffff, $3;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $1;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $3;\n\t"
            "v_sad_u8 $0, $0, 0, $12;\n\t"
            "v_sad_u8 $1, $1, 0, $12;\n\t"
            "v_sad_u8 $2, $2, 0, $12;\n\t"
            "v_sad_u8 $3, $3, 0, $12;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,v",
        args=[w0_u, w1_u, rel0_b, d1_b, d2_b, lo3, hi3, rel3_b, offset],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def pack_4_scaled_int8_u32(v0, v1, v2, v3):
    """RNE-round and clamp four FP32 values to ``[-127, 127]`` and pack into u32 via ``v_perm``."""
    q0 = tl.clamp(v0 + 12582912.0, 12582785.0, 12583039.0).to(tl.uint32, bitcast=True)
    q1 = tl.clamp(v1 + 12582912.0, 12582785.0, 12583039.0).to(tl.uint32, bitcast=True)
    q2 = tl.clamp(v2 + 12582912.0, 12582785.0, 12583039.0).to(tl.uint32, bitcast=True)
    q3 = tl.clamp(v3 + 12582912.0, 12582785.0, 12583039.0).to(tl.uint32, bitcast=True)
    packed, _ = tl.inline_asm_elementwise(
        asm=(
            "v_perm_b32 $0, $3, $2, 0x00000400;\n\t"
            "v_perm_b32 $1, $5, $4, 0x00000400;\n\t"
            "v_perm_b32 $0, $1, $0, 0x05040100;"
        ),
        constraints="=&v,=&v,v,v,v,v",
        args=[q0, q1, q2, q3],
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def gluon_decode_ue4m4(code):
    """Decode unsigned E4M4 (bias 15) scale bytes into exact finite FP32 multipliers."""
    c = code.to(gl.uint32)
    bits = (c << 19) + _UE4M4_EXP_OFFSET
    val = bits.to(gl.float32, bitcast=True)
    return gl.where(c == 0, 0.0, val)


@gluon.jit
def _gluon_load_b64_words(bs_u32_ptr, w_idx, evict_b: gl.constexpr):
    """Load adjacent ``(w0, w1)`` uint32 words with a single 4B-aligned ``global_load_b64``."""
    pair_ptr = (bs_u32_ptr + w_idx).to(gl.pointer_type(gl.uint64))
    w01 = gl.load(pair_ptr, eviction_policy="evict_first") if evict_b else gl.load(pair_ptr)
    return w01.to(gl.uint32), (w01 >> 32).to(gl.uint32)


@gluon.jit
def _gluon_pack_4_q_u32(f0, f1, f2, f3, sc, cb):
    """Scale biased FP32 numerators, RNE-clamp to INT8, and pack into u32 via ``v_perm_b32``."""
    # f_i = n_i + 1.5*2^23 (0x4b400000 + n_i via 0x4b3ffe02 bias in v_sad_u8);
    # cb = fma(sc, -12582912.0, 12582912.0), so fma(f_i, sc, cb) = n_i * sc + 12582912.0
    # with zero v_cvt_f32_i32 instructions and exact tie-to-even rounding in the low byte.
    q0 = gl.clamp(gl.fma(f0, sc, cb), 12582785.0, 12583039.0)
    q1 = gl.clamp(gl.fma(f1, sc, cb), 12582785.0, 12583039.0)
    q2 = gl.clamp(gl.fma(f2, sc, cb), 12582785.0, 12583039.0)
    q3 = gl.clamp(gl.fma(f3, sc, cb), 12582785.0, 12583039.0)
    packed, _ = gl.inline_asm_elementwise(
        asm=(
            "v_perm_b32 $0, $3, $2, 0x00000400;\n\t"
            "v_perm_b32 $1, $5, $4, 0x00000400;\n\t"
            "v_perm_b32 $0, $1, $0, 0x05040100;"
        ),
        constraints="=&v,=&v,v,v,v,v",
        args=[
            q0.to(gl.uint32, bitcast=True),
            q1.to(gl.uint32, bitcast=True),
            q2.to(gl.uint32, bitcast=True),
            q3.to(gl.uint32, bitcast=True),
        ],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def _gluon_decode_2w_nocvt(w0, w1, rel0, d123, sc, cb):
    """Extract 4 LE states from ``(w0, w1)`` (<= 5.0 bpw), quantize, and pack into u32."""
    f0, f1, f2, f3, _ = gl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $6, $5, $7;\n\t"
            "v_bfe_u32 $1, $0, $8, 16;\n\t"
            "v_lshrrev_b32 $4, 8, $8;\n\t"
            "v_bfe_u32 $2, $0, $4, 16;\n\t"
            "v_lshrrev_b32 $4, 16, $8;\n\t"
            "v_bfe_u32 $3, $0, $4, 16;\n\t"
            "v_and_b32 $0, 0xffff, $0;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $1;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $3;\n\t"
            "v_sad_u8 $0, $0, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $1, $1, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $2, $2, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $3, $3, 0, 0x4b3ffe02;"
        ),
        constraints="=&v,=&v,=&v,=&v,=&v,v,v,v,v",
        args=[w0, w1, rel0, d123],
        dtype=(gl.float32, gl.float32, gl.float32, gl.float32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return _gluon_pack_4_q_u32(f0, f1, f2, f3, sc, cb)


@gluon.jit
def _gluon_decode_3w_nocvt(w0, w1, w2, rel0, d123, sc, cb):
    """Extract 4 LE states across ``(w0, w1, w2)`` (2.0..6.0 bpw) without SGPR lane masks."""
    # rel3 = rel0 + (d123 >> 16) lies in [0, 49], so bit 5 selects [w0, w1] vs [w1, w2].
    # Computing the mask with v_bfe_i32 + v_bfi_b32 avoids holding per-element i1 SGPR masks.
    f0, f1, f2, f3, _, _ = gl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $7, $6, $9;\n\t"
            "v_bfe_u32 $1, $0, $10, 16;\n\t"
            "v_lshrrev_b32 $4, 8, $10;\n\t"
            "v_bfe_u32 $2, $0, $4, 16;\n\t"
            "v_and_b32 $0, 0xffff, $0;\n\t"
            "v_lshrrev_b32 $4, 16, $10;\n\t"
            "v_add_nc_u32 $3, $9, $4;\n\t"
            "v_bfe_i32 $4, $3, 5, 1;\n\t"
            "v_bfi_b32 $5, $4, $7, $6;\n\t"
            "v_bfi_b32 $4, $4, $8, $7;\n\t"
            "v_alignbit_b32 $3, $4, $5, $3;\n\t"
            "v_and_b32 $3, 0xffff, $3;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $1;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $3;\n\t"
            "v_sad_u8 $0, $0, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $1, $1, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $2, $2, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $3, $3, 0, 0x4b3ffe02;"
        ),
        constraints="=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[w0, w1, w2, rel0, d123],
        dtype=(gl.float32, gl.float32, gl.float32, gl.float32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return _gluon_pack_4_q_u32(f0, f1, f2, f3, sc, cb)


@gluon.jit
def _gluon_bit_params_sub(
    sub,
    gk,
    zero_b,
    row_w,
    step_bits,
    num_wide_steps,
    slot_align_bits,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    variable_rows: gl.constexpr,
):
    """Compute ``(sbit0, packed_d123)`` for one K-chunk in ``b_dec_layout``."""
    s0_1d = (sub * block_k + gk * 4).to(gl.uint32)
    if variable_rows:
        code_bits = (row_w - 4) << 3
        sb = (code_bits // block_size)[:, None]
        wd = (code_bits - (code_bits // block_size) * block_size)[:, None]
        s0 = s0_1d[None, :]
        b0 = sb * s0
        p0 = wd * (s0 + 1)
        sbit0 = b0 + (p0 // block_size)
        sbit1 = b0 + sb + ((p0 + wd) // block_size)
        sbit2 = b0 + (sb << 1) + ((p0 + (wd << 1)) // block_size)
        sbit3 = b0 + sb * 3 + ((p0 + wd * 3) // block_size)
        d123 = (sbit1 - sbit0) | ((sbit2 - sbit0) << 8) | ((sbit3 - sbit0) << 16)
        return sbit0 + slot_align_bits, d123
    sb_u = (gk * 0 + step_bits).to(gl.uint32)
    wd_u = (gk * 0 + num_wide_steps).to(gl.uint32)
    b0 = sb_u * s0_1d
    p0 = wd_u * (s0_1d + 1)
    sbit0 = b0 + (p0 // block_size)
    sbit1 = b0 + sb_u + ((p0 + wd_u) // block_size)
    sbit2 = b0 + (sb_u << 1) + ((p0 + (wd_u << 1)) // block_size)
    sbit3 = b0 + sb_u * 3 + ((p0 + wd_u * 3) // block_size)
    d123_1d = (sbit1 - sbit0) | ((sbit2 - sbit0) << 8) | ((sbit3 - sbit0) << 16)
    return (sbit0 + slot_align_bits)[None, :] + zero_b, d123_1d[None, :] + zero_b


@gluon.jit
def _gluon_decode_tier(w0, w1, w2, rel0, d123, sc, cb, tier: gl.constexpr):
    """Dispatch compile-time decode tier: 0=2w fast, 1=3w zero-w2, 2=3w full."""
    if tier == 0:
        return _gluon_decode_2w_nocvt(w0, w1, rel0, d123, sc, cb)
    if tier == 1:
        return _gluon_decode_3w_nocvt(w0, w1, gl.zeros_like(w0), rel0, d123, sc, cb)
    return _gluon_decode_3w_nocvt(w0, w1, w2, rel0, d123, sc, cb)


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
    slot_align_bits,
    sbit0_0,
    d123_0,
    chunk_bits,
    last_word,
    total_chunks,
    k_chunks: gl.constexpr,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    variable_rows: gl.constexpr,
    tier: gl.constexpr,
    decode_pos: gl.constexpr,
    evict_b: gl.constexpr,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
):
    """Run a 1-stage VGPR-prefetched LDS WMMA loop with zero inner-loop branches."""
    rel0_const = sbit0_0 & 31
    if k_chunks == 1:
        blk_word_base = blk_word_base + (sbit0_0 >> 5)
    sbit0_cur = sbit0_0

    # Prologue (chunk 0)
    b_sc_u8 = (
        gl.load(b_scale_ptr + bsc_off, eviction_policy="evict_first")
        if evict_b
        else gl.load(b_scale_ptr + bsc_off)
    )
    if k_chunks == 1:
        w_idx = blk_word_base
        rel0 = rel0_const
        d123_cur = d123_0
    else:
        w_idx = blk_word_base + (sbit0_cur >> 5)
        rel0 = sbit0_cur & 31
        d123_cur = d123_0

    w0, w1 = _gluon_load_b64_words(bs_u32_ptr, w_idx, evict_b)
    if tier == 2:
        w2_step = ((gl.full((), 48, gl.uint32) - (rel0 + (d123_cur >> 16))) >> 31) << 1
        w2_idx = gl.minimum(w_idx + w2_step, last_word)
        w2 = (
            gl.load(bs_u32_ptr + w2_idx, eviction_policy="evict_first")
            if evict_b
            else gl.load(bs_u32_ptr + w2_idx)
        )
    else:
        w2 = w0
    a_val = gl.load(a_ptr + a_off)
    a_off += block_k

    sc = gluon_decode_ue4m4(b_sc_u8)
    cb = gl.fma(sc, -12582912.0, 12582912.0)
    packed = _gluon_decode_tier(w0, w1, w2, rel0, d123_cur, sc, cb, tier=tier)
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
            w_idx = blk_word_base
            rel0 = rel0_const
            d123_cur = d123_0
        elif k_chunks == 3:
            sbit0_sub, d123_cur = _gluon_bit_params_sub(
                sub,
                gk,
                zero_b,
                row_w,
                step_bits,
                num_wide_steps,
                slot_align_bits,
                block_size=block_size,
                block_k=block_k,
                variable_rows=variable_rows,
            )
            w_idx = blk_word_base + (sbit0_sub >> 5)
            rel0 = sbit0_sub & 31
        else:
            w_idx = blk_word_base + (sbit0_cur >> 5)
            rel0 = sbit0_cur & 31
            d123_cur = d123_0

        w0, w1 = _gluon_load_b64_words(bs_u32_ptr, w_idx, evict_b)
        if tier == 2:
            w2_step = ((gl.full((), 48, gl.uint32) - (rel0 + (d123_cur >> 16))) >> 31) << 1
            w2_idx = gl.minimum(w_idx + w2_step, last_word)
            w2 = (
                gl.load(bs_u32_ptr + w2_idx, eviction_policy="evict_first")
                if evict_b
                else gl.load(bs_u32_ptr + w2_idx)
            )
        a_val = gl.load(a_ptr + a_off)
        a_off += block_k

        if decode_pos == 1 and block_k == 64:
            af0 = smem_a.slice(0, 16, dim=1).load(a_dot_layout)
            bf0 = smem_b.slice(0, 16, dim=1).permute((1, 0)).load(b_dot_layout)
            acc = rdna4.wmma(af0, bf0, acc)
            if sub == 0:
                sc = gluon_decode_ue4m4(b_sc_u8)
                cb = gl.fma(sc, -12582912.0, 12582912.0)
            packed = _gluon_decode_tier(w0, w1, w2, rel0, d123_cur, sc, cb, tier=tier)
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
                sc = gluon_decode_ue4m4(b_sc_u8)
                cb = gl.fma(sc, -12582912.0, 12582912.0)
            packed = _gluon_decode_tier(w0, w1, w2, rel0, d123_cur, sc, cb, tier=tier)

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
    needs_w2: gl.constexpr,
    accumulator_seed: gl.constexpr,
    variable_rows: gl.constexpr = False,
    write_raw_int32: gl.constexpr = False,
    gather_free: gl.constexpr = False,
    b_threads_m: gl.constexpr = 2,
    decode_pos: gl.constexpr = 0,
    evict_b: gl.constexpr = False,
):
    """Decode uniform or variable-row Trellis blocks into LDS and accumulate INT8 WMMAs."""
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

    sbit0_0, d123_0 = _gluon_bit_params_sub(
        0,
        gk,
        zero_b,
        row_w,
        step_bits,
        num_wide_steps,
        align_u32,
        block_size=block_size,
        block_k=block_k,
        variable_rows=variable_rows,
    )
    chunk_bits_shift: gl.constexpr = 3 if k_chunks == 1 else (2 if k_chunks == 2 else 1)
    if variable_rows:
        chunk_bits = ((row_w - 4) << chunk_bits_shift)[:, None]
    else:
        chunk_bits = (bytes_per_block - 4).to(gl.uint32) << chunk_bits_shift

    bsc_off = (rn_b_safe.to(gl.uint32) * bpr_u32 + blk_start_u32)[:, None] + zero_b
    acc = gl.full([block_m, block_n], accumulator_seed, gl.int32, layout=wmma_layout)
    last_word = (gl.maximum(max_words, 1) - 1).to(gl.uint32)

    if blk_start < blk_end:
        total_chunks = (blk_end - blk_start) * k_chunks
        max_5bpw: gl.constexpr = (5 * block_size) // 8 + 4
        max_55bpw: gl.constexpr = (11 * block_size) // 16 + 4
        max_6bpw: gl.constexpr = (6 * block_size) // 8 + 4

        if variable_rows:
            any_gt5 = gl.max(row_w, axis=0) > max_5bpw
            any_need_w2 = (
                gl.max(gl.where((row_w > max_55bpw) & (row_w < max_6bpw), 1, 0), axis=0) != 0
            )
            if not any_gt5:
                acc = _gluon_pipelined_loop(
                    a_ptr, bs_u32_ptr, b_scale_ptr, smem_a, smem_b, smem_b_u32, acc, a_off,
                    blk_word_base, bsc_off, gk, zero_b, row_w, wpb_step, step_bits, num_wide_steps,
                    align_u32, sbit0_0, d123_0, chunk_bits, last_word, total_chunks,
                    k_chunks=k_chunks, block_size=block_size, block_k=block_k, variable_rows=True,
                    tier=0, decode_pos=decode_pos, evict_b=evict_b, a_dot_layout=a_dot_layout,
                    b_dot_layout=b_dot_layout,
                )  # fmt: skip
            elif not any_need_w2:
                acc = _gluon_pipelined_loop(
                    a_ptr, bs_u32_ptr, b_scale_ptr, smem_a, smem_b, smem_b_u32, acc, a_off,
                    blk_word_base, bsc_off, gk, zero_b, row_w, wpb_step, step_bits, num_wide_steps,
                    align_u32, sbit0_0, d123_0, chunk_bits, last_word, total_chunks,
                    k_chunks=k_chunks, block_size=block_size, block_k=block_k, variable_rows=True,
                    tier=1, decode_pos=decode_pos, evict_b=evict_b, a_dot_layout=a_dot_layout,
                    b_dot_layout=b_dot_layout,
                )  # fmt: skip
            else:
                acc = _gluon_pipelined_loop(
                    a_ptr, bs_u32_ptr, b_scale_ptr, smem_a, smem_b, smem_b_u32, acc, a_off,
                    blk_word_base, bsc_off, gk, zero_b, row_w, wpb_step, step_bits, num_wide_steps,
                    align_u32, sbit0_0, d123_0, chunk_bits, last_word, total_chunks,
                    k_chunks=k_chunks, block_size=block_size, block_k=block_k, variable_rows=True,
                    tier=2, decode_pos=decode_pos, evict_b=evict_b, a_dot_layout=a_dot_layout,
                    b_dot_layout=b_dot_layout,
                )  # fmt: skip
        elif not needs_w2:
            acc = _gluon_pipelined_loop(
                a_ptr, bs_u32_ptr, b_scale_ptr, smem_a, smem_b, smem_b_u32, acc, a_off,
                blk_word_base, bsc_off, gk, zero_b, row_w, wpb_step, step_bits, num_wide_steps,
                align_u32, sbit0_0, d123_0, chunk_bits, last_word, total_chunks,
                k_chunks=k_chunks, block_size=block_size, block_k=block_k, variable_rows=False,
                tier=0, decode_pos=decode_pos, evict_b=evict_b, a_dot_layout=a_dot_layout,
                b_dot_layout=b_dot_layout,
            )  # fmt: skip
        else:
            uniform_needs_w2 = (bytes_per_block > max_55bpw) & (bytes_per_block < max_6bpw)
            if not uniform_needs_w2:
                acc = _gluon_pipelined_loop(
                    a_ptr, bs_u32_ptr, b_scale_ptr, smem_a, smem_b, smem_b_u32, acc, a_off,
                    blk_word_base, bsc_off, gk, zero_b, row_w, wpb_step, step_bits, num_wide_steps,
                    align_u32, sbit0_0, d123_0, chunk_bits, last_word, total_chunks,
                    k_chunks=k_chunks, block_size=block_size, block_k=block_k, variable_rows=False,
                    tier=1, decode_pos=decode_pos, evict_b=evict_b, a_dot_layout=a_dot_layout,
                    b_dot_layout=b_dot_layout,
                )  # fmt: skip
            else:
                acc = _gluon_pipelined_loop(
                    a_ptr, bs_u32_ptr, b_scale_ptr, smem_a, smem_b, smem_b_u32, acc, a_off,
                    blk_word_base, bsc_off, gk, zero_b, row_w, wpb_step, step_bits, num_wide_steps,
                    align_u32, sbit0_0, d123_0, chunk_bits, last_word, total_chunks,
                    k_chunks=k_chunks, block_size=block_size, block_k=block_k, variable_rows=False,
                    tier=2, decode_pos=decode_pos, evict_b=evict_b, a_dot_layout=a_dot_layout,
                    b_dot_layout=b_dot_layout,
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
def gluon_bpermute3_1src(src, a0, a1, a2):
    """Batch 3 wave32 cross-lane register reads from 1 source with a single DS wait."""
    return gl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $4, $3;\n\t"
            "ds_bpermute_b32 $1, $5, $3;\n\t"
            "ds_bpermute_b32 $2, $6, $3;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,v,v,v,v",
        args=[src.to(gl.uint32), a0, a1, a2],
        dtype=(gl.uint32, gl.uint32, gl.uint32),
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


@gluon.jit
def gluon_decode_int8_pack4_2w(w0, w1, rel0, d1, d2, d3, sc, cb):
    """Decode 4 LE states from ``(w0, w1)`` (<= 5.0 bpw), RNE-quantize, and pack 4xINT8 u32."""
    f0, f1, f2, f3 = gl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $5, $4, $6;\n\t"
            "v_bfe_u32 $1, $0, $7, 16;\n\t"
            "v_bfe_u32 $2, $0, $8, 16;\n\t"
            "v_bfe_u32 $3, $0, $9, 16;\n\t"
            "v_and_b32 $0, 0xffff, $0;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $1;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $3;\n\t"
            "v_sad_u8 $0, $0, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $1, $1, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $2, $2, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $3, $3, 0, 0x4b3ffe02;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=[w0.to(gl.uint32), w1.to(gl.uint32), rel0, d1, d2, d3],
        dtype=(gl.float32, gl.float32, gl.float32, gl.float32),
        is_pure=True,
        pack=1,
    )
    return _gluon_pack_4_q_u32(f0, f1, f2, f3, sc, cb)


@gluon.jit
def gluon_decode_int8_pack4_3w(w0, w1, w2, rel0, d1, d2, rel3, sc, cb):
    """Decode 4 LE states across ``(w0, w1, w2)`` (2..6 bpw), RNE-quantize, and pack 4xINT8 u32."""
    f0, f1, f2, f3 = gl.inline_asm_elementwise(
        asm=(
            "v_bfe_i32 $2, $10, 5, 1;\n\t"
            "v_bfi_b32 $1, $2, $5, $4;\n\t"
            "v_bfi_b32 $2, $2, $6, $5;\n\t"
            "v_alignbit_b32 $3, $2, $1, $10;\n\t"
            "v_and_b32 $3, 0xffff, $3;\n\t"
            "v_alignbit_b32 $0, $5, $4, $7;\n\t"
            "v_bfe_u32 $1, $0, $8, 16;\n\t"
            "v_bfe_u32 $2, $0, $9, 16;\n\t"
            "v_and_b32 $0, 0xffff, $0;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $1;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $3;\n\t"
            "v_sad_u8 $0, $0, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $1, $1, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $2, $2, 0, 0x4b3ffe02;\n\t"
            "v_sad_u8 $3, $3, 0, 0x4b3ffe02;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v,v",
        args=[w0.to(gl.uint32), w1.to(gl.uint32), w2.to(gl.uint32), rel0, d1, d2, rel3],
        dtype=(gl.float32, gl.float32, gl.float32, gl.float32),
        is_pure=True,
        pack=1,
    )
    return _gluon_pack_4_q_u32(f0, f1, f2, f3, sc, cb)


__all__ = [
    "gluon_bpermute2_1src",
    "gluon_bpermute3_1src",
    "gluon_bpermute4_1src",
    "gluon_bpermute4_2src",
    "gluon_decode_int8_pack4_2w",
    "gluon_decode_int8_pack4_3w",
    "gluon_decode_ue4m4",
    "gluon_dot4_i32_i8",
    "gluon_w8a8_compiler_options",
    "gluon_w8a8_tile_matmul",
    "pack_4_scaled_int8_u32",
    "packed32_u24_sad_4_numerators_3word_i32",
    "packed32_u24_sad_4_numerators_i32",
    "u24_sad_lcg_numerator_i32",
]
