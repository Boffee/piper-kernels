"""AMD RDNA4 inline-GCN Trellis decode, FP16x2 dot2, and Gluon INT8 primitives."""

# Triton/Gluon inline assembly helpers are typed dynamically by Triton's JIT compiler.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false, reportAttributeAccessIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import rdna4

from .._layout import CODE_OFFSET, LCG_INCREMENT, LCG_MULTIPLIER, UE4M4_BIAS

if LCG_INCREMENT != 0 or LCG_MULTIPLIER != 0x009E3779 or CODE_OFFSET != 510:
    raise AssertionError(
        f"AMD RDNA4 u24/sad_u8 ISA hardcodes A=0x009E3779, B=0, offset=510; "
        f"got A={LCG_MULTIPLIER:#x}, B={LCG_INCREMENT}, offset={CODE_OFFSET}"
    )

_NEG_CODE_OFFSET = tl.constexpr(-CODE_OFFSET)
_UE4M4_EXP_OFFSET = gl.constexpr((127 - UE4M4_BIAS) << 23)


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


@gluon.jit
def gluon_decode_ue4m4(code):
    """Decode unsigned E4M4 (bias 15) scale bytes into exact finite FP32 multipliers."""
    c = code.to(gl.uint32)
    bits = (c << 19) + _UE4M4_EXP_OFFSET
    val = bits.to(gl.float32, bitcast=True)
    return gl.where(c == 0, 0.0, val)


@gluon.jit
def decode_4_and_pack_u32_fast(w0, w1, rel0, d1, d2, d3, b_sc):
    """Extract 4 LE states from ``(w0, w1)``, decode, round/clamp INT8, and pack into u32."""
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm="""
        v_alignbit_b32 $0, $5, $4, $6;
        v_bfe_u32 $1, $0, $7, 16;
        v_bfe_u32 $2, $0, $8, 16;
        v_bfe_u32 $3, $0, $9, 16;
        v_and_b32 $0, 0xffff, $0;
        v_mul_u32_u24 $0, 0x9e3779, $0;
        v_mul_u32_u24 $1, 0x9e3779, $1;
        v_mul_u32_u24 $2, 0x9e3779, $2;
        v_mul_u32_u24 $3, 0x9e3779, $3;
        v_sad_u8 $0, $0, 0, -510;
        v_sad_u8 $1, $1, 0, -510;
        v_sad_u8 $2, $2, 0, -510;
        v_sad_u8 $3, $3, 0, -510;
        v_cvt_f32_i32 $0, $0;
        v_cvt_f32_i32 $1, $1;
        v_cvt_f32_i32 $2, $2;
        v_cvt_f32_i32 $3, $3;
        v_mul_f32 $0, $0, $10;
        v_mul_f32 $1, $1, $10;
        v_mul_f32 $2, $2, $10;
        v_mul_f32 $3, $3, $10;
        v_rndne_f32 $0, $0;
        v_rndne_f32 $1, $1;
        v_rndne_f32 $2, $2;
        v_rndne_f32 $3, $3;
        v_max_f32 $0, 0xc2fe0000, $0;
        v_max_f32 $1, 0xc2fe0000, $1;
        v_max_f32 $2, 0xc2fe0000, $2;
        v_max_f32 $3, 0xc2fe0000, $3;
        v_min_f32 $0, 0x42fe0000, $0;
        v_min_f32 $1, 0x42fe0000, $1;
        v_min_f32 $2, 0x42fe0000, $2;
        v_min_f32 $3, 0x42fe0000, $3;
        v_cvt_i32_f32 $0, $0;
        v_cvt_i32_f32 $1, $1;
        v_cvt_i32_f32 $2, $2;
        v_cvt_i32_f32 $3, $3;
        v_perm_b32 $0, $1, $0, 0x00000400;
        v_perm_b32 $2, $3, $2, 0x00000400;
        v_perm_b32 $0, $2, $0, 0x05040100;
        """,
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v,v",
        args=[w0, w1, rel0, d1, d2, d3, b_sc],
        dtype=(gl.uint32, gl.int32, gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def decode_4_and_pack_u32_wide(st0, st1, st2, st3, b_sc):
    """Decode 4 already-extracted 16-bit states, round/clamp INT8, and pack into u32."""
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm="""
        v_mul_u32_u24 $0, 0x9e3779, $4;
        v_mul_u32_u24 $1, 0x9e3779, $5;
        v_mul_u32_u24 $2, 0x9e3779, $6;
        v_mul_u32_u24 $3, 0x9e3779, $7;
        v_sad_u8 $0, $0, 0, -510;
        v_sad_u8 $1, $1, 0, -510;
        v_sad_u8 $2, $2, 0, -510;
        v_sad_u8 $3, $3, 0, -510;
        v_cvt_f32_i32 $0, $0;
        v_cvt_f32_i32 $1, $1;
        v_cvt_f32_i32 $2, $2;
        v_cvt_f32_i32 $3, $3;
        v_mul_f32 $0, $0, $8;
        v_mul_f32 $1, $1, $8;
        v_mul_f32 $2, $2, $8;
        v_mul_f32 $3, $3, $8;
        v_rndne_f32 $0, $0;
        v_rndne_f32 $1, $1;
        v_rndne_f32 $2, $2;
        v_rndne_f32 $3, $3;
        v_max_f32 $0, 0xc2fe0000, $0;
        v_max_f32 $1, 0xc2fe0000, $1;
        v_max_f32 $2, 0xc2fe0000, $2;
        v_max_f32 $3, 0xc2fe0000, $3;
        v_min_f32 $0, 0x42fe0000, $0;
        v_min_f32 $1, 0x42fe0000, $1;
        v_min_f32 $2, 0x42fe0000, $2;
        v_min_f32 $3, 0x42fe0000, $3;
        v_cvt_i32_f32 $0, $0;
        v_cvt_i32_f32 $1, $1;
        v_cvt_i32_f32 $2, $2;
        v_cvt_i32_f32 $3, $3;
        v_perm_b32 $0, $1, $0, 0x00000400;
        v_perm_b32 $2, $3, $2, 0x00000400;
        v_perm_b32 $0, $2, $0, 0x05040100;
        """,
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[st0, st1, st2, st3, b_sc],
        dtype=(gl.uint32, gl.int32, gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def align16_u32(hi, lo, sh):
    """Extract low 16 bits starting at bit ``sh`` across little-endian ``(hi, lo)``."""
    return gl.inline_asm_elementwise(
        asm="v_alignbit_b32 $0, $1, $2, $3;\n\tv_and_b32 $0, 0xffff, $0;",
        constraints="=&v,v,v,v",
        args=[hi, lo, sh],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_decode_subtile_u32(
    bs_u32_ptr,
    blk_word_base,
    sub,
    g16,
    zero_b,
    b_sc,
    step_bits,
    num_wide_steps,
    max_words,
    block_size: gl.constexpr,
    needs_w2: gl.constexpr,
):
    """Load and decode one 64-element Gluon weight sub-tile into packed INT8 u32 words."""
    s0 = (sub * 64) + g16 * 4
    sbit0 = step_bits * s0 + ((s0 + 1) * num_wide_steps) // block_size
    sbit1 = step_bits * (s0 + 1) + ((s0 + 2) * num_wide_steps) // block_size
    sbit2 = step_bits * (s0 + 2) + ((s0 + 3) * num_wide_steps) // block_size
    sbit3 = step_bits * (s0 + 3) + ((s0 + 4) * num_wide_steps) // block_size
    first_word = sbit0 >> 5
    bit_bias = -(first_word << 5)
    rel0 = (sbit0 + bit_bias).to(gl.uint32)[None, :] + zero_b

    w_idx = blk_word_base + first_word[None, :]
    w0 = gl.load(bs_u32_ptr + w_idx, eviction_policy="evict_first")
    w1 = gl.load(bs_u32_ptr + w_idx + 1, eviction_policy="evict_first")
    if not needs_w2:
        d1 = (sbit1 - sbit0).to(gl.uint32)[None, :] + zero_b
        d2 = (sbit2 - sbit0).to(gl.uint32)[None, :] + zero_b
        d3 = (sbit3 - sbit0).to(gl.uint32)[None, :] + zero_b
        return decode_4_and_pack_u32_fast(w0, w1, rel0, d1, d2, d3, b_sc)
    w2 = gl.load(
        bs_u32_ptr + w_idx + 2,
        mask=(w_idx + 2) < max_words,
        other=0,
        eviction_policy="evict_first",
    )
    rel1 = (sbit1 + bit_bias).to(gl.uint32)[None, :] + zero_b
    rel2 = (sbit2 + bit_bias).to(gl.uint32)[None, :] + zero_b
    rel3 = (sbit3 + bit_bias).to(gl.uint32)[None, :] + zero_b
    st0 = align16_u32(w1, w0, rel0)
    st1 = align16_u32(gl.where(rel1 < 32, w1, w2), gl.where(rel1 < 32, w0, w1), rel1 & 31)
    st2 = align16_u32(gl.where(rel2 < 32, w1, w2), gl.where(rel2 < 32, w0, w1), rel2 & 31)
    st3 = align16_u32(gl.where(rel3 < 32, w1, w2), gl.where(rel3 < 32, w0, w1), rel3 & 31)
    return decode_4_and_pack_u32_wide(st0, st1, st2, st3, b_sc)


@gluon.jit
def gluon_w8a8_tile_matmul(
    a_ptr,
    a_scale_ptr,
    bs_u32_ptr,
    b_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    pid_n,
    m_start,
    tile_len,
    out_features,
    in_features,
    blocks_per_row,
    bytes_per_block,
    step_bits,
    num_wide_steps,
    max_words,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    needs_w2: gl.constexpr,
    accumulator_seed: gl.constexpr,
):
    """Decode Trellis blocks into 1-stage LDS and accumulate INT8 WMMAs for one tile."""
    sub_tiles: gl.constexpr = block_size // 64
    if num_warps_cfg == 8:
        warp_bases: gl.constexpr = [[1, 0], [0, 1], [0, 2]]
    elif warps_m == 1:
        warp_bases: gl.constexpr = [[0, 1], [0, 2]]
    else:
        warp_bases: gl.constexpr = [[1, 0], [0, 1]]

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=2, transposed=True, warp_bases=warp_bases
    )
    a_dot_layout: gl.constexpr = gl.DotOperandLayout(0, wmma_layout, k_width=8)
    b_dot_layout: gl.constexpr = gl.DotOperandLayout(1, wmma_layout, k_width=8)

    smem_a_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=2, max_phase=8, order=[1, 0]
    )
    smem_b_i8_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=16, per_phase=1, max_phase=4, order=[1, 0]
    )
    smem_b_u32_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=4, per_phase=1, max_phase=4, order=[1, 0]
    )

    smem_a = gl.allocate_shared_memory(gl.int8, [block_m, 64], smem_a_layout)
    smem_b = gl.allocate_shared_memory(gl.int8, [block_n, 64], smem_b_i8_layout)
    smem_b_u32 = smem_b.reinterpret(gl.uint32, [block_n, 16], smem_b_u32_layout)

    if tile_len <= 0:
        return

    a_load_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps_cfg, 1], [1, 0])
    b_dec_layout: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [num_warps_cfg, 1], [1, 0])

    offs_m_a = gl.arange(0, block_m, layout=gl.SliceLayout(1, a_load_layout))
    rk_a = gl.arange(0, 64, layout=gl.SliceLayout(0, a_load_layout))
    rm_a_safe = m_start + gl.minimum(offs_m_a, tile_len - 1)
    a_row_base = rm_a_safe[:, None] * in_features + rk_a[None, :]

    rn_b = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_dec_layout))
    rn_b_safe = gl.minimum(rn_b, out_features - 1)
    g16 = gl.arange(0, 16, layout=gl.SliceLayout(0, b_dec_layout))

    words_per_block = bytes_per_block >> 2
    row_words = blocks_per_row * words_per_block
    row_word_base = rn_b_safe * row_words
    row_bscale_base = rn_b_safe * blocks_per_row

    zero_b = gl.zeros([block_n, 16], gl.uint32, layout=b_dec_layout)
    acc = gl.full([block_m, block_n], accumulator_seed, gl.int32, layout=wmma_layout)

    for blk in range(blocks_per_row):
        b_sc_u8 = gl.load(
            b_scale_ptr
            + (row_bscale_base + blk)[:, None]
            + gl.zeros([1, 16], gl.int32, layout=b_dec_layout)
        )
        b_sc = gluon_decode_ue4m4(b_sc_u8)
        blk_word_base = (row_word_base + blk * words_per_block)[:, None]
        k_blk = blk * block_size

        # Dynamic loop avoids unrolling the Trellis block and exhausting VGPRs.
        for sub in range(sub_tiles):
            packed = gluon_decode_subtile_u32(
                bs_u32_ptr,
                blk_word_base,
                sub,
                g16,
                zero_b,
                b_sc,
                step_bits,
                num_wide_steps,
                max_words,
                block_size=block_size,
                needs_w2=needs_w2,
            )

            a_val = gl.load(a_ptr + a_row_base + (k_blk + sub * 64))
            smem_a.store(a_val)
            smem_b_u32.store(packed)
            gl.barrier()

            a_frag = smem_a.load(a_dot_layout)
            b_frag = smem_b.permute((1, 0)).load(b_dot_layout)
            acc = rdna4.wmma(a_frag, b_frag, acc)
            gl.barrier()

    offs_m_out = gl.arange(0, block_m, layout=gl.SliceLayout(1, wmma_layout))
    rn_out = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(0, wmma_layout))
    m_mask = offs_m_out < tile_len
    n_mask = rn_out < out_features
    rm_out = m_start + offs_m_out

    a_sc = gl.load(a_scale_ptr + rm_out, mask=m_mask, other=0.0)
    r_sc = gl.load(r_scale_ptr + rn_out, mask=n_mask, other=0.0)
    row_scaled = (acc - accumulator_seed).to(gl.float32) * a_sc[:, None]
    if has_bias:
        bias = gl.load(bias_ptr + rn_out, mask=n_mask, other=0.0).to(gl.float32)
        out = row_scaled * r_sc[None, :] + bias[None, :]
    else:
        out = row_scaled * r_sc[None, :]
    gl.store(
        out_ptr + rm_out[:, None] * out_features + rn_out[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def decode_fp16x2_pairs_packed32(w0, w1, rel0, d1, d2, d3):
    """Extract 4 LE states from ``(w0, w1)`` and unpack unbiased ``n_t = S - 510`` ``fp16x2``."""
    p01, p23, _, _ = tl.inline_asm_elementwise(
        asm="""
        v_alignbit_b32 $0, $5, $4, $6;
        v_bfe_u32 $2, $0, $7, 16;
        v_bfe_u32 $1, $0, $8, 16;
        v_bfe_u32 $3, $0, $9, 16;
        v_and_b32 $0, 0xffff, $0;
        v_mul_u32_u24 $0, 0x9e3779, $0;
        v_mul_u32_u24 $2, 0x9e3779, $2;
        v_mul_u32_u24 $1, 0x9e3779, $1;
        v_mul_u32_u24 $3, 0x9e3779, $3;
        v_sad_u8 $0, $0, 0, 0x6400;
        v_sad_u8 $2, $2, 0, 0x6400;
        v_sad_u8 $1, $1, 0, 0x6400;
        v_sad_u8 $3, $3, 0, 0x6400;
        v_lshl_or_b32 $0, $2, 16, $0;
        v_lshl_or_b32 $1, $3, 16, $1;
        v_pk_add_f16 $0, $0, 0xe5fee5fe;
        v_pk_add_f16 $1, $1, 0xe5fee5fe;
        """,
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=[w0, w1, rel0, d1, d2, d3],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    return p01, p23


@triton.jit
def decode_fp16x2_pairs_wide(st0, st1, st2, st3):
    """Decode 4 extracted 16-bit states and unpack unbiased ``n_t = S - 510`` into ``fp16x2``."""
    p01, p23, _, _ = tl.inline_asm_elementwise(
        asm="""
        v_mul_u32_u24 $0, 0x9e3779, $4;
        v_mul_u32_u24 $2, 0x9e3779, $5;
        v_mul_u32_u24 $1, 0x9e3779, $6;
        v_mul_u32_u24 $3, 0x9e3779, $7;
        v_sad_u8 $0, $0, 0, 0x6400;
        v_sad_u8 $2, $2, 0, 0x6400;
        v_sad_u8 $1, $1, 0, 0x6400;
        v_sad_u8 $3, $3, 0, 0x6400;
        v_lshl_or_b32 $0, $2, 16, $0;
        v_lshl_or_b32 $1, $3, 16, $1;
        v_pk_add_f16 $0, $0, 0xe5fee5fe;
        v_pk_add_f16 $1, $1, 0xe5fee5fe;
        """,
        constraints="=&v,=&v,=&v,=&v,v,v,v,v",
        args=[st0, st1, st2, st3],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    return p01, p23


@triton.jit
def triton_align16_u32(hi, lo, sh):
    """Extract low 16 bits starting at bit ``sh`` across little-endian ``(hi, lo)``."""
    return tl.inline_asm_elementwise(
        asm="v_alignbit_b32 $0, $1, $2, $3;\n\tv_and_b32 $0, 0xffff, $0;",
        constraints="=&v,v,v,v",
        args=[hi, lo, sh],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def decode_fp16x2_pairs_from_3words(w0, w1, w2, r0, r1, r2, r3):
    """Extract 4 wide LE states from 3 words and unpack unbiased ``fp16x2`` weight pairs."""
    st0 = triton_align16_u32(w1, w0, r0)
    st1 = triton_align16_u32(tl.where(r1 < 32, w1, w2), tl.where(r1 < 32, w0, w1), r1 & 31)
    st2 = triton_align16_u32(tl.where(r2 < 32, w1, w2), tl.where(r2 < 32, w0, w1), r2 & 31)
    st3 = triton_align16_u32(tl.where(r3 < 32, w1, w2), tl.where(r3 < 32, w0, w1), r3 & 31)
    return decode_fp16x2_pairs_wide(st0, st1, st2, st3)


@triton.jit
def dot2_f32_f16_zero(a, b):
    """Compute an FP16x2 dot-product pair into a fresh FP32 accumulator."""
    return tl.inline_asm_elementwise(
        asm="v_dot2_f32_f16 $0, $1, $2, 0;",
        constraints="=v,v,v",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def dot2_f32_f16(a, b, acc):
    """Accumulate an FP16x2 dot-product pair into ``acc`` in FP32."""
    return tl.inline_asm_elementwise(
        asm="v_dot2_f32_f16 $0, $1, $2, $3;",
        constraints="=v,v,v,v",
        args=[a, b, acc],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


__all__ = [
    "align16_u32",
    "decode_4_and_pack_u32_fast",
    "decode_4_and_pack_u32_wide",
    "decode_fp16x2_pairs_from_3words",
    "decode_fp16x2_pairs_packed32",
    "decode_fp16x2_pairs_wide",
    "dot2_f32_f16",
    "dot2_f32_f16_zero",
    "gluon_decode_subtile_u32",
    "gluon_decode_ue4m4",
    "gluon_w8a8_tile_matmul",
    "packed32_u24_sad_4_numerators_i32",
    "triton_align16_u32",
    "u24_sad_lcg_numerator_i32",
]
