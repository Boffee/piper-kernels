"""Unified little-endian Triton decode of trellis-coded blocks into INT8 or FP32.

Every weight decodes independently: its state is a linear 16-bit little-endian
window inside a 4-byte-aligned block whose trailing ``WRAP_GUARD_BYTES`` (4)
duplicate its first four bytes, eliminating wrap-around logic and per-word
bounds masks on uniform aligned loads across all targets.
"""

# Triton's JIT launcher and constexpr arguments are not fully represented by its
# Python typing surface.
# pyright: reportCallIssue=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from piper_kernels._triton.primitives import splitk_tile_bounds
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from ._amd.isa import packed32_u24_sad_4_numerators_i32, u24_sad_lcg_numerator_i32
from ._layout import (
    CODE_OFFSET,
    LCG_INCREMENT,
    LCG_MULTIPLIER,
    UE4M4_BIAS,
    WRAP_GUARD_BYTES,
    TrellisLayout,
)
from ._nvidia.isa import dp4a_lcg_numerator_i32, packed32_dp4a_4_numerators_i32

_BLOCKS_PER_PROGRAM = 4
_DEFAULT_DECODE_WARPS = 2
_WRAP_GUARD_BYTES = tl.constexpr(WRAP_GUARD_BYTES)
_LCG_MULTIPLIER = tl.constexpr(LCG_MULTIPLIER)
_LCG_INCREMENT = tl.constexpr(LCG_INCREMENT)
_CODE_OFFSET = tl.constexpr(CODE_OFFSET)
_UE4M4_EXP_OFFSET = tl.constexpr((127 - UE4M4_BIAS) << 23)


@triton.jit
def decode_ue4m4(code):
    """Exact FP32 multiplier decoded from unsigned E4M4 (bias 15) byte bits."""
    c = code.to(tl.uint32)
    val = ((c << 19) + _UE4M4_EXP_OFFSET).to(tl.float32, bitcast=True)
    return tl.where(c == 0, 0.0, val)


@triton.jit
def _decode_lcg_numerator_i32(
    states,
    use_dp4a: tl.constexpr,
    use_sad_u8: tl.constexpr = False,
):
    """Compute signed LCG byte-sum numerators from 16-bit trellis states."""
    if use_sad_u8:
        return u24_sad_lcg_numerator_i32(states)
    x = states * _LCG_MULTIPLIER
    if _LCG_INCREMENT != 0:
        x = x + _LCG_INCREMENT
    if use_dp4a:
        return dp4a_lcg_numerator_i32(x)
    return ((x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)).to(
        tl.int32
    ) - _CODE_OFFSET


@triton.jit
def _load_u32_word(
    u32_ptr,
    byte_ptr,
    idx,
    full_words,
    limit_bytes,
    valid,
    tail_word,
    has_tail_bytes: tl.constexpr,
    ptr_aligned: tl.constexpr,
    evict_first: tl.constexpr = False,
):
    """Load an LE uint32 word within ``limit_bytes`` (0 outside bounds)."""
    if ptr_aligned:
        if evict_first:
            w = tl.load(
                u32_ptr + idx,
                mask=valid & (idx < full_words),
                other=0,
                eviction_policy="evict_first",
            )
        else:
            w = tl.load(u32_ptr + idx, mask=valid & (idx < full_words), other=0)
        if has_tail_bytes:
            w = tl.where(valid & (idx == full_words), tail_word, w)
    else:
        base = idx << 2
        b0 = tl.load(byte_ptr + base, mask=valid & (base < limit_bytes), other=0).to(tl.uint32)
        b1 = tl.load(byte_ptr + base + 1, mask=valid & ((base + 1) < limit_bytes), other=0).to(
            tl.uint32
        )
        b2 = tl.load(byte_ptr + base + 2, mask=valid & ((base + 2) < limit_bytes), other=0).to(
            tl.uint32
        )
        b3 = tl.load(byte_ptr + base + 3, mask=valid & ((base + 3) < limit_bytes), other=0).to(
            tl.uint32
        )
        w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    return w


@triton.jit
def _extract_16_le_u64(bits64, rel_bit):
    """Extract 16 little-endian bits when the state lies inside ``bits64 = (w1 << 32) | w0``."""
    return (bits64 >> rel_bit.to(tl.uint64)).to(tl.uint32) & 0xFFFF


@triton.jit
def _extract_16_le_3word(w0, w1, w2, rel_bit):
    """Extract 16 little-endian bits across three uint32 words ``w0, w1, w2``."""
    lo = tl.where(rel_bit < 32, w0, w1)
    hi = tl.where(rel_bit < 32, w1, w2)
    sh = (rel_bit & 31).to(tl.uint64)
    return (((hi.to(tl.uint64) << 32) | lo.to(tl.uint64)) >> sh).to(tl.uint32) & 0xFFFF


@triton.jit
def _le_step_bit(step, step_bits, num_wide_steps, denom, block_size, exact_pow2: tl.constexpr):
    """Compute bit start offset for one step."""
    c = step if exact_pow2 else tl.minimum(step, block_size - 1)
    return step_bits * c + (c + 1) * num_wide_steps // denom


@triton.jit
def le_step_bits_4(
    first_step,
    step_bits,
    num_wide_steps,
    denom,
    block_size,
    exact_pow2: tl.constexpr,
):
    """Compute bit start offsets for a 4-step group."""
    return (
        _le_step_bit(first_step, step_bits, num_wide_steps, denom, block_size, exact_pow2),
        _le_step_bit(first_step + 1, step_bits, num_wide_steps, denom, block_size, exact_pow2),
        _le_step_bit(first_step + 2, step_bits, num_wide_steps, denom, block_size, exact_pow2),
        _le_step_bit(first_step + 3, step_bits, num_wide_steps, denom, block_size, exact_pow2),
    )


@triton.jit
def _decode_words_4(
    u32_ptr,
    byte_ptr,
    base_byte,
    first_byte,
    full_words,
    limit_bytes,
    valid,
    needs_w2: tl.constexpr,
    has_tail_bytes: tl.constexpr,
    ptr_aligned: tl.constexpr,
    evict_first: tl.constexpr = False,
    uniform_aligned: tl.constexpr = False,
):
    """Load LE uint32 words covering a 4-step group and return ``(w0, w1, w2, bit_bias)``."""
    tail_word = 0
    if ptr_aligned and has_tail_bytes:
        tail_base = full_words << 2
        tb0 = tl.load(byte_ptr + tail_base, mask=tail_base < limit_bytes, other=0).to(tl.uint32)
        tb1 = tl.load(byte_ptr + tail_base + 1, mask=(tail_base + 1) < limit_bytes, other=0).to(
            tl.uint32
        )
        tb2 = tl.load(byte_ptr + tail_base + 2, mask=(tail_base + 2) < limit_bytes, other=0).to(
            tl.uint32
        )
        tail_word = tb0 | (tb1 << 8) | (tb2 << 16)
    blk_word_base = base_byte >> 2
    if uniform_aligned:
        # Uniform 4B-aligned blocks + 4 guard bytes keep w0 and w1 strictly within bounds.
        first_word = first_byte >> 2
        w0_idx = blk_word_base + first_word
        bit_bias = -(first_word << 5)
        if evict_first:
            w0 = tl.load(u32_ptr + w0_idx, eviction_policy="evict_first")
            w1 = tl.load(u32_ptr + w0_idx + 1, eviction_policy="evict_first")
        else:
            w0 = tl.load(u32_ptr + w0_idx)
            w1 = tl.load(u32_ptr + w0_idx + 1)
    else:
        blk_align = (base_byte & 3).to(tl.int32)
        first_word = (blk_align + first_byte) >> 2
        w0_idx = blk_word_base + first_word
        bit_bias = (blk_align << 3) - (first_word << 5)
        w0 = _load_u32_word(
            u32_ptr, byte_ptr, w0_idx, full_words, limit_bytes, valid, tail_word, has_tail_bytes,
            ptr_aligned, evict_first=evict_first,
        )  # fmt: skip
        w1 = _load_u32_word(
            u32_ptr, byte_ptr, w0_idx + 1, full_words, limit_bytes, valid, tail_word,
            has_tail_bytes, ptr_aligned, evict_first=evict_first,
        )  # fmt: skip
    if needs_w2:
        w2 = _load_u32_word(
            u32_ptr, byte_ptr, w0_idx + 2, full_words, limit_bytes, valid, tail_word,
            has_tail_bytes, ptr_aligned, evict_first=evict_first,
        )  # fmt: skip
    else:
        w2 = tl.zeros_like(w0)
    return w0, w1, w2, bit_bias


@triton.jit
def _decode_nums_from_words(
    w0,
    w1,
    w2,
    rel0,
    rel1,
    rel2,
    rel3,
    needs_w2: tl.constexpr,
    use_dp4a: tl.constexpr,
    use_sad_u8: tl.constexpr = False,
):
    """Extract 4 16-bit LE states from ``w0, w1[, w2]`` and return float32 numerators."""
    if use_sad_u8 and not needs_w2:
        n0, n1, n2, n3 = packed32_u24_sad_4_numerators_i32(
            w0, w1, rel0, rel1 - rel0, rel2 - rel0, rel3 - rel0
        )
        return n0.to(tl.float32), n1.to(tl.float32), n2.to(tl.float32), n3.to(tl.float32)
    if use_dp4a and not needs_w2:
        n0, n1, n2, n3 = packed32_dp4a_4_numerators_i32(
            w0, w1, rel0, rel1 - rel0, rel2 - rel0, rel3 - rel0
        )
        return n0.to(tl.float32), n1.to(tl.float32), n2.to(tl.float32), n3.to(tl.float32)
    bits64 = (w1.to(tl.uint64) << 32) | w0.to(tl.uint64)
    # Steps 0..2 always lie within [0, 58] bits of w0|w1 (rel0 <= 31, gap <= 12, window 16).
    st0 = _extract_16_le_u64(bits64, rel0)
    st1 = _extract_16_le_u64(bits64, rel1)
    st2 = _extract_16_le_u64(bits64, rel2)
    st3 = _extract_16_le_3word(w0, w1, w2, rel3) if needs_w2 else _extract_16_le_u64(bits64, rel3)
    return (
        _decode_lcg_numerator_i32(st0, use_dp4a, use_sad_u8).to(tl.float32),
        _decode_lcg_numerator_i32(st1, use_dp4a, use_sad_u8).to(tl.float32),
        _decode_lcg_numerator_i32(st2, use_dp4a, use_sad_u8).to(tl.float32),
        _decode_lcg_numerator_i32(st3, use_dp4a, use_sad_u8).to(tl.float32),
    )


@triton.jit
def _decode_group_4_nums(
    u32_ptr,
    byte_ptr,
    base_byte,
    sbit0,
    sbit1,
    sbit2,
    sbit3,
    first_byte,
    full_words,
    limit_bytes,
    valid,
    needs_w2: tl.constexpr,
    use_dp4a: tl.constexpr,
    has_tail_bytes: tl.constexpr,
    ptr_aligned: tl.constexpr,
    evict_first: tl.constexpr = False,
    use_sad_u8: tl.constexpr = False,
    uniform_aligned: tl.constexpr = False,
):
    """Load LE uint32 words for a 4-step group and return 4 float32 code numerators."""
    w0, w1, w2, bit_bias = _decode_words_4(
        u32_ptr, byte_ptr, base_byte, first_byte, full_words, limit_bytes, valid,
        needs_w2=needs_w2, has_tail_bytes=has_tail_bytes, ptr_aligned=ptr_aligned,
        evict_first=evict_first, uniform_aligned=uniform_aligned,
    )  # fmt: skip
    return _decode_nums_from_words(
        w0, w1, w2, bit_bias + sbit0, bit_bias + sbit1, bit_bias + sbit2, bit_bias + sbit3,
        needs_w2=needs_w2, use_dp4a=use_dp4a, use_sad_u8=use_sad_u8,
    )  # fmt: skip


@triton.jit
def load_x_rot_4(
    x_rot_ptr,
    x_row_base,
    ms,
    m_mask,
    b,
    steps_all,
    first_step,
    block_size,
    stride_xm,
    tile_steps: tl.constexpr,
    block_m: tl.constexpr,
    exact_pow2: tl.constexpr,
    x_mul4: tl.constexpr,
    split_loads: tl.constexpr,
):
    """Load four interleaved rotated activations per K-group via vector split or register loads."""
    b_off = b.to(tl.int64) * block_size
    num_groups: tl.constexpr = tile_steps // 4
    if not split_loads:
        if block_m == 1:
            base_x = x_row_base + b_off + steps_all
            x_offs = tl.multiple_of(base_x, 4) if x_mul4 else base_x
            if exact_pow2:
                x_all = tl.load(x_rot_ptr + x_offs).to(tl.float32)
            else:
                x_all = tl.load(x_rot_ptr + x_offs, mask=steps_all < block_size, other=0.0).to(
                    tl.float32
                )
            xe, xo = tl.split(tl.reshape(x_all, (tile_steps // 2, 2)))
            x0, x2 = tl.split(tl.reshape(xe, (num_groups, 2)))
            x1, x3 = tl.split(tl.reshape(xo, (num_groups, 2)))
        else:
            x_mask = (
                m_mask[:, None]
                if exact_pow2
                else (m_mask[:, None] & (steps_all < block_size)[None, :])
            )
            base_x = ms[:, None].to(tl.int64) * stride_xm + (b_off + steps_all)[None, :]
            x_offs = tl.multiple_of(base_x, [1, 4]) if x_mul4 else base_x
            x_all = tl.load(x_rot_ptr + x_offs, mask=x_mask, other=0.0).to(tl.float32)
            xe, xo = tl.split(tl.reshape(x_all, (block_m, tile_steps // 2, 2)))
            x0, x2 = tl.split(tl.reshape(xe, (block_m, num_groups, 2)))
            x1, x3 = tl.split(tl.reshape(xo, (block_m, num_groups, 2)))
    elif block_m == 1:
        base = x_row_base + b_off + first_step
        if x_mul4:
            base = tl.multiple_of(base, 4)
        if exact_pow2:
            x0 = tl.load(x_rot_ptr + base).to(tl.float32)
            x1 = tl.load(x_rot_ptr + base + 1).to(tl.float32)
            x2 = tl.load(x_rot_ptr + base + 2).to(tl.float32)
            x3 = tl.load(x_rot_ptr + base + 3).to(tl.float32)
        else:
            x0 = tl.load(x_rot_ptr + base, mask=first_step < block_size, other=0.0).to(tl.float32)
            x1 = tl.load(x_rot_ptr + base + 1, mask=(first_step + 1) < block_size, other=0.0).to(
                tl.float32
            )
            x2 = tl.load(x_rot_ptr + base + 2, mask=(first_step + 2) < block_size, other=0.0).to(
                tl.float32
            )
            x3 = tl.load(x_rot_ptr + base + 3, mask=(first_step + 3) < block_size, other=0.0).to(
                tl.float32
            )
    else:
        base = ms[:, None].to(tl.int64) * stride_xm + (b_off + first_step)[None, :]
        if x_mul4:
            base = tl.multiple_of(base, [1, 4])
        rm = m_mask[:, None]
        m0 = rm if exact_pow2 else (rm & (first_step < block_size)[None, :])
        m1 = rm if exact_pow2 else (rm & ((first_step + 1) < block_size)[None, :])
        m2 = rm if exact_pow2 else (rm & ((first_step + 2) < block_size)[None, :])
        m3 = rm if exact_pow2 else (rm & ((first_step + 3) < block_size)[None, :])
        x0 = tl.load(x_rot_ptr + base, mask=m0, other=0.0).to(tl.float32)
        x1 = tl.load(x_rot_ptr + base + 1, mask=m1, other=0.0).to(tl.float32)
        x2 = tl.load(x_rot_ptr + base + 2, mask=m2, other=0.0).to(tl.float32)
        x3 = tl.load(x_rot_ptr + base + 3, mask=m3, other=0.0).to(tl.float32)
    return x0, x1, x2, x3


@triton.jit
def fma_4steps(acc, x0, x1, x2, x3, n0, n1, n2, n3, mult, block_m: tl.constexpr):
    """Accumulate block-scaled 4-step dot products into ``acc`` without per-weight rounding."""
    if block_m == 1:
        acc += (x0 * n0 + x1 * n1 + x2 * n2 + x3 * n3) * mult
    else:
        acc += (x0 * n0[None, :] + x1 * n1[None, :] + x2 * n2[None, :] + x3 * n3[None, :]) * mult
    return acc


@triton.jit
def decode_scaled_4(
    u32_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    blk_idx,
    base_byte,
    sbit0,
    sbit1,
    sbit2,
    sbit3,
    first_byte,
    full_words,
    limit_bytes,
    non_empty,
    needs_w2: tl.constexpr,
    use_dp4a: tl.constexpr,
    use_sad_u8: tl.constexpr,
    has_tail_bytes: tl.constexpr,
    ptr_aligned: tl.constexpr,
    uniform_aligned: tl.constexpr = False,
):
    """Decode one 4-step trellis group and its block multiplier without materializing INT8."""
    n0, n1, n2, n3 = _decode_group_4_nums(
        u32_ptr, bitstreams_ptr, base_byte, sbit0, sbit1, sbit2, sbit3, first_byte,
        full_words, limit_bytes, non_empty, needs_w2=needs_w2, use_dp4a=use_dp4a,
        has_tail_bytes=has_tail_bytes, ptr_aligned=ptr_aligned, evict_first=True,
        use_sad_u8=use_sad_u8, uniform_aligned=uniform_aligned,
    )  # fmt: skip
    sc = tl.load(block_scales_ptr + blk_idx, eviction_policy="evict_first")
    mult = decode_ue4m4(sc)
    return n0, n1, n2, n3, mult


@triton.jit
def gemv_accumulate_k_blocks(
    x_rot_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_blk_base,
    row_base_bytes,
    width64,
    sbit0,
    sbit1,
    sbit2,
    sbit3,
    first_byte,
    m0,
    ms,
    m_mask,
    pid_k,
    blocks_per_row,
    limit_bytes,
    block_size,
    stride_xm,
    split_k,
    non_empty,
    row_blk_base1=None,
    row_base_bytes1=None,
    width64_1=None,
    sbit0_1=None,
    sbit1_1=None,
    sbit2_1=None,
    sbit3_1=None,
    first_byte1=None,
    non_empty1=None,
    tile_steps: tl.constexpr = 256,
    block_m: tl.constexpr = 1,
    exact_pow2: tl.constexpr = True,
    needs_w2: tl.constexpr = False,
    use_dp4a: tl.constexpr = False,
    has_tail_bytes: tl.constexpr = False,
    ptr_aligned: tl.constexpr = True,
    x_mul4: tl.constexpr = True,
    unroll_k: tl.constexpr = 1,
    block_n: tl.constexpr = 1,
    use_sad_u8: tl.constexpr = False,
    split_x_loads: tl.constexpr = False,
    uniform_aligned: tl.constexpr = False,
):
    """Run the unified single- or paired-row LE block-scaled K-block accumulation loop."""
    b_start, b_end = splitk_tile_bounds(blocks_per_row, pid_k, split_k)
    u32_ptr = bitstreams_ptr.to(tl.pointer_type(tl.uint32))
    full_words = limit_bytes >> 2
    num_groups: tl.constexpr = tile_steps // 4
    steps_all = tl.arange(0, tile_steps)
    first_step = tl.arange(0, num_groups) * 4
    x_row_base = m0.to(tl.int64) * stride_xm

    acc0 = (
        tl.zeros((num_groups,), dtype=tl.float32)
        if block_m == 1
        else tl.zeros((block_m, num_groups), dtype=tl.float32)
    )
    acc1 = (
        (
            tl.zeros((num_groups,), dtype=tl.float32)
            if block_m == 1
            else tl.zeros((block_m, num_groups), dtype=tl.float32)
        )
        if block_n == 2
        else acc0
    )
    for b in tl.range(  # pyright: ignore[reportGeneralTypeIssues]
        b_start, b_end, loop_unroll_factor=unroll_k
    ):
        b64 = tl.full((), b, tl.int64)
        if split_x_loads:
            x0, x1, x2, x3 = load_x_rot_4(
                x_rot_ptr,
                x_row_base,
                ms,
                m_mask,
                b,
                steps_all,
                first_step,
                block_size,
                stride_xm,
                tile_steps=tile_steps,
                block_m=block_m,
                exact_pow2=exact_pow2,
                x_mul4=x_mul4,
                split_loads=True,
            )
            n0, n1, n2, n3, mult0 = decode_scaled_4(
                u32_ptr,
                bitstreams_ptr,
                block_scales_ptr,
                row_blk_base + b,
                row_base_bytes + b64 * width64,
                sbit0,
                sbit1,
                sbit2,
                sbit3,
                first_byte,
                full_words,
                limit_bytes,
                non_empty,
                needs_w2=needs_w2,
                use_dp4a=use_dp4a,
                use_sad_u8=use_sad_u8,
                has_tail_bytes=has_tail_bytes,
                ptr_aligned=ptr_aligned,
                uniform_aligned=uniform_aligned,
            )
        else:
            n0, n1, n2, n3, mult0 = decode_scaled_4(
                u32_ptr,
                bitstreams_ptr,
                block_scales_ptr,
                row_blk_base + b,
                row_base_bytes + b64 * width64,
                sbit0,
                sbit1,
                sbit2,
                sbit3,
                first_byte,
                full_words,
                limit_bytes,
                non_empty,
                needs_w2=needs_w2,
                use_dp4a=use_dp4a,
                use_sad_u8=use_sad_u8,
                has_tail_bytes=has_tail_bytes,
                ptr_aligned=ptr_aligned,
                uniform_aligned=uniform_aligned,
            )
            x0, x1, x2, x3 = load_x_rot_4(
                x_rot_ptr,
                x_row_base,
                ms,
                m_mask,
                b,
                steps_all,
                first_step,
                block_size,
                stride_xm,
                tile_steps=tile_steps,
                block_m=block_m,
                exact_pow2=exact_pow2,
                x_mul4=x_mul4,
                split_loads=False,
            )
        acc0 = fma_4steps(acc0, x0, x1, x2, x3, n0, n1, n2, n3, mult0, block_m)
        if block_n == 2:
            r0, r1, r2, r3, mult1 = decode_scaled_4(
                u32_ptr,
                bitstreams_ptr,
                block_scales_ptr,
                row_blk_base1 + b,
                row_base_bytes1 + b64 * width64_1,
                sbit0_1,
                sbit1_1,
                sbit2_1,
                sbit3_1,
                first_byte1,
                full_words,
                limit_bytes,
                non_empty1,
                needs_w2=needs_w2,
                use_dp4a=use_dp4a,
                use_sad_u8=use_sad_u8,
                has_tail_bytes=has_tail_bytes,
                ptr_aligned=ptr_aligned,
                uniform_aligned=uniform_aligned,
            )
            acc1 = fma_4steps(acc1, x0, x1, x2, x3, r0, r1, r2, r3, mult1, block_m)
    res0 = acc0[None, :] if block_m == 1 else acc0
    res1 = acc1[None, :] if block_m == 1 else acc1
    return res0, res1


@triton.jit
def _resolve_decode_addresses(
    row_widths,
    row_offsets,
    slot_offsets_ptr,
    blocks,
    blocks_per_row,
    bitstreams_bytes,
    denom,
    rows_per_slot,
    slot_bytes,
    block_mask,
    has_slot_offsets: tl.constexpr,
    per_slot_2d: tl.constexpr,
):
    """Resolve variable-row block base offsets, byte bounds, and step widths."""
    row = blocks // blocks_per_row
    block_in_row = blocks - row * blocks_per_row
    width = tl.load(row_widths + row, mask=block_mask, other=0).to(tl.int32)
    row_offset = tl.load(row_offsets + row, mask=block_mask, other=0).to(tl.int64)
    within_slot = row_offset * blocks_per_row + block_in_row.to(tl.int64) * width.to(tl.int64)
    if per_slot_2d:
        local_slot = row // rows_per_slot
        slot_base = local_slot.to(tl.int64) * tl.full((), slot_bytes, tl.int64)
        base_bytes = (slot_base + within_slot)[:, None]
        limit_bytes = tl.minimum(
            slot_base + tl.full((), slot_bytes, tl.int64), bitstreams_bytes.to(tl.int64)
        )[:, None]
        valid_base = block_mask & (width > _WRAP_GUARD_BYTES)
    elif has_slot_offsets:
        local_slot = row // rows_per_slot
        raw_slot_base = tl.load(slot_offsets_ptr + local_slot, mask=block_mask, other=0).to(
            tl.int64
        )
        valid_s = raw_slot_base >= 0
        slot_base = tl.where(valid_s, raw_slot_base, 0)
        base_bytes = (slot_base + within_slot)[:, None]
        limit_bytes = bitstreams_bytes.to(tl.int64)
        valid_base = block_mask & valid_s & (width > _WRAP_GUARD_BYTES)
    else:
        base_bytes = within_slot[:, None]
        limit_bytes = bitstreams_bytes.to(tl.int64)
        valid_base = block_mask & (width > _WRAP_GUARD_BYTES)
    eff_code_bits = tl.maximum(width - _WRAP_GUARD_BYTES, 0) * 8
    eff_step_bits = (eff_code_bits // denom)[:, None]
    eff_wide_steps = eff_code_bits[:, None] - eff_step_bits * denom
    return base_bytes, limit_bytes, valid_base, eff_step_bits, eff_wide_steps


@triton.jit
def _store_decoded_group(
    out_ptr,
    blocks,
    g,
    first_step,
    block_mask,
    group_valid,
    n0,
    n1,
    n2,
    n3,
    mult,
    block_size,
    denom,
    exact_pow2: tl.constexpr,
    q_u32_aligned: tl.constexpr,
    round_int8: tl.constexpr,
):
    """Scale decoded 4-step numerators and store as packed INT8 or FP32."""
    v0, v1, v2, v3 = n0 * mult, n1 * mult, n2 * mult, n3 * mult
    if round_int8 and q_u32_aligned:
        q0 = libdevice.rint(tl.clamp(v0, -127.0, 127.0)).to(tl.int8)
        q1 = libdevice.rint(tl.clamp(v1, -127.0, 127.0)).to(tl.int8)
        q2 = libdevice.rint(tl.clamp(v2, -127.0, 127.0)).to(tl.int8)
        q3 = libdevice.rint(tl.clamp(v3, -127.0, 127.0)).to(tl.int8)
        packed = (
            q0.to(tl.uint8).to(tl.uint32)
            | (q1.to(tl.uint8).to(tl.uint32) << 8)
            | (q2.to(tl.uint8).to(tl.uint32) << 16)
            | (q3.to(tl.uint8).to(tl.uint32) << 24)
        )
        q_u32_ptr = out_ptr.to(tl.pointer_type(tl.uint32))
        dst_u32 = blocks.to(tl.int64)[:, None] * (denom >> 2) + g[None, :]
        tl.store(q_u32_ptr + dst_u32, packed, mask=group_valid)
    else:
        if round_int8:
            o0 = libdevice.rint(tl.clamp(v0, -127.0, 127.0)).to(tl.int8)
            o1 = libdevice.rint(tl.clamp(v1, -127.0, 127.0)).to(tl.int8)
            o2 = libdevice.rint(tl.clamp(v2, -127.0, 127.0)).to(tl.int8)
            o3 = libdevice.rint(tl.clamp(v3, -127.0, 127.0)).to(tl.int8)
        else:
            o0, o1, o2, o3 = v0, v1, v2, v3
        dst_base = blocks.to(tl.int64)[:, None] * denom
        m_base = block_mask[:, None]
        for k in tl.static_range(4):  # pyright: ignore[reportGeneralTypeIssues]
            val = o0 if k == 0 else (o1 if k == 1 else (o2 if k == 2 else o3))
            m_k = m_base if exact_pow2 else (m_base & ((first_step + k) < block_size)[None, :])
            tl.store(out_ptr + dst_base + (first_step + k)[None, :], val, mask=m_k)


@triton.jit
def _decode_blocks_le(
    bitstreams,
    block_scales,
    out_ptr,
    row_widths,
    row_offsets,
    num_blocks,
    blocks_per_row,
    bitstreams_bytes,
    block_size,
    step_bits,
    num_wide_steps,
    bytes_per_block,
    active_counts_ptr,
    slot_offsets_ptr,
    rows_per_slot,
    slot_bytes,
    tile_steps: tl.constexpr,
    tile_blocks: tl.constexpr,
    variable_rows: tl.constexpr,
    exact_pow2: tl.constexpr,
    filter_active: tl.constexpr,
    has_slot_offsets: tl.constexpr,
    per_slot_2d: tl.constexpr,
    needs_w2: tl.constexpr,
    use_dp4a: tl.constexpr,
    has_tail_bytes: tl.constexpr,
    ptr_aligned: tl.constexpr,
    q_u32_aligned: tl.constexpr,
    round_int8: tl.constexpr,
    use_sad_u8: tl.constexpr = False,
):
    blocks = tl.program_id(0) * tile_blocks + tl.arange(0, tile_blocks)
    block_mask = blocks < num_blocks
    if filter_active:
        local_slot_all = (blocks // blocks_per_row) // rows_per_slot
        slot_active = tl.load(active_counts_ptr + local_slot_all, mask=block_mask, other=0) > 0
        if tl.sum(slot_active.to(tl.int32)) == 0:
            return
        block_mask = block_mask & slot_active

    denom = tile_steps if exact_pow2 else block_size
    num_groups: tl.constexpr = tile_steps // 4
    g = tl.arange(0, num_groups)
    first_step = g * 4
    uniform_aligned: tl.constexpr = (  # pyright: ignore[reportAssignmentType]
        (not variable_rows) and ptr_aligned and (not has_tail_bytes)
    )

    if variable_rows:
        base_bytes, limit_bytes, valid_base, eff_step_bits, eff_wide_steps = (
            _resolve_decode_addresses(
                row_widths, row_offsets, slot_offsets_ptr, blocks, blocks_per_row,
                bitstreams_bytes, denom, rows_per_slot, slot_bytes,
                block_mask, has_slot_offsets, per_slot_2d,
            )
        )  # fmt: skip
    else:
        safe_blocks = tl.minimum(blocks, num_blocks - 1) if uniform_aligned else blocks
        base_bytes = (safe_blocks.to(tl.int64) * bytes_per_block.to(tl.int64))[:, None]
        limit_bytes = bitstreams_bytes.to(tl.int64)
        valid_base = block_mask
        eff_step_bits = step_bits
        eff_wide_steps = num_wide_steps

    sbit0 = _le_step_bit(
        first_step[None, :], eff_step_bits, eff_wide_steps, denom, block_size, exact_pow2
    )
    first_byte = sbit0 >> 3
    decode_valid = (
        valid_base[:, None]
        if exact_pow2
        else (valid_base[:, None] & (first_step < block_size)[None, :])
    )
    w0, w1, w2, bit_bias = _decode_words_4(
        bitstreams.to(tl.pointer_type(tl.uint32)), bitstreams, base_bytes, first_byte,
        limit_bytes >> 2, limit_bytes, decode_valid, needs_w2=needs_w2,
        has_tail_bytes=has_tail_bytes, ptr_aligned=ptr_aligned,
        uniform_aligned=uniform_aligned,
    )  # fmt: skip
    sbit1 = _le_step_bit(
        (first_step + 1)[None, :], eff_step_bits, eff_wide_steps, denom, block_size, exact_pow2
    )
    sbit2 = _le_step_bit(
        (first_step + 2)[None, :], eff_step_bits, eff_wide_steps, denom, block_size, exact_pow2
    )
    sbit3 = _le_step_bit(
        (first_step + 3)[None, :], eff_step_bits, eff_wide_steps, denom, block_size, exact_pow2
    )
    n0, n1, n2, n3 = _decode_nums_from_words(
        w0, w1, w2, bit_bias + sbit0, bit_bias + sbit1, bit_bias + sbit2, bit_bias + sbit3,
        needs_w2=needs_w2, use_dp4a=use_dp4a, use_sad_u8=use_sad_u8,
    )  # fmt: skip
    sc = tl.load(block_scales + blocks.to(tl.int64), mask=block_mask, other=0)
    mult = decode_ue4m4(sc)[:, None]
    group_valid = (
        block_mask[:, None]
        if exact_pow2
        else (block_mask[:, None] & (first_step < block_size)[None, :])
    )
    _store_decoded_group(
        out_ptr, blocks, g, first_step, block_mask, group_valid, n0, n1, n2, n3, mult,
        block_size, denom, exact_pow2, q_u32_aligned, round_int8,
    )  # fmt: skip


@triton.jit(
    do_not_specialize=[
        "num_blocks",
        "blocks_per_row",
        "bitstreams_bytes",
        "block_size",
        "step_bits",
        "num_wide_steps",
        "bytes_per_block",
    ]
)
def decode_int8_kernel(
    bitstreams,
    block_scales,
    qdata,
    row_widths,
    row_offsets,
    num_blocks,
    blocks_per_row,
    bitstreams_bytes,
    block_size,
    step_bits,
    num_wide_steps,
    bytes_per_block,
    tile_steps: tl.constexpr,
    tile_blocks: tl.constexpr,
    variable_rows: tl.constexpr,
    exact_pow2: tl.constexpr,
    needs_w2: tl.constexpr,
    use_dp4a: tl.constexpr,
    has_tail_bytes: tl.constexpr,
    ptr_aligned: tl.constexpr,
    q_u32_aligned: tl.constexpr,
    round_int8: tl.constexpr = True,
    use_sad_u8: tl.constexpr = False,
):
    """Unified LE decode of uniform or variable-row trellis blocks into INT8 or FP32."""
    _decode_blocks_le(
        bitstreams, block_scales, qdata, row_widths, row_offsets, num_blocks, blocks_per_row,
        bitstreams_bytes, block_size, step_bits, num_wide_steps, bytes_per_block, None, None, 0,
        0, tile_steps=tile_steps, tile_blocks=tile_blocks, variable_rows=variable_rows,
        exact_pow2=exact_pow2, filter_active=False, has_slot_offsets=False, per_slot_2d=False,
        needs_w2=needs_w2, use_dp4a=use_dp4a, has_tail_bytes=has_tail_bytes,
        ptr_aligned=ptr_aligned, q_u32_aligned=q_u32_aligned, round_int8=round_int8,
        use_sad_u8=use_sad_u8,
    )  # fmt: skip


@triton.jit(
    do_not_specialize=[
        "num_blocks",
        "blocks_per_row",
        "bitstreams_bytes",
        "block_size",
        "step_bits",
        "num_wide_steps",
        "bytes_per_block",
        "rows_per_slot",
        "slot_bytes",
    ]
)
def decode_slots_int8_kernel(
    bitstreams,
    block_scales,
    qdata,
    row_widths,
    row_offsets,
    active_counts_ptr,
    slot_offsets_ptr,
    num_blocks,
    blocks_per_row,
    bitstreams_bytes,
    block_size,
    step_bits,
    num_wide_steps,
    bytes_per_block,
    rows_per_slot,
    slot_bytes,
    tile_steps: tl.constexpr,
    tile_blocks: tl.constexpr,
    variable_rows: tl.constexpr,
    exact_pow2: tl.constexpr,
    filter_active: tl.constexpr,
    has_slot_offsets: tl.constexpr,
    per_slot_2d: tl.constexpr,
    needs_w2: tl.constexpr,
    use_dp4a: tl.constexpr,
    has_tail_bytes: tl.constexpr,
    ptr_aligned: tl.constexpr,
    q_u32_aligned: tl.constexpr,
    use_sad_u8: tl.constexpr = False,
):
    """Unified LE decode of MoE slot-major uniform or variable-row trellis blocks into INT8."""
    _decode_blocks_le(
        bitstreams, block_scales, qdata, row_widths, row_offsets, num_blocks, blocks_per_row,
        bitstreams_bytes, block_size, step_bits, num_wide_steps, bytes_per_block,
        active_counts_ptr, slot_offsets_ptr, rows_per_slot, slot_bytes, tile_steps=tile_steps,
        tile_blocks=tile_blocks, variable_rows=variable_rows, exact_pow2=exact_pow2,
        filter_active=filter_active, has_slot_offsets=has_slot_offsets, per_slot_2d=per_slot_2d,
        needs_w2=needs_w2, use_dp4a=use_dp4a, has_tail_bytes=has_tail_bytes,
        ptr_aligned=ptr_aligned, q_u32_aligned=q_u32_aligned, round_int8=True,
        use_sad_u8=use_sad_u8,
    )  # fmt: skip


def _decode_stream_flags(
    target: AcceleratorTarget,
    stream_bytes: int,
    *,
    variable_rows: bool = False,
    ptr_aligned: bool = True,
    per_slot_2d: bool = False,
) -> tuple[bool, bool, bool, int]:
    """Return ``(use_dp4a, use_sad_u8, has_tail_bytes, num_warps)``."""
    del variable_rows, ptr_aligned
    has_tail_bytes = per_slot_2d or (stream_bytes % 4 != 0)
    is_gfx120x = target.is_hip_architecture(*GFX120X_ARCHITECTURES)
    return (
        target.is_nvidia_cuda,
        is_gfx120x,
        has_tail_bytes,
        1 if is_gfx120x else _DEFAULT_DECODE_WARPS,
    )


def _decode_launch_flags(
    bitstreams: torch.Tensor,
    out: torch.Tensor,
    block_size: int,
    *,
    variable_rows: bool = False,
    ptr_aligned: bool = True,
    per_slot_2d: bool = False,
    round_int8: bool = True,
) -> tuple[bool, bool, bool, bool, int]:
    """Return ``(use_dp4a, use_sad_u8, has_tail_bytes, q_u32_aligned, num_warps)``."""
    target = AcceleratorTarget.from_device(bitstreams.device)
    use_dp4a, use_sad_u8, has_tail_bytes, num_warps = _decode_stream_flags(
        target,
        bitstreams.numel(),
        variable_rows=variable_rows,
        ptr_aligned=ptr_aligned,
        per_slot_2d=per_slot_2d,
    )
    q_u32_aligned = (
        round_int8 and block_size % 4 == 0 and out.is_contiguous() and out.data_ptr() % 4 == 0
    )
    return (
        use_dp4a,
        use_sad_u8,
        has_tail_bytes,
        q_u32_aligned,
        num_warps,
    )


def _launch_uniform_decode(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    layout: TrellisLayout,
    out: torch.Tensor,
    *,
    round_int8: bool,
) -> None:
    num_blocks = bitstreams.shape[0]
    if num_blocks == 0:
        return
    tile_steps = triton.next_power_of_2(layout.block_size)
    grid = (triton.cdiv(num_blocks, _BLOCKS_PER_PROGRAM),)
    needs_w2 = layout.block_bits > 5 * layout.block_size
    ptr_aligned = bitstreams.is_contiguous() and bitstreams.data_ptr() % 4 == 0
    use_dp4a, use_sad_u8, has_tail_bytes, q_u32_aligned, num_warps = _decode_launch_flags(
        bitstreams,
        out,
        layout.block_size,
        variable_rows=False,
        ptr_aligned=ptr_aligned,
        round_int8=round_int8,
    )
    with device_context(bitstreams.device):
        decode_int8_kernel[grid](
            bitstreams,
            block_scales,
            out,
            None,
            None,
            num_blocks,
            0,
            bitstreams.numel(),
            layout.block_size,
            layout.step_bits,
            layout.num_wide_steps,
            layout.bytes_per_block,
            tile_steps=tile_steps,
            tile_blocks=_BLOCKS_PER_PROGRAM,
            variable_rows=False,
            exact_pow2=layout.block_size == tile_steps,
            needs_w2=needs_w2,
            use_dp4a=use_dp4a,
            has_tail_bytes=has_tail_bytes,
            ptr_aligned=ptr_aligned,
            q_u32_aligned=q_u32_aligned,
            round_int8=round_int8,
            use_sad_u8=use_sad_u8,
            num_warps=num_warps,
        )


def decode_int8_out(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    layout: TrellisLayout,
    qdata: torch.Tensor,
) -> None:
    """Decode contiguous uint8 ``[S, bytes]`` streams and uint8 UE4M4 scales ``[S]`` into ``qdata``.

    ``qdata`` is contiguous INT8 holding ``S · block_size`` values in block order.
    """
    _launch_uniform_decode(bitstreams, block_scales, layout, qdata, round_int8=True)


def decode_fp32_out(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    layout: TrellisLayout,
    out: torch.Tensor,
) -> None:
    """Decode contiguous uint8 ``[S, bytes]`` streams into unrounded block-scaled FP32 ``out``."""
    _launch_uniform_decode(bitstreams, block_scales, layout, out, round_int8=False)


def compute_row_offsets(row_widths: torch.Tensor) -> torch.Tensor:
    """Compute per-row byte-offset prefixes (in blocks) for variable-row trellis streams."""
    rows = row_widths.shape[0]
    row_offsets = torch.empty(rows, dtype=torch.int64, device=row_widths.device)
    if rows > 0:
        row_offsets[:1].zero_()
    if rows > 1:
        torch.cumsum(row_widths[:-1], dim=0, dtype=torch.int64, out=row_offsets[1:])
    return row_offsets


def compute_row_offsets_2d(
    row_widths: torch.Tensor,
    *,
    dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    """Compute per-slot byte-offset prefixes (in blocks) for 2-D ``[slots, rows]`` widths."""
    num_slots, rows = row_widths.shape
    row_offsets = torch.empty((num_slots, rows), dtype=dtype, device=row_widths.device)
    if num_slots > 0 and rows > 0:
        row_offsets[:, :1].zero_()
    if num_slots > 0 and rows > 1:
        torch.cumsum(row_widths[:, :-1], dim=1, dtype=dtype, out=row_offsets[:, 1:])
    return row_offsets


def _launch_variable_rows_decode(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_widths: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
    *,
    row_offsets: torch.Tensor | None = None,
    round_int8: bool,
) -> None:
    rows, blocks_per_row = block_scales.shape
    num_blocks = rows * blocks_per_row
    if num_blocks == 0:
        return
    tile_steps = triton.next_power_of_2(block_size)
    grid = (triton.cdiv(num_blocks, _BLOCKS_PER_PROGRAM),)
    ptr_aligned = bitstreams.is_contiguous() and bitstreams.data_ptr() % 4 == 0
    use_dp4a, use_sad_u8, has_tail_bytes, q_u32_aligned, num_warps = _decode_launch_flags(
        bitstreams,
        out,
        block_size,
        variable_rows=True,
        ptr_aligned=ptr_aligned,
        round_int8=round_int8,
    )
    with device_context(bitstreams.device):
        resolved_row_offsets = (
            compute_row_offsets(row_widths) if row_offsets is None else row_offsets
        )
        decode_int8_kernel[grid](
            bitstreams,
            block_scales.view(-1),
            out,
            row_widths,
            resolved_row_offsets,
            num_blocks,
            blocks_per_row,
            bitstreams.numel(),
            block_size,
            0,
            0,
            0,
            tile_steps=tile_steps,
            tile_blocks=_BLOCKS_PER_PROGRAM,
            variable_rows=True,
            exact_pow2=block_size == tile_steps,
            needs_w2=True,
            use_dp4a=use_dp4a,
            has_tail_bytes=has_tail_bytes,
            ptr_aligned=ptr_aligned,
            q_u32_aligned=q_u32_aligned,
            round_int8=round_int8,
            use_sad_u8=use_sad_u8,
            num_warps=num_warps,
        )


def decode_variable_rows_int8_out(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_widths: torch.Tensor,
    block_size: int,
    qdata: torch.Tensor,
    *,
    row_offsets: torch.Tensor | None = None,
) -> None:
    """Decode variable-width row streams ``[total_bytes]`` and uint8 UE4M4 scales ``[R, B]``.

    ``row_widths`` is contiguous uint8 ``[R]`` holding each row's stored bytes per block;
    ``qdata`` is contiguous INT8 holding ``R · B · block_size`` values in row-major order.
    """
    _launch_variable_rows_decode(
        bitstreams,
        block_scales,
        row_widths,
        block_size,
        qdata,
        row_offsets=row_offsets,
        round_int8=True,
    )


def decode_variable_rows_fp32_out(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_widths: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
    *,
    row_offsets: torch.Tensor | None = None,
) -> None:
    """Decode variable-width row streams into unrounded block-scaled FP32 ``out``."""
    _launch_variable_rows_decode(
        bitstreams,
        block_scales,
        row_widths,
        block_size,
        out,
        row_offsets=row_offsets,
        round_int8=False,
    )


def decode_slots_int8_out(
    bitstreams: torch.Tensor,
    block_scales_u8: torch.Tensor,
    q_out: torch.Tensor,
    *,
    block_size: int,
    row_widths: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
    active_counts: torch.Tensor | None = None,
    row_offsets: torch.Tensor | None = None,
) -> None:
    """Decode uniform or variable-row ``[chunk_slots, rows, ...]`` trellis weights to INT8."""
    chunk_slots, rows_per_slot, blocks_per_row = block_scales_u8.shape
    num_blocks = chunk_slots * rows_per_slot * blocks_per_row
    if num_blocks == 0:
        return
    tile_steps = triton.next_power_of_2(block_size)
    grid = (triton.cdiv(num_blocks, _BLOCKS_PER_PROGRAM),)
    filter_active = active_counts is not None
    variable_rows = row_widths is not None
    has_slot_offsets = variable_rows and slot_offsets is not None
    per_slot_2d = variable_rows and not has_slot_offsets
    if variable_rows:
        assert row_widths is not None
        resolved_block_size = block_size
        bitstreams_bytes = bitstreams.numel()
        step_bits = num_wide_steps = bytes_per_block = 0
        slot_bytes = bitstreams.shape[1] if per_slot_2d else 0
        needs_w2 = True
        row_widths_arg = row_widths.contiguous().view(-1)
    else:
        layout = TrellisLayout.from_storage(block_size, bitstreams.shape[3])
        resolved_block_size = layout.block_size
        bitstreams_bytes = bitstreams.numel()
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        bytes_per_block = layout.bytes_per_block
        slot_bytes = 0
        needs_w2 = layout.block_bits > 5 * layout.block_size
        row_widths_arg = None

    ptr_aligned = bitstreams.is_contiguous() and bitstreams.data_ptr() % 4 == 0
    use_dp4a, use_sad_u8, has_tail_bytes, q_u32_aligned, num_warps = _decode_launch_flags(
        bitstreams,
        q_out,
        resolved_block_size,
        variable_rows=variable_rows,
        ptr_aligned=ptr_aligned,
        per_slot_2d=per_slot_2d,
    )

    with device_context(bitstreams.device):
        row_offsets_arg = (
            None
            if row_widths is None
            else (
                compute_row_offsets_2d(row_widths, dtype=torch.int32)
                if row_offsets is None
                else row_offsets
            )
            .contiguous()
            .view(-1)
        )
        decode_slots_int8_kernel[grid](
            bitstreams,
            block_scales_u8.contiguous().view(-1),
            q_out,
            row_widths_arg,
            row_offsets_arg,
            active_counts,
            slot_offsets if has_slot_offsets else None,
            num_blocks,
            blocks_per_row,
            bitstreams_bytes,
            resolved_block_size,
            step_bits,
            num_wide_steps,
            bytes_per_block,
            rows_per_slot,
            slot_bytes,
            tile_steps=tile_steps,
            tile_blocks=_BLOCKS_PER_PROGRAM,
            variable_rows=variable_rows,
            exact_pow2=resolved_block_size == tile_steps,
            filter_active=filter_active,
            has_slot_offsets=has_slot_offsets,
            per_slot_2d=per_slot_2d,
            needs_w2=needs_w2,
            use_dp4a=use_dp4a,
            has_tail_bytes=has_tail_bytes,
            ptr_aligned=ptr_aligned,
            q_u32_aligned=q_u32_aligned,
            use_sad_u8=use_sad_u8,
            num_warps=num_warps,
        )


__all__ = [
    "compute_row_offsets",
    "compute_row_offsets_2d",
    "decode_fp32_out",
    "decode_int8_kernel",
    "decode_int8_out",
    "decode_scaled_4",
    "decode_slots_int8_kernel",
    "decode_slots_int8_out",
    "decode_ue4m4",
    "decode_variable_rows_fp32_out",
    "decode_variable_rows_int8_out",
    "fma_4steps",
    "gemv_accumulate_k_blocks",
    "le_step_bits_4",
    "load_x_rot_4",
]
