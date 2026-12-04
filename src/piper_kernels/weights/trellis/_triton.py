"""Unified little-endian Triton decode of variable-row Trellis v4 (V=2, L=18) blocks into INT8.

Every 2-weight trellis step decodes independently: its 18-bit state is a circular
little-endian window inside a guard-free 4-byte-aligned block (``WRAP_GUARD_BYTES == 0``).
Two consecutive states (4 weights) span at most ``12 + 18 = 30 <= 32`` bits, so a
single 2-word ``(w0, w1)`` circular load covers the entire 2.0..6.0 bpw range with
no third-word path. Each decoded numerator pair ``(n0, n1)`` scales via exact
fixed-point integer arithmetic ``q = (n * (block_scale & 63) + 128) >> 8`` in
``[-126, 126]``.
"""

# Triton's JIT launcher and constexpr arguments are not fully represented by its
# Python typing surface.
# pyright: reportCallIssue=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import splitk_tile_bounds
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from ._amd.isa import (
    pack_4_fixedpt_int8_u32,
    packed32_u24_sad_2states_4_numerators_i32,
    u24_sad_lcg_numerator_pair_i32,
)
from ._layout import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    BLOCK_SCALE_SHIFT,
    CODE_OFFSET,
    LCG_MULTIPLIER,
    LCG_MULTIPLIER_2,
    STATE_MASK,
)
from ._nvidia.isa import dp4a_lcg_numerator_i32, packed32_dp4a_2states_4_numerators_i32

_BLOCKS_PER_PROGRAM = 4
_DEFAULT_DECODE_WARPS = 2
_LCG_MULTIPLIER = tl.constexpr(LCG_MULTIPLIER)
_LCG_MULTIPLIER_2 = tl.constexpr(LCG_MULTIPLIER_2)
_CODE_OFFSET = tl.constexpr(CODE_OFFSET)
_STATE_MASK = tl.constexpr(STATE_MASK)
_BLOCK_SCALE_MASK = tl.constexpr(BLOCK_SCALE_MASK)
_BLOCK_SCALE_ROUND = tl.constexpr(BLOCK_SCALE_ROUND)
_BLOCK_SCALE_SHIFT = tl.constexpr(BLOCK_SCALE_SHIFT)


@triton.jit
def _decode_lcg_numerator_pair_i32(
    states,
    use_dp4a: tl.constexpr,
    use_sad_u8: tl.constexpr = False,
):
    """Compute signed chained-24-bit LCG byte-sum numerator pair ``(n0, n1)`` from 18-bit states."""
    if use_sad_u8:
        return u24_sad_lcg_numerator_pair_i32(states)
    h0 = states * _LCG_MULTIPLIER
    h1 = (h0 & 0xFFFFFF) * _LCG_MULTIPLIER_2
    if use_dp4a:
        return dp4a_lcg_numerator_i32(h0), dp4a_lcg_numerator_i32(h1)
    n0 = ((h0 & 255) + ((h0 >> 8) & 255) + ((h0 >> 16) & 255) + (h0 >> 24)).to(
        tl.int32
    ) - _CODE_OFFSET
    n1 = ((h1 & 255) + ((h1 >> 8) & 255) + ((h1 >> 16) & 255) + (h1 >> 24)).to(
        tl.int32
    ) - _CODE_OFFSET
    return n0, n1


@triton.jit
def _load_u32_word(
    u32_ptr,
    base_byte,
    word_off,
    full_words,
    valid,
    evict_first: tl.constexpr = False,
):
    """Load a 4-byte-aligned LE uint32 word within ``full_words`` (0 outside bounds)."""
    idx = (base_byte >> 2) + word_off.to(tl.int64)
    if evict_first:
        return tl.load(
            u32_ptr + idx,
            mask=valid & (idx < full_words),
            other=0,
            eviction_policy="evict_first",
        )
    return tl.load(u32_ptr + idx, mask=valid & (idx < full_words), other=0)


@triton.jit
def _le_step_bit(step, step_bits, num_wide_steps, denom_steps, num_steps, exact_pow2: tl.constexpr):
    """Compute bit start offset for one V=2 trellis step."""
    c = step if exact_pow2 else tl.minimum(step, num_steps - 1)
    return step_bits * c + (c + 1) * num_wide_steps // denom_steps


@triton.jit
def le_step_bits_2(
    first_step,
    step_bits,
    num_wide_steps,
    denom_steps,
    num_steps,
    exact_pow2: tl.constexpr,
):
    """Compute bit start offsets for a 2-state (4-weight) V=2 group."""
    return (
        _le_step_bit(first_step, step_bits, num_wide_steps, denom_steps, num_steps, exact_pow2),
        _le_step_bit(first_step + 1, step_bits, num_wide_steps, denom_steps, num_steps, exact_pow2),
    )


@triton.jit
def _decode_words_2(
    u32_ptr,
    base_byte,
    fw0,
    fw1,
    full_words,
    valid,
    evict_first: tl.constexpr = False,
):
    """Load circular 4-byte-aligned LE uint32 pair ``(w0, w1)`` at words ``(fw0, fw1)``."""
    w0 = _load_u32_word(
        u32_ptr,
        base_byte,
        fw0,
        full_words,
        valid,
        evict_first=evict_first,
    )
    w1 = _load_u32_word(
        u32_ptr,
        base_byte,
        fw1,
        full_words,
        valid,
        evict_first=evict_first,
    )
    return w0, w1


@triton.jit
def _decode_nums_from_words(
    w0,
    w1,
    rel0,
    d1,
    use_dp4a: tl.constexpr,
    use_sad_u8: tl.constexpr = False,
):
    """Extract 2 consecutive 18-bit LE states from ``(w0, w1)`` and return 4 int32 numerators."""
    if use_sad_u8:
        return packed32_u24_sad_2states_4_numerators_i32(w0, w1, rel0, d1)
    if use_dp4a:
        return packed32_dp4a_2states_4_numerators_i32(w0, w1, rel0, d1)
    bits64 = (w1.to(tl.uint64) << 32) | w0.to(tl.uint64)
    win = (bits64 >> rel0.to(tl.uint64)).to(tl.uint32)
    st0 = win & _STATE_MASK
    st1 = (win >> d1.to(tl.uint32)) & _STATE_MASK
    n0, n1 = _decode_lcg_numerator_pair_i32(st0, use_dp4a=False, use_sad_u8=False)
    n2, n3 = _decode_lcg_numerator_pair_i32(st1, use_dp4a=False, use_sad_u8=False)
    return n0, n1, n2, n3


@triton.jit
def load_x_rot_4(
    x_rot_ptr,
    x_row_base,
    ms,
    m_mask,
    b,
    steps_all,
    first_weight,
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
        base = x_row_base + b_off + first_weight
        if x_mul4:
            base = tl.multiple_of(base, 4)
        if exact_pow2:
            x0 = tl.load(x_rot_ptr + base).to(tl.float32)
            x1 = tl.load(x_rot_ptr + base + 1).to(tl.float32)
            x2 = tl.load(x_rot_ptr + base + 2).to(tl.float32)
            x3 = tl.load(x_rot_ptr + base + 3).to(tl.float32)
        else:
            x0 = tl.load(x_rot_ptr + base, mask=first_weight < block_size, other=0.0).to(tl.float32)
            x1 = tl.load(x_rot_ptr + base + 1, mask=(first_weight + 1) < block_size, other=0.0).to(
                tl.float32
            )
            x2 = tl.load(x_rot_ptr + base + 2, mask=(first_weight + 2) < block_size, other=0.0).to(
                tl.float32
            )
            x3 = tl.load(x_rot_ptr + base + 3, mask=(first_weight + 3) < block_size, other=0.0).to(
                tl.float32
            )
    else:
        base = ms[:, None].to(tl.int64) * stride_xm + (b_off + first_weight)[None, :]
        if x_mul4:
            base = tl.multiple_of(base, [1, 4])
        rm = m_mask[:, None]
        m0 = rm if exact_pow2 else (rm & (first_weight < block_size)[None, :])
        m1 = rm if exact_pow2 else (rm & ((first_weight + 1) < block_size)[None, :])
        m2 = rm if exact_pow2 else (rm & ((first_weight + 2) < block_size)[None, :])
        m3 = rm if exact_pow2 else (rm & ((first_weight + 3) < block_size)[None, :])
        x0 = tl.load(x_rot_ptr + base, mask=m0, other=0.0).to(tl.float32)
        x1 = tl.load(x_rot_ptr + base + 1, mask=m1, other=0.0).to(tl.float32)
        x2 = tl.load(x_rot_ptr + base + 2, mask=m2, other=0.0).to(tl.float32)
        x3 = tl.load(x_rot_ptr + base + 3, mask=m3, other=0.0).to(tl.float32)
    return x0, x1, x2, x3


@triton.jit
def fma_4steps(acc, x0, x1, x2, x3, q0, q1, q2, q3, block_m: tl.constexpr):
    """Accumulate decoded 4-weight dot products into ``acc``."""
    if block_m == 1:
        acc += x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3
    else:
        acc += x0 * q0[None, :] + x1 * q1[None, :] + x2 * q2[None, :] + x3 * q3[None, :]
    return acc


@triton.jit
def decode_scaled_4(
    u32_ptr,
    block_scales_ptr,
    blk_idx,
    base_byte,
    fw0,
    fw1,
    rel0,
    d1,
    full_words,
    non_empty,
    use_dp4a: tl.constexpr,
    use_sad_u8: tl.constexpr,
):
    """Decode one 2-state (4-weight) trellis group into exact canonical INT8 values as FP32."""
    w0, w1 = _decode_words_2(
        u32_ptr,
        base_byte,
        fw0,
        fw1,
        full_words,
        non_empty,
        evict_first=True,
    )
    n0, n1, n2, n3 = _decode_nums_from_words(
        w0, w1, rel0, d1, use_dp4a=use_dp4a, use_sad_u8=use_sad_u8
    )
    sc = tl.load(block_scales_ptr + blk_idx, eviction_policy="evict_first")
    mb = (sc & _BLOCK_SCALE_MASK).to(tl.int32)
    q0 = ((n0 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.float32)
    q1 = ((n1 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.float32)
    q2 = ((n2 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.float32)
    q3 = ((n3 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.float32)
    return q0, q1, q2, q3


@triton.jit
def gemv_accumulate_k_blocks(
    x_rot_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_blk_base,
    row_base_bytes,
    width64,
    fw0,
    fw1,
    rel0,
    d1,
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
    fw0_1=None,
    fw1_1=None,
    rel0_1=None,
    d1_1=None,
    non_empty1=None,
    tile_steps: tl.constexpr = 256,
    block_m: tl.constexpr = 1,
    exact_pow2: tl.constexpr = True,
    use_dp4a: tl.constexpr = False,
    x_mul4: tl.constexpr = True,
    unroll_k: tl.constexpr = 1,
    block_n: tl.constexpr = 1,
    use_sad_u8: tl.constexpr = False,
    split_x_loads: tl.constexpr = False,
):
    """Run the unified single- or paired-row LE fixed-point K-block accumulation loop."""
    b_start, b_end = splitk_tile_bounds(blocks_per_row, pid_k, split_k)
    u32_ptr = bitstreams_ptr.to(tl.pointer_type(tl.uint32))
    full_words = limit_bytes >> 2
    num_groups: tl.constexpr = tile_steps // 4
    steps_all = tl.arange(0, tile_steps)
    first_weight = tl.arange(0, num_groups) * 4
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
                first_weight,
                block_size,
                stride_xm,
                tile_steps=tile_steps,
                block_m=block_m,
                exact_pow2=exact_pow2,
                x_mul4=x_mul4,
                split_loads=True,
            )
            q0, q1, q2, q3 = decode_scaled_4(
                u32_ptr,
                block_scales_ptr,
                row_blk_base + b,
                row_base_bytes + b64 * width64,
                fw0,
                fw1,
                rel0,
                d1,
                full_words,
                non_empty,
                use_dp4a=use_dp4a,
                use_sad_u8=use_sad_u8,
            )
        else:
            q0, q1, q2, q3 = decode_scaled_4(
                u32_ptr,
                block_scales_ptr,
                row_blk_base + b,
                row_base_bytes + b64 * width64,
                fw0,
                fw1,
                rel0,
                d1,
                full_words,
                non_empty,
                use_dp4a=use_dp4a,
                use_sad_u8=use_sad_u8,
            )
            x0, x1, x2, x3 = load_x_rot_4(
                x_rot_ptr,
                x_row_base,
                ms,
                m_mask,
                b,
                steps_all,
                first_weight,
                block_size,
                stride_xm,
                tile_steps=tile_steps,
                block_m=block_m,
                exact_pow2=exact_pow2,
                x_mul4=x_mul4,
                split_loads=False,
            )
        acc0 = fma_4steps(acc0, x0, x1, x2, x3, q0, q1, q2, q3, block_m)
        if block_n == 2:
            r0, r1, r2, r3 = decode_scaled_4(
                u32_ptr,
                block_scales_ptr,
                row_blk_base1 + b,
                row_base_bytes1 + b64 * width64_1,
                fw0_1,
                fw1_1,
                rel0_1,
                d1_1,
                full_words,
                non_empty1,
                use_dp4a=use_dp4a,
                use_sad_u8=use_sad_u8,
            )
            acc1 = fma_4steps(acc1, x0, x1, x2, x3, r0, r1, r2, r3, block_m)
    res0 = acc0[None, :] if block_m == 1 else acc0
    res1 = acc1[None, :] if block_m == 1 else acc1
    return res0, res1


@triton.jit
def _resolve_decode_addresses(
    row_offsets,
    slot_offsets_ptr,
    row_indices_ptr,
    blocks,
    blocks_per_row,
    bitstreams_bytes,
    denom_steps,
    rows_per_slot,
    row_start,
    row_offsets_stride,
    block_mask,
    has_slot_offsets: tl.constexpr,
    has_row_indices: tl.constexpr = False,
):
    """Resolve variable-row block base offsets, byte bounds, word count, and V=2 step widths."""
    row = blocks // blocks_per_row
    block_in_row = blocks - row * blocks_per_row
    if has_slot_offsets:
        local_slot = row // rows_per_slot
        local_row = row - local_slot * rows_per_slot
        slot_off_base = local_slot.to(tl.int64) * row_offsets_stride.to(tl.int64)
        off_idx = slot_off_base + local_row + row_start
    elif has_row_indices:
        local_slot = row * 0
        slot_off_base = row * 0
        off_idx = tl.load(row_indices_ptr + row, mask=block_mask, other=0).to(tl.int64)
    else:
        local_slot = row * 0
        slot_off_base = row * 0
        off_idx = row + row_start
    base_off = tl.load(row_offsets + slot_off_base, mask=block_mask, other=0).to(tl.int64)
    row_offset = tl.load(row_offsets + off_idx, mask=block_mask, other=0).to(tl.int64)
    row_next = tl.load(row_offsets + off_idx + 1, mask=block_mask, other=0).to(tl.int64)
    rel_offset = row_offset - base_off
    width = (row_next - row_offset).to(tl.int32)
    safe_row_offset = tl.maximum(rel_offset, 0)
    within_slot = safe_row_offset * blocks_per_row + block_in_row.to(tl.int64) * width.to(tl.int64)
    valid_row = block_mask & (rel_offset >= 0) & (width > 0)
    if has_slot_offsets:
        raw_slot_base = tl.load(slot_offsets_ptr + local_slot, mask=block_mask, other=0).to(
            tl.int64
        )
        valid_s = (raw_slot_base >= 0) & ((raw_slot_base & 3) == 0)
        slot_base = tl.where(valid_s, raw_slot_base, 0)
        base_bytes = (slot_base + within_slot)[:, None]
        valid_base = valid_row & valid_s
    else:
        base_bytes = within_slot[:, None]
        valid_base = valid_row
    limit_bytes = bitstreams_bytes.to(tl.int64)
    eff_code_bits = tl.minimum(tl.maximum(width, 0) * 8, denom_steps * 12)
    eff_step_bits = (eff_code_bits // denom_steps)[:, None]
    eff_wide_steps = eff_code_bits[:, None] - eff_step_bits * denom_steps
    wpb = tl.maximum(width >> 2, 1)[:, None]
    return base_bytes, limit_bytes, valid_base, eff_step_bits, eff_wide_steps, wpb


@triton.jit
def _store_decoded_group(
    out_ptr,
    blocks,
    g,
    first_weight,
    block_mask,
    group_valid,
    n0,
    n1,
    n2,
    n3,
    mb,
    block_size,
    denom_weights,
    exact_pow2: tl.constexpr,
    q_u32_aligned: tl.constexpr,
    use_sad_u8: tl.constexpr = False,
):
    """Apply fixed-point ``(n * m_b + 128) >> 8`` and store 4 INT8 weights."""
    if q_u32_aligned:
        if use_sad_u8:
            packed = pack_4_fixedpt_int8_u32(n0, n1, n2, n3, mb)
        else:
            q0 = ((n0 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.uint32) & 0xFF
            q1 = ((n1 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.uint32) & 0xFF
            q2 = ((n2 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.uint32) & 0xFF
            q3 = ((n3 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.uint32) & 0xFF
            packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
        q_u32_ptr = out_ptr.to(tl.pointer_type(tl.uint32))
        dst_u32 = blocks.to(tl.int64)[:, None] * (denom_weights >> 2) + g[None, :]
        tl.store(q_u32_ptr + dst_u32, packed, mask=group_valid)
    else:
        o0 = ((n0 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.int8)
        o1 = ((n1 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.int8)
        o2 = ((n2 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.int8)
        o3 = ((n3 * mb + _BLOCK_SCALE_ROUND) >> _BLOCK_SCALE_SHIFT).to(tl.int8)
        dst_base = blocks.to(tl.int64)[:, None] * denom_weights
        m_base = block_mask[:, None]
        for k in tl.static_range(4):  # pyright: ignore[reportGeneralTypeIssues]
            val = o0 if k == 0 else (o1 if k == 1 else (o2 if k == 2 else o3))
            m_k = m_base if exact_pow2 else (m_base & ((first_weight + k) < block_size)[None, :])
            tl.store(out_ptr + dst_base + (first_weight + k)[None, :], val, mask=m_k)


@triton.jit
def _decode_blocks_le(
    bitstreams,
    block_scales,
    out_ptr,
    row_offsets,
    num_blocks,
    blocks_per_row,
    bitstreams_bytes,
    block_size,
    active_counts_ptr,
    slot_offsets_ptr,
    rows_per_slot,
    row_start,
    row_offsets_stride,
    tile_steps: tl.constexpr,
    tile_blocks: tl.constexpr,
    exact_pow2: tl.constexpr,
    filter_active: tl.constexpr,
    has_slot_offsets: tl.constexpr,
    use_dp4a: tl.constexpr,
    q_u32_aligned: tl.constexpr,
    use_sad_u8: tl.constexpr = False,
    row_indices_ptr=None,
    has_row_indices: tl.constexpr = False,
):
    blocks = tl.program_id(0) * tile_blocks + tl.arange(0, tile_blocks)
    block_mask = blocks < num_blocks
    if filter_active:
        local_slot_all = (blocks // blocks_per_row) // rows_per_slot
        slot_active = tl.load(active_counts_ptr + local_slot_all, mask=block_mask, other=0) > 0
        if tl.sum(slot_active.to(tl.int32)) == 0:
            return
        block_mask = block_mask & slot_active

    denom_weights = tile_steps if exact_pow2 else block_size
    num_steps = block_size >> 1
    denom_steps = (tile_steps // 2) if exact_pow2 else num_steps
    num_groups: tl.constexpr = tile_steps // 4
    g = tl.arange(0, num_groups)
    first_weight = g * 4
    first_step = g * 2

    base_bytes, limit_bytes, valid_base, eff_step_bits, eff_wide_steps, wpb = (
        _resolve_decode_addresses(
            row_offsets,
            slot_offsets_ptr,
            row_indices_ptr,
            blocks,
            blocks_per_row,
            bitstreams_bytes,
            denom_steps,
            rows_per_slot,
            row_start,
            row_offsets_stride,
            block_mask,
            has_slot_offsets,
            has_row_indices=has_row_indices,
        )
    )

    sbit0, sbit1 = le_step_bits_2(
        first_step[None, :], eff_step_bits, eff_wide_steps, denom_steps, num_steps, exact_pow2
    )
    fw0 = sbit0 >> 5
    fw1 = tl.where(fw0 + 1 < wpb, fw0 + 1, 0)
    rel0 = sbit0 & 31
    d1 = sbit1 - sbit0
    decode_valid = (
        valid_base[:, None]
        if exact_pow2
        else (valid_base[:, None] & (first_weight < block_size)[None, :])
    )
    w0, w1 = _decode_words_2(
        bitstreams.to(tl.pointer_type(tl.uint32)),
        base_bytes,
        fw0,
        fw1,
        limit_bytes >> 2,
        decode_valid,
    )
    n0, n1, n2, n3 = _decode_nums_from_words(
        w0, w1, rel0, d1, use_dp4a=use_dp4a, use_sad_u8=use_sad_u8
    )
    sc = tl.load(block_scales + blocks.to(tl.int64), mask=block_mask, other=0)
    mb = (sc & _BLOCK_SCALE_MASK).to(tl.int32)[:, None]
    group_valid = (
        block_mask[:, None]
        if exact_pow2
        else (block_mask[:, None] & (first_weight < block_size)[None, :])
    )
    _store_decoded_group(
        out_ptr,
        blocks,
        g,
        first_weight,
        block_mask,
        group_valid,
        n0,
        n1,
        n2,
        n3,
        mb,
        block_size,
        denom_weights,
        exact_pow2,
        q_u32_aligned,
        use_sad_u8=use_sad_u8,
    )


@triton.jit(
    do_not_specialize=[
        "num_blocks",
        "blocks_per_row",
        "bitstreams_bytes",
        "block_size",
        "row_start",
    ]
)
def decode_int8_kernel(
    bitstreams,
    block_scales,
    qdata,
    row_offsets,
    num_blocks,
    blocks_per_row,
    bitstreams_bytes,
    block_size,
    row_start,
    tile_steps: tl.constexpr,
    tile_blocks: tl.constexpr,
    exact_pow2: tl.constexpr,
    use_dp4a: tl.constexpr,
    q_u32_aligned: tl.constexpr,
    use_sad_u8: tl.constexpr = False,
    row_indices=None,
    has_row_indices: tl.constexpr = False,
):
    """Unified LE decode of variable-row Trellis v4 blocks into INT8."""
    _decode_blocks_le(
        bitstreams,
        block_scales,
        qdata,
        row_offsets,
        num_blocks,
        blocks_per_row,
        bitstreams_bytes,
        block_size,
        None,
        None,
        0,
        row_start,
        0,
        tile_steps=tile_steps,
        tile_blocks=tile_blocks,
        exact_pow2=exact_pow2,
        filter_active=False,
        has_slot_offsets=False,
        use_dp4a=use_dp4a,
        q_u32_aligned=q_u32_aligned,
        use_sad_u8=use_sad_u8,
        row_indices_ptr=row_indices,
        has_row_indices=has_row_indices,
    )


@triton.jit(
    do_not_specialize=[
        "num_blocks",
        "blocks_per_row",
        "bitstreams_bytes",
        "block_size",
        "rows_per_slot",
        "row_start",
        "row_offsets_stride",
    ]
)
def decode_slots_int8_kernel(
    bitstreams,
    block_scales,
    qdata,
    row_offsets,
    active_counts_ptr,
    slot_offsets_ptr,
    num_blocks,
    blocks_per_row,
    bitstreams_bytes,
    block_size,
    rows_per_slot,
    row_start,
    row_offsets_stride,
    tile_steps: tl.constexpr,
    tile_blocks: tl.constexpr,
    exact_pow2: tl.constexpr,
    filter_active: tl.constexpr,
    use_dp4a: tl.constexpr,
    q_u32_aligned: tl.constexpr,
    use_sad_u8: tl.constexpr = False,
):
    """Unified LE decode of MoE slot-major 1-D variable-row Trellis v4 blocks into INT8."""
    _decode_blocks_le(
        bitstreams,
        block_scales,
        qdata,
        row_offsets,
        num_blocks,
        blocks_per_row,
        bitstreams_bytes,
        block_size,
        active_counts_ptr,
        slot_offsets_ptr,
        rows_per_slot,
        row_start,
        row_offsets_stride,
        tile_steps=tile_steps,
        tile_blocks=tile_blocks,
        exact_pow2=exact_pow2,
        filter_active=filter_active,
        has_slot_offsets=True,
        use_dp4a=use_dp4a,
        q_u32_aligned=q_u32_aligned,
        use_sad_u8=use_sad_u8,
    )


def _decode_stream_flags(target: AcceleratorTarget) -> tuple[bool, bool, int]:
    """Return ``(use_dp4a, use_sad_u8, num_warps)``."""
    is_gfx120x = target.is_hip_architecture(*GFX120X_ARCHITECTURES)
    return (
        target.is_nvidia_cuda,
        is_gfx120x,
        1 if is_gfx120x else _DEFAULT_DECODE_WARPS,
    )


def _decode_launch_flags(
    bitstreams: torch.Tensor,
    out: torch.Tensor,
    block_size: int,
) -> tuple[bool, bool, bool, int]:
    """Return ``(use_dp4a, use_sad_u8, q_u32_aligned, num_warps)``."""
    target = AcceleratorTarget.from_device(bitstreams.device)
    use_dp4a, use_sad_u8, num_warps = _decode_stream_flags(target)
    q_u32_aligned = block_size % 4 == 0 and out.is_contiguous() and out.data_ptr() % 4 == 0
    return use_dp4a, use_sad_u8, q_u32_aligned, num_warps


def decode_variable_rows_int8_out(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_offsets: torch.Tensor,
    block_size: int,
    qdata: torch.Tensor,
    *,
    row_start: int = 0,
    row_indices: torch.Tensor | None = None,
) -> None:
    """Decode variable-width row streams ``[total_bytes]`` and fixed-point scales ``[R, B]``.

    ``row_offsets`` is contiguous int32 holding cumulative per-block stored bytes per row
    (row ``r`` starts at ``(row_offsets[src] - row_offsets[0]) · B`` and stores
    ``row_offsets[src + 1] - row_offsets[src]`` bytes per block, where ``src`` is
    ``row_indices[r]`` when provided or ``row_start + r`` otherwise); ``qdata`` is
    contiguous INT8 holding ``R · B · block_size`` values in row-major order.
    """
    rows, blocks_per_row = block_scales.shape
    if row_indices is not None:
        if row_start != 0:
            raise ValueError(
                "decode_variable_rows_int8_out cannot combine row_indices with row_start"
            )
        if row_indices.ndim != 1 or row_indices.shape[0] != rows:
            raise ValueError(
                f"decode_variable_rows_int8_out expects 1-D row_indices of length {rows}, "
                f"got {tuple(row_indices.shape)}"
            )
        if row_indices.device != bitstreams.device:
            raise ValueError(
                f"decode_variable_rows_int8_out expects row_indices on {bitstreams.device}, "
                f"got {row_indices.device}"
            )
    num_blocks = rows * blocks_per_row
    if num_blocks == 0:
        return
    if not bitstreams.is_contiguous() or bitstreams.data_ptr() % 4 != 0:
        raise ValueError(
            "decode_variable_rows_int8_out requires contiguous 4-byte-aligned bitstreams"
        )
    tile_steps = triton.next_power_of_2(block_size)
    grid = (triton.cdiv(num_blocks, _BLOCKS_PER_PROGRAM),)
    use_dp4a, use_sad_u8, q_u32_aligned, num_warps = _decode_launch_flags(
        bitstreams, qdata, block_size
    )
    row_indices_arg = None if row_indices is None else row_indices.to(torch.int64).contiguous()
    with device_context(bitstreams.device):
        decode_int8_kernel[grid](
            bitstreams,
            block_scales.view(-1),
            qdata,
            row_offsets,
            num_blocks,
            blocks_per_row,
            bitstreams.numel(),
            block_size,
            row_start,
            tile_steps=tile_steps,
            tile_blocks=_BLOCKS_PER_PROGRAM,
            exact_pow2=block_size == tile_steps,
            use_dp4a=use_dp4a,
            q_u32_aligned=q_u32_aligned,
            use_sad_u8=use_sad_u8,
            row_indices=row_indices_arg,
            has_row_indices=row_indices_arg is not None,
            num_warps=num_warps,
        )


def decode_slots_int8_out(
    bitstreams: torch.Tensor,
    block_scales_u8: torch.Tensor,
    q_out: torch.Tensor,
    *,
    block_size: int,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
    active_counts: torch.Tensor | None = None,
    row_start: int = 0,
) -> None:
    """Decode variable-row 1-D ``[total_bytes]`` + ``slot_offsets`` MoE trellis weights to INT8."""
    chunk_slots, rows_per_slot, blocks_per_row = block_scales_u8.shape
    num_blocks = chunk_slots * rows_per_slot * blocks_per_row
    if num_blocks == 0:
        return
    tile_steps = triton.next_power_of_2(block_size)
    grid = (triton.cdiv(num_blocks, _BLOCKS_PER_PROGRAM),)
    filter_active = active_counts is not None
    row_offsets_stride = row_offsets.stride(0) if row_offsets.ndim == 2 else rows_per_slot + 1

    if not bitstreams.is_contiguous() or bitstreams.data_ptr() % 4 != 0:
        raise ValueError("decode_slots_int8_out requires contiguous 4-byte-aligned bitstreams")
    use_dp4a, use_sad_u8, q_u32_aligned, num_warps = _decode_launch_flags(
        bitstreams, q_out, block_size
    )

    with device_context(bitstreams.device):
        decode_slots_int8_kernel[grid](
            bitstreams,
            block_scales_u8.contiguous().view(-1),
            q_out,
            row_offsets,
            active_counts,
            slot_offsets,
            num_blocks,
            blocks_per_row,
            bitstreams.numel(),
            block_size,
            rows_per_slot,
            row_start,
            row_offsets_stride,
            tile_steps=tile_steps,
            tile_blocks=_BLOCKS_PER_PROGRAM,
            exact_pow2=block_size == tile_steps,
            filter_active=filter_active,
            use_dp4a=use_dp4a,
            q_u32_aligned=q_u32_aligned,
            use_sad_u8=use_sad_u8,
            num_warps=num_warps,
        )


__all__ = [
    "decode_int8_kernel",
    "decode_scaled_4",
    "decode_slots_int8_kernel",
    "decode_slots_int8_out",
    "decode_variable_rows_int8_out",
    "fma_4steps",
    "gemv_accumulate_k_blocks",
    "le_step_bits_2",
    "load_x_rot_4",
]
