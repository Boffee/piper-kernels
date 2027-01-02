"""Triton bucket-packing, pair-packing, and traceback kernels for NVIDIA Trellis v4 Viterbi."""

# Triton JIT kernel signatures and constexpr parameters are not fully modeled by Pyright.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportAttributeAccessIssue=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from ...._constants import BLOCK_SCALE_MASK
from .._policy import MAX_MB_BINS

_MAX_MB_BINS_TL = tl.constexpr(MAX_MB_BINS)
_BLOCK_SCALE_MASK_TL = tl.constexpr(BLOCK_SCALE_MASK)


@triton.jit(do_not_specialize=["n"])
def trellis_viterbi_bucket_hist_nvidia_kernel(
    scale_codes_ptr, counts_ptr, n, block: tl.constexpr
) -> None:
    """Accumulate 64-bin histogram of ``scale_codes & 63`` into ``counts_ptr``."""
    off = tl.program_id(0) * block + tl.arange(0, block)
    valid = off < n
    keys = (tl.load(scale_codes_ptr + off, mask=valid, other=0).to(tl.int32)) & _BLOCK_SCALE_MASK_TL
    hist = tl.histogram(keys, _MAX_MB_BINS_TL, mask=valid)
    bins = tl.arange(0, _MAX_MB_BINS_TL)
    tl.atomic_add(counts_ptr + bins, hist, mask=hist > 0)


@triton.jit
def trellis_viterbi_bucket_plan_nvidia_kernel(
    counts_ptr,
    bin_slot_base_ptr,
    bin_cursor_ptr,
    active_ctas_ptr,
    rows_per_cta: tl.constexpr,
) -> None:
    """Prefix-sum 64-bin counts into padded slot offsets, CTA count, and zeroed cursors."""
    bins = tl.arange(0, _MAX_MB_BINS_TL)
    counts = tl.load(counts_ptr + bins).to(tl.int32)
    ctas = (counts + rows_per_cta - 1) // rows_per_cta
    cta_starts = tl.cumsum(ctas, axis=0) - ctas
    total_ctas = tl.sum(ctas, axis=0)
    tl.store(bin_slot_base_ptr + bins, cta_starts * rows_per_cta)
    tl.store(bin_cursor_ptr + bins, tl.zeros([_MAX_MB_BINS_TL], dtype=tl.int32))
    tl.store(active_ctas_ptr, total_ctas)


@triton.jit(do_not_specialize=["n"])
def trellis_viterbi_bucket_scatter_nvidia_kernel(
    scale_codes_ptr,
    counts_ptr,
    bin_slot_base_ptr,
    bin_cursor_ptr,
    slot_to_row_ptr,
    row_to_slot_ptr,
    mb_cta_ptr,
    n,
    rows_per_cta: tl.constexpr,
    block: tl.constexpr,
) -> None:
    """Scatter rows into padded per-``m_b`` CTAs, filling ``mb_cta`` and trailing pad slots."""
    row = tl.program_id(0) * block + tl.arange(0, block)
    valid = row < n
    key = (tl.load(scale_codes_ptr + row, mask=valid, other=0).to(tl.int32)) & _BLOCK_SCALE_MASK_TL
    pos = tl.atomic_add(bin_cursor_ptr + key, 1, mask=valid)
    slot_base = tl.load(bin_slot_base_ptr + key, mask=valid, other=0)
    slot = slot_base + pos
    tl.store(slot_to_row_ptr + slot, row, mask=valid)
    tl.store(row_to_slot_ptr + row, slot, mask=valid)
    tl.store(
        mb_cta_ptr + (slot // rows_per_cta),
        key,
        mask=valid & ((pos % rows_per_cta) == 0),
    )
    cnt = tl.load(counts_ptr + key, mask=valid, other=0)
    is_last = valid & (pos == cnt - 1)
    if tl.sum(is_last.to(tl.int32)) > 0:
        rem = rows_per_cta - 1 - (pos % rows_per_cta)
        for d in tl.static_range(1, rows_per_cta):
            tl.store(slot_to_row_ptr + slot + d, row, mask=is_last & (d <= rem))


@triton.jit(do_not_specialize=["batch_pairs", "length", "slot_offset"])
def trellis_viterbi_pack_pairs_nvidia_kernel(
    w_u32_ptr,
    slot_to_row_ptr,
    active_ctas_ptr,
    w0_packed_ptr,
    w1_packed_ptr,
    batch_pairs,
    length,
    slot_offset,
    pairs_per_cta: tl.constexpr,
    block_p: tl.constexpr,
) -> None:
    """Pack ``w_norm_h [N, T, 2]`` (as uint32) into ``[T, batch_pairs]`` half2 grids."""
    t = tl.program_id(0)
    p = tl.program_id(1) * block_p + tl.arange(0, block_p)
    active_pairs = tl.load(active_ctas_ptr) * pairs_per_cta - (slot_offset >> 1)
    valid = (p < batch_pairs) & (p < active_pairs)
    s0 = slot_offset + (p << 1)
    r0 = tl.load(slot_to_row_ptr + s0, mask=valid, other=0).to(tl.int64)
    r1 = tl.load(slot_to_row_ptr + s0 + 1, mask=valid, other=0).to(tl.int64)
    v0 = tl.load(w_u32_ptr + r0 * length + t, mask=valid, other=0)
    v1 = tl.load(w_u32_ptr + r1 * length + t, mask=valid, other=0)
    w0_h2 = (v0 & 0xFFFF) | ((v1 & 0xFFFF) << 16)
    w1_h2 = (v0 >> 16) | (v1 & 0xFFFF0000)
    out_off = t.to(tl.int64) * batch_pairs + p
    tl.store(w0_packed_ptr + out_off, w0_h2, mask=valid)
    tl.store(w1_packed_ptr + out_off, w1_h2, mask=valid)


@triton.jit(
    do_not_specialize=[
        "batch",
        "num_pairs",
        "trace_steps",
        "write_bp_from",
        "slot_offset",
        "nb_slots",
    ]
)
def trellis_viterbi_traceback_nvidia_kernel(
    bp_pair_ptr,
    slot_to_row_ptr,
    row_to_slot_ptr,
    active_ctas_ptr,
    out_pair_ptr,
    overlap_ptr,
    states_ptr,
    batch,
    num_pairs,
    trace_steps,
    write_bp_from,
    slot_offset,
    nb_slots,
    rows_per_cta: tl.constexpr,
    state_bits: tl.constexpr,
    step_bits: tl.constexpr,
    m_steps: tl.constexpr,
    bp_width: tl.constexpr,
    bp_bytes: tl.constexpr,
    bp_pack2: tl.constexpr,
    block: tl.constexpr,
    has_overlap: tl.constexpr,
) -> None:
    """Trace canonical slots in ``[slot_offset, slot_offset + nb_slots)`` directly to output."""
    local_slot = (tl.program_id(0) * block + tl.arange(0, block)).to(tl.int64)
    global_slot = slot_offset + local_slot
    active_slots = tl.load(active_ctas_ptr).to(tl.int64) * rows_per_cta
    in_range = (local_slot < nb_slots) & (global_slot < active_slots)
    row = tl.load(slot_to_row_ptr + global_slot, mask=in_range, other=0).to(tl.int64)
    canon_slot = tl.load(row_to_slot_ptr + row, mask=in_range, other=-1).to(tl.int64)
    valid = in_range & (canon_slot == global_slot)
    pair = local_slot >> 1
    lane = (local_slot & 1).to(tl.int32)
    shift_bits = (lane << (2 if bp_bytes == 1 else (3 if bp_bytes == 2 else 4))).to(tl.int32)
    mask_a: tl.constexpr = 0xF if bp_bytes == 1 else (0xFF if bp_bytes == 2 else 0xFFFF)
    out_bits: tl.constexpr = state_bits - step_bits
    tile_bits: tl.constexpr = m_steps * step_bits
    outer_bits: tl.constexpr = out_bits - tile_bits
    outer_mask: tl.constexpr = (1 << outer_bits) - 1
    if has_overlap:
        j = tl.load(overlap_ptr + row, mask=valid, other=0).to(tl.int64)
    else:
        out_u32 = tl.load(out_pair_ptr + pair, mask=valid, other=0).to(tl.uint32)
        j = ((out_u32 >> (lane << 4)) & 0xFFFF).to(tl.int64)
    last_bp = trace_steps - 1
    for i in range(trace_steps):
        bp_t = last_bp - i
        if m_steps > 1:
            t_abs = write_bp_from + bp_t
            r = t_abs % m_steps
            c_bits = (r + 1) * step_bits
            low_mask = (1 << c_bits) - 1
            low_c = j & low_mask
            j_hi = (j >> c_bits) & outer_mask
            high_a = j >> (outer_bits + c_bits)
            bp_idx = (j_hi << tile_bits) | (high_a << c_bits) | low_c
        else:
            bp_idx = j
        if bp_pack2:
            packed = tl.load(
                bp_pair_ptr + (bp_t * num_pairs + pair) * bp_width + (bp_idx >> 1),
                mask=valid,
                other=0,
            ).to(tl.uint32)
            nibble = (packed >> ((bp_idx & 1).to(tl.int32) << 2)) & 0xF
            a = ((nibble >> (lane << 1)) & 0x3).to(tl.int64)
        else:
            packed = tl.load(
                bp_pair_ptr + (bp_t * num_pairs + pair) * bp_width + bp_idx,
                mask=valid,
                other=0,
            ).to(tl.uint32)
            a = ((packed >> shift_bits) & mask_a).to(tl.int64)
        state = (a << out_bits) | j
        tl.store(states_ptr + bp_t * batch + row, state.to(tl.int32), mask=valid)
        j = state >> step_bits


__all__ = [
    "trellis_viterbi_bucket_hist_nvidia_kernel",
    "trellis_viterbi_bucket_plan_nvidia_kernel",
    "trellis_viterbi_bucket_scatter_nvidia_kernel",
    "trellis_viterbi_pack_pairs_nvidia_kernel",
    "trellis_viterbi_traceback_nvidia_kernel",
]
