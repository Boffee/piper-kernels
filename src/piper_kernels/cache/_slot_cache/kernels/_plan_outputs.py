"""Shared Triton JIT helpers for ``SlotDirectory`` EWMA and S3-FIFO planner kernels."""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def pad_i32_neg_one(ptr, start, end, block: tl.constexpr):
    """Fill ``ptr[start:end]`` with ``-1`` (no-op when ``start >= end``)."""
    offs = tl.arange(0, block)
    neg_one = tl.full((block,), -1, dtype=tl.int32)
    p_base = start
    while p_base < end:
        p_idx = p_base + offs
        tl.store(ptr + p_idx, neg_one, mask=p_idx < end)
        p_base += block


@triton.jit
def write_out_slots_subrange(
    ids_ptr,
    item_to_slot_ptr,
    out_slots_ptr,
    num_ids,
    item_offset,
    item_count,
    block: tl.constexpr,
    cm: tl.constexpr = "",
):
    """Map local ``ids_ptr[0..num_ids)`` within ``[0, item_count)`` to ``item_to_slot``."""
    offs = tl.arange(0, block)
    q_base = 0
    while q_base < num_ids:
        q_idx = q_base + offs
        in_q = q_idx < num_ids
        raw_e = tl.load(ids_ptr + q_idx, mask=in_q, other=-1).to(tl.int64)
        valid = in_q & (raw_e >= 0) & (raw_e < item_count)
        global_e = tl.where(valid, raw_e + item_offset, 0).to(tl.int32)
        slot = tl.load(item_to_slot_ptr + global_e, mask=valid, other=-1, cache_modifier=cm)
        tl.store(out_slots_ptr + q_idx, tl.where(valid, slot, -1), mask=in_q)
        q_base += block


__all__ = [
    "pad_i32_neg_one",
    "write_out_slots_subrange",
]
