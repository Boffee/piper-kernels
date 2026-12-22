"""Shared Triton scalar-promotion, visibility-bound, and open-tail helpers."""

# Triton JIT helpers use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _as_i64(x):
    """Promote any Triton/Gluon scalar or specialized Python int literal (e.g. 1) to int64."""
    return tl.cast(0, tl.int64) + x


@triton.jit
def _as_f32(x):
    """Promote any Triton/Gluon scalar or specialized Python int literal (e.g. 1) to float32."""
    return tl.cast(0.0, tl.float32) + x


@triton.jit
def _row_visibility_bounds(
    p_q,
    avail_blocks,
    block_tokens,
    window_left,
    eff_right,
):
    """Compute scalar ``(b_start, b_end, visible, complete_blocks)`` in int64 for one row."""
    if eff_right >= 0:
        max_tok = p_q + eff_right
        complete_blocks = tl.where(max_tok >= 0, (max_tok + 1) // block_tokens, 0)
        b_end = tl.minimum(avail_blocks, complete_blocks)
    else:
        complete_blocks = avail_blocks
        b_end = avail_blocks

    if window_left >= 0:
        min_tok = p_q - window_left
        raw_b_start = tl.where(min_tok > 0, min_tok // block_tokens, 0)
        b_start = tl.minimum(raw_b_start, b_end)
    else:
        b_start = tl.cast(0, tl.int64)

    visible = tl.maximum(b_end - b_start, 0)
    return b_start, b_end, visible, complete_blocks


@triton.jit
def _load_row_bounds(
    pid_b,
    q_glob_i64,
    q_offsets_ptr,
    num_key_blocks_ptr,
    q_offset_scalar,
    k_blocks,
    block_tokens,
    window_left,
    eff_right,
    has_q_offsets: tl.constexpr,
    has_num_key_blocks: tl.constexpr,
):
    """Load per-row offset/valid block count and resolve int64 visibility bounds."""
    k_blocks_i64 = _as_i64(k_blocks)
    block_tokens_i64 = _as_i64(block_tokens)
    win_l_i64 = _as_i64(window_left)
    eff_r_i64 = _as_i64(eff_right)

    if has_q_offsets:
        q_off = tl.load(q_offsets_ptr + pid_b).to(tl.int64)
    else:
        q_off = _as_i64(q_offset_scalar)

    if has_num_key_blocks:
        avail = tl.minimum(
            tl.maximum(tl.load(num_key_blocks_ptr + pid_b).to(tl.int64), 0), k_blocks_i64
        )
    else:
        avail = k_blocks_i64

    p_q = q_off + q_glob_i64
    b_start, b_end, visible, complete_blocks = _row_visibility_bounds(
        p_q, avail, block_tokens_i64, win_l_i64, eff_r_i64
    )
    return p_q, avail, b_start, b_end, visible, complete_blocks


@triton.jit
def _load_radix_row(
    row,
    q_start,
    q_offset_scalar,
    q_chunk,
    k_blocks,
    block_tokens,
    window_left,
    eff_right,
    q_offsets_ptr,
    num_key_blocks_ptr,
    has_q_offsets: tl.constexpr,
    has_num_key_blocks: tl.constexpr,
):
    """Unpack flattened chunk ``row`` and resolve int64 row indices plus visibility bounds."""
    pid_b = row // q_chunk
    q_local = row % q_chunk
    b_i64 = _as_i64(pid_b)
    q_loc_i64 = _as_i64(q_local)
    q_glob_i64 = _as_i64(q_start + q_local)
    p_q, avail, b_start, b_end, visible, complete_blocks = _load_row_bounds(
        pid_b,
        q_glob_i64,
        q_offsets_ptr,
        num_key_blocks_ptr,
        q_offset_scalar,
        k_blocks,
        block_tokens,
        window_left,
        eff_right,
        has_q_offsets=has_q_offsets,
        has_num_key_blocks=has_num_key_blocks,
    )
    return b_i64, q_loc_i64, q_glob_i64, p_q, avail, b_start, b_end, visible, complete_blocks


@triton.jit
def _row_open_tail(
    p_q,
    avail_blocks,
    complete_blocks,
    block_tokens,
    window_left,
    eff_right,
):
    """Compute scalar ``(tail_start, tail_len)`` in int32 for one row's open-group tail."""
    block_tokens_i64 = _as_i64(block_tokens)
    win_l_i64 = _as_i64(window_left)
    eff_r_i64 = _as_i64(eff_right)
    if eff_r_i64 >= 0:
        max_tok = p_q + eff_r_i64
        raw_tail_start = complete_blocks * block_tokens_i64
        raw_tail_end = tl.maximum(max_tok + 1, 0)
        if win_l_i64 >= 0:
            min_tok = p_q - win_l_i64
            tail_start = tl.maximum(raw_tail_start, min_tok)
        else:
            tail_start = raw_tail_start
        tail_start = tl.where(max_tok >= 0, tail_start, 0)
        tail_len = tl.maximum(raw_tail_end - tail_start, 0)
    else:
        tail_start = avail_blocks * block_tokens_i64
        tail_len = tl.cast(0, tl.int64)
    return tail_start.to(tl.int32), tail_len.to(tl.int32)
