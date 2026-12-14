"""Shared Triton scalar-promotion, visibility-bound, and open-tail helpers."""

# Triton JIT helpers use uppercase constexpr conventions.
# ruff: noqa: N803
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _as_i64(x):
    """Promote any Triton scalar or specialized Python int literal (e.g. 1) to int64."""
    return tl.zeros((), dtype=tl.int64) + x


@triton.jit
def _as_f32(x):
    """Promote any Triton scalar or specialized Python int literal (e.g. 1) to float32."""
    return tl.zeros((), dtype=tl.float32) + x


@triton.jit
def _round_symmetric_i8(x_scaled):
    """Symmetric round-half-away-from-zero to ``int8`` clamped to ``[-127, 127]``."""
    rounded = tl.where(x_scaled >= 0.0, tl.floor(x_scaled + 0.5), tl.ceil(x_scaled - 0.5))
    return tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)


@triton.jit
def _row_visibility_bounds(
    p_q,
    avail_blocks,
    k_group,
    window_left,
    eff_right,
):
    """Compute scalar ``(b_start, b_end, visible, complete_blocks)`` in int64 for one row."""
    if eff_right >= 0:
        max_tok = p_q + eff_right
        complete_blocks = tl.where(max_tok >= 0, (max_tok + 1) // k_group, 0)
        b_end = tl.minimum(avail_blocks, complete_blocks)
    else:
        complete_blocks = avail_blocks
        b_end = avail_blocks

    if window_left >= 0:
        min_tok = p_q - window_left
        raw_b_start = tl.where(min_tok > 0, min_tok // k_group, 0)
        b_start = tl.minimum(raw_b_start, b_end)
    else:
        b_start = tl.zeros((), dtype=tl.int64)

    visible = tl.maximum(b_end - b_start, 0)
    return b_start, b_end, visible, complete_blocks


@triton.jit
def _load_row_bounds(
    pid_b,
    q_glob_i64,
    q_offsets_ptr,
    num_key_blocks_ptr,
    q_offset_scalar,
    K_blocks,
    k_group,
    window_left,
    eff_right,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_NUM_KEY_BLOCKS: tl.constexpr,
):
    """Load per-row offset/valid block count and resolve int64 visibility bounds."""
    k_blocks_i64 = _as_i64(K_blocks)
    k_group_i64 = _as_i64(k_group)
    win_l_i64 = _as_i64(window_left)
    eff_r_i64 = _as_i64(eff_right)

    if HAS_Q_OFFSETS:
        q_off = tl.load(q_offsets_ptr + pid_b).to(tl.int64)
    else:
        q_off = _as_i64(q_offset_scalar)

    if HAS_NUM_KEY_BLOCKS:
        avail = tl.minimum(
            tl.maximum(tl.load(num_key_blocks_ptr + pid_b).to(tl.int64), 0), k_blocks_i64
        )
    else:
        avail = k_blocks_i64

    p_q = q_off + q_glob_i64
    b_start, b_end, visible, complete_blocks = _row_visibility_bounds(
        p_q, avail, k_group_i64, win_l_i64, eff_r_i64
    )
    return p_q, avail, b_start, b_end, visible, complete_blocks


@triton.jit
def _row_open_tail(
    p_q,
    avail_blocks,
    complete_blocks,
    k_group,
    window_left,
    eff_right,
):
    """Compute scalar ``(tail_start, tail_len)`` in int32 for one row's open-group tail."""
    k_group_i64 = _as_i64(k_group)
    win_l_i64 = _as_i64(window_left)
    eff_r_i64 = _as_i64(eff_right)
    if eff_r_i64 >= 0:
        max_tok = p_q + eff_r_i64
        raw_tail_start = complete_blocks * k_group_i64
        raw_tail_end = tl.maximum(max_tok + 1, 0)
        if win_l_i64 >= 0:
            min_tok = p_q - win_l_i64
            tail_start = tl.maximum(raw_tail_start, min_tok)
        else:
            tail_start = raw_tail_start
        tail_start = tl.where(max_tok >= 0, tail_start, 0)
        tail_len = tl.maximum(raw_tail_end - tail_start, 0)
    else:
        tail_start = avail_blocks * k_group_i64
        tail_len = tl.zeros((), dtype=tl.int64)
    return tail_start.to(tl.int32), tail_len.to(tl.int32)
