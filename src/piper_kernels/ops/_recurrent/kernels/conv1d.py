"""Pure Triton JIT kernels for parameterized causal depthwise 1-D convolution.

Supports arbitrary ``kernel_size >= 1``, ``dilation >= 1``, optional bias and
SiLU activation, strided ``[B, T, C]`` inputs, and optional circular ring-buffer
``conv_state`` (``[slots, ring_size, C]`` with read-only ``conv_state_pos``),
including speculative full-prefix ring commits without host readbacks.
"""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_launch_dependents


@triton.jit
def _ring_wrap(idx, ring_size, pow2_ring: tl.constexpr):
    """Map any signed token index into ``[0, ring_size)`` using a bitmask when power-of-2."""
    if pow2_ring:
        return idx & (ring_size - 1)
    rem = idx % ring_size
    return tl.where(rem < 0, rem + ring_size, rem)


@triton.jit
def _resolve_conv_slot(
    b,
    cpos_ptr,
    state_idx_ptr,
    num_slots,
    stride_cp,
    stride_si,
    has_state: tl.constexpr,
    has_state_indices: tl.constexpr,
):
    """Resolve batch row ``b`` to ``(slot, valid_slot, ring_pos)`` for ring ``conv_state``."""
    if has_state:
        if has_state_indices:
            slot = tl.load(state_idx_ptr + b * stride_si).to(tl.int64)
            valid_slot = (slot >= 0) & (slot < num_slots)
        else:
            slot = b
            valid_slot = True
        ring_pos = tl.load(cpos_ptr + b * stride_cp).to(tl.int64)
    else:
        slot = tl.full((), 0, dtype=tl.int64)
        valid_slot = False
        ring_pos = tl.full((), 0, dtype=tl.int64)
    return slot, valid_slot, ring_pos


@triton.jit
def _load_virtual_2d_f32(
    offs_t,
    tile_t_start,
    tap_shift,
    b,
    slot,
    valid_slot,
    state_len,
    ring_pos,
    ring_size,
    seq_len,
    offs_c,
    mask_2d,
    state_ptr,
    stride_sb,
    stride_st,
    stride_sc,
    x_ptr,
    stride_xb,
    stride_xt,
    stride_xc,
    has_state: tl.constexpr,
    pow2_ring: tl.constexpr,
    block_t: tl.constexpr,
    block_c: tl.constexpr,
):
    if tile_t_start + tap_shift >= state_len:
        # Fast interior tile: every tap position lies inside x.
        x_idx = offs_t + tap_shift - state_len
        return tl.load(
            x_ptr + b * stride_xb + x_idx[:, None] * stride_xt + offs_c[None, :] * stride_xc,
            mask=mask_2d & (x_idx[:, None] >= 0) & (x_idx[:, None] < seq_len),
            other=0.0,
        ).to(tl.float32)

    if tile_t_start + tap_shift + block_t <= state_len:
        # Pure-state tile (e.g., decode V=1 or dilated early taps): skip x loads altogether.
        if has_state and valid_slot:
            state_t = _ring_wrap(
                ring_pos - state_len + offs_t + tap_shift, ring_size, pow2_ring=pow2_ring
            )
            return tl.load(
                state_ptr
                + slot * stride_sb
                + state_t[:, None] * stride_st
                + offs_c[None, :] * stride_sc,
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)
        return tl.zeros([block_t, block_c], dtype=tl.float32)

    v_idx = offs_t + tap_shift
    x_idx = v_idx - state_len
    is_x = (x_idx >= 0) & (x_idx < seq_len)
    tok = tl.load(
        x_ptr + b * stride_xb + x_idx[:, None] * stride_xt + offs_c[None, :] * stride_xc,
        mask=mask_2d & is_x[:, None],
        other=0.0,
    ).to(tl.float32)
    if has_state and valid_slot:
        is_s = v_idx < state_len
        state_t = _ring_wrap(ring_pos - state_len + v_idx, ring_size, pow2_ring=pow2_ring)
        s_tok = tl.load(
            state_ptr
            + slot * stride_sb
            + state_t[:, None] * stride_st
            + offs_c[None, :] * stride_sc,
            mask=mask_2d & is_s[:, None],
            other=0.0,
        ).to(tl.float32)
        tok = tl.where(is_s[:, None], s_tok, tok)
    return tok


@triton.jit
def _eval_conv1d_2d_tile(
    x_ptr,
    w_ptr,
    bias_ptr,
    state_ptr,
    y_ptr,
    b,
    slot,
    valid_slot,
    ring_pos,
    tile_t_start,
    offs_t,
    offs_y,
    offs_c,
    c_mask,
    mask_2d,
    seq_len,
    kernel_size,
    dilation,
    state_len,
    ring_size,
    stride_xb,
    stride_xt,
    stride_xc,
    stride_wc,
    stride_wk,
    stride_bias,
    stride_sb,
    stride_st,
    stride_sc,
    stride_yb,
    stride_yt,
    stride_yc,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    has_state: tl.constexpr,
    pow2_ring: tl.constexpr,
    block_t: tl.constexpr,
    block_c: tl.constexpr,
):
    """Evaluate one 2D ``[block_t, block_c]`` depthwise causal conv1d tile and store ``y``."""
    if has_bias:
        bias_vals = tl.load(bias_ptr + offs_c * stride_bias, mask=c_mask, other=0.0).to(tl.float32)
        acc = tl.broadcast_to(bias_vals[None, :], (block_t, block_c))
    else:
        acc = tl.zeros([block_t, block_c], dtype=tl.float32)

    for tap in range(kernel_size):
        w_val = tl.load(
            w_ptr + offs_c * stride_wc + tap * stride_wk,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        tok = _load_virtual_2d_f32(
            offs_t,
            tile_t_start,
            tap * dilation,
            b,
            slot,
            valid_slot,
            state_len,
            ring_pos,
            ring_size,
            seq_len,
            offs_c,
            mask_2d,
            state_ptr,
            stride_sb,
            stride_st,
            stride_sc,
            x_ptr,
            stride_xb,
            stride_xt,
            stride_xc,
            has_state=has_state,
            pow2_ring=pow2_ring,
            block_t=block_t,
            block_c=block_c,
        )
        acc += tok * w_val[None, :]

    if apply_silu:
        acc = acc * tl.sigmoid(acc)
    tl.store(
        y_ptr + b * stride_yb + offs_y[:, None] * stride_yt + offs_c[None, :] * stride_yc,
        acc.to(y_ptr.dtype.element_ty),
        mask=mask_2d,
    )


@triton.jit
def _commit_conv_state(
    b,
    slot,
    valid_slot,
    state_len,
    ring_pos,
    ring_offset,
    ring_size,
    seq_len,
    offs_c,
    c_mask,
    state_ptr,
    stride_sb,
    stride_st,
    stride_sc,
    x_ptr,
    stride_xb,
    stride_xt,
    stride_xc,
    pow2_ring: tl.constexpr,
):
    """Write newly committed tokens into circular ring ``conv_state[slot]`` in place."""
    if valid_slot:
        # When all newly committed tokens fit in the (ring_size - state_len) free ring
        # slots without overwriting prior history, write every token so callers can advance
        # conv_state_pos by any accepted speculative prefix 0..seq_len. Otherwise (e.g.,
        # prefill or tight rings), write only the final state_len tokens.
        max_prefix = tl.maximum(state_len, ring_size - state_len)
        k_write = tl.where(seq_len <= max_prefix, seq_len, state_len)
        start_j = seq_len - k_write
        dst_t = _ring_wrap(ring_pos + ring_offset + start_j, ring_size, pow2_ring=pow2_ring)
        zero_i64 = tl.full((), 0, dtype=tl.int64)
        for step in range(k_write):
            j = start_j + step
            tok_raw = tl.load(
                x_ptr + b * stride_xb + j * stride_xt + offs_c * stride_xc,
                mask=c_mask,
                other=0.0,
            )
            tl.store(
                state_ptr + slot * stride_sb + dst_t * stride_st + offs_c * stride_sc,
                tok_raw,
                mask=c_mask,
            )
            next_dst = dst_t + 1
            dst_t = tl.where(next_dst < ring_size, next_dst, zero_i64)


@triton.jit
def causal_conv1d_step_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    state_ptr,
    cpos_ptr,
    state_idx_ptr,
    y_ptr,
    seq_len,
    channels,
    kernel_size,
    dilation,
    state_len,
    ring_size,
    num_slots,
    stride_xb,
    stride_xt,
    stride_xc,
    stride_wc,
    stride_wk,
    stride_bias,
    stride_sb,
    stride_st,
    stride_sc,
    stride_cp,
    stride_si,
    stride_yb,
    stride_yt,
    stride_yc,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    has_state: tl.constexpr,
    pow2_ring: tl.constexpr,
    has_state_indices: tl.constexpr,
    commit_x: tl.constexpr,
    block_t: tl.constexpr,
    block_c: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Single-CTA 2D-tiled decode, speculative verify, and vectorized ring-commit kernel."""
    # Signal dependent grid (e.g., gdn_recurrent_kernel) immediately so it can preload cold-DRAM
    # state concurrently while conv1d computes y_ptr; its gdc_wait() barriers on our exit.
    gdc_launch_dependents(use_pdl)

    b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_t = tl.arange(0, block_t).to(tl.int64)
    offs_c = pid_c * block_c + tl.arange(0, block_c).to(tl.int64)
    c_mask = offs_c < channels
    mask_2d = (offs_t < seq_len)[:, None] & c_mask[None, :]

    slot, valid_slot, ring_pos = _resolve_conv_slot(
        b,
        cpos_ptr,
        state_idx_ptr,
        num_slots,
        stride_cp,
        stride_si,
        has_state=has_state,
        has_state_indices=has_state_indices,
    )

    _eval_conv1d_2d_tile(
        x_ptr,
        w_ptr,
        bias_ptr,
        state_ptr,
        y_ptr,
        b,
        slot,
        valid_slot,
        ring_pos,
        0,
        offs_t,
        offs_t,
        offs_c,
        c_mask,
        mask_2d,
        seq_len,
        kernel_size,
        dilation,
        state_len,
        ring_size,
        stride_xb,
        stride_xt,
        stride_xc,
        stride_wc,
        stride_wk,
        stride_bias,
        stride_sb,
        stride_st,
        stride_sc,
        stride_yb,
        stride_yt,
        stride_yc,
        has_bias=has_bias,
        apply_silu=apply_silu,
        has_state=has_state,
        pow2_ring=pow2_ring,
        block_t=block_t,
        block_c=block_c,
    )

    if has_state and commit_x:  # noqa: SIM102 - keep constexpr guard outer
        if valid_slot:
            # Since seq_len <= block_t and k_write <= min(seq_len, ring_size), every active row
            # maps to a distinct ring slot so the entire commit completes in one vectorized store.
            # When block_t > 1, Triton splits offs_t across warps; barrier before in-place ring
            # writes so tight rings (ring_size < state_len + seq_len) cannot race peer-warp reads.
            if block_t > 1:
                tl.debug_barrier()
            max_prefix = tl.maximum(state_len, ring_size - state_len)
            k_write = tl.where(seq_len <= max_prefix, seq_len, state_len)
            start_j = seq_len - k_write
            j = start_j + offs_t
            w_mask = (offs_t < k_write)[:, None] & c_mask[None, :]
            dst_t = _ring_wrap(ring_pos + j, ring_size, pow2_ring=pow2_ring)
            tok_raw = tl.load(
                x_ptr + b * stride_xb + j[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                mask=w_mask,
                other=0.0,
            )
            tl.store(
                state_ptr
                + slot * stride_sb
                + dst_t[:, None] * stride_st
                + offs_c[None, :] * stride_sc,
                tok_raw,
                mask=w_mask,
            )


@triton.jit
def causal_conv1d_prefill_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    state_ptr,
    cpos_ptr,
    state_idx_ptr,
    y_ptr,
    seq_len,
    channels,
    kernel_size,
    dilation,
    state_len,
    ring_size,
    num_slots,
    stride_xb,
    stride_xt,
    stride_xc,
    stride_wc,
    stride_wk,
    stride_bias,
    stride_sb,
    stride_st,
    stride_sc,
    stride_cp,
    stride_si,
    stride_yb,
    stride_yt,
    stride_yc,
    t_start,
    window_len,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    has_state: tl.constexpr,
    pow2_ring: tl.constexpr,
    has_state_indices: tl.constexpr,
    block_t: tl.constexpr,
    block_c: tl.constexpr,
):
    """Multi-CTA time-parallel causal depthwise conv1d prefill kernel (read-only ring state)."""
    # Pack (chan_tiles, batch) into gridDim.x with chan_tiles fastest so contiguous channel
    # rows stay adjacent in launch order while large batches avoid CUDA's 65,535 y/z limit.
    num_c_tiles = tl.cdiv(channels, block_c)
    pid_cb = tl.program_id(0)
    pid_c = (pid_cb % num_c_tiles).to(tl.int64)
    b = (pid_cb // num_c_tiles).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)

    offs_y = pid_t * block_t + tl.arange(0, block_t).to(tl.int64)
    tile_t_start = t_start + pid_t * block_t
    offs_t = tile_t_start + tl.arange(0, block_t).to(tl.int64)
    offs_c = pid_c * block_c + tl.arange(0, block_c).to(tl.int64)
    c_mask = offs_c < channels
    mask_2d = (offs_y < window_len)[:, None] & c_mask[None, :]

    slot, valid_slot, ring_pos = _resolve_conv_slot(
        b,
        cpos_ptr,
        state_idx_ptr,
        num_slots,
        stride_cp,
        stride_si,
        has_state=has_state,
        has_state_indices=has_state_indices,
    )

    _eval_conv1d_2d_tile(
        x_ptr,
        w_ptr,
        bias_ptr,
        state_ptr,
        y_ptr,
        b,
        slot,
        valid_slot,
        ring_pos,
        tile_t_start,
        offs_t,
        offs_y,
        offs_c,
        c_mask,
        mask_2d,
        seq_len,
        kernel_size,
        dilation,
        state_len,
        ring_size,
        stride_xb,
        stride_xt,
        stride_xc,
        stride_wc,
        stride_wk,
        stride_bias,
        stride_sb,
        stride_st,
        stride_sc,
        stride_yb,
        stride_yt,
        stride_yc,
        has_bias=has_bias,
        apply_silu=apply_silu,
        has_state=has_state,
        pow2_ring=pow2_ring,
        block_t=block_t,
        block_c=block_c,
    )


@triton.jit
def causal_conv1d_commit_state_kernel(
    x_ptr,
    state_ptr,
    cpos_ptr,
    state_idx_ptr,
    seq_len,
    channels,
    state_len,
    ring_size,
    num_slots,
    stride_xb,
    stride_xt,
    stride_xc,
    stride_sb,
    stride_st,
    stride_sc,
    stride_cp,
    stride_si,
    ring_offset,
    pow2_ring: tl.constexpr,
    has_state_indices: tl.constexpr,
    block_c: tl.constexpr,
):
    """Race-free follow-up circular ring update kernel launched after multi-CTA prefill."""
    b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_c = pid_c * block_c + tl.arange(0, block_c).to(tl.int64)
    c_mask = offs_c < channels

    slot, valid_slot, ring_pos = _resolve_conv_slot(
        b,
        cpos_ptr,
        state_idx_ptr,
        num_slots,
        stride_cp,
        stride_si,
        has_state=True,
        has_state_indices=has_state_indices,
    )

    _commit_conv_state(
        b,
        slot,
        valid_slot,
        state_len,
        ring_pos,
        ring_offset,
        ring_size,
        seq_len,
        offs_c,
        c_mask,
        state_ptr,
        stride_sb,
        stride_st,
        stride_sc,
        x_ptr,
        stride_xb,
        stride_xt,
        stride_xc,
        pow2_ring=pow2_ring,
    )
