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
def _load_virtual_1d_f32(
    v_idx,
    b,
    slot,
    valid_slot,
    state_len,
    ring_pos,
    ring_size,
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
    has_state: tl.constexpr,
    pow2_ring: tl.constexpr,
    block_c: tl.constexpr,
):
    if v_idx < state_len:
        if has_state and valid_slot:
            state_t = _ring_wrap(ring_pos - state_len + v_idx, ring_size, pow2_ring=pow2_ring)
            return tl.load(
                state_ptr + slot * stride_sb + state_t * stride_st + offs_c * stride_sc,
                mask=c_mask,
                other=0.0,
            ).to(tl.float32)
        return tl.zeros([block_c], dtype=tl.float32)
    x_idx = v_idx - state_len
    return tl.load(
        x_ptr + b * stride_xb + x_idx * stride_xt + offs_c * stride_xc,
        mask=c_mask,
        other=0.0,
    ).to(tl.float32)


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
):
    if tile_t_start + tap_shift >= state_len:
        # Fast interior tile: every tap position lies inside x.
        x_idx = offs_t + tap_shift - state_len
        return tl.load(
            x_ptr + b * stride_xb + x_idx[:, None] * stride_xt + offs_c[None, :] * stride_xc,
            mask=mask_2d & (x_idx[:, None] >= 0) & (x_idx[:, None] < seq_len),
            other=0.0,
        ).to(tl.float32)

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
def _commit_conv_state(
    b,
    slot,
    valid_slot,
    state_len,
    ring_pos,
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
        dst_t = _ring_wrap(ring_pos + start_j, ring_size, pow2_ring=pow2_ring)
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
    block_c: tl.constexpr,
):
    """Single-CTA decode, speculative verify, and in-place circular ring update kernel."""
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
        has_state=has_state,
        has_state_indices=has_state_indices,
    )

    bias_vals = (
        tl.load(bias_ptr + offs_c * stride_bias, mask=c_mask, other=0.0).to(tl.float32)
        if has_bias
        else tl.zeros([block_c], dtype=tl.float32)
    )

    # Read conv_state strictly read-only while producing all seq_len outputs.
    for t in range(seq_len):
        acc = bias_vals
        for tap in range(kernel_size):
            w_val = tl.load(
                w_ptr + offs_c * stride_wc + tap * stride_wk,
                mask=c_mask,
                other=0.0,
            ).to(tl.float32)
            tok = _load_virtual_1d_f32(
                t + tap * dilation,
                b,
                slot,
                valid_slot,
                state_len,
                ring_pos,
                ring_size,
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
                has_state=has_state,
                pow2_ring=pow2_ring,
                block_c=block_c,
            )
            acc += w_val * tok
        if apply_silu:
            acc = acc * tl.sigmoid(acc)
        tl.store(
            y_ptr + b * stride_yb + t * stride_yt + offs_c * stride_yc,
            acc.to(y_ptr.dtype.element_ty),
            mask=c_mask,
        )

    if has_state and commit_x:
        _commit_conv_state(
            b,
            slot,
            valid_slot,
            state_len,
            ring_pos,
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

    offs_t = pid_t * block_t + tl.arange(0, block_t).to(tl.int64)
    offs_c = pid_c * block_c + tl.arange(0, block_c).to(tl.int64)
    mask_2d = (offs_t < seq_len)[:, None] & (offs_c < channels)[None, :]
    c_mask = offs_c < channels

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

    if has_bias:
        bias_vals = tl.load(bias_ptr + offs_c * stride_bias, mask=c_mask, other=0.0).to(tl.float32)
        acc = tl.broadcast_to(bias_vals[None, :], (block_t, block_c))
    else:
        acc = tl.zeros([block_t, block_c], dtype=tl.float32)

    tile_t_start = pid_t * block_t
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
        )
        acc += tok * w_val[None, :]

    if apply_silu:
        acc = acc * tl.sigmoid(acc)
    tl.store(
        y_ptr + b * stride_yb + offs_t[:, None] * stride_yt + offs_c[None, :] * stride_yc,
        acc.to(y_ptr.dtype.element_ty),
        mask=mask_2d,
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
