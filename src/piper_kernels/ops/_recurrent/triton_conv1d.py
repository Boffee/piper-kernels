"""Pure-Triton kernels for parameterized causal depthwise 1-D convolution.

Supports arbitrary ``kernel_size >= 1``, ``dilation >= 1``, optional bias and
SiLU activation, strided ``[B, T, C]`` inputs, optional ``[slots, state_len, C]``
shift-buffer state with 1-D ``state_indices``, and single-pass speculative
verify / pending-token replay without host readbacks.
"""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

from .reference import ConvActivation

_STEP_MAX_SEQ_LEN = 16
# 16x64/16x128 keeps SM80/SM89/SM120/RDNA4 prefill tiles spill-free while keeping
# contiguous channel tiles adjacent in launch order for L2/MALL row reuse.
_PREFILL_BLOCK_T = 16


@triton.jit
def _ring_wrap(idx, ring_size, pow2_ring: tl.constexpr):
    """Map any signed token index into ``[0, ring_size)`` using a bitmask when power-of-2."""
    if pow2_ring:
        return idx & (ring_size - 1)
    rem = idx % ring_size
    return tl.where(rem < 0, rem + ring_size, rem)


@triton.jit
def _load_virtual_1d(
    v_idx,
    b,
    slot,
    valid_slot,
    state_len,
    ring_pos,
    ring_size,
    p_len,
    seq_len,
    offs_c,
    c_mask,
    state_ptr,
    stride_sb,
    stride_st,
    stride_sc,
    pend_ptr,
    stride_pb,
    stride_pt,
    stride_pc,
    x_ptr,
    stride_xb,
    stride_xt,
    stride_xc,
    has_state: tl.constexpr,
    has_ring_pos: tl.constexpr,
    pow2_ring: tl.constexpr,
    has_pending: tl.constexpr,
    to_f32: tl.constexpr,
    block_c: tl.constexpr,
):
    if v_idx < state_len:
        if has_state and valid_slot:
            state_t = (
                _ring_wrap(ring_pos - state_len + v_idx, ring_size, pow2_ring=pow2_ring)
                if has_ring_pos
                else v_idx
            )
            val = tl.load(
                state_ptr + slot * stride_sb + state_t * stride_st + offs_c * stride_sc,
                mask=c_mask,
                other=0.0,
            )
            if to_f32:
                val = val.to(tl.float32)
        elif to_f32:
            val = tl.zeros([block_c], dtype=tl.float32)
        else:
            val = tl.zeros([block_c], dtype=state_ptr.dtype.element_ty)
    elif has_pending and (v_idx < state_len + p_len):
        p_idx = v_idx - state_len
        val = tl.load(
            pend_ptr + b * stride_pb + p_idx * stride_pt + offs_c * stride_pc,
            mask=c_mask,
            other=0.0,
        )
        if to_f32:
            val = val.to(tl.float32)
    else:
        x_idx = v_idx - state_len - p_len
        val = tl.load(
            x_ptr + b * stride_xb + x_idx * stride_xt + offs_c * stride_xc,
            mask=c_mask & (x_idx >= 0) & (x_idx < seq_len),
            other=0.0,
        )
        if to_f32:
            val = val.to(tl.float32)
    return val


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
    p_len,
    seq_len,
    offs_c,
    mask_2d,
    state_ptr,
    stride_sb,
    stride_st,
    stride_sc,
    pend_ptr,
    stride_pb,
    stride_pt,
    stride_pc,
    x_ptr,
    stride_xb,
    stride_xt,
    stride_xc,
    has_state: tl.constexpr,
    has_ring_pos: tl.constexpr,
    pow2_ring: tl.constexpr,
    has_pending: tl.constexpr,
):
    if tile_t_start + tap_shift >= state_len:
        # Fast interior tile: every tap position lies inside x.
        x_idx = offs_t + tap_shift - state_len
        return tl.load(
            x_ptr + b * stride_xb + x_idx[:, None] * stride_xt + offs_c[None, :] * stride_xc,
            mask=mask_2d & (x_idx[:, None] >= 0) & (x_idx[:, None] < seq_len),
            other=0.0,
        ).to(tl.float32)

    p_end = state_len + p_len
    v_idx = p_len + offs_t + tap_shift
    x_idx = v_idx - p_end
    is_x = (x_idx >= 0) & (x_idx < seq_len)
    tok = tl.load(
        x_ptr + b * stride_xb + x_idx[:, None] * stride_xt + offs_c[None, :] * stride_xc,
        mask=mask_2d & is_x[:, None],
        other=0.0,
    ).to(tl.float32)
    if has_pending:
        p_idx = v_idx - state_len
        is_p = (v_idx >= state_len) & (v_idx < p_end)
        p_tok = tl.load(
            pend_ptr + b * stride_pb + p_idx[:, None] * stride_pt + offs_c[None, :] * stride_pc,
            mask=mask_2d & is_p[:, None],
            other=0.0,
        ).to(tl.float32)
        tok = tl.where(is_p[:, None], p_tok, tok)
    if has_state and valid_slot:
        is_s = v_idx < state_len
        state_t = (
            _ring_wrap(ring_pos - state_len + v_idx, ring_size, pow2_ring=pow2_ring)
            if has_ring_pos
            else v_idx
        )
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
    p_len,
    seq_len,
    offs_c,
    c_mask,
    state_ptr,
    stride_sb,
    stride_st,
    stride_sc,
    pend_ptr,
    stride_pb,
    stride_pt,
    stride_pc,
    x_ptr,
    stride_xb,
    stride_xt,
    stride_xc,
    has_ring_pos: tl.constexpr,
    pow2_ring: tl.constexpr,
    has_pending: tl.constexpr,
    commit_x: tl.constexpr,
    block_c: tl.constexpr,
):
    """Advance ``conv_state[slot]`` in place (ascending shift or ring-buffer write)."""
    commit_steps = p_len + (seq_len if commit_x else 0)
    if valid_slot and (commit_steps > 0):
        if has_ring_pos:
            # Surviving history tokens already sit at their ring positions; write only the
            # last min(commit_steps, state_len) newly committed tokens into the ring.
            k_write = tl.minimum(commit_steps, state_len)
            start_j = commit_steps - k_write
            for step in range(k_write):
                j = start_j + step
                tok_raw = _load_virtual_1d(
                    state_len + j,
                    b,
                    slot,
                    valid_slot,
                    state_len,
                    ring_pos,
                    ring_size,
                    p_len,
                    seq_len,
                    offs_c,
                    c_mask,
                    state_ptr,
                    stride_sb,
                    stride_st,
                    stride_sc,
                    pend_ptr,
                    stride_pb,
                    stride_pt,
                    stride_pc,
                    x_ptr,
                    stride_xb,
                    stride_xt,
                    stride_xc,
                    has_state=True,
                    has_ring_pos=True,
                    pow2_ring=pow2_ring,
                    has_pending=has_pending,
                    to_f32=False,
                    block_c=block_c,
                )
                dst_t = _ring_wrap(ring_pos + j, ring_size, pow2_ring=pow2_ring)
                tl.store(
                    state_ptr + slot * stride_sb + dst_t * stride_st + offs_c * stride_sc,
                    tok_raw,
                    mask=c_mask,
                )
        else:
            for s in range(state_len):
                src_idx = commit_steps + s
                tok_raw = _load_virtual_1d(
                    src_idx,
                    b,
                    slot,
                    valid_slot,
                    state_len,
                    ring_pos,
                    ring_size,
                    p_len,
                    seq_len,
                    offs_c,
                    c_mask,
                    state_ptr,
                    stride_sb,
                    stride_st,
                    stride_sc,
                    pend_ptr,
                    stride_pb,
                    stride_pt,
                    stride_pc,
                    x_ptr,
                    stride_xb,
                    stride_xt,
                    stride_xc,
                    has_state=True,
                    has_ring_pos=False,
                    pow2_ring=False,
                    has_pending=has_pending,
                    to_f32=False,
                    block_c=block_c,
                )
                tl.store(
                    state_ptr + slot * stride_sb + s * stride_st + offs_c * stride_sc,
                    tok_raw,
                    mask=c_mask,
                )


@triton.jit
def causal_conv1d_step_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    state_ptr,
    cpos_ptr,
    state_idx_ptr,
    pend_ptr,
    pend_len_ptr,
    y_ptr,
    seq_len,
    channels,
    kernel_size,
    dilation,
    state_len,
    ring_size,
    num_slots,
    pend_cap,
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
    stride_pb,
    stride_pt,
    stride_pc,
    stride_pl,
    stride_yb,
    stride_yt,
    stride_yc,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    has_state: tl.constexpr,
    has_ring_pos: tl.constexpr,
    pow2_ring: tl.constexpr,
    has_state_indices: tl.constexpr,
    has_pending: tl.constexpr,
    commit_x: tl.constexpr,
    block_c: tl.constexpr,
):
    """Single-CTA decode, MTP verify, and in-place state update (shift or ring) kernel."""
    b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_c = pid_c * block_c + tl.arange(0, block_c).to(tl.int64)
    c_mask = offs_c < channels

    if has_state:
        if has_state_indices:
            slot = tl.load(state_idx_ptr + b * stride_si).to(tl.int64)
            valid_slot = (slot >= 0) & (slot < num_slots)
        else:
            slot = b
            valid_slot = True
        ring_pos = (
            tl.load(cpos_ptr + b * stride_cp).to(tl.int64)
            if has_ring_pos
            else tl.full((), 0, dtype=tl.int64)
        )
    else:
        slot = tl.full((), 0, dtype=tl.int64)
        valid_slot = False
        ring_pos = tl.full((), 0, dtype=tl.int64)

    if has_pending:
        raw_p = tl.load(pend_len_ptr + b * stride_pl).to(tl.int64)
        p_len = tl.minimum(tl.maximum(raw_p, 0), pend_cap)
    else:
        p_len = tl.full((), 0, dtype=tl.int64)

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
            v_idx = p_len + t + tap * dilation
            tok = _load_virtual_1d(
                v_idx,
                b,
                slot,
                valid_slot,
                state_len,
                ring_pos,
                ring_size,
                p_len,
                seq_len,
                offs_c,
                c_mask,
                state_ptr,
                stride_sb,
                stride_st,
                stride_sc,
                pend_ptr,
                stride_pb,
                stride_pt,
                stride_pc,
                x_ptr,
                stride_xb,
                stride_xt,
                stride_xc,
                has_state=has_state,
                has_ring_pos=has_ring_pos,
                pow2_ring=pow2_ring,
                has_pending=has_pending,
                to_f32=True,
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

    # Commit state in ascending order (shift) or into free ring slots (ring mode).
    if has_state and (commit_x or has_pending):
        _commit_conv_state(
            b,
            slot,
            valid_slot,
            state_len,
            ring_pos,
            ring_size,
            p_len,
            seq_len,
            offs_c,
            c_mask,
            state_ptr,
            stride_sb,
            stride_st,
            stride_sc,
            pend_ptr,
            stride_pb,
            stride_pt,
            stride_pc,
            x_ptr,
            stride_xb,
            stride_xt,
            stride_xc,
            has_ring_pos=has_ring_pos,
            pow2_ring=pow2_ring,
            has_pending=has_pending,
            commit_x=commit_x,
            block_c=block_c,
        )


@triton.jit
def causal_conv1d_prefill_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    state_ptr,
    cpos_ptr,
    state_idx_ptr,
    pend_ptr,
    pend_len_ptr,
    y_ptr,
    seq_len,
    channels,
    kernel_size,
    dilation,
    state_len,
    ring_size,
    num_slots,
    pend_cap,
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
    stride_pb,
    stride_pt,
    stride_pc,
    stride_pl,
    stride_yb,
    stride_yt,
    stride_yc,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    has_state: tl.constexpr,
    has_ring_pos: tl.constexpr,
    pow2_ring: tl.constexpr,
    has_state_indices: tl.constexpr,
    has_pending: tl.constexpr,
    block_t: tl.constexpr,
    block_c: tl.constexpr,
):
    """Multi-CTA time-parallel causal depthwise conv1d prefill kernel (read-only state)."""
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

    if has_state:
        if has_state_indices:
            slot = tl.load(state_idx_ptr + b * stride_si).to(tl.int64)
            valid_slot = (slot >= 0) & (slot < num_slots)
        else:
            slot = b
            valid_slot = True
        ring_pos = (
            tl.load(cpos_ptr + b * stride_cp).to(tl.int64)
            if has_ring_pos
            else tl.full((), 0, dtype=tl.int64)
        )
    else:
        slot = tl.full((), 0, dtype=tl.int64)
        valid_slot = False
        ring_pos = tl.full((), 0, dtype=tl.int64)

    if has_pending:
        raw_p = tl.load(pend_len_ptr + b * stride_pl).to(tl.int64)
        p_len = tl.minimum(tl.maximum(raw_p, 0), pend_cap)
    else:
        p_len = tl.full((), 0, dtype=tl.int64)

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
            p_len,
            seq_len,
            offs_c,
            mask_2d,
            state_ptr,
            stride_sb,
            stride_st,
            stride_sc,
            pend_ptr,
            stride_pb,
            stride_pt,
            stride_pc,
            x_ptr,
            stride_xb,
            stride_xt,
            stride_xc,
            has_state=has_state,
            has_ring_pos=has_ring_pos,
            pow2_ring=pow2_ring,
            has_pending=has_pending,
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
    pend_ptr,
    pend_len_ptr,
    seq_len,
    channels,
    state_len,
    ring_size,
    num_slots,
    pend_cap,
    stride_xb,
    stride_xt,
    stride_xc,
    stride_sb,
    stride_st,
    stride_sc,
    stride_cp,
    stride_si,
    stride_pb,
    stride_pt,
    stride_pc,
    stride_pl,
    has_ring_pos: tl.constexpr,
    pow2_ring: tl.constexpr,
    has_state_indices: tl.constexpr,
    has_pending: tl.constexpr,
    commit_x: tl.constexpr,
    block_c: tl.constexpr,
):
    """Race-free follow-up state update kernel launched after multi-CTA prefill."""
    b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_c = pid_c * block_c + tl.arange(0, block_c).to(tl.int64)
    c_mask = offs_c < channels

    if has_state_indices:
        slot = tl.load(state_idx_ptr + b * stride_si).to(tl.int64)
        valid_slot = (slot >= 0) & (slot < num_slots)
    else:
        slot = b
        valid_slot = True
    ring_pos = (
        tl.load(cpos_ptr + b * stride_cp).to(tl.int64)
        if has_ring_pos
        else tl.full((), 0, dtype=tl.int64)
    )

    if has_pending:
        raw_p = tl.load(pend_len_ptr + b * stride_pl).to(tl.int64)
        p_len = tl.minimum(tl.maximum(raw_p, 0), pend_cap)
    else:
        p_len = tl.full((), 0, dtype=tl.int64)

    _commit_conv_state(
        b,
        slot,
        valid_slot,
        state_len,
        ring_pos,
        ring_size,
        p_len,
        seq_len,
        offs_c,
        c_mask,
        state_ptr,
        stride_sb,
        stride_st,
        stride_sc,
        pend_ptr,
        stride_pb,
        stride_pt,
        stride_pc,
        x_ptr,
        stride_xb,
        stride_xt,
        stride_xc,
        has_ring_pos=has_ring_pos,
        pow2_ring=pow2_ring,
        has_pending=has_pending,
        commit_x=commit_x,
        block_c=block_c,
    )


def causal_conv1d_triton(
    x: torch.Tensor,
    weight_2d: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    dilation: int,
    activation: ConvActivation,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None = None,
    state_indices: torch.Tensor | None,
    pending_x: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
) -> torch.Tensor:
    """Launch pure-Triton causal depthwise conv1d kernels on ``x.device``."""
    batch, seq_len, channels = x.shape
    kernel_size = weight_2d.shape[1]
    state_len = (kernel_size - 1) * dilation
    output = torch.empty((batch, seq_len, channels), dtype=x.dtype, device=x.device)

    if batch == 0 or channels == 0:
        return output
    has_state = conv_state is not None and state_len > 0 and conv_state.shape[0] > 0
    has_pending = pending_x is not None and pending_x.shape[1] > 0
    if seq_len == 0 and not (has_state and has_pending):
        return output

    has_bias = bias is not None
    apply_silu = activation == "silu"
    has_ring_pos = has_state and conv_state_pos is not None
    has_state_indices = has_state and state_indices is not None

    stride_xb, stride_xt, stride_xc = x.stride()
    stride_wc, stride_wk = weight_2d.stride()
    stride_bias = bias.stride(0) if bias is not None else 0
    if has_state:
        assert conv_state is not None
        stride_sb, stride_st, stride_sc = conv_state.stride()
        num_slots = conv_state.shape[0]
        ring_size = conv_state.shape[1] if has_ring_pos else 0
    else:
        stride_sb = stride_st = stride_sc = num_slots = ring_size = 0
    pow2_ring = ring_size > 0 and (ring_size & (ring_size - 1)) == 0
    stride_cp = conv_state_pos.stride(0) if has_ring_pos and conv_state_pos is not None else 0
    stride_si = state_indices.stride(0) if has_state_indices and state_indices is not None else 0
    if has_pending:
        assert pending_x is not None
        assert pending_len is not None
        stride_pb, stride_pt, stride_pc = pending_x.stride()
        stride_pl, pend_cap = pending_len.stride(0), pending_x.shape[1]
    else:
        stride_pb = stride_pt = stride_pc = stride_pl = pend_cap = 0
    stride_yb, stride_yt, stride_yc = output.stride()

    state_arg = conv_state if has_state else None
    cpos_arg = conv_state_pos if has_ring_pos else None
    state_idx_arg = state_indices if has_state_indices else None
    pend_arg, pend_len_arg = (pending_x, pending_len) if has_pending else (None, None)

    block_c = 64 if channels <= 256 else 128

    with device_context(x.device):
        if seq_len <= _STEP_MAX_SEQ_LEN:
            num_warps = 2 if block_c == 64 else 4
            grid = (batch, triton.cdiv(channels, block_c))
            causal_conv1d_step_kernel[grid](
                x,
                weight_2d,
                bias,
                state_arg,
                cpos_arg,
                state_idx_arg,
                pend_arg,
                pend_len_arg,
                output,
                seq_len,
                channels,
                kernel_size,
                dilation,
                state_len,
                ring_size,
                num_slots,
                pend_cap,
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
                stride_pb,
                stride_pt,
                stride_pc,
                stride_pl,
                stride_yb,
                stride_yt,
                stride_yc,
                has_bias=has_bias,
                apply_silu=apply_silu,
                has_state=has_state,
                has_ring_pos=has_ring_pos,
                pow2_ring=pow2_ring,
                has_state_indices=has_state_indices,
                has_pending=has_pending,
                commit_x=commit,
                block_c=block_c,
                num_warps=num_warps,
            )
            return output

        grid_prefill = (
            triton.cdiv(channels, block_c) * batch,
            triton.cdiv(seq_len, _PREFILL_BLOCK_T),
        )
        causal_conv1d_prefill_kernel[grid_prefill](
            x,
            weight_2d,
            bias,
            state_arg,
            cpos_arg,
            state_idx_arg,
            pend_arg,
            pend_len_arg,
            output,
            seq_len,
            channels,
            kernel_size,
            dilation,
            state_len,
            ring_size,
            num_slots,
            pend_cap,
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
            stride_pb,
            stride_pt,
            stride_pc,
            stride_pl,
            stride_yb,
            stride_yt,
            stride_yc,
            has_bias=has_bias,
            apply_silu=apply_silu,
            has_state=has_state,
            has_ring_pos=has_ring_pos,
            pow2_ring=pow2_ring,
            has_state_indices=has_state_indices,
            has_pending=has_pending,
            block_t=_PREFILL_BLOCK_T,
            block_c=block_c,
            num_warps=4,
        )
        if has_state and (commit or has_pending):
            num_warps_commit = 2 if block_c == 64 else 4
            grid_commit = (batch, triton.cdiv(channels, block_c))
            causal_conv1d_commit_state_kernel[grid_commit](
                x,
                state_arg,
                cpos_arg,
                state_idx_arg,
                pend_arg,
                pend_len_arg,
                seq_len,
                channels,
                state_len,
                ring_size,
                num_slots,
                pend_cap,
                stride_xb,
                stride_xt,
                stride_xc,
                stride_sb,
                stride_st,
                stride_sc,
                stride_cp,
                stride_si,
                stride_pb,
                stride_pt,
                stride_pc,
                stride_pl,
                has_ring_pos=has_ring_pos,
                pow2_ring=pow2_ring,
                has_state_indices=has_state_indices,
                has_pending=has_pending,
                commit_x=commit,
                block_c=block_c,
                num_warps=num_warps_commit,
            )

    return output


__all__ = [
    "_ring_wrap",
    "causal_conv1d_commit_state_kernel",
    "causal_conv1d_prefill_kernel",
    "causal_conv1d_step_kernel",
    "causal_conv1d_triton",
]
