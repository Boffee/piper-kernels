"""Triton-free portable PyTorch references for recurrent and sequence operators.

Every reference accumulates in FP32 under disabled autocast and avoids host
readbacks so CPU execution, numerical verification, and compiler tracing share
one exact mathematical contract.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Literal

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._rms_norm.reference import (
    NormGateType,
    ResidualScaleMode,
    rms_norm_reference,
)

type ConvActivation = Literal["none", "silu"]


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _gather_virtual_tokens(
    pos: torch.Tensor,
    old_state: torch.Tensor,
    pending_x: torch.Tensor | None,
    x: torch.Tensor,
    *,
    state_len: int,
    p_len: torch.Tensor,
) -> torch.Tensor:
    """Gather per-batch indices ``pos [B, L]`` from ``[old_state, pending[:p_len], x]``."""
    batch, out_len = pos.shape
    channels = x.shape[2]
    seq_len = x.shape[1]
    p_max = 0 if pending_x is None else pending_x.shape[1]

    result = x.new_zeros((batch, out_len, channels))
    if state_len > 0:
        is_state = pos < state_len
        s_idx = pos.clamp(0, state_len - 1).unsqueeze(-1).expand(batch, out_len, channels)
        state_vals = torch.gather(old_state, 1, s_idx)
        result = torch.where(is_state.unsqueeze(-1), state_vals, result)

    p_end = state_len + p_len.unsqueeze(1)
    if pending_x is not None and p_max > 0:
        is_pend = (pos >= state_len) & (pos < p_end)
        p_idx = (pos - state_len).clamp(0, p_max - 1).unsqueeze(-1).expand(batch, out_len, channels)
        pend_vals = torch.gather(pending_x, 1, p_idx)
        result = torch.where(is_pend.unsqueeze(-1), pend_vals, result)

    if seq_len > 0:
        x_rel = pos - p_end
        is_x = (x_rel >= 0) & (x_rel < seq_len)
        x_idx = x_rel.clamp(0, seq_len - 1).unsqueeze(-1).expand(batch, out_len, channels)
        x_vals = torch.gather(x, 1, x_idx)
        result = torch.where(is_x.unsqueeze(-1), x_vals, result)

    return result


def _read_state_rows(
    batch: int,
    tail_shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
    """Gather initial per-batch state rows without host readbacks."""
    if state is None or any(dim == 0 for dim in tail_shape):
        return torch.zeros((batch, *tail_shape), dtype=dtype, device=device), None, None, 0
    if state_indices is None:
        return state.to(dtype).clone(), None, None, state.shape[0]
    num_slots = state.shape[0]
    idx_i64 = state_indices.to(torch.int64)
    if num_slots == 0:
        valid_slot = torch.zeros((batch,), dtype=torch.bool, device=device)
        return torch.zeros((batch, *tail_shape), dtype=dtype, device=device), valid_slot, None, 0
    valid_slot = (idx_i64 >= 0) & (idx_i64 < num_slots)
    safe_slots = idx_i64.clamp(0, num_slots - 1)
    gathered = state.index_select(0, safe_slots).to(dtype)
    mask_shape = (batch, *((1,) * len(tail_shape)))
    old_state = torch.where(valid_slot.view(mask_shape), gathered, 0)
    return old_state, valid_slot, safe_slots, num_slots


def _write_state_rows(
    state: torch.Tensor,
    new_state: torch.Tensor,
    state_indices: torch.Tensor | None,
    *,
    valid_slot: torch.Tensor | None,
    safe_slots: torch.Tensor | None,
    num_slots: int,
) -> None:
    """Write updated per-batch state rows back into ``state`` without host readbacks."""
    cast_state = new_state.to(state.dtype)
    if state_indices is None:
        state.copy_(cast_state)
        return
    if num_slots == 0:
        return
    assert valid_slot is not None
    assert safe_slots is not None
    # Route invalid slots into an appended dummy slot so they never collide with slot 0.
    dummy = state.new_zeros((1, *state.shape[1:]))
    padded = torch.cat((state, dummy), dim=0)
    dst_slots = torch.where(valid_slot, safe_slots, num_slots)
    padded.index_copy_(0, dst_slots, cast_state)
    state.copy_(padded[:num_slots])


def _read_conv_state(
    batch: int,
    state_len: int,
    channels: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    int,
    torch.Tensor | None,
]:
    """Read initial shift-buffer or ring-buffer conv history without host readbacks."""
    if conv_state is not None and conv_state_pos is not None:
        ring_size = conv_state.shape[1]
        old_ring, valid_slot, safe_slots, num_slots = _read_state_rows(
            batch,
            (ring_size, channels),
            dtype=dtype,
            device=device,
            state=conv_state,
            state_indices=state_indices,
        )
        pos_i64 = conv_state_pos.to(torch.int64)
        if state_len > 0:
            s_offs = torch.arange(state_len, device=device, dtype=torch.int64)
            read_idx = torch.remainder(
                pos_i64.unsqueeze(1) - state_len + s_offs.unsqueeze(0), ring_size
            )
            old_state = torch.gather(
                old_ring, 1, read_idx.unsqueeze(-1).expand(batch, state_len, channels)
            )
        else:
            old_state = torch.zeros((batch, 0, channels), dtype=dtype, device=device)
        return old_state, valid_slot, safe_slots, old_ring, num_slots, pos_i64
    old_state, valid_slot, safe_slots, num_slots = _read_state_rows(
        batch,
        (state_len, channels),
        dtype=dtype,
        device=device,
        state=conv_state,
        state_indices=state_indices,
    )
    return old_state, valid_slot, safe_slots, None, num_slots, None


def _write_conv_ring_state(
    conv_state: torch.Tensor,
    old_ring: torch.Tensor,
    old_state: torch.Tensor,
    pending_x: torch.Tensor | None,
    x: torch.Tensor,
    *,
    pos_i64: torch.Tensor,
    state_len: int,
    p_len: torch.Tensor,
    commit_steps: torch.Tensor,
    slot_meta: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int],
) -> None:
    """Commit only the last ``min(commit_steps, state_len)`` new tokens into ring ``conv_state``."""
    state_indices, valid_slot, safe_slots, num_slots = slot_meta
    batch, channels = x.shape[0], x.shape[2]
    ring_size = conv_state.shape[1]
    new_ring = old_ring.clone()
    k_write = commit_steps.clamp(max=state_len)
    start_j = commit_steps - k_write
    for step in range(state_len):
        active = step < k_write
        j = start_j + step
        tok = _gather_virtual_tokens(
            (state_len + j).unsqueeze(1),
            old_state,
            pending_x,
            x,
            state_len=state_len,
            p_len=p_len,
        )
        dst_idx = (
            torch.remainder(pos_i64 + j, ring_size).view(batch, 1, 1).expand(batch, 1, channels)
        )
        prev_tok = torch.gather(new_ring, 1, dst_idx)
        merged = torch.where(active.view(batch, 1, 1), tok, prev_tok)
        new_ring = new_ring.scatter(1, dst_idx, merged)
    _write_state_rows(
        conv_state,
        new_ring,
        state_indices,
        valid_slot=valid_slot,
        safe_slots=safe_slots,
        num_slots=num_slots,
    )


def causal_conv1d_reference(  # noqa: PLR0913 - mirrors public causal_conv1d API
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    dilation: int = 1,
    activation: ConvActivation = "none",
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    pending_x: torch.Tensor | None = None,
    pending_len: torch.Tensor | None = None,
    commit: bool = True,
) -> torch.Tensor:
    """Portable FP32-accumulated reference for parameterized causal depthwise conv1d."""
    batch, seq_len, channels = x.shape
    weight_2d = weight.squeeze(1) if weight.ndim == 3 else weight
    kernel_size = weight_2d.shape[1]
    state_len = (kernel_size - 1) * dilation

    if batch == 0 or channels == 0:
        return torch.empty_like(x)

    device = x.device
    old_state, valid_slot, safe_slots, old_ring, num_slots, pos_i64 = _read_conv_state(
        batch,
        state_len,
        channels,
        dtype=x.dtype,
        device=device,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
    )
    if pending_x is None:
        p_len = torch.zeros((batch,), dtype=torch.int64, device=device)
    else:
        assert pending_len is not None
        p_len = pending_len.to(torch.int64).clamp(0, pending_x.shape[1])

    with _autocast_disabled(device):
        if seq_len == 0:
            output = torch.empty((batch, 0, channels), dtype=x.dtype, device=device)
        else:
            weight_f32 = weight_2d.to(torch.float32)
            t_offs = torch.arange(seq_len, device=device, dtype=torch.int64)
            acc = torch.zeros((batch, seq_len, channels), dtype=torch.float32, device=device)
            for tap in range(kernel_size):
                pos = p_len.unsqueeze(1) + t_offs.unsqueeze(0) + tap * dilation
                tokens = _gather_virtual_tokens(
                    pos, old_state, pending_x, x, state_len=state_len, p_len=p_len
                )
                acc = acc + tokens.to(torch.float32) * weight_f32[:, tap].view(1, 1, channels)
            if bias is not None:
                acc = acc + bias.to(torch.float32).view(1, 1, channels)
            if activation == "silu":
                acc = F.silu(acc)
            output = acc.to(x.dtype)

        if conv_state is not None and state_len > 0 and (commit or pending_x is not None):
            commit_steps = p_len + (seq_len if commit else 0)
            if old_ring is not None and pos_i64 is not None:
                _write_conv_ring_state(
                    conv_state,
                    old_ring,
                    old_state,
                    pending_x,
                    x,
                    pos_i64=pos_i64,
                    state_len=state_len,
                    p_len=p_len,
                    commit_steps=commit_steps,
                    slot_meta=(state_indices, valid_slot, safe_slots, num_slots),
                )
            else:
                s_offs = torch.arange(state_len, device=device, dtype=torch.int64)
                state_pos = commit_steps.unsqueeze(1) + s_offs.unsqueeze(0)
                new_state = _gather_virtual_tokens(
                    state_pos, old_state, pending_x, x, state_len=state_len, p_len=p_len
                )
                _write_state_rows(
                    conv_state,
                    new_state,
                    state_indices,
                    valid_slot=valid_slot,
                    safe_slots=safe_slots,
                    num_slots=num_slots,
                )

    return output


def _l2_normalize_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _gdn_step_f32(
    s: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    g_t: torch.Tensor | None,
    beta_t: torch.Tensor,
) -> torch.Tensor:
    if g_t is not None:
        s = s * torch.exp(g_t).unsqueeze(-1).unsqueeze(-1)
    kv_mem = (s * k_t.unsqueeze(-1)).sum(dim=-2)
    delta = (v_t - kv_mem) * beta_t.unsqueeze(-1)
    return s + k_t.unsqueeze(-1) * delta.unsqueeze(-2)


def _replay_gdn_pending(
    s: torch.Tensor,
    pending_key: torch.Tensor,
    pending_value: torch.Tensor,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor,
    pending_len: torch.Tensor,
    *,
    gqa_ratio: int,
    use_qk_l2norm: bool,
    l2norm_eps: float,
) -> torch.Tensor:
    batch = pending_key.shape[0]
    p_cap = pending_key.shape[1]
    p_len = pending_len.to(torch.int64).clamp(0, p_cap)
    pk = pending_key.to(torch.float32)
    if use_qk_l2norm:
        pk = _l2_normalize_f32(pk, l2norm_eps)
    if gqa_ratio > 1:
        pk = pk.repeat_interleave(gqa_ratio, dim=2)
    pv = pending_value.to(torch.float32)
    pg = pending_g.to(torch.float32) if pending_g is not None else None
    pb = pending_beta.to(torch.float32)
    for p_idx in range(p_cap):
        active = (p_idx < p_len).view(batch, 1, 1, 1)
        s_next = _gdn_step_f32(
            s,
            pk[:, p_idx],
            pv[:, p_idx],
            pg[:, p_idx] if pg is not None else None,
            pb[:, p_idx],
        )
        s = torch.where(active, s_next, s)
    return s


def _resolve_gdn_gates_f32(
    g: torch.Tensor | None,
    beta: torch.Tensor,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    if a_log is not None:
        assert g is not None
        return softplus_decay_gates_reference(g, beta, a_log, dt_bias)
    return (g.to(torch.float32) if g is not None else None), beta.to(torch.float32)


def _apply_gdn_conv_reference(
    qkv_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    *,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    conv_dilation: int,
    conv_activation: ConvActivation,
    commit: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query, key, value = qkv_tensors
    batch, seq_len, h_k, d_k = query.shape
    h_v, d_v = value.shape[2], value.shape[3]
    qk_dim = h_k * d_k
    qkv = torch.cat(
        (
            query.reshape(batch, seq_len, qk_dim),
            key.reshape(batch, seq_len, qk_dim),
            value.reshape(batch, seq_len, h_v * d_v),
        ),
        dim=-1,
    )
    qkv_conv = causal_conv1d_reference(
        qkv,
        conv_weight,
        conv_bias,
        dilation=conv_dilation,
        activation=conv_activation,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
        commit=commit,
    )
    return (
        qkv_conv[:, :, :qk_dim].view(batch, seq_len, h_k, d_k),
        qkv_conv[:, :, qk_dim : 2 * qk_dim].view(batch, seq_len, h_k, d_k),
        qkv_conv[:, :, 2 * qk_dim :].view(batch, seq_len, h_v, d_v),
    )


def gated_delta_net_reference(  # noqa: PLR0913 - schema matches public gated_delta_net API
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float = 1e-6,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
    norm_gate: torch.Tensor | None = None,
    norm_gate_type: NormGateType = "silu",
    state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    pending_key: torch.Tensor | None = None,
    pending_value: torch.Tensor | None = None,
    pending_g: torch.Tensor | None = None,
    pending_beta: torch.Tensor | None = None,
    pending_len: torch.Tensor | None = None,
    commit: bool = True,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: ConvActivation = "silu",
) -> torch.Tensor:
    """Step-by-step FP32-accumulated reference for Gated DeltaNet (independent of WY algebra)."""
    batch, seq_len, h_k, d_k = query.shape
    h_v = value.shape[2]
    d_v = value.shape[3]
    device = query.device
    resolved_scale = (d_k**-0.5) if scale is None else scale
    has_rms_norm = any(
        arg is not None for arg in (norm_weight, norm_eps, norm_weight_offset, norm_gate)
    )
    resolved_norm_eps = 1e-6 if norm_eps is None else norm_eps
    resolved_norm_offset = 0.0 if norm_weight_offset is None else norm_weight_offset

    if batch == 0:
        return torch.empty((0, seq_len, h_v, d_v), dtype=query.dtype, device=device)

    if conv_weight is not None and seq_len > 0:
        query, key, value = _apply_gdn_conv_reference(
            (query, key, value),
            conv_weight,
            conv_bias,
            conv_state=conv_state,
            conv_state_pos=conv_state_pos,
            state_indices=state_indices,
            conv_dilation=conv_dilation,
            conv_activation=conv_activation,
            commit=commit,
        )

    gqa_ratio = h_v // h_k
    with _autocast_disabled(device):
        s, valid_slot, safe_slots, num_slots = _read_state_rows(
            batch,
            (h_v, d_k, d_v),
            dtype=torch.float32,
            device=device,
            state=state,
            state_indices=state_indices,
        )

        if pending_key is not None:
            assert pending_value is not None
            assert pending_beta is not None
            assert pending_len is not None
            eff_pending_g, eff_pending_beta = _resolve_gdn_gates_f32(
                pending_g, pending_beta, a_log, dt_bias
            )
            s = _replay_gdn_pending(
                s,
                pending_key,
                pending_value,
                eff_pending_g,
                eff_pending_beta,
                pending_len,
                gqa_ratio=gqa_ratio,
                use_qk_l2norm=use_qk_l2norm,
                l2norm_eps=l2norm_eps,
            )
            if state is not None and not commit and pending_key.shape[1] > 0:
                _write_state_rows(
                    state,
                    s,
                    state_indices,
                    valid_slot=valid_slot,
                    safe_slots=safe_slots,
                    num_slots=num_slots,
                )

        if seq_len == 0:
            output = torch.empty((batch, 0, h_v, d_v), dtype=query.dtype, device=device)
        else:
            q_f32 = query.to(torch.float32)
            k_f32 = key.to(torch.float32)
            if use_qk_l2norm:
                q_f32 = _l2_normalize_f32(q_f32, l2norm_eps)
                k_f32 = _l2_normalize_f32(k_f32, l2norm_eps)
            q_f32 = q_f32 * resolved_scale
            if gqa_ratio > 1:
                q_f32 = q_f32.repeat_interleave(gqa_ratio, dim=2)
                k_f32 = k_f32.repeat_interleave(gqa_ratio, dim=2)
            v_f32 = value.to(torch.float32)
            g_f32, b_f32 = _resolve_gdn_gates_f32(g, beta, a_log, dt_bias)

            outputs: list[torch.Tensor] = []
            for t in range(seq_len):
                s = _gdn_step_f32(
                    s,
                    k_f32[:, t],
                    v_f32[:, t],
                    g_f32[:, t] if g_f32 is not None else None,
                    b_f32[:, t],
                )
                o_t = (s * q_f32[:, t].unsqueeze(-1)).sum(dim=-2)
                outputs.append(o_t if has_rms_norm else o_t.to(query.dtype))
            output = torch.stack(outputs, dim=1)
            if has_rms_norm:
                output = rms_norm_reference(
                    output,
                    norm_weight,
                    gate=norm_gate,
                    gate_type=norm_gate_type,
                    eps=resolved_norm_eps,
                    weight_offset=resolved_norm_offset,
                ).to(query.dtype)

        if (
            state is not None
            and commit
            and (seq_len > 0 or (pending_key is not None and pending_key.shape[1] > 0))
        ):
            _write_state_rows(
                state,
                s,
                state_indices,
                valid_slot=valid_slot,
                safe_slots=safe_slots,
                num_slots=num_slots,
            )

    return output


def softplus_decay_gates_reference(
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Portable differentiable FP32 reference for GDN/Mamba decay and update gates."""
    with _autocast_disabled(a.device):
        if a.numel() == 0:
            g_out = a.to(torch.float32) * 0.0 + a_log.to(torch.float32) * 0.0
            if dt_bias is not None:
                g_out = g_out + dt_bias.to(torch.float32) * 0.0
            beta_out = b.to(torch.float32) * 0.0
            return g_out, beta_out

        x = a.to(torch.float32)
        if dt_bias is not None:
            x = x + dt_bias.to(torch.float32)
        softplus_x = F.softplus(x, beta=1.0, threshold=20.0)
        g = -torch.exp(a_log.to(torch.float32)) * softplus_x
        beta = torch.sigmoid(b.to(torch.float32))
        return g, beta


__all__ = [
    "ConvActivation",
    "NormGateType",
    "ResidualScaleMode",
    "causal_conv1d_reference",
    "gated_delta_net_reference",
    "rms_norm_reference",
    "softplus_decay_gates_reference",
]
