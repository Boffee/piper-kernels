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

type ConvActivation = Literal["none", "silu"]
type NormGateType = Literal["silu", "sigmoid"]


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


def _read_conv_state_rows(
    x: torch.Tensor,
    conv_state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    *,
    state_len: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
    batch, _, channels = x.shape
    device = x.device
    if conv_state is None or state_len == 0:
        return x.new_zeros((batch, state_len, channels)), None, None, 0
    if state_indices is None:
        return conv_state.clone(), None, None, conv_state.shape[0]
    num_slots = conv_state.shape[0]
    idx_i64 = state_indices.to(torch.int64)
    if num_slots == 0:
        valid_slot = torch.zeros((batch,), dtype=torch.bool, device=device)
        return x.new_zeros((batch, state_len, channels)), valid_slot, None, 0
    valid_slot = (idx_i64 >= 0) & (idx_i64 < num_slots)
    safe_slots = idx_i64.clamp(0, num_slots - 1)
    gathered = conv_state.index_select(0, safe_slots)
    old_state = torch.where(valid_slot[:, None, None], gathered, 0)
    return old_state, valid_slot, safe_slots, num_slots


def _write_conv_state_rows(
    conv_state: torch.Tensor,
    new_state: torch.Tensor,
    state_indices: torch.Tensor | None,
    *,
    valid_slot: torch.Tensor | None,
    safe_slots: torch.Tensor | None,
    num_slots: int,
) -> None:
    if state_indices is None:
        conv_state.copy_(new_state)
        return
    if num_slots == 0:
        return
    assert valid_slot is not None
    assert safe_slots is not None
    state_len = conv_state.shape[1]
    channels = conv_state.shape[2]
    # Route invalid slots into an appended dummy slot so they never collide with slot 0.
    dummy = conv_state.new_zeros((1, state_len, channels))
    padded = torch.cat((conv_state, dummy), dim=0)
    dst_slots = torch.where(valid_slot, safe_slots, num_slots)
    padded.index_copy_(0, dst_slots, new_state)
    conv_state.copy_(padded[:num_slots])


def causal_conv1d_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    dilation: int = 1,
    activation: ConvActivation = "none",
    conv_state: torch.Tensor | None = None,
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
    old_state, valid_slot, safe_slots, num_slots = _read_conv_state_rows(
        x, conv_state, state_indices, state_len=state_len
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
            s_offs = torch.arange(state_len, device=device, dtype=torch.int64)
            state_pos = commit_steps.unsqueeze(1) + s_offs.unsqueeze(0)
            new_state = _gather_virtual_tokens(
                state_pos, old_state, pending_x, x, state_len=state_len, p_len=p_len
            ).to(conv_state.dtype)
            _write_conv_state_rows(
                conv_state,
                new_state,
                state_indices,
                valid_slot=valid_slot,
                safe_slots=safe_slots,
                num_slots=num_slots,
            )

    return output


def rms_norm_reference(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    gate_type: NormGateType = "silu",
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> torch.Tensor:
    """Portable FP32-accumulated reference for plain and gated RMSNorm."""
    with _autocast_disabled(x.device):
        if x.numel() == 0:
            out = x.to(torch.float32) * 0.0
            if weight is not None:
                out = out + weight.to(torch.float32) * 0.0
            if gate is not None:
                out = out + gate.to(torch.float32) * 0.0
            return out.to(x.dtype)

        x_f32 = x.to(torch.float32)
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = x_f32 * inv_rms
        if weight is not None:
            scale = weight.to(torch.float32)
            # Avoid branching on SymFloat under torch.compile(dynamic=True).
            if torch.compiler.is_compiling() or weight_offset != 0.0:
                scale = scale + weight_offset
            out = out * scale
        if gate is not None:
            gate_f32 = gate.to(torch.float32)
            gate_act = F.silu(gate_f32) if gate_type == "silu" else torch.sigmoid(gate_f32)
            out = out * gate_act
        return out.to(x.dtype)


__all__ = [
    "ConvActivation",
    "NormGateType",
    "causal_conv1d_reference",
    "rms_norm_reference",
]
