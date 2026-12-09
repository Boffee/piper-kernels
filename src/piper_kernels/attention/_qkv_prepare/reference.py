"""Triton-free portable PyTorch reference for ``prepare_attention_qkv``.

Accumulates RMSNorm and split-half RoPE in FP32 with autocast disabled. Serves as
the canonical mathematical oracle for parity tests across NVIDIA and AMD GPUs.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Literal, overload

import torch


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _apply_norm_rope_fp32(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None,
    eps: float,
    weight_offset: float,
) -> torch.Tensor:
    out = x.to(torch.float32)
    if norm_weight is not None:
        inv_rms = torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (out * inv_rms) * (norm_weight.to(torch.float32) + weight_offset)

    rope_dim = cos.shape[-1]
    half = rope_dim // 2
    x_lo = out[..., :half]
    x_hi = out[..., half:rope_dim]
    rot_lo = x_lo * cos[..., :half] - x_hi * sin[..., :half]
    rot_hi = x_hi * cos[..., half:] + x_lo * sin[..., half:]
    rotated = torch.cat((rot_lo, rot_hi), dim=-1)
    if rope_dim == out.shape[-1]:
        return rotated
    return torch.cat((rotated, out[..., rope_dim:]), dim=-1)


def _expand_batch_seq(tensor: torch.Tensor, batch: int, seq_len: int) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0).expand(batch, seq_len)
    if tensor.shape[0] == 1 and batch != 1:
        return tensor.expand(batch, seq_len)
    return tensor


def _resolve_cos_sin_fp32(
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    positions: torch.Tensor | None,
    batch: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rope_dim = cos.shape[-1]
    if positions is None:
        c = cos.to(torch.float32)
        s = sin.to(torch.float32)
        if c.ndim == 2:
            c = c.unsqueeze(0).expand(batch, seq_len, rope_dim)
            s = s.unsqueeze(0).expand(batch, seq_len, rope_dim)
        elif c.shape[0] == 1 and batch != 1:
            c = c.expand(batch, seq_len, rope_dim)
            s = s.expand(batch, seq_len, rope_dim)
        return c.unsqueeze(2), s.unsqueeze(2)

    pos = _expand_batch_seq(positions.to(torch.int64), batch, seq_len)
    max_pos = cos.shape[0]
    if max_pos == 0:
        ones = torch.ones((batch, seq_len, 1, rope_dim), dtype=torch.float32, device=cos.device)
        zeros = torch.zeros((batch, seq_len, 1, rope_dim), dtype=torch.float32, device=sin.device)
        return ones, zeros

    valid = ((pos >= 0) & (pos < max_pos)).unsqueeze(-1)
    safe_pos = pos.clamp(0, max_pos - 1)
    c = torch.where(valid, cos.to(torch.float32)[safe_pos], 1.0)
    s = torch.where(valid, sin.to(torch.float32)[safe_pos], 0.0)
    return c.unsqueeze(2), s.unsqueeze(2)


def _scatter_cache_reference(
    k_rot: torch.Tensor,
    value: torch.Tensor | None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor | None,
    slot_indices: torch.Tensor,
    *,
    paged: bool,
) -> None:
    batch, seq_len = k_rot.shape[0], k_rot.shape[1]
    slots = _expand_batch_seq(slot_indices.to(torch.int64), batch, seq_len)
    if paged:
        num_pages, page_tokens = k_cache.shape[0], k_cache.shape[1]
        total_slots = num_pages * page_tokens
        if total_slots == 0:
            return
        valid = (slots >= 0) & (slots < total_slots)
        valid_slots = slots[valid]
        idx0, idx1 = valid_slots // page_tokens, valid_slots % page_tokens
    else:
        cache_cap = k_cache.shape[1]
        if cache_cap == 0:
            return
        valid = (slots >= 0) & (slots < cache_cap)
        b_idx = torch.arange(batch, device=k_cache.device, dtype=torch.int64)[:, None].expand(
            batch, seq_len
        )
        idx0, idx1 = b_idx[valid], slots[valid]

    k_cache[idx0, idx1] = k_rot[valid]
    if v_cache is not None and value is not None:
        v_cache[idx0, idx1] = value[valid]


@overload
def prepare_attention_qkv_reference(
    query: torch.Tensor,
    key: torch.Tensor | None = None,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    value: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def prepare_attention_qkv_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    value: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def prepare_attention_qkv_reference(
    query: None,
    key: torch.Tensor,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    value: torch.Tensor | None = None,
    q_norm_weight: None = None,
    k_norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: Literal[False] = False,
) -> None: ...


@overload
def prepare_attention_qkv_reference(
    *,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    value: torch.Tensor | None = None,
    q_norm_weight: None = None,
    k_norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: Literal[False] = False,
) -> None: ...


@overload
def prepare_attention_qkv_reference(
    query: None,
    key: torch.Tensor,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    value: torch.Tensor | None = None,
    q_norm_weight: None = None,
    k_norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: Literal[True],
) -> torch.Tensor: ...


@overload
def prepare_attention_qkv_reference(
    *,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    value: torch.Tensor | None = None,
    q_norm_weight: None = None,
    k_norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: Literal[True],
) -> torch.Tensor: ...


def _empty_reference_outputs(
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    *,
    batch: int,
    seq_len: int,
    head_dim: int,
    device: torch.device,
    return_k: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    k_empty = (
        torch.empty((batch, seq_len, key.shape[2], head_dim), dtype=key.dtype, device=device)
        if return_k and key is not None
        else None
    )
    if query is None:
        return k_empty
    q_empty = torch.empty(
        (batch, seq_len, query.shape[2], head_dim), dtype=query.dtype, device=device
    )
    return (q_empty, k_empty) if k_empty is not None else q_empty


def prepare_attention_qkv_reference(  # noqa: PLR0913
    query: torch.Tensor | None = None,
    key: torch.Tensor | None = None,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    value: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Portable FP32-accumulated reference for ``prepare_attention_qkv``."""
    primary = query if query is not None else key
    if primary is None:
        raise ValueError("prepare_attention_qkv_reference requires at least one of query or key")
    batch, seq_len, _, head_dim = primary.shape
    device = primary.device
    with _autocast_disabled(device):
        if batch == 0 or seq_len == 0:
            return _empty_reference_outputs(
                query,
                key,
                batch=batch,
                seq_len=seq_len,
                head_dim=head_dim,
                device=device,
                return_k=return_k,
            )

        cos_f32, sin_f32 = _resolve_cos_sin_fp32(
            cos, sin, positions=positions, batch=batch, seq_len=seq_len
        )
        q_out = (
            _apply_norm_rope_fp32(
                query,
                cos_f32,
                sin_f32,
                norm_weight=q_norm_weight,
                eps=norm_eps,
                weight_offset=norm_weight_offset,
            )
            .to(query.dtype)
            .contiguous()
            if query is not None
            else None
        )
        if key is None:
            assert q_out is not None
            return q_out

        k_rot = (
            _apply_norm_rope_fp32(
                key,
                cos_f32,
                sin_f32,
                norm_weight=k_norm_weight,
                eps=norm_eps,
                weight_offset=norm_weight_offset,
            )
            .to(key.dtype)
            .contiguous()
        )
        if k_cache is not None:
            assert slot_indices is not None
            _scatter_cache_reference(k_rot, value, k_cache, v_cache, slot_indices, paged=paged)
        if q_out is None:
            return k_rot if return_k else None
        return (q_out, k_rot) if return_k else q_out


__all__ = ["prepare_attention_qkv_reference"]
