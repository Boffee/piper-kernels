"""Exact pure-PyTorch reference oracle for ``ring_kv_attention``."""

from __future__ import annotations

from typing import Literal, overload

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels.attention._validation import (
    apply_attention_gate,
    fold_attention_sink,
    normalize_window_bounds,
)
from piper_kernels.weights._convrot._prepare import (
    prepare_activation_reference,
    validate_head_prepare_for,
)


def _attend_single_sequence(
    q_b: torch.Tensor,
    k_b: torch.Tensor,
    v_b: torch.Tensor,
    *,
    gqa: int,
    scale: float,
    eff_left: int | None,
    eff_right: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = q_b.device
    seq_q = q_b.shape[0]
    total_kv = k_b.shape[0]
    if gqa > 1:
        k_b = k_b.repeat_interleave(gqa, dim=1)
        v_b = v_b.repeat_interleave(gqa, dim=1)

    scores = torch.einsum("qhd,khd->hqk", q_b, k_b) * scale
    u_idx = torch.arange(total_kv, device=dev, dtype=torch.int64)[None, :]
    q_rel = (total_kv - seq_q) + torch.arange(seq_q, device=dev, dtype=torch.int64)[:, None]
    window_span = total_kv + seq_q
    valid = torch.ones((seq_q, total_kv), dtype=torch.bool, device=dev)
    if eff_left is not None:
        valid = valid & (u_idx >= (q_rel - min(eff_left, window_span)))
    if eff_right is not None:
        valid = valid & (u_idx <= (q_rel + min(eff_right, window_span)))

    scores = scores.masked_fill(~valid.unsqueeze(0), -float("inf"))
    row_max = scores.max(dim=-1).values
    row_nan = torch.isnan(row_max) | torch.isposinf(row_max)
    has_valid = (~row_nan) & (row_max > -float("inf"))
    safe_max = torch.where(has_valid, row_max, 0.0)
    exp_s = torch.where(valid.unsqueeze(0), torch.exp(scores - safe_max.unsqueeze(-1)), 0.0)
    denom = exp_s.sum(dim=-1)
    probs = torch.where(has_valid.unsqueeze(-1), exp_s / denom.clamp_min(1e-30).unsqueeze(-1), 0.0)
    out_b = torch.einsum("hqk,khd->qhd", probs, v_b)
    out_b = torch.where(row_nan.transpose(0, 1).unsqueeze(-1), float("nan"), out_b)
    lse_b = torch.where(
        row_nan,
        float("nan"),
        torch.where(has_valid, safe_max + torch.log(denom.clamp_min(1e-30)), -float("inf")),
    ).transpose(0, 1)
    return out_b, lse_b


@overload
def ring_kv_attention_reference(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    *,
    k_extra: torch.Tensor | None = None,
    v_extra: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: Literal[False] = False,
    prepare_for: None = None,
) -> torch.Tensor: ...


@overload
def ring_kv_attention_reference(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    *,
    k_extra: torch.Tensor | None = None,
    v_extra: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: Literal[True],
    prepare_for: None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def ring_kv_attention_reference(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    *,
    k_extra: torch.Tensor | None = None,
    v_extra: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: Literal[False] = False,
    prepare_for: torch.Tensor,
) -> PreparedActivation: ...


@overload
def ring_kv_attention_reference(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    *,
    k_extra: torch.Tensor | None = None,
    v_extra: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: Literal[True],
    prepare_for: torch.Tensor,
) -> tuple[PreparedActivation, torch.Tensor]: ...


@overload
def ring_kv_attention_reference(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    *,
    k_extra: torch.Tensor | None = None,
    v_extra: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: bool = False,
    prepare_for: torch.Tensor | None = None,
) -> torch.Tensor | PreparedActivation | tuple[torch.Tensor | PreparedActivation, torch.Tensor]: ...


def ring_kv_attention_reference(  # noqa: PLR0913 - mirrors public operator signature
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    *,
    k_extra: torch.Tensor | None = None,
    v_extra: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: bool = False,
    prepare_for: torch.Tensor | None = None,
) -> torch.Tensor | PreparedActivation | tuple[torch.Tensor | PreparedActivation, torch.Tensor]:
    """Compute exact FP32 ring-buffered + ephemeral-suffix KV attention for parity testing."""
    batch, seq_q, q_heads, head_dim = query.shape
    cache_cap = k_cache.shape[1]
    gqa = q_heads // k_cache.shape[2]
    seq_extra = 0 if k_extra is None else k_extra.shape[1]
    resolved_scale = float(head_dim) ** -0.5 if scale is None else float(scale)
    eff_left, eff_right, _ = normalize_window_bounds(is_causal, window_left, window_right)

    dev = query.device
    out_all = torch.zeros((batch, seq_q, q_heads, head_dim), dtype=torch.float32, device=dev)
    lse_all = torch.full((batch, seq_q, q_heads), -float("inf"), dtype=torch.float32, device=dev)

    q_f, kc_f, vc_f = query.to(torch.float32), k_cache.to(torch.float32), v_cache.to(torch.float32)
    ke_f = None if k_extra is None else k_extra.to(torch.float32)
    ve_f = None if v_extra is None else v_extra.to(torch.float32)
    lens = cache_len.detach().to("cpu", dtype=torch.int64).tolist()

    for b in range(batch):
        length = max(0, int(lens[b]))
        r_len = min(length, cache_cap)
        if r_len + seq_extra == 0:
            continue
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if r_len > 0:
            base_slot = (length - r_len) % cache_cap
            slots = (base_slot + torch.arange(r_len, device=dev, dtype=torch.int64)) % cache_cap
            k_parts.append(kc_f[b].index_select(0, slots))
            v_parts.append(vc_f[b].index_select(0, slots))
        if seq_extra > 0 and ke_f is not None and ve_f is not None:
            k_parts.append(ke_f[b])
            v_parts.append(ve_f[b])
        out_all[b], lse_all[b] = _attend_single_sequence(
            q_f[b],
            torch.cat(k_parts, dim=0),
            torch.cat(v_parts, dim=0),
            gqa=gqa,
            scale=resolved_scale,
            eff_left=eff_left,
            eff_right=eff_right,
        )

    if sinks is not None:
        out_all, lse_all = fold_attention_sink(
            out_all, lse_all, sinks.to(torch.float32).view(1, 1, q_heads)
        )
    if attn_gate is not None:
        out_all = apply_attention_gate(out_all, attn_gate)

    out_cast = out_all.to(dtype=query.dtype)
    result: torch.Tensor | PreparedActivation = out_cast
    if prepare_for is not None:
        convrot_group_size, convrot_input_scale = validate_head_prepare_for(
            prepare_for, query=query, operator="ring_kv_attention"
        )
        result = prepare_activation_reference(
            out_cast.reshape(batch, seq_q, q_heads * head_dim),
            group_size=convrot_group_size,
            input_scale=convrot_input_scale,
        )
    return (result, lse_all) if return_lse else result


__all__ = ["ring_kv_attention_reference"]
