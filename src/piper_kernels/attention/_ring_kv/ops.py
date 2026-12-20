"""Public API, ``torch.library.custom_op``, and ``register_fake`` for ``ring_kv_attention``."""

from __future__ import annotations

from typing import Literal, NoReturn, cast, overload

import torch

from piper_kernels._validation import is_fake_or_compiling, reject_autograd

from . import dispatch
from .validation import validate_ring_kv_attention_inputs, validate_ring_kv_public_scalars


def _reject_ring_kv_neg_or_conj_views(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("ring_kv_attention must not use negated or conjugated views")


@torch.library.custom_op("piper_kernels::ring_kv_attention", mutates_args=())
def _ring_kv_attention_op(  # noqa: PLR0913, PLR0917 - flat custom_op schema
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    k_extra: torch.Tensor | None = None,
    v_extra: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = (query, k_cache, v_cache, cache_len, k_extra, v_extra, sinks, attn_gate)
    reject_autograd(*tensors, operator="ring_kv_attention")
    validated = validate_ring_kv_attention_inputs(
        query,
        k_cache,
        v_cache,
        cache_len,
        k_extra,
        v_extra,
        sinks,
        attn_gate,
        scale,
        is_causal,
        window_left,
        window_right,
        return_lse,
        check_target=not is_fake_or_compiling(tensors),
    )
    if query.device.type == "meta":
        return dispatch.alloc_outputs(query, return_lse=return_lse)
    return dispatch.launch_ring_kv_attention(
        query,
        k_cache,
        v_cache,
        cache_len,
        k_extra=k_extra,
        v_extra=v_extra,
        sinks=sinks,
        attn_gate=attn_gate,
        scale=validated.scale,
        eff_left=validated.eff_left,
        eff_right=validated.eff_right,
        return_lse=return_lse,
    )


@_ring_kv_attention_op.register_fake
def _ring_kv_attention_fake(  # noqa: PLR0913, PLR0917 - mirrors custom_op schema
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    k_extra: torch.Tensor | None = None,
    v_extra: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    reject_autograd(
        query,
        k_cache,
        v_cache,
        cache_len,
        k_extra,
        v_extra,
        sinks,
        attn_gate,
        operator="ring_kv_attention",
    )
    validate_ring_kv_attention_inputs(
        query,
        k_cache,
        v_cache,
        cache_len,
        k_extra,
        v_extra,
        sinks,
        attn_gate,
        scale,
        is_causal,
        window_left,
        window_right,
        return_lse,
        check_target=False,
    )
    return dispatch.alloc_outputs(query, return_lse=return_lse)


@torch.library.impl("piper_kernels::ring_kv_attention", "Autograd")
def _ring_kv_attention_autograd(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
    reject_autograd(
        *(t for t in args[:8] if isinstance(t, torch.Tensor)),
        operator="ring_kv_attention",
    )
    with torch._C._AutoDispatchBelowAutograd():
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            torch.ops.piper_kernels.ring_kv_attention.default(*args),
        )


for _view_key in ("Negative", "Conjugate"):
    torch.library.impl("piper_kernels::ring_kv_attention", _view_key)(
        _reject_ring_kv_neg_or_conj_views
    )


@overload
def ring_kv_attention(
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
) -> torch.Tensor: ...


@overload
def ring_kv_attention(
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
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def ring_kv_attention(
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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def ring_kv_attention(  # noqa: PLR0913 - public attention surface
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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Unquantized BF16/FP16 FlashAttention over a circular ring KV cache and optional suffix KV.

    Reads live context tokens from ``k_cache`` / ``v_cache`` (``[batch, cache_cap, kv_heads, D]``,
    addressed at physical slot ``logical_pos % cache_cap`` for the trailing ``min(cache_len[b],
    cache_cap)`` logical tokens), logically concatenates optional ephemeral ``k_extra`` /
    ``v_extra`` (``[batch, seq_extra, kv_heads, D]``) at ``[cache_len[b] .. cache_len[b] +
    seq_extra - 1]`` inside one fused softmax without copying or mutating the cache, and applies
    bottom-right aligned causal / sliding-window bounds (``q_pos = cache_len[b] + seq_extra -
    seq_q + q``) plus optional learned ``sinks`` and post-sink sigmoid ``attn_gate``.

    Supports GQA/MQA, arbitrary ``cache_cap >= 1``, ``head_dim in {64, 128, 256}``,
    ``torch.compile(fullgraph=True, dynamic=True)``, and CUDA/HIP Graph capture with zero host
    readbacks on NVIDIA (``sm80``/``sm86``/``sm89``/``sm120``/``sm121``) and AMD RDNA4
    (``gfx1200``/``gfx1201``).
    """
    resolved_scale, wl, wr = validate_ring_kv_public_scalars(
        scale=scale,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        return_lse=return_lse,
    )
    out, lse = torch.ops.piper_kernels.ring_kv_attention.default(
        query,
        k_cache,
        v_cache,
        cache_len,
        k_extra,
        v_extra,
        sinks,
        attn_gate,
        resolved_scale,
        is_causal,
        wl,
        wr,
        return_lse,
    )
    return (out, lse) if return_lse else out


__all__ = ["ring_kv_attention"]
