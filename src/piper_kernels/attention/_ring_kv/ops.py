"""Public API, ``torch.library.custom_op``, and ``register_fake`` for ``ring_kv_attention``."""

from __future__ import annotations

from typing import Literal, NoReturn, cast, overload

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import reject_autograd
from piper_kernels.weights._convrot._prepare import (
    validate_head_prepare_for,
    wrap_head_prepared_output,
)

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
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        convrot_group_size,
        convrot_input_scale,
    )
    if not AcceleratorTarget.from_device(query.device).is_supported:
        raise ValueError(
            "ring_kv_attention requires a supported NVIDIA (sm80/sm86/sm89/sm120/sm121) or "
            f"AMD RDNA4 (gfx1200/gfx1201) GPU, got {query.device}"
        )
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
        convrot_group_size=convrot_group_size,
        convrot_input_scale=convrot_input_scale,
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
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        convrot_group_size,
        convrot_input_scale,
    )
    return dispatch.alloc_outputs(query, return_lse=return_lse, is_convrot=convrot_group_size > 0)


@torch.library.impl("piper_kernels::ring_kv_attention", "Autograd")
def _ring_kv_attention_autograd(
    *args: object,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reject_autograd(
        *(t for t in args if isinstance(t, torch.Tensor)),
        operator="ring_kv_attention",
    )
    with torch._C._AutoDispatchBelowAutograd():
        return cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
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
    prepare_for: None = None,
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
    prepare_for: None = None,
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
    return_lse: Literal[False] = False,
    prepare_for: torch.Tensor,
) -> PreparedActivation: ...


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
    prepare_for: torch.Tensor,
) -> tuple[PreparedActivation, torch.Tensor]: ...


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
    prepare_for: torch.Tensor | None = None,
) -> torch.Tensor | PreparedActivation | tuple[torch.Tensor | PreparedActivation, torch.Tensor]: ...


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
    prepare_for: torch.Tensor | None = None,
) -> torch.Tensor | PreparedActivation | tuple[torch.Tensor | PreparedActivation, torch.Tensor]:
    """Unquantized BF16/FP16 FlashAttention over a circular ring KV cache and optional suffix KV.

    Reads live context tokens from ``k_cache`` / ``v_cache`` (``[batch, cache_cap, kv_heads, D]``,
    addressed at physical slot ``logical_pos % cache_cap`` for the trailing ``min(cache_len[b],
    cache_cap)`` logical tokens), logically concatenates optional ephemeral ``k_extra`` /
    ``v_extra`` (``[batch, seq_extra, kv_heads, D]``) at ``[cache_len[b] .. cache_len[b] +
    seq_extra - 1]`` inside one fused softmax without copying or mutating the cache, and applies
    bottom-right aligned causal / sliding-window bounds (``q_pos = max(0, cache_len[b]) +
    seq_extra - seq_q + q``) plus optional learned ``sinks`` and post-sink sigmoid ``attn_gate``.

    When ``prepare_for`` is given a 2-D output projection weight (``ConvRotInt8Tensor``,
    ``ConvRotTrellisTensor``, or unquantized floating-point ``[out_features, q_heads * D]``
    matching ``query.dtype`` and ``query.device``), fuses ConvRot INT8 rotation/quantization
    directly into the reduction epilogue and returns a
    :class:`~piper_kernels.ops.PreparedActivation` ready for :func:`~piper_kernels.ops.linear`
    (or ``(prepared, lse)`` when ``return_lse=True``).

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
    convrot_group_size, convrot_input_scale = validate_head_prepare_for(
        prepare_for, query=query, operator="ring_kv_attention"
    )
    out, lse, qscale = torch.ops.piper_kernels.ring_kv_attention.default(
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
        convrot_group_size,
        convrot_input_scale,
    )
    result: torch.Tensor | PreparedActivation = (
        wrap_head_prepared_output(
            out,
            query=query,
            group_size=convrot_group_size,
            qscale=qscale,
            input_scale=convrot_input_scale,
        )
        if prepare_for is not None
        else out
    )
    return (result, lse) if return_lse else result


__all__ = ["ring_kv_attention"]
