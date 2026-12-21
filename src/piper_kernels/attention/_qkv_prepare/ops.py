"""Public API, ``torch.library.custom_op``, and ``register_fake`` for ``prepare_attention_qkv``."""

from __future__ import annotations

from typing import Literal, overload

import torch

from piper_kernels._rms_norm.validation import Norm, validate_norm_instance
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import PrevalidationSlot, is_fake_or_compiling

from .dispatch import prepare_attention_qkv_dispatch, require_qkv_prepare_target
from .validation import validate_prepare_attention_qkv_inputs

_PREVALIDATED_QKV: PrevalidationSlot[tuple[Norm | None, Norm | None, AcceleratorTarget | None]] = (
    PrevalidationSlot("prepare_attention_qkv_validated_state")
)


def _empty_outputs(
    query: torch.Tensor | None, key: torch.Tensor | None, *, return_k: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    primary = query if query is not None else key
    assert primary is not None
    batch, seq_len, _, head_dim = primary.shape
    if query is not None:
        q_out = torch.empty(
            (batch, seq_len, query.shape[2], head_dim), dtype=query.dtype, device=query.device
        )
    else:
        q_out = torch.empty((0,), dtype=primary.dtype, device=primary.device)
    if return_k:
        assert key is not None
        k_out = torch.empty(
            (batch, seq_len, key.shape[2], head_dim), dtype=key.dtype, device=primary.device
        )
    else:
        k_out = torch.empty((0,), dtype=primary.dtype, device=primary.device)
    return q_out, k_out


@torch.library.custom_op(
    "piper_kernels::prepare_attention_qkv",
    mutates_args=("k_cache", "v_cache"),
)
def _prepare_attention_qkv_op(  # noqa: PLR0913, PLR0917 - PyTorch custom_op requires flat args
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    q_norm_eps: float | None = None,
    q_norm_weight_offset: float | None = None,
    k_norm_weight: torch.Tensor | None = None,
    k_norm_eps: float | None = None,
    k_norm_weight_offset: float | None = None,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    non_null = tuple(
        t
        for t in (
            query,
            key,
            cos,
            sin,
            value,
            q_norm_weight,
            k_norm_weight,
            positions,
            k_cache,
            v_cache,
            slot_indices,
        )
        if t is not None
    )
    cached = _PREVALIDATED_QKV.consume(non_null)
    if cached is not None:
        q_norm, k_norm, target = cached
    else:
        q_norm, k_norm = validate_prepare_attention_qkv_inputs(
            query,
            key,
            cos,
            sin,
            value,
            q_norm_weight,
            q_norm_eps,
            q_norm_weight_offset,
            k_norm_weight,
            k_norm_eps,
            k_norm_weight_offset,
            positions,
            k_cache,
            v_cache,
            slot_indices,
            paged,
            return_k,
        )
        target = None

    return prepare_attention_qkv_dispatch(
        query,
        key,
        cos=cos,
        sin=sin,
        value=value,
        q_norm=q_norm,
        k_norm=k_norm,
        positions=positions,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_indices=slot_indices,
        paged=paged,
        return_k=return_k,
        target=target,
    )


@_prepare_attention_qkv_op.register_fake
def _prepare_attention_qkv_fake(  # noqa: PLR0913, PLR0917
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    q_norm_eps: float | None = None,
    q_norm_weight_offset: float | None = None,
    k_norm_weight: torch.Tensor | None = None,
    k_norm_eps: float | None = None,
    k_norm_weight_offset: float | None = None,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_prepare_attention_qkv_inputs(
        query,
        key,
        cos,
        sin,
        value,
        q_norm_weight,
        q_norm_eps,
        q_norm_weight_offset,
        k_norm_weight,
        k_norm_eps,
        k_norm_weight_offset,
        positions,
        k_cache,
        v_cache,
        slot_indices,
        paged,
        return_k,
    )
    return _empty_outputs(query, key, return_k=return_k)


@overload
def prepare_attention_qkv(
    query: torch.Tensor,
    key: torch.Tensor | None = None,
    *,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    q_norm: Norm | None = None,
    k_norm: Norm | None = None,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def prepare_attention_qkv(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    q_norm: Norm | None = None,
    k_norm: Norm | None = None,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def prepare_attention_qkv(
    query: None,
    key: torch.Tensor,
    *,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    q_norm: None = None,
    k_norm: Norm | None = None,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: Literal[False] = False,
) -> None: ...


@overload
def prepare_attention_qkv(
    query: None,
    key: torch.Tensor,
    *,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    q_norm: None = None,
    k_norm: Norm | None = None,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: Literal[True],
) -> torch.Tensor: ...


def prepare_attention_qkv(  # noqa: PLR0913
    query: torch.Tensor | None,
    key: torch.Tensor | None = None,
    *,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    q_norm: Norm | None = None,
    k_norm: Norm | None = None,
    positions: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    paged: bool = False,
    return_k: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Fused single-launch QK-Norm, optional split-half RoPE, and flat/paged KV-cache scatter.

    Reads optional strided token-major ``query`` (``[B, S, H_q, D]``), optional ``key`` and
    ``value`` (``[B, S, H_kv, D]``; at least one of ``query`` or ``key`` is required); applies
    optional independent per-head FP32 RMSNorm via ungated :meth:`Norm.rms` (supporting both
    weighted ``weight_offset + w`` and weightless ``Norm.rms(None, eps=...)`` normalization) and
    optional full or partial split-half RoPE (omit ``cos`` and ``sin`` for NoPE layers, or supply
    per-token ``cos``/``sin`` or a ``positions`` table lookup); writes contiguous ``q_out`` (when
    ``query`` is provided) and/or ``k_out`` (when ``return_k=True``); and optionally scatters
    prepared ``key`` and ``value`` into flat/ring (``[B, cap, H_kv, D]``) or paged
    (``[num_pages, page_tokens, H_kv, D]``) caches at ``slot_indices``. In KV-only mode
    (``query=None``), returns ``k_out`` when ``return_k=True`` and ``None`` otherwise.
    Out-of-bounds or negative ``slot_indices`` are safe no-ops (valid slots within one call
    must be distinct—a caller precondition, not host-scanned); out-of-bounds ``positions``
    apply identity rotation.

    Inference-only on NVIDIA SM8x/SM12x and AMD RDNA4 (``gfx1200``/``gfx1201``) GPUs
    (raises ``ValueError`` on CPU or unsupported GPUs before mutating caches; ``meta`` and
    CUDA ``FakeTensorMode`` tracing remain supported).
    """
    resolved_q_norm = (
        None
        if q_norm is None
        else validate_norm_instance(
            q_norm, operator="prepare_attention_qkv", allowed_names=("rms",), allow_gate=False
        )
    )
    resolved_k_norm = (
        None
        if k_norm is None
        else validate_norm_instance(
            k_norm, operator="prepare_attention_qkv", allowed_names=("rms",), allow_gate=False
        )
    )
    q_norm_weight = None if resolved_q_norm is None else resolved_q_norm._weight
    q_norm_eps = None if resolved_q_norm is None else resolved_q_norm._eps_value
    q_norm_weight_offset = None if resolved_q_norm is None else resolved_q_norm._weight_offset_value
    k_norm_weight = None if resolved_k_norm is None else resolved_k_norm._weight
    k_norm_eps = None if resolved_k_norm is None else resolved_k_norm._eps_value
    k_norm_weight_offset = None if resolved_k_norm is None else resolved_k_norm._weight_offset_value

    non_null = tuple(
        t
        for t in (
            query,
            key,
            cos,
            sin,
            value,
            q_norm_weight,
            k_norm_weight,
            positions,
            k_cache,
            v_cache,
            slot_indices,
        )
        if t is not None
    )
    validated_q_norm, validated_k_norm = validate_prepare_attention_qkv_inputs(
        query,
        key,
        cos,
        sin,
        value,
        q_norm_weight,
        q_norm_eps,
        q_norm_weight_offset,
        k_norm_weight,
        k_norm_eps,
        k_norm_weight_offset,
        positions,
        k_cache,
        v_cache,
        slot_indices,
        paged,
        return_k,
    )
    primary = query if query is not None else key
    assert primary is not None
    target: AcceleratorTarget | None = None
    if primary.device.type == "cuda" and not is_fake_or_compiling(non_null):
        target = require_qkv_prepare_target(primary.device)
    op_args = (
        query,
        key,
        cos,
        sin,
        value,
        q_norm_weight,
        None if validated_q_norm is None else validated_q_norm._eps_value,
        None if validated_q_norm is None else validated_q_norm._weight_offset_value,
        k_norm_weight,
        None if validated_k_norm is None else validated_k_norm._eps_value,
        None if validated_k_norm is None else validated_k_norm._weight_offset_value,
        positions,
        k_cache,
        v_cache,
        slot_indices,
        paged,
        return_k,
    )
    with _PREVALIDATED_QKV.bind(non_null, (validated_q_norm, validated_k_norm, target)):
        q_out, k_out = _prepare_attention_qkv_op(*op_args)
    if query is None:
        return k_out if return_k else None
    return (q_out, k_out) if return_k else q_out


__all__ = ["prepare_attention_qkv"]
