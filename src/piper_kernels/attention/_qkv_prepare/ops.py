"""Public API, ``torch.library.custom_op``, and ``register_fake`` for ``prepare_attention_qkv``."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Literal, overload

import torch

from piper_kernels._triton import runtime

from .kernels import launch_prepare_attention_qkv
from .validation import (
    is_fake_or_compiling,
    supports_qkv_prepare_target,
    validate_prepare_attention_qkv_inputs,
)

_VERIFIED_RUNTIME_DEVICES: set[int] = set()
_VALIDATED_QKV_PREPARE: ContextVar[tuple[tuple[int, ...], tuple[float, float]] | None] = ContextVar(
    "prepare_attention_qkv_validated_state", default=None
)


def _verify_runtime_device(device: torch.device, *, target_checked: bool) -> None:
    idx = int(device.index) if device.index is not None else torch.cuda.current_device()
    if idx in _VERIFIED_RUNTIME_DEVICES:
        return
    if not runtime.supports_device(device) or (
        not target_checked and not supports_qkv_prepare_target(device)
    ):
        raise ValueError(
            f"prepare_attention_qkv requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )
    if target_checked or supports_qkv_prepare_target(device):
        _VERIFIED_RUNTIME_DEVICES.add(idx)


@contextlib.contextmanager
def _prevalidated(
    tensors: tuple[torch.Tensor, ...], resolved: tuple[float, float]
) -> Iterator[None]:
    token = _VALIDATED_QKV_PREPARE.set((tuple(id(t) for t in tensors), resolved))
    try:
        yield
    finally:
        _VALIDATED_QKV_PREPARE.reset(token)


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
    tensor_ids = tuple(id(t) for t in non_null)
    cached = _VALIDATED_QKV_PREPARE.get()
    if cached is not None:
        _VALIDATED_QKV_PREPARE.set(None)
    if cached is not None and cached[0] == tensor_ids:
        resolved_eps, resolved_offset = cached[1]
        target_checked = True
    else:
        target_checked = not is_fake_or_compiling(non_null)
        resolved_eps, resolved_offset = validate_prepare_attention_qkv_inputs(
            query,
            key,
            cos,
            sin,
            value,
            q_norm_weight,
            k_norm_weight,
            norm_eps,
            norm_weight_offset,
            positions,
            k_cache,
            v_cache,
            slot_indices,
            paged,
            return_k,
            check_target=target_checked,
        )

    primary = query if query is not None else key
    assert primary is not None
    device = primary.device
    if device.type == "meta":
        return _empty_outputs(query, key, return_k=return_k)

    _verify_runtime_device(device, target_checked=target_checked)
    return launch_prepare_attention_qkv(
        query,
        key,
        cos=cos,
        sin=sin,
        value=value,
        q_norm_weight=q_norm_weight,
        k_norm_weight=k_norm_weight,
        norm_eps=resolved_eps,
        norm_weight_offset=resolved_offset,
        positions=positions,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_indices=slot_indices,
        paged=paged,
        return_k=return_k,
    )


@_prepare_attention_qkv_op.register_fake
def _prepare_attention_qkv_fake(  # noqa: PLR0913, PLR0917
    query: torch.Tensor | None,
    key: torch.Tensor | None,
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
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_prepare_attention_qkv_inputs(
        query,
        key,
        cos,
        sin,
        value,
        q_norm_weight,
        k_norm_weight,
        norm_eps,
        norm_weight_offset,
        positions,
        k_cache,
        v_cache,
        slot_indices,
        paged,
        return_k,
        check_target=False,
    )
    return _empty_outputs(query, key, return_k=return_k)


@overload
def prepare_attention_qkv(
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
def prepare_attention_qkv(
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
def prepare_attention_qkv(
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
def prepare_attention_qkv(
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
def prepare_attention_qkv(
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
def prepare_attention_qkv(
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


def prepare_attention_qkv(  # noqa: PLR0913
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
    """Fused single-launch QK-Norm, split-half RoPE, and optional flat/paged KV-cache scatter.

    Reads optional strided token-major ``query`` (``[B, S, H_q, D]``), optional ``key`` and
    ``value`` (``[B, S, H_kv, D]``; at least one of ``query`` or ``key`` is required); applies
    optional per-head FP32 RMSNorm (``norm_weight_offset + w``) and full or partial split-half
    RoPE (per-token ``cos``/``sin`` or ``positions`` table lookup); writes contiguous ``q_out``
    (when ``query`` is provided) and/or ``k_out`` (when ``return_k=True``); and optionally
    scatters rotated ``key`` and ``value`` into flat/ring (``[B, cap, H_kv, D]``) or paged
    (``[num_pages, page_tokens, H_kv, D]``) caches at ``slot_indices``. In KV-only mode
    (``query=None``), returns ``k_out`` when ``return_k=True`` and ``None`` otherwise.
    Out-of-bounds or negative ``slot_indices`` are safe no-ops; out-of-bounds ``positions``
    apply identity rotation.

    Inference-only on NVIDIA SM8x/SM12x and AMD RDNA4 (``gfx1200``/``gfx1201``) GPUs
    (raises ``ValueError`` on CPU or unsupported GPUs before mutating caches; ``meta`` and
    CUDA ``FakeTensorMode`` tracing remain supported).
    """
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
    resolved = validate_prepare_attention_qkv_inputs(
        query,
        key,
        cos,
        sin,
        value,
        q_norm_weight,
        k_norm_weight,
        norm_eps,
        norm_weight_offset,
        positions,
        k_cache,
        v_cache,
        slot_indices,
        paged,
        return_k,
        check_target=not is_fake_or_compiling(non_null),
    )
    resolved_eps, resolved_offset = resolved
    op_args = (
        query,
        key,
        cos,
        sin,
        value,
        q_norm_weight,
        k_norm_weight,
        resolved_eps,
        resolved_offset,
        positions,
        k_cache,
        v_cache,
        slot_indices,
        paged,
        return_k,
    )
    if torch.compiler.is_compiling():
        q_out, k_out = _prepare_attention_qkv_op(*op_args)
    else:
        with _prevalidated(non_null, resolved):
            q_out, k_out = _prepare_attention_qkv_op(*op_args)
    if query is None:
        return k_out if return_k else None
    return (q_out, k_out) if return_k else q_out


__all__ = ["prepare_attention_qkv"]
