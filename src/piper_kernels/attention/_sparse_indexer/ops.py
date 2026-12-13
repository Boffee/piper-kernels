"""Public API, ``torch.library.custom_op`` registration, and fake impl for sparse indexing."""

from __future__ import annotations

import contextlib
from typing import Literal, NoReturn, overload

import torch

from piper_kernels._validation import (
    PrevalidationSlot,
    is_fake_or_compiling,
    reject_autograd,
    validate_nonnegative_int,
)

from . import dispatch
from ._cache import SparseIndexerKeyCache
from .validation import (
    normalize_optional_window,
    require_bool,
    require_supported_sparse_indexer_device,
    validate_topk_inputs,
    validate_update_keys_inputs,
)

_PREVALIDATED_TOPK: PrevalidationSlot[float] = PrevalidationSlot(
    "piper_sparse_indexer_topk_validated_state"
)
_TOPK_AUTOGRAD_CHECKED: PrevalidationSlot[bool] = PrevalidationSlot(
    "piper_sparse_indexer_topk_autograd_checked"
)


def _reject_neg_or_conj_views(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("sparse_indexer_topk must not use negated or conjugated views")


def _topk_tensors(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    head_weights: torch.Tensor | None,
    query_offsets: torch.Tensor | None,
    num_key_blocks: torch.Tensor | None,
    key_scales: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    return tuple(
        t
        for t in (query, key, head_weights, query_offsets, num_key_blocks, key_scales)
        if t is not None
    )


def _validate_topk_call(  # noqa: PLR0913 - mirrors flat custom_op schema
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None,
    k_group: int,
    scale: float | None,
    is_causal: bool,
    window_left: int,
    window_right: int,
    query_offsets: torch.Tensor | None,
    query_offset_scalar: int,
    num_key_blocks: torch.Tensor | None,
    return_open_tail: bool,
    key_scales: torch.Tensor | None,
    check_target: bool,
    check_autograd: bool = True,
) -> float:
    if check_autograd:
        reject_autograd(
            *_topk_tensors(
                query,
                key,
                head_weights=head_weights,
                query_offsets=query_offsets,
                num_key_blocks=num_key_blocks,
                key_scales=key_scales,
            ),
            operator="sparse_indexer_topk",
        )
    return validate_topk_inputs(
        query,
        key,
        top_k,
        head_weights,
        k_group,
        scale,
        is_causal,
        window_left,
        window_right,
        query_offsets,
        query_offset_scalar,
        num_key_blocks,
        return_open_tail,
        key_scales,
        check_target=check_target,
    )


def _alloc_topk_outputs(
    query: torch.Tensor,
    *,
    top_k: int,
    return_open_tail: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq_q = query.shape[0], query.shape[1]
    device = query.device
    ids = torch.empty((batch, seq_q, top_k), dtype=torch.int32, device=device)
    counts = torch.empty((batch, seq_q), dtype=torch.int32, device=device)
    tail_shape = (batch, seq_q) if return_open_tail else (0,)
    t_starts = torch.empty(tail_shape, dtype=torch.int32, device=device)
    t_lens = torch.empty(tail_shape, dtype=torch.int32, device=device)
    return ids, counts, t_starts, t_lens


@torch.library.custom_op("piper_kernels::sparse_indexer_topk", mutates_args=())
def _sparse_indexer_topk_op(  # noqa: PLR0913, PLR0917 - PyTorch custom_op schema requires flat args
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    head_weights: torch.Tensor | None = None,
    k_group: int = 1,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: int = 0,
    num_key_blocks: torch.Tensor | None = None,
    return_open_tail: bool = False,
    key_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    non_null = _topk_tensors(
        query,
        key,
        head_weights=head_weights,
        query_offsets=query_offsets,
        num_key_blocks=num_key_blocks,
        key_scales=key_scales,
    )
    cached_scale = _PREVALIDATED_TOPK.consume(non_null)
    if cached_scale is not None:
        resolved_scale = cached_scale
    else:
        resolved_scale = _validate_topk_call(
            query,
            key,
            top_k,
            head_weights=head_weights,
            k_group=k_group,
            scale=scale,
            is_causal=is_causal,
            window_left=window_left,
            window_right=window_right,
            query_offsets=query_offsets,
            query_offset_scalar=query_offset_scalar,
            num_key_blocks=num_key_blocks,
            return_open_tail=return_open_tail,
            key_scales=key_scales,
            check_target=not is_fake_or_compiling(non_null),
            check_autograd=not _TOPK_AUTOGRAD_CHECKED.consume(non_null),
        )

    if query.device.type == "meta":
        return _alloc_topk_outputs(query, top_k=top_k, return_open_tail=return_open_tail)

    eff_right = 0 if is_causal else window_right
    return dispatch.sparse_indexer_topk_dispatch(
        query,
        key,
        top_k,
        head_weights=head_weights,
        k_group=k_group,
        scale=resolved_scale,
        window_left=window_left,
        eff_right=eff_right,
        query_offsets=query_offsets,
        query_offset_scalar=query_offset_scalar,
        num_key_blocks=num_key_blocks,
        return_open_tail=return_open_tail,
        key_scales=key_scales,
    )


@_sparse_indexer_topk_op.register_fake
def _sparse_indexer_topk_fake(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    head_weights: torch.Tensor | None = None,
    k_group: int = 1,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: int = 0,
    num_key_blocks: torch.Tensor | None = None,
    return_open_tail: bool = False,
    key_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_topk_call(
        query,
        key,
        top_k,
        head_weights=head_weights,
        k_group=k_group,
        scale=scale,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        query_offsets=query_offsets,
        query_offset_scalar=query_offset_scalar,
        num_key_blocks=num_key_blocks,
        return_open_tail=return_open_tail,
        key_scales=key_scales,
        check_target=False,
    )
    return _alloc_topk_outputs(query, top_k=top_k, return_open_tail=return_open_tail)


@torch.library.impl("piper_kernels::sparse_indexer_topk", "Autograd")
def _sparse_indexer_topk_autograd(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    head_weights: torch.Tensor | None = None,
    k_group: int = 1,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: int = 0,
    num_key_blocks: torch.Tensor | None = None,
    return_open_tail: bool = False,
    key_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    non_null = _topk_tensors(
        query,
        key,
        head_weights=head_weights,
        query_offsets=query_offsets,
        num_key_blocks=num_key_blocks,
        key_scales=key_scales,
    )
    prevalidated = _PREVALIDATED_TOPK.matches(non_null)
    if not prevalidated:
        reject_autograd(*non_null, operator="sparse_indexer_topk")
    autograd_ctx = (
        contextlib.nullcontext() if prevalidated else _TOPK_AUTOGRAD_CHECKED.bind(non_null, True)
    )
    with autograd_ctx, torch._C._AutoDispatchBelowAutograd():
        return torch.ops.piper_kernels.sparse_indexer_topk.default(
            query,
            key,
            top_k,
            head_weights,
            k_group,
            scale,
            is_causal,
            window_left,
            window_right,
            query_offsets,
            query_offset_scalar,
            num_key_blocks,
            return_open_tail,
            key_scales,
        )


for _view_key in ("Negative", "Conjugate"):
    torch.library.impl("piper_kernels::sparse_indexer_topk", _view_key)(_reject_neg_or_conj_views)


@overload
def sparse_indexer_topk(
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None = None,
    k_group: int = 1,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    query_offset: int | torch.Tensor | None = None,
    num_key_blocks: torch.Tensor | None = None,
    return_open_tail: Literal[False] = False,
    key_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def sparse_indexer_topk(
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None = None,
    k_group: int = 1,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    query_offset: int | torch.Tensor | None = None,
    num_key_blocks: torch.Tensor | None = None,
    return_open_tail: Literal[True],
    key_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...


def sparse_indexer_topk(  # noqa: PLR0913
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None = None,
    k_group: int = 1,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    query_offset: int | torch.Tensor | None = None,
    num_key_blocks: torch.Tensor | None = None,
    return_open_tail: bool = False,
    key_scales: torch.Tensor | None = None,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Score block-pooled indexer keys and select deterministic ``top_k`` block IDs per query.

    Computes ``score[b, q, k] = sum_h w[b, q, h] * ReLU(scale * dot(query[b, q, h], key[b, k]))``
    (with unit weights when ``head_weights`` is ``None`` and ``scale = d_idx ** -0.5`` by
    default) over bounded query chunks without materializing full ``[B, Q, K_blocks]`` score
    matrices.

    Args:
        query: Indexer queries of shape ``[batch, seq_q, h_idx, d_idx]`` in ``float16``,
            ``bfloat16``, or ``float32`` with contiguous last dimension (``1 <= d_idx <= 256``).
        key: Pooled indexer keys of shape ``[batch, k_blocks, d_idx]`` matching ``query``
            device with contiguous last dimension, either matching ``query.dtype`` or in
            symmetric per-block ``int8`` paired with ``key_scales``.
        top_k: Nonnegative block selection budget per query row.
        head_weights: Optional per-query, per-head weights of shape ``[batch, seq_q, h_idx]``
            in ``float16``, ``bfloat16``, or ``float32`` (may be signed, e.g. DeepSeek DSA).
        k_group: Number of raw tokens represented by each pooled block (``4`` for Qwen4 QSA,
            ``1`` for token-level DSA).
        scale: Optional positive finite dot-product scale; defaults to ``d_idx ** -0.5``.
        is_causal: When ``True``, caps upper visibility at logical query token position
            ``p_q = query_offset + q`` so only complete blocks ``(b + 1) * k_group <= p_q + 1``
            are eligible; trailing open-group tokens remain outside ``top_k``.
        window_left: Optional inclusive left token window (``None`` = unlimited).
        window_right: Optional inclusive right token window (``None`` = unlimited; capped to
            ``0`` when ``is_causal=True``).
        query_offset: Optional logical token position of ``q = 0``, either a nonnegative
            Python ``int`` or a contiguous 1-D ``int32`` device tensor of shape ``[batch]``.
        num_key_blocks: Optional contiguous 1-D ``int32`` tensor of shape ``[batch]`` giving
            the active valid block count per batch item inside a fixed-capacity ``key`` buffer.
        return_open_tail: When ``True``, also returns ``(tail_starts, tail_lengths)`` of shape
            ``[batch, seq_q]`` (``int32``) describing each query's always-attended open-group
            token range (``0..k_group - 1`` tokens strictly disjoint from selected block IDs).
        key_scales: Required ``[batch, k_blocks]`` nonnegative finite ``float32`` per-block
            dequantization scales when ``key.dtype is torch.int8`` (must be ``None`` otherwise).

    Returns:
        ``(block_ids, block_counts)`` when ``return_open_tail=False``, or
        ``(block_ids, block_counts, tail_starts, tail_lengths)`` when ``return_open_tail=True``.
        ``block_ids`` has shape ``[batch, seq_q, top_k]`` (``int32``) containing unique valid
        block IDs in strictly ascending order padded with ``-1`` past ``block_counts``; exact
        score ties (including ``0.0`` ReLU ties) break deterministically by smaller block ID.
        When visible blocks ``<= top_k``, scoring is bypassed and all visible blocks are emitted.
    """
    require_bool(is_causal, name="is_causal")
    require_bool(return_open_tail, name="return_open_tail")
    resolved_left = normalize_optional_window(window_left, name="window_left")
    resolved_right = normalize_optional_window(window_right, name="window_right")

    query_offsets: torch.Tensor | None = None
    query_offset_scalar = 0
    if query_offset is None:
        query_offset_scalar = 0
    elif isinstance(query_offset, torch.Tensor):
        query_offsets = query_offset
    else:
        query_offset_scalar = validate_nonnegative_int(
            query_offset,
            "sparse_indexer_topk query_offset must be a nonnegative integer or int32 Tensor",
        )

    non_null = _topk_tensors(
        query,
        key,
        head_weights=head_weights,
        query_offsets=query_offsets,
        num_key_blocks=num_key_blocks,
        key_scales=key_scales,
    )
    resolved_scale: float | None = None
    if not is_fake_or_compiling(non_null):
        resolved_scale = _validate_topk_call(
            query,
            key,
            top_k,
            head_weights=head_weights,
            k_group=k_group,
            scale=scale,
            is_causal=is_causal,
            window_left=resolved_left,
            window_right=resolved_right,
            query_offsets=query_offsets,
            query_offset_scalar=query_offset_scalar,
            num_key_blocks=num_key_blocks,
            return_open_tail=return_open_tail,
            key_scales=key_scales,
            check_target=True,
        )

    with _PREVALIDATED_TOPK.bind(non_null, resolved_scale):
        ids, counts, tail_starts, tail_lens = torch.ops.piper_kernels.sparse_indexer_topk.default(
            query,
            key,
            top_k,
            head_weights,
            k_group,
            resolved_scale if resolved_scale is not None else scale,
            is_causal,
            resolved_left,
            resolved_right,
            query_offsets,
            query_offset_scalar,
            num_key_blocks,
            return_open_tail,
            key_scales,
        )
    if return_open_tail:
        return ids, counts, tail_starts, tail_lens
    return ids, counts


def update_sparse_indexer_keys_(
    raw_keys: torch.Tensor,
    cache: SparseIndexerKeyCache,
    *,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    valid_tokens: torch.Tensor | None = None,
    commit: bool = True,
) -> torch.Tensor:
    """Compress raw indexer keys in ``k_group``-token blocks into ``cache`` in place.

    Averages raw un-normed, un-rotated keys across each complete ``k_group``-token block in
    FP32 first, then applies optional RMSNorm (``norm_weight_offset + norm_weight``, default
    ``norm_weight_offset=0.0``; pass ``1.0`` for zero-centered ``1 + weight``) and optional
    group-start split-half M-RoPE using the first token's ``(cos, sin)`` of that block.

    Maintains the ``0..k_group - 1`` partial open-group raw keys and group-start ``(cos, sin)``
    in ``cache`` across incremental decode steps. For speculative MTP verification, pass
    ``commit=False`` to write newly completed speculative blocks into ``cache.pooled_keys``
    without advancing ``cache.num_tokens`` or overwriting ``cache.tail_*``; once accepted token
    counts are known, call again with ``valid_tokens=accepted_counts`` and ``commit=True``.

    Args:
        raw_keys: Incoming raw indexer keys of shape ``[batch, seq_len, head_dim]`` matching
            ``cache`` device, dtype, batch size, and ``head_dim`` with contiguous last dim.
        cache: Target ``SparseIndexerKeyCache`` updated in place.
        cos: Optional rotary cosines of shape ``[batch_or_1, seq_len, rope_dim]`` (even
            ``rope_dim <= head_dim``). Must be paired with ``sin``.
        sin: Optional rotary sines matching ``cos`` in shape, dtype, and device.
        norm_weight: Optional 1-D RMSNorm weight of shape ``[head_dim]`` on ``cache.device``.
        norm_eps: Nonnegative finite RMSNorm epsilon (default ``1e-6``).
        norm_weight_offset: Additive offset applied to ``norm_weight`` (default ``0.0`` for
            standard RMSNorm; pass ``1.0`` for zero-centered ``1 + weight``).
        valid_tokens: Optional contiguous 1-D ``int32`` tensor of shape ``[batch]`` on
            ``cache.device`` giving per-batch valid token counts in ``[0, seq_len]`` (useful
            for CUDA-Graph-safe MTP acceptance commits).
        commit: When ``True`` (default), updates ``cache.tail_*`` and advances
            ``cache.num_tokens``. When ``False``, writes speculative completed blocks beyond
            ``cache.num_blocks`` while leaving committed prefix and tail state untouched.

    Returns:
        Contiguous 1-D ``int32`` tensor of shape ``[batch]`` giving the effective number of
        complete pooled blocks available in ``cache.pooled_keys`` (clamped to
        ``cache.max_blocks``), ready to pass as ``num_key_blocks`` to ``sparse_indexer_topk``.
    """
    if not isinstance(cache, SparseIndexerKeyCache):
        raise TypeError(f"cache must be a SparseIndexerKeyCache, got {type(cache).__name__}")

    resolved_eps, resolved_offset = validate_update_keys_inputs(
        raw_keys,
        pooled_keys=cache.pooled_keys,
        num_tokens=cache.num_tokens,
        k_group=cache.k_group,
        tail_keys=cache.tail_keys,
        tail_cos=cache.tail_cos,
        tail_sin=cache.tail_sin,
        key_scales=cache.key_scales,
        cos=cos,
        sin=sin,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
        valid_tokens=valid_tokens,
        commit=commit,
    )

    all_tensors = (
        raw_keys,
        cache.pooled_keys,
        cache.key_scales,
        cache.num_tokens,
        cache.tail_keys,
        cache.tail_cos,
        cache.tail_sin,
        cos,
        sin,
        norm_weight,
        valid_tokens,
    )
    reject_autograd(*all_tensors, operator="update_sparse_indexer_keys_")

    device = cache.device
    batch = cache.batch_size
    is_compiling = torch.compiler.is_compiling()
    is_fake_eager = not is_compiling and is_fake_or_compiling((raw_keys,))

    require_supported_sparse_indexer_device(
        device,
        operator="update_sparse_indexer_keys_",
        check_target=not is_compiling and not is_fake_eager,
    )

    if device.type == "meta" or is_fake_eager:
        return torch.empty((batch,), dtype=torch.int32, device=device)

    return dispatch.update_sparse_indexer_keys_dispatch_(
        raw_keys,
        cache.pooled_keys,
        cache.num_tokens,
        k_group=cache.k_group,
        tail_keys=cache.tail_keys,
        tail_cos=cache.tail_cos,
        tail_sin=cache.tail_sin,
        key_scales=cache.key_scales,
        cos=cos,
        sin=sin,
        norm_weight=norm_weight,
        norm_eps=resolved_eps,
        norm_weight_offset=resolved_offset,
        valid_tokens=valid_tokens,
        commit=commit,
    )


__all__ = [
    "SparseIndexerKeyCache",
    "sparse_indexer_topk",
    "update_sparse_indexer_keys_",
]
