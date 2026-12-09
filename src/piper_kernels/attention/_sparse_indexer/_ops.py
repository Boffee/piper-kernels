"""Boundary validation, custom_op registration, and public entry points for sparse indexing."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Literal, NoReturn, overload

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._triton import runtime
from piper_kernels._validation import (
    validate_finite_float,
    validate_nonnegative_int,
    validate_positive_finite_float,
)

from ._cache import (
    _INT64_MAX,
    _MAX_HEAD_DIM,
    _SUPPORTED_KEY_DTYPES,
    SparseIndexerKeyCache,
    _check_last_dim_contiguous,
    _require_positive_int,
    _require_strided_tensor,
    _SymInt,
    _tensors_may_overlap,
)
from .driver import sparse_indexer_topk_triton, update_sparse_indexer_keys_triton_

_VALIDATED_TOPK: ContextVar[tuple[tuple[int, ...], float] | None] = ContextVar(
    "piper_sparse_indexer_topk_validated_state", default=None
)
_TOPK_AUTOGRAD_CHECKED: ContextVar[tuple[int, ...] | None] = ContextVar(
    "piper_sparse_indexer_topk_autograd_checked", default=None
)


@contextlib.contextmanager
def _prevalidated_topk(
    tensors: tuple[torch.Tensor, ...],
    scale: float | None,
) -> Iterator[None]:
    if scale is None:
        yield
        return
    token = _VALIDATED_TOPK.set((tuple(id(t) for t in tensors), scale))
    try:
        yield
    finally:
        _VALIDATED_TOPK.reset(token)


def _is_fake_or_compiling(tensors: tuple[torch.Tensor, ...]) -> bool:
    if torch.compiler.is_compiling():
        return True
    return any(isinstance(t, FakeTensor) or t.device.type == "meta" for t in tensors) or (
        detect_fake_mode(tensors) is not None
    )


def _reject_autograd(*tensors: torch.Tensor | None, operator: str) -> None:
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in tensors
    ):
        raise RuntimeError(f"{operator} does not support autograd; wrap calls in inference_mode()")


def _reject_neg_or_conj_views(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("sparse_indexer_topk must not use negated or conjugated views")


def _require_bool(value: object, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _normalize_optional_window(value: int | None, *, name: str) -> int:
    if value is None:
        return -1
    return validate_nonnegative_int(value, f"{name} must be a nonnegative integer or None")


def _validate_int32_1d(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    length: _SymInt,
) -> None:
    _require_strided_tensor(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype is not torch.int32:
        raise ValueError(f"{name} must have dtype int32, got {tensor.dtype}")
    if tensor.ndim != 1 or tensor.shape[0] != length:
        raise ValueError(f"{name} must have shape ({length},), got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_topk_inputs(  # noqa: C901, PLR0912, PLR0913, PLR0915, PLR0917
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    head_weights: torch.Tensor | None,
    k_group: _SymInt,
    scale: float | None,
    is_causal: bool,
    window_left: _SymInt,
    window_right: _SymInt,
    query_offsets: torch.Tensor | None,
    query_offset_scalar: int,
    num_key_blocks: torch.Tensor | None,
    return_open_tail: bool,
    key_scales: torch.Tensor | None,
    *,
    check_target: bool,
) -> float:
    _require_strided_tensor(query, name="query")
    _require_strided_tensor(key, name="key")
    if query.ndim != 4:
        raise ValueError(
            f"query must have shape [batch, seq_q, h_idx, d_idx], got {tuple(query.shape)}"
        )
    if query.dtype not in _SUPPORTED_KEY_DTYPES:
        raise ValueError(f"query dtype must be float16, bfloat16, or float32, got {query.dtype}")
    _check_last_dim_contiguous(query, name="query")

    batch, seq_q, h_idx, d_idx = query.shape
    device = query.device
    if isinstance(h_idx, torch.SymInt):
        torch._check(h_idx >= 1, lambda: "query h_idx must be >= 1")
    elif h_idx < 1:
        raise ValueError(f"query h_idx must be >= 1, got {h_idx}")
    if isinstance(d_idx, torch.SymInt):
        torch._check(d_idx >= 1, lambda: "query d_idx must be >= 1")
        torch._check(d_idx <= _MAX_HEAD_DIM, lambda: f"query d_idx must be <= {_MAX_HEAD_DIM}")
    elif d_idx < 1 or d_idx > _MAX_HEAD_DIM:
        raise ValueError(f"query d_idx must be in [1, {_MAX_HEAD_DIM}], got {d_idx}")

    if key.ndim != 3:
        raise ValueError(f"key must have shape [batch, k_blocks, d_idx], got {tuple(key.shape)}")
    if key.device != device:
        raise ValueError(f"key must match query device ({device}), got {key.device}")
    if key.shape[0] != batch or key.shape[2] != d_idx:
        raise ValueError(
            f"key shape {tuple(key.shape)} must match query batch ({batch}) and d_idx ({d_idx})"
        )
    if key.dtype is torch.int8:
        if key_scales is None:
            raise ValueError("key_scales is required when key has dtype int8")
        _require_strided_tensor(key_scales, name="key_scales")
        if key_scales.device != device:
            raise ValueError(f"key_scales must be on {device}, got {key_scales.device}")
        if key_scales.dtype is not torch.float32:
            raise ValueError(f"key_scales must have dtype float32, got {key_scales.dtype}")
        expected_scales = (batch, key.shape[1])
        if tuple(key_scales.shape) != expected_scales:
            raise ValueError(
                f"key_scales must have shape {expected_scales}, got {tuple(key_scales.shape)}"
            )
        _check_last_dim_contiguous(key_scales, name="key_scales")
    else:
        if key.dtype is not query.dtype:
            raise ValueError(
                f"key must match query device ({device}) and dtype ({query.dtype}), "
                f"got {key.device}, {key.dtype}"
            )
        if key_scales is not None:
            raise ValueError("key_scales is only valid when key has dtype int8")
    _check_last_dim_contiguous(key, name="key")

    if head_weights is not None:
        _require_strided_tensor(head_weights, name="head_weights")
        if head_weights.device != device:
            raise ValueError(f"head_weights must be on {device}, got {head_weights.device}")
        if head_weights.dtype not in _SUPPORTED_KEY_DTYPES:
            raise ValueError(
                f"head_weights dtype must be float16, bfloat16, or float32, "
                f"got {head_weights.dtype}"
            )
        if tuple(head_weights.shape) != (batch, seq_q, h_idx):
            raise ValueError(
                f"head_weights must have shape {(batch, seq_q, h_idx)}, "
                f"got {tuple(head_weights.shape)}"
            )

    validate_nonnegative_int(top_k, "sparse_indexer_topk top_k must be a nonnegative integer")
    _require_positive_int(k_group, name="k_group", allow_symint=True)
    _require_bool(is_causal, name="is_causal")
    _require_bool(return_open_tail, name="return_open_tail")

    for bound_name, bound_val in (("window_left", window_left), ("window_right", window_right)):
        if isinstance(bound_val, bool):
            raise TypeError(f"{bound_name} must be an integer, got bool")
        if isinstance(bound_val, torch.SymInt):
            torch._check(bound_val >= -1, lambda name=bound_name: f"{name} must be >= -1")
            torch._check(
                bound_val <= _INT64_MAX,
                lambda name=bound_name: f"{name} must be <= {_INT64_MAX}",
            )
        elif not isinstance(bound_val, int):
            raise TypeError(f"{bound_name} must be an integer, got {type(bound_val).__name__}")
        elif bound_val < -1 or bound_val > _INT64_MAX:
            raise ValueError(f"{bound_name} must be >= -1, got {bound_val}")

    validate_nonnegative_int(
        query_offset_scalar,
        "sparse_indexer_topk query_offset must be a nonnegative integer",
    )
    if query_offsets is not None:
        _validate_int32_1d(query_offsets, name="query_offset", device=device, length=batch)
    if num_key_blocks is not None:
        _validate_int32_1d(num_key_blocks, name="num_key_blocks", device=device, length=batch)

    resolved_scale = (
        float(d_idx) ** -0.5
        if scale is None
        else validate_positive_finite_float(
            scale, "sparse_indexer_topk scale must be finite and positive"
        )
    )

    if device.type not in ("cuda", "meta"):
        raise ValueError(f"sparse_indexer_topk requires a supported CUDA or ROCm GPU, got {device}")
    if check_target and device.type == "cuda" and not runtime.supports_device(device):
        raise ValueError(f"sparse_indexer_topk requires a supported CUDA or ROCm GPU, got {device}")

    return resolved_scale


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
    non_null = tuple(
        t
        for t in (query, key, head_weights, query_offsets, num_key_blocks, key_scales)
        if t is not None
    )
    tensor_ids = tuple(id(t) for t in non_null)
    cached = _VALIDATED_TOPK.get()
    if cached is not None:
        _VALIDATED_TOPK.set(None)
    if cached is not None and cached[0] == tensor_ids:
        resolved_scale = cached[1]
        target_checked = True
    else:
        checked_ag = _TOPK_AUTOGRAD_CHECKED.get()
        if checked_ag != tensor_ids:
            _reject_autograd(*non_null, operator="sparse_indexer_topk")
        target_checked = not _is_fake_or_compiling(non_null)
        resolved_scale = _validate_topk_inputs(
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
            check_target=target_checked,
        )

    batch, seq_q = query.shape[0], query.shape[1]
    device = query.device
    if device.type == "meta":
        ids = torch.empty((batch, seq_q, top_k), dtype=torch.int32, device=device)
        counts = torch.empty((batch, seq_q), dtype=torch.int32, device=device)
        tail_shape = (batch, seq_q) if return_open_tail else (0,)
        t_starts = torch.empty(tail_shape, dtype=torch.int32, device=device)
        t_lens = torch.empty(tail_shape, dtype=torch.int32, device=device)
        return ids, counts, t_starts, t_lens

    if not target_checked and not runtime.supports_device(device):
        raise ValueError(f"sparse_indexer_topk requires a supported CUDA or ROCm GPU, got {device}")

    eff_right = 0 if is_causal else window_right
    return sparse_indexer_topk_triton(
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
    non_null = tuple(
        t
        for t in (query, key, head_weights, query_offsets, num_key_blocks, key_scales)
        if t is not None
    )
    _reject_autograd(*non_null, operator="sparse_indexer_topk")
    _validate_topk_inputs(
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
        check_target=False,
    )
    batch, seq_q = query.shape[0], query.shape[1]
    device = query.device
    ids = torch.empty((batch, seq_q, top_k), dtype=torch.int32, device=device)
    counts = torch.empty((batch, seq_q), dtype=torch.int32, device=device)
    tail_shape = (batch, seq_q) if return_open_tail else (0,)
    t_starts = torch.empty(tail_shape, dtype=torch.int32, device=device)
    t_lens = torch.empty(tail_shape, dtype=torch.int32, device=device)
    return ids, counts, t_starts, t_lens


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
    non_null = tuple(
        t
        for t in (query, key, head_weights, query_offsets, num_key_blocks, key_scales)
        if t is not None
    )
    tensor_ids = tuple(id(t) for t in non_null)
    cached = _VALIDATED_TOPK.get()
    if cached is not None and cached[0] == tensor_ids:
        with torch._C._AutoDispatchBelowAutograd():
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
    _reject_autograd(*non_null, operator="sparse_indexer_topk")
    token = _TOPK_AUTOGRAD_CHECKED.set(tensor_ids)
    try:
        with torch._C._AutoDispatchBelowAutograd():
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
    finally:
        _TOPK_AUTOGRAD_CHECKED.reset(token)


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
    _require_bool(is_causal, name="is_causal")
    _require_bool(return_open_tail, name="return_open_tail")
    resolved_left = _normalize_optional_window(window_left, name="window_left")
    resolved_right = _normalize_optional_window(window_right, name="window_right")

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

    non_null = tuple(
        t
        for t in (query, key, head_weights, query_offsets, num_key_blocks, key_scales)
        if t is not None
    )
    resolved_scale: float | None = None
    if not _is_fake_or_compiling(non_null):
        _reject_autograd(*non_null, operator="sparse_indexer_topk")
        resolved_scale = _validate_topk_inputs(
            query,
            key,
            top_k,
            head_weights,
            k_group,
            scale,
            is_causal,
            resolved_left,
            resolved_right,
            query_offsets,
            query_offset_scalar,
            num_key_blocks,
            return_open_tail,
            key_scales,
            check_target=True,
        )

    with _prevalidated_topk(non_null, resolved_scale):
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


def _check_mutable_tensor(tensor: torch.Tensor, *, name: str) -> None:
    if (
        not torch.compiler.is_compiling()
        and tensor.is_inference()
        and not torch.is_inference_mode_enabled()
    ):
        raise RuntimeError(
            f"Inplace update to inference tensor {name} outside InferenceMode is not allowed."
        )


def update_sparse_indexer_keys_(  # noqa: C901, PLR0912, PLR0915
    raw_keys: torch.Tensor,
    cache: SparseIndexerKeyCache,
    *,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 1.0,
    valid_tokens: torch.Tensor | None = None,
    commit: bool = True,
) -> torch.Tensor:
    """Compress raw indexer keys in ``k_group``-token blocks into ``cache`` in place.

    Implements Qwen4's exact compression order: averages raw un-normed, un-rotated keys across
    each complete ``k_group``-token block in FP32 first, then applies optional RMSNorm
    (``norm_weight_offset + norm_weight``, default ``norm_weight_offset=1.0`` for Qwen4
    zero-centered weights) and optional group-start split-half M-RoPE using the first token's
    ``(cos, sin)`` of that block.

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
        norm_weight_offset: Additive offset applied to ``norm_weight`` (default ``1.0`` for Qwen4
            zero-centered ``1 + weight``; pass ``0.0`` for standard RMSNorm).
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
    _require_bool(commit, name="commit")
    _require_strided_tensor(raw_keys, name="raw_keys")

    resolved_eps = validate_finite_float(
        norm_eps, "update_sparse_indexer_keys_ norm_eps must be finite and nonnegative"
    )
    if torch.compiler.is_compiling() or isinstance(resolved_eps, torch.SymFloat):
        torch._check(
            resolved_eps >= 0.0,
            lambda: "update_sparse_indexer_keys_ norm_eps must be >= 0",
        )
    elif resolved_eps < 0.0:
        raise ValueError(f"update_sparse_indexer_keys_ norm_eps must be >= 0, got {resolved_eps}")
    resolved_offset = validate_finite_float(
        norm_weight_offset, "update_sparse_indexer_keys_ norm_weight_offset must be finite"
    )

    device = cache.device
    batch = cache.batch_size
    head_dim = cache.head_dim
    k_group = cache.k_group

    if raw_keys.ndim != 3:
        raise ValueError(
            f"raw_keys must have shape [batch, seq_len, head_dim], got {tuple(raw_keys.shape)}"
        )
    if raw_keys.device != device:
        raise ValueError(f"raw_keys must match cache device ({device}), got {raw_keys.device}")
    if cache.dtype is torch.int8:
        if raw_keys.dtype not in _SUPPORTED_KEY_DTYPES:
            raise ValueError(
                "raw_keys must have dtype float16, bfloat16, or float32 when cache.dtype is "
                f"int8, got {raw_keys.dtype}"
            )
        if cache.tail_keys is not None and raw_keys.dtype is not cache.tail_keys.dtype:
            raise ValueError(
                f"raw_keys dtype ({raw_keys.dtype}) must match cache.tail_keys dtype "
                f"({cache.tail_keys.dtype})"
            )
    elif raw_keys.dtype is not cache.dtype:
        raise ValueError(
            f"raw_keys must match cache device ({device}) and dtype ({cache.dtype}), "
            f"got {raw_keys.device}, {raw_keys.dtype}"
        )
    if raw_keys.shape[0] != batch or raw_keys.shape[2] != head_dim:
        raise ValueError(
            f"raw_keys shape {tuple(raw_keys.shape)} must match cache batch ({batch}) and "
            f"head_dim ({head_dim})"
        )
    _check_last_dim_contiguous(raw_keys, name="raw_keys")
    seq_len = raw_keys.shape[1]

    if (cos is None) != (sin is None):
        raise ValueError("cos and sin must both be provided or both omitted")
    if cos is not None and sin is not None:
        _require_strided_tensor(cos, name="cos")
        _require_strided_tensor(sin, name="sin")
        if cos.device != device or sin.device != device:
            raise ValueError(f"cos and sin must be on {device}")
        if cos.dtype not in _SUPPORTED_KEY_DTYPES or sin.dtype is not cos.dtype:
            raise ValueError(
                f"cos and sin must share dtype in float16/bfloat16/float32, "
                f"got {cos.dtype} and {sin.dtype}"
            )
        if cos.ndim != 3 or cos.shape[0] not in (1, batch) or cos.shape[1] != seq_len:
            raise ValueError(
                f"cos must have shape [1 or {batch}, {seq_len}, rope_dim], got {tuple(cos.shape)}"
            )
        if tuple(sin.shape) != tuple(cos.shape):
            raise ValueError(f"sin shape {tuple(sin.shape)} must match cos {tuple(cos.shape)}")
        rope_dim = cos.shape[2]
        if not isinstance(rope_dim, torch.SymInt) and (
            rope_dim < 2 or rope_dim % 2 != 0 or rope_dim > head_dim
        ):
            raise ValueError(f"rope_dim must be an even integer in [2, {head_dim}], got {rope_dim}")
        _check_last_dim_contiguous(cos, name="cos")
        _check_last_dim_contiguous(sin, name="sin")
        if k_group > 1:
            if cache.tail_cos is None or cache.tail_sin is None:
                raise ValueError(
                    "cache.tail_cos and cache.tail_sin are required when cos/sin are provided "
                    "with k_group > 1"
                )
            if cache.tail_cos.shape[1] != rope_dim:
                raise ValueError(
                    f"cos rope_dim ({rope_dim}) must match cache.rope_dim ({cache.rope_dim})"
                )
            if cache.tail_cos.dtype is not cos.dtype:
                raise ValueError(
                    f"cos dtype ({cos.dtype}) must match cache.tail_cos dtype "
                    f"({cache.tail_cos.dtype})"
                )

    if norm_weight is not None:
        _require_strided_tensor(norm_weight, name="norm_weight")
        if norm_weight.device != device:
            raise ValueError(f"norm_weight must be on {device}, got {norm_weight.device}")
        if norm_weight.dtype not in _SUPPORTED_KEY_DTYPES:
            raise ValueError(
                f"norm_weight dtype must be float16, bfloat16, or float32, got {norm_weight.dtype}"
            )
        if norm_weight.ndim != 1 or norm_weight.shape[0] != head_dim:
            raise ValueError(
                f"norm_weight must have shape ({head_dim},), got {tuple(norm_weight.shape)}"
            )
        _check_last_dim_contiguous(norm_weight, name="norm_weight")

    if valid_tokens is not None:
        _validate_int32_1d(valid_tokens, name="valid_tokens", device=device, length=batch)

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
    _reject_autograd(*all_tensors, operator="update_sparse_indexer_keys_")

    mutated: list[tuple[str, torch.Tensor]] = [("cache.pooled_keys", cache.pooled_keys)]
    if cache.key_scales is not None:
        mutated.append(("cache.key_scales", cache.key_scales))
    if commit:
        mutated.append(("cache.num_tokens", cache.num_tokens))
        if cache.tail_keys is not None:
            mutated.append(("cache.tail_keys", cache.tail_keys))
        if cos is not None and cache.tail_cos is not None and cache.tail_sin is not None:
            mutated.append(("cache.tail_cos", cache.tail_cos))
            mutated.append(("cache.tail_sin", cache.tail_sin))

    for mut_name, mut_tensor in mutated:
        _check_mutable_tensor(mut_tensor, name=mut_name)
        for in_name, in_tensor in (
            ("raw_keys", raw_keys),
            ("cos", cos),
            ("sin", sin),
            ("norm_weight", norm_weight),
            ("valid_tokens", valid_tokens),
        ):
            if in_tensor is not None and _tensors_may_overlap(in_tensor, mut_tensor):
                raise ValueError(f"{in_name} must not overlap {mut_name} in storage")

    if device.type not in ("cuda", "meta"):
        raise ValueError(
            f"update_sparse_indexer_keys_ requires a supported CUDA or ROCm GPU, got {device}"
        )

    if device.type == "meta" or (
        isinstance(raw_keys, FakeTensor) and not torch.compiler.is_compiling()
    ):
        return torch.empty((batch,), dtype=torch.int32, device=device)

    if not torch.compiler.is_compiling() and not runtime.supports_device(device):
        raise ValueError(
            f"update_sparse_indexer_keys_ requires a supported CUDA or ROCm GPU, got {device}"
        )

    return update_sparse_indexer_keys_triton_(
        raw_keys,
        cache.pooled_keys,
        cache.num_tokens,
        k_group=k_group,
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
