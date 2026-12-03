"""PyTorch custom operators and boundary validation for Trellis V=1 L=11 KV page pools."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Literal, NoReturn, overload

import torch

from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.attention._piper._kv_overlap import _SymInt
from piper_kernels.attention._piper._kv_pool import (
    _INT64_MAX,
    _is_fake_or_compiling,
    _normalize_window_arg,
    _reject_autograd,
    _require_bool,
    _require_int,
    _require_tensor,
    _require_tensors,
    _validate_decode_query,
    _validate_decode_tail,
    _validate_freeze_common,
    _validate_int32_1d,
    _validate_strided_tensor,
)

from ._amd import freeze_trellis_kv_pages_rdna4, run_trellis_kv_attention_rdna4
from ._pool import (
    _TRELLIS_POOL_FIELD_NAMES,
    TrellisKVPagePool,
    _validate_trellis_pool_tensors,
    supports_rdna4_trellis_kv,
)

_SINK_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_VALIDATED_TRELLIS_FREEZE: ContextVar[tuple[tuple[int, ...], tuple[_SymInt, _SymInt]] | None] = (
    ContextVar("trellis_kv_freeze_pages_validated_state", default=None)
)
_VALIDATED_TRELLIS_DECODE: ContextVar[
    tuple[tuple[int, ...], tuple[_SymInt, _SymInt, float]] | None
] = ContextVar("trellis_kv_decode_validated_state", default=None)
_TRELLIS_DECODE_AUTOGRAD_CHECKED: ContextVar[tuple[int, ...] | None] = ContextVar(
    "trellis_kv_decode_autograd_checked", default=None
)


@contextlib.contextmanager
def _prevalidated_trellis_decode(
    tensors: tuple[torch.Tensor, ...],
    validated: tuple[_SymInt, _SymInt, float] | None,
) -> Iterator[None]:
    if validated is None:
        yield
        return
    token = _VALIDATED_TRELLIS_DECODE.set((tuple(id(tensor) for tensor in tensors), validated))
    try:
        yield
    finally:
        _VALIDATED_TRELLIS_DECODE.reset(token)


def _reject_trellis_neg_or_conj_views(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("operators on TrellisKVPagePool must not use negated or conjugated views")


@contextlib.contextmanager
def _prevalidated_trellis_freeze(
    tensors: tuple[torch.Tensor, ...],
    rates: tuple[_SymInt, _SymInt] | None,
) -> Iterator[None]:
    if rates is None:
        yield
        return
    token = _VALIDATED_TRELLIS_FREEZE.set((tuple(id(tensor) for tensor in tensors), rates))
    try:
        yield
    finally:
        _VALIDATED_TRELLIS_FREEZE.reset(token)


def _validate_trellis_freeze_before_mutating(
    key: torch.Tensor,
    value: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    page_ids: torch.Tensor,
    *,
    check_target: bool,
) -> tuple[_SymInt, _SymInt]:
    _require_tensors((("key", key), ("value", value), ("page_ids", page_ids)))
    if key.ndim != 4:
        raise ValueError(
            f"key must have shape [num_new, kv_heads, page_tokens, head_dim], "
            f"got {tuple(key.shape)}"
        )
    head_dim = key.shape[-1]
    _, kv_heads, page_tokens, key_bpw, value_bpw = _validate_trellis_pool_tensors(
        key_bitstreams,
        key_seeds,
        key_scale,
        value_bitstreams,
        value_seeds,
        value_scale,
        head_dim=head_dim,
    )
    device = key_bitstreams.device
    _validate_freeze_common(
        key,
        value,
        page_ids,
        pool_field_names=_TRELLIS_POOL_FIELD_NAMES,
        pool_tensors=(
            key_bitstreams,
            key_seeds,
            key_scale,
            value_bitstreams,
            value_seeds,
            value_scale,
        ),
        device=device,
        kv_heads=kv_heads,
        head_dim=head_dim,
        tokens_per_slot=page_tokens,
        ids_name="page_ids",
    )
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"freeze_trellis_kv_pages_ requires an AMD RDNA4 GPU, got {device}")
    if check_target and device.type == "cuda" and not supports_rdna4_trellis_kv(device):
        raise ValueError(f"freeze_trellis_kv_pages_ requires an AMD RDNA4 GPU, got {device}")

    return key_bpw, value_bpw


@torch.library.custom_op(
    "piper_kernels::trellis_kv_freeze_pages_",
    mutates_args=(
        "key_bitstreams",
        "key_seeds",
        "key_scale",
        "value_bitstreams",
        "value_seeds",
        "value_scale",
    ),
)
def _trellis_kv_freeze_pages_op(
    key: torch.Tensor,
    value: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    page_ids: torch.Tensor,
) -> None:
    tensors = (
        key,
        value,
        key_bitstreams,
        key_seeds,
        key_scale,
        value_bitstreams,
        value_seeds,
        value_scale,
        page_ids,
    )
    cached = _VALIDATED_TRELLIS_FREEZE.get()
    if cached is not None:
        _VALIDATED_TRELLIS_FREEZE.set(None)
    if cached is not None and cached[0] == tuple(id(tensor) for tensor in tensors):
        key_bpw, value_bpw = cached[1]
    else:
        _reject_autograd(*tensors, operator="freeze_trellis_kv_pages_")
        key_bpw, value_bpw = _validate_trellis_freeze_before_mutating(
            *tensors,
            check_target=not _is_fake_or_compiling(tensors),
        )
    if key.device.type == "meta" or key.shape[0] == 0 or key_bitstreams.shape[0] == 0:
        return
    if not supports_rdna4_trellis_kv(key.device):
        raise ValueError(f"freeze_trellis_kv_pages_ requires an AMD RDNA4 GPU, got {key.device}")
    freeze_trellis_kv_pages_rdna4(
        key,
        value,
        page_ids,
        key_bitstreams,
        key_seeds,
        key_scale,
        value_bitstreams,
        value_seeds,
        value_scale,
        key_bpw=int(key_bpw),
        value_bpw=int(value_bpw),
    )


@_trellis_kv_freeze_pages_op.register_fake
def _trellis_kv_freeze_pages_fake(
    key: torch.Tensor,
    value: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    page_ids: torch.Tensor,
) -> None:
    tensors = (
        key,
        value,
        key_bitstreams,
        key_seeds,
        key_scale,
        value_bitstreams,
        value_seeds,
        value_scale,
        page_ids,
    )
    _reject_autograd(*tensors, operator="freeze_trellis_kv_pages_")
    _validate_trellis_freeze_before_mutating(*tensors, check_target=False)


@torch.library.impl("piper_kernels::trellis_kv_freeze_pages_", "Autograd")
def _trellis_kv_freeze_pages_autograd(
    key: torch.Tensor,
    value: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    page_ids: torch.Tensor,
) -> None:
    tensors = (
        key,
        value,
        key_bitstreams,
        key_seeds,
        key_scale,
        value_bitstreams,
        value_seeds,
        value_scale,
        page_ids,
    )
    _reject_autograd(*tensors, operator="freeze_trellis_kv_pages_")
    rates = (
        None
        if _is_fake_or_compiling(tensors)
        else _validate_trellis_freeze_before_mutating(*tensors, check_target=True)
    )
    with _prevalidated_trellis_freeze(tensors, rates), torch._C._AutoDispatchBelowAutograd():
        torch.ops.piper_kernels.trellis_kv_freeze_pages_.default(*tensors)


for _view_key in ("Negative", "Conjugate"):
    torch.library.impl("piper_kernels::trellis_kv_freeze_pages_", _view_key)(
        _reject_trellis_neg_or_conj_views
    )


def freeze_trellis_kv_pages_(
    key: torch.Tensor,
    value: torch.Tensor,
    pool: TrellisKVPagePool,
    page_ids: torch.Tensor,
) -> None:
    """Quantize and scatter finalized KV pages into ``TrellisKVPagePool`` slots.

    Args:
        key: Unquantized keys of shape ``[num_new, kv_heads, page_tokens, head_dim]`` in
            ``float16`` or ``bfloat16`` on ``pool.device`` with contiguous head dimension.
        value: Unquantized values matching ``key`` in shape, dtype, and device.
        pool: Target ``TrellisKVPagePool`` whose six buffers are updated in place.
        page_ids: Contiguous 1-D ``int32`` destination page indices of shape ``[num_new]``
            on ``pool.device``. Entries ``< 0`` or ``>= pool.num_pages`` are safe no-ops;
            valid entries within a single call must be distinct.
    """
    if not isinstance(pool, TrellisKVPagePool):
        raise TypeError(f"pool must be a TrellisKVPagePool, got {type(pool).__name__}")
    _require_tensors((("key", key), ("value", value), ("page_ids", page_ids)))
    if key.ndim == 4 and key.shape[-1] != pool.head_dim:
        raise ValueError(
            f"key head_dim ({key.shape[-1]}) must match pool head_dim ({pool.head_dim})"
        )
    tensors = (
        key,
        value,
        *pool.buffers(),
        page_ids,
    )
    if not _is_fake_or_compiling(tensors) and torch.is_inference_mode_enabled():
        rates = _validate_trellis_freeze_before_mutating(*tensors, check_target=True)
        with _prevalidated_trellis_freeze(tensors, rates):
            torch.ops.piper_kernels.trellis_kv_freeze_pages_.default(*tensors)
        return
    torch.ops.piper_kernels.trellis_kv_freeze_pages_.default(*tensors)


def _validate_page_table(
    page_table: torch.Tensor | None,
    *,
    device: torch.device,
    batch: _SymInt,
) -> None:
    if page_table is None:
        return
    _validate_strided_tensor(
        page_table,
        name="page_table",
        device=device,
        dtype=torch.int32,
        dtype_label="int32",
    )
    if page_table.ndim != 2 or page_table.shape[0] != batch:
        raise ValueError(
            f"page_table must have shape [{batch}, max_pages], got {tuple(page_table.shape)}"
        )


def _validate_sparse_blocks(
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    *,
    device: torch.device,
    batch: _SymInt,
    kv_heads: _SymInt,
) -> None:
    if (block_indices is None) != (num_blocks is None):
        raise ValueError("block_indices and num_blocks must both be provided or both omitted")
    if block_indices is None:
        return
    assert num_blocks is not None
    _validate_strided_tensor(
        block_indices,
        name="block_indices",
        device=device,
        dtype=torch.int32,
        dtype_label="int32",
        last_dim_contiguous=True,
    )
    if block_indices.ndim == 2:
        if block_indices.shape[0] != batch:
            raise ValueError(
                f"2-D block_indices must have shape [{batch}, max_blocks], "
                f"got {tuple(block_indices.shape)}"
            )
    elif block_indices.ndim == 3:
        if block_indices.shape[0] != batch or block_indices.shape[1] != kv_heads:
            raise ValueError(
                f"3-D block_indices must have shape [{batch}, {kv_heads}, max_blocks], "
                f"got {tuple(block_indices.shape)}"
            )
    else:
        raise ValueError(
            "block_indices must have 2 dims [batch, max_blocks] or 3 dims "
            f"[batch, kv_heads, max_blocks], got {tuple(block_indices.shape)}"
        )
    _validate_int32_1d(num_blocks, name="num_blocks", device=device, length=batch)


def _validate_sinks(
    sinks: torch.Tensor | None,
    *,
    device: torch.device,
    q_heads: _SymInt,
) -> None:
    if sinks is None:
        return
    _validate_strided_tensor(
        sinks,
        name="sinks",
        device=device,
        dtype=_SINK_DTYPES,
        dtype_label="float16, bfloat16, or float32",
        ndim=1,
        ndim_desc="1 dim [q_heads]",
    )
    if sinks.shape[0] != q_heads:
        raise ValueError(f"sinks must have shape ({q_heads},), got {tuple(sinks.shape)}")


def _validate_trellis_decode_inputs(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None,
    num_pages: torch.Tensor | None,
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    tail_key: torch.Tensor | None,
    tail_value: torch.Tensor | None,
    tail_len: torch.Tensor | None,
    sinks: torch.Tensor | None,
    scale: float | None,
    is_causal: bool,
    active_pages_hint: _SymInt,
    window_left: _SymInt,
    window_right: _SymInt,
    *,
    check_target: bool,
) -> tuple[_SymInt, _SymInt, float]:
    _require_tensor(query, name="query")
    if query.ndim != 4:
        raise ValueError(
            f"query must have 4 dims [batch, q_heads, seq_q, head_dim], got {tuple(query.shape)}"
        )
    head_dim = query.shape[-1]
    _, kv_heads, _, key_bpw, value_bpw = _validate_trellis_pool_tensors(
        key_bitstreams,
        key_seeds,
        key_scale,
        value_bitstreams,
        value_seeds,
        value_scale,
        head_dim=head_dim,
        check_disjoint=False,
    )
    device = key_bitstreams.device
    batch = _validate_decode_query(query, device=device, kv_heads=kv_heads, head_dim=head_dim)
    _validate_page_table(page_table, device=device, batch=batch)
    _validate_sparse_blocks(
        block_indices,
        num_blocks,
        device=device,
        batch=batch,
        kv_heads=kv_heads,
    )
    if block_indices is None:
        if num_pages is None:
            raise ValueError("num_pages is required when block_indices is None")
        _require_tensor(num_pages, name="num_pages")
        _validate_int32_1d(num_pages, name="num_pages", device=device, length=batch)
    elif num_pages is not None:
        _require_tensor(num_pages, name="num_pages")
        _validate_int32_1d(num_pages, name="num_pages", device=device, length=batch)

    _validate_decode_tail(
        tail_key,
        tail_value,
        tail_len,
        device=device,
        dtype=query.dtype,
        batch=batch,
        kv_heads=kv_heads,
        head_dim=head_dim,
    )
    _validate_sinks(sinks, device=device, q_heads=query.shape[1])

    resolved_scale = (
        float(query.shape[-1]) ** -0.5
        if scale is None
        else validate_positive_finite_float(
            scale,
            "trellis_attention_decode scale must be finite and positive",
        )
    )
    _require_bool(is_causal, name="is_causal")
    _require_int(
        active_pages_hint,
        name="active_pages_hint",
        minimum=0,
        maximum=_INT64_MAX,
        allow_symint=True,
    )
    _require_int(
        window_left,
        name="window_left",
        minimum=-1,
        maximum=_INT64_MAX,
        allow_symint=True,
    )
    _require_int(
        window_right,
        name="window_right",
        minimum=-1,
        maximum=_INT64_MAX,
        allow_symint=True,
    )

    if device.type not in ("cuda", "meta"):
        raise ValueError(f"trellis_attention_decode requires an AMD RDNA4 GPU, got {device}")
    if check_target and device.type == "cuda" and not supports_rdna4_trellis_kv(device):
        raise ValueError(f"trellis_attention_decode requires an AMD RDNA4 GPU, got {device}")
    return key_bpw, value_bpw, resolved_scale


@torch.library.custom_op("piper_kernels::trellis_attention_decode", mutates_args=())
def _trellis_attention_decode_op(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    active_pages_hint: int = 0,
    window_left: int = -1,
    window_right: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_tensors = (
        query,
        key_bitstreams,
        key_seeds,
        key_scale,
        value_bitstreams,
        value_seeds,
        value_scale,
        page_table,
        num_pages,
        block_indices,
        num_blocks,
        tail_key,
        tail_value,
        tail_len,
        sinks,
    )
    non_null_tensors = tuple(t for t in all_tensors if t is not None)
    tensor_ids = tuple(id(t) for t in non_null_tensors)
    cached = _VALIDATED_TRELLIS_DECODE.get()
    if cached is not None:
        _VALIDATED_TRELLIS_DECODE.set(None)
    checked_ids = _TRELLIS_DECODE_AUTOGRAD_CHECKED.get()
    if checked_ids is not None:
        _TRELLIS_DECODE_AUTOGRAD_CHECKED.set(None)
    if cached is not None and cached[0] == tensor_ids:
        key_bpw, value_bpw, resolved_scale = cached[1]
    else:
        if checked_ids != tensor_ids:
            _reject_autograd(*non_null_tensors, operator="trellis_attention_decode")
        key_bpw, value_bpw, resolved_scale = _validate_trellis_decode_inputs(
            query,
            key_bitstreams,
            key_seeds,
            key_scale,
            value_bitstreams,
            value_seeds,
            value_scale,
            page_table,
            num_pages,
            block_indices,
            num_blocks,
            tail_key,
            tail_value,
            tail_len,
            sinks,
            scale,
            is_causal,
            active_pages_hint,
            window_left,
            window_right,
            check_target=not _is_fake_or_compiling(non_null_tensors),
        )
    if query.device.type == "meta" or query.shape[0] == 0:
        return (
            torch.empty_like(query, memory_format=torch.contiguous_format),
            torch.empty(query.shape[:3], device=query.device, dtype=torch.float32),
        )
    if not supports_rdna4_trellis_kv(query.device):
        raise ValueError(f"trellis_attention_decode requires an AMD RDNA4 GPU, got {query.device}")
    return run_trellis_kv_attention_rdna4(
        query,
        key_bitstreams,
        key_seeds,
        key_scale,
        value_bitstreams,
        value_seeds,
        value_scale,
        page_table,
        num_pages,
        block_indices=block_indices,
        num_blocks=num_blocks,
        tail_key=tail_key,
        tail_value=tail_value,
        tail_len=tail_len,
        sinks=sinks,
        scale=resolved_scale,
        is_causal=is_causal,
        active_pages_hint=active_pages_hint,
        window_left=window_left,
        window_right=window_right,
        key_bpw=int(key_bpw),
        value_bpw=int(value_bpw),
    )


@_trellis_attention_decode_op.register_fake
def _trellis_attention_decode_fake(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    active_pages_hint: int = 0,
    window_left: int = -1,
    window_right: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    non_null_tensors = tuple(
        t
        for t in (
            query,
            key_bitstreams,
            key_seeds,
            key_scale,
            value_bitstreams,
            value_seeds,
            value_scale,
            page_table,
            num_pages,
            block_indices,
            num_blocks,
            tail_key,
            tail_value,
            tail_len,
            sinks,
        )
        if t is not None
    )
    _reject_autograd(*non_null_tensors, operator="trellis_attention_decode")
    _validate_trellis_decode_inputs(
        query,
        key_bitstreams,
        key_seeds,
        key_scale,
        value_bitstreams,
        value_seeds,
        value_scale,
        page_table,
        num_pages,
        block_indices,
        num_blocks,
        tail_key,
        tail_value,
        tail_len,
        sinks,
        scale,
        is_causal,
        active_pages_hint,
        window_left,
        window_right,
        check_target=False,
    )
    return (
        torch.empty_like(query, memory_format=torch.contiguous_format),
        torch.empty(query.shape[:3], device=query.device, dtype=torch.float32),
    )


@torch.library.impl("piper_kernels::trellis_attention_decode", "Autograd")
def _trellis_attention_decode_autograd(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    active_pages_hint: int = 0,
    window_left: int = -1,
    window_right: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    non_null_tensors = tuple(
        t
        for t in (
            query,
            key_bitstreams,
            key_seeds,
            key_scale,
            value_bitstreams,
            value_seeds,
            value_scale,
            page_table,
            num_pages,
            block_indices,
            num_blocks,
            tail_key,
            tail_value,
            tail_len,
            sinks,
        )
        if t is not None
    )
    tensor_ids = tuple(id(t) for t in non_null_tensors)
    cached = _VALIDATED_TRELLIS_DECODE.get()
    if cached is not None and cached[0] == tensor_ids:
        with torch._C._AutoDispatchBelowAutograd():
            return torch.ops.piper_kernels.trellis_attention_decode.default(
                query,
                key_bitstreams,
                key_seeds,
                key_scale,
                value_bitstreams,
                value_seeds,
                value_scale,
                page_table,
                num_pages,
                block_indices,
                num_blocks,
                tail_key,
                tail_value,
                tail_len,
                sinks,
                scale,
                is_causal,
                active_pages_hint,
                window_left,
                window_right,
            )
    _reject_autograd(*non_null_tensors, operator="trellis_attention_decode")
    token = _TRELLIS_DECODE_AUTOGRAD_CHECKED.set(tensor_ids)
    try:
        with torch._C._AutoDispatchBelowAutograd():
            return torch.ops.piper_kernels.trellis_attention_decode.default(
                query,
                key_bitstreams,
                key_seeds,
                key_scale,
                value_bitstreams,
                value_seeds,
                value_scale,
                page_table,
                num_pages,
                block_indices,
                num_blocks,
                tail_key,
                tail_value,
                tail_len,
                sinks,
                scale,
                is_causal,
                active_pages_hint,
                window_left,
                window_right,
            )
    finally:
        _TRELLIS_DECODE_AUTOGRAD_CHECKED.reset(token)


for _view_key in ("Negative", "Conjugate"):
    torch.library.impl("piper_kernels::trellis_attention_decode", _view_key)(
        _reject_trellis_neg_or_conj_views
    )


@overload
def trellis_attention_decode(
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: Literal[False] = False,
    active_pages_hint: int = 0,
) -> torch.Tensor: ...


@overload
def trellis_attention_decode(
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: Literal[True],
    active_pages_hint: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def trellis_attention_decode(
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: bool = False,
    active_pages_hint: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def trellis_attention_decode(  # noqa: PLR0913
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: bool = False,
    active_pages_hint: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Attend grouped queries against a ``TrellisKVPagePool`` (dense paged or 4-token sparse).

    Supports dense paged decode (via ``page_table`` and ``num_pages``), 4-token micro-block
    sparse decode (via ``block_indices`` ``[B, K]`` or ``[B, Hkv, K]`` and ``num_blocks``
    ``[B]``, addressed physically when ``page_table is None`` or logically through
    ``page_table``), an optional unfrozen BF16/FP16 live tail (``tail_key``, ``tail_value``,
    ``tail_len``), causal/sliding windows, learned attention ``sinks`` (``[q_heads]``), and
    natural-log FP32 ``lse`` output (``return_lse=True``).
    """
    if not isinstance(pool, TrellisKVPagePool):
        raise TypeError(f"pool must be a TrellisKVPagePool, got {type(pool).__name__}")
    _require_bool(return_lse, name="return_lse")
    _require_bool(is_causal, name="is_causal")
    _require_int(
        active_pages_hint,
        name="active_pages_hint",
        minimum=0,
        maximum=_INT64_MAX,
        allow_symint=True,
    )
    resolved_left = _normalize_window_arg(window_left, name="window_left")
    resolved_right = _normalize_window_arg(window_right, name="window_right")
    _require_tensor(query, name="query")
    _require_tensors(
        (
            ("page_table", page_table),
            ("num_pages", num_pages),
            ("block_indices", block_indices),
            ("num_blocks", num_blocks),
            ("tail_key", tail_key),
            ("tail_value", tail_value),
            ("tail_len", tail_len),
            ("sinks", sinks),
        ),
        allow_none=True,
    )
    if query.ndim == 4 and query.shape[-1] != pool.head_dim:
        raise ValueError(
            f"query head_dim ({query.shape[-1]}) must match pool head_dim ({pool.head_dim})"
        )
    resolved_scale: float | None = (
        None
        if scale is None
        else validate_positive_finite_float(
            scale,
            "trellis_attention_decode scale must be finite and positive",
        )
    )
    pool_bufs = pool.buffers()
    non_null_tensors = tuple(
        t
        for t in (
            query,
            *pool_bufs,
            page_table,
            num_pages,
            block_indices,
            num_blocks,
            tail_key,
            tail_value,
            tail_len,
            sinks,
        )
        if t is not None
    )
    validated: tuple[_SymInt, _SymInt, float] | None = None
    if not _is_fake_or_compiling(non_null_tensors):
        _reject_autograd(*non_null_tensors, operator="trellis_attention_decode")
        validated = _validate_trellis_decode_inputs(
            query,
            *pool_bufs,
            page_table,
            num_pages,
            block_indices,
            num_blocks,
            tail_key,
            tail_value,
            tail_len,
            sinks,
            resolved_scale,
            is_causal,
            active_pages_hint,
            resolved_left,
            resolved_right,
            check_target=True,
        )
    with _prevalidated_trellis_decode(non_null_tensors, validated):
        output, lse = torch.ops.piper_kernels.trellis_attention_decode.default(
            query,
            *pool_bufs,
            page_table,
            num_pages,
            block_indices,
            num_blocks,
            tail_key,
            tail_value,
            tail_len,
            sinks,
            resolved_scale,
            is_causal,
            active_pages_hint,
            resolved_left,
            resolved_right,
        )
    if return_lse:
        return output, lse
    return output


__all__ = [
    "freeze_trellis_kv_pages_",
    "trellis_attention_decode",
]
