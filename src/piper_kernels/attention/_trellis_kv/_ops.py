"""PyTorch custom operators and boundary validation for Trellis V=1 L=11 KV page pools."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Literal, NoReturn, overload

import torch

from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.attention._validation import validate_attention_gate
from piper_kernels.ops import PreparedActivation
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._convrot.int8._quantization import validate_activation_scale

from ._overlap import _SymInt
from ._pool import (
    _INT64_MAX,
    _TRELLIS_POOL_FIELD_NAMES,
    TrellisKVPagePool,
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
    _validate_trellis_pool_tensors,
    supports_trellis_kv,
)
from .driver import freeze_trellis_kv_pages_driver, run_trellis_kv_attention_driver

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
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    page_ids: torch.Tensor,
    *,
    check_target: bool,
) -> tuple[_SymInt, _SymInt]:
    _require_tensors((("key", key), ("value", value), ("page_ids", page_ids)))
    if key.ndim != 4:
        raise ValueError(
            f"key must have shape [num_new, page_tokens, kv_heads, head_dim], "
            f"got {tuple(key.shape)}"
        )
    head_dim = key.shape[-1]
    _, kv_heads, page_tokens, key_bpw, value_bpw = _validate_trellis_pool_tensors(
        key_bitstreams,
        key_scale,
        value_bitstreams,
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
            key_scale,
            value_bitstreams,
            value_scale,
        ),
        device=device,
        kv_heads=kv_heads,
        head_dim=head_dim,
        tokens_per_slot=page_tokens,
        ids_name="page_ids",
    )
    if device.type not in ("cuda", "meta"):
        raise ValueError(
            f"freeze_trellis_kv_pages_ requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )
    if check_target and device.type == "cuda" and not supports_trellis_kv(device):
        raise ValueError(
            f"freeze_trellis_kv_pages_ requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )

    return key_bpw, value_bpw


@torch.library.custom_op(
    "piper_kernels::trellis_kv_freeze_pages_",
    mutates_args=(
        "key_bitstreams",
        "key_scale",
        "value_bitstreams",
        "value_scale",
    ),
)
def _trellis_kv_freeze_pages_op(
    key: torch.Tensor,
    value: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    page_ids: torch.Tensor,
) -> None:
    tensors = (
        key,
        value,
        key_bitstreams,
        key_scale,
        value_bitstreams,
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
    freeze_trellis_kv_pages_driver(
        key,
        value,
        page_ids,
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        key_bpw=int(key_bpw),
        value_bpw=int(value_bpw),
    )


@_trellis_kv_freeze_pages_op.register_fake
def _trellis_kv_freeze_pages_fake(
    key: torch.Tensor,
    value: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    page_ids: torch.Tensor,
) -> None:
    tensors = (
        key,
        value,
        key_bitstreams,
        key_scale,
        value_bitstreams,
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
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    page_ids: torch.Tensor,
) -> None:
    tensors = (
        key,
        value,
        key_bitstreams,
        key_scale,
        value_bitstreams,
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
        key: Unquantized keys of shape ``[num_new, page_tokens, kv_heads, head_dim]`` in
            ``float16`` or ``bfloat16`` on ``pool.device`` with contiguous head dimension.
        value: Unquantized values matching ``key`` in shape, dtype, and device.
        pool: Target ``TrellisKVPagePool`` whose four buffers are updated in place.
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


def _validate_sparse_blocks(  # noqa: PLR0912
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    *,
    device: torch.device,
    batch: _SymInt,
    kv_heads: _SymInt,
    seq_q: _SymInt,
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
    _validate_strided_tensor(
        num_blocks,
        name="num_blocks",
        device=device,
        dtype=torch.int32,
        dtype_label="int32",
    )
    if num_blocks.ndim == 1:
        if tuple(num_blocks.shape) != (batch,):
            raise ValueError(
                f"num_blocks must have shape ({batch},), got {tuple(num_blocks.shape)}"
            )
        if not num_blocks.is_contiguous():
            raise ValueError("num_blocks must be contiguous")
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
                "block_indices with 1-D num_blocks must have 2 dims [batch, max_blocks] or "
                f"3 dims [batch, kv_heads, max_blocks], got {tuple(block_indices.shape)}"
            )
    elif num_blocks.ndim == 2:
        if tuple(num_blocks.shape) != (batch, seq_q):
            raise ValueError(
                f"2-D num_blocks must have shape ({batch}, {seq_q}), got {tuple(num_blocks.shape)}"
            )
        if num_blocks.stride(-1) != 1:
            raise ValueError("2-D num_blocks last dimension must be contiguous")
        if block_indices.ndim == 3:
            if block_indices.shape[0] != batch or block_indices.shape[1] != seq_q:
                raise ValueError(
                    f"3-D per-query block_indices must have shape [{batch}, {seq_q}, max_blocks], "
                    f"got {tuple(block_indices.shape)}"
                )
        elif block_indices.ndim == 4:
            if (
                block_indices.shape[0] != batch
                or block_indices.shape[1] != seq_q
                or block_indices.shape[2] != kv_heads
            ):
                raise ValueError(
                    "4-D per-query block_indices must have shape "
                    f"[{batch}, {seq_q}, {kv_heads}, max_blocks], got {tuple(block_indices.shape)}"
                )
        else:
            raise ValueError(
                "block_indices with 2-D num_blocks must have 3 dims [batch, seq_q, max_blocks] or "
                f"4 dims [batch, seq_q, kv_heads, max_blocks], got {tuple(block_indices.shape)}"
            )
    else:
        raise ValueError(
            f"num_blocks must have 1 dim [batch] or 2 dims [batch, seq_q], "
            f"got {tuple(num_blocks.shape)}"
        )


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


def _validate_convrot_output_spec(
    convrot_group_size: _SymInt,
    convrot_input_scale: torch.Tensor | None,
    *,
    in_features: _SymInt,
    device: torch.device,
) -> int:
    if isinstance(convrot_group_size, bool) or not isinstance(
        convrot_group_size, (int, torch.SymInt)
    ):
        raise TypeError(
            f"convrot_group_size must be an integer, got {type(convrot_group_size).__name__}"
        )
    if convrot_group_size == 0:
        if convrot_input_scale is not None:
            raise ValueError("convrot_input_scale requires convrot_group_size > 0")
        return 0
    resolved_group_size = validate_group_size(int(convrot_group_size))
    if not isinstance(in_features, torch.SymInt) and in_features % resolved_group_size != 0:
        raise ValueError(
            f"trellis_attention_decode q_heads * head_dim ({in_features}) "
            f"must be divisible by group_size ({resolved_group_size})"
        )
    if convrot_input_scale is not None:
        validate_activation_scale(convrot_input_scale, device)
    return resolved_group_size


def _validate_prepare_for_weight(
    prepare_for: torch.Tensor,
    *,
    query: torch.Tensor,
) -> tuple[int, torch.Tensor | None]:
    """Validate optional 2-D ``o_proj`` weight and return ``(convrot_group_size, input_scale)``."""
    if not isinstance(prepare_for, torch.Tensor):
        raise TypeError(
            f"prepare_for must be a torch.Tensor or None, got {type(prepare_for).__name__}"
        )
    if prepare_for.ndim != 2:
        raise ValueError(
            f"trellis_attention_decode prepare_for weight must be 2-D [out_features, in_features], "
            f"got {tuple(prepare_for.shape)}"
        )
    if prepare_for.device != query.device:
        raise ValueError(
            f"trellis_attention_decode prepare_for weight must share device {query.device}, "
            f"got {prepare_for.device}"
        )
    if prepare_for.dtype is not query.dtype:
        raise ValueError(
            f"trellis_attention_decode prepare_for weight dtype ({prepare_for.dtype}) "
            f"must match query dtype ({query.dtype})"
        )
    in_features = query.shape[2] * query.shape[3]
    if prepare_for.shape[1] != in_features:
        raise ValueError(
            f"trellis_attention_decode prepare_for weight in_features ({prepare_for.shape[1]}) "
            f"must match q_heads * head_dim ({in_features})"
        )
    if isinstance(prepare_for, QuantizedWeight):
        if not isinstance(prepare_for, (ConvRotInt8Tensor, ConvRotTrellisTensor)):
            raise TypeError(
                "trellis_attention_decode prepare_for does not support quantized weight type "
                f"{type(prepare_for).__name__}"
            )
        prepare_for._validate_storage_for_export()
        if isinstance(prepare_for, ConvRotInt8Tensor):
            _reject_autograd(
                prepare_for.scale,
                prepare_for.act_per_tensor_scale,
                operator="trellis_attention_decode",
            )
            return int(prepare_for.group_size), prepare_for.act_per_tensor_scale
        _reject_autograd(
            prepare_for.scale,
            prepare_for.block_scales,
            operator="trellis_attention_decode",
        )
        return int(prepare_for.group_size), None
    if prepare_for.layout is not torch.strided:
        raise ValueError("trellis_attention_decode prepare_for weight must use strided layout")
    _reject_autograd(prepare_for, operator="trellis_attention_decode")
    return 0, None


def _validate_sparse_tail(
    sparse_tail: bool,
    *,
    block_indices: torch.Tensor | None,
    num_pages: torch.Tensor | None,
    tail_key: torch.Tensor | None,
) -> None:
    _require_bool(sparse_tail, name="sparse_tail")
    if not sparse_tail:
        return
    if block_indices is None:
        raise ValueError("sparse_tail=True requires sparse mode (block_indices and num_blocks)")
    if num_pages is None:
        raise ValueError("sparse_tail=True requires num_pages to define the frozen-page boundary")
    if tail_key is None:
        raise ValueError("sparse_tail=True requires tail_key, tail_value, and tail_len")


def _validate_trellis_decode_inputs(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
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
    query_offsets: torch.Tensor | None,
    query_offset_scalar: _SymInt,
    attn_gate: torch.Tensor | None = None,
    convrot_group_size: _SymInt = 0,
    convrot_input_scale: torch.Tensor | None = None,
    sparse_tail: bool = False,
    *,
    check_target: bool,
) -> tuple[_SymInt, _SymInt, float]:
    _require_tensor(query, name="query")
    if query.ndim != 4:
        raise ValueError(
            f"query must have 4 dims [batch, seq_q, q_heads, head_dim], got {tuple(query.shape)}"
        )
    head_dim = query.shape[-1]
    _, kv_heads, _, key_bpw, value_bpw = _validate_trellis_pool_tensors(
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        head_dim=head_dim,
        check_disjoint=False,
    )
    device = key_bitstreams.device
    batch = _validate_decode_query(query, device=device, kv_heads=kv_heads, head_dim=head_dim)
    seq_q = query.shape[1]
    _validate_page_table(page_table, device=device, batch=batch)
    _validate_sparse_blocks(
        block_indices,
        num_blocks,
        device=device,
        batch=batch,
        kv_heads=kv_heads,
        seq_q=seq_q,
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
    _validate_sinks(sinks, device=device, q_heads=query.shape[2])
    validate_attention_gate(
        "trellis_attention_decode",
        attn_gate,
        batch=batch,
        sequence=seq_q,
        heads=query.shape[2],
        head_dim=head_dim,
        device=device,
        check_autograd=False,
    )
    _validate_convrot_output_spec(
        convrot_group_size,
        convrot_input_scale,
        in_features=query.shape[2] * head_dim,
        device=device,
    )

    resolved_scale = (
        float(query.shape[-1]) ** -0.5
        if scale is None
        else validate_positive_finite_float(
            scale,
            "trellis_attention_decode scale must be finite and positive",
        )
    )
    _require_bool(is_causal, name="is_causal")
    _validate_sparse_tail(
        sparse_tail,
        block_indices=block_indices,
        num_pages=num_pages,
        tail_key=tail_key,
    )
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
    _require_int(
        query_offset_scalar,
        name="query_offset",
        minimum=-1,
        maximum=_INT64_MAX,
        allow_symint=True,
    )
    has_scalar_offset = (
        True if isinstance(query_offset_scalar, torch.SymInt) else query_offset_scalar >= 0
    )
    if query_offsets is not None:
        if has_scalar_offset:
            raise ValueError("query_offsets and query_offset_scalar must not both be set")
        _validate_int32_1d(query_offsets, name="query_offset", device=device, length=batch)
    if (query_offsets is not None or has_scalar_offset) and block_indices is None:
        raise ValueError(
            "query_offset is only supported in sparse mode (when block_indices is provided)"
        )

    if device.type not in ("cuda", "meta"):
        raise ValueError(
            f"trellis_attention_decode requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )
    if check_target and device.type == "cuda" and not supports_trellis_kv(device):
        raise ValueError(
            f"trellis_attention_decode requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )
    return key_bpw, value_bpw, resolved_scale


def _alloc_decode_outputs(
    query: torch.Tensor,
    convrot_group_size: _SymInt,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate empty ``(output_or_qdata, lse, qscale)`` buffers for meta/fake/batch-0 paths."""
    lse = torch.empty(query.shape[:3], device=query.device, dtype=torch.float32)
    if convrot_group_size > 0:
        return (
            torch.empty(
                (query.shape[0], query.shape[1], query.shape[2] * query.shape[3]),
                device=query.device,
                dtype=torch.int8,
            ),
            lse,
            torch.empty(query.shape[:2], device=query.device, dtype=torch.float32),
        )
    return (
        torch.empty_like(query, memory_format=torch.contiguous_format),
        lse,
        torch.empty((0,), device=query.device, dtype=torch.float32),
    )


def _collect_non_null_tensors(*tensors: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
    return tuple(t for t in tensors if t is not None)


@torch.library.custom_op("piper_kernels::trellis_attention_decode", mutates_args=())
def _trellis_attention_decode_op(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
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
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: int = -1,
    attn_gate: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
    sparse_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    non_null_tensors = _collect_non_null_tensors(
        query,
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        page_table,
        num_pages,
        block_indices,
        num_blocks,
        tail_key,
        tail_value,
        tail_len,
        sinks,
        query_offsets,
        attn_gate,
        convrot_input_scale,
    )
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
            key_scale,
            value_bitstreams,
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
            query_offsets,
            query_offset_scalar,
            attn_gate,
            convrot_group_size,
            convrot_input_scale,
            sparse_tail,
            check_target=not _is_fake_or_compiling(non_null_tensors),
        )
    if query.device.type == "meta" or query.shape[0] == 0:
        return _alloc_decode_outputs(query, convrot_group_size)
    return run_trellis_kv_attention_driver(
        query,
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        page_table,
        num_pages,
        block_indices=block_indices,
        num_blocks=num_blocks,
        tail_key=tail_key,
        tail_value=tail_value,
        tail_len=tail_len,
        sinks=sinks,
        attn_gate=attn_gate,
        scale=resolved_scale,
        is_causal=is_causal,
        active_pages_hint=active_pages_hint,
        window_left=window_left,
        window_right=window_right,
        query_offsets=query_offsets,
        query_offset_scalar=query_offset_scalar,
        convrot_group_size=convrot_group_size,
        convrot_input_scale=convrot_input_scale,
        sparse_tail=sparse_tail,
        key_bpw=int(key_bpw),
        value_bpw=int(value_bpw),
    )


@_trellis_attention_decode_op.register_fake
def _trellis_attention_decode_fake(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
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
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: int = -1,
    attn_gate: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
    sparse_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    non_null_tensors = _collect_non_null_tensors(
        query,
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        page_table,
        num_pages,
        block_indices,
        num_blocks,
        tail_key,
        tail_value,
        tail_len,
        sinks,
        query_offsets,
        attn_gate,
        convrot_input_scale,
    )
    _reject_autograd(*non_null_tensors, operator="trellis_attention_decode")
    _validate_trellis_decode_inputs(
        query,
        key_bitstreams,
        key_scale,
        value_bitstreams,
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
        query_offsets,
        query_offset_scalar,
        attn_gate,
        convrot_group_size,
        convrot_input_scale,
        sparse_tail,
        check_target=False,
    )
    return _alloc_decode_outputs(query, convrot_group_size)


@torch.library.impl("piper_kernels::trellis_attention_decode", "Autograd")
def _trellis_attention_decode_autograd(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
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
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: int = -1,
    attn_gate: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
    sparse_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    non_null_tensors = _collect_non_null_tensors(
        query,
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        page_table,
        num_pages,
        block_indices,
        num_blocks,
        tail_key,
        tail_value,
        tail_len,
        sinks,
        query_offsets,
        attn_gate,
        convrot_input_scale,
    )
    tensor_ids = tuple(id(t) for t in non_null_tensors)
    cached = _VALIDATED_TRELLIS_DECODE.get()
    if cached is not None and cached[0] == tensor_ids:
        with torch._C._AutoDispatchBelowAutograd():
            return torch.ops.piper_kernels.trellis_attention_decode.default(
                query,
                key_bitstreams,
                key_scale,
                value_bitstreams,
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
                query_offsets,
                query_offset_scalar,
                attn_gate,
                convrot_group_size,
                convrot_input_scale,
                sparse_tail,
            )
    _reject_autograd(*non_null_tensors, operator="trellis_attention_decode")
    token = _TRELLIS_DECODE_AUTOGRAD_CHECKED.set(tensor_ids)
    try:
        with torch._C._AutoDispatchBelowAutograd():
            return torch.ops.piper_kernels.trellis_attention_decode.default(
                query,
                key_bitstreams,
                key_scale,
                value_bitstreams,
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
                query_offsets,
                query_offset_scalar,
                attn_gate,
                convrot_group_size,
                convrot_input_scale,
                sparse_tail,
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
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: Literal[False] = False,
    active_pages_hint: int = 0,
    query_offset: int | torch.Tensor | None = None,
    prepare_for: None = None,
    sparse_tail: bool = False,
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
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: Literal[True],
    active_pages_hint: int = 0,
    query_offset: int | torch.Tensor | None = None,
    prepare_for: None = None,
    sparse_tail: bool = False,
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
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: Literal[False] = False,
    active_pages_hint: int = 0,
    query_offset: int | torch.Tensor | None = None,
    prepare_for: torch.Tensor,
    sparse_tail: bool = False,
) -> PreparedActivation: ...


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
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: Literal[True],
    active_pages_hint: int = 0,
    query_offset: int | torch.Tensor | None = None,
    prepare_for: torch.Tensor,
    sparse_tail: bool = False,
) -> tuple[PreparedActivation, torch.Tensor]: ...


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
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: bool = False,
    active_pages_hint: int = 0,
    query_offset: int | torch.Tensor | None = None,
    prepare_for: torch.Tensor | None = None,
    sparse_tail: bool = False,
) -> torch.Tensor | PreparedActivation | tuple[torch.Tensor | PreparedActivation, torch.Tensor]: ...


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
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    return_lse: bool = False,
    active_pages_hint: int = 0,
    query_offset: int | torch.Tensor | None = None,
    prepare_for: torch.Tensor | None = None,
    sparse_tail: bool = False,
) -> torch.Tensor | PreparedActivation | tuple[torch.Tensor | PreparedActivation, torch.Tensor]:
    """Attend grouped queries against a ``TrellisKVPagePool`` (dense paged or 4-token sparse).

    Expects token-major ``query`` ``[B, Q, Hq, D]`` and returns ``output`` ``[B, Q, Hq, D]``
    (plus natural-log FP32 ``lse`` ``[B, Q, Hq]`` when ``return_lse=True``). Supports dense
    paged decode (via ``page_table`` and ``num_pages``), 4-token micro-block sparse decode
    (shared-across-queries via ``block_indices`` ``[B, K]`` / ``[B, Hkv, K]`` and
    ``num_blocks`` ``[B]``, or per-query via ``block_indices`` ``[B, Q, K]`` /
    ``[B, Q, Hkv, K]`` and ``num_blocks`` ``[B, Q]``, addressed physically when
    ``page_table is None`` or logically through ``page_table``), optional logical-position
    ``query_offset`` (``int`` or ``int32[B]``) for causal/window masking inside selected
    sparse blocks, an optional unfrozen token-major BF16/FP16 live tail (``tail_key`` /
    ``tail_value`` ``[B, T, Hkv, D]``, ``tail_len`` ``[B]``), optional exact sparse tail
    masking (``sparse_tail=True``, requiring sparse mode + ``num_pages`` + live tail so
    frozen pages only attend ``block_id < active_pages * (page_tokens // 4)`` and complete
    4-token tail blocks only attend when selected in ``block_indices``, while trailing
    open-group ``0..3`` tail tokens remain visible within causal/window bounds),
    causal/sliding windows, learned attention ``sinks`` (``[Hq]``), and an optional
    post-sink sigmoid output gate ``attn_gate`` (strided FP16/BF16/FP32 ``[B, Q, Hq, 1]``
    or ``[B, Q, Hq, D]``).

    When ``prepare_for`` is given a 2-D output projection weight (``ConvRotInt8Tensor``,
    ``ConvRotTrellisTensor``, or dense floating-point ``[out_features, Hq * D]`` matching
    ``query.dtype`` and ``query.device``), fuses ConvRot INT8 rotation/quantization directly
    into the Split-KV reduction epilogue and returns a
    :class:`~piper_kernels.ops.PreparedActivation` ready for
    :func:`~piper_kernels.ops.linear` (or ``(prepared, lse)`` when
    ``return_lse=True``).
    """
    if not isinstance(pool, TrellisKVPagePool):
        raise TypeError(f"pool must be a TrellisKVPagePool, got {type(pool).__name__}")
    _require_bool(return_lse, name="return_lse")
    _require_bool(is_causal, name="is_causal")
    _require_bool(sparse_tail, name="sparse_tail")
    _require_int(
        active_pages_hint,
        name="active_pages_hint",
        minimum=0,
        maximum=_INT64_MAX,
        allow_symint=True,
    )
    resolved_left = _normalize_window_arg(window_left, name="window_left")
    resolved_right = _normalize_window_arg(window_right, name="window_right")
    q_offsets: torch.Tensor | None = None
    q_offset_scalar: _SymInt = -1
    if isinstance(query_offset, torch.Tensor):
        q_offsets = query_offset
    elif query_offset is not None:
        q_offset_scalar = _require_int(
            query_offset,
            name="query_offset",
            minimum=0,
            maximum=_INT64_MAX,
            allow_symint=True,
        )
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
            ("query_offset", q_offsets),
            ("attn_gate", attn_gate),
        ),
        allow_none=True,
    )
    if query.ndim == 4 and query.shape[-1] != pool.head_dim:
        raise ValueError(
            f"query head_dim ({query.shape[-1]}) must match pool head_dim ({pool.head_dim})"
        )
    convrot_group_size = 0
    convrot_input_scale: torch.Tensor | None = None
    if prepare_for is not None:
        if query.ndim != 4:
            raise ValueError(
                "query must have 4 dims [batch, seq_q, q_heads, head_dim], "
                f"got {tuple(query.shape)}"
            )
        convrot_group_size, convrot_input_scale = _validate_prepare_for_weight(
            prepare_for, query=query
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
    non_null_tensors = _collect_non_null_tensors(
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
        q_offsets,
        attn_gate,
        convrot_input_scale,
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
            q_offsets,
            q_offset_scalar,
            attn_gate,
            convrot_group_size,
            convrot_input_scale,
            sparse_tail,
            check_target=True,
        )
    with _prevalidated_trellis_decode(non_null_tensors, validated):
        output, lse, qscale = torch.ops.piper_kernels.trellis_attention_decode.default(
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
            q_offsets,
            q_offset_scalar,
            attn_gate,
            convrot_group_size,
            convrot_input_scale,
            sparse_tail,
        )
    result: torch.Tensor | PreparedActivation
    if prepare_for is not None:
        leading_shape = (query.shape[0], query.shape[1])
        in_features = query.shape[2] * query.shape[3]
        if convrot_group_size > 0:
            result = PreparedActivation(
                format="convrot_int8",
                data=output,
                logical_dtype=query.dtype,
                leading_shape=leading_shape,
                in_features=in_features,
                scale=qscale,
                group_size=convrot_group_size,
                input_scale_source=convrot_input_scale,
            )
        else:
            result = PreparedActivation(
                format="dense",
                data=output.reshape(query.shape[0], query.shape[1], in_features),
                logical_dtype=query.dtype,
                leading_shape=leading_shape,
                in_features=in_features,
            )
    else:
        result = output
    if return_lse:
        return result, lse
    return result


__all__ = [
    "freeze_trellis_kv_pages_",
    "trellis_attention_decode",
]
