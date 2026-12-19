"""Public API, ``torch.library.custom_op``, and ``register_fake`` for Trellis V=1 L=11 KV pools."""

from __future__ import annotations

from typing import Literal, NoReturn, overload

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._validation import (
    INT64_MAX,
    PrevalidationSlot,
    is_fake_or_compiling,
    reject_autograd,
    validate_positive_finite_float,
)
from piper_kernels.weights._convrot._prepare import (
    validate_prepare_for_weight,
    wrap_prepared_activation,
)

from ._overlap import _SymInt
from ._pool import TrellisKVPagePool
from .dispatch import (
    alloc_attention_outputs,
    freeze_trellis_kv_pages_dispatch,
    run_trellis_kv_attention_dispatch,
)
from .validation import (
    normalize_window_arg,
    require_bool,
    require_int,
    require_tensor,
    require_tensors,
    validate_trellis_attention_inputs,
    validate_trellis_freeze_before_mutating,
)

_PREVALIDATED_TRELLIS_FREEZE: PrevalidationSlot[tuple[_SymInt, _SymInt]] = PrevalidationSlot(
    "trellis_kv_freeze_pages_validated_state"
)
_PREVALIDATED_TRELLIS_ATTENTION: PrevalidationSlot[tuple[_SymInt, _SymInt, float]] = (
    PrevalidationSlot("trellis_kv_attention_validated_state")
)


def _reject_trellis_neg_or_conj_views(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("operators on TrellisKVPagePool must not use negated or conjugated views")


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
    cached = _PREVALIDATED_TRELLIS_FREEZE.consume(tensors)
    if cached is not None:
        key_bpw, value_bpw = cached
    else:
        reject_autograd(*tensors, operator="freeze_trellis_kv_pages_")
        key_bpw, value_bpw = validate_trellis_freeze_before_mutating(
            *tensors,
            check_target=not is_fake_or_compiling(tensors),
        )
    if key.device.type == "meta" or key.shape[0] == 0 or key_bitstreams.shape[0] == 0:
        return
    freeze_trellis_kv_pages_dispatch(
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
    reject_autograd(*tensors, operator="freeze_trellis_kv_pages_")
    validate_trellis_freeze_before_mutating(*tensors, check_target=False)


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
    if _PREVALIDATED_TRELLIS_FREEZE.matches(tensors):
        with torch._C._AutoDispatchBelowAutograd():
            torch.ops.piper_kernels.trellis_kv_freeze_pages_.default(*tensors)
        return
    reject_autograd(*tensors, operator="freeze_trellis_kv_pages_")
    rates = (
        None
        if is_fake_or_compiling(tensors)
        else validate_trellis_freeze_before_mutating(*tensors, check_target=True)
    )
    with _PREVALIDATED_TRELLIS_FREEZE.bind(tensors, rates), torch._C._AutoDispatchBelowAutograd():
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
    require_tensors((("key", key), ("value", value), ("page_ids", page_ids)))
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
    rates: tuple[_SymInt, _SymInt] | None = None
    if not is_fake_or_compiling(tensors):
        reject_autograd(*tensors, operator="freeze_trellis_kv_pages_")
        rates = validate_trellis_freeze_before_mutating(*tensors, check_target=True)
    with _PREVALIDATED_TRELLIS_FREEZE.bind(tensors, rates):
        torch.ops.piper_kernels.trellis_kv_freeze_pages_.default(*tensors)


@torch.library.custom_op("piper_kernels::trellis_attention", mutates_args=())
def _trellis_attention_op(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    block_tokens: int = 1,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: int = -1,
    attn_gate: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tensors = (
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
    cached = _PREVALIDATED_TRELLIS_ATTENTION.consume(tensors)
    if cached is not None:
        key_bpw, value_bpw, resolved_scale = cached
    else:
        reject_autograd(*tensors, operator="trellis_attention")
        key_bpw, value_bpw, resolved_scale = validate_trellis_attention_inputs(
            query,
            key_bitstreams,
            key_scale,
            value_bitstreams,
            value_scale,
            page_table,
            num_pages,
            block_indices,
            num_blocks,
            block_tokens,
            tail_key,
            tail_value,
            tail_len,
            sinks,
            scale,
            is_causal,
            window_left,
            window_right,
            query_offsets,
            query_offset_scalar,
            attn_gate,
            convrot_group_size,
            convrot_input_scale,
            check_target=not is_fake_or_compiling(tensors),
        )
    if query.device.type == "meta" or query.shape[0] == 0:
        return alloc_attention_outputs(query, is_convrot=bool(convrot_group_size > 0))
    return run_trellis_kv_attention_dispatch(
        query,
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        page_table,
        num_pages,
        block_indices=block_indices,
        num_blocks=num_blocks,
        block_tokens=int(block_tokens),
        tail_key=tail_key,
        tail_value=tail_value,
        tail_len=tail_len,
        sinks=sinks,
        attn_gate=attn_gate,
        scale=resolved_scale,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        query_offsets=query_offsets,
        query_offset_scalar=query_offset_scalar,
        convrot_group_size=convrot_group_size,
        convrot_input_scale=convrot_input_scale,
        key_bpw=int(key_bpw),
        value_bpw=int(value_bpw),
    )


@_trellis_attention_op.register_fake
def _trellis_attention_fake(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    block_tokens: int = 1,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: int = -1,
    attn_gate: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tensors = (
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
    reject_autograd(*tensors, operator="trellis_attention")
    validate_trellis_attention_inputs(
        query,
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        page_table,
        num_pages,
        block_indices,
        num_blocks,
        block_tokens,
        tail_key,
        tail_value,
        tail_len,
        sinks,
        scale,
        is_causal,
        window_left,
        window_right,
        query_offsets,
        query_offset_scalar,
        attn_gate,
        convrot_group_size,
        convrot_input_scale,
        check_target=False,
    )
    return alloc_attention_outputs(query, is_convrot=bool(convrot_group_size > 0))


@torch.library.impl("piper_kernels::trellis_attention", "Autograd")
def _trellis_attention_autograd(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    block_tokens: int = 1,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: int = -1,
    attn_gate: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    op_args = (
        query,
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        page_table,
        num_pages,
        block_indices,
        num_blocks,
        block_tokens,
        tail_key,
        tail_value,
        tail_len,
        sinks,
        scale,
        is_causal,
        window_left,
        window_right,
        query_offsets,
        query_offset_scalar,
        attn_gate,
        convrot_group_size,
        convrot_input_scale,
    )
    tensors = (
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
    if _PREVALIDATED_TRELLIS_ATTENTION.matches(tensors):
        with torch._C._AutoDispatchBelowAutograd():
            return torch.ops.piper_kernels.trellis_attention.default(*op_args)
    reject_autograd(*tensors, operator="trellis_attention")
    validated = (
        None
        if is_fake_or_compiling(tensors)
        else validate_trellis_attention_inputs(*op_args, check_target=True)
    )
    with (
        _PREVALIDATED_TRELLIS_ATTENTION.bind(tensors, validated),
        torch._C._AutoDispatchBelowAutograd(),
    ):
        return torch.ops.piper_kernels.trellis_attention.default(*op_args)


for _view_key in ("Negative", "Conjugate"):
    torch.library.impl("piper_kernels::trellis_attention", _view_key)(
        _reject_trellis_neg_or_conj_views
    )


@overload
def trellis_attention(
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    block_tokens: int = 1,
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
    query_offset: int | torch.Tensor | None = None,
    prepare_for: None = None,
) -> torch.Tensor: ...


@overload
def trellis_attention(
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    block_tokens: int = 1,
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
    query_offset: int | torch.Tensor | None = None,
    prepare_for: None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def trellis_attention(
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    block_tokens: int = 1,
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
    query_offset: int | torch.Tensor | None = None,
    prepare_for: torch.Tensor,
) -> PreparedActivation: ...


@overload
def trellis_attention(
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    block_tokens: int = 1,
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
    query_offset: int | torch.Tensor | None = None,
    prepare_for: torch.Tensor,
) -> tuple[PreparedActivation, torch.Tensor]: ...


@overload
def trellis_attention(
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    block_tokens: int = 1,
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
    query_offset: int | torch.Tensor | None = None,
    prepare_for: torch.Tensor | None = None,
) -> torch.Tensor | PreparedActivation | tuple[torch.Tensor | PreparedActivation, torch.Tensor]: ...


def trellis_attention(  # noqa: PLR0913
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    block_tokens: int = 1,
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
    query_offset: int | torch.Tensor | None = None,
    prepare_for: torch.Tensor | None = None,
) -> torch.Tensor | PreparedActivation | tuple[torch.Tensor | PreparedActivation, torch.Tensor]:
    """Attend grouped queries against a ``TrellisKVPagePool`` (dense paged or block-sparse).

    Expects token-major ``query`` ``[B, Q, Hq, D]`` and returns ``output`` ``[B, Q, Hq, D]``
    (plus natural-log FP32 ``lse`` ``[B, Q, Hq]`` when ``return_lse=True``). Supports dense
    paged attention (via ``page_table`` and ``num_pages``), block-sparse attention with
    power-of-2 ``block_tokens`` in ``{1, 2, 4, 8, 16, 32}`` dividing ``pool.page_tokens``
    (default ``1``; ``block_indices`` ``[B, Q_or_1, K]`` head-shared or
    ``[B, Q_or_1, Hkv_or_1, K]`` per-KV-head, optional ``num_blocks`` ``[B, Q_or_1]`` or
    ``None`` to scan all ``K`` entries skipping ``-1``; addressed physically when
    ``page_table is None`` or logically through ``page_table``), optional logical-position
    ``query_offset`` (``int`` or ``int32[B]``) for causal/window masking inside selected
    sparse blocks, an optional unfrozen token-major BF16/FP16 live tail (``tail_key`` /
    ``tail_value`` ``[B, T, Hkv, D]``, ``tail_len`` ``[B]``; combining sparse mode with a
    live tail requires ``num_pages`` so frozen pages only attend
    ``block_id < active_pages * (page_tokens // block_tokens)``, complete ``block_tokens``
    tail blocks attend only when selected in ``block_indices``, and trailing open-group
    ``0..block_tokens-1`` tail tokens remain visible within causal/window bounds),
    causal/sliding windows, learned attention ``sinks`` (``[Hq]``), and an optional
    post-sink sigmoid output gate ``attn_gate`` (strided FP16/BF16/FP32 ``[B, Q, Hq, 1]``
    or ``[B, Q, Hq, D]``).

    When ``prepare_for`` is given a 2-D output projection weight (``ConvRotInt8Tensor``,
    ``ConvRotTrellisTensor``, or unquantized floating-point ``[out_features, Hq * D]`` matching
    ``query.dtype`` and ``query.device``), fuses ConvRot INT8 rotation/quantization directly
    into the Split-KV reduction epilogue and returns a
    :class:`~piper_kernels.ops.PreparedActivation` ready for
    :func:`~piper_kernels.ops.linear` (or ``(prepared, lse)`` when
    ``return_lse=True``).
    """
    if not isinstance(pool, TrellisKVPagePool):
        raise TypeError(f"pool must be a TrellisKVPagePool, got {type(pool).__name__}")
    require_bool(return_lse, name="return_lse")
    require_bool(is_causal, name="is_causal")
    require_int(block_tokens, name="block_tokens", minimum=1, maximum=32, allow_symint=True)
    resolved_left = normalize_window_arg(window_left, name="window_left")
    resolved_right = normalize_window_arg(window_right, name="window_right")
    q_offsets: torch.Tensor | None = None
    q_offset_scalar: _SymInt = -1
    if isinstance(query_offset, torch.Tensor):
        q_offsets = query_offset
    elif query_offset is not None:
        q_offset_scalar = require_int(
            query_offset,
            name="query_offset",
            minimum=0,
            maximum=INT64_MAX,
            allow_symint=True,
        )
    require_tensor(query, name="query")
    require_tensors(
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
        convrot_group_size, convrot_input_scale = validate_prepare_for_weight(
            prepare_for,
            operator="trellis_attention",
            device=query.device,
            dtype=query.dtype,
            in_features=query.shape[2] * query.shape[3],
            expected_in_features_label="q_heads * head_dim",
            dtype_label="query",
        )
    resolved_scale: float | None = (
        None
        if scale is None
        else validate_positive_finite_float(
            scale,
            "trellis_attention scale must be finite and positive",
        )
    )
    pool_bufs = pool.buffers()
    tensors = (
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
    if not is_fake_or_compiling(tensors):
        reject_autograd(*tensors, operator="trellis_attention")
        validated = validate_trellis_attention_inputs(
            query,
            *pool_bufs,
            page_table,
            num_pages,
            block_indices,
            num_blocks,
            block_tokens,
            tail_key,
            tail_value,
            tail_len,
            sinks,
            resolved_scale,
            is_causal,
            resolved_left,
            resolved_right,
            q_offsets,
            q_offset_scalar,
            attn_gate,
            convrot_group_size,
            convrot_input_scale,
            check_target=True,
            scalars_validated=True,
        )
    with _PREVALIDATED_TRELLIS_ATTENTION.bind(tensors, validated):
        output, lse, qscale = torch.ops.piper_kernels.trellis_attention.default(
            query,
            *pool_bufs,
            page_table,
            num_pages,
            block_indices,
            num_blocks,
            block_tokens,
            tail_key,
            tail_value,
            tail_len,
            sinks,
            resolved_scale,
            is_causal,
            resolved_left,
            resolved_right,
            q_offsets,
            q_offset_scalar,
            attn_gate,
            convrot_group_size,
            convrot_input_scale,
        )
    result: torch.Tensor | PreparedActivation
    if prepare_for is not None:
        leading_shape = (query.shape[0], query.shape[1])
        in_features = query.shape[2] * query.shape[3]
        result = wrap_prepared_activation(
            output
            if convrot_group_size > 0
            else output.reshape(query.shape[0], query.shape[1], in_features),
            logical_dtype=query.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            group_size=convrot_group_size,
            scale=qscale,
            input_scale_source=convrot_input_scale,
        )
    else:
        result = output
    if return_lse:
        return result, lse
    return result


__all__ = [
    "freeze_trellis_kv_pages_",
    "trellis_attention",
]
