"""Shared host Triton launchers wrapped in ``device_context`` for Unified K64 Piper Attention."""

# Triton JIT launcher kwargs (num_warps, num_stages, llvm_fn_attrs) are outside Python signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import triton

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import select_block_grid
from piper_kernels._triton.runtime import device_context

from .contracts import (
    MEAN_ROUTING,
    TILE_ROWS,
    MinmaxScorePlan,
    PreparedKeyOperands,
    PreparedQueryOperands,
    PreparedValueOperands,
    QKPrepInputs,
    padded_sequence_length,
    unpack_qk_prep_inputs,
    value_storage_shape,
)
from .kernels import (
    SELECTOR_TILE,
    SINGLE_LOAD_BLOCK_SIZES,
    piper_prepare_key_kernel,
    piper_prepare_query_kernel,
    piper_prepare_value_kernel,
    sparse_piper_block_summary_kernel,
    sparse_piper_minmax_scores_kernel,
    sparse_piper_scatter_force_block_bits_kernel,
    sparse_piper_single_load_radix_select_packed_routes_kernel,
    sparse_piper_tiled_radix_select_packed_routes_kernel,
)
from .validation import normalize_shared_force_blocks, validate_qk_prep_inputs

_DEFAULT_SCORE_PLAN = MinmaxScorePlan(32, 64, 16)

type LaunchQueryPrepFn = Callable[
    [
        torch.Tensor,
        float,
        PreparedQueryOperands,
        torch.Tensor | None,
        torch.Tensor | None,
        QKPrepInputs | None,
        bool,
    ],
    None,
]
type LaunchKeyPrepFn = Callable[
    [
        torch.Tensor,
        PreparedKeyOperands,
        torch.Tensor | None,
        int,
        QKPrepInputs | None,
        bool,
    ],
    None,
]
type LaunchValuePrepFn = Callable[
    [torch.Tensor, PreparedValueOperands, torch.Tensor | None, int], None
]


def select_single_load_block_k(sparse_key_blocks: int) -> int | None:
    """Choose a power-of-two single-load radix width when rows fit without spilling."""
    for block_k in SINGLE_LOAD_BLOCK_SIZES:
        if sparse_key_blocks <= block_k:
            return block_k
    return None


def build_force_block_bitmask(
    ids: torch.Tensor,
    counts: torch.Tensor,
    sparse_key_blocks: int,
) -> torch.Tensor:
    """Pack active IDs; membership is shared by every batch and query head."""
    ids, counts = normalize_shared_force_blocks(ids, counts)
    with device_context(ids.device):
        mask = torch.zeros(
            (ids.shape[0], triton.cdiv(sparse_key_blocks, 32)),
            dtype=torch.int32,
            device=ids.device,
        )
        if ids.numel():
            sparse_piper_scatter_force_block_bits_kernel[(triton.cdiv(ids.numel(), 256),)](
                ids,
                counts,
                mask,
                ids.shape[1],
                mask.shape[1],
                ids.shape[0],
                256,  # pyright: ignore[reportArgumentType]
            )
    return mask


def tiled_radix_select_packed_routes(
    scores: torch.Tensor,
    routes: torch.Tensor,
    head_keep_blocks: torch.Tensor,
    route_head_offsets: torch.Tensor,
    *,
    query_block_offset: int,
    force_block_mask: torch.Tensor | None = None,
) -> None:
    """Write exact stable FP32 top-k routes directly into packed UINT16 storage."""
    if scores.ndim != 4 or scores.stride(-1) != 1 or scores.dtype != torch.float32:
        raise ValueError("tiled radix selection requires rank-four FP32 scores with dense keys")
    if routes.ndim != 3 or routes.dtype != torch.uint16 or not routes.is_contiguous():
        raise ValueError(
            "packed tiled radix selection requires contiguous rank-three uint16 routes"
        )
    if (
        head_keep_blocks.ndim != 1
        or head_keep_blocks.shape[0] != scores.shape[1]
        or head_keep_blocks.dtype != torch.int32
        or head_keep_blocks.device != routes.device
        or not head_keep_blocks.is_contiguous()
    ):
        raise ValueError("tiled head keep blocks must be a contiguous device int32 head vector")
    if (
        route_head_offsets.shape != (scores.shape[1] + 1,)
        or route_head_offsets.dtype != torch.int32
        or route_head_offsets.device != routes.device
        or not route_head_offsets.is_contiguous()
    ):
        raise ValueError("packed tiled route head offsets must be a contiguous device int32 vector")
    if scores.device != routes.device or scores.device.type != "cuda":
        raise ValueError("tiled scores and routes must share a CUDA device")
    if not 0 <= query_block_offset <= routes.shape[1] - scores.shape[2]:
        raise ValueError("tiled query range must fit the packed route output")
    if routes.shape[0] != scores.shape[0]:
        raise ValueError("tiled scores and packed routes must share the batch dimension")
    batch, heads, query_blocks, sparse_key_blocks = scores.shape
    if force_block_mask is not None and (
        force_block_mask.shape != (routes.shape[1], triton.cdiv(sparse_key_blocks, 32))
        or force_block_mask.dtype is not torch.int32
        or force_block_mask.device != scores.device
        or not force_block_mask.is_contiguous()
    ):
        raise ValueError("forced membership must use contiguous INT32 [query_blocks,key_words]")
    common_args = (
        scores,
        routes,
        head_keep_blocks,
        route_head_offsets,
        head_keep_blocks if force_block_mask is None else force_block_mask,
        sparse_key_blocks,
        query_block_offset,
        scores.stride(0),
        scores.stride(1),
        scores.stride(2),
        routes.stride(0),
        routes.stride(1),
        routes.stride(2),
        0 if force_block_mask is None else force_block_mask.stride(0),
    )
    has_force = force_block_mask is not None
    single_load_block_k = select_single_load_block_k(sparse_key_blocks)
    fence_opts = lds_only_fence_options(scores.device)
    with device_context(scores.device):
        if single_load_block_k is not None:
            sparse_piper_single_load_radix_select_packed_routes_kernel[
                (query_blocks, heads, batch)
            ](
                *common_args,
                block_k=single_load_block_k,
                has_force=has_force,
                num_warps=4,
                num_stages=1,
                **fence_opts,
            )
        else:
            sparse_piper_tiled_radix_select_packed_routes_kernel[(query_blocks, heads, batch)](
                *common_args,
                selector_tile=SELECTOR_TILE,
                has_force=has_force,
                num_warps=4,
                num_stages=1,
                **fence_opts,
            )


def minmax_scores(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    *,
    score_scale: float | None = None,
    plan: MinmaxScorePlan = _DEFAULT_SCORE_PLAN,
) -> torch.Tensor:
    """Contract validated D128/D256 summaries into one contiguous FP32 score tensor."""
    batch, heads, query_blocks, head_dim = query_summary.shape
    key_blocks = key_primary.shape[2]
    output = query_summary.new_empty((batch, heads, query_blocks, key_blocks))
    with device_context(query_summary.device):
        sparse_piper_minmax_scores_kernel[
            (
                triton.cdiv(query_blocks, plan.block_m),
                triton.cdiv(key_blocks, plan.block_n),
                batch * heads,
            )
        ](
            query_summary,
            key_primary,
            key_aux,
            output,
            query_blocks,
            key_blocks,
            heads,
            heads // key_primary.shape[1],
            *query_summary.stride()[:3],
            *key_primary.stride()[:3],
            *key_aux.stride()[:3],
            1.0 if score_scale is None else score_scale,
            has_score_scale=score_scale is not None,
            head_dim=head_dim,
            block_m=plan.block_m,
            block_n=plan.block_n,
            block_k=plan.block_k,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
            **lds_only_fence_options(query_summary.device),
        )
    return output


def sequence_block_summaries(
    query: torch.Tensor,
    key: torch.Tensor,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Summarize validated compact or valid-front padded Q/K blocks on GPU."""
    batch, heads, query_rows, head_dim = query.shape
    key_rows = key.shape[2]
    query_blocks = (query_rows + TILE_ROWS - 1) // TILE_ROWS
    key_blocks = (key_rows + TILE_ROWS - 1) // TILE_ROWS
    query_summary = torch.empty(
        (batch, heads, query_blocks, head_dim),
        device=query.device,
        dtype=torch.float32,
    )
    key_primary = torch.empty(
        (batch, key.shape[1], key_blocks, head_dim),
        device=key.device,
        dtype=torch.float32,
    )
    mean_pool_summary = routing_mode == MEAN_ROUTING
    key_aux = (
        torch.empty((batch, key.shape[1], 0, head_dim), device=key.device, dtype=torch.float32)
        if mean_pool_summary
        else torch.empty_like(key_primary)
    )

    fence_opts = lds_only_fence_options(query.device)
    with device_context(query.device):

        def launch(
            sequence: torch.Tensor,
            primary: torch.Tensor,
            aux: torch.Tensor,
            *,
            is_query: bool,
        ) -> None:
            logical_rows = sequence.shape[2]
            logical_blocks = (logical_rows + TILE_ROWS - 1) // TILE_ROWS
            grid, heads_inner = select_block_grid(sequence, logical_blocks)
            sparse_piper_block_summary_kernel[grid](
                sequence,
                primary,
                aux,
                sequence if block_lengths is None else block_lengths,
                logical_block_count=logical_blocks,
                logical_row_count=logical_rows,
                stride_ib=sequence.stride(0),
                stride_ih=sequence.stride(1),
                stride_il=TILE_ROWS * sequence.stride(2),
                stride_ir=sequence.stride(2),
                heads=sequence.shape[1],
                heads_inner=heads_inner,
                block_rows=TILE_ROWS,
                head_dim=head_dim,
                query_summary=is_query,
                mean_pool_summary=mean_pool_summary,
                mask_block_lengths=block_lengths is not None,
                mask_ragged_tail=block_lengths is None and logical_rows % TILE_ROWS != 0,
                num_warps=4,
                num_stages=1,
                **fence_opts,
            )

        launch(query, query_summary, query_summary, is_query=True)
        launch(key, key_primary, key_aux, is_query=False)
        return query_summary, key_primary, key_aux


def _launch_triton_query(
    query: torch.Tensor,
    scale: float,
    operands: PreparedQueryOperands,
    query_summary: torch.Tensor | None,
    block_lengths: torch.Tensor | None,
    transform: QKPrepInputs | None = None,
    mean_pool_summary: bool = False,
    *,
    dense_block_m: int = TILE_ROWS,
    num_warps: int,
) -> None:
    """Launch unified Triton per-token Q quantization with optional norm, RoPE, and summary."""
    _batch, heads, logical_length, head_dim = query.shape
    storage_length = operands.data.shape[2]
    emit_summaries = query_summary is not None
    eff_mean_pool = emit_summaries and mean_pool_summary
    block_m = TILE_ROWS if emit_summaries else dense_block_m
    tiles = storage_length // block_m
    query_grid, query_heads_inner = select_block_grid(query, tiles)
    (
        norm_weight,
        cos,
        sin,
        norm_eps,
        rotary_dim,
        has_norm,
        has_norm_weight,
        has_rope,
        partial_rope,
    ) = unpack_qk_prep_inputs(transform, head_dim)
    with device_context(query.device):
        piper_prepare_query_kernel[query_grid](
            query,
            operands.data,
            operands.scale,
            query_summary if query_summary is not None else operands.scale,
            block_lengths if block_lengths is not None else operands.scale,
            norm_weight,
            cos,
            sin,
            logical_length,
            storage_length,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            heads,
            query_heads_inner,
            float(scale),
            norm_eps,
            rotary_dim,
            head_dim=head_dim,
            block_m=block_m,
            tile_rows=TILE_ROWS,
            emit_summaries=emit_summaries,
            mean_pool_summary=eff_mean_pool,
            mask_block_lengths=block_lengths is not None,
            has_norm=has_norm,
            has_norm_weight=has_norm_weight,
            has_rope=has_rope,
            partial_rope=partial_rope,
            num_warps=num_warps,
            **lds_only_fence_options(query.device),
        )


def _launch_triton_key(
    key: torch.Tensor,
    operands: PreparedKeyOperands,
    block_lengths: torch.Tensor | None,
    global_block_offset: int = 0,
    transform: QKPrepInputs | None = None,
    mean_pool_summary: bool = False,
    *,
    num_warps: int,
) -> None:
    """Launch unified Triton K64-centered K quantization with optional norm, RoPE, and summaries."""
    _batch, kv_heads, chunk_logical_length, head_dim = key.shape
    chunk_tiles = padded_sequence_length(chunk_logical_length) // TILE_ROWS
    total_storage_length = operands.key.shape[2]
    total_tiles = total_storage_length // TILE_ROWS
    emit_summaries = operands.key_summary is not None
    eff_mean_pool = emit_summaries and mean_pool_summary
    key_grid, key_heads_inner = select_block_grid(key, chunk_tiles)
    (
        norm_weight,
        cos,
        sin,
        norm_eps,
        rotary_dim,
        has_norm,
        has_norm_weight,
        has_rope,
        partial_rope,
    ) = unpack_qk_prep_inputs(transform, head_dim)
    with device_context(key.device):
        piper_prepare_key_kernel[key_grid](
            key,
            operands.key,
            operands.key_scale,
            operands.key_center,
            operands.key_center_scale,
            operands.key_summary if operands.key_summary is not None else operands.key_scale,
            operands.key_aux
            if (operands.key_aux is not None and not eff_mean_pool)
            else operands.key_scale,
            block_lengths if block_lengths is not None else operands.key_scale,
            norm_weight,
            cos,
            sin,
            chunk_logical_length,
            total_storage_length,
            total_tiles,
            operands.sparse_key_blocks,
            global_block_offset,
            key.stride(0),
            key.stride(1),
            key.stride(2),
            kv_heads,
            key_heads_inner,
            norm_eps,
            rotary_dim,
            head_dim=head_dim,
            block_n=TILE_ROWS,
            emit_summaries=emit_summaries,
            mean_pool_summary=eff_mean_pool,
            mask_block_lengths=block_lengths is not None,
            has_norm=has_norm,
            has_norm_weight=has_norm_weight,
            has_rope=has_rope,
            partial_rope=partial_rope,
            num_warps=num_warps,
            **lds_only_fence_options(key.device),
        )


def _launch_triton_value(
    value: torch.Tensor,
    operands: PreparedValueOperands,
    block_lengths: torch.Tensor | None,
    global_block_offset: int = 0,
) -> None:
    """Launch per-K64-tile Triton V mean-centering and 5-D packing kernel."""
    _batch, kv_heads, chunk_logical_length, head_dim = value.shape
    chunk_tiles = padded_sequence_length(chunk_logical_length) // TILE_ROWS
    total_tiles = operands.value_mean.shape[2]
    value_grid, value_heads_inner = select_block_grid(value, chunk_tiles)
    with device_context(value.device):
        piper_prepare_value_kernel[value_grid](
            value,
            operands.value_mean,
            operands.value_scale_multiplier,
            operands.value,
            block_lengths if block_lengths is not None else operands.value_scale_multiplier,
            chunk_logical_length,
            total_tiles,
            global_block_offset,
            value.stride(0),
            value.stride(1),
            value.stride(2),
            kv_heads,
            value_heads_inner,
            head_dim=head_dim,
            block_n=TILE_ROWS,
            mask_block_lengths=block_lengths is not None,
            num_warps=4,
            **lds_only_fence_options(value.device),
        )


def prepare_query_operand(
    query: torch.Tensor,
    scale: float,
    *,
    global_block_offset: int = 0,
    block_lengths: torch.Tensor | None = None,
    emit_summaries: bool = False,
    mean_pool_summary: bool = False,
    launch_query: LaunchQueryPrepFn | None = None,
    prep_block_size: int = TILE_ROWS,
    prep_num_warps: int = 4,
    transform: QKPrepInputs | None = None,
) -> PreparedQueryOperands:
    """Allocate Unified K64 Q storage and quantize one BHSD query tensor (or Q chunk)."""
    if global_block_offset < 0:
        raise ValueError(f"global_block_offset must be non-negative, got {global_block_offset}")
    batch, heads, logical_length, head_dim = query.shape
    resolved_transform = validate_qk_prep_inputs(
        transform,
        head_dim=head_dim,
        logical_sequence_length=logical_length,
        device=query.device,
    )
    storage_length = padded_sequence_length(logical_length)
    tile_count = storage_length // TILE_ROWS
    chunk_block_lengths = block_lengths
    if block_lengths is not None:
        required_blocks = global_block_offset + tile_count
        if block_lengths.numel() < required_blocks:
            raise ValueError(
                "block_lengths must cover global_block_offset + tile_count "
                f"({required_blocks}), got {block_lengths.numel()}"
            )
        chunk_block_lengths = block_lengths[global_block_offset:required_blocks]
    query_int8 = torch.empty(
        (batch, heads, storage_length, head_dim),
        device=query.device,
        dtype=torch.int8,
    )
    query_scale = torch.empty(
        (batch, heads, storage_length),
        device=query.device,
        dtype=torch.float32,
    )
    query_summary = (
        torch.empty(
            (batch, heads, tile_count, head_dim),
            device=query.device,
            dtype=torch.float32,
        )
        if emit_summaries
        else None
    )
    operands = PreparedQueryOperands(
        data=query_int8,
        scale=query_scale,
        routes=None,
        global_block_offset=global_block_offset,
        route_counts=None,
        logical_sequence_length=None if block_lengths is not None else logical_length,
        query_summary=query_summary,
    )
    if batch > 0 and heads > 0 and tile_count > 0:
        eff_mean_pool = emit_summaries and mean_pool_summary
        if launch_query is not None:
            launch_query(
                query,
                scale,
                operands,
                query_summary,
                chunk_block_lengths,
                resolved_transform,
                eff_mean_pool,
            )
        else:
            _launch_triton_query(
                query,
                scale,
                operands,
                query_summary,
                chunk_block_lengths,
                resolved_transform,
                eff_mean_pool,
                dense_block_m=prep_block_size,
                num_warps=prep_num_warps,
            )
    return operands


def _check_nonneg_int(value: int, message: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{message}, got {value}")


def _check_buffers(
    device: torch.device,
    specs: Sequence[tuple[str, torch.Tensor | None, tuple[int, ...], torch.dtype]],
) -> None:
    for name, tensor, expected_shape, dtype in specs:
        if (
            tensor is None
            or tensor.shape != expected_shape
            or tensor.dtype is not dtype
            or tensor.device != device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be contiguous {dtype} of shape {expected_shape} on {device}"
            )


def _validate_kv_block_lengths(
    block_lengths: torch.Tensor | None, required_blocks: int, device: torch.device, kind: str
) -> None:
    if block_lengths is not None and (
        block_lengths.numel() < required_blocks
        or block_lengths.device != device
        or block_lengths.dtype is not torch.int32
        or not block_lengths.is_contiguous()
    ):
        raise ValueError(
            f"block_lengths must cover {kind} tile count ({required_blocks}) "
            f"as contiguous INT32 on {device}"
        )


def _validate_kv_chunk_offset(
    global_block_offset: int,
    chunk_logical_length: int,
    total_tiles: int,
    total_logical_length: int,
    name: str,
    *,
    has_block_lengths: bool = False,
) -> None:
    chunk_tiles = padded_sequence_length(chunk_logical_length) // TILE_ROWS
    if global_block_offset + chunk_tiles > total_tiles:
        raise ValueError(
            f"{name} chunk blocks [{global_block_offset}:{global_block_offset + chunk_tiles}] "
            f"exceed out tile count ({total_tiles})"
        )
    if has_block_lengths:
        return
    if global_block_offset * TILE_ROWS + chunk_logical_length > total_logical_length:
        raise ValueError(
            f"{name} chunk rows exceed out logical_sequence_length ({total_logical_length})"
        )
    if chunk_logical_length % TILE_ROWS != 0 and global_block_offset + chunk_tiles < total_tiles:
        raise ValueError(
            f"interior {name} chunk must be K{TILE_ROWS}-aligned, got {chunk_logical_length}"
        )


def allocate_key_operands(
    *,
    batch: int,
    kv_heads: int,
    logical_sequence_length: int,
    head_dim: int,
    device: torch.device,
    sparse_key_blocks: int = 0,
    block_lengths: torch.Tensor | None = None,
    emit_summaries: bool = False,
    mean_pool_summary: bool = False,
) -> PreparedKeyOperands:
    """Allocate full-sequence Unified K64 K storage (and optional routing summaries)."""
    _check_nonneg_int(sparse_key_blocks, "sparse_key_blocks must be a non-negative integer")
    storage_len = padded_sequence_length(logical_sequence_length)
    tiles = storage_len // TILE_ROWS
    if emit_summaries and sparse_key_blocks > tiles:
        raise ValueError(
            f"sparse_key_blocks ({sparse_key_blocks}) cannot exceed key tile count ({tiles})"
        )
    _validate_kv_block_lengths(block_lengths, tiles, device, "key")
    bh = (batch, kv_heads)
    summary = (
        torch.empty((*bh, sparse_key_blocks, head_dim), device=device, dtype=torch.float32)
        if emit_summaries
        else None
    )
    return PreparedKeyOperands(
        key=torch.empty((*bh, storage_len, head_dim), device=device, dtype=torch.int8),
        key_scale=torch.empty((*bh, storage_len), device=device, dtype=torch.float32),
        key_center=torch.empty((*bh, tiles, 2, head_dim), device=device, dtype=torch.int8),
        key_center_scale=torch.empty((*bh, tiles, 2), device=device, dtype=torch.float32),
        logical_sequence_length=logical_sequence_length,
        block_lengths=block_lengths,
        sparse_key_blocks=sparse_key_blocks,
        key_summary=summary,
        key_aux=(
            (summary[:, :, :0] if mean_pool_summary else torch.empty_like(summary))
            if summary is not None
            else None
        ),
    )


def allocate_value_operands(
    *,
    batch: int,
    kv_heads: int,
    logical_sequence_length: int,
    head_dim: int,
    device: torch.device,
    block_lengths: torch.Tensor | None = None,
) -> PreparedValueOperands:
    """Allocate full-sequence 5-D tile-packed V64 storage and BF16 per-tile means."""
    storage_len = padded_sequence_length(logical_sequence_length)
    tiles = storage_len // TILE_ROWS
    _validate_kv_block_lengths(block_lengths, tiles, device, "value")
    bh = (batch, kv_heads)
    v_shape = value_storage_shape(batch, kv_heads, storage_len, head_dim)
    return PreparedValueOperands(
        value=torch.empty(v_shape, device=device, dtype=torch.int8),
        value_scale_multiplier=torch.empty((*bh, storage_len), device=device, dtype=torch.float32),
        value_mean=torch.empty((*bh, tiles, head_dim), device=device, dtype=torch.bfloat16),
        logical_sequence_length=logical_sequence_length,
        block_lengths=block_lengths,
    )


def _validate_key_out(
    key: torch.Tensor,
    out: PreparedKeyOperands,
    global_block_offset: int,
    emit_summaries: bool,
    mean_pool_summary: bool,
) -> None:
    batch, kv_heads, logical_length, head_dim = key.shape
    if out.key.ndim != 4 or out.key.shape[2] % TILE_ROWS != 0:
        raise ValueError("preallocated out.key must be 4-D with K64-aligned storage length")
    total_storage = out.key.shape[2]
    total_tiles = total_storage // TILE_ROWS
    if emit_summaries and out.key_summary is None:
        raise ValueError("preallocated key out lacks key_summary storage for emit_summaries=True")
    bh = (batch, kv_heads)
    specs: list[tuple[str, torch.Tensor | None, tuple[int, ...], torch.dtype]] = [
        ("out.key", out.key, (*bh, total_storage, head_dim), torch.int8),
        ("out.key_scale", out.key_scale, (*bh, total_storage), torch.float32),
        ("out.key_center", out.key_center, (*bh, total_tiles, 2, head_dim), torch.int8),
        ("out.key_center_scale", out.key_center_scale, (*bh, total_tiles, 2), torch.float32),
    ]
    if out.key_summary is not None:
        if not 0 <= out.sparse_key_blocks <= total_tiles:
            raise ValueError(
                f"preallocated out.sparse_key_blocks ({out.sparse_key_blocks}) "
                f"must be in [0, {total_tiles}]"
            )
        exp_sum = (*bh, out.sparse_key_blocks, head_dim)
        specs.append(("out.key_summary", out.key_summary, exp_sum, torch.float32))
        if not mean_pool_summary:
            specs.append(("out.key_aux", out.key_aux, exp_sum, torch.float32))
    _check_buffers(key.device, specs)
    _validate_kv_chunk_offset(
        global_block_offset,
        logical_length,
        total_tiles,
        out.logical_sequence_length,
        "key",
        has_block_lengths=out.block_lengths is not None,
    )


def _validate_value_out(
    value: torch.Tensor, out: PreparedValueOperands, global_block_offset: int
) -> None:
    batch, kv_heads, logical_length, head_dim = value.shape
    if out.value_mean.ndim != 4:
        raise ValueError("preallocated out.value_mean must be 4-D")
    total_tiles = out.value_mean.shape[2]
    total_storage = total_tiles * TILE_ROWS
    v_shape = value_storage_shape(batch, kv_heads, total_storage, head_dim)
    _check_buffers(
        value.device,
        (
            (
                "out.value_mean",
                out.value_mean,
                (batch, kv_heads, total_tiles, head_dim),
                torch.bfloat16,
            ),
            ("out.value", out.value, v_shape, torch.int8),
            (
                "out.value_scale_multiplier",
                out.value_scale_multiplier,
                (batch, kv_heads, total_storage),
                torch.float32,
            ),
        ),
    )
    _validate_kv_chunk_offset(
        global_block_offset,
        logical_length,
        total_tiles,
        out.logical_sequence_length,
        "value",
        has_block_lengths=out.block_lengths is not None,
    )


def prepare_key_operand(
    key: torch.Tensor,
    *,
    sparse_key_blocks: int = 0,
    block_lengths: torch.Tensor | None = None,
    emit_summaries: bool = False,
    mean_pool_summary: bool = False,
    out: PreparedKeyOperands | None = None,
    global_block_offset: int = 0,
    launch_key: LaunchKeyPrepFn | None = None,
    prep_num_warps: int = 4,
    transform: QKPrepInputs | None = None,
) -> PreparedKeyOperands:
    """Allocate (or reuse ``out``) Unified K64 K storage and quantize one BHSD key tensor/chunk."""
    _check_nonneg_int(global_block_offset, "global_block_offset must be non-negative")
    batch, kv_heads, logical_length, head_dim = key.shape
    resolved_transform = validate_qk_prep_inputs(
        transform, head_dim=head_dim, logical_sequence_length=logical_length, device=key.device
    )
    chunk_tiles = padded_sequence_length(logical_length) // TILE_ROWS
    if out is None:
        if global_block_offset != 0:
            raise ValueError("global_block_offset requires preallocated out")
        operands = allocate_key_operands(
            batch=batch,
            kv_heads=kv_heads,
            logical_sequence_length=logical_length,
            head_dim=head_dim,
            device=key.device,
            sparse_key_blocks=sparse_key_blocks,
            block_lengths=block_lengths,
            emit_summaries=emit_summaries,
            mean_pool_summary=mean_pool_summary,
        )
        eff_block_lengths = block_lengths
    else:
        _validate_key_out(key, out, global_block_offset, emit_summaries, mean_pool_summary)
        operands = out
        eff_block_lengths = out.block_lengths if block_lengths is None else block_lengths
        _validate_kv_block_lengths(
            eff_block_lengths, global_block_offset + chunk_tiles, key.device, "key"
        )
    if batch > 0 and kv_heads > 0 and chunk_tiles > 0:
        eff_mean_pool = (operands.key_summary is not None) and mean_pool_summary
        launch_args = (
            key,
            operands,
            eff_block_lengths,
            global_block_offset,
            resolved_transform,
            eff_mean_pool,
        )
        if launch_key is not None:
            launch_key(*launch_args)
        else:
            _launch_triton_key(*launch_args, num_warps=prep_num_warps)
    return operands


def prepare_value_operand(
    value: torch.Tensor,
    *,
    block_lengths: torch.Tensor | None = None,
    out: PreparedValueOperands | None = None,
    global_block_offset: int = 0,
    launch_value: LaunchValuePrepFn | None = None,
) -> PreparedValueOperands:
    """Allocate (or reuse ``out``) 5-D V64 storage and quantize one BHSD value tensor/chunk."""
    _check_nonneg_int(global_block_offset, "global_block_offset must be non-negative")
    batch, kv_heads, logical_length, head_dim = value.shape
    chunk_tiles = padded_sequence_length(logical_length) // TILE_ROWS
    if out is None:
        if global_block_offset != 0:
            raise ValueError("global_block_offset requires preallocated out")
        operands = allocate_value_operands(
            batch=batch,
            kv_heads=kv_heads,
            logical_sequence_length=logical_length,
            head_dim=head_dim,
            device=value.device,
            block_lengths=block_lengths,
        )
        eff_block_lengths = block_lengths
    else:
        _validate_value_out(value, out, global_block_offset)
        operands = out
        eff_block_lengths = out.block_lengths if block_lengths is None else block_lengths
        _validate_kv_block_lengths(
            eff_block_lengths, global_block_offset + chunk_tiles, value.device, "value"
        )
    if batch > 0 and kv_heads > 0 and chunk_tiles > 0:
        (launch_value or _launch_triton_value)(
            value, operands, eff_block_lengths, global_block_offset
        )
    return operands


__all__ = [
    "LaunchKeyPrepFn",
    "LaunchQueryPrepFn",
    "LaunchValuePrepFn",
    "allocate_key_operands",
    "allocate_value_operands",
    "build_force_block_bitmask",
    "minmax_scores",
    "prepare_key_operand",
    "prepare_query_operand",
    "prepare_value_operand",
    "select_single_load_block_k",
    "sequence_block_summaries",
    "tiled_radix_select_packed_routes",
]
