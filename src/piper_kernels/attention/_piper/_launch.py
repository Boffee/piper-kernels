"""Shared host Triton launchers wrapped in ``device_context`` for Unified K64 Piper Attention."""

# Triton JIT launcher kwargs (num_warps, num_stages, llvm_fn_attrs) are outside Python signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

from collections.abc import Callable

import torch
import triton

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import select_block_grid
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.qk_quantization.int8.sage import (
    dispatch as qk_quantization,
)
from piper_kernels.attention._kernels.qk_quantization.int8.sage import (
    kernels as qk_quantization_kernels,
)

from .contracts import (
    MEAN_ROUTING,
    TILE_ROWS,
    MinmaxScorePlan,
    PreparedAttentionOperands,
    value_storage_shape,
)
from .kernels import (
    SELECTOR_TILE,
    SINGLE_LOAD_BLOCK_SIZES,
    piper_quantize_value_per_tile_kernel,
    sparse_piper_block_summary_kernel,
    sparse_piper_minmax_scores_kernel,
    sparse_piper_quantize_query_with_summary_kernel,
    sparse_piper_scatter_force_block_bits_kernel,
    sparse_piper_single_load_radix_select_packed_routes_kernel,
    sparse_piper_tiled_radix_select_packed_routes_kernel,
)
from .validation import normalize_shared_force_blocks, valid_block_rows

_DEFAULT_SCORE_PLAN = MinmaxScorePlan(32, 64, 16)

type LaunchPreparationKernels = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, float, PreparedAttentionOperands],
    None,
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


def _launch_triton_fused_qk(
    query: torch.Tensor,
    key: torch.Tensor,
    scale: float,
    operands: PreparedAttentionOperands,
    *,
    num_warps: int,
) -> None:
    """Launch fused Q/K quantization + min/max summary Triton kernels."""
    assert operands.query_summary is not None
    assert operands.key_summary is not None
    assert operands.key_aux is not None
    heads = query.shape[1]
    kv_heads = key.shape[1]
    head_dim = query.shape[-1]
    sequence_length = operands.logical_sequence_length
    storage_sequence_length = operands.key.shape[2]
    blocks = storage_sequence_length // TILE_ROWS
    block_lengths = operands.block_lengths
    lengths_or_placeholder = block_lengths if block_lengths is not None else operands.key_scale
    query_grid, query_heads_inner = select_block_grid(query, blocks)
    key_grid, key_heads_inner = select_block_grid(key, blocks)
    fence_opts = lds_only_fence_options(query.device)
    with device_context(query.device):
        sparse_piper_quantize_query_with_summary_kernel[query_grid](
            query,
            operands.query,
            operands.query_scale,
            operands.query_summary,
            lengths_or_placeholder,
            sequence_length,
            storage_sequence_length,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            heads,
            query_heads_inner,
            scale,
            mask_block_lengths=block_lengths is not None,
            head_dim=head_dim,
            block_m=TILE_ROWS,
            num_warps=num_warps,
            **fence_opts,
        )
        qk_quantization_kernels.sage_quantize_key_tile_centered_per_block_kernel[key_grid](
            key,
            operands.key,
            operands.key_scale,
            operands.key_center,
            operands.key_center_scale,
            lengths_or_placeholder,
            sequence_length,
            storage_sequence_length,
            blocks,
            key.stride(0),
            key.stride(1),
            key.stride(2),
            operands.key.stride(0),
            operands.key.stride(1),
            operands.key.stride(2),
            operands.key_scale.stride(0),
            operands.key_scale.stride(1),
            kv_heads,
            key_heads_inner,
            mask_block_lengths=block_lengths is not None,
            head_dim=head_dim,
            block_n=TILE_ROWS,
            key_summary_ptr=operands.key_summary,
            key_aux_ptr=operands.key_aux,
            sparse_key_blocks=operands.sparse_key_blocks,
            emit_summaries=True,
            num_warps=num_warps,
            **fence_opts,
        )


def _launch_triton_value(
    combined_value: torch.Tensor,
    operands: PreparedAttentionOperands,
) -> None:
    """Launch per-K64-tile Triton V mean-centering and 5-D packing kernel."""
    _batch, kv_heads, logical_sequence_length, head_dim = combined_value.shape
    tile_count = operands.value_mean.shape[2]
    block_lengths = operands.block_lengths
    value_grid, value_heads_inner = select_block_grid(combined_value, tile_count)
    with device_context(combined_value.device):
        piper_quantize_value_per_tile_kernel[value_grid](
            combined_value,
            operands.value_mean,
            operands.value_scale_multiplier,
            operands.value,
            block_lengths if block_lengths is not None else operands.value_scale_multiplier,
            logical_sequence_length,
            combined_value.stride(0),
            combined_value.stride(1),
            combined_value.stride(2),
            kv_heads,
            value_heads_inner,
            head_dim=head_dim,
            block_n=TILE_ROWS,
            mask_block_lengths=block_lengths is not None,
            num_warps=4,
            **lds_only_fence_options(combined_value.device),
        )


def prepare_sparse_piper_operands(
    query: torch.Tensor,
    scale: float,
    *,
    sparse_key_blocks: int,
    combined_key: torch.Tensor,
    combined_value: torch.Tensor,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    emit_summaries: bool = False,
    launch_kernels: LaunchPreparationKernels | None = None,
    fused_qk_num_warps: int = 4,
) -> PreparedAttentionOperands:
    """Allocate Unified K64 storage once and dispatch backend quantization kernels."""
    batch, kv_heads, logical_sequence_length, head_dim = combined_key.shape
    heads = query.shape[1]
    query_logical_sequence_length = query.shape[2]
    query_tile_count = (query_logical_sequence_length + TILE_ROWS - 1) // TILE_ROWS
    query_storage_sequence_length = query_tile_count * TILE_ROWS
    tile_count = (logical_sequence_length + TILE_ROWS - 1) // TILE_ROWS
    storage_sequence_length = tile_count * TILE_ROWS

    if launch_kernels is None and not emit_summaries and batch > 0 and tile_count > 0:
        if block_lengths is not None:
            valid_rows = valid_block_rows(block_lengths).reshape(-1)
            valid_rows = valid_rows[None, None, :, None]
            query = torch.where(valid_rows, query, 0)
        query_int8, query_scale = qk_quantization.prepare_query(
            query,
            scale,
            storage_query_length=query_storage_sequence_length,
        )
        key_int8, key_scale, key_center, key_center_scale = (
            qk_quantization.prepare_tile_centered_key(
                combined_key,
                storage_key_length=storage_sequence_length,
                block_lengths=block_lengths,
            )
        )
        query_summary = key_summary = key_aux = None
    else:
        query_int8 = torch.empty(
            (batch, heads, query_storage_sequence_length, head_dim),
            device=query.device,
            dtype=torch.int8,
        )
        query_scale = torch.empty(
            (batch, heads, query_storage_sequence_length),
            device=query.device,
            dtype=torch.float32,
        )
        key_int8 = torch.empty(
            (batch, kv_heads, storage_sequence_length, head_dim),
            device=combined_key.device,
            dtype=torch.int8,
        )
        key_scale = torch.empty(
            (batch, kv_heads, storage_sequence_length),
            device=combined_key.device,
            dtype=torch.float32,
        )
        key_center = torch.empty(
            (batch, kv_heads, tile_count, 2, head_dim),
            device=combined_key.device,
            dtype=torch.int8,
        )
        key_center_scale = torch.empty(
            (batch, kv_heads, tile_count, 2),
            device=combined_key.device,
            dtype=torch.float32,
        )
        query_summary = (
            torch.empty(
                (batch, heads, query_tile_count, head_dim),
                device=query.device,
                dtype=torch.float32,
            )
            if emit_summaries
            else None
        )
        key_summary = (
            torch.empty(
                (batch, kv_heads, sparse_key_blocks, head_dim),
                device=combined_key.device,
                dtype=torch.float32,
            )
            if emit_summaries
            else None
        )
        key_aux = torch.empty_like(key_summary) if key_summary is not None else None

    value_int8 = torch.empty(
        value_storage_shape(batch, kv_heads, storage_sequence_length, head_dim),
        device=combined_value.device,
        dtype=torch.int8,
    )
    value_scale_multiplier = torch.empty(
        (batch, kv_heads, storage_sequence_length),
        device=combined_value.device,
        dtype=torch.float32,
    )
    value_mean = torch.empty(
        (batch, kv_heads, tile_count, head_dim),
        device=combined_value.device,
        dtype=torch.bfloat16,
    )
    operands = PreparedAttentionOperands(
        key=key_int8,
        value=value_int8,
        key_scale=key_scale,
        key_center=key_center,
        key_center_scale=key_center_scale,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        query=query_int8,
        query_scale=query_scale,
        block_lengths=block_lengths,
        sparse_key_blocks=sparse_key_blocks,
        sparse_query_blocks=sparse_query_blocks,
        logical_sequence_length=logical_sequence_length,
        query_summary=query_summary,
        key_summary=key_summary,
        key_aux=key_aux,
        query_logical_sequence_length=(
            query_logical_sequence_length
            if query_logical_sequence_length != logical_sequence_length
            else None
        ),
    )
    if launch_kernels is not None:
        if batch > 0 and (tile_count > 0 or query_tile_count > 0):
            launch_kernels(query, combined_key, combined_value, scale, operands)
        return operands
    if emit_summaries and batch > 0 and tile_count > 0:
        _launch_triton_fused_qk(query, combined_key, scale, operands, num_warps=fused_qk_num_warps)
    if combined_value.numel() > 0 and tile_count > 0:
        _launch_triton_value(combined_value, operands)
    return operands


__all__ = [
    "LaunchPreparationKernels",
    "build_force_block_bitmask",
    "minmax_scores",
    "prepare_sparse_piper_operands",
    "select_single_load_block_k",
    "sequence_block_summaries",
    "tiled_radix_select_packed_routes",
]
