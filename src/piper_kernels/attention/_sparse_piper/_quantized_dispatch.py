"""Internal sparse Piper orchestration for already-quantized operands."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS

from . import _backend
from ._budget import _resolve_route_layout, _ResolvedRouteLayout
from ._contracts import (
    LaunchAttention,
    _SparsePiperRatioProfile,
    normalize_per_query_routes,
    validate_force_blocks,
    validate_output_dtype,
    validate_routing_mode,
)
from ._prepared import (
    _prepare_sparse_piper_context_from_quantized,
    _prepare_sparse_piper_query_from_quantized,
    _PreparedSparsePiperAttention,
    _PreparedSparsePiperContext,
)
from ._routing import (
    packed_routes_and_coarse_from_summaries,
    packed_routes_from_summaries,
)
from .coarse import _coarse_blocks_from_summaries, _validate_coarse_key_blocks


@dataclass(frozen=True, slots=True)
class _PreparedQuantizedSparsePiperContext:
    """Global sparse-attention state used by independently produced Q chunks."""

    route_layout: _ResolvedRouteLayout | None
    key_summary: torch.Tensor
    key_aux: torch.Tensor
    routing_mode: int
    launch: LaunchAttention
    pooled_value: torch.Tensor | None = None
    coarse_scale: float | None = None
    force_block_mask: torch.Tensor | None = None
    per_query_route_indices: torch.Tensor | None = None
    per_query_route_counts: torch.Tensor | None = None

    @property
    def kernel_context(self) -> _PreparedSparsePiperContext:
        return self.launch.context


def _prepare_quantized_sparse_piper_context(  # noqa: PLR0913, PLR0917
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    key_summary: torch.Tensor,
    key_aux: torch.Tensor,
    value: torch.Tensor,
    value_scale_multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    ratio_profile: _SparsePiperRatioProfile,
    sparse_key_blocks: int,
    logical_sequence_length: int,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    sparse_query_blocks: int | None = None,
    *,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    start_head: int = 0,
    end_head: int | None = None,
) -> _PreparedQuantizedSparsePiperContext:
    """Prepare global K/V and routing state without requiring materialized Q.

    Forced IDs/counts follow SparsePiperAttention.forward and cover every global
    query block. Build their membership once here; Q windows take row views.
    The operands hold ``ratio_profile``'s query heads ``[start_head, end_head)``,
    which keep the blocks they keep when every profile head runs together.
    """
    backend = _backend.require_attention_backend(key)
    validate_routing_mode(routing_mode)
    pooled_value = None
    if coarse_scale is None and coarse_key_blocks is None:
        route_key_blocks = sparse_key_blocks
    else:
        if coarse_scale is None or coarse_key_blocks is None:
            raise ValueError("coarse output requires a scale and a key block scope")
        _validate_coarse_key_blocks(
            sparse_key_blocks,
            coarse_key_blocks,
            available_coarse_key_blocks=value_mean.shape[2],
        )
        route_key_blocks = coarse_key_blocks
        pooled_value = value_mean[:, :, :route_key_blocks].float()
    slice_heads = (
        end_head - start_head
        if end_head is not None
        else (key.shape[1] if ratio_profile.is_scalar else ratio_profile.num_heads - start_head)
    )
    validate_force_blocks(
        force_block_indices,
        force_block_counts,
        query_blocks=key.shape[2] // TILE_ROWS,
        device=key.device,
        batch=key.shape[0],
        heads=slice_heads,
        allow_per_query_routes=ratio_profile.is_zero,
        required=ratio_profile.is_zero,
    )
    layout: _ResolvedRouteLayout | None = None
    force_block_mask: torch.Tensor | None = None
    routes_4d: torch.Tensor | None = None
    counts_3d: torch.Tensor | None = None
    if ratio_profile.is_zero:
        assert force_block_indices is not None
        assert force_block_counts is not None
        routes_4d, counts_3d = normalize_per_query_routes(force_block_indices, force_block_counts)
        routes_per_query = routes_4d.shape[-1]
    else:
        if ratio_profile.is_scalar and start_head != 0:
            raise ValueError(
                "scalar sparse Piper ratio profile must be expanded to total query heads "
                "before slicing"
            )
        units = (
            ratio_profile.expand_units(slice_heads)
            if ratio_profile.is_scalar
            else ratio_profile.units
        )
        layout = _resolve_route_layout(
            units,
            sparse_key_blocks,
            key.device,
            start_head=start_head,
            end_head=end_head,
        )
        routes_per_query = (
            0
            if backend.skip_dense_routing and layout.keeps_all_blocks(sparse_key_blocks)
            else layout.routes_per_query
        )
        if force_block_indices is not None and not layout.keeps_all_blocks(sparse_key_blocks):
            assert force_block_counts is not None
            force_block_mask = _backend.build_force_block_bitmask(
                force_block_indices, force_block_counts, sparse_key_blocks
            )
    kernel_context = _prepare_sparse_piper_context_from_quantized(
        key,
        key_scale,
        key_center,
        key_center_scale,
        value,
        value_scale_multiplier,
        value_mean,
        None if layout is None else layout.head_keep_blocks,
        None if layout is None else layout.route_head_offsets,
        value_format=backend.value_format,
        sparse_key_blocks=sparse_key_blocks,
        routes_per_query=routes_per_query,
        logical_sequence_length=logical_sequence_length,
        block_lengths=block_lengths,
        sparse_query_blocks=sparse_query_blocks,
        per_query_routes=ratio_profile.is_zero,
        num_query_heads=slice_heads,
    )
    return _PreparedQuantizedSparsePiperContext(
        route_layout=layout,
        key_summary=key_summary[:, :, :route_key_blocks],
        key_aux=key_aux[:, :, :route_key_blocks],
        routing_mode=routing_mode,
        launch=backend.bind_context(kernel_context),
        pooled_value=pooled_value,
        coarse_scale=coarse_scale,
        force_block_mask=force_block_mask,
        per_query_route_indices=routes_4d,
        per_query_route_counts=counts_3d,
    )


def _prepare_quantized_sparse_piper_query(
    context: _PreparedQuantizedSparsePiperContext,
    query: torch.Tensor,
    query_scale: torch.Tensor,
    query_summary: torch.Tensor,
    *,
    global_block_offset: int,
) -> tuple[_PreparedSparsePiperAttention, torch.Tensor | None]:
    """Route and prepare one compact Q chunk against global K/V state."""
    route_counts: torch.Tensor | None = None
    coarse_output: torch.Tensor | None = None
    if context.kernel_context.per_query_routes:
        assert context.per_query_route_indices is not None
        assert context.per_query_route_counts is not None
        chunk_slice = slice(global_block_offset, global_block_offset + query.shape[2] // TILE_ROWS)
        route_indices = context.per_query_route_indices[:, :, chunk_slice]
        route_counts = context.per_query_route_counts[:, :, chunk_slice]
        if context.pooled_value is not None:
            assert context.coarse_scale is not None
            coarse_output = _coarse_blocks_from_summaries(
                query_summary,
                context.key_summary,
                context.key_aux,
                context.pooled_value,
                routing_mode=context.routing_mode,
                coarse_scale=context.coarse_scale,
            )
    else:
        assert context.route_layout is not None
        force_block_mask = context.force_block_mask
        if force_block_mask is not None:
            force_block_mask = force_block_mask[
                global_block_offset : global_block_offset + query_summary.shape[2]
            ]
        if context.pooled_value is None:
            routed = packed_routes_from_summaries(
                query_summary,
                context.key_summary,
                context.key_aux,
                context.route_layout,
                context.routing_mode,
                skip_dense_routing=context.kernel_context.routes_per_query == 0,
                force_block_mask=force_block_mask,
            )
        else:
            assert context.coarse_scale is not None
            routed_with_coarse = packed_routes_and_coarse_from_summaries(
                query_summary,
                context.key_summary,
                context.key_aux,
                context.pooled_value,
                context.route_layout,
                sparse_key_blocks=context.kernel_context.sparse_key_blocks,
                coarse_scale=context.coarse_scale,
                routing_mode=context.routing_mode,
                skip_dense_routing=context.kernel_context.routes_per_query == 0,
                force_block_mask=force_block_mask,
            )
            routed = routed_with_coarse.routes
            coarse_output = routed_with_coarse.coarse_output
        route_indices = routed.indices
    return (
        _PreparedSparsePiperAttention(
            launch=context.launch,
            query=_prepare_sparse_piper_query_from_quantized(
                query,
                query_scale,
                route_indices,
                context.kernel_context,
                global_block_offset=global_block_offset,
                route_counts=route_counts,
            ),
        ),
        coarse_output,
    )


def _quantized_attention_output_sequence_length(
    query: torch.Tensor,
    logical_sequence_length: int,
    block_lengths: torch.Tensor | None,
) -> int:
    """Resolve compact logical rows or valid-front padded physical rows."""
    return query.shape[2] if block_lengths is not None else logical_sequence_length


def validate_quantized_attention_output(
    attention_storage: torch.Tensor,
    logical_sequence_length: int,
    block_lengths: torch.Tensor | None,
    *,
    output_dtype: torch.dtype,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    batch: int | None = None,
    heads: int | None = None,
    allow_per_query_routes: bool = False,
    required: bool = False,
) -> int:
    """Validate output dtype and forced-route metadata, returning the output rows.

    Fake quantized and projected-output boundaries share these metadata checks.
    Runtime contexts validate forced inputs when preparing global routing state.
    """
    validate_output_dtype(output_dtype)
    sequence_length = _quantized_attention_output_sequence_length(
        attention_storage, logical_sequence_length, block_lengths
    )
    validate_force_blocks(
        force_block_indices,
        force_block_counts,
        query_blocks=(sequence_length + TILE_ROWS - 1) // TILE_ROWS,
        device=attention_storage.device,
        batch=batch,
        heads=heads,
        allow_per_query_routes=allow_per_query_routes,
        required=required,
    )
    return sequence_length


def _launch_quantized_sparse_piper_attention(
    prepared: _PreparedSparsePiperAttention,
    output: torch.Tensor,
    *,
    query_block_offset: int = 0,
    query_block_count: int | None = None,
    coarse_output: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> None:
    """Launch a prepared quantized sparse-Piper query range."""
    prepared.launch(
        prepared.query,
        output,
        query_block_offset=query_block_offset,
        query_block_count=query_block_count,
        coarse_output=coarse_output,
        coarse_gate=coarse_gate,
        sinks=sinks,
    )
