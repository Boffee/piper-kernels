"""Shared block-summary, packed-route, and coarse-score orchestration."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._validation import autocast_disabled

from . import _launch
from ._amd.tuning import resolve_arch_tuning as resolve_amd_tuning
from ._budget import _UINT16_ROUTE_CAPACITY, _ResolvedRouteLayout
from ._coarse import (
    _coarse_attention_unchecked,
    _mean_pool_head_major_blocks,
)
from ._nvidia.tuning import resolve_arch_tuning as resolve_nvidia_tuning
from ._planning import plan_minmax_score_from_schedule
from .contracts import (
    MEAN_ROUTING,
    SUPPORTED_HEAD_DIMS,
    MinmaxScoreInputs,
    MinmaxScorePlan,
    SparsePiperBackend,
    validate_routing_mode,
)
from .contracts import TILE_ROWS as _BLOCK_ROWS
from .validation import (
    SUPPORTED_DTYPES,
    build_portable_force_block_bitmask,
    valid_block_rows,
    validate_block_lengths,
    validate_coarse_scale,
)

_SCORE_WORKSPACE_BYTES = 64 * 1024 * 1024

type SelectRoutesFn = Callable[..., None]
type MinmaxScoresFn = Callable[..., torch.Tensor]
type SequenceSummariesFn = Callable[
    [torch.Tensor, torch.Tensor, int, torch.Tensor | None],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]


def _supports_native_routing(target: AcceleratorTarget) -> bool:
    return resolve_nvidia_tuning(target) is not None or resolve_amd_tuning(target) is not None


def select_route_selector(
    routes: torch.Tensor,
    *,
    target: AcceleratorTarget | None = None,
) -> SelectRoutesFn | None:
    """Select route acceleration independently of the attention kernel."""
    resolved = AcceleratorTarget.from_device(routes.device) if target is None else target
    if not _supports_native_routing(resolved):
        return None
    return _launch.tiled_radix_select_packed_routes


def select_minmax_scores(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    *,
    target: AcceleratorTarget | None = None,
    backend: SparsePiperBackend | None = None,
) -> MinmaxScoresFn | None:
    """Use tiled FP32 scoring for D128/D256 min/max summaries on NVIDIA SM8x/SM12x and AMD RDNA4."""
    tensors = query_summary, key_primary, key_aux
    if any(
        tensor.ndim != 4
        or tensor.dtype is not torch.float32
        or tensor.device != query_summary.device
        or tensor.stride(-1) != 1
        for tensor in tensors
    ):
        return None
    if not (
        query_summary.shape[-1] in (128, 256)
        and query_summary.shape[0] > 0
        and query_summary.shape[1] > 0
        and query_summary.shape[2] > 0
        and key_primary.shape[2] > 0
        and key_primary.shape == key_aux.shape
        and query_summary.shape[0] == key_primary.shape[0]
        and key_primary.shape[1] > 0
        and query_summary.shape[1] % key_primary.shape[1] == 0
        and key_primary.shape[-1] == query_summary.shape[-1]
    ):
        return None
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        return None
    resolved = AcceleratorTarget.from_device(query_summary.device) if target is None else target
    inputs = MinmaxScoreInputs(
        query_blocks=query_summary.shape[2],
        key_blocks=key_primary.shape[2],
        batch_heads=query_summary.shape[0] * query_summary.shape[1],
        num_multiprocessors=device_multiprocessor_count(query_summary.device)
        if target is None
        else 0,
    )
    plan: MinmaxScorePlan | None
    if backend is not None:
        plan = backend.plan_minmax_score(resolved, inputs)
    elif (amd_arch := resolve_amd_tuning(resolved)) is not None:
        plan = plan_minmax_score_from_schedule(
            amd_arch.minmax_score, resolved, inputs, lds_only_fences=True
        )
    elif (nv_arch := resolve_nvidia_tuning(resolved)) is not None:
        plan = plan_minmax_score_from_schedule(
            nv_arch.minmax_score, resolved, inputs, lds_only_fences=False
        )
    else:
        plan = None
    return None if plan is None else partial(_launch.minmax_scores, plan=plan)


def select_sequence_summaries(
    query: torch.Tensor,
    key: torch.Tensor,
    block_lengths: torch.Tensor | None = None,
    *,
    target: AcceleratorTarget | None = None,
) -> SequenceSummariesFn | None:
    """Select native Q/K summaries for a supported device, layout, and dtype."""
    if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad):
        return None
    if not (
        query.device == key.device
        and query.shape[-1] in SUPPORTED_HEAD_DIMS
        and key.shape[-1] == query.shape[-1]
        and query.stride(-1) == 1
        and key.stride(-1) == 1
        and query.dtype in SUPPORTED_DTYPES
        and key.dtype == query.dtype
        and (
            block_lengths is None
            or (
                block_lengths.ndim == 1
                and block_lengths.dtype is torch.int32
                and block_lengths.device == query.device
                and block_lengths.is_contiguous()
            )
        )
    ):
        return None
    resolved = AcceleratorTarget.from_device(query.device) if target is None else target
    if not _supports_native_routing(resolved):
        return None
    return _launch.sequence_block_summaries


def build_force_block_bitmask(
    indices: torch.Tensor, counts: torch.Tensor, sparse_key_blocks: int
) -> torch.Tensor:
    """Build call-local membership once, then share it across heads and score chunks."""
    if select_route_selector(indices) is not None:
        return _launch.build_force_block_bitmask(indices, counts, sparse_key_blocks)
    return build_portable_force_block_bitmask(indices, counts, sparse_key_blocks)


@dataclass(frozen=True, slots=True)
class PackedRoutes:
    """UINT16 routes packed by head; an empty last axis means full-keep skips routing."""

    indices: torch.Tensor
    route_head_offsets: torch.Tensor
    head_keep_blocks: torch.Tensor


@dataclass(frozen=True, slots=True)
class PackedRoutesAndCoarseOutput:
    """Packed fine routes and the coarse output derived from the same scores."""

    routes: PackedRoutes
    coarse_output: torch.Tensor


def _allocate_packed_routes(
    layout: _ResolvedRouteLayout,
    *,
    batch: int,
    heads: int,
    query_blocks: int,
    sparse_key_blocks: int,
    device: torch.device,
) -> tuple[PackedRoutes, bool]:
    """Validate route layout and allocate packed routes (width 0 when keeping all blocks)."""
    _validate_route_layout(layout, heads, sparse_key_blocks, device)
    full_keep = layout.keeps_all_blocks(sparse_key_blocks)
    routes = PackedRoutes(
        indices=torch.empty(
            (batch, query_blocks, 0 if full_keep else layout.routes_per_query),
            dtype=torch.uint16,
            device=device,
        ),
        route_head_offsets=layout.route_head_offsets,
        head_keep_blocks=layout.head_keep_blocks,
    )
    return routes, full_keep


def write_packed_route_chunk(
    scores: torch.Tensor,
    routes: torch.Tensor,
    layout: _ResolvedRouteLayout,
    *,
    query_block_offset: int = 0,
    force_block_mask: torch.Tensor | None = None,
    select_routes: SelectRoutesFn | None = None,
) -> None:
    """Select stable top-k routes from one dense-key score chunk into ``routes``."""
    selector = select_route_selector(routes) if select_routes is None else select_routes
    if selector is not None:
        selector(
            scores,
            routes,
            layout.head_keep_blocks,
            layout.route_head_offsets,
            query_block_offset=query_block_offset,
            force_block_mask=force_block_mask,
        )
        return
    _select_portable_routes(
        scores,
        routes,
        layout.route_head_offset_values,
        layout.head_keep_block_values,
        query_block_offset=query_block_offset,
        force_block_mask=force_block_mask,
    )


def _validate_pooled_value(
    pooled_value: torch.Tensor,
    *,
    batch: int,
    heads: int,
    sparse_key_blocks: int,
    device: torch.device,
) -> None:
    if pooled_value.ndim != 4 or pooled_value.shape[-1] < 1:
        raise ValueError("pooled V must use [batch,heads,key blocks,features]")
    if (
        pooled_value.shape[0] != batch
        or pooled_value.shape[1] < 1
        or heads % pooled_value.shape[1] != 0
    ):
        raise ValueError("pooled V must match the routing batch and divide query heads")
    if not sparse_key_blocks <= pooled_value.shape[2]:
        raise ValueError("coarse attention must include every sparse key block")
    if pooled_value.dtype is not torch.float32:
        raise ValueError("pooled V must use FP32")
    if pooled_value.device != device:
        raise ValueError("pooled V and routing scores must share a device")


def _validate_route_layout(
    layout: _ResolvedRouteLayout,
    heads: int,
    sparse_key_blocks: int,
    device: torch.device,
) -> None:
    """Validate metadata shared by every packed block-routing policy."""
    if not 1 <= sparse_key_blocks <= _UINT16_ROUTE_CAPACITY:
        raise ValueError("sparse routing requires between 1 and 65,536 sparse key blocks")
    if layout.head_keep_blocks.shape != (heads,) or layout.route_head_offsets.shape != (heads + 1,):
        raise ValueError("sparse route layout does not match the attention head count")
    if layout.head_keep_blocks.device != device or layout.route_head_offsets.device != device:
        raise ValueError("sparse route layout must share the attention device")


def _select_portable_routes(
    scores: torch.Tensor,
    routes: torch.Tensor,
    route_head_offsets: tuple[int, ...],
    head_keep_block_values: tuple[int, ...],
    *,
    query_block_offset: int,
    force_block_mask: torch.Tensor | None = None,
) -> None:
    query_stop = query_block_offset + scores.shape[2]
    forced = None
    if force_block_mask is not None:
        key_ids = torch.arange(scores.shape[-1], device=scores.device)
        words = force_block_mask[query_block_offset:query_stop, key_ids // 32]
        forced = ((words >> (key_ids % 32)) & 1).bool()
    for head, count in enumerate(head_keep_block_values):
        selected = torch.argsort(
            scores[:, head],
            dim=-1,
            descending=True,
            stable=True,
        )
        if forced is not None:
            priority = forced[None].expand(scores.shape[0], -1, -1).gather(-1, selected)
            priority_order = torch.argsort(priority.int(), dim=-1, descending=True, stable=True)
            selected = selected.gather(-1, priority_order)
        selected = selected[..., :count]
        selected = selected.sort(dim=-1).values.to(torch.uint16)
        routes[
            :,
            query_block_offset:query_stop,
            route_head_offsets[head] : route_head_offsets[head + 1],
        ] = selected


def _sequence_block_summaries_validated(
    query: torch.Tensor,
    key: torch.Tensor,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute policy-specific Q/K summaries for already-validated operands."""
    summarize = select_sequence_summaries(query, key, block_lengths)
    if summarize is not None:
        return summarize(query, key, routing_mode, block_lengths)

    key_lengths = None if block_lengths is None else block_lengths[: key.shape[2] // _BLOCK_ROWS]
    if routing_mode == MEAN_ROUTING:
        query_summary = _mean_pool_head_major_blocks(query, block_lengths)
        key_primary = _mean_pool_head_major_blocks(key, key_lengths)
        return query_summary, key_primary, key_primary[:, :, :0]

    if block_lengths is None:
        query_max, query_min = _compact_block_extrema(query)
        key_primary, key_aux = _compact_block_extrema(key)
    else:
        assert key_lengths is not None
        query_max, query_min = _padded_block_extrema(query, block_lengths)
        key_primary, key_aux = _padded_block_extrema(key, key_lengths)
    return query_max + query_min, key_primary, key_aux


def sequence_block_summaries(
    query: torch.Tensor,
    key: torch.Tensor,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    *,
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return policy-specific Q/K summaries through one fixed tensor contract."""
    if validate:
        validate_routing_mode(routing_mode)
        _validate_sequences(query, key, block_lengths)
    return _sequence_block_summaries_validated(query, key, routing_mode, block_lengths)


def _compact_block_extrema(sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 extrema for compact blocks, including a ragged tail."""
    extrema = []
    for start in range(0, sequence.shape[2], _BLOCK_ROWS):
        block = sequence[:, :, start : start + _BLOCK_ROWS].float()
        extrema.append((block.amax(dim=2), block.amin(dim=2)))
    maxima, minima = zip(*extrema, strict=True)
    return torch.stack(maxima, dim=2), torch.stack(minima, dim=2)


def _padded_block_extrema(
    sequence: torch.Tensor,
    block_lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = sequence.unflatten(2, (block_lengths.numel(), _BLOCK_ROWS)).float()
    valid_rows = valid_block_rows(block_lengths)[None, None, :, :, None]
    maximum = torch.where(valid_rows, blocks, -float("inf")).amax(dim=3)
    minimum = torch.where(valid_rows, blocks, float("inf")).amin(dim=3)
    return maximum, minimum


def _validate_sequences(
    query: torch.Tensor,
    key: torch.Tensor,
    block_lengths: torch.Tensor | None,
) -> None:
    if query.ndim != 4 or key.ndim != 4:
        raise ValueError("routing query and key sequences must be rank-four tensors")
    if (
        query.shape[0] != key.shape[0]
        or key.shape[1] < 1
        or query.shape[1] < 1
        or query.shape[1] % key.shape[1]
        or query.shape[-1] != key.shape[-1]
    ):
        raise ValueError("routing query and key batch/head/feature dimensions must match")
    if query.shape[2] < 1 or key.shape[2] < 1:
        raise ValueError("routing summaries require nonempty Q/K sequences")
    if query.device != key.device:
        raise ValueError("routing query and key sequences must share a device")
    if not query.is_floating_point() or not key.is_floating_point():
        raise TypeError("routing query and key sequences must be floating-point tensors")
    if query.stride(-1) != 1 or key.stride(-1) != 1:
        raise ValueError("routing query and key features must be contiguous")
    if block_lengths is not None:
        block_count = validate_block_lengths(
            block_lengths,
            sequence_length=query.shape[2],
            device=query.device,
            context="padded sparse routing",
            require_contiguous=True,
        )
        if key.shape[2] % _BLOCK_ROWS:
            raise ValueError("padded routing keys must use complete physical K64 blocks")
        if key.shape[2] // _BLOCK_ROWS > block_count:
            raise ValueError("padded routing keys cannot exceed the block-length layout")


def packed_routes_from_sequences(
    query: torch.Tensor,
    key: torch.Tensor,
    layout: _ResolvedRouteLayout,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    *,
    force_block_mask: torch.Tensor | None = None,
    validate: bool = True,
    backend: SparsePiperBackend | None = None,
) -> PackedRoutes:
    """Select routes for compact or valid-front padded Q and K64 sequences."""
    if validate and key.ndim == 4 and (key.shape[2] < _BLOCK_ROWS or key.shape[2] % _BLOCK_ROWS):
        raise ValueError("sparse routing requires complete sparse-prefix K64 blocks")
    if key.ndim == 4 and layout.keeps_all_blocks(key.shape[2] // _BLOCK_ROWS):
        if validate:
            validate_routing_mode(routing_mode)
            _validate_sequences(query, key, block_lengths)
        routes, _ = _allocate_packed_routes(
            layout,
            batch=query.shape[0],
            heads=query.shape[1],
            query_blocks=(query.shape[2] + _BLOCK_ROWS - 1) // _BLOCK_ROWS,
            sparse_key_blocks=key.shape[2] // _BLOCK_ROWS,
            device=query.device,
        )
        return routes
    query_summary, key_primary, key_aux = sequence_block_summaries(
        query,
        key,
        routing_mode,
        block_lengths,
        validate=validate,
    )
    return packed_routes_from_summaries(
        query_summary,
        key_primary,
        key_aux,
        layout,
        routing_mode,
        force_block_mask=force_block_mask,
        validate=False,
        backend=backend,
    )


def packed_routes_from_summaries(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    layout: _ResolvedRouteLayout,
    routing_mode: int,
    *,
    force_block_mask: torch.Tensor | None = None,
    validate: bool = True,
    backend: SparsePiperBackend | None = None,
) -> PackedRoutes:
    """Select routes through the fixed policy-independent summary contract."""
    if validate:
        _validate_summaries(query_summary, key_primary, key_aux, routing_mode)
    batch, heads, query_blocks, _head_dim = query_summary.shape
    routes, full_keep = _allocate_packed_routes(
        layout,
        batch=batch,
        heads=heads,
        query_blocks=query_blocks,
        sparse_key_blocks=key_primary.shape[2],
        device=query_summary.device,
    )
    if full_keep:
        return routes
    selector = select_route_selector(routes.indices)
    for start, scores in score_chunks(
        query_summary,
        key_primary,
        key_aux,
        routing_mode,
        backend=backend,
    ):
        write_packed_route_chunk(
            scores,
            routes.indices,
            layout,
            query_block_offset=start,
            force_block_mask=force_block_mask,
            select_routes=selector,
        )
        del scores
    return routes


def packed_routes_and_coarse_from_summaries(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    pooled_value: torch.Tensor,
    layout: _ResolvedRouteLayout,
    *,
    sparse_key_blocks: int,
    coarse_scale: float,
    routing_mode: int,
    force_block_mask: torch.Tensor | None = None,
    backend: SparsePiperBackend | None = None,
) -> PackedRoutesAndCoarseOutput:
    """Route sparsely and attend coarsely from the same summary score chunks."""
    _validate_summaries(query_summary, key_primary, key_aux, routing_mode)
    validate_coarse_scale(coarse_scale)
    batch, heads, query_blocks, _head_dim = query_summary.shape
    _validate_pooled_value(
        pooled_value,
        batch=batch,
        heads=heads,
        sparse_key_blocks=sparse_key_blocks,
        device=query_summary.device,
    )
    if (
        key_primary.shape[1] != pooled_value.shape[1]
        or key_primary.shape[2] != pooled_value.shape[2]
    ):
        raise ValueError("coarse score key heads and blocks must match pooled V")
    routes, full_keep = _allocate_packed_routes(
        layout,
        batch=batch,
        heads=heads,
        query_blocks=query_blocks,
        sparse_key_blocks=sparse_key_blocks,
        device=query_summary.device,
    )
    selector = None if full_keep else select_route_selector(routes.indices)
    coarse_output = pooled_value.new_empty((batch, heads, query_blocks, pooled_value.shape[-1]))
    for start, scores in score_chunks(
        query_summary,
        key_primary,
        key_aux,
        routing_mode,
        score_scale=coarse_scale,
        include_probabilities=True,
        backend=backend,
    ):
        if not full_keep:
            write_packed_route_chunk(
                scores[..., :sparse_key_blocks],
                routes.indices,
                layout,
                query_block_offset=start,
                force_block_mask=force_block_mask,
                select_routes=selector,
            )
        coarse_output[:, :, start : start + scores.shape[2]] = _coarse_attention_unchecked(
            scores, pooled_value
        )
        del scores
    return PackedRoutesAndCoarseOutput(routes=routes, coarse_output=coarse_output)


def _routing_scores_unchecked(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    routing_mode: int,
    *,
    score_scale: float | None = None,
    backend: SparsePiperBackend | None = None,
) -> torch.Tensor:
    """Contract one validated summary chunk using the selected routing policy."""
    if routing_mode != MEAN_ROUTING:
        score = select_minmax_scores(query_summary, key_primary, key_aux, backend=backend)
        if score is not None:
            return score(query_summary, key_primary, key_aux, score_scale=score_scale)
    batch, heads, query_blocks, head_dim = query_summary.shape
    key_blocks = key_primary.shape[2]
    kv_heads = key_primary.shape[1]
    flat_query = query_summary.reshape(
        batch * kv_heads, (heads // kv_heads) * query_blocks, head_dim
    )
    flat_key_primary = key_primary.reshape(batch * kv_heads, key_blocks, head_dim)
    with autocast_disabled(query_summary.device):
        if score_scale is None:
            scores = torch.bmm(flat_query, flat_key_primary.transpose(1, 2))
        else:
            scores = torch.baddbmm(
                flat_query[:, :1, :1],
                flat_query,
                flat_key_primary.transpose(1, 2),
                beta=0,
                alpha=score_scale,
            )
        if routing_mode != MEAN_ROUTING:
            flat_key_aux = key_aux.reshape(batch * kv_heads, key_blocks, head_dim)
            if score_scale is None:
                auxiliary_scores = torch.bmm(flat_query, flat_key_aux.transpose(1, 2))
            else:
                auxiliary_scores = torch.baddbmm(
                    flat_query[:, :1, :1],
                    flat_query,
                    flat_key_aux.transpose(1, 2),
                    beta=0,
                    alpha=score_scale,
                )
            if scores.requires_grad or auxiliary_scores.requires_grad:
                scores = torch.maximum(scores, auxiliary_scores)
            else:
                torch.maximum(scores, auxiliary_scores, out=scores)
    return scores.reshape(batch, heads, query_blocks, key_blocks)


def routing_scores(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    routing_mode: int,
    *,
    score_scale: float | None = None,
    backend: SparsePiperBackend | None = None,
) -> torch.Tensor:
    """Contract one summary chunk using the selected routing policy."""
    validate_routing_mode(routing_mode)
    return _routing_scores_unchecked(
        query_summary,
        key_primary,
        key_aux,
        routing_mode,
        score_scale=score_scale,
        backend=backend,
    )


def _select_score_chunk_blocks(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    routing_mode: int,
    *,
    include_probabilities: bool = False,
    workspace_bytes: int = _SCORE_WORKSPACE_BYTES,
    backend: SparsePiperBackend | None = None,
) -> int:
    """Choose a tile-aligned query-block chunk fitting ``workspace_bytes``."""
    batch, heads, query_blocks, _ = query_summary.shape
    key_blocks = key_primary.shape[2]
    live_matrices = 1
    if (
        routing_mode != MEAN_ROUTING
        and select_minmax_scores(query_summary, key_primary, key_aux, backend=backend) is None
    ):
        live_matrices += 1
    if include_probabilities:
        live_matrices += 1
    bytes_per_query_block = batch * heads * key_blocks * 4 * live_matrices
    if bytes_per_query_block <= 0:
        return max(1, query_blocks)
    raw_blocks = max(1, workspace_bytes // bytes_per_query_block)
    if raw_blocks >= query_blocks:
        return query_blocks
    for alignment in (128, 64, 32):
        if raw_blocks >= alignment:
            return (raw_blocks // alignment) * alignment
    return raw_blocks


def score_chunks(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    routing_mode: int,
    *,
    score_scale: float | None = None,
    include_probabilities: bool = False,
    workspace_bytes: int = _SCORE_WORKSPACE_BYTES,
    backend: SparsePiperBackend | None = None,
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield workspace-bounded query-block score chunks for either routing policy."""
    validate_routing_mode(routing_mode)
    chunk_blocks = _select_score_chunk_blocks(
        query_summary,
        key_primary,
        key_aux,
        routing_mode,
        include_probabilities=include_probabilities,
        workspace_bytes=workspace_bytes,
        backend=backend,
    )
    for start in range(0, query_summary.shape[2], chunk_blocks):
        stop = min(start + chunk_blocks, query_summary.shape[2])
        yield (
            start,
            _routing_scores_unchecked(
                query_summary[:, :, start:stop],
                key_primary,
                key_aux,
                routing_mode,
                score_scale=score_scale,
                backend=backend,
            ),
        )


def _coarse_blocks_from_summaries(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    pooled_value: torch.Tensor,
    *,
    routing_mode: int,
    coarse_scale: float,
    backend: SparsePiperBackend | None = None,
) -> torch.Tensor:
    """Compute FP32 block-level coarse outputs from precomputed Q/K summaries."""
    coarse_chunks: list[torch.Tensor] = []
    for _query_offset, scores in score_chunks(
        query_summary,
        key_primary,
        key_aux,
        routing_mode,
        score_scale=coarse_scale,
        include_probabilities=True,
        backend=backend,
    ):
        coarse_chunks.append(_coarse_attention_unchecked(scores, pooled_value))
        del scores
    return coarse_chunks[0] if len(coarse_chunks) == 1 else torch.cat(coarse_chunks, dim=2)


def _compute_coarse_blocks_unchecked(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    resolved_blocks: int,
    coarse_scale: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    backend: SparsePiperBackend | None = None,
) -> torch.Tensor:
    """Compute FP32 block-level coarse attention outputs for validated inputs."""
    coarse_key = key[:, :, : resolved_blocks * _BLOCK_ROWS]
    query_summary, key_primary, key_aux = _sequence_block_summaries_validated(
        query,
        coarse_key,
        routing_mode,
        block_lengths,
    )
    pooled_value = _mean_pool_head_major_blocks(value, block_lengths)[:, :, :resolved_blocks]
    return _coarse_blocks_from_summaries(
        query_summary,
        key_primary,
        key_aux,
        pooled_value,
        routing_mode=routing_mode,
        coarse_scale=coarse_scale,
        backend=backend,
    )


def _validate_summaries(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    routing_mode: int,
) -> None:
    validate_routing_mode(routing_mode)
    if query_summary.ndim != 4 or key_primary.ndim != 4:
        raise ValueError("routing summaries must use rank-four Q/K tensors")
    if (
        query_summary.shape[0] != key_primary.shape[0]
        or key_primary.shape[1] < 1
        or query_summary.shape[1] < 1
        or query_summary.shape[1] % key_primary.shape[1]
        or query_summary.shape[-1] != key_primary.shape[-1]
    ):
        raise ValueError("routing summary batch/head/feature dimensions must match")
    if query_summary.shape[2] < 1 or key_primary.shape[2] < 1:
        raise ValueError("routing summaries must contain query and key blocks")
    if query_summary.dtype is not torch.float32 or key_primary.dtype is not torch.float32:
        raise ValueError("routing summaries must use FP32")
    if query_summary.device != key_primary.device:
        raise ValueError("routing summaries must share a device")
    if not query_summary.is_contiguous():
        raise ValueError("routing query summaries must be contiguous")
    if key_primary.stride(-1) != 1 or key_primary.stride(-2) != key_primary.shape[-1]:
        raise ValueError("routing key summaries must have contiguous block features")
    if key_aux.dtype is not torch.float32 or key_aux.device != query_summary.device:
        raise ValueError("routing auxiliary summaries must be FP32 on the summary device")
    if routing_mode == MEAN_ROUTING:
        expected_aux_shape = (*key_primary.shape[:2], 0, key_primary.shape[-1])
        if key_aux.shape != expected_aux_shape:
            raise ValueError("mean-pool routing requires a block-empty auxiliary summary")
    elif key_aux.shape != key_primary.shape or (
        key_aux.stride(-1) != 1 or key_aux.stride(-2) != key_aux.shape[-1]
    ):
        raise ValueError("minmax-pool auxiliary summaries must match primary key summaries")


__all__ = [
    "PackedRoutes",
    "PackedRoutesAndCoarseOutput",
    "build_force_block_bitmask",
    "packed_routes_and_coarse_from_summaries",
    "packed_routes_from_sequences",
    "packed_routes_from_summaries",
    "routing_scores",
    "score_chunks",
    "select_minmax_scores",
    "select_route_selector",
    "select_sequence_summaries",
    "sequence_block_summaries",
    "write_packed_route_chunk",
]
