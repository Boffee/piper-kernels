"""Unified host dispatch and quantized-operand orchestration for Piper Attention."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import validate_nonnegative_int
from piper_kernels.attention._validation import (
    normalize_window_bounds,
    validate_attention_inputs,
    validate_attention_sinks,
)

from ._amd.tuning import resolve_arch_tuning as resolve_amd_tuning
from ._budget import _resolve_route_layout, _ResolvedRouteLayout, _SparsePiperRatioProfile
from ._nvidia.tuning import resolve_arch_tuning as resolve_nvidia_tuning
from ._routing import (
    _coarse_blocks_from_summaries,
    _compute_coarse_blocks_unchecked,
    _packed_routes_and_coarse_from_summaries,
    build_force_block_bitmask,
    packed_routes_from_sequences,
    packed_routes_from_summaries,
    select_minmax_scores,
    select_route_selector,
    select_sequence_summaries,
)
from .contracts import (
    MEAN_ROUTING,
    SUPPORTED_HEAD_DIMS,
    TILE_ROWS,
    DenseLaunchInputs,
    PreparedContextOperands,
    PreparedKeyOperands,
    PreparedQueryOperands,
    PreparedSparseOperands,
    PreparedValueOperands,
    PrepInputs,
    QKPrepInputs,
    SparsePiperBackend,
    WindowMode,
    validate_routing_mode,
)
from .validation import (
    SUPPORTED_DTYPES,
    normalize_per_query_routes,
    validate_coarse_key_blocks,
    validate_coarse_scale,
    validate_force_blocks,
    validate_key_summaries,
    validate_quantized_kv_storage,
    validate_quantized_sparse_piper_query,
    validate_query_summary,
)


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` has a native NVIDIA or AMD Unified-K64 Piper backend."""
    return resolve_nvidia_tuning(target) is not None or resolve_amd_tuning(target) is not None


def _select_vendor_backend(target: AcceleratorTarget) -> SparsePiperBackend | None:
    """Resolve the lazy vendor backend door for ``target``."""
    if resolve_nvidia_tuning(target) is not None:
        from ._nvidia.backend import BACKEND  # noqa: PLC0415

        return BACKEND
    if resolve_amd_tuning(target) is not None:
        from ._amd.backend import BACKEND  # noqa: PLC0415

        return BACKEND
    return None


def select_attention_backend(
    query: torch.Tensor,
    *,
    target: AcceleratorTarget | None = None,
) -> SparsePiperBackend | None:
    """Return the native Unified-K64 Piper attention backend for ``query``'s device, or ``None``."""
    resolved = AcceleratorTarget.from_device(query.device) if target is None else target
    # Device probes and pre-projection activations do not have an attention head axis.
    head_dim = query.shape[-1] if query.ndim == 4 else 128
    if head_dim not in SUPPORTED_HEAD_DIMS:
        return None
    return _select_vendor_backend(resolved)


def require_attention_backend(query: torch.Tensor) -> SparsePiperBackend:
    """Resolve execution for an already-quantized internal operator."""
    backend = select_attention_backend(query)
    if backend is None:
        raise RuntimeError(
            f"quantized-input Piper Attention implementation is unavailable on {query.device}"
        )
    return backend


def use_fused_operand_preparation(
    query: torch.Tensor,
    key: torch.Tensor,
    routing_mode: int,
    *,
    target: AcceleratorTarget | None = None,
    backend: SparsePiperBackend | None = None,
) -> bool:
    """Fuse min/max summaries into Q/K quantization on native attention backends."""
    if routing_mode == MEAN_ROUTING:
        return False
    if not (
        query.device == key.device
        and query.shape[-1] in SUPPORTED_HEAD_DIMS
        and key.shape[-1] == query.shape[-1]
        and query.stride(-1) == 1
        and key.stride(-1) == 1
        and query.dtype in SUPPORTED_DTYPES
        and key.dtype == query.dtype
    ):
        return False
    resolved = AcceleratorTarget.from_device(query.device) if target is None else target
    resolved_backend = _select_vendor_backend(resolved) if backend is None else backend
    if resolved_backend is None:
        return False
    return resolved_backend.plan_prep(
        resolved,
        PrepInputs(
            head_dim=query.shape[-1],
            routing_mode=routing_mode,
        ),
    ).use_fused_prep


def run_coarse_blocks(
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
    return _compute_coarse_blocks_unchecked(
        query,
        key,
        value,
        resolved_blocks=resolved_blocks,
        coarse_scale=coarse_scale,
        routing_mode=routing_mode,
        block_lengths=block_lengths,
        backend=backend,
    )


def run_sparse_piper_attention(  # noqa: PLR0913
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ratio_profile: _SparsePiperRatioProfile,
    *,
    sparse_key_blocks: int,
    sparse_query_blocks: int | None,
    scale: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    query_transform: QKPrepInputs | None = None,
    key_transform: QKPrepInputs | None = None,
    backend: SparsePiperBackend | None = None,
) -> torch.Tensor:
    """Execute validated sparse routing and native attention outside Dynamo tracing."""
    resolved_backend = select_attention_backend(query) if backend is None else backend
    if resolved_backend is None:
        raise ValueError(
            f"Sparse Piper Attention requires a supported CUDA or ROCm GPU, got {query.device}"
        )
    layout = (
        None
        if ratio_profile.is_zero
        else _resolve_route_layout(
            ratio_profile.expand_units(query.shape[2]),
            sparse_key_blocks,
            query.device,
        )
    )
    query_bhsd = query.transpose(1, 2)
    key_bhsd = key.transpose(1, 2)
    value_bhsd = value.transpose(1, 2)
    if layout is None:
        if force_block_indices is None or force_block_counts is None:
            raise ValueError("zero keep ratio requires force_block_indices and force_block_counts")
        routes_4d, counts_3d = normalize_per_query_routes(force_block_indices, force_block_counts)
        output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
        prepared = resolved_backend.prepare(
            query_bhsd,
            scale,
            sparse_key_blocks=sparse_key_blocks,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            emit_summaries=False,
            query_transform=query_transform,
            key_transform=key_transform,
        ).with_per_query_routes(routes_4d, counts_3d, backend=resolved_backend)
        resolved_backend.launch_attention(
            prepared.context, prepared.query, output.transpose(1, 2), sinks=sinks
        )
        return output
    full_keep = layout.keeps_all_blocks(sparse_key_blocks)
    sparse_key_rows = sparse_key_blocks * TILE_ROWS
    sparse_key = key_bhsd[:, :, :sparse_key_rows]
    force_block_mask = None
    if force_block_indices is not None and not full_keep:
        assert force_block_counts is not None
        force_block_mask = build_force_block_bitmask(
            force_block_indices, force_block_counts, sparse_key_blocks
        )
    fuse_summaries = not full_keep and use_fused_operand_preparation(
        query_bhsd,
        key_bhsd,
        routing_mode,
        backend=resolved_backend,
    )
    if not fuse_summaries:
        if not full_keep and (query_transform is not None or key_transform is not None):
            raise ValueError(
                "Fused Q/K transforms in sparse Piper require fused summaries or full keep"
            )
        routes = packed_routes_from_sequences(
            query_bhsd,
            sparse_key,
            layout,
            routing_mode,
            block_lengths,
            force_block_mask=force_block_mask,
            validate=False,
            backend=resolved_backend,
        )
        output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
        prepared = resolved_backend.prepare(
            query_bhsd,
            scale,
            sparse_key_blocks=sparse_key_blocks,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            query_transform=query_transform,
            key_transform=key_transform,
        ).with_routes(
            routes.indices,
            routes.head_keep_blocks,
            routes.route_head_offsets,
            backend=resolved_backend,
        )
    else:
        operands = resolved_backend.prepare(
            query_bhsd,
            scale,
            sparse_key_blocks=sparse_key_blocks,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            emit_summaries=True,
            query_transform=query_transform,
            key_transform=key_transform,
        )
        assert operands.query_summary is not None
        assert operands.key_summary is not None
        assert operands.key_aux is not None
        routes = packed_routes_from_summaries(
            operands.query_summary,
            operands.key_summary,
            operands.key_aux,
            layout,
            routing_mode,
            force_block_mask=force_block_mask,
            validate=False,
            backend=resolved_backend,
        )
        prepared = operands.with_routes(
            routes.indices,
            routes.head_keep_blocks,
            routes.route_head_offsets,
            backend=resolved_backend,
        )
        del operands
        output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    resolved_backend.launch_attention(
        prepared.context, prepared.query, output.transpose(1, 2), sinks=sinks
    )
    return output


@dataclass(frozen=True, slots=True)
class PreparedQuantizedSparsePiperContext:
    """Global K64-attention state used by independently produced Q chunks (dense or sparse)."""

    kernel_context: PreparedContextOperands
    backend: SparsePiperBackend
    route_layout: _ResolvedRouteLayout | None = None
    key_summary: torch.Tensor | None = None
    key_aux: torch.Tensor | None = None
    routing_mode: int | None = None
    pooled_value: torch.Tensor | None = None
    coarse_scale: float | None = None
    force_block_mask: torch.Tensor | None = None
    per_query_route_indices: torch.Tensor | None = None
    per_query_route_counts: torch.Tensor | None = None

    @property
    def is_dense(self) -> bool:
        """Return whether this context runs full-keep dense K64 attention without routing."""
        return (
            not self.kernel_context.per_query_routes
            and self.kernel_context.routes_per_query == 0
            and self.route_layout is None
        )


def prepare_quantized_sparse_piper_context(  # noqa: PLR0913, PLR0917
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
    num_query_heads: int | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    backend: SparsePiperBackend | None = None,
    validate: bool = True,
) -> PreparedQuantizedSparsePiperContext:
    """Prepare global K/V and routing state without requiring materialized Q."""
    resolved_backend = require_attention_backend(key) if backend is None else backend
    if validate and key.ndim != 4:
        raise ValueError("quantized sparse Piper K must be [batch,heads,storage_sequence,D] INT8")
    resolved_query_heads = (
        (key.shape[1] if ratio_profile.is_scalar else ratio_profile.num_heads)
        if num_query_heads is None
        else num_query_heads
    )
    if validate:
        if not ratio_profile.is_scalar and ratio_profile.num_heads != resolved_query_heads:
            raise ValueError("sparse Piper ratio profile must contain one value per head")
        validate_routing_mode(routing_mode)
        batch, kv_heads, storage_sequence_length, head_dim = validate_quantized_kv_storage(
            key,
            key_scale,
            key_center,
            key_center_scale,
            value,
            value_scale_multiplier,
            value_mean,
            sparse_key_blocks=sparse_key_blocks,
            logical_sequence_length=logical_sequence_length,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            is_dense_mode=False,
            per_query_routes=ratio_profile.is_zero,
            num_query_heads=resolved_query_heads,
        )
        if coarse_scale is None and coarse_key_blocks is None:
            route_key_blocks = sparse_key_blocks
        else:
            if coarse_scale is None or coarse_key_blocks is None:
                raise ValueError("coarse output requires a scale and a key block scope")
            coarse_scale = validate_coarse_scale(coarse_scale)
            validate_coarse_key_blocks(
                sparse_key_blocks,
                coarse_key_blocks,
                available_coarse_key_blocks=value_mean.shape[2],
            )
            route_key_blocks = coarse_key_blocks
        validate_force_blocks(
            force_block_indices,
            force_block_counts,
            query_blocks=storage_sequence_length // TILE_ROWS,
            device=key.device,
            batch=batch,
            heads=resolved_query_heads,
            allow_per_query_routes=ratio_profile.is_zero,
            required=ratio_profile.is_zero,
        )
        validate_key_summaries(
            key_summary,
            key_aux,
            routing_mode,
            batch=batch,
            kv_heads=kv_heads,
            head_dim=head_dim,
            min_key_blocks=route_key_blocks,
            device=key.device,
        )
    else:
        route_key_blocks = sparse_key_blocks if coarse_key_blocks is None else coarse_key_blocks

    # Resolve route layout (pure-CPU budget/offset validation) before allocating pooled_value
    # or force_block_mask so invalid layouts fail before any GPU allocation.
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
        units = (
            ratio_profile.expand_units(resolved_query_heads)
            if ratio_profile.is_scalar
            else ratio_profile.units
        )
        layout = _resolve_route_layout(units, sparse_key_blocks, key.device)
        routes_per_query = (
            0 if layout.keeps_all_blocks(sparse_key_blocks) else layout.routes_per_query
        )
        if force_block_indices is not None and not layout.keeps_all_blocks(sparse_key_blocks):
            assert force_block_counts is not None
            force_block_mask = build_force_block_bitmask(
                force_block_indices, force_block_counts, sparse_key_blocks
            )
    pooled_value = None if coarse_scale is None else value_mean[:, :, :route_key_blocks].float()
    kernel_context = PreparedContextOperands(
        key=key,
        value=value,
        key_scale=key_scale,
        key_center=key_center,
        key_center_scale=key_center_scale,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        route_head_offsets=None if layout is None else layout.route_head_offsets,
        head_keep_blocks=None if layout is None else layout.head_keep_blocks,
        routes_per_query=routes_per_query,
        block_lengths=block_lengths,
        sparse_key_blocks=sparse_key_blocks,
        sparse_query_blocks=sparse_query_blocks,
        logical_sequence_length=logical_sequence_length,
        per_query_routes=ratio_profile.is_zero,
        num_query_heads=resolved_query_heads,
    )
    return PreparedQuantizedSparsePiperContext(
        route_layout=layout,
        key_summary=key_summary[:, :, :route_key_blocks],
        key_aux=key_aux[:, :, :route_key_blocks],
        routing_mode=routing_mode,
        kernel_context=kernel_context,
        backend=resolved_backend,
        pooled_value=pooled_value,
        coarse_scale=coarse_scale,
        force_block_mask=force_block_mask,
        per_query_route_indices=routes_4d,
        per_query_route_counts=counts_3d,
    )


def prepare_quantized_sparse_piper_query(
    context: PreparedQuantizedSparsePiperContext,
    query: torch.Tensor,
    query_scale: torch.Tensor,
    query_summary: torch.Tensor | None = None,
    *,
    global_block_offset: int,
    logical_sequence_length: int | None = None,
    validate: bool = True,
) -> tuple[PreparedSparseOperands, torch.Tensor | None]:
    """Bind (and route when sparse) one compact Q chunk against global K/V state."""
    if validate:
        validate_quantized_sparse_piper_query(
            query,
            query_scale,
            context.kernel_context,
            global_block_offset=global_block_offset,
            logical_sequence_length=logical_sequence_length if context.is_dense else None,
        )
    if context.is_dense:
        return (
            PreparedSparseOperands(
                context=context.kernel_context,
                query=PreparedQueryOperands(
                    data=query,
                    scale=query_scale,
                    routes=None,
                    global_block_offset=global_block_offset,
                    route_counts=None,
                    logical_sequence_length=logical_sequence_length,
                ),
                backend=context.backend,
            ),
            None,
        )
    route_counts: torch.Tensor | None = None
    coarse_output: torch.Tensor | None = None
    assert context.key_summary is not None
    assert context.key_aux is not None
    assert context.routing_mode is not None
    batch, heads, storage_rows, head_dim = query.shape
    query_blocks = storage_rows // TILE_ROWS
    resolved_summary = query_summary
    if validate and (
        not context.kernel_context.per_query_routes or context.pooled_value is not None
    ):
        resolved_summary = validate_query_summary(
            query_summary,
            batch=batch,
            heads=heads,
            query_blocks=query_blocks,
            head_dim=head_dim,
            device=context.kernel_context.key.device,
        )
    if context.kernel_context.per_query_routes:
        assert context.per_query_route_indices is not None
        assert context.per_query_route_counts is not None
        chunk_slice = slice(global_block_offset, global_block_offset + query_blocks)
        route_indices = context.per_query_route_indices[:, :, chunk_slice]
        route_counts = context.per_query_route_counts[:, :, chunk_slice]
        if context.pooled_value is not None:
            assert resolved_summary is not None
            assert context.coarse_scale is not None
            coarse_output = _coarse_blocks_from_summaries(
                resolved_summary,
                context.key_summary,
                context.key_aux,
                context.pooled_value,
                routing_mode=context.routing_mode,
                coarse_scale=context.coarse_scale,
                backend=context.backend,
            )
    else:
        assert context.route_layout is not None
        assert resolved_summary is not None
        force_block_mask = context.force_block_mask
        if force_block_mask is not None:
            force_block_mask = force_block_mask[
                global_block_offset : global_block_offset + query_blocks
            ]
        if context.pooled_value is None:
            routed = packed_routes_from_summaries(
                resolved_summary,
                context.key_summary,
                context.key_aux,
                context.route_layout,
                context.routing_mode,
                force_block_mask=force_block_mask,
                validate=False,
                backend=context.backend,
            )
        else:
            assert context.coarse_scale is not None
            routed, coarse_output = _packed_routes_and_coarse_from_summaries(
                resolved_summary,
                context.key_summary,
                context.key_aux,
                context.pooled_value,
                context.route_layout,
                sparse_key_blocks=context.kernel_context.sparse_key_blocks,
                coarse_scale=context.coarse_scale,
                routing_mode=context.routing_mode,
                force_block_mask=force_block_mask,
                backend=context.backend,
            )
        route_indices = routed.indices
    return (
        PreparedSparseOperands(
            context=context.kernel_context,
            query=PreparedQueryOperands(
                data=query,
                scale=query_scale,
                routes=route_indices,
                global_block_offset=global_block_offset,
                route_counts=route_counts,
                logical_sequence_length=None,
            ),
            backend=context.backend,
        ),
        coarse_output,
    )


def prepare_quantized_dense_piper_context(  # noqa: PLR0913
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    value: torch.Tensor,
    value_scale_multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    *,
    logical_sequence_length: int,
    num_query_heads: int,
    backend: SparsePiperBackend | None = None,
    validate: bool = True,
) -> PreparedQuantizedSparsePiperContext:
    """Prepare global K/V state for dense full-keep K64 attention over Q chunks."""
    resolved_backend = require_attention_backend(key) if backend is None else backend
    if validate:
        validate_quantized_kv_storage(
            key,
            key_scale,
            key_center,
            key_center_scale,
            value,
            value_scale_multiplier,
            value_mean,
            sparse_key_blocks=0,
            logical_sequence_length=logical_sequence_length,
            is_dense_mode=True,
            num_query_heads=num_query_heads,
        )
    kernel_context = PreparedContextOperands(
        key=key,
        value=value,
        key_scale=key_scale,
        key_center=key_center,
        key_center_scale=key_center_scale,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        route_head_offsets=None,
        head_keep_blocks=None,
        routes_per_query=0,
        block_lengths=None,
        sparse_key_blocks=0,
        sparse_query_blocks=None,
        logical_sequence_length=logical_sequence_length,
        per_query_routes=False,
        num_query_heads=num_query_heads,
    )
    return PreparedQuantizedSparsePiperContext(
        kernel_context=kernel_context,
        backend=resolved_backend,
    )


def build_dense_context(
    key: PreparedKeyOperands,
    value: PreparedValueOperands,
    *,
    num_query_heads: int,
    backend: SparsePiperBackend | None = None,
    validate: bool = True,
) -> PreparedQuantizedSparsePiperContext:
    """Assemble a dense K64 attention context from separately prepared K and V operands."""
    if validate:
        if key.block_lengths is not None or value.block_lengths is not None:
            raise ValueError("dense Piper context does not support block_lengths")
        if key.logical_sequence_length != value.logical_sequence_length:
            raise ValueError(
                "dense Piper key and value logical sequence lengths must match, "
                f"got {key.logical_sequence_length}/{value.logical_sequence_length}"
            )
    return prepare_quantized_dense_piper_context(
        key.key,
        key.key_scale,
        key.key_center,
        key.key_center_scale,
        value.value,
        value.value_scale_multiplier,
        value.value_mean,
        logical_sequence_length=key.logical_sequence_length,
        num_query_heads=num_query_heads,
        backend=backend,
        validate=validate,
    )


def resolve_dense_launch_inputs(
    *,
    query_end: int,
    key_length: int,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    lse: torch.Tensor | None = None,
) -> DenseLaunchInputs:
    """Resolve dense launch window mode, downgrading causal to windowed when Q exceeds K."""
    eff_left, eff_right, window_mode = normalize_window_bounds(
        is_causal,
        window_left,
        window_right,
    )
    if window_mode == "causal" and query_end > key_length:
        window_mode = "windowed"
    return DenseLaunchInputs(
        lse=lse,
        window_mode=window_mode,
        window_left=eff_left,
        window_right=eff_right,
    )


def _normalize_dense_window(
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
) -> tuple[int | None, int | None, WindowMode]:
    """Validate and collapse ``(is_causal, window_left, window_right)``."""
    eff_left = (
        None
        if window_left is None
        else validate_nonnegative_int(
            window_left,
            "Piper Attention window_left must be a nonnegative integer",
        )
    )
    eff_right = (
        None
        if window_right is None
        else validate_nonnegative_int(
            window_right,
            "Piper Attention window_right must be a nonnegative integer",
        )
    )
    return normalize_window_bounds(is_causal, eff_left, eff_right)


def run_dense_k64_attention(  # noqa: PLR0913
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    backend: SparsePiperBackend | None = None,
    validate: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run dense full-keep attention on the Unified K64 Piper engine."""
    if validate:
        if not isinstance(is_causal, bool):
            raise TypeError("Piper Attention is_causal must be a bool")
        if not isinstance(return_lse, bool):
            raise TypeError("Piper Attention return_lse must be a bool")
        eff_scale = validate_attention_inputs(
            "Piper Attention", query, key, value, scale, is_causal
        )
        validate_attention_sinks(
            "Piper Attention", sinks, heads=query.shape[2], device=query.device
        )
        eff_left, eff_right, _ = _normalize_dense_window(
            is_causal,
            window_left,
            window_right,
        )
    else:
        eff_scale = query.shape[-1] ** -0.5 if scale is None else scale
        eff_left, eff_right, _ = normalize_window_bounds(
            is_causal,
            window_left,
            window_right,
        )
    resolved_backend = select_attention_backend(query) if backend is None else backend
    if resolved_backend is None:
        raise ValueError(
            f"Piper Attention requires a supported CUDA or ROCm GPU, got {query.device}"
        )
    target_out = (
        torch.empty(query.shape, dtype=query.dtype, device=query.device)
        if output is None
        else output
    )
    target_lse = (
        (
            torch.empty(
                query.shape[:3],
                dtype=torch.float32,
                device=query.device,
            )
            if lse is None
            else lse
        )
        if return_lse
        else None
    )
    if query.shape[0] > 0:
        query_bhsd = query.transpose(1, 2)
        key_bhsd = key.transpose(1, 2)
        value_bhsd = value.transpose(1, 2)
        prepared = resolved_backend.prepare(
            query_bhsd,
            eff_scale,
            sparse_key_blocks=0,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            emit_summaries=False,
        ).as_dense(backend=resolved_backend)
        dense_launch = resolve_dense_launch_inputs(
            query_end=query.shape[1],
            key_length=key.shape[1],
            is_causal=is_causal,
            window_left=eff_left,
            window_right=eff_right,
            lse=None if target_lse is None else target_lse.transpose(1, 2),
        )
        resolved_backend.launch_attention(
            prepared.context,
            prepared.query,
            target_out.transpose(1, 2),
            sinks=sinks,
            dense=dense_launch,
        )
    if return_lse:
        assert target_lse is not None
        return target_out, target_lse
    return target_out


def launch_quantized_sparse_piper_attention(
    prepared: PreparedSparseOperands,
    output: torch.Tensor,
    *,
    query_block_offset: int = 0,
    query_block_count: int | None = None,
    coarse_output: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    dense: DenseLaunchInputs | None = None,
    backend: SparsePiperBackend | None = None,
) -> None:
    """Launch a prepared quantized Unified-K64 Piper query range."""
    resolved_backend = (
        backend
        if backend is not None
        else (
            prepared.backend
            if prepared.backend is not None
            else require_attention_backend(prepared.context.key)
        )
    )
    resolved_backend.launch_attention(
        prepared.context,
        prepared.query,
        output,
        query_block_offset=query_block_offset,
        query_block_count=query_block_count,
        coarse_output=coarse_output,
        coarse_gate=coarse_gate,
        sinks=sinks,
        dense=dense,
    )


__all__ = [
    "PreparedQuantizedSparsePiperContext",
    "build_dense_context",
    "build_force_block_bitmask",
    "launch_quantized_sparse_piper_attention",
    "prepare_quantized_dense_piper_context",
    "prepare_quantized_sparse_piper_context",
    "prepare_quantized_sparse_piper_query",
    "require_attention_backend",
    "resolve_dense_launch_inputs",
    "run_coarse_blocks",
    "run_dense_k64_attention",
    "run_sparse_piper_attention",
    "select_attention_backend",
    "select_minmax_scores",
    "select_route_selector",
    "select_sequence_summaries",
    "supports_target",
    "use_fused_operand_preparation",
]
