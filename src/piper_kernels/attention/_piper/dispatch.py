"""Unified host dispatch and quantized-operand orchestration for Piper Attention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch._guards import detect_fake_mode

from piper_kernels._triton import runtime
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import validate_nonnegative_int
from piper_kernels.attention._validation import (
    normalize_window_bounds,
    validate_attention_inputs,
    validate_attention_sinks,
)

from ._amd.tuning import resolve_arch_tuning as resolve_amd_tuning
from ._budget import _resolve_route_layout, _ResolvedRouteLayout, _SparsePiperRatioProfile
from ._launch import (
    compile_merge_attention_lse,
    launch_merge_attention_lse_chunk,
    launch_triton_lse_merge,
    pytorch_merge_attention_lse,
)
from ._nvidia.tuning import resolve_arch_tuning as resolve_nvidia_tuning
from ._prepared import (
    _prepare_sparse_piper_context_from_quantized,
    _prepare_sparse_piper_query_from_quantized,
)
from ._routing import (
    _coarse_blocks_from_summaries,
    _compute_coarse_blocks_unchecked,
    build_force_block_bitmask,
    packed_routes_and_coarse_from_summaries,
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
    PreparedSparseOperands,
    PrepInputs,
    SparsePiperBackend,
    WindowMode,
    validate_routing_mode,
)
from .kernels import REDUCE_NUM_WARPS
from .validation import (
    SUPPORTED_DTYPES,
    can_launch_merge_attention_lse,
    normalize_per_query_routes,
    validate_coarse_key_blocks,
    validate_force_blocks,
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
            sequence_length=query.shape[2],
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
    layout: _ResolvedRouteLayout | None,
    *,
    sparse_key_blocks: int,
    sparse_query_blocks: int | None,
    scale: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    backend: SparsePiperBackend | None = None,
) -> torch.Tensor:
    """Execute validated sparse routing and native attention outside Dynamo tracing."""
    resolved_backend = select_attention_backend(query) if backend is None else backend
    if resolved_backend is None:
        raise ValueError(
            f"Sparse Piper Attention requires a supported CUDA or ROCm GPU, got {query.device}"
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
        ).with_per_query_routes(routes_4d, counts_3d, backend=resolved_backend)
        resolved_backend.launch_attention(
            prepared.context, prepared.query, output.transpose(1, 2), sinks=sinks
        )
        return output
    sparse_key_rows = sparse_key_blocks * TILE_ROWS
    sparse_key = key_bhsd[:, :, :sparse_key_rows]
    force_block_mask = None
    if force_block_indices is not None and not layout.keeps_all_blocks(sparse_key_blocks):
        assert force_block_counts is not None
        force_block_mask = build_force_block_bitmask(
            force_block_indices, force_block_counts, sparse_key_blocks
        )
    fuse_summaries = not layout.keeps_all_blocks(
        sparse_key_blocks
    ) and use_fused_operand_preparation(
        query_bhsd,
        key_bhsd,
        routing_mode,
        backend=resolved_backend,
    )
    if not fuse_summaries:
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
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    start_head: int = 0,
    end_head: int | None = None,
    backend: SparsePiperBackend | None = None,
) -> PreparedQuantizedSparsePiperContext:
    """Prepare global K/V and routing state without requiring materialized Q."""
    resolved_backend = require_attention_backend(key) if backend is None else backend
    validate_routing_mode(routing_mode)
    pooled_value = None
    if coarse_scale is None and coarse_key_blocks is None:
        route_key_blocks = sparse_key_blocks
    else:
        if coarse_scale is None or coarse_key_blocks is None:
            raise ValueError("coarse output requires a scale and a key block scope")
        validate_coarse_key_blocks(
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
            0 if layout.keeps_all_blocks(sparse_key_blocks) else layout.routes_per_query
        )
        if force_block_indices is not None and not layout.keeps_all_blocks(sparse_key_blocks):
            assert force_block_counts is not None
            force_block_mask = build_force_block_bitmask(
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
        sparse_key_blocks=sparse_key_blocks,
        routes_per_query=routes_per_query,
        logical_sequence_length=logical_sequence_length,
        block_lengths=block_lengths,
        sparse_query_blocks=sparse_query_blocks,
        per_query_routes=ratio_profile.is_zero,
        num_query_heads=slice_heads,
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
) -> tuple[PreparedSparseOperands, torch.Tensor | None]:
    """Bind (and route when sparse) one compact Q chunk against global K/V state."""
    if context.is_dense:
        return (
            PreparedSparseOperands(
                context=context.kernel_context,
                query=_prepare_sparse_piper_query_from_quantized(
                    query,
                    query_scale,
                    None,
                    context.kernel_context,
                    global_block_offset=global_block_offset,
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
    if context.kernel_context.per_query_routes:
        assert context.per_query_route_indices is not None
        assert context.per_query_route_counts is not None
        chunk_slice = slice(global_block_offset, global_block_offset + query.shape[2] // TILE_ROWS)
        route_indices = context.per_query_route_indices[:, :, chunk_slice]
        route_counts = context.per_query_route_counts[:, :, chunk_slice]
        if context.pooled_value is not None:
            assert query_summary is not None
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
        assert query_summary is not None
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
                force_block_mask=force_block_mask,
            )
            routed = routed_with_coarse.routes
            coarse_output = routed_with_coarse.coarse_output
        route_indices = routed.indices
    return (
        PreparedSparseOperands(
            context=context.kernel_context,
            query=_prepare_sparse_piper_query_from_quantized(
                query,
                query_scale,
                route_indices,
                context.kernel_context,
                global_block_offset=global_block_offset,
                route_counts=route_counts,
            ),
            backend=context.backend,
        ),
        coarse_output,
    )


def prepare_quantized_dense_piper_context(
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
) -> PreparedQuantizedSparsePiperContext:
    """Prepare global K/V state for dense full-keep K64 attention over Q chunks."""
    resolved_backend = require_attention_backend(key) if backend is None else backend
    kernel_context = _prepare_sparse_piper_context_from_quantized(
        key,
        key_scale,
        key_center,
        key_center_scale,
        value,
        value_scale_multiplier,
        value_mean,
        None,
        None,
        sparse_key_blocks=0,
        routes_per_query=0,
        logical_sequence_length=logical_sequence_length,
        per_query_routes=False,
        num_query_heads=num_query_heads,
    )
    return PreparedQuantizedSparsePiperContext(
        kernel_context=kernel_context,
        backend=resolved_backend,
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
        eff_left, eff_right, window_mode = _normalize_dense_window(
            is_causal,
            window_left,
            window_right,
        )
    else:
        eff_scale = query.shape[-1] ** -0.5 if scale is None else scale
        eff_left, eff_right, window_mode = normalize_window_bounds(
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
        resolved_backend.launch_attention(
            prepared.context,
            prepared.query,
            target_out.transpose(1, 2),
            sinks=sinks,
            dense=DenseLaunchInputs(
                lse=None if target_lse is None else target_lse.transpose(1, 2),
                window_mode=window_mode,
                window_left=eff_left,
                window_right=eff_right,
            ),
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


def run_merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    *,
    sinks: torch.Tensor | None,
    ref_shape: tuple[int, ...],
    ref_dtype: torch.dtype,
    ref_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused Triton multi-wave LSE merge when eligible, else differentiable PyTorch."""
    ref_lse_shape = ref_shape[:-1]
    all_inputs = (*outputs, *lses) if sinks is None else (*outputs, *lses, sinks)
    acc_dtype = (
        torch.float64
        if ref_dtype is torch.float64
        or any(lse.dtype is torch.float64 for lse in lses)
        or (sinks is not None and sinks.dtype is torch.float64)
        else torch.float32
    )
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_inputs)
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode(all_inputs) is not None)
    triton_ok = (
        (ref_device.type == "cuda")
        and (not needs_grad)
        and (acc_dtype is torch.float32)
        and (not is_standalone_fake)
        and (is_compiling or not any(t.is_neg() or t.is_conj() for t in all_inputs))
    )
    if triton_ok and (is_compiling or runtime.supports_device(ref_device)):
        if is_compiling:
            outputs = [torch.resolve_neg(torch.resolve_conj(t)) for t in outputs]
            lses = [torch.resolve_neg(torch.resolve_conj(t)) for t in lses]
            if sinks is not None:
                sinks = torch.resolve_neg(torch.resolve_conj(sinks))
        sinks_expanded = None if sinks is None else sinks.expand(ref_lse_shape)
        if ref_shape[-1] > 0 and can_launch_merge_attention_lse(
            outputs, lses, sinks=sinks_expanded
        ):
            return launch_triton_lse_merge(
                outputs,
                lses,
                sinks_expanded,
                ref_shape=ref_shape,
                ref_lse_shape=ref_lse_shape,
                ref_dtype=ref_dtype,
                ref_device=ref_device,
                num_warps=REDUCE_NUM_WARPS,
            )

    return pytorch_merge_attention_lse(
        outputs,
        lses,
        sinks=sinks,
        ref_shape=ref_shape,
        ref_dtype=ref_dtype,
        ref_device=ref_device,
        acc_dtype=acc_dtype,
    )


__all__ = [
    "PreparedQuantizedSparsePiperContext",
    "build_force_block_bitmask",
    "compile_merge_attention_lse",
    "launch_merge_attention_lse_chunk",
    "launch_quantized_sparse_piper_attention",
    "prepare_quantized_dense_piper_context",
    "prepare_quantized_sparse_piper_context",
    "prepare_quantized_sparse_piper_query",
    "require_attention_backend",
    "run_coarse_blocks",
    "run_dense_k64_attention",
    "run_merge_attention_lse",
    "run_sparse_piper_attention",
    "select_attention_backend",
    "select_minmax_scores",
    "select_route_selector",
    "select_sequence_summaries",
    "supports_target",
    "use_fused_operand_preparation",
]
