"""Shared quantized sparse-Piper storage validation; no accelerator runtime."""

from __future__ import annotations

import torch

from piper_kernels.attention._validation import (
    validate_attention_sinks,
    validate_lse_buffer,
    validate_nonoverlapping_strides,
)

from .contracts import (
    TILE_ROWS,
    DenseLaunchInputs,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValidatedAttentionOperands,
)
from .validation import SUPPORTED_DTYPES

_VALID_WINDOW_MODES: frozenset[str] = frozenset({"none", "causal", "windowed"})
_INT64_MAX = (1 << 63) - 1


def _validate_window_bound(value: int | None, name: str) -> int:
    if value is None:
        return -1
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"sparse Piper {name} must be an integer or None")
    if value < 0 or value > _INT64_MAX:
        raise ValueError(f"sparse Piper {name} must be nonnegative")
    return value


def _resolve_query_block_range(
    query_state: PreparedQueryOperands,
    query_block_offset: int,
    query_block_count: int | None,
) -> tuple[int, int, int]:
    """Validate a local launch range and return its size and global offset."""
    stored_query_blocks = query_state.data.shape[2] // TILE_ROWS
    if isinstance(query_block_offset, bool) or not isinstance(query_block_offset, int):
        raise TypeError("sparse Piper query block offset must be an integer")
    if query_block_count is not None and (
        isinstance(query_block_count, bool) or not isinstance(query_block_count, int)
    ):
        raise TypeError("sparse Piper query block count must be an integer or None")
    if not 0 <= query_block_offset < stored_query_blocks:
        raise ValueError("sparse Piper query block offset must fit the prepared query storage")
    resolved_query_block_count = (
        stored_query_blocks - query_block_offset if query_block_count is None else query_block_count
    )
    if (
        resolved_query_block_count < 1
        or query_block_offset + resolved_query_block_count > stored_query_blocks
    ):
        raise ValueError("sparse Piper query block range must fit the prepared query storage")
    return (
        stored_query_blocks,
        resolved_query_block_count,
        query_state.global_block_offset + query_block_offset,
    )


def validate_attention_launch(  # noqa: PLR0912, PLR0915
    context: PreparedContextOperands,
    query_state: PreparedQueryOperands,
    output: torch.Tensor,
    query_block_offset: int,
    query_block_count: int | None,
    coarse_output: torch.Tensor | None,
    coarse_gate: torch.Tensor | None,
    sinks: torch.Tensor | None = None,
    *,
    dense: DenseLaunchInputs | None = None,
) -> ValidatedAttentionOperands:
    """Validate output, LSE, window, epilogue, and range metadata for prepared operands."""
    opts = DenseLaunchInputs() if dense is None else dense
    lse = opts.lse
    window_mode = opts.window_mode
    window_left = opts.window_left
    window_right = opts.window_right
    query = query_state.data
    batch, heads, query_storage_sequence_length, head_dim = query.shape
    logical_sequence_length = context.logical_sequence_length
    storage_sequence_length = context.key.shape[2]
    has_block_lengths = context.block_lengths is not None
    stored_query_blocks, resolved_query_block_count, global_query_block_offset = (
        _resolve_query_block_range(
            query_state,
            query_block_offset,
            query_block_count,
        )
    )
    if has_block_lengths:
        output_sequence_length = resolved_query_block_count * TILE_ROWS
    elif query_state.logical_sequence_length is not None:
        output_sequence_length = min(
            resolved_query_block_count * TILE_ROWS,
            query_state.logical_sequence_length - query_block_offset * TILE_ROWS,
        )
    else:
        output_sequence_length = min(
            resolved_query_block_count * TILE_ROWS,
            logical_sequence_length - global_query_block_offset * TILE_ROWS,
        )
    if output_sequence_length < 1:
        raise ValueError("sparse Piper query block range must contain at least one logical row")
    output_shape = (batch, heads, output_sequence_length, head_dim)
    if (
        output.layout is not torch.strided
        or output.shape != output_shape
        or output.dtype not in SUPPORTED_DTYPES
        or output.device != query.device
        or output.stride(-1) != 1
    ):
        raise ValueError("sparse Piper output must match the query block range")
    validate_nonoverlapping_strides(
        output,
        output_shape,
        "sparse Piper output must use nonoverlapping storage",
    )
    if lse is not None:
        validate_lse_buffer(
            "sparse Piper",
            lse,
            shape=(batch, heads, output_sequence_length),
            device=query.device,
            output=output,
        )
    skip_dense_routing = (not context.per_query_routes) and context.routes_per_query == 0
    if window_mode not in _VALID_WINDOW_MODES:
        raise ValueError(
            f"sparse Piper window_mode must be none/causal/windowed, got {window_mode}"
        )
    encoded_window_left = _validate_window_bound(window_left, "window_left")
    encoded_window_right = _validate_window_bound(window_right, "window_right")
    if window_mode != "none":
        if not skip_dense_routing or has_block_lengths:
            raise ValueError(
                "sparse Piper causal/windowed masks require dense full-keep mode "
                "without block_lengths"
            )
        if (
            window_mode == "causal"
            and global_query_block_offset * TILE_ROWS + output_sequence_length
            > logical_sequence_length
        ):
            raise ValueError("sparse Piper causal query window must fit the key sequence")
    has_coarse_residual = coarse_output is not None or coarse_gate is not None
    if (coarse_output is None) != (coarse_gate is None):
        raise ValueError("coarse output and coarse gate must be supplied together")
    if has_coarse_residual:
        assert coarse_output is not None
        assert coarse_gate is not None
        if (
            coarse_output.shape != (batch, heads, stored_query_blocks, head_dim)
            or coarse_output.dtype is not torch.float32
            or coarse_output.device != query.device
            or coarse_output.stride(-1) != 1
        ):
            raise ValueError("sparse Piper coarse output must be FP32 [batch,heads,Q64,D]")
        if (
            coarse_gate.shape != (batch, output_sequence_length, heads, head_dim)
            or coarse_gate.dtype is not output.dtype
            or coarse_gate.device != query.device
            or coarse_gate.stride(-1) != 1
        ):
            raise ValueError("sparse Piper coarse gate must match the local attention output")
    validate_attention_sinks(
        "sparse Piper",
        sinks,
        heads=heads,
        device=query.device,
    )
    resolved_sinks = (
        None
        if sinks is None
        else (
            torch.resolve_neg(torch.resolve_conj(sinks))
            if (sinks.is_neg() or sinks.is_conj())
            else sinks
        )
    )
    has_dense_query_suffix = context.sparse_query_blocks is not None
    sparse_query_blocks = (
        storage_sequence_length // TILE_ROWS
        if context.sparse_query_blocks is None
        else context.sparse_query_blocks
    )
    mask_ragged_tail = (
        window_mode == "none"
        and not has_block_lengths
        and logical_sequence_length != storage_sequence_length
    )
    resolved_coarse_output = context.key_scale if coarse_output is None else coarse_output
    if coarse_gate is None:
        resolved_coarse_gate = output
    elif coarse_gate.is_neg() or coarse_gate.is_conj():
        resolved_coarse_gate = torch.resolve_neg(torch.resolve_conj(coarse_gate))
    else:
        resolved_coarse_gate = coarse_gate
    if context.per_query_routes:
        route_counts = query_state.route_counts
        if route_counts is None or query_state.routes is None:
            raise ValueError("per-query sparse routes require routes and route_counts")
        routes_operand = query_state.routes
        head_keep_blocks_operand = None
        route_head_offsets_operand = None
        b_route, h_route, _q_route, _cap = routes_operand.shape
        route_strides = (
            0 if b_route == 1 else routes_operand.stride(0),
            routes_operand.stride(2),
            routes_operand.stride(3),
        )
        route_head_stride = 0 if h_route == 1 else routes_operand.stride(1)
        route_head_group_size = 1 if h_route in (1, heads) else heads // h_route
        route_count_strides = (
            0 if b_route == 1 else route_counts.stride(0),
            0 if h_route == 1 else route_counts.stride(1),
            route_counts.stride(2),
        )
        block_lengths_operand = (
            route_counts if context.block_lengths is None else context.block_lengths
        )
    elif skip_dense_routing and query_state.routes is None:
        route_counts = None
        routes_operand = context.key_scale
        head_keep_blocks_operand = None
        route_head_offsets_operand = None
        route_strides = (0, 0, 0)
        route_head_stride = 0
        route_head_group_size = 1
        route_count_strides = (0, 0, 0)
        block_lengths_operand = (
            context.key_scale if context.block_lengths is None else context.block_lengths
        )
    else:
        assert query_state.routes is not None
        assert context.head_keep_blocks is not None
        route_counts = None
        routes_operand = query_state.routes
        head_keep_blocks_operand = context.head_keep_blocks
        route_head_offsets_operand = context.route_head_offsets
        route_strides = (
            routes_operand.stride(0),
            routes_operand.stride(1),
            routes_operand.stride(2),
        )
        route_head_stride = 0
        route_head_group_size = 1
        route_count_strides = (0, 0, 0)
        block_lengths_operand = (
            context.head_keep_blocks if context.block_lengths is None else context.block_lengths
        )
    return ValidatedAttentionOperands(
        batch=batch,
        heads=heads,
        head_dim=head_dim,
        query_block_offset=query_block_offset,
        query_block_count=resolved_query_block_count,
        global_query_block_offset=global_query_block_offset,
        query_storage_sequence_length=query_storage_sequence_length,
        storage_sequence_length=storage_sequence_length,
        output_sequence_length=output_sequence_length,
        logical_sequence_length=logical_sequence_length,
        sparse_key_blocks=context.sparse_key_blocks,
        sparse_query_blocks=sparse_query_blocks,
        routes=routes_operand,
        head_keep_blocks=head_keep_blocks_operand,
        route_head_offsets=route_head_offsets_operand,
        route_strides=route_strides,
        route_head_stride=route_head_stride,
        route_head_group_size=route_head_group_size,
        route_counts=route_counts,
        route_count_strides=route_count_strides,
        per_query_routes=context.per_query_routes,
        output_strides=(output.stride(0), output.stride(1), output.stride(2)),
        coarse_strides=(
            (0, 0, 0)
            if coarse_output is None
            else (
                coarse_output.stride(0),
                coarse_output.stride(1),
                coarse_output.stride(2),
            )
        ),
        gate_strides=(
            (0, 0, 0)
            if coarse_gate is None
            else (
                resolved_coarse_gate.stride(0),
                resolved_coarse_gate.stride(2),
                resolved_coarse_gate.stride(1),
            )
        ),
        sink_stride=0 if resolved_sinks is None else resolved_sinks.stride(0),
        lse_strides=(0, 0, 1) if lse is None else (lse.stride(0), lse.stride(1), lse.stride(2)),
        coarse_output=resolved_coarse_output,
        coarse_gate=resolved_coarse_gate,
        sinks=resolved_sinks,
        lse=lse,
        block_lengths=block_lengths_operand,
        mask_block_lengths=has_block_lengths,
        mask_ragged_tail=mask_ragged_tail,
        has_dense_query_suffix=has_dense_query_suffix,
        apply_coarse_residual=has_coarse_residual,
        has_sink=sinks is not None,
        store_lse=lse is not None,
        skip_dense_routing=skip_dense_routing,
        window_mode=window_mode,
        window_left=encoded_window_left,
        window_right=encoded_window_right,
    )
