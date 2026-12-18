"""Shared quantized sparse-Piper storage validation; no accelerator runtime."""

from __future__ import annotations

import torch

from piper_kernels.attention._validation import (
    validate_attention_sinks,
    validate_lse_buffer,
    validate_nonoverlapping_strides,
)

from .contracts import (
    SUPPORTED_HEAD_DIMS,
    TILE_ROWS,
    DenseLaunchInputs,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValidatedAttentionOperands,
    padded_sequence_length,
    value_storage_shape,
)
from .validation import SUPPORTED_DTYPES, validate_force_blocks, validate_sparse_query_blocks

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
    resolved_coarse_gate = output if coarse_gate is None else coarse_gate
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
            else (coarse_gate.stride(0), coarse_gate.stride(2), coarse_gate.stride(1))
        ),
        sink_stride=0 if sinks is None else sinks.stride(0),
        lse_strides=(0, 0, 1) if lse is None else (lse.stride(0), lse.stride(1), lse.stride(2)),
        coarse_output=resolved_coarse_output,
        coarse_gate=resolved_coarse_gate,
        sinks=sinks,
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


def _prepare_sparse_piper_context_from_quantized(  # noqa: C901, PLR0912, PLR0913, PLR0915
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    value: torch.Tensor,
    value_scale_multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    head_keep_blocks: torch.Tensor | None,
    route_head_offsets: torch.Tensor | None,
    *,
    sparse_key_blocks: int,
    routes_per_query: int,
    logical_sequence_length: int,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    per_query_routes: bool = False,
    num_query_heads: int | None = None,
) -> PreparedContextOperands:
    """Validate sequence-global quantized K/V storage and routing policy."""
    if key.ndim != 4 or key.dtype is not torch.int8:
        raise ValueError("quantized sparse Piper K must be [batch,heads,storage_sequence,D] INT8")
    batch, heads, storage_sequence_length, head_dim = key.shape
    if (
        head_dim not in SUPPORTED_HEAD_DIMS
        or storage_sequence_length < TILE_ROWS
        or storage_sequence_length % TILE_ROWS
    ):
        raise ValueError("quantized sparse Piper requires K64-aligned D64/D128/D256 key storage")
    is_dense_mode = (not per_query_routes) and routes_per_query == 0 and sparse_key_blocks == 0
    if block_lengths is None:
        min_logical = 1 if is_dense_mode else TILE_ROWS
        if (
            logical_sequence_length < min_logical
            or logical_sequence_length > storage_sequence_length
            or padded_sequence_length(logical_sequence_length) != storage_sequence_length
        ):
            raise ValueError("quantized sparse Piper storage must be the padded logical sequence")
    elif not 1 <= logical_sequence_length <= storage_sequence_length:
        raise ValueError("quantized sparse Piper logical length must fit block-length storage")
    if (
        value.shape != value_storage_shape(batch, heads, storage_sequence_length, head_dim)
        or value.dtype is not torch.int8
    ):
        raise ValueError("quantized sparse Piper V must be [batch,heads,K64,D,64] INT8")
    tile_count = storage_sequence_length // TILE_ROWS
    if key_scale.shape != (batch, heads, storage_sequence_length):
        raise ValueError("quantized sparse Piper K scales must contain one value per token")
    if (
        key_center.shape != (batch, heads, tile_count, 2, head_dim)
        or key_center.dtype is not torch.int8
    ):
        raise ValueError("quantized sparse Piper K centers must be [batch,heads,K64,2,D] INT8")
    if key_center_scale.shape != (batch, heads, tile_count, 2):
        raise ValueError("quantized sparse Piper K center scales must contain two values per K64")
    if value_scale_multiplier.shape != (batch, heads, storage_sequence_length):
        raise ValueError("quantized sparse Piper V scales must contain one value per token")
    if (
        value_mean.shape != (batch, heads, tile_count, head_dim)
        or value_mean.dtype is not torch.bfloat16
    ):
        raise ValueError("quantized sparse Piper V mean must be [batch,heads,K64,D] BF16")
    if block_lengths is not None and (
        block_lengths.shape != (tile_count,) or block_lengths.dtype is not torch.int32
    ):
        raise ValueError("quantized sparse Piper block lengths must be one INT32 value per K64")
    scales = key_scale, key_center_scale, value_scale_multiplier
    if any(scale.dtype is not torch.float32 for scale in scales):
        raise ValueError("quantized sparse Piper scales must use FP32")
    tensors = (
        key,
        key_center,
        value,
        value_mean,
        *scales,
        *((head_keep_blocks,) if head_keep_blocks is not None else ()),
        *((route_head_offsets,) if route_head_offsets is not None else ()),
        *((block_lengths,) if block_lengths is not None else ()),
    )
    if any(tensor.device != key.device for tensor in tensors):
        raise ValueError("quantized sparse Piper operands must share a device")
    if any(tensor.layout is not torch.strided or not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("quantized sparse Piper operands must be contiguous strided tensors")
    complete_blocks = (
        tile_count if block_lengths is not None else logical_sequence_length // TILE_ROWS
    )
    if is_dense_mode:
        if sparse_key_blocks != 0:
            raise ValueError("quantized dense K64 context requires sparse_key_blocks == 0")
    elif not 1 <= sparse_key_blocks <= complete_blocks:
        raise ValueError("quantized sparse Piper prefix must fit the complete K64 blocks")
    total_query_blocks = (
        tile_count
        if block_lengths is not None
        else (logical_sequence_length + TILE_ROWS - 1) // TILE_ROWS
    )
    validate_sparse_query_blocks(
        sparse_query_blocks,
        query_blocks=total_query_blocks,
        context="quantized sparse Piper",
    )
    if per_query_routes or (
        is_dense_mode and head_keep_blocks is None and route_head_offsets is None
    ):
        if (
            num_query_heads is None
            or num_query_heads < 1
            or heads < 1
            or num_query_heads % heads != 0
        ):
            raise ValueError("quantized sparse Piper requires query heads divisible by KV heads")
        resolved_query_heads = num_query_heads
    else:
        if (
            head_keep_blocks is None
            or head_keep_blocks.ndim != 1
            or head_keep_blocks.numel() < 1
            or heads < 1
            or head_keep_blocks.numel() % heads
            or head_keep_blocks.dtype is not torch.int32
        ):
            raise ValueError(
                "quantized sparse Piper head keep blocks must be one INT32 value per head"
            )
        if (
            route_head_offsets is None
            or route_head_offsets.shape != (head_keep_blocks.numel() + 1,)
            or route_head_offsets.dtype is not torch.int32
        ):
            raise ValueError("quantized sparse Piper route offsets must be an INT32 head vector")
        resolved_query_heads = head_keep_blocks.numel()
    if routes_per_query < 0:
        raise ValueError("route count must be nonnegative")

    return PreparedContextOperands(
        key=key,
        value=value,
        key_scale=key_scale,
        key_center=key_center,
        key_center_scale=key_center_scale,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        route_head_offsets=route_head_offsets,
        head_keep_blocks=head_keep_blocks,
        routes_per_query=routes_per_query,
        block_lengths=block_lengths,
        sparse_key_blocks=sparse_key_blocks,
        sparse_query_blocks=sparse_query_blocks,
        logical_sequence_length=logical_sequence_length,
        per_query_routes=per_query_routes,
        num_query_heads=resolved_query_heads,
    )


def _prepare_sparse_piper_query_from_quantized(  # noqa: PLR0912
    query: torch.Tensor,
    query_scale: torch.Tensor,
    routes: torch.Tensor | None,
    context: PreparedContextOperands,
    *,
    global_block_offset: int = 0,
    route_counts: torch.Tensor | None = None,
    logical_sequence_length: int | None = None,
) -> PreparedQueryOperands:
    """Validate query-local quantized storage and locate it globally."""
    if query.ndim != 4 or query.dtype is not torch.int8:
        raise ValueError("quantized sparse Piper Q must be [batch,heads,storage_sequence,D] INT8")
    batch, heads, storage_sequence_length, head_dim = query.shape
    if (
        batch != context.key.shape[0]
        or heads < 1
        or heads != context.resolved_query_heads
        or context.key.shape[1] < 1
        or heads % context.key.shape[1]
        or head_dim != context.key.shape[-1]
        or storage_sequence_length < TILE_ROWS
        or storage_sequence_length % TILE_ROWS
    ):
        raise ValueError(
            "quantized sparse Piper requires compatible K64-aligned D64/D128/D256 Q storage"
        )
    is_dense_mode = (
        (not context.per_query_routes)
        and context.routes_per_query == 0
        and context.sparse_key_blocks == 0
    )
    query_block_count = storage_sequence_length // TILE_ROWS
    total_query_blocks = context.key.shape[2] // TILE_ROWS
    if (
        isinstance(global_block_offset, bool)
        or not isinstance(global_block_offset, int)
        or global_block_offset < 0
        or (not is_dense_mode and global_block_offset + query_block_count > total_query_blocks)
    ):
        raise ValueError("quantized sparse Piper Q storage must fit the global sequence")
    if logical_sequence_length is not None and (
        isinstance(logical_sequence_length, bool)
        or not isinstance(logical_sequence_length, int)
        or logical_sequence_length < 1
        or logical_sequence_length > storage_sequence_length
        or padded_sequence_length(logical_sequence_length) != storage_sequence_length
    ):
        raise ValueError("quantized sparse Piper Q logical length must fit Q storage")
    if query_scale.shape != (batch, heads, storage_sequence_length):
        raise ValueError("quantized sparse Piper Q scales must contain one value per token")
    if query_scale.dtype is not torch.float32:
        raise ValueError("quantized sparse Piper Q scales must use FP32")
    if any(tensor.device != context.key.device for tensor in (query, query_scale)):
        raise ValueError("quantized sparse Piper operands must share a device")
    if any(
        tensor.layout is not torch.strided or not tensor.is_contiguous()
        for tensor in (query, query_scale)
    ):
        raise ValueError("quantized sparse Piper operands must be contiguous strided tensors")
    if context.per_query_routes:
        validate_force_blocks(
            routes,
            route_counts,
            query_blocks=query_block_count,
            device=context.key.device,
            batch=batch,
            heads=heads,
            allow_per_query_routes=True,
            required=True,
        )
        assert routes is not None
        if routes.ndim != 4 or routes.shape[3] != context.routes_per_query:
            raise ValueError(
                "quantized sparse Piper per-query routes must match batch/head/query dimensions"
            )
    elif is_dense_mode and routes is None:
        pass
    else:
        if routes is None or routes.shape != (batch, query_block_count, context.routes_per_query):
            raise ValueError("quantized sparse Piper routes must match batch/query/packed budgets")
        if routes.dtype is not torch.uint16:
            raise ValueError("quantized sparse Piper routes must use UINT16")
        if routes.device != context.key.device:
            raise ValueError("quantized sparse Piper operands must share a device")
        if routes.layout is not torch.strided or not routes.is_contiguous():
            raise ValueError("quantized sparse Piper operands must be contiguous strided tensors")
    return PreparedQueryOperands(
        data=query,
        scale=query_scale,
        routes=routes,
        global_block_offset=global_block_offset,
        route_counts=route_counts if context.per_query_routes else None,
        logical_sequence_length=logical_sequence_length,
    )
