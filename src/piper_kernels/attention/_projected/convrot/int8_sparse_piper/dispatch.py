"""Host dispatch, backend routing, and chunked output orchestration for sparse projections."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial

import torch

from piper_kernels._residual import ResidualAdd
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_piper import dispatch as attention_backend
from piper_kernels.attention._sparse_piper._budget import _SparsePiperRatioProfile
from piper_kernels.attention._sparse_piper.contracts import (
    TILE_ROWS,
    DenseLaunchInputs,
    validate_routing_mode,
)
from piper_kernels.attention._sparse_piper.validation import validate_output_dtype
from piper_kernels.attention._validation import validate_attention_sinks
from piper_kernels.ops._linear.convrot.int8 import dispatch as linear_backend
from piper_kernels.ops._linear.convrot.int8.dispatch import LinearBackend

from ... import _pipeline as output_pipeline
from .. import _output as _projection_output
from .._validation import resolve_head_dim
from ._amd.tuning import resolve_arch_tuning as resolve_amd_tuning
from ._nvidia.tuning import resolve_arch_tuning as resolve_nvidia_tuning
from .contracts import (
    HEAD_DIM_VALUES,
    KeyOutput,
    QueryOutput,
    SparseKeyOperands,
    SparseOutputOperands,
    SparseProjectionBackend,
    SparseQueryOperands,
    SparseValueOperands,
    ValueOutput,
)
from .validation import (
    ValidatedSparseOutput,
    allocate_key_storage,
    allocate_query_storage,
    allocate_value_storage,
    output_sequence_length,
    validate_coarse_gate,
    validate_key_inputs,
    validate_optional_block_lengths,
    validate_query_inputs,
    validate_query_range,
    validate_sparse_output_operands,
    validate_sparse_output_residual_add,
    validate_value_inputs,
)

DEFAULT_QUERY_CHUNK_ROWS = output_pipeline.DEFAULT_QUERY_CHUNK_ROWS
select_workspace_query_chunk_rows = output_pipeline.select_workspace_query_chunk_rows
_MIN_PROJECTED_GATE_PIPELINE_CHUNKS = 8

ChunkProjector = output_pipeline.ChunkProjector
CoarseGateChunkProjector = output_pipeline.AuxiliaryChunkProjector
type QueryChunkProjector = Callable[[int, int], QueryOutput]


@dataclass(frozen=True, slots=True)
class PreparedSparseAttentionContext:
    """Global launch state for query chunks that have not been projected yet."""

    quantized_context: (
        attention_backend.PreparedQuantizedSparsePiperContext
        | attention_backend.PreparedQuantizedDensePiperContext
    )
    sequence_length: int
    coarse_gate: torch.Tensor | None
    sinks: torch.Tensor | None = None
    dense_launch: DenseLaunchInputs | None = None


@dataclass(frozen=True, slots=True)
class _GateProjection:
    """One ConvRot INT8 coarse gate with prepared INT8 hidden states."""

    input_data: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    bias: torch.Tensor | None
    backend: LinearBackend

    def project(self, output: torch.Tensor, start: int, rows: int) -> None:
        """Project one sequence window into caller-owned token-major gate storage."""
        output_features = self.weight_qdata.shape[0]
        for batch_index in range(self.input_data.shape[0]):
            self.backend.linear_prepared(
                self.input_data[batch_index, start : start + rows],
                self.input_scale[batch_index, start : start + rows],
                self.weight_qdata,
                self.weight_scale,
                self.bias,
                output.dtype,
                out=output[batch_index, :rows].reshape(rows, output_features),
            )


@cache
def _get_nvidia_backend() -> SparseProjectionBackend:
    from ._nvidia.backend import BACKEND  # noqa: PLC0415

    return BACKEND


@cache
def _get_amd_backend() -> SparseProjectionBackend:
    from ._amd.backend import BACKEND  # noqa: PLC0415

    return BACKEND


def _select_vendor_projection_backend(
    target: AcceleratorTarget,
) -> SparseProjectionBackend | None:
    """Resolve the lazy vendor projection backend door for ``target``."""
    if resolve_nvidia_tuning(target) is not None:
        return _get_nvidia_backend()
    if resolve_amd_tuning(target) is not None:
        return _get_amd_backend()
    return None


def select_projection_backend(
    input: torch.Tensor,  # noqa: A002
    *,
    head_dim: int = 128,
    target: AcceleratorTarget | None = None,
) -> SparseProjectionBackend | None:
    """Select fused Q/K/V execution, independently of standalone linear support."""
    if head_dim not in HEAD_DIM_VALUES:
        return None
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    return _select_vendor_projection_backend(resolved)


def require_projection_backend(
    input: torch.Tensor,  # noqa: A002
    *,
    head_dim: int = 128,
) -> SparseProjectionBackend:
    """Return the validated sparse projection backend for ``input`` or raise ``ValueError``."""
    backend = select_projection_backend(input, head_dim=head_dim)
    if backend is None:
        raise ValueError(f"ConvRot INT8 sparse projections are unavailable on {input.device}")
    return backend


def select_output_backend(
    input: torch.Tensor,  # noqa: A002
    *,
    target: AcceleratorTarget | None = None,
) -> LinearBackend | None:
    """Select the validated chunked attention-to-output integration on this device."""
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    if resolve_nvidia_tuning(resolved) is None and resolve_amd_tuning(resolved) is None:
        return None
    if attention_backend.select_attention_backend(input, target=resolved) is None:
        return None
    return linear_backend.select_linear_backend(input, target=resolved)


def require_output_backend(input: torch.Tensor) -> LinearBackend:  # noqa: A002
    """Return the validated sparse output linear backend for ``input`` or raise ``ValueError``."""
    backend = select_output_backend(input)
    if backend is None:
        raise ValueError(f"ConvRot INT8 sparse output fusion is unavailable on {input.device}")
    return backend


def launch_query_projection_range(  # noqa: PLR0913, PLR0917
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    softmax_scale: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    *,
    chunk_start: int = 0,
    chunk_rows: int | None = None,
    backend: SparseProjectionBackend | None = None,
    head_dim: int | None = None,
    bias: torch.Tensor | None = None,
    validated_shape: tuple[int, int, int, int] | None = None,
    emit_summaries: bool = True,
) -> QueryOutput:
    """Project a Q window from standalone operands or a validated attention context."""
    if validated_shape is None:
        if emit_summaries:
            validate_routing_mode(routing_mode)
        elif block_lengths is not None:
            raise ValueError("dense Q projection does not accept block_lengths")
        batch, sequence_length, heads = validate_query_inputs(
            input_qdata,
            input_scale,
            weight_qdata,
            weight_scale,
            norm_weight,
            cos,
            sin,
            norm_epsilon=norm_epsilon,
            softmax_scale=softmax_scale,
            head_dim=head_dim,
            bias=bias,
        )
        head_dim = resolve_head_dim(norm_weight, head_dim)
        validate_optional_block_lengths(
            block_lengths, sequence_length, input_qdata.device, "Q projection"
        )
    else:
        batch, sequence_length, heads, head_dim = validated_shape
    if chunk_rows is None:
        if emit_summaries and sequence_length < TILE_ROWS:
            raise ValueError(f"Q projection requires at least {TILE_ROWS} sequence rows")
        chunk_rows = sequence_length
    validate_query_range(chunk_start, chunk_rows, sequence_length)
    if backend is None:
        backend = require_projection_backend(input_qdata, head_dim=head_dim)
    out = allocate_query_storage(
        input_qdata, batch, heads, chunk_rows, head_dim, emit_summaries=emit_summaries
    )
    backend.project_query(
        SparseQueryOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            norm_weight=norm_weight,
            cos=cos,
            sin=sin,
            norm_epsilon=norm_epsilon,
            softmax_scale=softmax_scale,
            routing_mode=routing_mode,
            block_lengths=block_lengths,
            chunk_start=chunk_start,
            chunk_rows=chunk_rows,
            out=out,
            bias=bias,
            emit_summaries=emit_summaries,
        )
    )
    return out


def launch_key_projection(  # noqa: PLR0913
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    *,
    head_dim: int | None = None,
    bias: torch.Tensor | None = None,
    emit_summaries: bool = True,
) -> KeyOutput:
    """Validate and launch fused ConvRot INT8 K projection into sparse-Piper storage."""
    if emit_summaries:
        validate_routing_mode(routing_mode)
    elif block_lengths is not None:
        raise ValueError("dense K projection does not accept block_lengths")
    batch, sequence_length, heads = validate_key_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon=norm_epsilon,
        head_dim=head_dim,
        bias=bias,
        emit_summaries=emit_summaries,
    )
    resolved_head_dim = resolve_head_dim(norm_weight, head_dim)
    validate_optional_block_lengths(
        block_lengths, sequence_length, input_qdata.device, "K projection"
    )
    backend = require_projection_backend(input_qdata, head_dim=resolved_head_dim)
    out = allocate_key_storage(
        input_qdata,
        batch,
        heads,
        sequence_length,
        resolved_head_dim,
        routing_mode,
        emit_summaries=emit_summaries,
    )
    backend.project_key(
        SparseKeyOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            norm_weight=norm_weight,
            cos=cos,
            sin=sin,
            norm_epsilon=norm_epsilon,
            routing_mode=routing_mode,
            block_lengths=block_lengths,
            out=out,
            bias=bias,
            emit_summaries=emit_summaries,
        )
    )
    return out


def launch_value_projection(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    block_lengths: torch.Tensor | None,
    *,
    head_dim: int = 128,
    bias: torch.Tensor | None = None,
) -> ValueOutput:
    """Validate and launch fused ConvRot INT8 V projection into sparse-Piper 5-D V storage."""
    batch, sequence_length, heads = validate_value_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        head_dim,
        bias=bias,
    )
    validate_optional_block_lengths(
        block_lengths, sequence_length, input_qdata.device, "V projection"
    )
    backend = require_projection_backend(input_qdata, head_dim=head_dim)
    out = allocate_value_storage(
        input_qdata,
        batch,
        heads,
        sequence_length,
        head_dim,
    )
    backend.project_value(
        SparseValueOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            block_lengths=block_lengths,
            out=out,
            bias=bias,
        )
    )
    return out


def prepare_attention_context(  # noqa: PLR0913, PLR0917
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
    coarse_gate: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    sparse_query_blocks: int | None = None,
    *,
    has_projected_coarse_gate: bool = False,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    start_head: int = 0,
    end_head: int | None = None,
    sinks: torch.Tensor | None = None,
) -> PreparedSparseAttentionContext:
    """Prepare global K/V state for bounded, independently projected Q chunks."""
    if coarse_gate is not None and has_projected_coarse_gate:
        raise ValueError("coarse gate cannot be both materialized and projected")
    has_coarse_gate = coarse_gate is not None or has_projected_coarse_gate
    if (coarse_scale is not None) != has_coarse_gate or (
        coarse_key_blocks is not None
    ) != has_coarse_gate:
        raise ValueError("coarse output requires a coarse gate, scale, and key block scope")
    quantized_context = attention_backend.prepare_quantized_sparse_piper_context(
        key,
        key_scale,
        key_center,
        key_center_scale,
        key_summary,
        key_aux,
        value,
        value_scale_multiplier,
        value_mean,
        ratio_profile,
        sparse_key_blocks,
        logical_sequence_length,
        routing_mode,
        block_lengths,
        coarse_scale,
        coarse_key_blocks,
        sparse_query_blocks,
        force_block_indices=force_block_indices,
        force_block_counts=force_block_counts,
        start_head=start_head,
        end_head=end_head,
    )
    validate_attention_sinks(
        "sparse Piper",
        sinks,
        heads=quantized_context.kernel_context.resolved_query_heads,
        device=key.device,
    )
    return PreparedSparseAttentionContext(
        quantized_context=quantized_context,
        sequence_length=output_sequence_length(
            key,
            logical_sequence_length,
            block_lengths,
        ),
        coarse_gate=coarse_gate,
        sinks=sinks,
    )


def prepare_dense_attention_context(  # noqa: PLR0913
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    value: torch.Tensor,
    value_scale_multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    *,
    key_sequence_length: int,
    query_sequence_length: int,
    num_query_heads: int,
    dense_launch: DenseLaunchInputs,
    sinks: torch.Tensor | None = None,
) -> PreparedSparseAttentionContext:
    """Prepare global K/V state for bounded, independently projected dense Q chunks."""
    quantized_context = attention_backend.prepare_quantized_dense_piper_context(
        key,
        key_scale,
        key_center,
        key_center_scale,
        value,
        value_scale_multiplier,
        value_mean,
        logical_sequence_length=key_sequence_length,
        num_query_heads=num_query_heads,
    )
    validate_attention_sinks(
        "sparse Piper",
        sinks,
        heads=quantized_context.kernel_context.resolved_query_heads,
        device=key.device,
    )
    return PreparedSparseAttentionContext(
        quantized_context=quantized_context,
        sequence_length=query_sequence_length,
        coarse_gate=None,
        sinks=sinks,
        dense_launch=dense_launch,
    )


def launch_projected_query_chunk(
    prepared: PreparedSparseAttentionContext,
    project_query_chunk: QueryChunkProjector,
    global_start: int,
    rows: int,
    attention_chunk: torch.Tensor,
    *,
    coarse_gate: torch.Tensor | None = None,
) -> None:
    """Project, optionally route, and launch K64 attention for one sequence window."""
    query, query_scale, query_summary = project_query_chunk(global_start, rows)
    if isinstance(
        prepared.quantized_context,
        attention_backend.PreparedQuantizedDensePiperContext,
    ):
        local_attention = attention_backend.prepare_quantized_dense_piper_query(
            prepared.quantized_context,
            query,
            query_scale,
            global_block_offset=global_start // TILE_ROWS,
            logical_sequence_length=rows,
        )
        attention_backend.launch_quantized_sparse_piper_attention(
            local_attention,
            attention_chunk.transpose(1, 2),
            sinks=prepared.sinks,
            dense=prepared.dense_launch,
        )
        return
    local_attention, coarse_output = attention_backend.prepare_quantized_sparse_piper_query(
        prepared.quantized_context,
        query,
        query_scale,
        query_summary,
        global_block_offset=global_start // TILE_ROWS,
    )
    attention_backend.launch_quantized_sparse_piper_attention(
        local_attention,
        attention_chunk.transpose(1, 2),
        coarse_output=coarse_output,
        coarse_gate=coarse_gate,
        sinks=prepared.sinks,
    )


def run_chunked_projected_query_attention_output(
    prepared: PreparedSparseAttentionContext,
    output_features: int,
    query_chunk_rows: int,
    project_query_chunk: QueryChunkProjector,
    project_chunk: ChunkProjector,
    projector_tensors: Sequence[torch.Tensor],
    *,
    project_coarse_gate_chunk: CoarseGateChunkProjector | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
    reuse_output_for_attention: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project, optionally route, attend, and consume one bounded Q window at a time."""
    validate_output_dtype(output_dtype)
    has_coarse_residual = (
        isinstance(
            prepared.quantized_context,
            attention_backend.PreparedQuantizedSparsePiperContext,
        )
        and prepared.quantized_context.pooled_value is not None
    )
    coarse_gate = prepared.coarse_gate
    if has_coarse_residual and (coarse_gate is None) == (project_coarse_gate_chunk is None):
        raise ValueError("coarse attention requires exactly one coarse gate source")
    if not has_coarse_residual and (
        coarse_gate is not None or project_coarse_gate_chunk is not None
    ):
        raise ValueError("coarse gate source requires coarse attention")
    kernel_context = prepared.quantized_context.kernel_context
    key = kernel_context.key
    batch, _kv_heads, _storage_sequence_length, head_dim = key.shape
    query_heads = kernel_context.resolved_query_heads
    if coarse_gate is not None:
        validate_coarse_gate(
            coarse_gate,
            batch=batch,
            sequence_length=prepared.sequence_length,
            heads=query_heads,
            head_dim=head_dim,
            dtype=output_dtype,
            device=key.device,
        )

    def launch_chunk(
        attention_chunk: torch.Tensor,
        start: int,
        rows: int,
        gate_chunk: torch.Tensor | None,
    ) -> None:
        launch_projected_query_chunk(
            prepared,
            project_query_chunk,
            start,
            rows,
            attention_chunk,
            coarse_gate=gate_chunk,
        )

    return output_pipeline.run_chunked_attention_output(
        (batch, prepared.sequence_length, query_heads, head_dim),
        key.device,
        output_features,
        query_chunk_rows,
        launch_chunk,
        project_chunk,
        projector_tensors,
        auxiliary_input=coarse_gate,
        project_auxiliary_chunk=project_coarse_gate_chunk,
        auxiliary_pipeline_min_chunks=_MIN_PROJECTED_GATE_PIPELINE_CHUNKS,
        output_dtype=output_dtype,
        reuse_output_for_attention=reuse_output_for_attention,
        out=out,
    )


def _prepare_output_chunk_projector(
    operands: SparseOutputOperands,
    sequence_length: int,
    query_chunk_rows: int,
    *,
    backend: LinearBackend,
    residual_add: ResidualAdd | None = None,
) -> tuple[ChunkProjector, tuple[torch.Tensor, ...]]:
    return _projection_output.prepare_chunk_projector(
        sequence_length,
        query_chunk_rows,
        operands.weight_qdata,
        operands.weight_scale,
        operands.bias,
        operands.group_size,
        backend=backend,
        output_input_scale=operands.output_input_scale,
        residual_add=residual_add,
        attn_gate=operands.attn_gate,
    )


def _run_validated_output_pipeline(
    operands: SparseOutputOperands,
    validated: ValidatedSparseOutput,
    *,
    residual_add: ResidualAdd | None = None,
) -> torch.Tensor:
    """Lifetime-chunk Q through optional routing, K64 attention, and ConvRot INT8 output."""
    projection_backend = require_projection_backend(
        operands.query_input, head_dim=validated.head_dim
    )
    backend = require_output_backend(operands.key)
    if validated.batch == 0:
        if residual_add is not None:
            return residual_add.base
        return operands.key.new_empty(
            (0, validated.sequence_length, operands.weight_qdata.shape[0]),
            dtype=operands.output_dtype,
        )
    if operands.is_dense:
        assert validated.dense_launch is not None
        prepared = prepare_dense_attention_context(
            operands.key,
            operands.key_scale,
            operands.key_center,
            operands.key_center_scale,
            operands.value,
            operands.value_scale_multiplier,
            operands.value_mean,
            key_sequence_length=operands.logical_sequence_length,
            query_sequence_length=validated.sequence_length,
            num_query_heads=validated.heads,
            dense_launch=validated.dense_launch,
            sinks=operands.sinks,
        )
    else:
        assert operands.key_summary is not None
        assert operands.key_aux is not None
        resolved_profile = (
            _SparsePiperRatioProfile(operands.ratio_profile.expand_units(validated.total_heads))
            if operands.ratio_profile.is_scalar
            else operands.ratio_profile
        )
        prepared = prepare_attention_context(
            operands.key,
            operands.key_scale,
            operands.key_center,
            operands.key_center_scale,
            operands.key_summary,
            operands.key_aux,
            operands.value,
            operands.value_scale_multiplier,
            operands.value_mean,
            resolved_profile,
            operands.sparse_key_blocks,
            operands.logical_sequence_length,
            operands.routing_mode,
            operands.block_lengths,
            operands.coarse_gate,
            operands.coarse_scale,
            operands.coarse_key_blocks,
            operands.sparse_query_blocks,
            has_projected_coarse_gate=validated.has_projected_gate,
            force_block_indices=operands.force_block_indices,
            force_block_counts=operands.force_block_counts,
            start_head=validated.start_head,
            end_head=validated.end_head,
            sinks=operands.sinks,
        )
    validated_shape = (
        validated.batch,
        validated.sequence_length,
        validated.heads,
        validated.head_dim,
    )
    project_query_chunk = partial(
        _project_query_window,
        operands=operands,
        projection_backend=projection_backend,
        validated_shape=validated_shape,
    )
    resolved_chunk_rows = (
        select_workspace_query_chunk_rows(
            validated_shape,
            alignment=2 * TILE_ROWS if operands.is_dense else TILE_ROWS,
            device=operands.key.device,
            output_dtype=operands.output_dtype,
            allocates_attention_buffer=(
                residual_add is not None
                or operands.weight_qdata.shape[0] < validated.heads * validated.head_dim
            ),
            has_projected_auxiliary=validated.has_projected_gate,
            balance=True,
        )
        if operands.query_chunk_rows is None
        else operands.query_chunk_rows
    )
    project_chunk, projector_tensors = _prepare_output_chunk_projector(
        operands,
        validated.sequence_length,
        resolved_chunk_rows,
        backend=backend,
        residual_add=residual_add,
    )
    gate_projection: _GateProjection | None = None
    if validated.has_projected_gate:
        assert operands.gate_input is not None
        assert operands.gate_input_scale is not None
        assert operands.gate_weight_qdata is not None
        assert operands.gate_weight_scale is not None
        gate_projection = _GateProjection(
            operands.gate_input,
            operands.gate_input_scale,
            operands.gate_weight_qdata,
            operands.gate_weight_scale,
            operands.gate_bias,
            backend,
        )
    return run_chunked_projected_query_attention_output(
        prepared,
        operands.weight_qdata.shape[0],
        resolved_chunk_rows,
        project_query_chunk,
        project_chunk,
        projector_tensors,
        project_coarse_gate_chunk=(None if gate_projection is None else gate_projection.project),
        output_dtype=operands.output_dtype,
        out=None if residual_add is None else residual_add.base,
        reuse_output_for_attention=residual_add is None,
    )


def _project_query_window(
    start: int,
    rows: int,
    *,
    operands: SparseOutputOperands,
    projection_backend: SparseProjectionBackend,
    validated_shape: tuple[int, int, int, int],
) -> QueryOutput:
    return launch_query_projection_range(
        operands.query_input,
        operands.query_input_scale,
        operands.query_weight_qdata,
        operands.query_weight_scale,
        operands.query_norm_weight,
        operands.cos,
        operands.sin,
        operands.query_norm_epsilon,
        operands.softmax_scale,
        operands.routing_mode,
        operands.block_lengths,
        chunk_start=start,
        chunk_rows=rows,
        backend=projection_backend,
        head_dim=validated_shape[3],
        bias=operands.query_bias,
        validated_shape=validated_shape,
        emit_summaries=not operands.is_dense,
    )


def run_projected_query_attention_output(operands: SparseOutputOperands) -> torch.Tensor:
    """Validate and execute bounded sparse projected-query attention output."""
    validated = validate_sparse_output_operands(operands)
    return _run_validated_output_pipeline(operands, validated)


def run_projected_query_attention_residual_add(
    operands: SparseOutputOperands,
    residual: tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool],
    *,
    head_slice_index: int = 0,
    num_head_slices: int = 1,
) -> None:
    """Validate and execute bounded sparse projected-query attention residual add."""
    validated, residual_add = validate_sparse_output_residual_add(
        operands,
        residual,
        head_slice_index=head_slice_index,
        num_head_slices=num_head_slices,
    )
    _run_validated_output_pipeline(operands, validated, residual_add=residual_add)


__all__ = [
    "DEFAULT_QUERY_CHUNK_ROWS",
    "PreparedSparseAttentionContext",
    "launch_key_projection",
    "launch_projected_query_chunk",
    "launch_query_projection_range",
    "launch_value_projection",
    "prepare_attention_context",
    "prepare_dense_attention_context",
    "require_output_backend",
    "require_projection_backend",
    "run_chunked_projected_query_attention_output",
    "run_projected_query_attention_output",
    "run_projected_query_attention_residual_add",
    "select_output_backend",
    "select_projection_backend",
]
