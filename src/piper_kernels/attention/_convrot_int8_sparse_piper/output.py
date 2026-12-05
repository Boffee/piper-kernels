"""Bounded-workspace sparse Piper attention followed by a ConvRot INT8 output projection."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from piper_kernels._residual import ResidualAdd
from piper_kernels.attention._convrot_int8_projection import output as projection_output
from piper_kernels.attention._fusion import _sparse_output as output_common
from piper_kernels.attention._sparse_piper._contracts import _SparsePiperRatioProfile
from piper_kernels.attention._validation import validate_attention_gate
from piper_kernels.ops._linear import _bias
from piper_kernels.ops._linear.convrot.int8 import _backend as linear_backend
from piper_kernels.ops._linear.convrot.int8._backend import LinearBackend
from piper_kernels.weights._convrot.int8._quantization import validate_activation_scale

from . import _backend as fusion_backend
from . import query as query_projection
from ._interfaces import ProjectionBackend

DEFAULT_QUERY_CHUNK_ROWS = output_common.DEFAULT_QUERY_CHUNK_ROWS
_DEFAULT_QUERY_CHUNK_ROWS = DEFAULT_QUERY_CHUNK_ROWS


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


def _prepare_gate_projection(
    attention_storage: torch.Tensor,
    logical_sequence_length: int,
    block_lengths: torch.Tensor | None,
    input_data: torch.Tensor,
    input_scale: torch.Tensor | None,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> _GateProjection:
    """Validate prepared INT8 inputs and one D64/D128-per-head gate weight."""
    sequence_length = output_common.output_sequence_length(
        attention_storage,
        logical_sequence_length,
        block_lengths,
    )
    batch, heads, _storage_sequence_length, head_dim = attention_storage.shape
    if (
        input_data.ndim != 3
        or input_data.shape[:2] != (batch, sequence_length)
        or input_data.device != attention_storage.device
        or input_data.layout is not torch.strided
        or not input_data.is_contiguous()
    ):
        raise ValueError("fused ConvRot INT8 gate input must be compatible batch/sequence storage")
    if input_data.dtype is not torch.int8:
        raise ValueError("fused ConvRot INT8 prepared gate input must have INT8 dtype")
    if (
        input_scale is None
        or input_scale.shape != (batch, sequence_length)
        or input_scale.dtype is not torch.float32
        or input_scale.device != attention_storage.device
        or not input_scale.is_contiguous()
    ):
        raise ValueError("fused ConvRot INT8 gate input scale must match its prepared rows")
    output_features = heads * head_dim
    if (
        weight_qdata.shape != (output_features, input_data.shape[-1])
        or weight_qdata.dtype is not torch.int8
        or weight_qdata.device != attention_storage.device
        or not weight_qdata.is_contiguous()
    ):
        raise ValueError("fused ConvRot INT8 gate weight must produce one D64/D128 vector per head")
    if (
        weight_scale.shape != (output_features, 1)
        or weight_scale.dtype is not torch.float32
        or weight_scale.device != attention_storage.device
        or not weight_scale.is_contiguous()
    ):
        raise ValueError("fused ConvRot INT8 gate weight scale must contain one FP32 value per row")
    if bias is not None and (
        bias.shape != (output_features,)
        or bias.device != attention_storage.device
        or not bias.is_contiguous()
    ):
        raise ValueError("fused ConvRot INT8 gate bias must be contiguous per output feature")
    if bias is not None:
        _bias.validate_dtype(bias, "fused ConvRot INT8 gate")
    if torch.is_grad_enabled() and (
        input_data.requires_grad
        or input_scale.requires_grad
        or weight_scale.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        raise RuntimeError("fused ConvRot INT8 gate projection is inference-only")
    return _GateProjection(
        input_data,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        linear_backend.require_linear_backend(input_data),
    )


def _prepare_optional_gate_projection(
    attention_storage: torch.Tensor,
    logical_sequence_length: int,
    block_lengths: torch.Tensor | None,
    input_data: torch.Tensor | None,
    input_scale: torch.Tensor | None,
    weight_qdata: torch.Tensor | None,
    weight_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> _GateProjection | None:
    """Resolve an absent or complete ConvRot INT8 gate operand set."""
    required = input_data, weight_qdata, weight_scale
    if not output_common.has_optional_operands(
        required,
        (input_scale, bias),
        "projected ConvRot INT8 gate requires input and weight storage",
    ):
        return None
    assert input_data is not None
    assert weight_qdata is not None
    assert weight_scale is not None
    return _prepare_gate_projection(
        attention_storage,
        logical_sequence_length,
        block_lengths,
        input_data,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
    )


def _validate_output_projection(
    attention_storage: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    logical_sequence_length: int,
    query_chunk_rows: int,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> tuple[int, int]:
    """Validate the projection boundary and return input and output widths."""
    input_features = output_common.validate_attention_output(
        attention_storage,
        logical_sequence_length,
        query_chunk_rows,
    )

    output_features = projection_output.validate_output_projection(
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        input_features=input_features,
        device=attention_storage.device,
        output_dtype=output_dtype,
        name="fused sparse Piper output",
    )
    return input_features, output_features


def _prepare_output_chunk_projector(  # noqa: PLR0913
    attention_storage: torch.Tensor,
    sequence_length: int,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    logical_sequence_length: int,
    query_chunk_rows: int,
    *,
    backend: LinearBackend,
    output_dtype: torch.dtype = torch.bfloat16,
    output_input_scale: torch.Tensor | None = None,
    residual_add: ResidualAdd | None = None,
    attn_gate: torch.Tensor | None = None,
) -> tuple[int, output_common.ChunkProjector, tuple[torch.Tensor, ...]]:
    """Prepare output-chunk buffers using the fusion's already-selected backend.

    With a validated ``residual_add``, chunks add their gated projection into its base
    rows instead of filling output rows that attention may borrow.
    """
    validate_activation_scale(output_input_scale, attention_storage.device)
    validate_attention_gate(
        "sparse Piper output",
        attn_gate,
        batch=attention_storage.shape[0],
        sequence=sequence_length,
        heads=attention_storage.shape[1],
        head_dim=attention_storage.shape[3],
        device=attention_storage.device,
    )
    _input_features, output_features = _validate_output_projection(
        attention_storage,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        logical_sequence_length,
        query_chunk_rows,
        output_dtype=output_dtype,
    )
    project_chunk, retained = projection_output.prepare_chunk_projector(
        sequence_length,
        query_chunk_rows,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        backend=backend,
        output_input_scale=output_input_scale,
        residual_add=residual_add,
        attn_gate=attn_gate,
    )
    return output_features, project_chunk, retained


def _validate_projected_query_input(  # noqa: PLR0913
    query_input: torch.Tensor,
    query_input_scale: torch.Tensor,
    query_weight_qdata: torch.Tensor,
    query_weight_scale: torch.Tensor,
    key: torch.Tensor,
    sequence_length: int,
    *,
    query_norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_norm_epsilon: float,
    softmax_scale: float,
    query_bias: torch.Tensor | None = None,
) -> tuple[int, int, int, int]:
    """Validate prepared INT8 Q inputs and return ``(batch, sequence, heads, head_dim)``."""
    if key.ndim != 4:
        raise ValueError("fused sparse Piper output requires four-dimensional quantized storage")
    batch, heads, _storage_sequence_length, head_dim = key.shape
    if (
        query_input.ndim != 3
        or query_input.shape[:2] != (batch, sequence_length)
        or query_input.shape[-1] != query_weight_qdata.shape[-1]
        or query_input.device != key.device
        or query_input.layout is not torch.strided
    ):
        raise ValueError(
            "fused ConvRot INT8 Q input must match the global attention rows and width"
        )
    _, _, query_heads = query_projection._validate_inputs(
        query_input,
        query_input_scale,
        query_weight_qdata,
        query_weight_scale,
        query_norm_weight,
        cos,
        sin,
        norm_epsilon=query_norm_epsilon,
        softmax_scale=softmax_scale,
        head_dim=head_dim,
        bias=query_bias,
    )
    if query_heads != heads:
        raise ValueError("fused ConvRot INT8 Q heads must match sparse attention key heads")
    return batch, sequence_length, query_heads, head_dim


@dataclass(frozen=True, slots=True)
class SparseProjectedQueryOperands:
    """Shared operands for bounded sparse projected-query attention-output ops."""

    query_input: torch.Tensor
    query_input_scale: torch.Tensor
    query_weight_qdata: torch.Tensor
    query_weight_scale: torch.Tensor
    query_norm_weight: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor
    query_norm_epsilon: float
    softmax_scale: float
    key: torch.Tensor
    key_scale: torch.Tensor
    key_center: torch.Tensor
    key_center_scale: torch.Tensor
    key_summary: torch.Tensor
    key_aux: torch.Tensor
    value: torch.Tensor
    value_scale_multiplier: torch.Tensor
    value_mean: torch.Tensor
    ratio_profile: _SparsePiperRatioProfile
    sparse_key_blocks: int
    logical_sequence_length: int
    routing_mode: int
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    bias: torch.Tensor | None
    group_size: int
    query_chunk_rows: int = _DEFAULT_QUERY_CHUNK_ROWS
    block_lengths: torch.Tensor | None = None
    coarse_gate: torch.Tensor | None = None
    coarse_scale: float | None = None
    coarse_key_blocks: int | None = None
    sparse_query_blocks: int | None = None
    output_dtype: torch.dtype = torch.bfloat16
    query_bias: torch.Tensor | None = None
    output_input_scale: torch.Tensor | None = None
    force_tile_ids: torch.Tensor | None = None
    force_tile_counts: torch.Tensor | None = None
    sinks: torch.Tensor | None = None
    attn_gate: torch.Tensor | None = None

    def _project_query_chunk(
        self,
        start: int,
        rows: int,
        *,
        projection_backend: ProjectionBackend,
        validated_shape: tuple[int, int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return query_projection._launch_query_projection_range(
            self.query_input,
            self.query_input_scale,
            self.query_weight_qdata,
            self.query_weight_scale,
            self.query_norm_weight,
            self.cos,
            self.sin,
            self.query_norm_epsilon,
            self.softmax_scale,
            self.routing_mode,
            self.block_lengths,
            chunk_start=start,
            chunk_rows=rows,
            backend=projection_backend,
            head_dim=self.key.shape[-1],
            bias=self.query_bias,
            validated_shape=validated_shape,
        )

    def prepare_context(
        self,
        *,
        has_projected_coarse_gate: bool = False,
        start_head: int = 0,
        end_head: int | None = None,
    ) -> tuple[
        LinearBackend,
        output_common._PreparedAttentionContext,
        output_common.QueryChunkProjector,
    ]:
        """Validate Q/K/V and build shared sparse context plus bounded query chunk projector."""
        projection_backend = fusion_backend.require_projection_backend(
            self.query_input, head_dim=self.key.shape[-1]
        )
        backend = fusion_backend.require_output_backend(self.key)
        prepared = output_common.prepare_attention_context(
            self.key,
            self.key_scale,
            self.key_center,
            self.key_center_scale,
            self.key_summary,
            self.key_aux,
            self.value,
            self.value_scale_multiplier,
            self.value_mean,
            self.ratio_profile,
            self.sparse_key_blocks,
            self.logical_sequence_length,
            self.routing_mode,
            self.block_lengths,
            self.coarse_gate,
            self.coarse_scale,
            self.coarse_key_blocks,
            self.sparse_query_blocks,
            has_projected_coarse_gate=has_projected_coarse_gate,
            force_tile_ids=self.force_tile_ids,
            force_tile_counts=self.force_tile_counts,
            start_head=start_head,
            end_head=end_head,
            sinks=self.sinks,
        )
        validated_shape = _validate_projected_query_input(
            self.query_input,
            self.query_input_scale,
            self.query_weight_qdata,
            self.query_weight_scale,
            self.key,
            prepared.sequence_length,
            query_norm_weight=self.query_norm_weight,
            cos=self.cos,
            sin=self.sin,
            query_norm_epsilon=self.query_norm_epsilon,
            softmax_scale=self.softmax_scale,
            query_bias=self.query_bias,
        )
        project_query_chunk = partial(
            self._project_query_chunk,
            projection_backend=projection_backend,
            validated_shape=validated_shape,
        )
        return backend, prepared, project_query_chunk

    def run(
        self,
        *,
        gate_projection: _GateProjection | None = None,
        residual_add: ResidualAdd | None = None,
        start_head: int = 0,
        end_head: int | None = None,
    ) -> torch.Tensor:
        """Lifetime-chunk Q through routing, attention, and ConvRot INT8 output."""
        backend, prepared, project_query_chunk = self.prepare_context(
            has_projected_coarse_gate=gate_projection is not None,
            start_head=start_head,
            end_head=end_head,
        )
        output_features, project_chunk, projector_tensors = _prepare_output_chunk_projector(
            self.key,
            prepared.sequence_length,
            self.weight_qdata,
            self.weight_scale,
            self.bias,
            self.group_size,
            self.logical_sequence_length,
            self.query_chunk_rows,
            backend=backend,
            output_dtype=self.output_dtype,
            output_input_scale=self.output_input_scale,
            residual_add=residual_add,
            attn_gate=self.attn_gate,
        )
        return output_common.run_chunked_projected_query_attention_output(
            prepared,
            output_features,
            self.query_chunk_rows,
            project_query_chunk,
            project_chunk,
            projector_tensors,
            project_coarse_gate_chunk=(
                None if gate_projection is None else gate_projection.project
            ),
            output_dtype=self.output_dtype,
            out=None if residual_add is None else residual_add.base,
            reuse_output_for_attention=residual_add is None,
        )


@torch.library.custom_op(
    "piper_kernels::convrot_int8_sparse_piper_projected_query_attention_output",
    mutates_args=(),
    tags=(torch.Tag.cudagraph_unsafe,),
)
def _projected_query_attention_output_op(  # noqa: PLR0913, PLR0917
    query_input: torch.Tensor,
    query_input_scale: torch.Tensor,
    query_weight_qdata: torch.Tensor,
    query_weight_scale: torch.Tensor,
    query_norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_norm_epsilon: float,
    softmax_scale: float,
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
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    query_chunk_rows: int = _DEFAULT_QUERY_CHUNK_ROWS,
    block_lengths: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    sparse_query_blocks: int | None = None,
    gate_input: torch.Tensor | None = None,
    gate_input_scale: torch.Tensor | None = None,
    gate_weight_qdata: torch.Tensor | None = None,
    gate_weight_scale: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    query_bias: torch.Tensor | None = None,
    output_input_scale: torch.Tensor | None = None,
    force_tile_ids: torch.Tensor | None = None,
    force_tile_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    gate_projection = _prepare_optional_gate_projection(
        key,
        logical_sequence_length,
        block_lengths,
        gate_input,
        gate_input_scale,
        gate_weight_qdata,
        gate_weight_scale,
        gate_bias,
    )
    operands = SparseProjectedQueryOperands(
        query_input,
        query_input_scale,
        query_weight_qdata,
        query_weight_scale,
        query_norm_weight,
        cos,
        sin,
        query_norm_epsilon,
        softmax_scale,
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
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        query_chunk_rows,
        block_lengths,
        coarse_gate,
        coarse_scale,
        coarse_key_blocks,
        sparse_query_blocks,
        output_dtype=output_dtype,
        query_bias=query_bias,
        output_input_scale=output_input_scale,
        force_tile_ids=force_tile_ids,
        force_tile_counts=force_tile_counts,
        sinks=sinks,
        attn_gate=attn_gate,
    )
    return operands.run(gate_projection=gate_projection)


@_projected_query_attention_output_op.register_fake
def _projected_query_attention_output_op_fake(
    _query_input: torch.Tensor,
    _query_input_scale: torch.Tensor,
    _query_weight_qdata: torch.Tensor,
    _query_weight_scale: torch.Tensor,
    _query_norm_weight: torch.Tensor | None,
    _cos: torch.Tensor,
    _sin: torch.Tensor,
    _query_norm_epsilon: float,
    _softmax_scale: float,
    key: torch.Tensor,
    _key_scale: torch.Tensor,
    _key_center: torch.Tensor,
    _key_center_scale: torch.Tensor,
    _key_summary: torch.Tensor,
    _key_aux: torch.Tensor,
    _value: torch.Tensor,
    _value_scale_multiplier: torch.Tensor,
    _value_mean: torch.Tensor,
    _ratio_profile: _SparsePiperRatioProfile,
    _sparse_key_blocks: int,
    logical_sequence_length: int,
    _routing_mode: int,
    weight_qdata: torch.Tensor,
    _weight_scale: torch.Tensor,
    _bias: torch.Tensor | None,
    _group_size: int,
    _query_chunk_rows: int = _DEFAULT_QUERY_CHUNK_ROWS,
    block_lengths: torch.Tensor | None = None,
    _coarse_gate: torch.Tensor | None = None,
    _coarse_scale: float | None = None,
    _coarse_key_blocks: int | None = None,
    _sparse_query_blocks: int | None = None,
    _gate_input: torch.Tensor | None = None,
    _gate_input_scale: torch.Tensor | None = None,
    _gate_weight_qdata: torch.Tensor | None = None,
    _gate_weight_scale: torch.Tensor | None = None,
    _gate_bias: torch.Tensor | None = None,
    _query_bias: torch.Tensor | None = None,
    _output_input_scale: torch.Tensor | None = None,
    force_tile_ids: torch.Tensor | None = None,
    force_tile_counts: torch.Tensor | None = None,
    _sinks: torch.Tensor | None = None,
    _attn_gate: torch.Tensor | None = None,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return output_common.fake_projected_output(
        key,
        logical_sequence_length,
        block_lengths,
        weight_qdata.shape[0],
        output_dtype=output_dtype,
        force_tile_ids=force_tile_ids,
        force_tile_counts=force_tile_counts,
    )


def _resolve_head_slice(
    ratio_profile: _SparsePiperRatioProfile,
    query_weight_qdata: torch.Tensor,
    key: torch.Tensor,
    head_slice_index: int,
    num_head_slices: int,
) -> tuple[int, int]:
    """Return the profile heads ``[start_head, end_head)`` that this call's Q covers."""
    if not 0 <= head_slice_index < num_head_slices:
        raise ValueError("sparse Piper head slice index must lie in [0, num_head_slices)")
    query_heads = query_weight_qdata.shape[0] // key.shape[-1]
    if ratio_profile.num_heads != query_heads * num_head_slices:
        raise ValueError("sparse Piper ratio profile must cover every head slice's query heads")
    start_head = head_slice_index * query_heads
    return start_head, start_head + query_heads


@torch.library.custom_op(
    "piper_kernels::convrot_int8_sparse_piper_projected_query_attention_residual_add_",
    mutates_args=("base",),
    tags=(torch.Tag.cudagraph_unsafe,),
)
def _projected_query_attention_residual_add_op(  # noqa: PLR0913, PLR0917
    base: torch.Tensor,
    gate: torch.Tensor,
    gate_indices: torch.Tensor,
    python_indexing: bool,
    query_input: torch.Tensor,
    query_input_scale: torch.Tensor,
    query_weight_qdata: torch.Tensor,
    query_weight_scale: torch.Tensor,
    query_norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_norm_epsilon: float,
    softmax_scale: float,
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
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    query_chunk_rows: int = _DEFAULT_QUERY_CHUNK_ROWS,
    block_lengths: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    sparse_query_blocks: int | None = None,
    gate_input: torch.Tensor | None = None,
    gate_input_scale: torch.Tensor | None = None,
    gate_weight_qdata: torch.Tensor | None = None,
    gate_weight_scale: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    query_bias: torch.Tensor | None = None,
    output_input_scale: torch.Tensor | None = None,
    force_tile_ids: torch.Tensor | None = None,
    force_tile_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    *,
    head_slice_index: int = 0,
    num_head_slices: int = 1,
) -> None:
    """Add ``gate[gate_indices] * attention_output`` into ``base`` without a full-size output.

    The attention operands match
    ``convrot_int8_sparse_piper_projected_query_attention_output``, whose ``gate_*``
    operands project the coarse gate; ``gate`` is the residual gate, and the output
    dtype is ``base``'s. The linear backend adds each window's projection into its
    ``base`` rows in FP32; its native epilogue preserves projection rounding without scratch.
    """
    start_head, end_head = _resolve_head_slice(
        ratio_profile, query_weight_qdata, key, head_slice_index, num_head_slices
    )
    residual_add = output_common.validate_residual_add(
        base,
        gate,
        gate_indices,
        python_indexing,
        key,
        logical_sequence_length,
        block_lengths,
        weight_qdata.shape[0],
        force_tile_ids,
        force_tile_counts,
    )
    gate_projection = _prepare_optional_gate_projection(
        key,
        logical_sequence_length,
        block_lengths,
        gate_input,
        gate_input_scale,
        gate_weight_qdata,
        gate_weight_scale,
        gate_bias,
    )
    operands = SparseProjectedQueryOperands(
        query_input,
        query_input_scale,
        query_weight_qdata,
        query_weight_scale,
        query_norm_weight,
        cos,
        sin,
        query_norm_epsilon,
        softmax_scale,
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
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        query_chunk_rows,
        block_lengths,
        coarse_gate,
        coarse_scale,
        coarse_key_blocks,
        sparse_query_blocks,
        output_dtype=base.dtype,
        query_bias=query_bias,
        output_input_scale=output_input_scale,
        force_tile_ids=force_tile_ids,
        force_tile_counts=force_tile_counts,
        sinks=sinks,
        attn_gate=attn_gate,
    )
    operands.run(
        gate_projection=gate_projection,
        residual_add=residual_add,
        start_head=start_head,
        end_head=end_head,
    )


@_projected_query_attention_residual_add_op.register_fake
def _projected_query_attention_residual_add_op_fake(  # noqa: PLR0913, PLR0917
    base: torch.Tensor,
    gate: torch.Tensor,
    gate_indices: torch.Tensor,
    python_indexing: bool,
    _query_input: torch.Tensor,
    _query_input_scale: torch.Tensor,
    query_weight_qdata: torch.Tensor,
    _query_weight_scale: torch.Tensor,
    _query_norm_weight: torch.Tensor | None,
    _cos: torch.Tensor,
    _sin: torch.Tensor,
    _query_norm_epsilon: float,
    _softmax_scale: float,
    key: torch.Tensor,
    _key_scale: torch.Tensor,
    _key_center: torch.Tensor,
    _key_center_scale: torch.Tensor,
    _key_summary: torch.Tensor,
    _key_aux: torch.Tensor,
    _value: torch.Tensor,
    _value_scale_multiplier: torch.Tensor,
    _value_mean: torch.Tensor,
    ratio_profile: _SparsePiperRatioProfile,
    _sparse_key_blocks: int,
    logical_sequence_length: int,
    _routing_mode: int,
    weight_qdata: torch.Tensor,
    _weight_scale: torch.Tensor,
    _bias: torch.Tensor | None,
    _group_size: int,
    _query_chunk_rows: int = _DEFAULT_QUERY_CHUNK_ROWS,
    block_lengths: torch.Tensor | None = None,
    _coarse_gate: torch.Tensor | None = None,
    _coarse_scale: float | None = None,
    _coarse_key_blocks: int | None = None,
    _sparse_query_blocks: int | None = None,
    _gate_input: torch.Tensor | None = None,
    _gate_input_scale: torch.Tensor | None = None,
    _gate_weight_qdata: torch.Tensor | None = None,
    _gate_weight_scale: torch.Tensor | None = None,
    _gate_bias: torch.Tensor | None = None,
    _query_bias: torch.Tensor | None = None,
    _output_input_scale: torch.Tensor | None = None,
    force_tile_ids: torch.Tensor | None = None,
    force_tile_counts: torch.Tensor | None = None,
    _sinks: torch.Tensor | None = None,
    _attn_gate: torch.Tensor | None = None,
    *,
    head_slice_index: int = 0,
    num_head_slices: int = 1,
) -> None:
    _resolve_head_slice(ratio_profile, query_weight_qdata, key, head_slice_index, num_head_slices)
    output_common.validate_residual_add(
        base,
        gate,
        gate_indices,
        python_indexing,
        key,
        logical_sequence_length,
        block_lengths,
        weight_qdata.shape[0],
        force_tile_ids,
        force_tile_counts,
    )


__all__: list[str] = []
