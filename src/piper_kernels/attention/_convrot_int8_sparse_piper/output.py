"""Bounded-workspace sparse Piper attention followed by a ConvRot INT8 output projection."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from piper_kernels._residual import ResidualAdd
from piper_kernels._residual import validate_residual_add as validate_residual_add_operands
from piper_kernels.attention._convrot_int8_projection import output as projection_output
from piper_kernels.attention._fusion import _sparse_output as output_common
from piper_kernels.attention._kernels.sparse_piper.layout import SUPPORTED_HEAD_DIMS, TILE_ROWS
from piper_kernels.attention._sparse_piper._contracts import _SparsePiperRatioProfile
from piper_kernels.attention._sparse_piper.coarse import validate_coarse_scale
from piper_kernels.attention._validation import validate_attention_gate, validate_attention_sinks
from piper_kernels.ops._linear import _bias
from piper_kernels.ops._linear.convrot.int8.dispatch import LinearBackend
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


def _validate_optional_gate_projection(
    input_data: torch.Tensor | None,
    input_scale: torch.Tensor | None,
    weight_qdata: torch.Tensor | None,
    weight_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    batch: int,
    sequence_length: int,
    output_features: int,
    device: torch.device,
) -> bool:
    """Validate an absent or complete ConvRot INT8 coarse-gate operand set without tensor work."""
    required = input_data, weight_qdata, weight_scale
    if not output_common.has_optional_operands(
        required,
        (input_scale, bias),
        "projected ConvRot INT8 gate requires input and weight storage",
    ):
        return False
    assert input_data is not None
    assert weight_qdata is not None
    assert weight_scale is not None
    if (
        input_data.ndim != 3
        or input_data.shape[:2] != (batch, sequence_length)
        or input_data.device != device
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
        or input_scale.device != device
        or not input_scale.is_contiguous()
    ):
        raise ValueError("fused ConvRot INT8 gate input scale must match its prepared rows")
    if (
        weight_qdata.shape != (output_features, input_data.shape[-1])
        or weight_qdata.dtype is not torch.int8
        or weight_qdata.device != device
        or not weight_qdata.is_contiguous()
    ):
        raise ValueError("fused ConvRot INT8 gate weight must produce one D64/D128 vector per head")
    if (
        weight_scale.shape != (output_features, 1)
        or weight_scale.dtype is not torch.float32
        or weight_scale.device != device
        or not weight_scale.is_contiguous()
    ):
        raise ValueError("fused ConvRot INT8 gate weight scale must contain one FP32 value per row")
    if bias is not None and (
        bias.shape != (output_features,) or bias.device != device or not bias.is_contiguous()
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
    return True


@dataclass(frozen=True, slots=True)
class _ValidatedSparseOutput:
    """Validated query-head dimensions and head-slice bounds shared by fake and live runs."""

    batch: int
    heads: int
    sequence_length: int
    head_dim: int
    start_head: int
    end_head: int
    total_heads: int
    has_projected_gate: bool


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
    query_chunk_rows: int | None = None
    block_lengths: torch.Tensor | None = None
    coarse_gate: torch.Tensor | None = None
    coarse_scale: float | None = None
    coarse_key_blocks: int | None = None
    sparse_query_blocks: int | None = None
    gate_input: torch.Tensor | None = None
    gate_input_scale: torch.Tensor | None = None
    gate_weight_qdata: torch.Tensor | None = None
    gate_weight_scale: torch.Tensor | None = None
    gate_bias: torch.Tensor | None = None
    query_bias: torch.Tensor | None = None
    output_input_scale: torch.Tensor | None = None
    force_block_indices: torch.Tensor | None = None
    force_block_counts: torch.Tensor | None = None
    sinks: torch.Tensor | None = None
    attn_gate: torch.Tensor | None = None
    output_dtype: torch.dtype = torch.bfloat16

    def validate(
        self,
        *,
        head_slice_index: int = 0,
        num_head_slices: int = 1,
    ) -> _ValidatedSparseOutput:
        """Validate producer, sparse boundary, gate, and output metadata without tensor work."""
        if self.key.ndim != 4:
            raise ValueError(
                "fused sparse Piper output requires four-dimensional quantized storage"
            )
        key_batch, kv_heads, _storage_sequence_length, head_dim = self.key.shape
        if key_batch < 1 or kv_heads < 1 or head_dim not in SUPPORTED_HEAD_DIMS:
            raise ValueError(
                "fused sparse Piper output requires nonempty batches, KV heads, and D64/D128 heads"
            )
        if isinstance(self.logical_sequence_length, bool) or not isinstance(
            self.logical_sequence_length, (int, torch.SymInt)
        ):
            raise TypeError("fused sparse Piper logical sequence length must be an integer")
        if self.query_chunk_rows is not None and (
            isinstance(self.query_chunk_rows, bool)
            or not isinstance(self.query_chunk_rows, int)
            or self.query_chunk_rows < TILE_ROWS
            or self.query_chunk_rows % TILE_ROWS
        ):
            raise ValueError(
                "fused sparse Piper query chunk rows must be a positive multiple of 64"
            )
        sequence_length = output_common.validate_output_metadata(
            self.key,
            self.logical_sequence_length,
            self.block_lengths,
            output_dtype=self.output_dtype,
        )
        if (
            self.query_input.ndim != 3
            or self.query_input.shape[:2] != (key_batch, sequence_length)
            or self.query_input.shape[-1] != self.query_weight_qdata.shape[-1]
            or self.query_input.device != self.key.device
            or self.query_input.layout is not torch.strided
        ):
            raise ValueError(
                "fused ConvRot INT8 Q input must match the global attention rows and width"
            )
        batch, _, query_heads = query_projection._validate_inputs(
            self.query_input,
            self.query_input_scale,
            self.query_weight_qdata,
            self.query_weight_scale,
            self.query_norm_weight,
            self.cos,
            self.sin,
            norm_epsilon=self.query_norm_epsilon,
            softmax_scale=self.softmax_scale,
            head_dim=head_dim,
            bias=self.query_bias,
        )
        if query_heads < 1 or query_heads % kv_heads != 0:
            raise ValueError(
                "fused ConvRot INT8 Q heads must be divisible by sparse attention key heads"
            )
        if not 0 <= head_slice_index < num_head_slices:
            raise ValueError("sparse Piper head slice index must lie in [0, num_head_slices)")
        if (
            not self.ratio_profile.is_scalar
            and self.ratio_profile.num_heads != query_heads * num_head_slices
        ):
            raise ValueError("sparse Piper ratio profile must cover every head slice's query heads")
        output_common.validate_force_blocks(
            self.force_block_indices,
            self.force_block_counts,
            query_blocks=(sequence_length + TILE_ROWS - 1) // TILE_ROWS,
            device=self.key.device,
            batch=batch,
            heads=query_heads,
            allow_per_query_routes=self.ratio_profile.is_zero,
            required=self.ratio_profile.is_zero,
        )
        start_head = head_slice_index * query_heads
        end_head = start_head + query_heads

        input_features = query_heads * head_dim
        has_projected_gate = _validate_optional_gate_projection(
            self.gate_input,
            self.gate_input_scale,
            self.gate_weight_qdata,
            self.gate_weight_scale,
            self.gate_bias,
            batch=batch,
            sequence_length=sequence_length,
            output_features=input_features,
            device=self.key.device,
        )
        if self.coarse_gate is not None and has_projected_gate:
            raise ValueError("coarse gate cannot be both materialized and projected")
        has_coarse = self.coarse_gate is not None or has_projected_gate
        if (self.coarse_scale is not None) != has_coarse or (
            self.coarse_key_blocks is not None
        ) != has_coarse:
            raise ValueError("coarse output requires a coarse gate, scale, and key block scope")
        if self.coarse_scale is not None:
            validate_coarse_scale(self.coarse_scale)
        if self.coarse_gate is not None:
            output_common.validate_coarse_gate(
                self.coarse_gate,
                batch=batch,
                sequence_length=sequence_length,
                heads=query_heads,
                head_dim=head_dim,
                dtype=self.output_dtype,
                device=self.key.device,
            )

        validate_attention_sinks(
            "sparse Piper",
            self.sinks,
            heads=query_heads,
            device=self.key.device,
        )
        validate_attention_gate(
            "sparse Piper output",
            self.attn_gate,
            batch=batch,
            sequence=sequence_length,
            heads=query_heads,
            head_dim=head_dim,
            device=self.key.device,
        )
        validate_activation_scale(self.output_input_scale, self.key.device)
        projection_output.validate_output_projection(
            self.weight_qdata,
            self.weight_scale,
            self.bias,
            self.group_size,
            input_features=input_features,
            device=self.key.device,
            output_dtype=self.output_dtype,
            name="fused sparse Piper output",
        )
        return _ValidatedSparseOutput(
            batch=batch,
            heads=query_heads,
            sequence_length=sequence_length,
            head_dim=head_dim,
            start_head=start_head,
            end_head=end_head,
            total_heads=query_heads * num_head_slices,
            has_projected_gate=has_projected_gate,
        )

    def validate_residual_add(
        self,
        residual: tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool],
        *,
        head_slice_index: int = 0,
        num_head_slices: int = 1,
    ) -> tuple[_ValidatedSparseOutput, ResidualAdd]:
        """Validate sparse output and residual-add metadata without tensor work."""
        validated = self.validate(
            head_slice_index=head_slice_index,
            num_head_slices=num_head_slices,
        )
        base, gate, gate_indices, python_indexing = residual
        if base.ndim != 3 or base.shape[:2] != (validated.batch, validated.sequence_length):
            raise ValueError("sparse Piper residual base must have one row per output row")
        if base.device != self.key.device:
            raise ValueError("sparse Piper residual base must share the attention storage device")
        residual_add = ResidualAdd(
            base=base,
            gate=gate,
            gate_indices=gate_indices,
            python_indexing=python_indexing,
        )
        validate_residual_add_operands(base, residual_add, self.weight_qdata.shape[0])
        return validated, residual_add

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
            head_dim=validated_shape[3],
            bias=self.query_bias,
            validated_shape=validated_shape,
        )

    def _build_gate_projection(self, backend: LinearBackend) -> _GateProjection:
        assert self.gate_input is not None
        assert self.gate_input_scale is not None
        assert self.gate_weight_qdata is not None
        assert self.gate_weight_scale is not None
        return _GateProjection(
            self.gate_input,
            self.gate_input_scale,
            self.gate_weight_qdata,
            self.gate_weight_scale,
            self.gate_bias,
            backend,
        )

    def prepare_chunk_projector(
        self,
        sequence_length: int,
        query_chunk_rows: int,
        *,
        backend: LinearBackend,
        residual_add: ResidualAdd | None = None,
    ) -> tuple[output_common.ChunkProjector, tuple[torch.Tensor, ...]]:
        """Build chunked output-projection storage for the fusion's selected backend."""
        return projection_output.prepare_chunk_projector(
            sequence_length,
            query_chunk_rows,
            self.weight_qdata,
            self.weight_scale,
            self.bias,
            self.group_size,
            backend=backend,
            output_input_scale=self.output_input_scale,
            residual_add=residual_add,
            attn_gate=self.attn_gate,
        )

    def run(
        self,
        validated: _ValidatedSparseOutput,
        *,
        residual_add: ResidualAdd | None = None,
    ) -> torch.Tensor:
        """Lifetime-chunk Q through routing, attention, and ConvRot INT8 output."""
        projection_backend = fusion_backend.require_projection_backend(
            self.query_input, head_dim=validated.head_dim
        )
        backend = fusion_backend.require_output_backend(self.key)
        resolved_profile = (
            _SparsePiperRatioProfile(self.ratio_profile.expand_units(validated.total_heads))
            if self.ratio_profile.is_scalar
            else self.ratio_profile
        )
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
            resolved_profile,
            self.sparse_key_blocks,
            self.logical_sequence_length,
            self.routing_mode,
            self.block_lengths,
            self.coarse_gate,
            self.coarse_scale,
            self.coarse_key_blocks,
            self.sparse_query_blocks,
            has_projected_coarse_gate=validated.has_projected_gate,
            force_block_indices=self.force_block_indices,
            force_block_counts=self.force_block_counts,
            start_head=validated.start_head,
            end_head=validated.end_head,
            sinks=self.sinks,
        )
        project_query_chunk = partial(
            self._project_query_chunk,
            projection_backend=projection_backend,
            validated_shape=(
                validated.batch,
                validated.sequence_length,
                validated.heads,
                validated.head_dim,
            ),
        )
        resolved_chunk_rows = (
            output_common.select_workspace_query_chunk_rows(
                (validated.batch, validated.sequence_length, validated.heads, validated.head_dim),
                alignment=TILE_ROWS,
                device=self.key.device,
                output_dtype=self.output_dtype,
                allocates_attention_buffer=(
                    residual_add is not None
                    or self.weight_qdata.shape[0] < validated.heads * validated.head_dim
                ),
                has_projected_auxiliary=validated.has_projected_gate,
                balance=True,
            )
            if self.query_chunk_rows is None
            else self.query_chunk_rows
        )
        project_chunk, projector_tensors = self.prepare_chunk_projector(
            validated.sequence_length,
            resolved_chunk_rows,
            backend=backend,
            residual_add=residual_add,
        )
        gate_projection = (
            self._build_gate_projection(backend) if validated.has_projected_gate else None
        )
        return output_common.run_chunked_projected_query_attention_output(
            prepared,
            self.weight_qdata.shape[0],
            resolved_chunk_rows,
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
    query_chunk_rows: int | None = None,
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
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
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
        gate_input,
        gate_input_scale,
        gate_weight_qdata,
        gate_weight_scale,
        gate_bias,
        query_bias,
        output_input_scale,
        force_block_indices,
        force_block_counts,
        sinks,
        attn_gate,
        output_dtype,
    )
    validated = operands.validate()
    return operands.run(validated)


@_projected_query_attention_output_op.register_fake
def _projected_query_attention_output_op_fake(  # noqa: PLR0913, PLR0917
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
    query_chunk_rows: int | None = None,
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
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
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
        gate_input,
        gate_input_scale,
        gate_weight_qdata,
        gate_weight_scale,
        gate_bias,
        query_bias,
        output_input_scale,
        force_block_indices,
        force_block_counts,
        sinks,
        attn_gate,
        output_dtype,
    )
    validated = operands.validate()
    return key.new_empty(
        (validated.batch, validated.sequence_length, weight_qdata.shape[0]),
        dtype=output_dtype,
    )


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
    query_chunk_rows: int | None = None,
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
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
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
        gate_input,
        gate_input_scale,
        gate_weight_qdata,
        gate_weight_scale,
        gate_bias,
        query_bias,
        output_input_scale,
        force_block_indices,
        force_block_counts,
        sinks,
        attn_gate,
        base.dtype,
    )
    validated, residual_add = operands.validate_residual_add(
        (base, gate, gate_indices, python_indexing),
        head_slice_index=head_slice_index,
        num_head_slices=num_head_slices,
    )
    operands.run(validated, residual_add=residual_add)


@_projected_query_attention_residual_add_op.register_fake
def _projected_query_attention_residual_add_op_fake(  # noqa: PLR0913, PLR0917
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
    query_chunk_rows: int | None = None,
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
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    *,
    head_slice_index: int = 0,
    num_head_slices: int = 1,
) -> None:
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
        gate_input,
        gate_input_scale,
        gate_weight_qdata,
        gate_weight_scale,
        gate_bias,
        query_bias,
        output_input_scale,
        force_block_indices,
        force_block_counts,
        sinks,
        attn_gate,
        base.dtype,
    )
    operands.validate_residual_add(
        (base, gate, gate_indices, python_indexing),
        head_slice_index=head_slice_index,
        num_head_slices=num_head_slices,
    )


__all__: list[str] = []
