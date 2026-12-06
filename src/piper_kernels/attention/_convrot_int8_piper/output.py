"""Bounded Q projection, dense attention, and ConvRot INT8 output projection."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from piper_kernels._residual import ResidualAdd, validate_residual_add
from piper_kernels.attention._convrot_int8_projection import output as projection_output
from piper_kernels.attention._fusion import _output as pipeline
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    resolve_qk_quantization,
)
from piper_kernels.attention._piper import _quantized_dispatch as attention
from piper_kernels.attention._validation import validate_attention_gate, validate_attention_sinks
from piper_kernels.ops._linear.convrot.int8 import _backend as linear_backend
from piper_kernels.weights._convrot.int8._quantization import validate_activation_scale

from . import _backend, _schedule, query

# Share the storage cap with sparse; dense scheduling may select smaller windows.
DEFAULT_QUERY_CHUNK_ROWS = pipeline.DEFAULT_QUERY_CHUNK_ROWS


@dataclass(frozen=True, slots=True)
class DenseOutputOperands:
    """Shared operands for bounded dense ConvRot INT8 attention-output execution."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    query_weight: torch.Tensor
    query_weight_scale: torch.Tensor
    norm_weight: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor
    norm_epsilon: float
    softmax_scale: float
    query_bias: torch.Tensor | None
    key: torch.Tensor
    key_scale: torch.Tensor
    key_center: torch.Tensor
    value: torch.Tensor
    multiplier: torch.Tensor
    log_scale: torch.Tensor
    value_mean: torch.Tensor
    key_length: int
    is_causal: bool
    output_dtype: torch.dtype
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    bias: torch.Tensor | None
    group_size: int
    output_input_scale: torch.Tensor | None
    head_dim: int
    query_chunk_rows: int | None = None
    sinks: torch.Tensor | None = None
    attn_gate: torch.Tensor | None = None

    def validate(self) -> tuple[int, int, int, int]:
        """Validate producer, native context, and output metadata without tensor work."""
        batch, sequence, heads, head_dim = query._validate_inputs(
            self.input_qdata,
            self.input_scale,
            self.query_weight,
            self.query_weight_scale,
            self.norm_weight,
            self.cos,
            self.sin,
            self.norm_epsilon,
            self.softmax_scale,
            self.query_bias,
            self.head_dim,
        )
        shape = (batch, heads, sequence, head_dim)
        attention.validate_quantized_context(
            self.key,
            self.key_scale,
            self.key_center,
            self.value,
            self.multiplier,
            self.log_scale,
            self.value_mean,
            query_shape=shape,
            query_device=self.input_qdata.device,
            key_length=self.key_length,
            is_causal=self.is_causal,
            output_dtype=self.output_dtype,
        )
        if self.query_chunk_rows is not None and (
            isinstance(self.query_chunk_rows, bool)
            or not isinstance(self.query_chunk_rows, int)
            or self.query_chunk_rows < 128
            or self.query_chunk_rows % 128
        ):
            raise ValueError("dense Piper query chunks must be positive multiples of 128 rows")
        validate_activation_scale(self.output_input_scale, self.input_qdata.device)
        validate_attention_sinks(
            "dense Piper output",
            self.sinks,
            heads=heads,
            device=self.input_qdata.device,
        )
        validate_attention_gate(
            "dense Piper output",
            self.attn_gate,
            batch=batch,
            sequence=sequence,
            heads=heads,
            head_dim=head_dim,
            device=self.input_qdata.device,
        )
        projection_output.validate_output_projection(
            self.weight_qdata,
            self.weight_scale,
            self.bias,
            self.group_size,
            input_features=heads * head_dim,
            device=self.input_qdata.device,
            output_dtype=self.output_dtype,
            name="dense Piper output",
        )
        return shape

    def validate_residual_add(
        self,
        residual: tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool],
    ) -> tuple[tuple[int, int, int, int], ResidualAdd]:
        """Check attention-output and residual metadata without tensor work."""
        shape = self.validate()
        batch, _, sequence, _ = shape
        base, gate, gate_indices, python_indexing = residual
        if base.ndim != 3 or base.shape[:2] != (batch, sequence):
            raise ValueError("dense Piper residual base must have one row per query token")
        if base.device != self.input_qdata.device:
            raise ValueError("dense Piper residual base must share the input storage device")
        residual_add = ResidualAdd(
            base=base,
            gate=gate,
            gate_indices=gate_indices,
            python_indexing=python_indexing,
        )
        validate_residual_add(base, residual_add, self.weight_qdata.shape[0])
        return shape, residual_add

    def prepare_window_runner(
        self,
        query_shape: tuple[int, int, int, int],
        capacity: int,
    ) -> Callable[[int, int, torch.Tensor], None]:
        """Prepare native projection/attention state and reusable Q scratch for chunked launches."""
        batch, heads, sequence, head_dim = query_shape
        backend = _backend.require_projection_backend(self.input_qdata, head_dim=head_dim)
        context = attention.prepare_quantized_context(
            self.key,
            self.key_scale,
            self.key_center,
            self.value,
            self.multiplier,
            self.log_scale,
            self.value_mean,
            query_length=sequence,
            key_length=self.key_length,
            is_causal=self.is_causal,
        )
        # Q scales follow the granularity of the validated K scales.
        granularity = resolve_qk_quantization(self.key_scale, self.key.shape[2])
        query_buffers = query._new_outputs(
            self.input_qdata, (batch, capacity, heads, head_dim), granularity
        )

        def launch_window(
            global_start: int,
            rows: int,
            attention_chunk: torch.Tensor,
        ) -> None:
            backend.project_query(
                self.input_qdata,
                self.input_scale,
                self.query_weight,
                self.query_weight_scale,
                self.norm_weight,
                self.cos,
                self.sin,
                self.norm_epsilon,
                self.softmax_scale,
                self.query_bias,
                chunk_start=global_start,
                chunk_rows=rows,
                out=query_buffers,
            )
            attention.launch_quantized_attention_into(
                context,
                *query_buffers,
                attention_chunk.transpose(1, 2),
                global_row_offset=global_start,
                sinks=self.sinks,
            )

        return launch_window

    def prepare_chunk_projector(
        self,
        sequence_length: int,
        chunk_rows: int,
        *,
        backend: linear_backend.LinearBackend,
        residual_add: ResidualAdd | None = None,
    ) -> tuple[pipeline.ChunkProjector, tuple[torch.Tensor, ...]]:
        """Build chunked output-projection storage for the shared backend."""
        return projection_output.prepare_chunk_projector(
            sequence_length,
            chunk_rows,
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
        query_shape: tuple[int, int, int, int],
        *,
        residual_add: ResidualAdd | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run validated Q windows through attention and a chunk projector.

        Without ``out``, attention windows may borrow unwritten output rows; ``out`` rows
        hold live data, so attention then uses separate bounded buffers.
        """
        batch, heads, sequence, head_dim = query_shape
        maximum_chunk_rows = (
            pipeline.select_workspace_query_chunk_rows(
                (batch, sequence, heads, head_dim),
                alignment=128,
                device=self.input_qdata.device,
                output_dtype=self.output_dtype,
                allocates_attention_buffer=(
                    out is not None or self.weight_qdata.shape[0] < heads * head_dim
                ),
            )
            if self.query_chunk_rows is None
            else self.query_chunk_rows
        )
        resolved_chunk_rows = _schedule.select_query_chunk_rows(
            (batch, heads, sequence, head_dim),
            self.input_qdata.device,
            maximum_chunk_rows,
            is_causal=self.is_causal,
        )
        resolved_output_backend = linear_backend.require_linear_backend(self.input_qdata)
        launch_window = self.prepare_window_runner(
            query_shape,
            min(resolved_chunk_rows, sequence),
        )
        project_chunk, retained = self.prepare_chunk_projector(
            sequence,
            resolved_chunk_rows,
            backend=resolved_output_backend,
            residual_add=residual_add,
        )

        def launch_chunk(
            output: torch.Tensor, start: int, rows: int, _auxiliary: torch.Tensor | None
        ) -> None:
            launch_window(start, rows, output)

        return pipeline.run_chunked_attention_output(
            (batch, sequence, heads, head_dim),
            self.input_qdata.device,
            self.weight_qdata.shape[0],
            resolved_chunk_rows,
            launch_chunk,
            project_chunk,
            retained,
            output_dtype=self.output_dtype,
            out=out,
            reuse_output_for_attention=out is None,
        )


@torch.library.custom_op(
    "piper_kernels::convrot_int8_piper_projected_query_attention_output",
    mutates_args=(),
    tags=(torch.Tag.cudagraph_unsafe,),
)
def _projected_query_attention_output_op(  # noqa: PLR0913, PLR0917
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    query_weight: torch.Tensor,
    query_weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    softmax_scale: float,
    query_bias: torch.Tensor | None,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    value: torch.Tensor,
    multiplier: torch.Tensor,
    log_scale: torch.Tensor,
    value_mean: torch.Tensor,
    key_length: int,
    is_causal: bool,
    output_dtype: torch.dtype,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    output_input_scale: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    *,
    head_dim: int,
    query_chunk_rows: int | None = None,
) -> torch.Tensor:
    """Pipeline Q through attention and output projection in bounded query windows."""
    operands = DenseOutputOperands(
        input_qdata,
        input_scale,
        query_weight,
        query_weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon,
        softmax_scale,
        query_bias,
        key,
        key_scale,
        key_center,
        value,
        multiplier,
        log_scale,
        value_mean,
        key_length,
        is_causal,
        output_dtype,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        output_input_scale,
        head_dim,
        query_chunk_rows,
        sinks,
        attn_gate,
    )
    shape = operands.validate()
    if shape[0] == 0:
        return input_qdata.new_empty((0, shape[2], weight_qdata.shape[0]), dtype=output_dtype)
    return operands.run(shape)


@_projected_query_attention_output_op.register_fake
def _projected_query_attention_output_op_fake(  # noqa: PLR0913, PLR0917
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    query_weight: torch.Tensor,
    query_weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    softmax_scale: float,
    query_bias: torch.Tensor | None,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    value: torch.Tensor,
    multiplier: torch.Tensor,
    log_scale: torch.Tensor,
    value_mean: torch.Tensor,
    key_length: int,
    is_causal: bool,
    output_dtype: torch.dtype,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    output_input_scale: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    *,
    head_dim: int,
    query_chunk_rows: int | None = None,
) -> torch.Tensor:
    operands = DenseOutputOperands(
        input_qdata,
        input_scale,
        query_weight,
        query_weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon,
        softmax_scale,
        query_bias,
        key,
        key_scale,
        key_center,
        value,
        multiplier,
        log_scale,
        value_mean,
        key_length,
        is_causal,
        output_dtype,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        output_input_scale,
        head_dim,
        query_chunk_rows,
        sinks,
        attn_gate,
    )
    batch, _, sequence, _ = operands.validate()
    return input_qdata.new_empty((batch, sequence, weight_qdata.shape[0]), dtype=output_dtype)


@torch.library.custom_op(
    "piper_kernels::convrot_int8_piper_projected_query_attention_residual_add_",
    mutates_args=("base",),
    tags=(torch.Tag.cudagraph_unsafe,),
)
def _projected_query_attention_residual_add_op(  # noqa: PLR0913, PLR0917
    base: torch.Tensor,
    gate: torch.Tensor,
    gate_indices: torch.Tensor,
    python_indexing: bool,
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    query_weight: torch.Tensor,
    query_weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    softmax_scale: float,
    query_bias: torch.Tensor | None,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    value: torch.Tensor,
    multiplier: torch.Tensor,
    log_scale: torch.Tensor,
    value_mean: torch.Tensor,
    key_length: int,
    is_causal: bool,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    output_input_scale: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    *,
    head_dim: int,
    query_chunk_rows: int | None = None,
) -> None:
    """Add ``gate[gate_indices] * attention_output`` into ``base`` without a full-size output.

    The attention operands match ``convrot_int8_piper_projected_query_attention_output``;
    the output dtype is ``base``'s. The linear backend adds each window's projection
    into its ``base`` rows in FP32.
    """
    operands = DenseOutputOperands(
        input_qdata,
        input_scale,
        query_weight,
        query_weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon,
        softmax_scale,
        query_bias,
        key,
        key_scale,
        key_center,
        value,
        multiplier,
        log_scale,
        value_mean,
        key_length,
        is_causal,
        base.dtype,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        output_input_scale,
        head_dim,
        query_chunk_rows,
        sinks,
        attn_gate,
    )
    shape, residual_add = operands.validate_residual_add(
        (base, gate, gate_indices, python_indexing)
    )
    if shape[0] == 0:
        return
    operands.run(shape, residual_add=residual_add, out=base)


@_projected_query_attention_residual_add_op.register_fake
def _projected_query_attention_residual_add_op_fake(  # noqa: PLR0913, PLR0917
    base: torch.Tensor,
    gate: torch.Tensor,
    gate_indices: torch.Tensor,
    python_indexing: bool,
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    query_weight: torch.Tensor,
    query_weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    softmax_scale: float,
    query_bias: torch.Tensor | None,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    value: torch.Tensor,
    multiplier: torch.Tensor,
    log_scale: torch.Tensor,
    value_mean: torch.Tensor,
    key_length: int,
    is_causal: bool,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    output_input_scale: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    *,
    head_dim: int,
    query_chunk_rows: int | None = None,
) -> None:
    operands = DenseOutputOperands(
        input_qdata,
        input_scale,
        query_weight,
        query_weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon,
        softmax_scale,
        query_bias,
        key,
        key_scale,
        key_center,
        value,
        multiplier,
        log_scale,
        value_mean,
        key_length,
        is_causal,
        base.dtype,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        output_input_scale,
        head_dim,
        query_chunk_rows,
        sinks,
        attn_gate,
    )
    operands.validate_residual_add((base, gate, gate_indices, python_indexing))


__all__: list[str] = []
