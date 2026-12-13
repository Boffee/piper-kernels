"""Shared orchestration, query-window scheduling, and lazy vendor routing for dense Piper."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import torch

from piper_kernels._residual import ResidualAdd
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    resolve_qk_quantization,
)
from piper_kernels.attention._piper import dispatch as attention
from piper_kernels.ops._linear.convrot.int8 import dispatch as linear_backend

from ... import _pipeline as pipeline
from .. import _output as projection_output
from ._amd.tuning import resolve_arch_tuning as _resolve_amd_tuning
from ._nvidia.tuning import resolve_arch_tuning as _resolve_nvidia_tuning
from .contracts import (
    HEAD_DIM_VALUES,
    DenseKeyOperands,
    DenseOutputOperands,
    DenseProjectionBackend,
    DenseQueryOperands,
    DenseValueOperands,
    KeyOutput,
    ValueOutput,
)
from .validation import allocate_key_outputs, allocate_query_outputs, allocate_value_outputs

# Share the storage cap with sparse; dense scheduling may select smaller windows.
DEFAULT_QUERY_CHUNK_ROWS = pipeline.DEFAULT_QUERY_CHUNK_ROWS
_ALIGNMENT = 128


@cache
def _get_nvidia_backend() -> DenseProjectionBackend:
    from ._nvidia.backend import BACKEND  # noqa: PLC0415

    return BACKEND


@cache
def _get_amd_backend() -> DenseProjectionBackend:
    from ._amd.backend import BACKEND  # noqa: PLC0415

    return BACKEND


def select_projection_backend(
    input: torch.Tensor,  # noqa: A002
    *,
    head_dim: int = 128,
    target: AcceleratorTarget | None = None,
) -> DenseProjectionBackend | None:
    """Return typed Q/K/V operations for exact SM89/SM12x or RDNA4 D64/D128."""
    if head_dim not in HEAD_DIM_VALUES:
        return None
    resolved_target = AcceleratorTarget.from_device(input.device) if target is None else target
    if _resolve_nvidia_tuning(resolved_target) is not None:
        return _get_nvidia_backend()
    if _resolve_amd_tuning(resolved_target) is not None:
        return _get_amd_backend()
    return None


def require_projection_backend(
    input: torch.Tensor,  # noqa: A002
    *,
    head_dim: int = 128,
    target: AcceleratorTarget | None = None,
) -> DenseProjectionBackend:
    """Require a native projection backend after validating execution inputs."""
    backend = select_projection_backend(input, head_dim=head_dim, target=target)
    if backend is None:
        raise ValueError(f"ConvRot INT8 dense projections are unavailable on {input.device}")
    return backend


def _balanced_query_chunk_rows(sequence: int, maximum: int) -> int:
    """Choose the smallest aligned uniform window with the minimum chunk count."""
    chunks = (sequence + maximum - 1) // maximum
    rows = (sequence + chunks - 1) // chunks
    return (rows + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT


def _wave_query_chunk_rows(
    sequence: int,
    maximum: int,
    *,
    block_rows: int,
    parallel_heads: int,
    concurrent_blocks: int,
) -> int:
    """Avoid extra partially occupied waves without exceeding the validated cap.

    A noncausal CTA traverses all K tiles, so a few CTAs spilling into an extra
    scheduling wave can cost nearly another full traversal. Compare balanced
    windows with the largest aligned window below a whole-wave boundary. Use
    the latter only when it reduces total waves, including the final window;
    ties retain balanced storage and its minimum launch count.
    """
    balanced = _balanced_query_chunk_rows(sequence, maximum)
    if sequence <= maximum or concurrent_blocks < 1:
        return balanced
    waves = (maximum // block_rows * parallel_heads) // concurrent_blocks
    wave_rows = waves * concurrent_blocks // parallel_heads * block_rows
    wave_rows = wave_rows // _ALIGNMENT * _ALIGNMENT
    if wave_rows < _ALIGNMENT:
        return balanced

    def total_waves(rows: int) -> int:
        full, tail = divmod(sequence, rows)

        def window_waves(length: int) -> int:
            blocks = (length + block_rows - 1) // block_rows * parallel_heads
            return (blocks + concurrent_blocks - 1) // concurrent_blocks

        return full * window_waves(rows) + window_waves(tail)

    return wave_rows if total_waves(wave_rows) < total_waves(balanced) else balanced


def select_query_chunk_rows(
    query_shape: tuple[int, int, int, int],
    device: torch.device,
    maximum: int,
    *,
    is_causal: bool,
) -> int:
    """Use calibrated occupancy only for the corresponding device/kernel plan.

    Shapes and the 128-aligned cap are already validated. This function reads
    hardware metadata only; it does not compile or launch a calibration kernel.
    Other backends and causal attention retain balanced windows.
    """
    batch, heads, sequence, head_dim = query_shape
    balanced = _balanced_query_chunk_rows(sequence, maximum)
    if sequence <= maximum or is_causal:
        return balanced
    target = AcceleratorTarget.from_device(device)
    if not target.is_nvidia_cuda:
        return balanced
    plan = attention.select_execution_plan(target, head_dim=head_dim, is_causal=is_causal)
    if not plan.output_ctas_per_sm:
        return balanced
    multiprocessors = torch.cuda.get_device_properties(device).multi_processor_count
    return _wave_query_chunk_rows(
        sequence,
        maximum,
        block_rows=plan.block_m,
        parallel_heads=batch * heads,
        concurrent_blocks=multiprocessors * plan.output_ctas_per_sm,
    )


def run_project_key(  # noqa: PLR0913 - mirrors project_key custom_op arguments
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    bias: torch.Tensor | None = None,
    *,
    shape: tuple[int, int, int, int],
    qk_quantization: str,
) -> KeyOutput:
    """Allocate K outputs and execute validated dense Piper K projection."""
    backend = require_projection_backend(input_qdata, head_dim=shape[-1])
    output = allocate_key_outputs(input_qdata, shape, qk_quantization)
    backend.project_key(
        DenseKeyOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            norm_weight=norm_weight,
            cos=cos,
            sin=sin,
            norm_epsilon=norm_epsilon,
            out=output,
            bias=bias,
        )
    )
    return output


def run_project_value(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    shape: tuple[int, int, int, int],
    is_causal: bool,
) -> ValueOutput:
    """Allocate V outputs and execute validated dense Piper V projection."""
    backend = require_projection_backend(input_qdata, head_dim=shape[-1])
    output = allocate_value_outputs(input_qdata, shape)
    backend.project_value(
        DenseValueOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            is_causal=is_causal,
            out=output,
            bias=bias,
        )
    )
    return output


def _prepare_window_runner(
    operands: DenseOutputOperands,
    query_shape: tuple[int, int, int, int],
    capacity: int,
) -> Callable[[int, int, torch.Tensor], None]:
    """Prepare native projection/attention state and reusable Q scratch for chunked launches."""
    batch, heads, _sequence, head_dim = query_shape
    backend = require_projection_backend(operands.input_qdata, head_dim=head_dim)
    context = attention.prepare_quantized_context(
        operands.key,
        operands.key_scale,
        operands.key_center,
        operands.value,
        operands.multiplier,
        operands.value_mean,
        key_length=operands.key_length,
        is_causal=operands.is_causal,
    )
    # Q scales follow the granularity of the validated K scales.
    granularity = resolve_qk_quantization(operands.key_scale, operands.key.shape[2])
    query_buffers = allocate_query_outputs(
        operands.input_qdata, (batch, capacity, heads, head_dim), granularity
    )

    def launch_window(
        global_start: int,
        rows: int,
        attention_chunk: torch.Tensor,
    ) -> None:
        backend.project_query(
            DenseQueryOperands(
                input_qdata=operands.input_qdata,
                input_scale=operands.input_scale,
                weight_qdata=operands.query_weight,
                weight_scale=operands.query_weight_scale,
                norm_weight=operands.norm_weight,
                cos=operands.cos,
                sin=operands.sin,
                norm_epsilon=operands.norm_epsilon,
                softmax_scale=operands.softmax_scale,
                out=query_buffers,
                bias=operands.query_bias,
                chunk_start=global_start,
                chunk_rows=rows,
            )
        )
        attention.launch_quantized_attention_into(
            context,
            *query_buffers,
            attention_chunk.transpose(1, 2),
            global_row_offset=global_start,
            sinks=operands.sinks,
        )

    return launch_window


def _run_dense_output(
    operands: DenseOutputOperands,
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
            device=operands.input_qdata.device,
            output_dtype=operands.output_dtype,
            allocates_attention_buffer=(
                out is not None or operands.weight_qdata.shape[0] < heads * head_dim
            ),
        )
        if operands.query_chunk_rows is None
        else operands.query_chunk_rows
    )
    resolved_chunk_rows = select_query_chunk_rows(
        (batch, heads, sequence, head_dim),
        operands.input_qdata.device,
        maximum_chunk_rows,
        is_causal=operands.is_causal,
    )
    resolved_output_backend = linear_backend.require_linear_backend(operands.input_qdata)
    launch_window = _prepare_window_runner(
        operands,
        query_shape,
        min(resolved_chunk_rows, sequence),
    )
    project_chunk, retained = projection_output.prepare_chunk_projector(
        sequence,
        resolved_chunk_rows,
        operands.weight_qdata,
        operands.weight_scale,
        operands.bias,
        operands.group_size,
        backend=resolved_output_backend,
        output_input_scale=operands.output_input_scale,
        residual_add=residual_add,
        attn_gate=operands.attn_gate,
    )

    def launch_chunk(
        output: torch.Tensor, start: int, rows: int, _auxiliary: torch.Tensor | None
    ) -> None:
        launch_window(start, rows, output)

    return pipeline.run_chunked_attention_output(
        (batch, sequence, heads, head_dim),
        operands.input_qdata.device,
        operands.weight_qdata.shape[0],
        resolved_chunk_rows,
        launch_chunk,
        project_chunk,
        retained,
        output_dtype=operands.output_dtype,
        out=out,
        reuse_output_for_attention=out is None,
    )


def run_projected_query_attention_output(
    operands: DenseOutputOperands,
    query_shape: tuple[int, int, int, int],
) -> torch.Tensor:
    """Execute bounded Q projection, dense Piper attention, and ConvRot INT8 output projection."""
    return _run_dense_output(operands, query_shape)


def run_projected_query_attention_residual_add(
    operands: DenseOutputOperands,
    query_shape: tuple[int, int, int, int],
    residual_add: ResidualAdd,
) -> None:
    """Execute bounded Q projection, dense Piper attention, and in-place gated residual add."""
    _run_dense_output(operands, query_shape, residual_add=residual_add, out=residual_add.base)


__all__ = [
    "DEFAULT_QUERY_CHUNK_ROWS",
    "require_projection_backend",
    "run_project_key",
    "run_project_value",
    "run_projected_query_attention_output",
    "run_projected_query_attention_residual_add",
    "select_projection_backend",
    "select_query_chunk_rows",
]
