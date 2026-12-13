"""Metadata validation and output allocation for dense ConvRot INT8 Piper projections."""

from __future__ import annotations

import torch

from piper_kernels._residual import ResidualAdd, validate_residual_add
from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    count_key_scales,
    count_query_scales,
    validate_qk_quantization,
)
from piper_kernels.attention._piper import validation as attention_validation
from piper_kernels.attention._validation import validate_attention_gate, validate_attention_sinks
from piper_kernels.weights._convrot._quantization import validate_activation_scale

from .._output import validate_output_projection
from .._validation import (
    resolve_head_dim,
    validate_projection_inputs,
    validate_qk_projection_inputs,
)
from .contracts import DenseOutputOperands, KeyOutput, QueryOutput, ValueOutput


def validate_qk_inputs(  # noqa: PLR0913 - mirrors shared Q/K projection boundary
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    norm_epsilon: float,
    name: str,
    bias: torch.Tensor | None,
    head_dim: int | None,
) -> tuple[int, int, int, int]:
    """Add dense projection dimensions and inference checks to the shared Q/K contract."""
    batch, sequence_length, heads = validate_qk_projection_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon=norm_epsilon,
        name=name,
        head_dim=head_dim,
        bias=bias,
    )
    if heads < 1 or input_qdata.shape[2] < 1:
        raise ValueError(f"{name} projection requires nonempty head and input dimensions")
    if torch.is_grad_enabled() and any(
        operand is not None and operand.requires_grad
        for operand in (input_scale, weight_scale, norm_weight, cos, sin, bias)
    ):
        raise RuntimeError(f"{name} projection is inference-only")
    return batch, sequence_length, heads, resolve_head_dim(norm_weight, head_dim)


def validate_query_inputs(  # noqa: PLR0913, PLR0917 - matches Q projection boundary
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    softmax_scale: float,
    bias: torch.Tensor | None,
    head_dim: int | None,
) -> tuple[int, int, int, int]:
    """Validate dense Piper Q projection metadata and softmax scale."""
    shape = validate_qk_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon=norm_epsilon,
        name="dense Piper Q",
        head_dim=head_dim,
        bias=bias,
    )
    validate_positive_finite_float(
        softmax_scale,
        "dense Piper Q projection softmax scale must be finite and positive",
    )
    return shape


def allocate_query_outputs(
    input_qdata: torch.Tensor,
    shape: tuple[int, int, int, int],
    qk_quantization: str,
) -> QueryOutput:
    """Allocate Q64-padded INT8 Q codes and FP32 Q32/per-row scale storage."""
    batch, sequence_length, heads, head_dim = shape
    storage_length = (sequence_length + 63) // 64 * 64
    num_scales = count_query_scales(storage_length, validate_qk_quantization(qk_quantization))
    return (
        input_qdata.new_empty((batch, heads, storage_length, head_dim)),
        input_qdata.new_empty((batch, heads, num_scales), dtype=torch.float32),
    )


def validate_key_inputs(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    bias: torch.Tensor | None,
    head_dim: int | None,
) -> tuple[int, int, int, int]:
    """Validate dense Piper K projection metadata without tensor work."""
    return validate_qk_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon=norm_epsilon,
        name="dense Piper K",
        bias=bias,
        head_dim=head_dim,
    )


def allocate_key_outputs(
    input_qdata: torch.Tensor,
    shape: tuple[int, int, int, int],
    qk_quantization: str,
) -> KeyOutput:
    """Allocate K64-padded INT8 K codes, FP32 scales, and K1024 rotated centers."""
    batch, sequence, heads, head_dim = shape
    storage = (sequence + 63) // 64 * 64
    chunks = (sequence + 1023) // 1024
    num_scales = count_key_scales(storage, validate_qk_quantization(qk_quantization))
    return (
        input_qdata.new_empty((batch, heads, storage, head_dim)),
        input_qdata.new_empty((batch, heads, num_scales), dtype=torch.float32),
        input_qdata.new_empty((batch, heads, chunks, head_dim), dtype=torch.float32),
    )


def validate_value_inputs(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    head_dim: int,
    is_causal: bool,
) -> tuple[int, int, int, int]:
    """Validate dense Piper V projection metadata without tensor work."""
    resolved_head_dim = resolve_head_dim(None, head_dim)
    if not isinstance(is_causal, bool):
        raise TypeError("dense Piper V is_causal must be boolean")
    batch, sequence, heads = validate_projection_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        head_dim=resolved_head_dim,
        name="dense Piper V",
    )
    if sequence < 1 or input_qdata.shape[2] < 1 or heads < 1:
        raise ValueError("dense Piper V input dimensions must be positive")
    if torch.is_grad_enabled() and any(
        operand is not None and operand.requires_grad
        for operand in (input_scale, weight_scale, bias)
    ):
        raise RuntimeError("dense Piper V projection is inference-only")
    return batch, sequence, heads, resolved_head_dim


def allocate_value_outputs(
    input_qdata: torch.Tensor,
    shape: tuple[int, int, int, int],
) -> ValueOutput:
    """Allocate K64-padded INT8 V codes, per-token FP32 multipliers, and V1024 means."""
    batch, sequence, heads, head_dim = shape
    storage = (sequence + 63) // 64 * 64
    chunks = (sequence + 1023) // 1024
    return (
        input_qdata.new_empty((batch, heads, head_dim, storage)),
        input_qdata.new_empty((batch, heads, storage), dtype=torch.float32),
        input_qdata.new_empty((batch, heads, chunks, head_dim), dtype=torch.float32),
    )


def validate_dense_output_operands(operands: DenseOutputOperands) -> tuple[int, int, int, int]:
    """Validate producer, native context, and output metadata without tensor work."""
    batch, sequence, heads, head_dim = validate_query_inputs(
        operands.input_qdata,
        operands.input_scale,
        operands.query_weight,
        operands.query_weight_scale,
        operands.norm_weight,
        operands.cos,
        operands.sin,
        operands.norm_epsilon,
        operands.softmax_scale,
        operands.query_bias,
        operands.head_dim,
    )
    shape = (batch, heads, sequence, head_dim)
    attention_validation.validate_quantized_context(
        operands.key,
        operands.key_scale,
        operands.key_center,
        operands.value,
        operands.multiplier,
        operands.value_mean,
        query_shape=shape,
        query_device=operands.input_qdata.device,
        key_length=operands.key_length,
        is_causal=operands.is_causal,
        output_dtype=operands.output_dtype,
    )
    if operands.query_chunk_rows is not None and (
        isinstance(operands.query_chunk_rows, bool)
        or not isinstance(operands.query_chunk_rows, int)
        or operands.query_chunk_rows < 128
        or operands.query_chunk_rows % 128
    ):
        raise ValueError("dense Piper query chunks must be positive multiples of 128 rows")
    validate_activation_scale(operands.output_input_scale, operands.input_qdata.device)
    validate_attention_sinks(
        "dense Piper output",
        operands.sinks,
        heads=heads,
        device=operands.input_qdata.device,
    )
    validate_attention_gate(
        "dense Piper output",
        operands.attn_gate,
        batch=batch,
        sequence=sequence,
        heads=heads,
        head_dim=head_dim,
        device=operands.input_qdata.device,
    )
    validate_output_projection(
        operands.weight_qdata,
        operands.weight_scale,
        operands.bias,
        operands.group_size,
        input_features=heads * head_dim,
        device=operands.input_qdata.device,
        output_dtype=operands.output_dtype,
        name="dense Piper output",
    )
    return shape


def validate_dense_output_residual_add(
    operands: DenseOutputOperands,
    residual: tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool],
) -> tuple[tuple[int, int, int, int], ResidualAdd]:
    """Check attention-output and in-place gated residual metadata without tensor work."""
    shape = validate_dense_output_operands(operands)
    batch, _, sequence, _ = shape
    base, gate, gate_indices, python_indexing = residual
    if base.ndim != 3 or base.shape[:2] != (batch, sequence):
        raise ValueError("dense Piper residual base must have one row per query token")
    if base.device != operands.input_qdata.device:
        raise ValueError("dense Piper residual base must share the input storage device")
    residual_add = ResidualAdd(
        base=base,
        gate=gate,
        gate_indices=gate_indices,
        python_indexing=python_indexing,
    )
    validate_residual_add(base, residual_add, operands.weight_qdata.shape[0])
    return shape, residual_add


__all__ = [
    "allocate_key_outputs",
    "allocate_query_outputs",
    "allocate_value_outputs",
    "validate_dense_output_operands",
    "validate_dense_output_residual_add",
    "validate_key_inputs",
    "validate_qk_inputs",
    "validate_query_inputs",
    "validate_value_inputs",
]
