"""PyTorch custom operators and fake kernels for fused ConvRot INT8 sparse-Piper projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from typing import Any

import torch

from piper_kernels.attention._piper._budget import _SparsePiperRatioProfile
from piper_kernels.attention._piper.contracts import validate_routing_mode

from .._validation import resolve_head_dim
from . import dispatch
from .contracts import DENSE_RATIO_PROFILE, SparseOutputOperands
from .validation import (
    allocate_key_storage,
    allocate_value_storage,
    validate_key_inputs,
    validate_optional_block_lengths,
    validate_sparse_output_operands,
    validate_sparse_output_residual_add,
)


@torch.library.custom_op(
    "piper_kernels::convrot_int8_piper_project_key",
    mutates_args=(),
)
def project_key_op(  # noqa: PLR0913, PLR0917
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    norm_epsilon: float | None,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    head_dim: int | None = None,
    emit_summaries: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project and tile-center ConvRot INT8 keys into sparse-Piper K64 storage."""
    return dispatch.launch_key_projection(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon,
        routing_mode,
        block_lengths,
        head_dim=head_dim,
        bias=bias,
        emit_summaries=emit_summaries,
    )


@project_key_op.register_fake
def _project_key_op_fake(  # noqa: PLR0913, PLR0917
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    norm_epsilon: float | None,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    head_dim: int | None = None,
    emit_summaries: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    return allocate_key_storage(
        input_qdata,
        batch,
        heads,
        sequence_length,
        resolved_head_dim,
        routing_mode,
        emit_summaries=emit_summaries,
    )


@torch.library.custom_op(
    "piper_kernels::convrot_int8_piper_project_value",
    mutates_args=(),
)
def project_value_op(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    block_lengths: torch.Tensor | None = None,
    head_dim: int = 128,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project and tile-center ConvRot INT8 values into sparse-Piper 5-D V storage."""
    return dispatch.launch_value_projection(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        block_lengths,
        head_dim=head_dim,
        bias=bias,
    )


@project_value_op.register_fake
def _project_value_op_fake(
    input_qdata: torch.Tensor,
    _input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    _weight_scale: torch.Tensor,
    _block_lengths: torch.Tensor | None = None,
    head_dim: int = 128,
    _bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, sequence_length, _input_features = input_qdata.shape
    heads = weight_qdata.shape[0] // head_dim
    return allocate_value_storage(
        input_qdata,
        batch,
        heads,
        sequence_length,
        head_dim,
    )


_SPARSE_OUTPUT_FIELDS: tuple[str, ...] = tuple(
    field.name for field in fields(SparseOutputOperands) if field.name != "output_dtype"
)


def _pack_output_operands(
    namespace: Mapping[str, Any],
    *,
    output_dtype: torch.dtype,
) -> SparseOutputOperands:
    """Pack explicit ``custom_op`` arguments into ``SparseOutputOperands``."""
    values: dict[str, Any] = {name: namespace[name] for name in _SPARSE_OUTPUT_FIELDS}
    return SparseOutputOperands(output_dtype=output_dtype, **values)


@torch.library.custom_op(
    "piper_kernels::convrot_int8_piper_projected_query_attention_output",
    mutates_args=(),
    tags=(torch.Tag.cudagraph_unsafe,),
)
def projected_query_attention_output_op(  # noqa: PLR0913, PLR0917
    query_input: torch.Tensor,
    query_input_scale: torch.Tensor,
    query_weight_qdata: torch.Tensor,
    query_weight_scale: torch.Tensor,
    query_norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    query_norm_epsilon: float | None,
    softmax_scale: float,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    key_summary: torch.Tensor | None,
    key_aux: torch.Tensor | None,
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
    is_dense: bool = False,
    is_causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
) -> torch.Tensor:
    """Bounded-workspace sparse Piper attention followed by ConvRot INT8 output projection."""
    operands = _pack_output_operands(locals(), output_dtype=output_dtype)
    return dispatch.run_projected_query_attention_output(operands)


@projected_query_attention_output_op.register_fake
def _projected_query_attention_output_op_fake(  # noqa: PLR0913, PLR0917
    query_input: torch.Tensor,
    query_input_scale: torch.Tensor,
    query_weight_qdata: torch.Tensor,
    query_weight_scale: torch.Tensor,
    query_norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    query_norm_epsilon: float | None,
    softmax_scale: float,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    key_summary: torch.Tensor | None,
    key_aux: torch.Tensor | None,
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
    is_dense: bool = False,
    is_causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
) -> torch.Tensor:
    operands = _pack_output_operands(locals(), output_dtype=output_dtype)
    validated = validate_sparse_output_operands(operands)
    return key.new_empty(
        (validated.batch, validated.sequence_length, weight_qdata.shape[0]),
        dtype=output_dtype,
    )


@torch.library.custom_op(
    "piper_kernels::convrot_int8_piper_projected_query_attention_residual_add_",
    mutates_args=("base",),
    tags=(torch.Tag.cudagraph_unsafe,),
)
def projected_query_attention_residual_add_op(  # noqa: PLR0913, PLR0917
    base: torch.Tensor,
    gate: torch.Tensor,
    gate_indices: torch.Tensor,
    python_indexing: bool,
    query_input: torch.Tensor,
    query_input_scale: torch.Tensor,
    query_weight_qdata: torch.Tensor,
    query_weight_scale: torch.Tensor,
    query_norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    query_norm_epsilon: float | None,
    softmax_scale: float,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    key_summary: torch.Tensor | None,
    key_aux: torch.Tensor | None,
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
    is_dense: bool = False,
    is_causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
) -> None:
    """Add ``gate[gate_indices] * attention_output`` into ``base`` without a full-size output."""
    operands = _pack_output_operands(locals(), output_dtype=base.dtype)
    dispatch.run_projected_query_attention_residual_add(
        operands,
        (base, gate, gate_indices, python_indexing),
        head_slice_index=head_slice_index,
        num_head_slices=num_head_slices,
    )


@projected_query_attention_residual_add_op.register_fake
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
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    query_norm_epsilon: float | None,
    softmax_scale: float,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    key_summary: torch.Tensor | None,
    key_aux: torch.Tensor | None,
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
    is_dense: bool = False,
    is_causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
) -> None:
    operands = _pack_output_operands(locals(), output_dtype=base.dtype)
    validate_sparse_output_residual_add(
        operands,
        (base, gate, gate_indices, python_indexing),
        head_slice_index=head_slice_index,
        num_head_slices=num_head_slices,
    )


__all__ = [
    "DENSE_RATIO_PROFILE",
    "project_key_op",
    "project_value_op",
    "projected_query_attention_output_op",
    "projected_query_attention_residual_add_op",
]
