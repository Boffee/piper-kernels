"""Sparse/dense output pipeline validation for fused ConvRot INT8 Piper projections."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._residual import ResidualAdd
from piper_kernels._residual import validate_residual_add as validate_residual_add_operands
from piper_kernels._validation import validate_workspace_bytes
from piper_kernels.attention._piper.contracts import (
    TILE_ROWS,
    DenseLaunchInputs,
    validate_routing_mode,
)
from piper_kernels.attention._piper.validation import (
    quantized_attention_output_sequence_length,
    validate_coarse_key_blocks,
    validate_coarse_scale,
    validate_force_blocks,
    validate_key_summaries,
    validate_output_dtype,
    validate_quantized_kv_storage,
)
from piper_kernels.attention._validation import (
    decode_op_window_bound,
    normalize_window_bounds,
    validate_attention_gate,
    validate_attention_sinks,
)
from piper_kernels.weights._convrot.validation import validate_activation_scale

from ._config import AttentionOutputConfig, SparseOutputOperands
from ._projection_validation import (
    allocate_key_storage,
    allocate_query_storage,
    allocate_value_storage,
    validate_int8_linear_operands,
    validate_output_projection,
    validate_query_inputs,
)
from .contracts import HEAD_DIM_VALUES


@dataclass(frozen=True, slots=True)
class ValidatedSparseOutput:
    """Validated query-head dimensions and head-slice bounds shared by fake and live runs."""

    batch: int
    heads: int
    sequence_length: int
    head_dim: int
    start_head: int
    end_head: int
    total_heads: int
    has_projected_gate: bool
    dense_launch: DenseLaunchInputs | None = None


def _validate_coarse_gate(
    coarse_gate: torch.Tensor,
    *,
    batch: int,
    sequence_length: int,
    heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Validate optional materialized coarse gate storage before launching chunks."""
    if (
        coarse_gate.shape != (batch, sequence_length, heads, head_dim)
        or coarse_gate.dtype is not dtype
        or coarse_gate.device != device
        or coarse_gate.layout is not torch.strided
        or coarse_gate.stride(-1) != 1
    ):
        raise ValueError("sparse Piper coarse gate must match the attention output")


def validate_optional_gate_projection(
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
    if all(value is None for value in (input_data, input_scale, weight_qdata, weight_scale, bias)):
        return False
    if input_data is None or weight_qdata is None or weight_scale is None:
        raise ValueError("projected ConvRot INT8 gate requires input and weight storage")
    if input_scale is None:
        raise ValueError("fused ConvRot INT8 gate input scale must match its prepared rows")
    in_batch, in_seq, gate_out = validate_int8_linear_operands(
        input_data,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        name="fused ConvRot INT8 gate",
        device=device,
    )
    if (in_batch, in_seq) != (batch, sequence_length):
        raise ValueError("fused ConvRot INT8 gate input must be compatible batch/sequence storage")
    if gate_out != output_features:
        raise ValueError("fused ConvRot INT8 gate weight must produce one D64/D128 vector per head")
    if torch.is_grad_enabled() and (
        input_data.requires_grad
        or input_scale.requires_grad
        or weight_scale.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        raise RuntimeError("fused ConvRot INT8 gate projection is inference-only")
    return True


def _validate_dense_output_mode(
    operands: SparseOutputOperands,
    query_sequence_length: int,
    query_heads: int,
) -> DenseLaunchInputs:
    """Validate dense-mode K64 output metadata and storage; return ``dense_launch``."""
    cfg = operands.config
    if operands.sparse_key_blocks != 0:
        raise ValueError("dense Piper output requires sparse_key_blocks == 0")
    if operands.block_lengths is not None or operands.sparse_query_blocks is not None:
        raise ValueError("dense Piper output does not accept sparse block metadata")
    if operands.force_block_indices is not None or operands.force_block_counts is not None:
        raise ValueError("dense Piper output does not accept forced sparse block routes")
    if any(
        value is not None
        for value in (
            operands.coarse_gate,
            cfg.coarse_scale,
            operands.coarse_key_blocks,
            operands.gate_input,
            operands.gate_input_scale,
            operands.gate_weight_qdata,
            operands.gate_weight_scale,
            operands.gate_bias,
        )
    ):
        raise ValueError("dense Piper output does not accept coarse residual operands")
    validate_quantized_kv_storage(
        operands.key,
        operands.key_scale,
        operands.key_center,
        operands.key_center_scale,
        operands.value,
        operands.value_scale_multiplier,
        operands.value_mean,
        sparse_key_blocks=0,
        logical_sequence_length=operands.logical_sequence_length,
        is_dense_mode=True,
        num_query_heads=query_heads,
    )
    window_left = decode_op_window_bound("dense Piper", cfg.window_left, "window_left")
    window_right = decode_op_window_bound("dense Piper", cfg.window_right, "window_right")
    eff_left, eff_right, window_mode = normalize_window_bounds(
        cfg.is_causal,
        window_left,
        window_right,
    )
    if cfg.is_causal and query_sequence_length != operands.logical_sequence_length:
        raise ValueError("causal dense Piper requires equal query and key sequence lengths")
    return DenseLaunchInputs(
        window_mode=window_mode,
        window_left=eff_left,
        window_right=eff_right,
    )


def _validate_sparse_output_mode(
    operands: SparseOutputOperands,
    *,
    batch: int,
    sequence_length: int,
    query_heads: int,
    head_dim: int,
) -> bool:
    """Validate sparse-mode output boundary, storage, summaries, and coarse gate operands."""
    cfg = operands.config
    validate_routing_mode(cfg.routing_mode)
    if cfg.is_causal or cfg.window_left != -1 or cfg.window_right != -1:
        raise ValueError("sparse Piper output does not support causal or sliding-window masks")
    if operands.key_summary is None or operands.key_aux is None:
        raise ValueError("sparse Piper output requires key routing summaries")
    expected_seq = quantized_attention_output_sequence_length(
        operands.key,
        operands.logical_sequence_length,
        operands.block_lengths,
    )
    if sequence_length != expected_seq:
        raise ValueError("fused ConvRot INT8 Q input must match the global attention rows")
    if (
        not operands.ratio_profile.is_scalar
        and operands.ratio_profile.num_heads != query_heads * cfg.num_head_slices
    ):
        raise ValueError("sparse Piper ratio profile must cover every head slice's query heads")
    validate_quantized_kv_storage(
        operands.key,
        operands.key_scale,
        operands.key_center,
        operands.key_center_scale,
        operands.value,
        operands.value_scale_multiplier,
        operands.value_mean,
        sparse_key_blocks=operands.sparse_key_blocks,
        logical_sequence_length=operands.logical_sequence_length,
        block_lengths=operands.block_lengths,
        sparse_query_blocks=operands.sparse_query_blocks,
        is_dense_mode=False,
        per_query_routes=operands.ratio_profile.is_zero,
        num_query_heads=query_heads,
    )
    validate_force_blocks(
        operands.force_block_indices,
        operands.force_block_counts,
        query_blocks=(sequence_length + TILE_ROWS - 1) // TILE_ROWS,
        device=operands.key.device,
        batch=batch,
        heads=query_heads,
        allow_per_query_routes=operands.ratio_profile.is_zero,
        required=operands.ratio_profile.is_zero,
    )
    has_projected_gate = validate_optional_gate_projection(
        operands.gate_input,
        operands.gate_input_scale,
        operands.gate_weight_qdata,
        operands.gate_weight_scale,
        operands.gate_bias,
        batch=batch,
        sequence_length=sequence_length,
        output_features=query_heads * head_dim,
        device=operands.key.device,
    )
    if operands.coarse_gate is not None and has_projected_gate:
        raise ValueError("coarse gate cannot be both materialized and projected")
    has_coarse = operands.coarse_gate is not None or has_projected_gate
    if (cfg.coarse_scale is not None) != has_coarse or (
        operands.coarse_key_blocks is not None
    ) != has_coarse:
        raise ValueError("coarse output requires a coarse gate, scale, and key block scope")
    if cfg.coarse_scale is not None:
        validate_coarse_scale(cfg.coarse_scale)
    if operands.coarse_key_blocks is not None:
        validate_coarse_key_blocks(
            operands.sparse_key_blocks,
            operands.coarse_key_blocks,
            available_coarse_key_blocks=operands.value_mean.shape[2],
        )
    validate_key_summaries(
        operands.key_summary,
        operands.key_aux,
        cfg.routing_mode,
        batch=batch,
        kv_heads=operands.key.shape[1],
        head_dim=head_dim,
        min_key_blocks=(
            operands.sparse_key_blocks
            if operands.coarse_key_blocks is None
            else operands.coarse_key_blocks
        ),
        device=operands.key.device,
    )
    if operands.coarse_gate is not None:
        _validate_coarse_gate(
            operands.coarse_gate,
            batch=batch,
            sequence_length=sequence_length,
            heads=query_heads,
            head_dim=head_dim,
            dtype=operands.output_dtype,
            device=operands.key.device,
        )
    return has_projected_gate


def validate_output_config_types(cfg: AttentionOutputConfig) -> None:
    """Validate scalar config field types that bypass C++ custom_op schema checks."""
    if not isinstance(cfg.is_dense, bool):
        raise TypeError("fused Piper is_dense must be boolean")
    if not isinstance(cfg.is_causal, bool):
        raise TypeError("fused Piper is_causal must be boolean")
    if not isinstance(cfg.python_indexing, bool):
        raise TypeError("fused Piper python_indexing must be boolean")
    if (
        isinstance(cfg.head_slice_index, bool)
        or not isinstance(cfg.head_slice_index, int)
        or isinstance(cfg.num_head_slices, bool)
        or not isinstance(cfg.num_head_slices, int)
    ):
        raise TypeError("sparse Piper head_slice_index and num_head_slices must be integers")
    if (
        isinstance(cfg.window_left, bool)
        or not isinstance(cfg.window_left, int)
        or isinstance(cfg.window_right, bool)
        or not isinstance(cfg.window_right, int)
    ):
        raise TypeError("fused Piper window bounds must be integers")


def validate_sparse_output_operands(
    operands: SparseOutputOperands,
) -> ValidatedSparseOutput:
    """Validate producer, sparse/dense boundary, gate, and output metadata without tensor work."""
    cfg = operands.config
    validate_output_config_types(cfg)
    if operands.key.ndim != 4:
        raise ValueError("fused sparse Piper output requires four-dimensional quantized storage")
    key_batch, kv_heads, _, head_dim = operands.key.shape
    min_batch = 0 if cfg.is_dense else 1
    if key_batch < min_batch or kv_heads < 1 or head_dim not in HEAD_DIM_VALUES:
        raise ValueError(
            "fused sparse Piper output requires nonempty batches, KV heads, and D64/D128 heads"
        )
    if isinstance(operands.logical_sequence_length, bool) or not isinstance(
        operands.logical_sequence_length, (int, torch.SymInt)
    ):
        raise TypeError("fused sparse Piper logical sequence length must be an integer")
    validate_workspace_bytes(operands.workspace_bytes, operator="fused sparse Piper")
    validate_output_dtype(operands.output_dtype)

    batch, sequence_length, query_heads, _ = validate_query_inputs(
        operands.query_input,
        operands.query_input_scale,
        operands.query_weight_qdata,
        operands.query_weight_scale,
        operands.query_norm_weight,
        operands.cos,
        operands.sin,
        norm_epsilon=cfg.query_norm_epsilon,
        softmax_scale=cfg.softmax_scale,
        head_dim=head_dim,
        bias=operands.query_bias,
    )
    if batch != key_batch or operands.query_input.device != operands.key.device:
        raise ValueError(
            "fused ConvRot INT8 Q input must match the global attention batch and device"
        )
    if query_heads < 1 or query_heads % kv_heads != 0:
        raise ValueError(
            "fused ConvRot INT8 Q heads must be divisible by sparse attention key heads"
        )
    if not 0 <= cfg.head_slice_index < cfg.num_head_slices:
        raise ValueError("sparse Piper head slice index must lie in [0, num_head_slices)")
    start_head = cfg.head_slice_index * query_heads
    end_head = start_head + query_heads
    input_features = query_heads * head_dim

    dense_launch: DenseLaunchInputs | None = None
    has_projected_gate = False
    if cfg.is_dense:
        dense_launch = _validate_dense_output_mode(operands, sequence_length, query_heads)
    else:
        has_projected_gate = _validate_sparse_output_mode(
            operands,
            batch=batch,
            sequence_length=sequence_length,
            query_heads=query_heads,
            head_dim=head_dim,
        )

    validate_attention_sinks(
        "sparse Piper",
        operands.sinks,
        heads=query_heads,
        device=operands.key.device,
    )
    validate_attention_gate(
        "sparse Piper output",
        operands.attn_gate,
        batch=batch,
        sequence=sequence_length,
        heads=query_heads,
        head_dim=head_dim,
        device=operands.key.device,
    )
    validate_activation_scale(operands.output_input_scale, operands.key.device)
    validate_output_projection(
        operands.weight_qdata,
        operands.weight_scale,
        operands.bias,
        cfg.group_size,
        input_features=input_features,
        device=operands.key.device,
        output_dtype=operands.output_dtype,
        name="fused sparse Piper output",
    )
    return ValidatedSparseOutput(
        batch=batch,
        heads=query_heads,
        sequence_length=sequence_length,
        head_dim=head_dim,
        start_head=start_head,
        end_head=end_head,
        total_heads=query_heads * cfg.num_head_slices,
        has_projected_gate=has_projected_gate,
        dense_launch=dense_launch,
    )


def validate_sparse_output_residual_add(
    operands: SparseOutputOperands,
    base: torch.Tensor,
    gate: torch.Tensor,
    gate_indices: torch.Tensor,
) -> tuple[ValidatedSparseOutput, ResidualAdd]:
    """Validate sparse output and residual-add metadata without tensor work."""
    validated = validate_sparse_output_operands(operands)
    if base.ndim != 3 or base.shape[:2] != (validated.batch, validated.sequence_length):
        raise ValueError("sparse Piper residual base must have one row per output row")
    if base.device != operands.key.device:
        raise ValueError("sparse Piper residual base must share the attention storage device")
    residual_add = ResidualAdd(
        base=base,
        gate=gate,
        gate_indices=gate_indices,
        python_indexing=operands.config.python_indexing,
    )
    validate_residual_add_operands(base, residual_add, operands.weight_qdata.shape[0])
    return validated, residual_add


__all__ = [
    "ValidatedSparseOutput",
    "allocate_key_storage",
    "allocate_query_storage",
    "allocate_value_storage",
    "validate_optional_gate_projection",
    "validate_output_config_types",
    "validate_output_projection",
    "validate_sparse_output_operands",
    "validate_sparse_output_residual_add",
]
