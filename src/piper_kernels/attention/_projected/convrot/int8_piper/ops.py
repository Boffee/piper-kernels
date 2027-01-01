"""PyTorch custom operators and fake kernels for fused ConvRot INT8 sparse-Piper projections."""

from __future__ import annotations

import torch

from piper_kernels.attention._piper._budget import _SparsePiperRatioProfile

from . import dispatch
from ._config import AttentionOutputConfig, KeyProjectionConfig, SparseOutputOperands
from ._projection_validation import (
    allocate_key_storage,
    allocate_value_storage,
    validate_key_projection,
    validate_value_projection,
)
from .contracts import DENSE_RATIO_PROFILE
from .validation import (
    validate_output_config_types,
    validate_sparse_output_operands,
    validate_sparse_output_residual_add,
)


def _require_key_config(config: object) -> KeyProjectionConfig:
    if not isinstance(config, KeyProjectionConfig):
        raise TypeError(
            f"convrot_int8_piper_project_key config must be KeyProjectionConfig, "
            f"got {type(config).__name__}"
        )
    return config


def _require_output_objects(
    config: object,
    ratio_profile: object,
) -> tuple[AttentionOutputConfig, _SparsePiperRatioProfile]:
    if not isinstance(config, AttentionOutputConfig):
        raise TypeError(
            f"convrot_int8_piper output config must be AttentionOutputConfig, "
            f"got {type(config).__name__}"
        )
    if not isinstance(ratio_profile, _SparsePiperRatioProfile):
        raise TypeError(
            f"convrot_int8_piper ratio_profile must be _SparsePiperRatioProfile, "
            f"got {type(ratio_profile).__name__}"
        )
    return config, ratio_profile


def _resolve_output_only_dtype(config: AttentionOutputConfig) -> torch.dtype:
    validate_output_config_types(config)
    if config.head_slice_index != 0 or config.num_head_slices != 1 or config.python_indexing:
        raise ValueError(
            "projected_query_attention_output requires head_slice_index=0, "
            "num_head_slices=1, and python_indexing=False"
        )
    return torch.bfloat16 if config.output_dtype is None else config.output_dtype


def _resolve_residual_dtype(config: AttentionOutputConfig, base: torch.Tensor) -> torch.dtype:
    if config.output_dtype is not None and config.output_dtype is not base.dtype:
        raise ValueError(
            f"projected_query_attention_residual_add config.output_dtype "
            f"({config.output_dtype}) must be None or match base.dtype ({base.dtype})"
        )
    return base.dtype


@torch.library.custom_op(
    "piper_kernels::convrot_int8_piper_project_key",
    mutates_args=(),
)
def project_key_op(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    config: KeyProjectionConfig,
    norm_weight: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    block_lengths: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project and tile-center ConvRot INT8 keys into sparse-Piper K64 storage."""
    cfg = _require_key_config(config)
    return dispatch.launch_key_projection(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        cfg.norm_epsilon,
        cfg.routing_mode,
        block_lengths,
        head_dim=cfg.head_dim,
        bias=bias,
        emit_summaries=cfg.emit_summaries,
    )


@project_key_op.register_fake
def _project_key_op_fake(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    config: KeyProjectionConfig,
    norm_weight: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    block_lengths: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cfg = _require_key_config(config)
    batch, sequence_length, heads, resolved_head_dim = validate_key_projection(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon=cfg.norm_epsilon,
        routing_mode=cfg.routing_mode,
        block_lengths=block_lengths,
        head_dim=cfg.head_dim,
        bias=bias,
        emit_summaries=cfg.emit_summaries,
    )
    return allocate_key_storage(
        input_qdata,
        batch,
        heads,
        sequence_length,
        resolved_head_dim,
        cfg.routing_mode,
        emit_summaries=cfg.emit_summaries,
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
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    block_lengths: torch.Tensor | None = None,
    head_dim: int = 128,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, sequence_length, heads = validate_value_projection(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        block_lengths,
        head_dim=head_dim,
        bias=bias,
    )
    return allocate_value_storage(
        input_qdata,
        batch,
        heads,
        sequence_length,
        head_dim,
    )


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
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    value: torch.Tensor,
    value_scale_multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    config: AttentionOutputConfig,
    ratio_profile: _SparsePiperRatioProfile,
    logical_sequence_length: int,
    sparse_key_blocks: int = 0,
    workspace_bytes: int | None = None,
    sparse_query_blocks: int | None = None,
    coarse_key_blocks: int | None = None,
    query_norm_weight: torch.Tensor | None = None,
    query_bias: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    key_summary: torch.Tensor | None = None,
    key_aux: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    output_input_scale: torch.Tensor | None = None,
    block_lengths: torch.Tensor | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    gate_input: torch.Tensor | None = None,
    gate_input_scale: torch.Tensor | None = None,
    gate_weight_qdata: torch.Tensor | None = None,
    gate_weight_scale: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bounded-workspace sparse Piper attention followed by ConvRot INT8 output projection."""
    cfg, profile = _require_output_objects(config, ratio_profile)
    output_dtype = _resolve_output_only_dtype(cfg)
    operands = SparseOutputOperands(
        config=cfg,
        output_dtype=output_dtype,
        query_input=query_input,
        query_input_scale=query_input_scale,
        query_weight_qdata=query_weight_qdata,
        query_weight_scale=query_weight_scale,
        key=key,
        key_scale=key_scale,
        key_center=key_center,
        key_center_scale=key_center_scale,
        value=value,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        ratio_profile=profile,
        logical_sequence_length=logical_sequence_length,
        sparse_key_blocks=sparse_key_blocks,
        workspace_bytes=workspace_bytes,
        sparse_query_blocks=sparse_query_blocks,
        coarse_key_blocks=coarse_key_blocks,
        query_norm_weight=query_norm_weight,
        query_bias=query_bias,
        cos=cos,
        sin=sin,
        key_summary=key_summary,
        key_aux=key_aux,
        bias=bias,
        output_input_scale=output_input_scale,
        block_lengths=block_lengths,
        force_block_indices=force_block_indices,
        force_block_counts=force_block_counts,
        coarse_gate=coarse_gate,
        gate_input=gate_input,
        gate_input_scale=gate_input_scale,
        gate_weight_qdata=gate_weight_qdata,
        gate_weight_scale=gate_weight_scale,
        gate_bias=gate_bias,
        sinks=sinks,
        attn_gate=attn_gate,
    )
    return dispatch.run_projected_query_attention_output(operands)


@projected_query_attention_output_op.register_fake
def _projected_query_attention_output_op_fake(  # noqa: PLR0913, PLR0917
    query_input: torch.Tensor,
    query_input_scale: torch.Tensor,
    query_weight_qdata: torch.Tensor,
    query_weight_scale: torch.Tensor,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    value: torch.Tensor,
    value_scale_multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    config: AttentionOutputConfig,
    ratio_profile: _SparsePiperRatioProfile,
    logical_sequence_length: int,
    sparse_key_blocks: int = 0,
    workspace_bytes: int | None = None,
    sparse_query_blocks: int | None = None,
    coarse_key_blocks: int | None = None,
    query_norm_weight: torch.Tensor | None = None,
    query_bias: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    key_summary: torch.Tensor | None = None,
    key_aux: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    output_input_scale: torch.Tensor | None = None,
    block_lengths: torch.Tensor | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    gate_input: torch.Tensor | None = None,
    gate_input_scale: torch.Tensor | None = None,
    gate_weight_qdata: torch.Tensor | None = None,
    gate_weight_scale: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    cfg, profile = _require_output_objects(config, ratio_profile)
    output_dtype = _resolve_output_only_dtype(cfg)
    operands = SparseOutputOperands(
        config=cfg,
        output_dtype=output_dtype,
        query_input=query_input,
        query_input_scale=query_input_scale,
        query_weight_qdata=query_weight_qdata,
        query_weight_scale=query_weight_scale,
        key=key,
        key_scale=key_scale,
        key_center=key_center,
        key_center_scale=key_center_scale,
        value=value,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        ratio_profile=profile,
        logical_sequence_length=logical_sequence_length,
        sparse_key_blocks=sparse_key_blocks,
        workspace_bytes=workspace_bytes,
        sparse_query_blocks=sparse_query_blocks,
        coarse_key_blocks=coarse_key_blocks,
        query_norm_weight=query_norm_weight,
        query_bias=query_bias,
        cos=cos,
        sin=sin,
        key_summary=key_summary,
        key_aux=key_aux,
        bias=bias,
        output_input_scale=output_input_scale,
        block_lengths=block_lengths,
        force_block_indices=force_block_indices,
        force_block_counts=force_block_counts,
        coarse_gate=coarse_gate,
        gate_input=gate_input,
        gate_input_scale=gate_input_scale,
        gate_weight_qdata=gate_weight_qdata,
        gate_weight_scale=gate_weight_scale,
        gate_bias=gate_bias,
        sinks=sinks,
        attn_gate=attn_gate,
    )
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
    query_input: torch.Tensor,
    query_input_scale: torch.Tensor,
    query_weight_qdata: torch.Tensor,
    query_weight_scale: torch.Tensor,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    value: torch.Tensor,
    value_scale_multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    config: AttentionOutputConfig,
    ratio_profile: _SparsePiperRatioProfile,
    logical_sequence_length: int,
    sparse_key_blocks: int = 0,
    workspace_bytes: int | None = None,
    sparse_query_blocks: int | None = None,
    coarse_key_blocks: int | None = None,
    query_norm_weight: torch.Tensor | None = None,
    query_bias: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    key_summary: torch.Tensor | None = None,
    key_aux: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    output_input_scale: torch.Tensor | None = None,
    block_lengths: torch.Tensor | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    gate_input: torch.Tensor | None = None,
    gate_input_scale: torch.Tensor | None = None,
    gate_weight_qdata: torch.Tensor | None = None,
    gate_weight_scale: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
) -> None:
    """Add ``gate[gate_indices] * attention_output`` into ``base`` without a full-size output."""
    cfg, profile = _require_output_objects(config, ratio_profile)
    output_dtype = _resolve_residual_dtype(cfg, base)
    operands = SparseOutputOperands(
        config=cfg,
        output_dtype=output_dtype,
        query_input=query_input,
        query_input_scale=query_input_scale,
        query_weight_qdata=query_weight_qdata,
        query_weight_scale=query_weight_scale,
        key=key,
        key_scale=key_scale,
        key_center=key_center,
        key_center_scale=key_center_scale,
        value=value,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        ratio_profile=profile,
        logical_sequence_length=logical_sequence_length,
        sparse_key_blocks=sparse_key_blocks,
        workspace_bytes=workspace_bytes,
        sparse_query_blocks=sparse_query_blocks,
        coarse_key_blocks=coarse_key_blocks,
        query_norm_weight=query_norm_weight,
        query_bias=query_bias,
        cos=cos,
        sin=sin,
        key_summary=key_summary,
        key_aux=key_aux,
        bias=bias,
        output_input_scale=output_input_scale,
        block_lengths=block_lengths,
        force_block_indices=force_block_indices,
        force_block_counts=force_block_counts,
        coarse_gate=coarse_gate,
        gate_input=gate_input,
        gate_input_scale=gate_input_scale,
        gate_weight_qdata=gate_weight_qdata,
        gate_weight_scale=gate_weight_scale,
        gate_bias=gate_bias,
        sinks=sinks,
        attn_gate=attn_gate,
    )
    dispatch.run_projected_query_attention_residual_add(operands, base, gate, gate_indices)


@projected_query_attention_residual_add_op.register_fake
def _projected_query_attention_residual_add_op_fake(  # noqa: PLR0913, PLR0917
    base: torch.Tensor,
    gate: torch.Tensor,
    gate_indices: torch.Tensor,
    query_input: torch.Tensor,
    query_input_scale: torch.Tensor,
    query_weight_qdata: torch.Tensor,
    query_weight_scale: torch.Tensor,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    value: torch.Tensor,
    value_scale_multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    config: AttentionOutputConfig,
    ratio_profile: _SparsePiperRatioProfile,
    logical_sequence_length: int,
    sparse_key_blocks: int = 0,
    workspace_bytes: int | None = None,
    sparse_query_blocks: int | None = None,
    coarse_key_blocks: int | None = None,
    query_norm_weight: torch.Tensor | None = None,
    query_bias: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    key_summary: torch.Tensor | None = None,
    key_aux: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    output_input_scale: torch.Tensor | None = None,
    block_lengths: torch.Tensor | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    gate_input: torch.Tensor | None = None,
    gate_input_scale: torch.Tensor | None = None,
    gate_weight_qdata: torch.Tensor | None = None,
    gate_weight_scale: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
) -> None:
    cfg, profile = _require_output_objects(config, ratio_profile)
    output_dtype = _resolve_residual_dtype(cfg, base)
    operands = SparseOutputOperands(
        config=cfg,
        output_dtype=output_dtype,
        query_input=query_input,
        query_input_scale=query_input_scale,
        query_weight_qdata=query_weight_qdata,
        query_weight_scale=query_weight_scale,
        key=key,
        key_scale=key_scale,
        key_center=key_center,
        key_center_scale=key_center_scale,
        value=value,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        ratio_profile=profile,
        logical_sequence_length=logical_sequence_length,
        sparse_key_blocks=sparse_key_blocks,
        workspace_bytes=workspace_bytes,
        sparse_query_blocks=sparse_query_blocks,
        coarse_key_blocks=coarse_key_blocks,
        query_norm_weight=query_norm_weight,
        query_bias=query_bias,
        cos=cos,
        sin=sin,
        key_summary=key_summary,
        key_aux=key_aux,
        bias=bias,
        output_input_scale=output_input_scale,
        block_lengths=block_lengths,
        force_block_indices=force_block_indices,
        force_block_counts=force_block_counts,
        coarse_gate=coarse_gate,
        gate_input=gate_input,
        gate_input_scale=gate_input_scale,
        gate_weight_qdata=gate_weight_qdata,
        gate_weight_scale=gate_weight_scale,
        gate_bias=gate_bias,
        sinks=sinks,
        attn_gate=attn_gate,
    )
    validate_sparse_output_residual_add(operands, base, gate, gate_indices)


__all__ = [
    "DENSE_RATIO_PROFILE",
    "AttentionOutputConfig",
    "KeyProjectionConfig",
    "project_key_op",
    "project_value_op",
    "projected_query_attention_output_op",
    "projected_query_attention_residual_add_op",
]
