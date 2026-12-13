"""PyTorch ``custom_op`` registrations and fake implementations for dense ConvRot Piper."""

import torch

from . import dispatch, validation
from .contracts import DenseOutputOperands


@torch.library.custom_op("piper_kernels::convrot_int8_piper_project_key", mutates_args=())
def project_key_op(  # noqa: PLR0913 - public custom_op schema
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
    head_dim: int | None = None,
    qk_quantization: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Produce K1024-centered INT8 K, scales, and rotated chunk centers.

    ``qk_quantization`` selects K64 scales (``per_warp``) or per-thread groups
    stored per key (``per_thread``). Pass the granularity the target's quantized attention
    reads, ``_piper.dispatch.select_qk_quantization(target)``; there is no default,
    because the wrong one produces scales that attention rejects.
    """
    shape = validation.validate_key_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon,
        bias,
        head_dim,
    )
    if shape[0] == 0:
        return validation.allocate_key_outputs(input_qdata, shape, qk_quantization)
    return dispatch.run_project_key(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon,
        bias,
        shape=shape,
        qk_quantization=qk_quantization,
    )


@project_key_op.register_fake
def _project_key_op_fake(  # noqa: PLR0913 - matches custom_op schema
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
    head_dim: int | None = None,
    qk_quantization: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = validation.validate_key_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon,
        bias,
        head_dim,
    )
    return validation.allocate_key_outputs(input_qdata, shape, qk_quantization)


@torch.library.custom_op("piper_kernels::convrot_int8_piper_project_value", mutates_args=())
def project_value_op(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    head_dim: int,
    is_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return native V1024-centered V codes, multipliers, and chunk means.

    Storage is K64 padded. On RDNA4, codes use the packed WMMA tile order in
    the same allocation shape. Both causal and non-causal paths center each
    1024-token chunk without global reductions.
    """
    shape = validation.validate_value_inputs(
        input_qdata, input_scale, weight_qdata, weight_scale, bias, head_dim, is_causal
    )
    if shape[0] == 0:
        return validation.allocate_value_outputs(input_qdata, shape)
    return dispatch.run_project_value(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        shape=shape,
        is_causal=is_causal,
    )


@project_value_op.register_fake
def _project_value_op_fake(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    head_dim: int,
    is_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = validation.validate_value_inputs(
        input_qdata, input_scale, weight_qdata, weight_scale, bias, head_dim, is_causal
    )
    return validation.allocate_value_outputs(input_qdata, shape)


@torch.library.custom_op(
    "piper_kernels::convrot_int8_piper_projected_query_attention_output",
    mutates_args=(),
    tags=(torch.Tag.cudagraph_unsafe,),
)
def projected_query_attention_output_op(  # noqa: PLR0913, PLR0917 - public custom_op schema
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
    shape = validation.validate_dense_output_operands(operands)
    if shape[0] == 0:
        return input_qdata.new_empty((0, shape[2], weight_qdata.shape[0]), dtype=output_dtype)
    return dispatch.run_projected_query_attention_output(operands, shape)


@projected_query_attention_output_op.register_fake
def _projected_query_attention_output_op_fake(  # noqa: PLR0913, PLR0917 - matches custom_op schema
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
    batch, _, sequence, _ = validation.validate_dense_output_operands(operands)
    return input_qdata.new_empty((batch, sequence, weight_qdata.shape[0]), dtype=output_dtype)


@torch.library.custom_op(
    "piper_kernels::convrot_int8_piper_projected_query_attention_residual_add_",
    mutates_args=("base",),
    tags=(torch.Tag.cudagraph_unsafe,),
)
def projected_query_attention_residual_add_op(  # noqa: PLR0913, PLR0917 - public custom_op schema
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
    shape, residual_add = validation.validate_dense_output_residual_add(
        operands, (base, gate, gate_indices, python_indexing)
    )
    if shape[0] == 0:
        return
    dispatch.run_projected_query_attention_residual_add(operands, shape, residual_add)


@projected_query_attention_residual_add_op.register_fake
def _projected_query_attention_residual_add_op_fake(  # noqa: PLR0913, PLR0917 - matches schema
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
    validation.validate_dense_output_residual_add(
        operands, (base, gate, gate_indices, python_indexing)
    )


__all__ = [
    "project_key_op",
    "project_value_op",
    "projected_query_attention_output_op",
    "projected_query_attention_residual_add_op",
]
