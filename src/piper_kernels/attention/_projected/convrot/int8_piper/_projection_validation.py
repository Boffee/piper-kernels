"""Q/K/V/output projection validation and storage allocation for ConvRot INT8 Piper."""

from __future__ import annotations

import torch

from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.attention._piper.contracts import MEAN_ROUTING as _MEAN_ROUTING
from piper_kernels.attention._piper.contracts import (
    TILE_ROWS,
    padded_sequence_length,
    validate_routing_mode,
    value_storage_shape,
)
from piper_kernels.attention._piper.validation import validate_block_lengths
from piper_kernels.ops._linear._common import validate_bias_dtype
from piper_kernels.weights._convrot.int8.validation import validate_storage

from .contracts import HEAD_DIM_VALUES, KeyOutput, QueryOutput, ValueOutput

_SUPPORTED_NORM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _resolve_head_dim(norm_weight: torch.Tensor | None, head_dim: int | None) -> int:
    """Infer the head width from an affine norm, or require it when ``norm_weight`` is absent."""
    if head_dim is None:
        if norm_weight is None:
            raise ValueError("Q/K projection without norm_weight requires an explicit head_dim")
        head_dim = norm_weight.shape[0] if norm_weight.ndim == 1 else 0
    if (
        isinstance(head_dim, bool)
        or not isinstance(head_dim, (int, torch.SymInt))
        or head_dim not in HEAD_DIM_VALUES
    ):
        raise ValueError("Q/K projection requires head_dim=64 or 128")
    if norm_weight is not None and norm_weight.shape != (head_dim,):
        raise ValueError("Q/K projection RMSNorm weight must match head_dim")
    return head_dim


def validate_int8_linear_operands(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    name: str,
    device: torch.device | None = None,
) -> tuple[int, int, int]:
    """Validate contiguous INT8 ``[B, S, K]`` + FP32 scale + INT8 ``[O, K]`` weight + bias."""
    if input_qdata.ndim != 3 or input_qdata.dtype is not torch.int8:
        raise ValueError(f"{name} input must be [batch,sequence,features] INT8")
    batch, sequence_length, input_features = input_qdata.shape
    if input_scale.shape != (batch, sequence_length) or input_scale.dtype is not torch.float32:
        raise ValueError(f"{name} input scale must be a batch/sequence FP32 matrix")
    if weight_qdata.ndim != 2 or weight_qdata.dtype is not torch.int8:
        raise ValueError(f"{name} weight must be a two-dimensional INT8 tensor")
    output_features = weight_qdata.shape[0]
    if weight_qdata.shape[1] != input_features:
        raise ValueError(f"{name} weight must map the input features to output features")
    if weight_scale.shape != (output_features, 1) or weight_scale.dtype is not torch.float32:
        raise ValueError(f"{name} weight scale must be one FP32 value per output feature")
    if bias is not None:
        validate_bias_dtype(bias, name)
        if bias.shape != (output_features,):
            raise ValueError(f"{name} bias must have one value per output feature")
    expected_device = input_qdata.device if device is None else device
    for operand in (input_qdata, input_scale, weight_qdata, weight_scale, bias):
        if operand is None:
            continue
        if operand.device != expected_device:
            raise ValueError(f"{name} operands must share a device")
        if operand.layout is not torch.strided or not operand.is_contiguous():
            raise ValueError(f"{name} operands must be contiguous strided tensors")
    return batch, sequence_length, output_features


def _validate_qk_transform_inputs(
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    sequence_length: int,
    head_dim: int,
    device: torch.device,
    norm_epsilon: float | None,
    name: str,
) -> None:
    """Validate optional RMSNorm and optional RoPE transform operands for a resolved head_dim."""
    if norm_epsilon is None:
        if norm_weight is not None:
            raise ValueError(f"{name} RMSNorm weight requires norm_epsilon")
    else:
        validate_positive_finite_float(
            norm_epsilon,
            f"{name} RMSNorm epsilon must be finite and positive",
        )
        if norm_weight is not None and norm_weight.dtype not in _SUPPORTED_NORM_DTYPES:
            raise ValueError(f"{name} RMSNorm weight must be an FP16/BF16/FP32 D64/D128 vector")
    if (cos is None) != (sin is None):
        raise ValueError(f"{name} split-half RoPE cos and sin must both be provided or both None")
    if cos is not None:
        assert sin is not None
        if cos.ndim != 2 or sin.shape != cos.shape or cos.shape[0] != sequence_length:
            raise ValueError(f"{name} split-half RoPE cos/sin must match the sequence")
        rotary_dim = cos.shape[1]
        if rotary_dim < 2 or rotary_dim > head_dim or rotary_dim % 2:
            raise ValueError(
                f"{name} split-half RoPE rotary dimension must be even and fit D64/D128"
            )
        if cos.dtype is not torch.float32 or sin.dtype is not cos.dtype:
            raise ValueError(f"{name} split-half RoPE cos/sin must use FP32")
    operands = tuple(operand for operand in (norm_weight, cos, sin) if operand is not None)
    if any(operand.device != device for operand in operands):
        raise ValueError(f"{name} operands must share a device")
    if any(
        operand.layout is not torch.strided or not operand.is_contiguous() for operand in operands
    ):
        raise ValueError(f"{name} operands must be contiguous strided tensors")
    if sequence_length < 1:
        raise ValueError(f"{name} sequence must contain at least one row")


def _validate_projection_inputs(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    head_dim: int,
    name: str,
) -> tuple[int, int, int]:
    """Check common storage; callers own head support, row bounds, and transforms."""
    batch, sequence_length, output_features = validate_int8_linear_operands(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        name=f"{name} projection",
    )
    if output_features % head_dim:
        raise ValueError(f"{name} projection weight must map the input to complete D64/D128 heads")
    return batch, sequence_length, output_features // head_dim


def _validate_qk_projection_inputs(  # noqa: PLR0913
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    norm_epsilon: float | None,
    name: str,
    head_dim: int | None = None,
    bias: torch.Tensor | None = None,
) -> tuple[int, int, int, int]:
    """Validate inputs to a fused ConvRot INT8 Q/K projection kernel; return ``(B, S, H, D)``."""
    resolved_head_dim = _resolve_head_dim(norm_weight, head_dim)
    batch, sequence_length, heads = _validate_projection_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        head_dim=resolved_head_dim,
        name=name,
    )
    _validate_qk_transform_inputs(
        norm_weight,
        cos,
        sin,
        sequence_length=sequence_length,
        head_dim=resolved_head_dim,
        device=input_qdata.device,
        norm_epsilon=norm_epsilon,
        name=f"{name} projection",
    )
    return batch, sequence_length, heads, resolved_head_dim


def validate_optional_block_lengths(
    block_lengths: torch.Tensor | None,
    sequence_length: int,
    device: torch.device,
    context: str,
) -> None:
    """Validate optional trusted valid-prefix metadata for aligned K64 storage."""
    if block_lengths is not None:
        validate_block_lengths(
            block_lengths,
            sequence_length=sequence_length,
            device=device,
            context=context,
            require_contiguous=True,
            check_values=False,
        )


def validate_query_range(chunk_start: int, chunk_rows: int, sequence_length: int) -> None:
    """Validate an aligned ``[chunk_start, chunk_start + chunk_rows)`` query window."""
    if (
        isinstance(chunk_start, bool)
        or not isinstance(chunk_start, int)
        or isinstance(chunk_rows, bool)
        or not isinstance(chunk_rows, int)
        or chunk_start < 0
        or chunk_rows < 1
        or chunk_start % TILE_ROWS
        or chunk_start + chunk_rows > sequence_length
    ):
        raise ValueError("Q projection range must be a nonempty aligned sequence window")


def validate_query_inputs(  # noqa: PLR0913
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    norm_epsilon: float | None,
    softmax_scale: float,
    head_dim: int | None = None,
    bias: torch.Tensor | None = None,
) -> tuple[int, int, int, int]:
    """Validate fused ConvRot INT8 Q projection tensors and return ``(batch, seq, heads, D)``."""
    result = _validate_qk_projection_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon=norm_epsilon,
        name="Q",
        head_dim=head_dim,
        bias=bias,
    )
    validate_positive_finite_float(
        softmax_scale,
        "Q projection softmax scale must be finite and positive",
    )
    return result


def validate_key_projection(  # noqa: PLR0913
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    norm_epsilon: float | None,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    head_dim: int | None = None,
    bias: torch.Tensor | None = None,
    emit_summaries: bool = True,
) -> tuple[int, int, int, int]:
    """Validate K projection operands for live and fake ops; return ``(B, S, H, D)``."""
    if not isinstance(emit_summaries, bool):
        raise TypeError("K projection emit_summaries must be boolean")
    if emit_summaries:
        validate_routing_mode(routing_mode)
    elif block_lengths is not None:
        raise ValueError("dense K projection does not accept block_lengths")
    batch, sequence_length, heads, resolved_head_dim = _validate_qk_projection_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon=norm_epsilon,
        name="K",
        head_dim=head_dim,
        bias=bias,
    )
    if heads < 1 or input_qdata.shape[2] < 1:
        raise ValueError("K projection requires nonempty head and input dimensions")
    if emit_summaries and sequence_length < TILE_ROWS:
        raise ValueError(f"K projection requires at least {TILE_ROWS} sequence rows")
    validate_optional_block_lengths(
        block_lengths, sequence_length, input_qdata.device, "K projection"
    )
    return batch, sequence_length, heads, resolved_head_dim


def validate_value_projection(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    block_lengths: torch.Tensor | None,
    *,
    head_dim: int = 128,
    bias: torch.Tensor | None = None,
) -> tuple[int, int, int]:
    """Validate V projection operands for live and fake ops; return ``(B, S, H)``."""
    if head_dim not in HEAD_DIM_VALUES:
        raise ValueError("V projection requires head_dim=64 or 128")
    batch, sequence_length, heads = _validate_projection_inputs(
        input_qdata, input_scale, weight_qdata, weight_scale, bias, head_dim=head_dim, name="V"
    )
    if sequence_length < 1 or input_qdata.shape[2] < 1 or heads < 1:
        raise ValueError("V projection input dimensions must be positive")
    validate_optional_block_lengths(
        block_lengths, sequence_length, input_qdata.device, "V projection"
    )
    return batch, sequence_length, heads


def validate_output_projection(
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    *,
    input_features: int,
    device: torch.device,
    output_dtype: torch.dtype,
    name: str,
) -> int:
    """Check shared projection metadata and return its output width without tensor work."""
    validate_storage(weight_qdata, weight_scale, group_size, output_dtype)
    output_features = weight_qdata.shape[0]
    if weight_qdata.shape[1] != input_features or output_features < 1:
        raise ValueError(f"{name} projection weight must consume all attention heads")
    if weight_qdata.device != device:
        raise ValueError(f"{name} projection operands must share a device")
    if bias is not None:
        validate_bias_dtype(bias, name)
        if (
            bias.shape != (output_features,)
            or bias.device != device
            or bias.layout is not torch.strided
            or not bias.is_contiguous()
        ):
            raise ValueError(f"{name} bias must be contiguous with one value per output feature")
    if torch.is_grad_enabled() and (
        weight_scale.requires_grad or (bias is not None and bias.requires_grad)
    ):
        raise RuntimeError(f"{name} projection is inference-only and does not support autograd")
    return output_features


def allocate_query_storage(
    template: torch.Tensor,
    batch: int,
    heads: int,
    rows: int,
    head_dim: int,
    *,
    emit_summaries: bool = True,
) -> QueryOutput:
    """Allocate tile-padded Q storage, per-token Q scales, and optional summary buffers."""
    storage_sequence_length = padded_sequence_length(rows)
    summary_shape = (
        (batch, heads, storage_sequence_length // TILE_ROWS, head_dim) if emit_summaries else (0,)
    )
    return (
        template.new_empty((batch, heads, storage_sequence_length, head_dim), dtype=torch.int8),
        template.new_empty((batch, heads, storage_sequence_length), dtype=torch.float32),
        template.new_empty(summary_shape, dtype=torch.float32),
    )


def allocate_key_storage(
    template: torch.Tensor,
    batch: int,
    heads: int,
    rows: int,
    head_dim: int,
    routing_mode: int,
    *,
    emit_summaries: bool = True,
) -> KeyOutput:
    """Allocate tile-padded sparse-Piper key storage, per-token scales, and tile metadata."""
    storage_sequence_length = padded_sequence_length(rows)
    storage_tiles = storage_sequence_length // TILE_ROWS
    summary_shape = (batch, heads, storage_tiles, head_dim) if emit_summaries else (0,)
    aux_shape = (
        (batch, heads, 0 if routing_mode == _MEAN_ROUTING else storage_tiles, head_dim)
        if emit_summaries
        else (0,)
    )
    return (
        template.new_empty((batch, heads, storage_sequence_length, head_dim), dtype=torch.int8),
        template.new_empty((batch, heads, storage_sequence_length), dtype=torch.float32),
        template.new_empty((batch, heads, storage_tiles, 2, head_dim), dtype=torch.int8),
        template.new_empty((batch, heads, storage_tiles, 2), dtype=torch.float32),
        template.new_empty(summary_shape, dtype=torch.float32),
        template.new_empty(aux_shape, dtype=torch.float32),
    )


def allocate_value_storage(
    template: torch.Tensor,
    batch: int,
    heads: int,
    rows: int,
    head_dim: int,
) -> ValueOutput:
    """Allocate 5-D tile-packed sparse-Piper value storage, per-token multipliers, and means."""
    storage_sequence_length = padded_sequence_length(rows)
    storage_tiles = storage_sequence_length // TILE_ROWS
    return (
        template.new_empty(
            value_storage_shape(batch, heads, storage_sequence_length, head_dim),
            dtype=torch.int8,
        ),
        template.new_empty((batch, heads, storage_sequence_length), dtype=torch.float32),
        template.new_empty((batch, heads, storage_tiles, head_dim), dtype=torch.bfloat16),
    )


__all__ = [
    "allocate_key_storage",
    "allocate_query_storage",
    "allocate_value_storage",
    "validate_int8_linear_operands",
    "validate_key_projection",
    "validate_optional_block_lengths",
    "validate_output_projection",
    "validate_query_inputs",
    "validate_query_range",
    "validate_value_projection",
]
