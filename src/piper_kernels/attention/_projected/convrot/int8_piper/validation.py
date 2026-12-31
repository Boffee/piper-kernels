"""Validation and storage allocation for fused ConvRot INT8 sparse-Piper projections."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import torch
from torch._library.opaque_object import register_custom_class

from piper_kernels._residual import ResidualAdd
from piper_kernels._residual import validate_residual_add as validate_residual_add_operands
from piper_kernels._validation import validate_positive_finite_float, validate_workspace_bytes
from piper_kernels.attention._piper.contracts import MEAN_ROUTING as _MEAN_ROUTING
from piper_kernels.attention._piper.contracts import (
    TILE_ROWS,
    DenseLaunchInputs,
    padded_sequence_length,
    validate_routing_mode,
    value_storage_shape,
)
from piper_kernels.attention._piper.validation import (
    validate_block_lengths,
    validate_coarse_scale,
    validate_force_blocks,
    validate_output_dtype,
)
from piper_kernels.attention._piper.validation import (
    validate_quantized_attention_output as _validate_output_metadata,
)
from piper_kernels.attention._validation import (
    decode_op_window_bound,
    normalize_window_bounds,
    validate_attention_gate,
    validate_attention_sinks,
)
from piper_kernels.ops._linear._common import validate_bias_dtype
from piper_kernels.weights._convrot.validation import validate_activation_scale

from .._validation import (
    resolve_head_dim,
    validate_output_projection,
    validate_projection_inputs,
    validate_qk_projection_inputs,
)
from .contracts import (
    HEAD_DIM_VALUES,
    KeyOutput,
    QueryOutput,
    SparseRatioProfile,
    ValueOutput,
)


def _fx_value_repr(value: object) -> str:
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, float):
        text = repr(value)
        return f"float({text!r})" if text in ("inf", "-inf", "nan") else text
    return repr(value)


def _dataclass_fx_repr(
    obj: KeyProjectionConfig | AttentionOutputConfig,
) -> tuple[str, dict[str, type]]:
    """Serialize a constant opaque config for FX codegen with a pickleable type map.

    Inductor's ``FxGraphCache`` pickles every value in the returned mapping, so it must
    contain only classes (never module objects such as ``torch``, which FX and Inductor
    wrappers already keep in scope).
    """
    cls = type(obj)
    parts = [f"{field.name}={_fx_value_repr(getattr(obj, field.name))}" for field in fields(obj)]
    return f"{cls.__name__}({', '.join(parts)})", {cls.__name__: cls}


# ``weakref_slot=True`` is required by PyTorch's proxy-tensor tracker during opcheck/compile.
@dataclass(frozen=True, slots=True, weakref_slot=True)
class KeyProjectionConfig:
    """Static non-tensor configuration for ``convrot_int8_piper_project_key``."""

    norm_epsilon: float | None = None
    routing_mode: int = 0
    head_dim: int | None = None
    emit_summaries: bool = True

    def __fx_repr__(self) -> tuple[str, dict[str, type]]:
        return _dataclass_fx_repr(self)


register_custom_class(KeyProjectionConfig, typ="constant")


# ``weakref_slot=True`` is required by PyTorch's proxy-tensor tracker during opcheck/compile.
@dataclass(frozen=True, slots=True, weakref_slot=True)
class AttentionOutputConfig:
    """Static non-tensor configuration for fused ConvRot INT8 projected-query output ops."""

    softmax_scale: float
    group_size: int
    query_norm_epsilon: float | None = None
    routing_mode: int = 0
    coarse_scale: float | None = None
    output_dtype: torch.dtype | None = None
    is_dense: bool = False
    is_causal: bool = False
    window_left: int = -1
    window_right: int = -1
    python_indexing: bool = False
    head_slice_index: int = 0
    num_head_slices: int = 1

    def __fx_repr__(self) -> tuple[str, dict[str, type]]:
        return _dataclass_fx_repr(self)


register_custom_class(AttentionOutputConfig, typ="constant")


@dataclass(frozen=True, slots=True)
class SparseOutputOperands:
    """Shared operands for bounded sparse and dense projected-query attention-output ops."""

    config: AttentionOutputConfig
    output_dtype: torch.dtype
    query_input: torch.Tensor
    query_input_scale: torch.Tensor
    query_weight_qdata: torch.Tensor
    query_weight_scale: torch.Tensor
    key: torch.Tensor
    key_scale: torch.Tensor
    key_center: torch.Tensor
    key_center_scale: torch.Tensor
    value: torch.Tensor
    value_scale_multiplier: torch.Tensor
    value_mean: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    ratio_profile: SparseRatioProfile
    logical_sequence_length: int
    sparse_key_blocks: int = 0
    workspace_bytes: int | None = None
    sparse_query_blocks: int | None = None
    coarse_key_blocks: int | None = None
    query_norm_weight: torch.Tensor | None = None
    query_bias: torch.Tensor | None = None
    cos: torch.Tensor | None = None
    sin: torch.Tensor | None = None
    key_summary: torch.Tensor | None = None
    key_aux: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    output_input_scale: torch.Tensor | None = None
    block_lengths: torch.Tensor | None = None
    force_block_indices: torch.Tensor | None = None
    force_block_counts: torch.Tensor | None = None
    coarse_gate: torch.Tensor | None = None
    gate_input: torch.Tensor | None = None
    gate_input_scale: torch.Tensor | None = None
    gate_weight_qdata: torch.Tensor | None = None
    gate_weight_scale: torch.Tensor | None = None
    gate_bias: torch.Tensor | None = None
    sinks: torch.Tensor | None = None
    attn_gate: torch.Tensor | None = None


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


def _has_optional_operands(
    required: Sequence[object],
    optional: Sequence[object],
    message: str,
) -> bool:
    """Return whether an optional operand group is present, rejecting partial sets."""
    if not any(value is not None for value in (*required, *optional)):
        return False
    if any(value is None for value in required):
        raise ValueError(message)
    return True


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
        template.new_empty(
            (batch, heads, storage_sequence_length),
            dtype=torch.float32,
        ),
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
) -> tuple[int, int, int]:
    """Validate fused ConvRot INT8 Q projection tensors and return ``(batch, seq, heads)``."""
    result = validate_qk_projection_inputs(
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
    batch, sequence_length, heads = validate_qk_projection_inputs(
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
    resolved_head_dim = resolve_head_dim(norm_weight, head_dim)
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
    batch, sequence_length, heads = validate_projection_inputs(
        input_qdata, input_scale, weight_qdata, weight_scale, bias, head_dim=head_dim, name="V"
    )
    if sequence_length < 1 or input_qdata.shape[2] < 1 or heads < 1:
        raise ValueError("V projection input dimensions must be positive")
    validate_optional_block_lengths(
        block_lengths, sequence_length, input_qdata.device, "V projection"
    )
    return batch, sequence_length, heads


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
    required = input_data, weight_qdata, weight_scale
    if not _has_optional_operands(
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
        validate_bias_dtype(bias, "fused ConvRot INT8 gate")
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
    key_batch: int,
    storage_sequence_length: int,
) -> tuple[int, DenseLaunchInputs]:
    """Validate dense-mode K64 output metadata and return ``(query_seq, dense_launch)``."""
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
    validate_output_dtype(operands.output_dtype)
    key_length = operands.logical_sequence_length
    if key_length < 1 or padded_sequence_length(key_length) != storage_sequence_length:
        raise ValueError("dense Piper key storage must match the padded logical key length")
    if (
        operands.query_input.ndim != 3
        or operands.query_input.shape[0] != key_batch
        or operands.query_input.shape[1] < 1
        or operands.query_input.shape[-1] != operands.query_weight_qdata.shape[-1]
        or operands.query_input.device != operands.key.device
        or operands.query_input.layout is not torch.strided
    ):
        raise ValueError(
            "fused ConvRot INT8 Q input must match the global attention batch, device, and width"
        )
    query_sequence_length = operands.query_input.shape[1]
    window_left = decode_op_window_bound("dense Piper", cfg.window_left, "window_left")
    window_right = decode_op_window_bound("dense Piper", cfg.window_right, "window_right")
    eff_left, eff_right, window_mode = normalize_window_bounds(
        cfg.is_causal,
        window_left,
        window_right,
    )
    if cfg.is_causal and query_sequence_length != key_length:
        raise ValueError("causal dense Piper requires equal query and key sequence lengths")
    return query_sequence_length, DenseLaunchInputs(
        window_mode=window_mode,
        window_left=eff_left,
        window_right=eff_right,
    )


def _validate_sparse_routing_and_coarse(
    operands: SparseOutputOperands,
    *,
    batch: int,
    sequence_length: int,
    query_heads: int,
    head_dim: int,
) -> bool:
    """Validate sparse ratio profile, force blocks, and optional coarse gate operands."""
    cfg = operands.config
    if (
        not operands.ratio_profile.is_scalar
        and operands.ratio_profile.num_heads != query_heads * cfg.num_head_slices
    ):
        raise ValueError("sparse Piper ratio profile must cover every head slice's query heads")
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
    key_batch, kv_heads, storage_sequence_length, head_dim = operands.key.shape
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

    dense_launch: DenseLaunchInputs | None = None
    if cfg.is_dense:
        sequence_length, dense_launch = _validate_dense_output_mode(
            operands,
            key_batch,
            storage_sequence_length,
        )
    else:
        validate_routing_mode(cfg.routing_mode)
        if cfg.is_causal or cfg.window_left != -1 or cfg.window_right != -1:
            raise ValueError("sparse Piper output does not support causal or sliding-window masks")
        if operands.key_summary is None or operands.key_aux is None:
            raise ValueError("sparse Piper output requires key routing summaries")
        sequence_length = _validate_output_metadata(
            operands.key,
            operands.logical_sequence_length,
            operands.block_lengths,
            output_dtype=operands.output_dtype,
        )
        if (
            operands.query_input.ndim != 3
            or operands.query_input.shape[:2] != (key_batch, sequence_length)
            or operands.query_input.shape[-1] != operands.query_weight_qdata.shape[-1]
            or operands.query_input.device != operands.key.device
            or operands.query_input.layout is not torch.strided
        ):
            raise ValueError(
                "fused ConvRot INT8 Q input must match the global attention rows and width"
            )

    batch, _, query_heads = validate_query_inputs(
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
    if query_heads < 1 or query_heads % kv_heads != 0:
        raise ValueError(
            "fused ConvRot INT8 Q heads must be divisible by sparse attention key heads"
        )
    if not 0 <= cfg.head_slice_index < cfg.num_head_slices:
        raise ValueError("sparse Piper head slice index must lie in [0, num_head_slices)")
    start_head = cfg.head_slice_index * query_heads
    end_head = start_head + query_heads
    input_features = query_heads * head_dim

    has_projected_gate = (
        False
        if cfg.is_dense
        else _validate_sparse_routing_and_coarse(
            operands,
            batch=batch,
            sequence_length=sequence_length,
            query_heads=query_heads,
            head_dim=head_dim,
        )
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
    "AttentionOutputConfig",
    "KeyProjectionConfig",
    "SparseOutputOperands",
    "ValidatedSparseOutput",
    "allocate_key_storage",
    "allocate_query_storage",
    "allocate_value_storage",
    "validate_key_projection",
    "validate_optional_block_lengths",
    "validate_optional_gate_projection",
    "validate_output_config_types",
    "validate_output_projection",
    "validate_query_inputs",
    "validate_query_range",
    "validate_sparse_output_operands",
    "validate_sparse_output_residual_add",
    "validate_value_projection",
]
