"""Opaque constant custom-op configs and output operand container for ConvRot INT8 Piper."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch._library.opaque_object import register_custom_class

from piper_kernels.attention._piper._budget import _SparsePiperRatioProfile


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
    ratio_profile: _SparsePiperRatioProfile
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


__all__ = [
    "AttentionOutputConfig",
    "KeyProjectionConfig",
    "SparseOutputOperands",
]
