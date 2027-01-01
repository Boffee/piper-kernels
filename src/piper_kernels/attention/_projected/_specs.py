"""Immutable plan dataclasses and shared tensor/weight predicates for ``projected_attention``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeGuard

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.validation import Norm
from piper_kernels.attention._piper import SparsePiperConfig
from piper_kernels.ops._linear.validation import is_convrot_int8, is_convrot_trellis
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._storage import require_untransposed

type ProjectedAttentionBackend = Literal["piper", "sdpa"]

ACTIVATION_DTYPES = (torch.float16, torch.bfloat16)


def is_positive_int(value: object) -> TypeGuard[int]:
    return type(value) is int and value > 0


def is_strided_float(
    tensor: object,
    *,
    device: torch.device,
    shape: tuple[int | torch.SymInt, ...] | None = None,
    dtype: torch.dtype | None = None,
) -> TypeGuard[torch.Tensor]:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.layout is torch.strided
        and tensor.is_floating_point()
        and tensor.device == device
        and (dtype is None or tensor.dtype is dtype)
        and (shape is None or tuple(tensor.shape) == shape)
    )


@dataclass(frozen=True, slots=True)
class WeightsSpec:
    """Validated Q/K/V/O projection weights and optional biases."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    q_bias: torch.Tensor | None
    k_bias: torch.Tensor | None
    v_bias: torch.Tensor | None
    o_bias: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class TransformSpec:
    """Validated per-head Q/K normalization and split-half RoPE parameters."""

    q_norm: Norm | None
    k_norm: Norm | None
    cos: torch.Tensor | None
    sin: torch.Tensor | None
    k_cos: torch.Tensor | None
    k_sin: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class SparseSpec:
    """Validated sparse routing and optional coarse-residual parameters."""

    config: SparsePiperConfig | None
    key_blocks: int | None
    query_blocks: int | None
    block_lengths: torch.Tensor | None
    force_block_indices: torch.Tensor | None
    force_block_counts: torch.Tensor | None
    coarse_gate: torch.Tensor | None
    coarse_gate_weight: torch.Tensor | None
    coarse_gate_bias: torch.Tensor | None
    coarse_scale: float | None
    coarse_key_blocks: int | None


@dataclass(frozen=True, slots=True)
class ResidualSpec:
    """Validated optional gated/indexed residual and caller output destination."""

    residual: torch.Tensor | None
    gate: torch.Tensor | None
    gate_indices: torch.Tensor | None
    python_indexing: bool
    out: torch.Tensor | None
    out_aliases_operand: bool


@dataclass(frozen=True, slots=True)
class PrimaryInput:
    """Parsed primary input metadata shared across validation stages."""

    prepared: PreparedActivation | None
    ref_tensor: torch.Tensor
    batch: int | torch.SymInt
    seq_q: int | torch.SymInt
    in_features: int | torch.SymInt
    device: torch.device
    dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class ProjectedAttentionPlan:
    """Complete validated execution plan shared by dispatch and reference paths."""

    batch: int | torch.SymInt
    seq_q: int | torch.SymInt
    seq_kv: int | torch.SymInt
    in_features: int | torch.SymInt
    device: torch.device
    dtype: torch.dtype
    q_heads: int
    kv_heads: int
    head_dim: int
    out_features: int
    eff_scale: float
    attention: ProjectedAttentionBackend
    is_causal: bool
    window_left: int | None
    window_right: int | None
    workspace_bytes: int | None
    head_slices: int
    has_quantized_weight: bool
    kv_source: torch.Tensor | PreparedActivation
    kv_is_primary: bool
    weights: WeightsSpec
    transform: TransformSpec
    sparse: SparseSpec
    residual: ResidualSpec
    sinks: torch.Tensor | None = None
    attn_gate: torch.Tensor | None = None


def validate_weight(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    name: str,
    expected_in: int | torch.SymInt,
    expected_dtype: torch.dtype,
    device: torch.device,
) -> tuple[int, bool]:
    """Validate one projection weight and optional bias, returning ``(out_features, is_quant)``."""
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"projected_attention {name}_weight must be a torch.Tensor")
    if weight.ndim != 2:
        raise ValueError(
            f"projected_attention {name}_weight must be 2-D, got {tuple(weight.shape)}"
        )
    is_quantized = isinstance(weight, QuantizedWeight)
    if is_quantized:
        if not (is_convrot_int8(weight) or is_convrot_trellis(weight)):
            raise TypeError(
                f"projected_attention does not support quantized weight type "
                f"{type(weight).__name__} for {name}_weight"
            )
        require_untransposed(weight, f"projected_attention {name}_weight")
    elif weight.layout is not torch.strided or not weight.is_floating_point():
        raise ValueError(
            f"projected_attention {name}_weight must be a strided floating-point tensor"
        )
    if weight.device != device:
        raise ValueError(f"projected_attention {name}_weight must share the input device")
    if weight.dtype is not expected_dtype:
        raise ValueError(
            f"projected_attention {name}_weight dtype {weight.dtype} must match input dtype "
            f"{expected_dtype}"
        )
    out_features, in_features = weight.shape
    if in_features != expected_in:
        raise ValueError(
            f"projected_attention {name}_weight expects {in_features} input features, "
            f"got {expected_in}"
        )
    if not isinstance(out_features, int) or out_features < 1:
        raise ValueError(f"projected_attention {name}_weight must have positive output features")
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError(f"projected_attention {name}_bias must be a torch.Tensor or None")
        if not is_strided_float(bias, device=device, shape=(out_features,)):
            raise ValueError(
                f"projected_attention {name}_bias must be a 1-D strided floating-point tensor "
                f"of length {out_features} on {device}"
            )
    return out_features, is_quantized


__all__ = [
    "ACTIVATION_DTYPES",
    "PrimaryInput",
    "ProjectedAttentionBackend",
    "ProjectedAttentionPlan",
    "ResidualSpec",
    "SparseSpec",
    "TransformSpec",
    "WeightsSpec",
    "is_positive_int",
    "is_strided_float",
    "validate_weight",
]
