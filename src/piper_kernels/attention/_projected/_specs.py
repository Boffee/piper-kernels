"""Immutable plan dataclasses and shared tensor/weight predicates for ``projected_attention``."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from typing import TypeGuard, cast

import torch
from torch.fx.experimental.symbolic_shapes import has_static_value

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.validation import Norm
from piper_kernels.attention._piper import SparsePiperConfig
from piper_kernels.ops._linear.validation import is_convrot_int8, is_convrot_trellis
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._storage import require_untransposed

ACTIVATION_DTYPES = (torch.float16, torch.bfloat16)
QUANTIZED_PARAM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def is_static_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and has_static_value(value)


def resolve_neg_conj(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize lazy neg/conj views (unconditionally while compiling so proxies stay clean)."""
    if torch.compiler.is_compiling() or tensor.is_neg() or tensor.is_conj():
        return torch.resolve_neg(torch.resolve_conj(tensor))
    return tensor


def optional_contiguous(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Resolve lazy neg/conj views and return a contiguous tensor (or ``None``)."""
    return None if tensor is None else resolve_neg_conj(tensor).contiguous()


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
    """Validated Q/K/V/O (and optional projected attention gate) weights and biases."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    q_bias: torch.Tensor | None
    k_bias: torch.Tensor | None
    v_bias: torch.Tensor | None
    o_bias: torch.Tensor | None
    attn_gate: torch.Tensor | None = None
    attn_gate_bias: torch.Tensor | None = None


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
    """Validated sequence-global sparse routing and coarse-residual parameters."""

    config: SparsePiperConfig | None
    key_blocks: int | None
    query_blocks: int | None
    block_lengths: torch.Tensor | None
    force_block_indices: torch.Tensor | None
    force_block_counts: torch.Tensor | None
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
class AttentionStream:
    """One modality stream in :func:`joint_projected_attention`.

    Each stream owns its own 3-D input ``[B, S_i, H_i]`` (or
    :class:`~piper_kernels.ops.PreparedActivation`), Q/K/V/O projection weights and
    optional biases, optional pre-attention :class:`~piper_kernels.ops.Norm`, optional
    per-head Q/K :class:`~piper_kernels.ops.Norm`, optional split-half RoPE ``cos``/``sin``,
    optional per-head/elementwise sigmoid ``attn_gate`` (or projected ``attn_gate_weight`` /
    ``attn_gate_bias``), optional sparse coarse residual gate (``coarse_gate`` or
    ``coarse_gate_weight`` / ``coarse_gate_bias``), and optional gated/indexed residual and
    ``out`` destination.

    A stream may have zero sequence tokens (``S_i == 0``) when at least one other stream
    is nonempty; empty streams skip attention compute and return ``out`` (if provided) or
    an empty ``[B, 0, out_features_i]`` tensor.
    """

    input: torch.Tensor | PreparedActivation
    q_weight: torch.Tensor
    k_weight: torch.Tensor
    v_weight: torch.Tensor
    o_weight: torch.Tensor
    _: KW_ONLY
    q_bias: torch.Tensor | None = None
    k_bias: torch.Tensor | None = None
    v_bias: torch.Tensor | None = None
    o_bias: torch.Tensor | None = None
    norm: Norm | None = None
    q_norm: Norm | None = None
    k_norm: Norm | None = None
    cos: torch.Tensor | None = None
    sin: torch.Tensor | None = None
    attn_gate: torch.Tensor | None = None
    attn_gate_weight: torch.Tensor | None = None
    attn_gate_bias: torch.Tensor | None = None
    coarse_gate: torch.Tensor | None = None
    coarse_gate_weight: torch.Tensor | None = None
    coarse_gate_bias: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    residual_gate: torch.Tensor | None = None
    residual_gate_indices: torch.Tensor | None = None
    python_indexing: bool = True
    out: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class StreamPlan:
    """Validated per-stream plan inside :class:`ProjectedAttentionPlan`."""

    source: torch.Tensor | PreparedActivation
    kv_source: torch.Tensor | PreparedActivation
    kv_is_primary: bool
    seq_q: int | torch.SymInt
    seq_kv: int | torch.SymInt
    in_features: int | torch.SymInt
    out_features: int
    weights: WeightsSpec
    transform: TransformSpec
    norm: Norm | None
    attn_gate: torch.Tensor | None
    coarse_gate: torch.Tensor | None
    coarse_gate_weight: torch.Tensor | None
    coarse_gate_bias: torch.Tensor | None
    residual: ResidualSpec
    block_offset: int | torch.SymInt
    is_empty: bool

    @property
    def has_coarse_gate(self) -> bool:
        return self.coarse_gate is not None or self.coarse_gate_weight is not None


@dataclass(frozen=True, slots=True)
class ProjectedAttentionPlan:
    """Unified validated execution plan for single- and multi-stream projected attention."""

    batch: int | torch.SymInt
    total_seq_q: int | torch.SymInt
    total_seq_kv: int | torch.SymInt
    device: torch.device
    dtype: torch.dtype
    q_heads: int
    kv_heads: int
    head_dim: int
    eff_scale: float
    is_causal: bool
    window_left: int | None
    window_right: int | None
    workspace_bytes: int | None
    sparse: SparseSpec
    sinks: torch.Tensor | None
    streams: tuple[StreamPlan, ...]
    is_meta_or_fake: bool = False


def _validate_bias(
    bias: torch.Tensor | None,
    *,
    name: str,
    out_features: int,
    device: torch.device,
    is_quantized: bool,
    operator: str = "projected_attention",
) -> None:
    if bias is None:
        return
    if not isinstance(bias, torch.Tensor):
        raise TypeError(f"{operator} {name}_bias must be a torch.Tensor or None")
    if not is_strided_float(bias, device=device, shape=(out_features,)):
        raise ValueError(
            f"{operator} {name}_bias must be a 1-D strided floating-point tensor "
            f"of length {out_features} on {device}"
        )
    if is_quantized and bias.dtype not in QUANTIZED_PARAM_DTYPES:
        raise ValueError(
            f"{operator} quantized {name}_bias must use float16, bfloat16, "
            f"or float32, got {bias.dtype}"
        )


def validate_weight(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    name: str,
    expected_in: int | torch.SymInt,
    expected_dtype: torch.dtype,
    device: torch.device,
    operator: str = "projected_attention",
) -> int:
    """Validate one projection weight and optional bias, returning ``out_features``."""
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"{operator} {name}_weight must be a torch.Tensor")
    if weight.ndim != 2:
        raise ValueError(f"{operator} {name}_weight must be 2-D, got {tuple(weight.shape)}")
    is_quantized = isinstance(weight, QuantizedWeight)
    if is_quantized:
        if not (is_convrot_int8(weight) or is_convrot_trellis(weight)):
            raise TypeError(
                f"{operator} does not support quantized weight type "
                f"{type(weight).__name__} for {name}_weight"
            )
        require_untransposed(weight, f"{operator} {name}_weight")
    elif weight.layout is not torch.strided or not weight.is_floating_point():
        raise ValueError(f"{operator} {name}_weight must be a strided floating-point tensor")
    if weight.device != device:
        raise ValueError(f"{operator} {name}_weight must share the input device")
    if weight.dtype is not expected_dtype:
        raise ValueError(
            f"{operator} {name}_weight dtype {weight.dtype} must match input dtype {expected_dtype}"
        )
    out_features, in_features = weight.shape
    if in_features != expected_in:
        raise ValueError(
            f"{operator} {name}_weight expects {in_features} input features, got {expected_in}"
        )
    if not isinstance(out_features, int) or out_features < 1:
        raise ValueError(f"{operator} {name}_weight must have positive output features")
    _validate_bias(
        bias,
        name=name,
        out_features=out_features,
        device=device,
        is_quantized=is_quantized,
        operator=operator,
    )
    return out_features


def resolve_coarse_key_blocks(plan: ProjectedAttentionPlan) -> int | None:
    """Resolve the active coarse-residual key-block count, or ``None`` if coarse is disabled."""
    sp = plan.sparse
    if not any(not s.is_empty and s.has_coarse_gate for s in plan.streams):
        return None
    if sp.coarse_key_blocks is not None:
        return sp.coarse_key_blocks
    if sp.block_lengths is not None:
        return sp.block_lengths.numel()
    return cast(int, (plan.total_seq_kv + 63) // 64)


__all__ = [
    "ACTIVATION_DTYPES",
    "QUANTIZED_PARAM_DTYPES",
    "AttentionStream",
    "PrimaryInput",
    "ProjectedAttentionPlan",
    "ResidualSpec",
    "SparseSpec",
    "StreamPlan",
    "TransformSpec",
    "WeightsSpec",
    "is_static_int",
    "is_strided_float",
    "optional_contiguous",
    "resolve_coarse_key_blocks",
    "resolve_neg_conj",
    "validate_weight",
]
