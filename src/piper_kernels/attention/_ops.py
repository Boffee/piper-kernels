"""Direct format-polymorphic projected attention for stateless DiT and encoder blocks.

Unifies dense and sparse attention projections (Q/K/V/O, optional per-head Q/K RMSNorm
and split-half RoPE, optional coarse sparse residual, optional gated/indexed in-place
residual updates, bounded query-window chunking, and head slicing) behind one direct
operator without FX graph pattern matching.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, TypeGuard, cast

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torch.nn import functional

from piper_kernels._residual import apply_optional_residual
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.attention._piper import _backend as _piper_backend
from piper_kernels.attention._piper.dispatch import piper_attention
from piper_kernels.attention._sparse_piper._contracts import (
    slice_force_blocks_for_heads,
    validate_block_lengths,
    validate_force_blocks,
    validate_sparse_query_blocks,
)
from piper_kernels.attention._sparse_piper.coarse import sparse_piper_coarse_residual
from piper_kernels.attention._sparse_piper.dispatch import SparsePiperAttention
from piper_kernels.attention._validation import (
    SINK_DTYPES,
    apply_attention_gate,
    fold_attention_sink,
    validate_attention_gate,
    validate_attention_sinks,
)
from piper_kernels.ops._linear._ops import (
    PreparedActivation,
    _validate_prepared_compatibility,
    linear,
    linear_projections,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.trellis.tensor import ConvRotTrellisTensor
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._views import require_untransposed

from . import _convrot_int8

type ProjectedAttentionBackend = Literal["piper", "sdpa"]

_ACTIVATION_DTYPES = (torch.float16, torch.bfloat16)
_SDPA_SINK_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_ATTENTION_BACKENDS = ("piper", "sdpa")


def _is_convrot_int8(weight: object) -> TypeGuard[ConvRotInt8Tensor]:
    return isinstance(weight, ConvRotInt8Tensor)


def _is_convrot_trellis(weight: object) -> TypeGuard[ConvRotTrellisTensor]:
    return isinstance(weight, ConvRotTrellisTensor)


def _is_sparse_piper(value: object) -> TypeGuard[SparsePiperAttention]:
    return isinstance(value, SparsePiperAttention)


def _leaf_tensors(tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if isinstance(tensor, QuantizedWeight):
        return tensor._storage_tensors()
    return (tensor,)


def _dense_tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a is b:
        return True
    if a.device != b.device:
        return False
    if (
        torch.compiler.is_compiling()
        or isinstance(a, FakeTensor)
        or isinstance(b, FakeTensor)
        or a.device.type == "meta"
    ):
        base_a = a._base if a._base is not None else a
        base_b = b._base if b._base is not None else b
        return base_a is base_b
    if a.numel() == 0 or b.numel() == 0:
        return False
    pa = a.untyped_storage().data_ptr()
    pb = b.untyped_storage().data_ptr()
    if pa == 0 or pb == 0 or pa != pb:
        return False
    ea = a.element_size()
    eb = b.element_size()
    a_start = a.storage_offset() * ea
    b_start = b.storage_offset() * eb
    a_span = (
        sum((size - 1) * stride for size, stride in zip(a.shape, a.stride(), strict=True)) * ea + ea
    )
    b_span = (
        sum((size - 1) * stride for size, stride in zip(b.shape, b.stride(), strict=True)) * eb + eb
    )
    return bool(a_start < b_start + b_span and b_start < a_start + a_span)


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively check whether two strided tensors may share overlapping storage."""
    return any(
        _dense_tensors_may_overlap(la, lb) for la in _leaf_tensors(a) for lb in _leaf_tensors(b)
    )


def _is_positive_int(value: object) -> TypeGuard[int]:
    return type(value) is int and value > 0


def _is_nonnegative_int(value: object) -> TypeGuard[int]:
    return type(value) is int and value >= 0


@dataclass(frozen=True, slots=True)
class _WeightsSpec:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    q_bias: torch.Tensor | None
    k_bias: torch.Tensor | None
    v_bias: torch.Tensor | None
    o_bias: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class _TransformSpec:
    q_norm_weight: torch.Tensor | None
    k_norm_weight: torch.Tensor | None
    q_use_norm: bool
    k_use_norm: bool
    norm_eps: float
    cos: torch.Tensor | None
    sin: torch.Tensor | None
    k_cos: torch.Tensor | None
    k_sin: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class _SparseSpec:
    module: SparsePiperAttention | None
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
class _ResidualSpec:
    residual: torch.Tensor | None
    gate: torch.Tensor | None
    gate_indices: torch.Tensor | None
    python_indexing: bool
    out: torch.Tensor | None
    out_aliases_operand: bool


@dataclass(frozen=True, slots=True)
class _TransformInputs:
    q_norm_weight: torch.Tensor | None
    k_norm_weight: torch.Tensor | None
    qk_norm: bool
    norm_eps: float
    cos: torch.Tensor | None
    sin: torch.Tensor | None
    kv_cos: torch.Tensor | None
    kv_sin: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class _ModeInputs:
    attention: ProjectedAttentionBackend
    is_causal: bool
    window_left: int | None
    window_right: int | None


@dataclass(frozen=True, slots=True)
class _AttentionPlan:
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
    chunk_rows: int | None
    head_slices: int
    has_quantized_weight: bool
    kv_source: torch.Tensor | PreparedActivation
    kv_is_primary: bool
    weights: _WeightsSpec
    transform: _TransformSpec
    sparse: _SparseSpec
    residual: _ResidualSpec
    sinks: torch.Tensor | None = None
    attn_gate: torch.Tensor | None = None


def _validate_weight(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    name: str,
    expected_in: int | torch.SymInt,
    expected_dtype: torch.dtype,
    device: torch.device,
) -> tuple[int, bool]:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"projected_attention {name}_weight must be a torch.Tensor")
    if weight.ndim != 2:
        raise ValueError(
            f"projected_attention {name}_weight must be 2-D, got {tuple(weight.shape)}"
        )
    is_quantized = isinstance(weight, QuantizedWeight)
    if is_quantized:
        if not (_is_convrot_int8(weight) or _is_convrot_trellis(weight)):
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
        if (
            bias.ndim != 1
            or bias.shape[0] != out_features
            or bias.layout is not torch.strided
            or not bias.is_floating_point()
            or bias.device != device
        ):
            raise ValueError(
                f"projected_attention {name}_bias must be a 1-D strided floating-point tensor "
                f"of length {out_features} on {device}"
            )
    return out_features, is_quantized


def _validate_rope_pair(
    name: str,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    expected_seq: int | torch.SymInt,
    head_dim: int,
    device: torch.device,
) -> None:
    if cos is None:
        return
    assert sin is not None
    if not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor):
        raise TypeError(f"projected_attention {name} RoPE cos/sin must be torch.Tensor")
    if (
        cos.ndim != 2
        or sin.shape != cos.shape
        or cos.shape[0] != expected_seq
        or cos.device != device
        or sin.device != device
        or cos.layout is not torch.strided
        or sin.layout is not torch.strided
        or not cos.is_floating_point()
        or not sin.is_floating_point()
        or cos.dtype is not sin.dtype
    ):
        raise ValueError(
            f"projected_attention {name} RoPE cos/sin must be matching 2-D strided "
            f"floating-point tensors of shape ({expected_seq}, rotary_dim) on {device}"
        )
    rotary_dim = cos.shape[1]
    if (
        not isinstance(rotary_dim, int)
        or rotary_dim < 2
        or rotary_dim > head_dim
        or rotary_dim % 2 != 0
    ):
        raise ValueError(
            f"projected_attention {name} RoPE rotary_dim must be an even integer in "
            f"[2, {head_dim}], got {rotary_dim}"
        )


def _validate_transform(
    raw: _TransformInputs,
    *,
    kv_input: torch.Tensor | None,
    seq_q: int | torch.SymInt,
    seq_kv: int | torch.SymInt,
    head_dim: int,
    device: torch.device,
) -> _TransformSpec:
    if not isinstance(raw.qk_norm, bool):
        raise TypeError("projected_attention qk_norm must be boolean")
    q_use_norm = raw.qk_norm or (raw.q_norm_weight is not None)
    k_use_norm = raw.qk_norm or (raw.k_norm_weight is not None)
    for name, tensor in (
        ("q_norm_weight", raw.q_norm_weight),
        ("k_norm_weight", raw.k_norm_weight),
    ):
        if tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"projected_attention {name} must be a torch.Tensor or None")
        if (
            tuple(tensor.shape) != (head_dim,)
            or tensor.layout is not torch.strided
            or not tensor.is_floating_point()
            or tensor.device != device
        ):
            raise ValueError(
                f"projected_attention {name} must be a 1-D strided floating-point tensor "
                f"of length {head_dim} on {device}"
            )
    if q_use_norm or k_use_norm:
        validate_positive_finite_float(
            raw.norm_eps, "projected_attention norm_eps must be finite and positive"
        )
    if (raw.cos is None) != (raw.sin is None):
        raise ValueError("projected_attention cos and sin must both be provided or both None")
    if (raw.kv_cos is None) != (raw.kv_sin is None):
        raise ValueError("projected_attention kv_cos and kv_sin must both be provided or both None")
    k_cos = (raw.cos if raw.kv_cos is None else raw.kv_cos) if kv_input is None else raw.kv_cos
    k_sin = (raw.sin if raw.kv_sin is None else raw.kv_sin) if kv_input is None else raw.kv_sin
    _validate_rope_pair("Q", raw.cos, raw.sin, expected_seq=seq_q, head_dim=head_dim, device=device)
    _validate_rope_pair("K", k_cos, k_sin, expected_seq=seq_kv, head_dim=head_dim, device=device)
    return _TransformSpec(
        q_norm_weight=raw.q_norm_weight,
        k_norm_weight=raw.k_norm_weight,
        q_use_norm=q_use_norm,
        k_use_norm=k_use_norm,
        norm_eps=raw.norm_eps,
        cos=raw.cos,
        sin=raw.sin,
        k_cos=k_cos,
        k_sin=k_sin,
    )


def _validate_sparse_coarse(
    spec: _SparseSpec,
    *,
    batch: int | torch.SymInt,
    seq_q: int | torch.SymInt,
    device: torch.device,
    dtype: torch.dtype,
    q_heads: int,
    head_dim: int,
    in_features: int | torch.SymInt,
) -> bool:
    if spec.coarse_gate is not None and spec.coarse_gate_weight is not None:
        raise ValueError("Specify at most one of coarse_gate or coarse_gate_weight")
    if spec.coarse_gate_bias is not None and spec.coarse_gate_weight is None:
        raise ValueError("coarse_gate_bias requires coarse_gate_weight")
    has_coarse = spec.coarse_gate is not None or spec.coarse_gate_weight is not None
    if not has_coarse:
        if spec.coarse_scale is not None or spec.coarse_key_blocks is not None:
            raise ValueError(
                "coarse_scale and coarse_key_blocks require coarse_gate or coarse_gate_weight"
            )
        return False
    if spec.coarse_scale is None:
        raise ValueError("Sparse coarse residual requires a finite positive coarse_scale")
    validate_positive_finite_float(
        spec.coarse_scale, "projected_attention coarse_scale must be finite and positive"
    )
    if spec.coarse_key_blocks is not None and not _is_positive_int(spec.coarse_key_blocks):
        raise ValueError("projected_attention coarse_key_blocks must be positive or None")
    if spec.coarse_gate is not None:
        expected_shape = (batch, seq_q, q_heads, head_dim)
        if (
            not isinstance(spec.coarse_gate, torch.Tensor)
            or spec.coarse_gate.shape != expected_shape
            or spec.coarse_gate.dtype is not dtype
            or spec.coarse_gate.device != device
            or spec.coarse_gate.layout is not torch.strided
        ):
            raise ValueError(
                f"coarse_gate must be a strided {dtype} tensor of shape "
                f"{expected_shape} on {device}"
            )
        return False
    assert spec.coarse_gate_weight is not None
    gate_out, gate_is_quant = _validate_weight(
        spec.coarse_gate_weight,
        spec.coarse_gate_bias,
        name="coarse_gate",
        expected_in=in_features,
        expected_dtype=dtype,
        device=device,
    )
    if gate_out != q_heads * head_dim:
        raise ValueError(
            f"coarse_gate_weight must produce {q_heads * head_dim} features, got {gate_out}"
        )
    return gate_is_quant


def _check_block_bound(value: int, max_value: int, message: str) -> None:
    if torch.compiler.is_compiling():
        torch._check(value <= max_value, lambda: message)
    elif value > max_value:
        raise ValueError(message)


def _validate_sparse_routing(
    spec: _SparseSpec,
    *,
    batch: int | torch.SymInt,
    seq_q: int | torch.SymInt,
    device: torch.device,
    q_heads: int,
    head_dim: int,
) -> None:
    if spec.key_blocks is None or not _is_positive_int(spec.key_blocks):
        raise ValueError("Sparse projected_attention requires a positive int sparse_key_blocks")
    if spec.query_blocks is not None and not _is_nonnegative_int(spec.query_blocks):
        raise ValueError("Sparse projected_attention sparse_query_blocks must be >= 0 or None")
    if head_dim not in (64, 128):
        raise ValueError("Sparse projected_attention requires head_dim=64 or 128")
    if isinstance(seq_q, int) and seq_q < 64:
        raise ValueError("Sparse projected_attention requires at least 64 sequence rows")
    assert spec.module is not None
    profile = spec.module._ratio_profile
    if not profile.is_scalar and profile.num_heads != q_heads:
        raise ValueError(
            f"SparsePiperAttention profile has {profile.num_heads} heads, "
            f"but q_weight has {q_heads}"
        )

    if spec.block_lengths is not None:
        if not isinstance(spec.block_lengths, torch.Tensor):
            raise ValueError("projected_attention block_lengths must be a torch.Tensor or None")
        validate_block_lengths(
            spec.block_lengths,
            sequence_length=cast(int, seq_q),
            device=device,
            context="projected_attention",
            require_contiguous=True,
        )
    if spec.key_blocks > 65536 and not profile.is_zero:
        raise ValueError("projected_attention sparse_key_blocks must fit the sequence block count")
    _check_block_bound(
        spec.key_blocks,
        cast(int, seq_q // 64),
        "projected_attention sparse_key_blocks must fit the sequence block count",
    )
    query_blocks = cast(int, (seq_q + 63) // 64)
    validate_sparse_query_blocks(
        spec.query_blocks,
        query_blocks=query_blocks,
        context="projected_attention",
    )
    if spec.coarse_key_blocks is not None:
        if not _is_positive_int(spec.coarse_key_blocks):
            raise ValueError("projected_attention coarse_key_blocks must be positive or None")
        max_coarse_blocks = (
            cast(int, spec.block_lengths.numel())
            if spec.block_lengths is not None
            else query_blocks
        )
        _check_block_bound(
            spec.coarse_key_blocks,
            max_coarse_blocks,
            "projected_attention coarse_key_blocks cannot exceed available K64 blocks",
        )
    validate_force_blocks(
        spec.force_block_indices,
        spec.force_block_counts,
        query_blocks=query_blocks,
        device=device,
        batch=cast(int, batch),
        heads=q_heads,
        allow_per_query_routes=profile.is_zero,
        required=profile.is_zero,
    )


def _parse_attention_backend(attention: object) -> ProjectedAttentionBackend:
    if not isinstance(attention, str):
        raise TypeError(
            f"projected_attention attention must be a string, got {type(attention).__name__}"
        )
    if attention not in _ATTENTION_BACKENDS:
        raise ValueError(
            f"projected_attention attention must be 'piper' or 'sdpa', got {attention!r}"
        )
    return cast(ProjectedAttentionBackend, attention)


def _validate_piper_dense_backend(
    ref_tensor: torch.Tensor,
    *,
    dtype: torch.dtype,
    head_dim: int,
) -> None:
    if dtype not in _ACTIVATION_DTYPES:
        raise ValueError(
            f"projected_attention(..., attention='piper') requires float16 or bfloat16, got {dtype}"
        )
    if head_dim not in (64, 128):
        raise ValueError(
            "projected_attention(..., attention='piper') requires head_dim 64 or 128, "
            f"got {head_dim}"
        )
    if ref_tensor.device.type == "meta":
        return
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode((ref_tensor,)) is not None)
    if is_standalone_fake:
        if ref_tensor.device.type != "cuda":
            raise ValueError(
                "projected_attention(..., attention='piper') requires a supported "
                f"NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {ref_tensor.device}"
            )
        return
    target = AcceleratorTarget.from_device(ref_tensor.device)
    if _piper_backend.select_backend(target) is None:
        raise ValueError(
            "projected_attention(..., attention='piper') requires a supported "
            f"NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {ref_tensor.device}"
        )


@dataclass(frozen=True)
class _PrimaryInput:
    prepared: PreparedActivation | None
    ref_tensor: torch.Tensor
    batch: int | torch.SymInt
    seq_q: int | torch.SymInt
    in_features: int | torch.SymInt
    device: torch.device
    dtype: torch.dtype


def _parse_primary_input(input: torch.Tensor | PreparedActivation) -> _PrimaryInput:  # noqa: A002
    if isinstance(input, PreparedActivation):
        if (
            len(input.leading_shape) != 2
            or not input.logical_dtype.is_floating_point
            or input.data.layout is not torch.strided
        ):
            raise ValueError(
                "projected_attention PreparedActivation input must be 3-D [B, S, H] "
                "with floating-point logical_dtype"
            )
        batch, seq_q = input.leading_shape
        primary = _PrimaryInput(
            prepared=input,
            ref_tensor=input.data,
            batch=batch,
            seq_q=seq_q,
            in_features=input.in_features,
            device=input.data.device,
            dtype=input.logical_dtype,
        )
    else:
        if (
            not isinstance(input, torch.Tensor)
            or isinstance(input, QuantizedWeight)
            or input.ndim != 3
            or input.layout is not torch.strided
            or not input.is_floating_point()
        ):
            raise ValueError(
                "projected_attention input must be a 3-D strided floating-point tensor [B, S, H] "
                "or PreparedActivation"
            )
        batch, seq_q, in_features = input.shape
        primary = _PrimaryInput(
            prepared=None,
            ref_tensor=input,
            batch=batch,
            seq_q=seq_q,
            in_features=in_features,
            device=input.device,
            dtype=input.dtype,
        )
    if (isinstance(primary.batch, int) and primary.batch < 1) or (
        isinstance(primary.seq_q, int) and primary.seq_q < 1
    ):
        raise ValueError("projected_attention batch and sequence length must be positive")
    if isinstance(primary.in_features, int) and primary.in_features < 1:
        raise ValueError("projected_attention input feature width must be positive")
    return primary


def _validate_attention_mode(
    spec: _SparseSpec,
    mode: _ModeInputs,
    *,
    primary: _PrimaryInput,
    kv_input: torch.Tensor | None,
    kv_cos: torch.Tensor | None,
    q_heads: int,
    head_dim: int,
    seq_kv: int | torch.SymInt,
) -> tuple[ProjectedAttentionBackend, bool]:
    resolved_attention = _parse_attention_backend(mode.attention)
    if not isinstance(mode.is_causal, bool):
        raise TypeError("projected_attention is_causal must be boolean")
    if mode.window_left is not None and not _is_nonnegative_int(mode.window_left):
        raise ValueError("projected_attention window_left must be None or a nonnegative integer")
    if mode.window_right is not None and not _is_nonnegative_int(mode.window_right):
        raise ValueError("projected_attention window_right must be None or a nonnegative integer")
    if spec.module is None:
        sparse_only = (
            spec.key_blocks,
            spec.query_blocks,
            spec.block_lengths,
            spec.force_block_indices,
            spec.force_block_counts,
            spec.coarse_gate,
            spec.coarse_gate_weight,
            spec.coarse_gate_bias,
            spec.coarse_scale,
            spec.coarse_key_blocks,
        )
        if any(arg is not None for arg in sparse_only):
            raise ValueError(
                "projected_attention sparse/coarse arguments require a SparsePiperAttention module"
            )
        if mode.is_causal and primary.seq_q != seq_kv:
            raise ValueError(
                f"Causal projected_attention requires equal query and key lengths, "
                f"got {primary.seq_q}/{seq_kv}"
            )
        if resolved_attention == "piper":
            _validate_piper_dense_backend(
                primary.ref_tensor, dtype=primary.dtype, head_dim=head_dim
            )
        return resolved_attention, False
    if not _is_sparse_piper(spec.module):
        raise TypeError("projected_attention sparse must be a SparsePiperAttention instance")
    if resolved_attention != "piper":
        raise ValueError("Sparse projected_attention cannot be combined with attention='sdpa'")
    if kv_input is not None or kv_cos is not None:
        raise ValueError("Sparse projected_attention supports self-attention only (kv_input=None)")
    if mode.is_causal or mode.window_left is not None or mode.window_right is not None:
        raise ValueError("Sparse projected_attention supports non-causal full-range routing only")
    _validate_sparse_routing(
        spec,
        batch=primary.batch,
        seq_q=primary.seq_q,
        device=primary.device,
        q_heads=q_heads,
        head_dim=head_dim,
    )
    return resolved_attention, _validate_sparse_coarse(
        spec,
        batch=primary.batch,
        seq_q=primary.seq_q,
        device=primary.device,
        dtype=primary.dtype,
        q_heads=q_heads,
        head_dim=head_dim,
        in_features=primary.in_features,
    )


def _validate_residual_gate(
    *,
    device: torch.device,
    dtype: torch.dtype,
    out_shape: tuple[int | torch.SymInt, int | torch.SymInt, int],
    gate: torch.Tensor | None,
    gate_indices: torch.Tensor | None,
) -> None:
    if gate_indices is not None and gate is None:
        raise ValueError("residual_gate_indices requires residual_gate")
    if gate is None:
        return
    if (
        not isinstance(gate, torch.Tensor)
        or gate.device != device
        or gate.layout is not torch.strided
        or not gate.is_floating_point()
    ):
        raise ValueError(
            f"projected_attention residual_gate must be a strided floating-point tensor on {device}"
        )
    if gate_indices is not None:
        rows = out_shape[0] * out_shape[1]
        if (
            gate.ndim != 2
            or gate.shape[0] < 1
            or gate.shape[-1] != out_shape[2]
            or gate.stride(-1) != 1
            or gate.dtype is not dtype
        ):
            raise ValueError(
                "indexed residual_gate must be a 2-D column-contiguous tensor of shape "
                f"[G, {out_shape[2]}] and dtype {dtype}"
            )
        if (
            not isinstance(gate_indices, torch.Tensor)
            or gate_indices.ndim != 1
            or gate_indices.numel() != rows
            or gate_indices.dtype not in (torch.int32, torch.int64)
            or gate_indices.device != device
            or gate_indices.layout is not torch.strided
            or not gate_indices.is_contiguous()
        ):
            raise ValueError(
                f"residual_gate_indices must be a 1-D contiguous int32/int64 tensor "
                f"with {rows} elements on {device}"
            )
        return
    try:
        broadcast = torch.broadcast_shapes(gate.shape, out_shape)
    except RuntimeError as error:
        raise ValueError(
            f"residual_gate shape {tuple(gate.shape)} is not broadcastable "
            f"to output shape {out_shape}"
        ) from error
    if broadcast != out_shape:
        raise ValueError(
            f"residual_gate shape {tuple(gate.shape)} expands beyond output shape {out_shape}"
        )


def _validate_residual_and_out(
    *,
    device: torch.device,
    dtype: torch.dtype,
    out_shape: tuple[int | torch.SymInt, int | torch.SymInt, int],
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    non_residual_operands: tuple[torch.Tensor | None, ...],
) -> _ResidualSpec:
    if not isinstance(python_indexing, bool):
        raise TypeError("projected_attention python_indexing must be boolean")
    if residual is None:
        if residual_gate is not None or residual_gate_indices is not None:
            raise ValueError("residual_gate and residual_gate_indices require residual")
    else:
        if (
            not isinstance(residual, torch.Tensor)
            or residual.shape != out_shape
            or residual.dtype is not dtype
            or residual.device != device
            or residual.layout is not torch.strided
        ):
            raise ValueError(
                f"projected_attention residual must be a strided {dtype} tensor of shape "
                f"{out_shape} on {device}"
            )
        _validate_residual_gate(
            device=device,
            dtype=dtype,
            out_shape=out_shape,
            gate=residual_gate,
            gate_indices=residual_gate_indices,
        )
    out_aliases = False
    if out is not None:
        if (
            not isinstance(out, torch.Tensor)
            or out.shape != out_shape
            or out.dtype is not dtype
            or out.device != device
            or out.layout is not torch.strided
        ):
            raise ValueError(
                f"projected_attention out must be a strided {dtype} tensor of shape "
                f"{out_shape} on {device}"
            )
        if torch.is_grad_enabled() and any(
            tensor is not None and tensor.requires_grad
            for tensor in (*non_residual_operands, residual, out)
        ):
            raise RuntimeError("projected_attention(..., out=...) does not support autograd")
        out_aliases = any(
            operand is not None and _tensors_may_overlap(out, operand)
            for operand in non_residual_operands
        )
    return _ResidualSpec(
        residual=residual,
        gate=residual_gate,
        gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        out_aliases_operand=out_aliases,
    )


def _apply_qk_norm_rope(
    tensor: torch.Tensor,
    *,
    head_dim: int,
    use_norm: bool,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> torch.Tensor:
    out = tensor
    if use_norm:
        norm_dtype = torch.float32 if out.dtype in _ACTIVATION_DTYPES else out.dtype
        weight_cast = None if norm_weight is None else norm_weight.to(dtype=norm_dtype)
        out = functional.rms_norm(out.to(dtype=norm_dtype), (head_dim,), weight_cast, norm_eps).to(
            dtype=tensor.dtype
        )
    if cos is not None:
        assert sin is not None
        rotary_dim = cast(int, cos.shape[1])
        calc_dtype = torch.float32 if out.dtype in _ACTIVATION_DTYPES else out.dtype
        rotary = out[..., :rotary_dim].to(dtype=calc_dtype)
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        cos_b = cos.to(dtype=calc_dtype)[None, :, None, :]
        sin_b = sin.to(dtype=calc_dtype)[None, :, None, :]
        applied = (rotary * cos_b + rotated * sin_b).to(dtype=tensor.dtype)
        out = (
            applied
            if bool(rotary_dim == head_dim)
            else torch.cat((applied, out[..., rotary_dim:]), dim=-1)
        )
    return out


def _dense_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    enable_gqa: bool,
    scale: float,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    if window_left is None and window_right is None and sinks is None:
        if enable_gqa:
            return functional.scaled_dot_product_attention(
                query, key, value, is_causal=is_causal, scale=scale, enable_gqa=True
            )
        return functional.scaled_dot_product_attention(
            query, key, value, is_causal=is_causal, scale=scale, enable_gqa=False
        )
    seq_q, seq_kv = query.shape[2], key.shape[2]
    eff_right = 0 if is_causal else window_right
    has_mask = (window_left is not None) or (eff_right is not None)
    calc_dtype = torch.float32 if query.dtype in _ACTIVATION_DTYPES else query.dtype
    k_exp = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1) if enable_gqa else key
    v_exp = value.repeat_interleave(query.shape[1] // key.shape[1], dim=1) if enable_gqa else value
    scores = (
        torch.matmul(query.to(dtype=calc_dtype), k_exp.to(dtype=calc_dtype).transpose(-2, -1))
        * scale
    )
    if has_mask:
        q_pos = torch.arange(seq_q, device=query.device)[:, None]
        k_pos = torch.arange(seq_kv, device=query.device)[None, :]
        allowed = torch.ones((seq_q, seq_kv), dtype=torch.bool, device=query.device)
        if window_left is not None:
            allowed = allowed & (k_pos >= q_pos - window_left)
        if eff_right is not None:
            allowed = allowed & (k_pos <= q_pos + eff_right)
        has_any_b = allowed.any(dim=-1)[None, None, :]
        scores = scores.masked_fill(~allowed[None, None, :, :], -math.inf)
        safe_scores = scores.masked_fill(~has_any_b.unsqueeze(-1), 0.0)
        probs = torch.where(has_any_b.unsqueeze(-1), safe_scores.softmax(dim=-1), 0.0)
    else:
        has_any_b = None
        safe_scores = scores
        probs = scores.softmax(dim=-1)
    out = torch.matmul(probs, v_exp.to(dtype=calc_dtype))
    if sinks is not None:
        lse_kv = torch.logsumexp(safe_scores, dim=-1)
        if has_any_b is not None:
            lse_kv = torch.where(has_any_b, lse_kv, -math.inf)
        out, _ = fold_attention_sink(out, lse_kv, sinks.view(1, -1, 1))
    return out.to(dtype=query.dtype)


def _dense_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    cast_bias = (
        None if bias is None else (bias if bias.dtype is x.dtype else bias.to(dtype=x.dtype))
    )
    return functional.linear(x, weight, cast_bias)


def _projection_spec(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if bias is None or isinstance(weight, QuantizedWeight) or bias.dtype is weight.dtype:
        return (weight, bias)
    return (weight, bias.to(dtype=weight.dtype))


def _linear_op(
    x: torch.Tensor | PreparedActivation,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    if not isinstance(weight, QuantizedWeight):
        dense_x = x.data if isinstance(x, PreparedActivation) else x
        return _dense_linear(dense_x, weight, bias)
    return linear(x, weight, bias)


def _project_qkv_general(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    kv_source: torch.Tensor | PreparedActivation,
    weights: _WeightsSpec,
    *,
    kv_is_primary: bool,
    has_quantized: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not has_quantized:
        q_in = input.data if isinstance(input, PreparedActivation) else input
        kv_in = kv_source.data if isinstance(kv_source, PreparedActivation) else kv_source
        return (
            _dense_linear(q_in, weights.q, weights.q_bias),
            _dense_linear(kv_in, weights.k, weights.k_bias),
            _dense_linear(kv_in, weights.v, weights.v_bias),
        )
    if kv_is_primary:
        q_proj, k_proj, v_proj = linear_projections(
            input,
            [
                _projection_spec(weights.q, weights.q_bias),
                _projection_spec(weights.k, weights.k_bias),
                _projection_spec(weights.v, weights.v_bias),
            ],
        )
        return q_proj, k_proj, v_proj
    q_proj = _linear_op(input, weights.q, weights.q_bias)
    k_proj, v_proj = linear_projections(
        kv_source,
        [
            _projection_spec(weights.k, weights.k_bias),
            _projection_spec(weights.v, weights.v_bias),
        ],
    )
    return q_proj, k_proj, v_proj


def _slice_weight_rows(weight: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if _is_convrot_int8(weight):
        return ConvRotInt8Tensor.from_quantized(
            weight.qdata[start:end],
            weight.scale[start:end],
            group_size=weight.group_size,
            logical_dtype=weight.dtype,
            act_per_tensor_scale=weight.act_per_tensor_scale,
        )
    return weight[start:end]


def _slice_weight_cols(weight: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if _is_convrot_int8(weight):
        return ConvRotInt8Tensor.from_quantized(
            weight.qdata[:, start:end].contiguous(),
            weight.scale,
            group_size=weight.group_size,
            logical_dtype=weight.dtype,
            act_per_tensor_scale=weight.act_per_tensor_scale,
        )
    return weight[:, start:end].contiguous()


def _run_general_single_slice(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: _AttentionPlan,
    *,
    weights: _WeightsSpec,
    sparse_spec: _SparseSpec,
    q_heads: int,
    kv_heads: int,
    sinks: torch.Tensor | None,
    attn_gate: torch.Tensor | None,
) -> torch.Tensor:
    q_proj, k_proj, v_proj = _project_qkv_general(
        input,
        plan.kv_source,
        weights,
        kv_is_primary=plan.kv_is_primary,
        has_quantized=plan.has_quantized_weight,
    )
    t = plan.transform
    batch, seq_q, seq_kv = plan.batch, plan.seq_q, plan.seq_kv
    q = _apply_qk_norm_rope(
        q_proj.view(batch, seq_q, q_heads, plan.head_dim),
        head_dim=plan.head_dim,
        use_norm=t.q_use_norm,
        norm_weight=t.q_norm_weight,
        norm_eps=t.norm_eps,
        cos=t.cos,
        sin=t.sin,
    )
    k = _apply_qk_norm_rope(
        k_proj.view(batch, seq_kv, kv_heads, plan.head_dim),
        head_dim=plan.head_dim,
        use_norm=t.k_use_norm,
        norm_weight=t.k_norm_weight,
        norm_eps=t.norm_eps,
        cos=t.k_cos,
        sin=t.k_sin,
    )
    v = v_proj.view(batch, seq_kv, kv_heads, plan.head_dim)

    if sparse_spec.module is not None:
        assert sparse_spec.key_blocks is not None
        attended = sparse_spec.module(
            q,
            k,
            v,
            sparse_key_blocks=sparse_spec.key_blocks,
            sparse_query_blocks=sparse_spec.query_blocks,
            scale=plan.eff_scale,
            block_lengths=sparse_spec.block_lengths,
            force_block_indices=sparse_spec.force_block_indices,
            force_block_counts=sparse_spec.force_block_counts,
            sinks=sinks,
        )
        if sparse_spec.coarse_gate is not None or sparse_spec.coarse_gate_weight is not None:
            assert sparse_spec.coarse_scale is not None
            if sparse_spec.coarse_gate is not None:
                gate_tensor = sparse_spec.coarse_gate
            else:
                assert sparse_spec.coarse_gate_weight is not None
                gate_tensor = _linear_op(
                    input,
                    sparse_spec.coarse_gate_weight,
                    sparse_spec.coarse_gate_bias,
                ).view(batch, seq_q, q_heads, plan.head_dim)
            coarse = sparse_piper_coarse_residual(
                q,
                k,
                v,
                gate_tensor,
                routing=cast(Literal["mean", "minmax"], sparse_spec.module.routing),
                coarse_scale=sparse_spec.coarse_scale,
                coarse_key_blocks=sparse_spec.coarse_key_blocks,
                block_lengths=sparse_spec.block_lengths,
            )
            attended = (attended.float() + coarse.float()).to(dtype=attended.dtype)
    elif plan.attention == "piper":
        attended = piper_attention(
            q,
            k,
            v,
            scale=plan.eff_scale,
            is_causal=plan.is_causal,
            window_left=plan.window_left,
            window_right=plan.window_right,
            sinks=sinks,
        )
    else:
        attended = _dense_sdpa(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            enable_gqa=bool(q_heads != kv_heads),
            scale=plan.eff_scale,
            is_causal=plan.is_causal,
            window_left=plan.window_left,
            window_right=plan.window_right,
            sinks=sinks,
        ).transpose(1, 2)

    if attn_gate is not None:
        attended = apply_attention_gate(attended, attn_gate)
    merged = attended.reshape(batch, seq_q, q_heads * plan.head_dim)
    return _linear_op(merged, weights.o, weights.o_bias)


def _ratios_for_exact_budgets(
    budgets: tuple[int, ...],
    key_blocks: int,
) -> tuple[float, ...]:
    """Build fixed-point ratios whose ``SparsePiperAttention`` rounding reproduces ``budgets``."""
    scale = 1_000_000
    units = [(b * scale + key_blocks - 1) // key_blocks for b in budgets]
    overshoot = sum(u * key_blocks - b * scale for u, b in zip(units, budgets, strict=True))
    if overshoot >= scale // 2:
        for i, b in enumerate(budgets):
            if overshoot < scale // 2:
                break
            if b == 1 and units[i] > 1:
                step = min(units[i] - 1, overshoot // key_blocks)
                units[i] -= step
                overshoot -= step * key_blocks
        for i, b in enumerate(budgets):
            if overshoot < scale // 2:
                break
            if b > 1 and (units[i] * key_blocks) > b * scale:
                units[i] -= 1
                overshoot -= key_blocks
    return tuple(u / scale for u in units)


def _run_general_projected_attention(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: _AttentionPlan,
) -> torch.Tensor:
    if plan.head_slices == 1:
        proj = _run_general_single_slice(
            input,
            plan,
            weights=plan.weights,
            sparse_spec=plan.sparse,
            q_heads=plan.q_heads,
            kv_heads=plan.kv_heads,
            sinks=plan.sinks,
            attn_gate=plan.attn_gate,
        )
    else:
        w = plan.weights
        sp = plan.sparse
        slices = plan.head_slices
        q_slice_heads = plan.q_heads // slices
        kv_slice_heads = plan.kv_heads // slices
        q_slice_rows = q_slice_heads * plan.head_dim
        kv_slice_rows = kv_slice_heads * plan.head_dim
        is_zero_sparse = sp.module is not None and sp.module._ratio_profile.is_zero
        global_budgets = (
            None
            if sp.module is None or sp.key_blocks is None or is_zero_sparse
            else sp.module.resolve_head_keep_blocks(sp.key_blocks, num_heads=plan.q_heads)
        )
        accum_dtype = torch.float32 if plan.dtype in _ACTIVATION_DTYPES else plan.dtype
        accum: torch.Tensor | None = None
        for idx in range(slices):
            qs0, qs1 = idx * q_slice_rows, (idx + 1) * q_slice_rows
            ks0, ks1 = idx * kv_slice_rows, (idx + 1) * kv_slice_rows
            h0, h1 = idx * q_slice_heads, (idx + 1) * q_slice_heads
            slice_weights = _WeightsSpec(
                q=_slice_weight_rows(w.q, qs0, qs1),
                k=_slice_weight_rows(w.k, ks0, ks1),
                v=_slice_weight_rows(w.v, ks0, ks1),
                o=_slice_weight_cols(w.o, qs0, qs1),
                q_bias=None if w.q_bias is None else w.q_bias[qs0:qs1],
                k_bias=None if w.k_bias is None else w.k_bias[ks0:ks1],
                v_bias=None if w.v_bias is None else w.v_bias[ks0:ks1],
                o_bias=w.o_bias if idx == 0 else None,
            )
            force_ids_slice, force_counts_slice = slice_force_blocks_for_heads(
                sp.force_block_indices,
                sp.force_block_counts,
                start_head=h0,
                end_head=h1,
                total_heads=plan.q_heads,
            )
            slice_sparse = _SparseSpec(
                module=(
                    None
                    if sp.module is None
                    else SparsePiperAttention(
                        0.0
                        if is_zero_sparse
                        else (
                            _ratios_for_exact_budgets(
                                global_budgets[h0:h1],
                                cast(int, sp.key_blocks),
                            )
                            if global_budgets is not None
                            else (
                                sp.module.head_keep_ratios[0]
                                if sp.module._ratio_profile.is_scalar
                                else sp.module.head_keep_ratios[h0:h1]
                            )
                        ),
                        routing=sp.module.routing,
                    )
                ),
                key_blocks=sp.key_blocks,
                query_blocks=sp.query_blocks,
                block_lengths=sp.block_lengths,
                force_block_indices=force_ids_slice,
                force_block_counts=force_counts_slice,
                coarse_gate=None if sp.coarse_gate is None else sp.coarse_gate[:, :, h0:h1, :],
                coarse_gate_weight=(
                    None
                    if sp.coarse_gate_weight is None
                    else _slice_weight_rows(sp.coarse_gate_weight, qs0, qs1)
                ),
                coarse_gate_bias=(
                    None if sp.coarse_gate_bias is None else sp.coarse_gate_bias[qs0:qs1]
                ),
                coarse_scale=sp.coarse_scale,
                coarse_key_blocks=sp.coarse_key_blocks,
            )
            part = _run_general_single_slice(
                input,
                plan,
                weights=slice_weights,
                sparse_spec=slice_sparse,
                q_heads=q_slice_heads,
                kv_heads=kv_slice_heads,
                sinks=None if plan.sinks is None else plan.sinks[h0:h1],
                attn_gate=None if plan.attn_gate is None else plan.attn_gate[:, :, h0:h1, :],
            )
            part_accum = part.to(dtype=accum_dtype)
            accum = part_accum if accum is None else accum + part_accum
        assert accum is not None
        proj = accum.to(dtype=plan.dtype)

    return apply_optional_residual(
        proj,
        residual=plan.residual.residual,
        residual_gate=plan.residual.gate,
        residual_gate_indices=plan.residual.gate_indices,
        python_indexing=plan.residual.python_indexing,
        out=plan.residual.out,
    )


def _resolve_head_slices(
    head_slices: int,
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    weights: _WeightsSpec,
    coarse_gate_weight: torch.Tensor | None,
) -> int:
    if head_slices == 1:
        return 1
    if q_heads % head_slices != 0 or kv_heads % head_slices != 0:
        raise ValueError(
            f"projected_attention head_slices={head_slices} must divide q_heads={q_heads} "
            f"and kv_heads={kv_heads}"
        )
    all_weights = (weights.q, weights.k, weights.v, weights.o, coarse_gate_weight)
    if any(_is_convrot_trellis(w) for w in all_weights if w is not None):
        # Trellis weights require repacking to slice output-projection columns, so ignore
        # the memory-slicing hint and execute as a single slice.
        return 1
    if (
        _is_convrot_int8(weights.o)
        and ((q_heads // head_slices) * head_dim) % weights.o.group_size != 0
    ):
        raise ValueError(
            f"projected_attention head_slices={head_slices} requires per-slice width "
            f"{(q_heads // head_slices) * head_dim} to be divisible by o_weight.group_size "
            f"({weights.o.group_size})"
        )
    return head_slices


def _validate_kv_input(
    kv_input: torch.Tensor | None,
    primary_input: torch.Tensor | PreparedActivation,
    primary: _PrimaryInput,
) -> tuple[torch.Tensor | PreparedActivation, int | torch.SymInt, int | torch.SymInt]:
    if kv_input is None:
        return primary_input, primary.seq_q, primary.in_features
    if (
        not isinstance(kv_input, torch.Tensor)
        or kv_input.ndim != 3
        or kv_input.layout is not torch.strided
        or not kv_input.is_floating_point()
        or kv_input.device != primary.device
        or kv_input.dtype is not primary.dtype
        or kv_input.shape[0] != primary.batch
    ):
        raise ValueError(
            "projected_attention kv_input must be a 3-D strided tensor matching input "
            "batch, dtype, and device"
        )
    if (isinstance(kv_input.shape[1], int) and kv_input.shape[1] < 1) or (
        isinstance(kv_input.shape[2], int) and kv_input.shape[2] < 1
    ):
        raise ValueError("projected_attention kv_input dimensions must be positive")
    return kv_input, kv_input.shape[1], kv_input.shape[2]


def _validate_and_plan(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    weights: _WeightsSpec,
    transform_inputs: _TransformInputs,
    mode: _ModeInputs,
    sparse_spec: _SparseSpec,
    *,
    head_dim: int,
    kv_input: torch.Tensor | None,
    scale: float | None,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    chunk_rows: int | None,
    head_slices: int,
    sinks: torch.Tensor | None,
    attn_gate: torch.Tensor | None,
) -> _AttentionPlan:
    primary = _parse_primary_input(input)
    prepared = primary.prepared
    batch, seq_q, in_features = primary.batch, primary.seq_q, primary.in_features
    input_device, input_dtype = primary.device, primary.dtype

    if not _is_positive_int(head_dim):
        raise ValueError(f"projected_attention head_dim must be a positive integer, got {head_dim}")
    if chunk_rows is not None and not _is_positive_int(chunk_rows):
        raise ValueError("projected_attention chunk_rows must be a positive integer or None")
    if not _is_positive_int(head_slices):
        raise ValueError("projected_attention head_slices must be a positive integer")

    kv_is_primary = kv_input is None
    kv_source, seq_kv, kv_in_features = _validate_kv_input(kv_input, input, primary)

    q_out, q_quant = _validate_weight(
        weights.q,
        weights.q_bias,
        name="q",
        expected_in=in_features,
        expected_dtype=input_dtype,
        device=input_device,
    )
    k_out, k_quant = _validate_weight(
        weights.k,
        weights.k_bias,
        name="k",
        expected_in=kv_in_features,
        expected_dtype=input_dtype,
        device=input_device,
    )
    v_out, v_quant = _validate_weight(
        weights.v,
        weights.v_bias,
        name="v",
        expected_in=kv_in_features,
        expected_dtype=input_dtype,
        device=input_device,
    )
    if q_out % head_dim != 0 or k_out % head_dim != 0 or v_out != k_out:
        raise ValueError(
            f"projected_attention Q/K/V output widths ({q_out}/{k_out}/{v_out}) must be multiples "
            f"of head_dim={head_dim} with matching K/V widths"
        )
    q_heads, kv_heads = q_out // head_dim, k_out // head_dim
    if q_heads % kv_heads != 0:
        raise ValueError(
            f"projected_attention q_heads ({q_heads}) must be divisible by kv_heads ({kv_heads})"
        )
    o_out, o_quant = _validate_weight(
        weights.o,
        weights.o_bias,
        name="o",
        expected_in=q_out,
        expected_dtype=input_dtype,
        device=input_device,
    )

    eff_scale = (
        head_dim**-0.5
        if scale is None
        else validate_positive_finite_float(
            scale, "projected_attention scale must be finite and positive"
        )
    )
    transform = _validate_transform(
        transform_inputs,
        kv_input=kv_input,
        seq_q=seq_q,
        seq_kv=seq_kv,
        head_dim=head_dim,
        device=input_device,
    )
    resolved_attention, cg_quant = _validate_attention_mode(
        sparse_spec,
        mode,
        primary=primary,
        kv_input=kv_input,
        kv_cos=transform_inputs.kv_cos,
        q_heads=q_heads,
        head_dim=head_dim,
        seq_kv=seq_kv,
    )
    allowed_extra_dtypes = (
        _SDPA_SINK_DTYPES
        if resolved_attention == "sdpa" and sparse_spec.module is None
        else SINK_DTYPES
    )
    validate_attention_sinks(
        "projected_attention",
        sinks,
        heads=q_heads,
        device=input_device,
        allowed_dtypes=allowed_extra_dtypes,
        check_autograd=False,
    )
    validate_attention_gate(
        "projected_attention",
        attn_gate,
        batch=batch,
        sequence=seq_q,
        heads=q_heads,
        head_dim=head_dim,
        device=input_device,
        allowed_dtypes=allowed_extra_dtypes,
        check_autograd=False,
    )
    resolved_head_slices = _resolve_head_slices(
        head_slices,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        weights=weights,
        coarse_gate_weight=sparse_spec.coarse_gate_weight,
    )

    has_quantized_weight = q_quant or k_quant or v_quant or o_quant or cg_quant
    if has_quantized_weight and input_device.type not in ("cuda", "meta"):
        raise ValueError(
            "Quantized projected_attention requires a supported CUDA or ROCm GPU, "
            f"got {input_device}"
        )
    primary_weights: list[torch.Tensor] = [weights.q]
    if kv_is_primary:
        primary_weights.extend((weights.k, weights.v))
    if sparse_spec.coarse_gate_weight is not None:
        primary_weights.append(sparse_spec.coarse_gate_weight)
    input_operands: tuple[torch.Tensor | None, ...]
    if prepared is not None:
        for weight in primary_weights:
            _validate_prepared_compatibility(prepared, weight)
        input_operands = (prepared.data, prepared.scale)
    else:
        input_operands = (cast(torch.Tensor, input),)

    non_residual_operands = (
        *input_operands,
        kv_input,
        weights.q,
        weights.k,
        weights.v,
        weights.o,
        weights.q_bias,
        weights.k_bias,
        weights.v_bias,
        weights.o_bias,
        transform_inputs.q_norm_weight,
        transform_inputs.k_norm_weight,
        transform_inputs.cos,
        transform_inputs.sin,
        transform_inputs.kv_cos,
        transform_inputs.kv_sin,
        sparse_spec.coarse_gate,
        sparse_spec.coarse_gate_weight,
        sparse_spec.coarse_gate_bias,
        sinks,
        attn_gate,
        residual_gate,
        residual_gate_indices,
    )
    if (
        (has_quantized_weight or sparse_spec.module is not None or resolved_attention == "piper")
        and torch.is_grad_enabled()
        and any(
            tensor is not None and tensor.requires_grad
            for tensor in (*non_residual_operands, residual)
        )
    ):
        raise RuntimeError(
            "projected_attention with attention='piper', quantized weights, or sparse routing "
            "is inference-only and does not support autograd"
        )
    residual_spec = _validate_residual_and_out(
        device=input_device,
        dtype=input_dtype,
        out_shape=(batch, seq_q, o_out),
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        non_residual_operands=non_residual_operands,
    )
    return _AttentionPlan(
        batch=batch,
        seq_q=seq_q,
        seq_kv=seq_kv,
        in_features=in_features,
        device=input_device,
        dtype=input_dtype,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        out_features=o_out,
        eff_scale=eff_scale,
        attention=resolved_attention,
        is_causal=mode.is_causal,
        window_left=mode.window_left,
        window_right=mode.window_right,
        chunk_rows=chunk_rows,
        head_slices=resolved_head_slices,
        has_quantized_weight=has_quantized_weight,
        kv_source=kv_source,
        kv_is_primary=kv_is_primary,
        weights=weights,
        transform=transform,
        sparse=sparse_spec,
        residual=residual_spec,
        sinks=sinks,
        attn_gate=attn_gate,
    )


def projected_attention(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear/ffn terminology
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    o_weight: torch.Tensor,
    *,
    head_dim: int,
    kv_input: torch.Tensor | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    v_bias: torch.Tensor | None = None,
    o_bias: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    qk_norm: bool = False,
    norm_eps: float = 1e-5,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    kv_cos: torch.Tensor | None = None,
    kv_sin: torch.Tensor | None = None,
    scale: float | None = None,
    attention: ProjectedAttentionBackend = "piper",
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    sparse: SparsePiperAttention | None = None,
    sparse_key_blocks: int | None = None,
    sparse_query_blocks: int | None = None,
    block_lengths: torch.Tensor | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    coarse_gate_weight: torch.Tensor | None = None,
    coarse_gate_bias: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
    out: torch.Tensor | None = None,
    chunk_rows: int | None = None,
    head_slices: int = 1,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run stateless projected attention (Q/K/V/O, QK-Norm, RoPE, attention, residual).

    ``input`` may be a 3-D strided floating-point tensor ``[B, S, H]`` or a
    :class:`~piper_kernels.ops.PreparedActivation` (from ``prepare_input`` or a
    ``prepare_for=`` producer) compatible with the primary projection weights.

    Supports dense floating-point ``torch.Tensor`` weights (with autograd when
    ``attention="sdpa"``, ``sparse=None``, and ``out=None``), ``ConvRotInt8Tensor``,
    and ``ConvRotTrellisTensor``, including mixed weight combinations.

    Selects the dense attention backend explicitly via ``attention``:

    - ``"piper"`` (default): runs quantized :func:`piper_attention` across dense,
      quantized, and mixed weights (FP16/BF16, ``head_dim`` 64 or 128, inference-only,
      supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU; ``meta`` and CUDA ``FakeTensorMode``
      tracing supported). When all weights are eligible ``ConvRotInt8Tensor`` with
      per-head Q/K RMSNorm and split-half RoPE on SM89/SM120 or AMD RDNA4, dispatches
      directly to fused direct-to-INT8 Q/K/V projection, bounded ``chunk_rows``
      query-window attention-to-output projection, optional ``head_slices`` K/V slicing,
      and fused in-place gated residual updates (when ``out is residual``).
    - ``"sdpa"``: runs floating-point PyTorch SDPA (dense, quantized, or mixed weights;
      CPU/GPU, FP16/BF16/FP32/FP64, arbitrary ``head_dim``, and autograd for dense
      weights with ``out=None``). Bypasses the fused ConvRot INT8 attention path and
      cannot be combined with ``sparse``.

    Pass ``sparse=SparsePiperAttention(...)`` (with ``sparse_key_blocks``) for
    block-sparse DiT attention with optional coarse residual (``coarse_gate`` or
    fused ``coarse_gate_weight``); omit ``sparse`` for dense attention (self or
    cross-attention via ``kv_input``, with optional ``is_causal`` and sliding window).
    Optional ``sinks`` (strided 1-D ``[q_heads]``) folds natural-log attention
    sinks across dense, sparse, SDPA, and fused ConvRot INT8 paths (including
    bounded ``chunk_rows`` and ``head_slices``). Optional ``attn_gate`` (strided
    4-D ``[batch, seq_q, q_heads, 1]`` or ``[batch, seq_q, q_heads, head_dim]``)
    applies ``attn_out * sigmoid(attn_gate)`` in FP32 (or FP64 under ``"sdpa"``)
    immediately before ``o_proj`` across general and chunked ConvRot INT8 paths.
    """
    plan = _validate_and_plan(
        input,
        _WeightsSpec(q_weight, k_weight, v_weight, o_weight, q_bias, k_bias, v_bias, o_bias),
        _TransformInputs(
            q_norm_weight=q_norm_weight,
            k_norm_weight=k_norm_weight,
            qk_norm=qk_norm,
            norm_eps=norm_eps,
            cos=cos,
            sin=sin,
            kv_cos=kv_cos,
            kv_sin=kv_sin,
        ),
        _ModeInputs(
            attention=attention,
            is_causal=is_causal,
            window_left=window_left,
            window_right=window_right,
        ),
        _SparseSpec(
            module=sparse,
            key_blocks=sparse_key_blocks,
            query_blocks=sparse_query_blocks,
            block_lengths=block_lengths,
            force_block_indices=force_block_indices,
            force_block_counts=force_block_counts,
            coarse_gate=coarse_gate,
            coarse_gate_weight=coarse_gate_weight,
            coarse_gate_bias=coarse_gate_bias,
            coarse_scale=coarse_scale,
            coarse_key_blocks=coarse_key_blocks,
        ),
        head_dim=head_dim,
        kv_input=kv_input,
        scale=scale,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        chunk_rows=chunk_rows,
        head_slices=head_slices,
        sinks=sinks,
        attn_gate=attn_gate,
    )
    if (
        plan.device.type == "cuda"
        and _is_convrot_int8(q_weight)
        and _is_convrot_int8(k_weight)
        and _is_convrot_int8(v_weight)
        and _is_convrot_int8(o_weight)
    ):
        fast_out: torch.Tensor | None = None
        if plan.sparse.module is not None:
            fast_out = _convrot_int8.try_run_sparse(input, plan)
        elif plan.attention == "piper":
            fast_out = _convrot_int8.try_run_dense(input, plan)
        if fast_out is not None:
            return fast_out
    return _run_general_projected_attention(input, plan)


__all__ = ["ProjectedAttentionBackend", "projected_attention"]
