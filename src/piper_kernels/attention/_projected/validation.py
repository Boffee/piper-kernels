"""Pure-Python operand, shape, sparse, and residual validation for ``projected_attention``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeGuard, cast

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import tensors_may_overlap, validate_positive_finite_float
from piper_kernels.attention._piper import dispatch as _piper_dispatch
from piper_kernels.attention._sparse_piper import SparsePiperAttention
from piper_kernels.attention._sparse_piper.validation import (
    validate_block_lengths,
    validate_force_blocks,
    validate_sparse_query_blocks,
)
from piper_kernels.attention._validation import (
    SINK_DTYPES,
    validate_attention_gate,
    validate_attention_sinks,
)
from piper_kernels.ops._linear.validation import (
    is_convrot_int8,
    is_convrot_trellis,
    validate_prepared_compatibility,
)
from piper_kernels.weights._dispatch import QuantizedWeight, require_untransposed

type ProjectedAttentionBackend = Literal["piper", "sdpa"]

ACTIVATION_DTYPES = (torch.float16, torch.bfloat16)
SDPA_SINK_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_ATTENTION_BACKENDS = ("piper", "sdpa")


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
    return tensors_may_overlap(a, b)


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
    """Validated per-head Q/K RMSNorm and split-half RoPE parameters."""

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
class SparseSpec:
    """Validated sparse routing and optional coarse-residual parameters."""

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
class ResidualSpec:
    """Validated optional gated/indexed residual and caller output destination."""

    residual: torch.Tensor | None
    gate: torch.Tensor | None
    gate_indices: torch.Tensor | None
    python_indexing: bool
    out: torch.Tensor | None
    out_aliases_operand: bool


@dataclass(frozen=True, slots=True)
class TransformInputs:
    """Raw caller-supplied Q/K normalization and RoPE arguments."""

    q_norm_weight: torch.Tensor | None
    k_norm_weight: torch.Tensor | None
    qk_norm: bool
    norm_eps: float
    cos: torch.Tensor | None
    sin: torch.Tensor | None
    kv_cos: torch.Tensor | None
    kv_sin: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class ModeInputs:
    """Raw caller-supplied attention backend, causality, and sliding-window arguments."""

    attention: ProjectedAttentionBackend
    is_causal: bool
    window_left: int | None
    window_right: int | None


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
    chunk_rows: int | None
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
    raw: TransformInputs,
    *,
    kv_input: torch.Tensor | None,
    seq_q: int | torch.SymInt,
    seq_kv: int | torch.SymInt,
    head_dim: int,
    device: torch.device,
) -> TransformSpec:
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
    return TransformSpec(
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
    spec: SparseSpec,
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
    spec: SparseSpec,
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
            spec.block_lengths.numel() if spec.block_lengths is not None else query_blocks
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
    return attention


def _validate_piper_dense_backend(
    ref_tensor: torch.Tensor,
    *,
    dtype: torch.dtype,
    head_dim: int,
) -> None:
    if dtype not in ACTIVATION_DTYPES:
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
    if not _piper_dispatch.supports_target(target):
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
    spec: SparseSpec,
    mode: ModeInputs,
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
) -> ResidualSpec:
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
    return ResidualSpec(
        residual=residual,
        gate=residual_gate,
        gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        out_aliases_operand=out_aliases,
    )


def _resolve_head_slices(
    head_slices: int,
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    weights: WeightsSpec,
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
    if any(is_convrot_trellis(w) for w in all_weights if w is not None):
        # Trellis weights require repacking to slice output-projection columns, so ignore
        # the memory-slicing hint and execute as a single slice.
        return 1
    if (
        is_convrot_int8(weights.o)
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


def validate_projected_attention(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    weights: WeightsSpec,
    transform_inputs: TransformInputs,
    mode: ModeInputs,
    sparse_spec: SparseSpec,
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
) -> ProjectedAttentionPlan:
    """Validate all operands and return an immutable :class:`ProjectedAttentionPlan`."""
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
        SDPA_SINK_DTYPES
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
            validate_prepared_compatibility(prepared, weight)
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
    return ProjectedAttentionPlan(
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


__all__ = [
    "ACTIVATION_DTYPES",
    "SDPA_SINK_DTYPES",
    "ModeInputs",
    "ProjectedAttentionBackend",
    "ProjectedAttentionPlan",
    "ResidualSpec",
    "SparseSpec",
    "TransformInputs",
    "TransformSpec",
    "WeightsSpec",
    "is_convrot_int8",
    "is_convrot_trellis",
    "validate_projected_attention",
]
