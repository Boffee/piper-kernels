"""Pure-Python operand, transform, residual, and plan validation for ``projected_attention``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.validation import (
    Norm,
    unflatten_grouped_in_row,
    validate_norm,
    validate_norm_instance,
)
from piper_kernels._validation import (
    check_tensor_mutability,
    in_fake_mode,
    is_aligned_inplace_pair,
    reject_autograd,
    require_strided,
    tensors_may_overlap,
    validate_positive_finite_float,
    validate_workspace_bytes,
)
from piper_kernels.attention._validation import (
    validate_attention_gate,
    validate_attention_sinks,
    validate_nonoverlapping_strides,
)
from piper_kernels.ops._linear.validation import validate_prepared_compatibility
from piper_kernels.weights._dispatch import QuantizedWeight

from ._sparse_validation import validate_attention_mode
from ._specs import (
    ACTIVATION_DTYPES,
    AttentionStream,
    PrimaryInput,
    ProjectedAttentionPlan,
    ResidualSpec,
    SparseSpec,
    StreamPlan,
    TransformSpec,
    WeightsSpec,
    is_strided_float,
    validate_weight,
)

_SUPPORTED_HEAD_DIMS = (64, 128, 256)


def _leaf_tensors(tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tensor._storage_tensors() if isinstance(tensor, QuantizedWeight) else (tensor,)


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively check whether two strided tensors may share overlapping storage."""
    return any(
        tensors_may_overlap(la, lb, conservative_under_compile=True)
        for la in _leaf_tensors(a)
        for lb in _leaf_tensors(b)
    )


def _validate_rope_pair(
    name: str,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    expected_seq: int | torch.SymInt,
    head_dim: int,
    device: torch.device,
    operator: str,
) -> None:
    if cos is None:
        return
    assert sin is not None
    if not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor):
        raise TypeError(f"{operator} {name} RoPE cos/sin must be torch.Tensor")
    if (
        cos.ndim != 2
        or cos.shape[0] != expected_seq
        or not is_strided_float(cos, device=device)
        or not is_strided_float(sin, device=device, shape=tuple(cos.shape), dtype=cos.dtype)
    ):
        raise ValueError(
            f"{operator} {name} RoPE cos/sin must be matching 2-D strided "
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
            f"{operator} {name} RoPE rotary_dim must be an even integer in "
            f"[2, {head_dim}], got {rotary_dim}"
        )


def _validate_input_norm(spec: Norm | None, primary: PrimaryInput, *, operator: str) -> Norm | None:
    if spec is None:
        return None
    if primary.prepared is not None:
        raise ValueError("Cannot combine PreparedActivation input with norm")
    resolved = validate_norm_instance(
        spec,
        operator=operator,
        arg_name="norm",
        allowed_names=("rms", "layer"),
        allow_gate=True,
        allow_modulation=True,
    )
    for field_name, tensor in resolved._iter_tensors(include_indices=True):
        if not isinstance(tensor, torch.Tensor) or isinstance(tensor, QuantizedWeight):
            raise TypeError(
                f"{operator} norm.{field_name} must be an unquantized torch.Tensor, "
                f"got {type(tensor).__name__}"
            )
    affine_ref = resolved._affine_ref
    if affine_ref is not None and affine_ref.ndim == 2:
        g, d = affine_ref.shape
        if g * d != primary.in_features:
            raise ValueError(
                f"{operator} 2-D grouped norm affine {tuple(affine_ref.shape)} "
                f"must satisfy G * D == in_features ({primary.in_features})"
            )
        if resolved._gate is not None:
            require_strided(resolved._gate, name="gate", allow_neg_conj=True)
            if tuple(resolved._gate.shape) != tuple(primary.ref_tensor.shape):
                raise ValueError(
                    f"gate shape {tuple(resolved._gate.shape)} must match x shape "
                    f"{tuple(primary.ref_tensor.shape)}"
                )
        val_x, val_norm = unflatten_grouped_in_row(primary.ref_tensor, resolved)
    else:
        val_x, val_norm = primary.ref_tensor, resolved
    validate_norm(val_x, val_norm, dtype=primary.dtype, operator=operator)
    return resolved


def _validate_side_norm(
    spec: Norm | None,
    *,
    name: str,
    head_dim: int,
    device: torch.device,
    operator: str,
) -> Norm | None:
    if spec is None:
        return None
    resolved = validate_norm_instance(
        spec,
        operator=operator,
        arg_name=name,
        allowed_names=("rms", "layer"),
        allow_gate=False,
        allow_modulation=False,
    )
    for field_name, tensor in resolved._iter_tensors(prefix=f"{name}."):
        if not is_strided_float(tensor, device=device, shape=(head_dim,)):
            raise ValueError(
                f"{operator} {field_name} must be a 1-D strided floating-point tensor "
                f"of length {head_dim} on {device}"
            )
    return resolved


def _validate_transform(  # noqa: PLR0913
    *,
    q_norm: Norm | None,
    k_norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    kv_cos: torch.Tensor | None,
    kv_sin: torch.Tensor | None,
    kv_input: torch.Tensor | None,
    seq_q: int | torch.SymInt,
    seq_kv: int | torch.SymInt,
    head_dim: int,
    device: torch.device,
    operator: str,
) -> TransformSpec:
    resolved_q = _validate_side_norm(
        q_norm, name="q_norm", head_dim=head_dim, device=device, operator=operator
    )
    resolved_k = _validate_side_norm(
        k_norm, name="k_norm", head_dim=head_dim, device=device, operator=operator
    )
    if (cos is None) != (sin is None):
        raise ValueError(f"{operator} cos and sin must both be provided or both None")
    if (kv_cos is None) != (kv_sin is None):
        raise ValueError(f"{operator} kv_cos and kv_sin must both be provided or both None")
    k_cos = (cos if kv_cos is None else kv_cos) if kv_input is None else kv_cos
    k_sin = (sin if kv_sin is None else kv_sin) if kv_input is None else kv_sin
    _validate_rope_pair(
        "Q", cos, sin, expected_seq=seq_q, head_dim=head_dim, device=device, operator=operator
    )
    _validate_rope_pair(
        "K", k_cos, k_sin, expected_seq=seq_kv, head_dim=head_dim, device=device, operator=operator
    )
    return TransformSpec(
        q_norm=resolved_q, k_norm=resolved_k, cos=cos, sin=sin, k_cos=k_cos, k_sin=k_sin
    )


def _parse_primary_input(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    *,
    allow_empty_seq: bool = False,
    operator: str = "projected_attention",
) -> PrimaryInput:
    if isinstance(input, PreparedActivation):
        if (
            len(input.leading_shape) != 2
            or not input.logical_dtype.is_floating_point
            or input.data.layout is not torch.strided
        ):
            raise ValueError(
                f"{operator} PreparedActivation input must be 3-D [B, S, H] "
                "with floating-point logical_dtype"
            )
        batch, seq_q = input.leading_shape
        primary = PrimaryInput(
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
                f"{operator} input must be a 3-D strided floating-point tensor [B, S, H] "
                "or PreparedActivation"
            )
        batch, seq_q, in_features = input.shape
        primary = PrimaryInput(
            prepared=None,
            ref_tensor=input,
            batch=batch,
            seq_q=seq_q,
            in_features=in_features,
            device=input.device,
            dtype=input.dtype,
        )
    min_seq = 0 if allow_empty_seq else 1
    if (isinstance(primary.batch, int) and primary.batch < 1) or (
        isinstance(primary.seq_q, int) and primary.seq_q < min_seq
    ):
        raise ValueError(
            f"{operator} batch must be positive and sequence length must be "
            f"{'nonnegative' if allow_empty_seq else 'positive'}"
        )
    if isinstance(primary.in_features, int) and primary.in_features < 1:
        raise ValueError(f"{operator} input feature width must be positive")
    return primary


def _validate_residual_gate(
    *,
    device: torch.device,
    dtype: torch.dtype,
    out_shape: tuple[int | torch.SymInt, int | torch.SymInt, int],
    gate: torch.Tensor | None,
    gate_indices: torch.Tensor | None,
    operator: str,
) -> None:
    if gate_indices is not None and gate is None:
        raise ValueError("residual_gate_indices requires residual_gate")
    if gate is None:
        return
    if not is_strided_float(gate, device=device):
        raise ValueError(
            f"{operator} residual_gate must be a strided floating-point tensor on {device}"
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


def _validate_out_storage(
    out: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    out_shape: tuple[int | torch.SymInt, int | torch.SymInt, int],
    operator: str,
) -> None:
    if not is_strided_float(out, device=device, shape=out_shape, dtype=dtype):
        raise ValueError(
            f"{operator} out must be a strided {dtype} tensor of shape {out_shape} on {device}"
        )
    require_strided(out, name=f"{operator} out", allow_neg_conj=False)
    if not torch.compiler.is_compiling():
        check_tensor_mutability(out, name="out")
        if not out.is_contiguous() and not any(
            isinstance(v, torch.SymInt) for v in (*out.shape, *out.stride())
        ):
            validate_nonoverlapping_strides(
                out,
                tuple(int(d) for d in out.shape),
                f"{operator} out must not use broadcast or self-overlapping strides",
            )


def _validate_residual_and_out(  # noqa: PLR0913
    *,
    device: torch.device,
    dtype: torch.dtype,
    out_shape: tuple[int | torch.SymInt, int | torch.SymInt, int],
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    primary_tensor: torch.Tensor,
    other_operands: tuple[torch.Tensor | None, ...],
    operator: str,
) -> ResidualSpec:
    if not isinstance(python_indexing, bool):
        raise TypeError(f"{operator} python_indexing must be boolean")
    if residual is None:
        if residual_gate is not None or residual_gate_indices is not None:
            raise ValueError("residual_gate and residual_gate_indices require residual")
    else:
        if not is_strided_float(residual, device=device, shape=out_shape, dtype=dtype):
            raise ValueError(
                f"{operator} residual must be a strided {dtype} tensor of shape "
                f"{out_shape} on {device}"
            )
        _validate_residual_gate(
            device=device,
            dtype=dtype,
            out_shape=out_shape,
            gate=residual_gate,
            gate_indices=residual_gate_indices,
            operator=operator,
        )
    out_aliases = False
    if out is not None:
        _validate_out_storage(
            out, device=device, dtype=dtype, out_shape=out_shape, operator=operator
        )
        out_aliases = (
            any(
                operand is not None and _tensors_may_overlap(out, operand)
                for operand in other_operands
            )
            or (
                _tensors_may_overlap(out, primary_tensor)
                and not is_aligned_inplace_pair(out, primary_tensor)
            )
            or (
                residual is not None
                and _tensors_may_overlap(out, residual)
                and not is_aligned_inplace_pair(out, residual)
            )
        )
    return ResidualSpec(
        residual=residual,
        gate=residual_gate,
        gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        out_aliases_operand=out_aliases,
    )


def _validate_kv_input(
    kv_input: torch.Tensor | None,
    primary_input: torch.Tensor | PreparedActivation,
    primary: PrimaryInput,
) -> tuple[torch.Tensor | PreparedActivation, int | torch.SymInt, int | torch.SymInt]:
    if kv_input is None:
        return primary_input, primary.seq_q, primary.in_features
    if (
        not is_strided_float(kv_input, device=primary.device, dtype=primary.dtype)
        or kv_input.ndim != 3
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


def _validate_attn_gate_weight(
    weights: WeightsSpec,
    *,
    attn_gate: torch.Tensor | None,
    in_features: int | torch.SymInt,
    dtype: torch.dtype,
    device: torch.device,
    q_heads: int,
    head_dim: int,
    operator: str,
) -> None:
    if attn_gate is not None and weights.attn_gate is not None:
        raise ValueError("Specify at most one of attn_gate or attn_gate_weight")
    if weights.attn_gate_bias is not None and weights.attn_gate is None:
        raise ValueError("attn_gate_bias requires attn_gate_weight")
    if weights.attn_gate is None:
        return
    ag_out = validate_weight(
        weights.attn_gate,
        weights.attn_gate_bias,
        name="attn_gate",
        expected_in=in_features,
        expected_dtype=dtype,
        device=device,
        operator=operator,
    )
    if ag_out not in (q_heads, q_heads * head_dim):
        raise ValueError(
            f"{operator} attn_gate_weight must produce {q_heads} (per-head) "
            f"or {q_heads * head_dim} (elementwise) features, got {ag_out}"
        )


@dataclass(frozen=True, slots=True)
class _ValidatedStreamCore:
    """Validated per-stream norm, weights, head counts, output width, and QK transform."""

    weights: WeightsSpec
    norm: Norm | None
    transform: TransformSpec
    q_heads: int
    kv_heads: int
    out_features: int


def _validate_stream_core(  # noqa: PLR0913
    primary: PrimaryInput,
    weights: WeightsSpec,
    *,
    kv_in_features: int | torch.SymInt,
    seq_kv: int | torch.SymInt,
    kv_input: torch.Tensor | None,
    norm: Norm | None,
    q_norm: Norm | None,
    k_norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    kv_cos: torch.Tensor | None,
    kv_sin: torch.Tensor | None,
    attn_gate: torch.Tensor | None,
    head_dim: int,
    operator: str,
    label: str,
) -> _ValidatedStreamCore:
    """Validate one stream's input norm, Q/K/V/O/gate weights, and QK norm/RoPE transforms."""
    device, dtype = primary.device, primary.dtype
    resolved_norm = _validate_input_norm(norm, primary, operator=operator)
    q_out = validate_weight(
        weights.q,
        weights.q_bias,
        name="q",
        expected_in=primary.in_features,
        expected_dtype=dtype,
        device=device,
        operator=operator,
    )
    k_out = validate_weight(
        weights.k,
        weights.k_bias,
        name="k",
        expected_in=kv_in_features,
        expected_dtype=dtype,
        device=device,
        operator=operator,
    )
    v_out = validate_weight(
        weights.v,
        weights.v_bias,
        name="v",
        expected_in=kv_in_features,
        expected_dtype=dtype,
        device=device,
        operator=operator,
    )
    if q_out % head_dim != 0 or k_out % head_dim != 0 or v_out != k_out:
        raise ValueError(
            f"{label} Q/K/V output widths ({q_out}/{k_out}/{v_out}) must be multiples "
            f"of head_dim={head_dim} with matching K/V widths"
        )
    q_heads, kv_heads = q_out // head_dim, k_out // head_dim
    if q_heads % kv_heads != 0:
        raise ValueError(f"{label} q_heads ({q_heads}) must be divisible by kv_heads ({kv_heads})")
    o_out = validate_weight(
        weights.o,
        weights.o_bias,
        name="o",
        expected_in=q_out,
        expected_dtype=dtype,
        device=device,
        operator=operator,
    )
    _validate_attn_gate_weight(
        weights,
        attn_gate=attn_gate,
        in_features=primary.in_features,
        dtype=dtype,
        device=device,
        q_heads=q_heads,
        head_dim=head_dim,
        operator=operator,
    )
    transform = _validate_transform(
        q_norm=q_norm,
        k_norm=k_norm,
        cos=cos,
        sin=sin,
        kv_cos=kv_cos,
        kv_sin=kv_sin,
        kv_input=kv_input,
        seq_q=primary.seq_q,
        seq_kv=seq_kv,
        head_dim=head_dim,
        device=device,
        operator=operator,
    )
    return _ValidatedStreamCore(
        weights=weights,
        norm=resolved_norm,
        transform=transform,
        q_heads=q_heads,
        kv_heads=kv_heads,
        out_features=o_out,
    )


def _validate_prepared_stream(
    prepared: PreparedActivation | None,
    weights: WeightsSpec,
    *,
    kv_is_primary: bool,
    coarse_gate_weight: torch.Tensor | None,
) -> None:
    if prepared is None:
        return
    primary_weights = [weights.q]
    if kv_is_primary:
        primary_weights.extend((weights.k, weights.v))
    if weights.attn_gate is not None:
        primary_weights.append(weights.attn_gate)
    if coarse_gate_weight is not None:
        primary_weights.append(coarse_gate_weight)
    for weight in primary_weights:
        validate_prepared_compatibility(prepared, weight)


def _validate_common_header(
    *,
    operator: str,
    dtype: torch.dtype,
    device: torch.device,
    head_dim: int,
    workspace_bytes: int | None,
    scale: float | None,
) -> float:
    if dtype not in ACTIVATION_DTYPES:
        raise ValueError(f"{operator} requires float16 or bfloat16, got {dtype}")
    if type(head_dim) is not int or head_dim not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(f"{operator} requires head_dim 64, 128, or 256, got {head_dim}")
    if device.type not in ("cuda", "meta"):
        raise ValueError(
            f"{operator} requires a supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )
    validate_workspace_bytes(workspace_bytes, operator=operator)
    return (
        head_dim**-0.5
        if scale is None
        else validate_positive_finite_float(scale, f"{operator} scale must be finite and positive")
    )


def _collect_stream_operands(
    primary: PrimaryInput,
    *,
    kv_input: torch.Tensor | None,
    weights: WeightsSpec,
    transform: TransformSpec,
    resolved_norm: Norm | None,
    extra: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor, tuple[torch.Tensor | None, ...]]:
    """Return ``(primary_tensor, stream_other_operands)`` for aliasing and autograd checks."""
    primary_tensor = primary.prepared.data if primary.prepared is not None else primary.ref_tensor
    prep_scale = primary.prepared.scale if primary.prepared is not None else None
    cross_kv = None if kv_input is primary_tensor else kv_input
    norm_tensors = (
        tuple(t for _, t in resolved_norm._iter_tensors(include_indices=True))
        if resolved_norm is not None
        else ()
    )
    return primary_tensor, (
        prep_scale,
        cross_kv,
        weights.q,
        weights.k,
        weights.v,
        weights.o,
        weights.attn_gate,
        weights.q_bias,
        weights.k_bias,
        weights.v_bias,
        weights.o_bias,
        weights.attn_gate_bias,
        *norm_tensors,
        *(t for _, t in (transform.q_norm._iter_tensors() if transform.q_norm is not None else ())),
        *(t for _, t in (transform.k_norm._iter_tensors() if transform.k_norm is not None else ())),
        transform.cos,
        transform.sin,
        transform.k_cos,
        transform.k_sin,
        *extra,
    )


def _parse_streams(
    streams: Sequence[AttentionStream],
    *,
    allow_empty_streams: bool,
    operator: str,
) -> tuple[tuple[PrimaryInput, ...], tuple[bool, ...], int | torch.SymInt]:
    if isinstance(streams, (str, bytes)) or not isinstance(streams, Sequence):
        raise TypeError(f"{operator} streams must be a sequence of AttentionStream")
    if len(streams) == 0:
        raise ValueError(f"{operator} requires at least one AttentionStream")
    for idx, stream in enumerate(streams):
        if not isinstance(stream, AttentionStream):
            raise TypeError(
                f"{operator} streams[{idx}] must be AttentionStream, got {type(stream).__name__}"
            )
    primaries = tuple(
        _parse_primary_input(s.input, allow_empty_seq=allow_empty_streams, operator=operator)
        for s in streams
    )
    batch, device, dtype = primaries[0].batch, primaries[0].device, primaries[0].dtype
    for idx, p in enumerate(primaries[1:], start=1):
        if p.batch != batch or p.device != device or p.dtype is not dtype:
            raise ValueError(
                f"{operator} streams[{idx}] must match stream 0 batch ({batch}), "
                f"device ({device}), and dtype ({dtype})"
            )
    is_empty = (
        tuple(bool(statically_known_true(p.seq_q == 0)) for p in primaries)
        if allow_empty_streams
        else (False,) * len(primaries)
    )
    if all(is_empty):
        raise ValueError(f"{operator} requires at least one nonempty stream")
    if len(primaries) == 1:
        return primaries, is_empty, primaries[0].seq_q
    total_seq: int | torch.SymInt = 0
    for p, empty in zip(primaries, is_empty, strict=True):
        if not empty:
            total_seq = total_seq + p.seq_q
    return primaries, is_empty, total_seq


def _validate_residuals_and_autograd(
    streams: Sequence[AttentionStream],
    primaries: Sequence[PrimaryInput],
    cores: Sequence[_ValidatedStreamCore],
    per_stream_ops: Sequence[tuple[torch.Tensor, tuple[torch.Tensor | None, ...]]],
    shared_operands: tuple[torch.Tensor | None, ...],
    *,
    batch: int | torch.SymInt,
    device: torch.device,
    dtype: torch.dtype,
    operator: str,
) -> list[ResidualSpec]:
    residual_specs: list[ResidualSpec] = []
    for idx, (s, p, core) in enumerate(zip(streams, primaries, cores, strict=True)):
        own_primary, own_other = per_stream_ops[idx]
        cross_operands: list[torch.Tensor | None] = [*shared_operands, *own_other]
        for other_idx, other_s in enumerate(streams):
            if other_idx == idx:
                continue
            other_primary, other_ops = per_stream_ops[other_idx]
            cross_operands.append(other_primary)
            cross_operands.extend(other_ops)
            if other_s.residual is not None:
                cross_operands.append(other_s.residual)
        residual_specs.append(
            _validate_residual_and_out(
                device=device,
                dtype=dtype,
                out_shape=(batch, p.seq_q, core.out_features),
                residual=s.residual,
                residual_gate=s.residual_gate,
                residual_gate_indices=s.residual_gate_indices,
                python_indexing=s.python_indexing,
                out=s.out,
                primary_tensor=own_primary,
                other_operands=tuple(cross_operands),
                operator=operator,
            )
        )
    for i, s_i in enumerate(streams):
        if s_i.out is None:
            continue
        for j in range(i + 1, len(streams)):
            s_j = streams[j]
            if s_j.out is None:
                continue
            same_nonempty = s_i.out is s_j.out and not statically_known_true(s_i.out.numel() == 0)
            if same_nonempty or tensors_may_overlap(
                s_i.out, s_j.out, conservative_under_compile=False
            ):
                raise ValueError(f"{operator} stream out buffers must not overlap")
    all_tensors: list[torch.Tensor | None] = [*shared_operands]
    for (p_tensor, ops_t), s in zip(per_stream_ops, streams, strict=True):
        all_tensors.append(p_tensor)
        all_tensors.extend(ops_t)
        all_tensors.extend((s.residual, s.out))
    reject_autograd(*all_tensors, operator=operator)
    return residual_specs


def validate_projected_attention(  # noqa: PLR0913
    streams: Sequence[AttentionStream],
    sparse_spec: SparseSpec,
    *,
    head_dim: int,
    scale: float | None,
    workspace_bytes: int | None,
    sinks: torch.Tensor | None,
    operator: str = "projected_attention",
    allow_empty_streams: bool = False,
    kv_input: torch.Tensor | None = None,
    kv_cos: torch.Tensor | None = None,
    kv_sin: torch.Tensor | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
) -> ProjectedAttentionPlan:
    """Validate single- or multi-stream operands and return a :class:`ProjectedAttentionPlan`."""
    primaries, is_empty, total_seq_q = _parse_streams(
        streams, allow_empty_streams=allow_empty_streams, operator=operator
    )
    batch, device, dtype = primaries[0].batch, primaries[0].device, primaries[0].dtype
    eff_scale = _validate_common_header(
        operator=operator,
        dtype=dtype,
        device=device,
        head_dim=head_dim,
        workspace_bytes=workspace_bytes,
        scale=scale,
    )
    if kv_input is not None:
        kv_source0, seq_kv0, kv_in0 = _validate_kv_input(kv_input, streams[0].input, primaries[0])
        kv_sources: tuple[torch.Tensor | PreparedActivation, ...] = (kv_source0,)
        seq_kvs: tuple[int | torch.SymInt, ...] = (seq_kv0,)
        kv_ins: tuple[int | torch.SymInt, ...] = (kv_in0,)
        kv_is_primaries = (False,)
        total_seq_kv: int | torch.SymInt = seq_kv0
    else:
        kv_sources = tuple(s.input for s in streams)
        seq_kvs = tuple(p.seq_q for p in primaries)
        kv_ins = tuple(p.in_features for p in primaries)
        kv_is_primaries = (True,) * len(streams)
        total_seq_kv = total_seq_q

    cores: list[_ValidatedStreamCore] = []
    for idx, (s, p, seq_kv, kv_in) in enumerate(
        zip(streams, primaries, seq_kvs, kv_ins, strict=True)
    ):
        w = WeightsSpec(
            s.q_weight,
            s.k_weight,
            s.v_weight,
            s.o_weight,
            s.q_bias,
            s.k_bias,
            s.v_bias,
            s.o_bias,
            s.attn_gate_weight,
            s.attn_gate_bias,
        )
        core = _validate_stream_core(
            p,
            w,
            kv_in_features=kv_in,
            seq_kv=seq_kv,
            kv_input=kv_input if idx == 0 else None,
            norm=s.norm,
            q_norm=s.q_norm,
            k_norm=s.k_norm,
            cos=s.cos,
            sin=s.sin,
            kv_cos=kv_cos if idx == 0 else None,
            kv_sin=kv_sin if idx == 0 else None,
            attn_gate=s.attn_gate,
            head_dim=head_dim,
            operator=operator,
            label=f"{operator} streams[{idx}]" if allow_empty_streams else operator,
        )
        if cores and (core.q_heads != cores[0].q_heads or core.kv_heads != cores[0].kv_heads):
            raise ValueError(
                f"{operator} streams[{idx}] head counts ({core.q_heads}/{core.kv_heads}) "
                f"must match stream 0 ({cores[0].q_heads}/{cores[0].kv_heads})"
            )
        cores.append(core)
    q_heads, kv_heads = cores[0].q_heads, cores[0].kv_heads

    validate_attention_mode(
        sparse_spec,
        streams=streams,
        primaries=primaries,
        is_empty=is_empty,
        total_seq_q=total_seq_q,
        total_seq_kv=total_seq_kv,
        q_heads=q_heads,
        head_dim=head_dim,
        operator=operator,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        kv_input=kv_input,
        kv_cos=kv_cos,
    )
    validate_attention_sinks(operator, sinks, heads=q_heads, device=device, check_autograd=False)

    per_stream_ops: list[tuple[torch.Tensor, tuple[torch.Tensor | None, ...]]] = []
    for idx, (s, p, core, kv_is_prim) in enumerate(
        zip(streams, primaries, cores, kv_is_primaries, strict=True)
    ):
        validate_attention_gate(
            operator,
            s.attn_gate,
            batch=batch,
            sequence=p.seq_q,
            heads=q_heads,
            head_dim=head_dim,
            device=device,
            check_autograd=False,
        )
        _validate_prepared_stream(
            p.prepared,
            core.weights,
            kv_is_primary=kv_is_prim,
            coarse_gate_weight=s.coarse_gate_weight,
        )
        per_stream_ops.append(
            _collect_stream_operands(
                p,
                kv_input=kv_input if idx == 0 else None,
                weights=core.weights,
                transform=core.transform,
                resolved_norm=core.norm,
                extra=(
                    s.coarse_gate,
                    s.coarse_gate_weight,
                    s.coarse_gate_bias,
                    s.attn_gate,
                    s.residual_gate,
                    s.residual_gate_indices,
                ),
            )
        )

    shared_operands = (
        sparse_spec.block_lengths,
        sparse_spec.force_block_indices,
        sparse_spec.force_block_counts,
        sinks,
    )
    residual_specs = _validate_residuals_and_autograd(
        streams,
        primaries,
        cores,
        per_stream_ops,
        shared_operands,
        batch=batch,
        device=device,
        dtype=dtype,
        operator=operator,
    )
    is_meta_or_fake = device.type == "meta" or (
        not torch.compiler.is_compiling() and in_fake_mode(tuple(p.ref_tensor for p in primaries))
    )

    running_blocks: int | torch.SymInt = 0
    stream_plans: list[StreamPlan] = []
    for s, p, kv_src, seq_kv, kv_is_prim, core, res_spec, empty in zip(
        streams,
        primaries,
        kv_sources,
        seq_kvs,
        kv_is_primaries,
        cores,
        residual_specs,
        is_empty,
        strict=True,
    ):
        block_offset: int | torch.SymInt = 0 if empty else running_blocks
        if not empty and len(streams) > 1:
            running_blocks = running_blocks + (p.seq_q + 63) // 64
        stream_plans.append(
            StreamPlan(
                source=s.input,
                kv_source=kv_src,
                kv_is_primary=kv_is_prim,
                seq_q=p.seq_q,
                seq_kv=seq_kv,
                in_features=p.in_features,
                out_features=core.out_features,
                weights=core.weights,
                transform=core.transform,
                norm=core.norm,
                attn_gate=s.attn_gate,
                coarse_gate=s.coarse_gate,
                coarse_gate_weight=s.coarse_gate_weight,
                coarse_gate_bias=s.coarse_gate_bias,
                residual=res_spec,
                block_offset=block_offset,
                is_empty=empty,
            )
        )
    return ProjectedAttentionPlan(
        batch=batch,
        total_seq_q=total_seq_q,
        total_seq_kv=total_seq_kv,
        device=device,
        dtype=dtype,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        eff_scale=eff_scale,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        workspace_bytes=workspace_bytes,
        sparse=sparse_spec,
        sinks=sinks,
        streams=tuple(stream_plans),
        is_meta_or_fake=is_meta_or_fake,
    )


__all__ = [
    "AttentionStream",
    "ProjectedAttentionPlan",
    "SparseSpec",
    "StreamPlan",
    "WeightsSpec",
    "validate_projected_attention",
]
