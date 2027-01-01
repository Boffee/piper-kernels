"""Pure-Python operand, transform, residual, and plan validation for ``projected_attention``."""

from __future__ import annotations

from typing import cast

import torch
from torch.autograd import forward_ad

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.validation import (
    Norm,
    unflatten_grouped_in_row,
    validate_norm,
    validate_norm_instance,
)
from piper_kernels._validation import (
    in_fake_mode,
    require_strided,
    tensors_may_overlap,
    validate_positive_finite_float,
    validate_workspace_bytes,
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
from piper_kernels.weights._dispatch import QuantizedWeight

from ._sparse_validation import validate_attention_mode
from ._specs import (
    ACTIVATION_DTYPES,
    PrimaryInput,
    ProjectedAttentionBackend,
    ProjectedAttentionPlan,
    ResidualSpec,
    ResolvedAttentionBackend,
    SparseSpec,
    TransformSpec,
    WeightsSpec,
    is_positive_int,
    is_strided_float,
    validate_weight,
)

_SDPA_SINK_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _leaf_tensors(tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if isinstance(tensor, QuantizedWeight):
        return tensor._storage_tensors()
    return (tensor,)


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively check whether two strided tensors may share overlapping storage."""
    return any(
        tensors_may_overlap(la, lb, conservative_under_compile=True)
        for la in _leaf_tensors(a)
        for lb in _leaf_tensors(b)
    )


def _has_active_autograd(tensors: tuple[object, ...]) -> bool:
    has_reverse = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in tensors
    )
    if has_reverse:
        return True
    return any(
        isinstance(t, torch.Tensor) and forward_ad.unpack_dual(t).tangent is not None
        for t in tensors
    )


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


def _validate_input_norm(
    spec: Norm | None,
    primary: PrimaryInput,
) -> tuple[Norm | None, bool]:
    if spec is None:
        return None, False
    if primary.prepared is not None:
        raise ValueError("Cannot combine PreparedActivation input with norm")
    resolved = validate_norm_instance(
        spec,
        operator="projected_attention",
        arg_name="norm",
        allowed_names=("rms", "layer"),
        allow_gate=True,
        allow_modulation=True,
    )
    for field_name, tensor in resolved._iter_tensors(include_indices=True):
        if not isinstance(tensor, torch.Tensor) or isinstance(tensor, QuantizedWeight):
            raise TypeError(
                f"projected_attention norm.{field_name} must be an unquantized torch.Tensor, "
                f"got {type(tensor).__name__}"
            )
    affine_ref = resolved._affine_ref
    grouped_in_row = False
    if affine_ref is not None and affine_ref.ndim == 2:
        g, d = affine_ref.shape
        if g * d != primary.in_features:
            raise ValueError(
                f"projected_attention 2-D grouped norm affine {tuple(affine_ref.shape)} "
                f"must satisfy G * D == in_features ({primary.in_features})"
            )
        grouped_in_row = True
        norm_gate = resolved._gate
        if norm_gate is not None:
            require_strided(norm_gate, name="gate", allow_neg_conj=True)
            if tuple(norm_gate.shape) != tuple(primary.ref_tensor.shape):
                raise ValueError(
                    f"gate shape {tuple(norm_gate.shape)} must match x shape "
                    f"{tuple(primary.ref_tensor.shape)}"
                )
        val_x, val_norm = unflatten_grouped_in_row(primary.ref_tensor, resolved)
    else:
        val_x, val_norm = primary.ref_tensor, resolved
    validate_norm(val_x, val_norm, dtype=primary.dtype, operator="projected_attention")
    return resolved, grouped_in_row


def _validate_side_norm(
    spec: Norm | None,
    *,
    name: str,
    head_dim: int,
    device: torch.device,
) -> Norm | None:
    if spec is None:
        return None
    resolved = validate_norm_instance(
        spec,
        operator="projected_attention",
        arg_name=name,
        allowed_names=("rms", "layer"),
        allow_gate=False,
        allow_modulation=False,
    )
    for field_name, tensor in resolved._iter_tensors(prefix=f"{name}."):
        if not is_strided_float(tensor, device=device, shape=(head_dim,)):
            raise ValueError(
                f"projected_attention {field_name} must be a 1-D strided floating-point tensor "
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
) -> TransformSpec:
    resolved_q = _validate_side_norm(q_norm, name="q_norm", head_dim=head_dim, device=device)
    resolved_k = _validate_side_norm(k_norm, name="k_norm", head_dim=head_dim, device=device)
    if (cos is None) != (sin is None):
        raise ValueError("projected_attention cos and sin must both be provided or both None")
    if (kv_cos is None) != (kv_sin is None):
        raise ValueError("projected_attention kv_cos and kv_sin must both be provided or both None")
    k_cos = (cos if kv_cos is None else kv_cos) if kv_input is None else kv_cos
    k_sin = (sin if kv_sin is None else kv_sin) if kv_input is None else kv_sin
    _validate_rope_pair("Q", cos, sin, expected_seq=seq_q, head_dim=head_dim, device=device)
    _validate_rope_pair("K", k_cos, k_sin, expected_seq=seq_kv, head_dim=head_dim, device=device)
    return TransformSpec(
        q_norm=resolved_q,
        k_norm=resolved_k,
        cos=cos,
        sin=sin,
        k_cos=k_cos,
        k_sin=k_sin,
    )


def _parse_primary_input(input: torch.Tensor | PreparedActivation) -> PrimaryInput:  # noqa: A002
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
                "projected_attention input must be a 3-D strided floating-point tensor [B, S, H] "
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
    if (isinstance(primary.batch, int) and primary.batch < 1) or (
        isinstance(primary.seq_q, int) and primary.seq_q < 1
    ):
        raise ValueError("projected_attention batch and sequence length must be positive")
    if isinstance(primary.in_features, int) and primary.in_features < 1:
        raise ValueError("projected_attention input feature width must be positive")
    return primary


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
    if not is_strided_float(gate, device=device):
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
        if not is_strided_float(residual, device=device, shape=out_shape, dtype=dtype):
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
    out_aliases_residual = False
    if out is not None:
        if not is_strided_float(out, device=device, shape=out_shape, dtype=dtype):
            raise ValueError(
                f"projected_attention out must be a strided {dtype} tensor of shape "
                f"{out_shape} on {device}"
            )
        if _has_active_autograd((*non_residual_operands, residual, out)):
            raise RuntimeError("projected_attention(..., out=...) does not support autograd")
        out_aliases = any(
            operand is not None and _tensors_may_overlap(out, operand)
            for operand in non_residual_operands
        )
        out_aliases_residual = (
            residual is not None and out is not residual and _tensors_may_overlap(out, residual)
        )
    return ResidualSpec(
        residual=residual,
        gate=residual_gate,
        gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        out_aliases_operand=out_aliases,
        out_aliases_residual=out_aliases_residual,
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
) -> bool:
    if attn_gate is not None and weights.attn_gate is not None:
        raise ValueError("Specify at most one of attn_gate or attn_gate_weight")
    if weights.attn_gate_bias is not None and weights.attn_gate is None:
        raise ValueError("attn_gate_bias requires attn_gate_weight")
    if weights.attn_gate is None:
        return False
    ag_out, ag_quant = validate_weight(
        weights.attn_gate,
        weights.attn_gate_bias,
        name="attn_gate",
        expected_in=in_features,
        expected_dtype=dtype,
        device=device,
    )
    if ag_out not in (q_heads, q_heads * head_dim):
        raise ValueError(
            f"projected_attention attn_gate_weight must produce {q_heads} (per-head) "
            f"or {q_heads * head_dim} (elementwise) features, got {ag_out}"
        )
    return ag_quant


def validate_projected_attention(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    weights: WeightsSpec,
    sparse_spec: SparseSpec,
    *,
    head_dim: int,
    kv_input: torch.Tensor | None,
    norm: Norm | None = None,
    q_norm: Norm | None,
    k_norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    kv_cos: torch.Tensor | None,
    kv_sin: torch.Tensor | None,
    scale: float | None,
    attention: ProjectedAttentionBackend,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    workspace_bytes: int | None,
    sinks: torch.Tensor | None,
    attn_gate: torch.Tensor | None,
) -> ProjectedAttentionPlan:
    """Validate all operands and return an immutable :class:`ProjectedAttentionPlan`."""
    primary = _parse_primary_input(input)
    prepared = primary.prepared
    batch, seq_q, in_features = primary.batch, primary.seq_q, primary.in_features
    input_device, input_dtype = primary.device, primary.dtype

    if not is_positive_int(head_dim):
        raise ValueError(f"projected_attention head_dim must be a positive integer, got {head_dim}")
    validate_workspace_bytes(workspace_bytes, operator="projected_attention")

    resolved_norm, norm_grouped_in_row = _validate_input_norm(norm, primary)
    kv_is_primary = kv_input is None
    kv_source, seq_kv, kv_in_features = _validate_kv_input(kv_input, input, primary)

    q_out, q_quant = validate_weight(
        weights.q,
        weights.q_bias,
        name="q",
        expected_in=in_features,
        expected_dtype=input_dtype,
        device=input_device,
    )
    k_out, k_quant = validate_weight(
        weights.k,
        weights.k_bias,
        name="k",
        expected_in=kv_in_features,
        expected_dtype=input_dtype,
        device=input_device,
    )
    v_out, v_quant = validate_weight(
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
    o_out, o_quant = validate_weight(
        weights.o,
        weights.o_bias,
        name="o",
        expected_in=q_out,
        expected_dtype=input_dtype,
        device=input_device,
    )
    ag_quant = _validate_attn_gate_weight(
        weights,
        attn_gate=attn_gate,
        in_features=in_features,
        dtype=input_dtype,
        device=input_device,
        q_heads=q_heads,
        head_dim=head_dim,
    )

    eff_scale = (
        head_dim**-0.5
        if scale is None
        else validate_positive_finite_float(
            scale, "projected_attention scale must be finite and positive"
        )
    )
    transform = _validate_transform(
        q_norm=q_norm,
        k_norm=k_norm,
        cos=cos,
        sin=sin,
        kv_cos=kv_cos,
        kv_sin=kv_sin,
        kv_input=kv_input,
        seq_q=seq_q,
        seq_kv=seq_kv,
        head_dim=head_dim,
        device=input_device,
    )

    input_operands: tuple[torch.Tensor | None, ...] = (
        (prepared.data, prepared.scale) if prepared is not None else (cast(torch.Tensor, input),)
    )
    norm_all_tensors = (
        tuple(t for _, t in resolved_norm._iter_tensors(include_indices=True))
        if resolved_norm is not None
        else ()
    )
    norm_diff_tensors = (
        tuple(t for _, t in resolved_norm._iter_tensors()) if resolved_norm is not None else ()
    )
    shared_operands: tuple[torch.Tensor | None, ...] = (
        *input_operands,
        kv_input,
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
        *(t for _, t in (transform.q_norm._iter_tensors() if transform.q_norm is not None else ())),
        *(t for _, t in (transform.k_norm._iter_tensors() if transform.k_norm is not None else ())),
        cos,
        sin,
        kv_cos,
        kv_sin,
        sparse_spec.coarse_gate,
        sparse_spec.coarse_gate_weight,
        sparse_spec.coarse_gate_bias,
        sinks,
        attn_gate,
        residual_gate,
    )
    has_grad = _has_active_autograd((*shared_operands, *norm_diff_tensors, residual))

    requested_attention, resolved_attention, cg_quant = validate_attention_mode(
        sparse_spec,
        attention=attention,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        primary=primary,
        kv_input=kv_input,
        kv_cos=kv_cos,
        q_heads=q_heads,
        head_dim=head_dim,
        seq_kv=seq_kv,
        has_grad=has_grad,
    )
    allowed_extra_dtypes = (
        _SDPA_SINK_DTYPES
        if resolved_attention == "sdpa" and sparse_spec.config is None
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

    has_quantized_weight = q_quant or k_quant or v_quant or o_quant or ag_quant or cg_quant
    if has_quantized_weight and input_device.type not in ("cuda", "meta"):
        raise ValueError(
            "Quantized projected_attention requires a supported CUDA or ROCm GPU, "
            f"got {input_device}"
        )
    primary_weights: list[torch.Tensor] = [weights.q]
    if kv_is_primary:
        primary_weights.extend((weights.k, weights.v))
    if weights.attn_gate is not None:
        primary_weights.append(weights.attn_gate)
    if sparse_spec.coarse_gate_weight is not None:
        primary_weights.append(sparse_spec.coarse_gate_weight)
    if prepared is not None:
        for weight in primary_weights:
            validate_prepared_compatibility(prepared, weight)

    non_residual_operands: tuple[torch.Tensor | None, ...] = (
        *shared_operands,
        *norm_all_tensors,
        sparse_spec.block_lengths,
        sparse_spec.force_block_indices,
        sparse_spec.force_block_counts,
        residual_gate_indices,
    )
    if has_grad and (
        has_quantized_weight or sparse_spec.config is not None or resolved_attention == "piper"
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
    is_meta_or_fake = input_device.type == "meta" or (
        not torch.compiler.is_compiling() and in_fake_mode((primary.ref_tensor,))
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
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        workspace_bytes=workspace_bytes,
        has_quantized_weight=has_quantized_weight,
        kv_source=kv_source,
        kv_is_primary=kv_is_primary,
        weights=weights,
        transform=transform,
        sparse=sparse_spec,
        residual=residual_spec,
        sinks=sinks,
        attn_gate=attn_gate,
        requested_attention=requested_attention,
        norm=resolved_norm,
        norm_grouped_in_row=norm_grouped_in_row,
        requires_grad=has_grad,
        is_meta_or_fake=is_meta_or_fake,
    )


__all__ = [
    "ACTIVATION_DTYPES",
    "ProjectedAttentionBackend",
    "ProjectedAttentionPlan",
    "ResolvedAttentionBackend",
    "SparseSpec",
    "WeightsSpec",
    "is_convrot_int8",
    "is_convrot_trellis",
    "validate_projected_attention",
]
