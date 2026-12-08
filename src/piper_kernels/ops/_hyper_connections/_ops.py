"""Boundary validation and dispatch for Hyper-Connections stream operators."""

from __future__ import annotations

from typing import overload

import torch
from torch._guards import detect_fake_mode

from piper_kernels._rms_norm import ResidualScaleMode, rms_norm_impl
from piper_kernels._rms_norm.reference import apply_residual_combine_reference
from piper_kernels._triton import runtime
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from . import triton as hc_triton
from .kernels import hc_prepare as hc_prepare_kernels
from .kernels import hc_prepare_int8 as hc_prepare_int8_kernels
from .reference import (
    HCActivation,
    hc_gate_mix_reference,
    hc_prepare_reference,
    mhc_combine_reference,
    mhc_prepare_reference,
)
from .validation import (
    HcPrepareSpec,
    validate_hc_gate_mix,
    validate_hc_prepare,
    validate_mhc_combine,
    validate_mhc_prepare,
)


def _resolve_neg_conj(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return torch.resolve_neg(torch.resolve_conj(tensor))


def _check_runtime_mode(
    device: torch.device,
    all_tensors: tuple[torch.Tensor, ...],
    *,
    op_name: str,
    needs_grad: bool,
) -> tuple[bool, bool]:
    """Validate GPU backend support and return ``(is_compiling, can_use_triton_base)``."""
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode(all_tensors) is not None)
    if (
        device.type == "cuda"
        and not is_compiling
        and not is_standalone_fake
        and not needs_grad
        and not runtime.supports_device(device)
    ):
        raise ValueError(f"{op_name} requires a supported CUDA or ROCm GPU, got {device}")
    can_triton = (device.type == "cuda") and (not needs_grad) and (not is_standalone_fake)
    if can_triton and not is_compiling:
        can_triton = not any(t.is_neg() or t.is_conj() for t in all_tensors)
    return is_compiling, can_triton


def hc_gate_mix(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute FP32-accumulated ``(sigmoid(gate) * x).mean(dim=-2)`` over Hyper-Connection streams.

    Args:
        gate: Gate logits of shape ``[..., num_groups, hidden_dim]`` or flattened
            ``[..., num_groups * hidden_dim]`` on ``x.device`` with dtype matching ``x``
            or ``float32``.
        x: Stream activations (typically grouped-normed hidden states) of shape
            ``[..., num_groups, hidden_dim]`` in ``float16``, ``bfloat16``, or ``float32``
            with ``num_groups >= 1``.

    Returns:
        Mixed activations of shape ``[..., hidden_dim]`` in ``x.dtype``. Runs a single
        fused Triton kernel on supported GPUs (eager, CUDA Graph, and ``torch.compile``),
        with GPU PyTorch fallback for autograd and non-Triton layouts.
    """
    validate_hc_gate_mix(gate, x)
    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"hc_gate_mix requires a supported CUDA or ROCm GPU, got {x.device}")
    out_shape = (*x.shape[:-2], x.shape[-1])
    all_tensors = (gate, x)
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
    if (x.device.type == "meta" or x.numel() == 0) and not needs_grad:
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)
    is_compiling, can_triton = _check_runtime_mode(
        x.device, all_tensors, op_name="hc_gate_mix", needs_grad=needs_grad
    )
    if can_triton and hc_triton.can_launch_hc_gate_mix(gate, x):
        if is_compiling:
            x = torch.resolve_neg(torch.resolve_conj(x))
            gate = torch.resolve_neg(torch.resolve_conj(gate))
        return hc_triton.hc_gate_mix_triton(gate, x)
    return hc_gate_mix_reference(gate, x)


def _collect_quant_check_tensors(  # noqa: PLR0913
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
    residual_aux: torch.Tensor | None,
    residual_aux_gate: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    tensors: list[torch.Tensor] = [
        x,
        down_weight.qdata,
        down_weight.scale,
        up_weight.qdata,
        up_weight.scale,
    ]
    for scale in (down_weight.act_per_tensor_scale, up_weight.act_per_tensor_scale):
        if scale is not None:
            tensors.append(scale)
    if isinstance(inject_weight, ConvRotInt8Tensor):
        tensors.extend((inject_weight.qdata, inject_weight.scale))
        if inject_weight.act_per_tensor_scale is not None:
            tensors.append(inject_weight.act_per_tensor_scale)
    elif inject_weight is not None:
        tensors.append(inject_weight)
    tensors.extend(
        t
        for t in (
            down_bias,
            up_bias,
            inject_bias,
            residual,
            residual_scale,
            residual_aux,
            residual_aux_gate,
            norm_weight,
        )
        if t is not None
    )
    return tuple(tensors)


def _apply_hc_prologue_standalone(
    x: torch.Tensor,
    *,
    spec: HcPrepareSpec,
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
    residual_scale_mode: ResidualScaleMode,
    residual_aux: torch.Tensor | None,
    residual_aux_gate: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Materialize ``residual`` / ``rms_norm`` prologue outside fused ConvRot INT8 Stage 1."""
    if spec.has_norm:
        return rms_norm_impl(
            x,
            norm_weight,
            eps=spec.norm_eps,
            weight_offset=spec.norm_weight_offset,
            residual=residual,
            residual_scale=residual_scale,
            residual_scale_mode=residual_scale_mode,
            residual_aux=residual_aux,
            residual_aux_gate=residual_aux_gate,
        )
    assert residual is not None
    if residual.device.type == "meta" or residual.numel() == 0:
        return residual
    apply_residual_combine_reference(
        x,
        residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
    )
    return residual


def _hc_gate_mix_safe(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if hc_triton.can_launch_hc_gate_mix(gate, x):
        return hc_triton.hc_gate_mix_triton(gate, x)
    return hc_gate_mix_reference(gate, x)


def _hc_prepare_convrot_int8(  # noqa: PLR0913
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    spec: HcPrepareSpec,
    activation: HCActivation,
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
    residual_scale_mode: ResidualScaleMode,
    residual_aux: torch.Tensor | None,
    residual_aux_gate: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    stream_source = residual if (residual is not None and residual_scale is not None) else x
    leading = stream_source.shape[:-2]
    num_streams, hidden_dim = stream_source.shape[-2], stream_source.shape[-1]
    if stream_source.device.type == "meta" or stream_source.numel() == 0:
        branch_empty = torch.empty((*leading, hidden_dim), dtype=x.dtype, device=x.device)
        if inject_weight is None:
            return branch_empty
        return (
            branch_empty,
            torch.empty((*leading, num_streams), dtype=x.dtype, device=x.device),
        )
    all_tensors = _collect_quant_check_tensors(
        x,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        residual=residual,
        residual_scale=residual_scale,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
        norm_weight=norm_weight,
    )
    is_compiling, can_triton = _check_runtime_mode(
        x.device, all_tensors, op_name="hc_prepare", needs_grad=False
    )
    if can_triton:
        if is_compiling:
            x = torch.resolve_neg(torch.resolve_conj(x))
            down_bias = _resolve_neg_conj(down_bias)
            up_bias = _resolve_neg_conj(up_bias)
            inject_bias = _resolve_neg_conj(inject_bias)
            residual_scale = _resolve_neg_conj(residual_scale)
            residual_aux = _resolve_neg_conj(residual_aux)
            residual_aux_gate = _resolve_neg_conj(residual_aux_gate)
            norm_weight = _resolve_neg_conj(norm_weight)
            if inject_weight is not None and not isinstance(inject_weight, ConvRotInt8Tensor):
                inject_weight = torch.resolve_neg(torch.resolve_conj(inject_weight))
        return hc_prepare_int8_kernels.hc_prepare_int8_triton(
            x,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            use_silu=spec.use_silu,
            gate_mix_fn=_hc_gate_mix_safe,
            residual=residual,
            residual_scale=residual_scale,
            residual_scale_mode=residual_scale_mode,
            residual_aux=residual_aux,
            residual_aux_gate=residual_aux_gate,
            norm_weight=norm_weight,
            has_norm=spec.has_norm,
            norm_eps=spec.norm_eps,
            norm_weight_offset=spec.norm_weight_offset,
            standalone_prologue_fn=lambda: _apply_hc_prologue_standalone(
                x,
                spec=spec,
                residual=residual,
                residual_scale=residual_scale,
                residual_scale_mode=residual_scale_mode,
                residual_aux=residual_aux,
                residual_aux_gate=residual_aux_gate,
                norm_weight=norm_weight,
            ),
        )
    return hc_prepare_reference(
        x,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        activation=activation,
        residual=residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
        norm_weight=norm_weight,
        norm_eps=spec.norm_eps if spec.has_norm else None,
        norm_weight_offset=spec.norm_weight_offset if spec.has_norm else None,
    )


@overload
def hc_prepare(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: None = None,
    inject_bias: None = None,
    activation: HCActivation = "silu",
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
) -> torch.Tensor: ...


@overload
def hc_prepare(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: torch.Tensor,
    inject_bias: torch.Tensor | None = None,
    activation: HCActivation = "silu",
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def hc_prepare(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: torch.Tensor | None = None,
    inject_bias: torch.Tensor | None = None,
    activation: HCActivation = "silu",
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def hc_prepare(  # noqa: PLR0913
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: torch.Tensor | None = None,
    inject_bias: torch.Tensor | None = None,
    activation: HCActivation = "silu",
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute fused low-rank gated Hyper-Connections stream mixing (and optional write gates).

    Given multi-stream activations ``x`` of shape ``[..., G, H]`` (or previous branch
    outputs ``[..., H]`` together with in-place multi-stream ``residual`` ``[..., G, H]``
    and ``residual_scale`` ``[..., G]``), optionally updates ``residual`` in place and
    applies per-stream RMSNorm (matching :func:`~piper_kernels.ops.rms_norm`), then
    computes ``gate = act(x_flat @ down_weight^T + down_bias) @ up_weight^T + up_bias``
    and collapses streams via ``(sigmoid(gate) * x_streams).mean(dim=-2)`` without
    materializing the ``[..., G * H]`` gate tensor on decode and small-batch paths. When
    ``inject_weight`` is provided, fuses ``x_flat @ inject_weight^T + inject_bias`` into
    the down-projection pass and returns ``(branch_in, inject_logits)``.

    Args:
        x: Multi-stream activations ``[..., num_streams, hidden_dim]``, or branch outputs
            ``[..., hidden_dim]`` when ``residual_scale`` is provided (broadcast across
            streams), in ``float16``, ``bfloat16``, or ``float32``.
        down_weight: Low-rank down-projection weight ``[rank, num_streams * hidden_dim]``
            matching ``x.dtype`` or in ``float32``, or a 2-D untransposed
            :class:`~piper_kernels.weights.ConvRotInt8Tensor` with logical dtype ``x.dtype``.
        up_weight: Low-rank up-projection weight ``[num_streams * hidden_dim, rank]``
            matching ``down_weight``'s format (dense matching ``x.dtype`` / ``float32``,
            or :class:`~piper_kernels.weights.ConvRotInt8Tensor` with logical dtype ``x.dtype``).
        down_bias: Optional additive bias ``[rank]`` matching ``x.dtype`` or ``float32``.
        up_bias: Optional additive bias ``[num_streams * hidden_dim]`` matching ``x.dtype``
            or ``float32``.
        inject_weight: Optional residual-write gate weight
            ``[num_streams, num_streams * hidden_dim]`` matching ``x.dtype`` or ``float32``
            (or a :class:`~piper_kernels.weights.ConvRotInt8Tensor` when ``down_weight`` and
            ``up_weight`` are :class:`~piper_kernels.weights.ConvRotInt8Tensor`).
        inject_bias: Optional additive bias ``[num_streams]`` for ``inject_weight``
            (requires ``inject_weight``).
        activation: Bottleneck activation applied after ``down_weight`` (``"silu"`` or
            ``"none"``, default ``"silu"``).
        residual: Optional in-place multi-stream residual buffer ``[..., num_streams, hidden_dim]``
            matching ``x.dtype`` and ``x.device`` (inference-only; updated in place before
            normalization and stream mixing).
        residual_scale: Optional per-stream residual write scale ``[..., num_streams]``
            (requires ``residual``; broadcasts ``x`` ``[..., hidden_dim]`` across streams).
        residual_scale_mode: ``"identity"`` (default) or ``"hc_sigmoid"``
            (``2 * sigmoid(residual_scale / num_streams)``).
        residual_aux: Optional auxiliary branch delta matching ``x`` shape (requires ``residual``).
        residual_aux_gate: Optional scalar gate ``[...]`` or ``[..., 1]`` applied as
            ``sigmoid(residual_aux_gate) * residual_aux`` (requires ``residual_aux``).
        norm_weight: Optional 1-D ``[hidden_dim]`` or 2-D ``[num_streams, hidden_dim]``
            RMSNorm weight applied per stream before down/up/mix.
        norm_eps: Optional non-negative finite RMSNorm epsilon (enables RMSNorm; defaults
            to ``1e-6`` when any ``norm_*`` option is provided).
        norm_weight_offset: Optional additive offset added to ``norm_weight``
            (e.g. ``1.0`` for zero-centered RMSNorm; requires ``norm_weight``).

    Returns:
        ``branch_in`` of shape ``[..., hidden_dim]`` in ``x.dtype`` when ``inject_weight``
        is ``None``, or ``(branch_in, inject_logits)`` with ``inject_logits`` of shape
        ``[..., num_streams]`` in ``x.dtype`` when ``inject_weight`` is provided.
    """
    spec = validate_hc_prepare(
        x,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        activation=activation,
        residual=residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
    )
    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"hc_prepare requires a supported CUDA or ROCm GPU, got {x.device}")

    if isinstance(down_weight, ConvRotInt8Tensor) and isinstance(up_weight, ConvRotInt8Tensor):
        return _hc_prepare_convrot_int8(
            x,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            spec=spec,
            activation=activation,
            residual=residual,
            residual_scale=residual_scale,
            residual_scale_mode=residual_scale_mode,
            residual_aux=residual_aux,
            residual_aux_gate=residual_aux_gate,
            norm_weight=norm_weight,
        )

    stream_source = residual if (residual is not None and residual_scale is not None) else x
    leading = stream_source.shape[:-2]
    num_streams, hidden_dim = stream_source.shape[-2], stream_source.shape[-1]

    all_tensors = tuple(
        t
        for t in (
            x,
            down_weight,
            up_weight,
            down_bias,
            up_bias,
            inject_weight,
            inject_bias,
            residual,
            residual_scale,
            residual_aux,
            residual_aux_gate,
            norm_weight,
        )
        if t is not None
    )
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
    if (stream_source.device.type == "meta" or stream_source.numel() == 0) and not needs_grad:
        branch_empty = torch.empty((*leading, hidden_dim), dtype=x.dtype, device=x.device)
        if inject_weight is None:
            return branch_empty
        return (
            branch_empty,
            torch.empty((*leading, num_streams), dtype=x.dtype, device=x.device),
        )
    is_compiling, can_triton = _check_runtime_mode(
        x.device, all_tensors, op_name="hc_prepare", needs_grad=needs_grad
    )
    if spec.has_prologue and can_triton:
        x_streams = _apply_hc_prologue_standalone(
            x,
            spec=spec,
            residual=residual,
            residual_scale=residual_scale,
            residual_scale_mode=residual_scale_mode,
            residual_aux=residual_aux,
            residual_aux_gate=residual_aux_gate,
            norm_weight=norm_weight,
        )
    else:
        x_streams = x
    if can_triton and hc_prepare_kernels.can_launch_hc_prepare(
        x_streams,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
    ):
        if is_compiling:
            x_streams = torch.resolve_neg(torch.resolve_conj(x_streams))
            down_weight = torch.resolve_neg(torch.resolve_conj(down_weight))
            up_weight = torch.resolve_neg(torch.resolve_conj(up_weight))
            down_bias = _resolve_neg_conj(down_bias)
            up_bias = _resolve_neg_conj(up_bias)
            inject_weight = _resolve_neg_conj(inject_weight)
            inject_bias = _resolve_neg_conj(inject_bias)
        return hc_prepare_kernels.hc_prepare_triton(
            x_streams,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            use_silu=spec.use_silu,
            gate_mix_fn=_hc_gate_mix_safe,
        )
    if spec.has_prologue and can_triton:
        # Prologue already ran above; run the remaining hc_prepare math on x_streams.
        return hc_prepare_reference(
            x_streams,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            activation=activation,
        )
    return hc_prepare_reference(
        x,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        activation=activation,
        residual=residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
        norm_weight=norm_weight,
        norm_eps=spec.norm_eps if spec.has_norm else None,
        norm_weight_offset=spec.norm_weight_offset if spec.has_norm else None,
    )


def mhc_prepare(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    norm_eps: float | None = None,
    sinkhorn_iters: int | None = None,
    sinkhorn_eps: float | None = None,
    post_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Manifold-Constrained Hyper-Connections (mHC) routing coefficients and branch input.

    Fuses flat ``RMSNorm(G * H)`` + routing projection ``[G * (G + 2), G * H]`` in a
    single read of ``x`` (never materializing a normalized ``[..., G, H]`` copy), runs
    register-resident ``sinkhorn_iters`` Sinkhorn-Knopp normalization on each token's
    ``[G, G]`` residual mixing matrix, and collapses streams into the branch input
    ``sum_g(h_pre[..., g] * x[..., g, :])``.

    Models with separate per-channel ``norm_weight`` and per-head ``alpha_*`` scalars
    should fold them into ``weight`` once at load time
    (``W_eff = alpha_rows[:, None] * W * (norm_weight + offset)[None, :]``) and pack
    biases as ``bias = cat([bias_pre, bias_post, bias_res.flatten()])``. Keeping the
    folded ``weight`` in ``float32`` preserves full FP32 accuracy at tensor-core speed.

    Args:
        x: Multi-stream residual tensor ``[..., num_streams, hidden_dim]`` in
            ``float16``, ``bfloat16``, or ``float32``.
        weight: Routing projection weight ``[G * (G + 2), G * H]`` matching ``x.dtype``
            or in ``float32`` with row layout ``[pre (G) | post (G) | res (G * G)]``.
        bias: Optional packed additive logit bias ``[G * (G + 2)]`` matching ``x.dtype``
            or in ``float32`` with the same ``[pre | post | res]`` layout.
        norm_eps: Positive finite epsilon added inside flat RMSNorm (default ``1e-6``).
        sinkhorn_iters: Number of alternating row/column Sinkhorn-Knopp steps
            (``>= 1``, default ``20``).
        sinkhorn_eps: Non-negative finite epsilon added to row/column sums (default ``1e-6``).
        post_scale: Finite scalar multiplying ``sigmoid(post_logits)`` (default ``2.0``).

    Returns:
        ``(branch_in, h_res, h_post)`` where ``branch_in`` has shape ``[..., H]`` in
        ``x.dtype``, ``h_res`` has shape ``[..., G, G]`` in ``float32``, and ``h_post``
        has shape ``[..., G]`` in ``float32`` (matching :func:`mhc_combine` argument
        order).
    """
    resolved_norm_eps, resolved_iters, resolved_sinkhorn_eps, resolved_post_scale = (
        validate_mhc_prepare(
            x,
            weight,
            bias,
            norm_eps=norm_eps,
            sinkhorn_iters=sinkhorn_iters,
            sinkhorn_eps=sinkhorn_eps,
            post_scale=post_scale,
        )
    )
    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"mhc_prepare requires a supported CUDA or ROCm GPU, got {x.device}")

    leading = x.shape[:-2]
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    all_tensors = (x, weight) if bias is None else (x, weight, bias)
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
    if (x.device.type == "meta" or x.numel() == 0) and not needs_grad:
        return (
            torch.empty((*leading, hidden_dim), dtype=x.dtype, device=x.device),
            torch.empty((*leading, num_streams, num_streams), dtype=torch.float32, device=x.device),
            torch.empty((*leading, num_streams), dtype=torch.float32, device=x.device),
        )
    is_compiling, can_triton = _check_runtime_mode(
        x.device, all_tensors, op_name="mhc_prepare", needs_grad=needs_grad
    )
    if can_triton and hc_triton.can_launch_mhc_prepare(x, weight, bias=bias):
        if is_compiling:
            x = torch.resolve_neg(torch.resolve_conj(x))
            weight = torch.resolve_neg(torch.resolve_conj(weight))
            bias = _resolve_neg_conj(bias)
        return hc_triton.mhc_prepare_triton(
            x,
            weight,
            bias=bias,
            norm_eps=resolved_norm_eps,
            sinkhorn_iters=resolved_iters,
            sinkhorn_eps=resolved_sinkhorn_eps,
            post_scale=resolved_post_scale,
        )
    return mhc_prepare_reference(
        x,
        weight,
        bias=bias,
        norm_eps=resolved_norm_eps,
        sinkhorn_iters=resolved_iters,
        sinkhorn_eps=resolved_sinkhorn_eps,
        post_scale=resolved_post_scale,
    )


def mhc_combine(
    x: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute fused FP32-accumulated ``h_res @ x + h_post * branch_out`` over mHC streams.

    Supports both out-of-place (``out=None`` or disjoint ``out``) and zero-extra-VRAM
    in-place (``out=x``) stream updates.

    Args:
        x: Multi-stream residual tensor ``[..., num_streams, hidden_dim]`` in
            ``float16``, ``bfloat16``, or ``float32``.
        branch_out: Sublayer output tensor ``[..., hidden_dim]`` matching ``x.dtype``
            or ``float32``.
        h_res: Per-token stream mixing matrix ``[..., num_streams, num_streams]`` in
            ``float32`` or ``x.dtype``.
        h_post: Per-token write-back weights ``[..., num_streams]`` in ``float32``
            or ``x.dtype``.
        out: Optional caller-owned destination tensor ``[..., num_streams, hidden_dim]``
            in ``x.dtype``. Must be non-overlapping internally, disjoint from
            ``branch_out``, ``h_res``, and ``h_post``, and either disjoint from ``x``
            or an identical full alias of ``x``. Eager calls validate these aliasing
            and mutability constraints up front; under ``torch.compile``, callers must
            uphold them as preconditions (matching :func:`rms_norm`).

    Returns:
        Updated multi-stream tensor ``[..., num_streams, hidden_dim]`` in ``x.dtype``
        (``out`` when provided).
    """
    validate_mhc_combine(x, branch_out, h_res, h_post, out=out)
    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"mhc_combine requires a supported CUDA or ROCm GPU, got {x.device}")

    all_tensors = tuple(t for t in (x, branch_out, h_res, h_post, out) if t is not None)
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
    if (x.device.type == "meta" or x.numel() == 0) and not needs_grad:
        return torch.empty(x.shape, dtype=x.dtype, device=x.device) if out is None else out
    is_compiling, can_triton = _check_runtime_mode(
        x.device, all_tensors, op_name="mhc_combine", needs_grad=needs_grad
    )
    if can_triton and hc_triton.can_launch_mhc_combine(x, branch_out, h_res, h_post, out=out):
        if is_compiling:
            x = torch.resolve_neg(torch.resolve_conj(x))
            branch_out = torch.resolve_neg(torch.resolve_conj(branch_out))
            h_res = torch.resolve_neg(torch.resolve_conj(h_res))
            h_post = torch.resolve_neg(torch.resolve_conj(h_post))
        return hc_triton.mhc_combine_triton(x, branch_out, h_res, h_post, out=out)
    return mhc_combine_reference(x, branch_out, h_res, h_post, out=out)


__all__ = [
    "HCActivation",
    "hc_gate_mix",
    "hc_prepare",
    "mhc_combine",
    "mhc_prepare",
]
