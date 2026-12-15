"""Triton-free boundary validation and dispatch for Hyper-Connections stream operators."""

from __future__ import annotations

from typing import Literal, cast, overload

import torch
from torch._guards import detect_fake_mode
from torch.autograd import forward_ad

from piper_kernels._rms_norm import ResidualScaleMode
from piper_kernels._validation import PrevalidationSlot, is_fake_or_compiling, reject_autograd
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from . import dispatch
from .reference import (
    hc_gate_mix_reference,
    hc_prepare_reference,
    mhc_combine_reference,
    mhc_prepare_reference,
)
from .validation import (
    HcPrepareSpec,
    HcPrologue,
    require_supported_hyper_connections_device,
    validate_hc_gate_mix,
    validate_hc_prepare,
    validate_mhc_combine,
    validate_mhc_prepare,
)


@overload
def _resolve_neg_conj(tensor: torch.Tensor) -> torch.Tensor: ...


@overload
def _resolve_neg_conj(tensor: None) -> None: ...


@overload
def _resolve_neg_conj(tensor: torch.Tensor | None) -> torch.Tensor | None: ...


def _resolve_neg_conj(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return torch.resolve_neg(torch.resolve_conj(tensor))


def _needs_autograd(all_tensors: tuple[torch.Tensor, ...]) -> bool:
    """Return whether reverse-mode or forward-mode autograd tracks any tensor."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors):
        return True
    return any(forward_ad.unpack_dual(t).tangent is not None for t in all_tensors)


def _check_runtime_mode(
    device: torch.device,
    all_tensors: tuple[torch.Tensor, ...],
    *,
    op_name: str,
    needs_grad: bool,
    is_empty: bool,
) -> tuple[bool, bool, bool]:
    """Validate GPU backend support once and return ``(return_empty, is_compiling, can_triton)``."""
    if (device.type == "meta" or is_empty) and not needs_grad:
        require_supported_hyper_connections_device(device, op_name=op_name, check_target=False)
        return True, False, False
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode(all_tensors) is not None)
    require_supported_hyper_connections_device(
        device,
        op_name=op_name,
        check_target=(not is_compiling) and (not is_standalone_fake) and (not needs_grad),
    )
    can_triton = (device.type == "cuda") and (not needs_grad) and (not is_standalone_fake)
    if can_triton and not is_compiling:
        can_triton = not any(t.is_neg() or t.is_conj() for t in all_tensors)
    return False, is_compiling, can_triton


def _empty_hc_prepare_output(
    x: torch.Tensor,
    stream_source: torch.Tensor,
    *,
    inject_weight: torch.Tensor | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    leading = stream_source.shape[:-2]
    num_streams, hidden_dim = stream_source.shape[-2], stream_source.shape[-1]
    branch_empty = torch.empty((*leading, hidden_dim), dtype=x.dtype, device=x.device)
    if inject_weight is None:
        return branch_empty
    return (
        branch_empty,
        torch.empty((*leading, num_streams), dtype=x.dtype, device=x.device),
    )


_PREVALIDATED_HC_PREPARE: PrevalidationSlot[tuple[bool, float | None]] = PrevalidationSlot(
    "hc_prepare_validated_state"
)


def _alloc_hc_prepare_outputs(
    x: torch.Tensor,
    *,
    has_inject: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    leading = x.shape[:-2]
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    branch_in = torch.empty((*leading, hidden_dim), dtype=x.dtype, device=x.device)
    inject_out = (
        torch.empty((*leading, num_streams), dtype=x.dtype, device=x.device)
        if has_inject
        else torch.empty((0,), dtype=x.dtype, device=x.device)
    )
    return branch_in, inject_out


@torch.library.custom_op("piper_kernels::hc_prepare", mutates_args=())
def _hc_prepare_op(
    input: torch.Tensor,  # noqa: A002 - match hc_prepare public API
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: torch.Tensor | None = None,
    inject_bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    down_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = (input, down_weight, up_weight, down_bias, up_bias, inject_weight, inject_bias)
    cached = _PREVALIDATED_HC_PREPARE.consume(tensors)
    if cached is None:
        reject_autograd(*tensors, operator="hc_prepare")
        spec = validate_hc_prepare(
            input,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            activation=activation,
            down_scale=down_scale,
        )
        require_supported_hyper_connections_device(
            input.device,
            op_name="hc_prepare",
            check_target=not is_fake_or_compiling(tensors),
        )
        use_silu, resolved_scale = spec.use_silu, spec.down_scale
    else:
        use_silu, resolved_scale = cached

    if input.numel() == 0:
        return _alloc_hc_prepare_outputs(input, has_inject=inject_weight is not None)

    has_neg_conj = any(t is not None and (t.is_neg() or t.is_conj()) for t in tensors)
    if (not has_neg_conj) and dispatch.can_launch_hc_prepare(
        input,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
    ):
        res = dispatch.hc_prepare_triton(
            input,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            use_silu=use_silu,
            down_scale=resolved_scale,
            gate_mix_fn=_hc_gate_mix_safe,
        )
    else:
        res = _call_hc_prepare_reference(
            input,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            activation="silu" if use_silu else None,
            down_scale=resolved_scale,
            prologue=None,
        )
    if isinstance(res, tuple):
        return res
    return res, torch.empty((0,), dtype=input.dtype, device=input.device)


@_hc_prepare_op.register_fake
def _hc_prepare_fake(
    input: torch.Tensor,  # noqa: A002 - match hc_prepare public API
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: torch.Tensor | None = None,
    inject_bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    down_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    reject_autograd(
        input,
        down_weight,
        up_weight,
        down_bias,
        up_bias,
        inject_weight,
        inject_bias,
        operator="hc_prepare",
    )
    validate_hc_prepare(
        input,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        activation=activation,
        down_scale=down_scale,
    )
    require_supported_hyper_connections_device(
        input.device,
        op_name="hc_prepare",
        check_target=False,
    )
    return _alloc_hc_prepare_outputs(input, has_inject=inject_weight is not None)


@torch.library.impl("piper_kernels::hc_prepare", "Autograd")
def _hc_prepare_autograd(
    input: torch.Tensor,  # noqa: A002 - match hc_prepare public API
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: torch.Tensor | None = None,
    inject_bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    down_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = (input, down_weight, up_weight, down_bias, up_bias, inject_weight, inject_bias)
    if not _PREVALIDATED_HC_PREPARE.matches(tensors):
        reject_autograd(*tensors, operator="hc_prepare")
    with torch._C._AutoDispatchBelowAutograd():
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            torch.ops.piper_kernels.hc_prepare.default(
                input,
                down_weight,
                up_weight,
                down_bias,
                up_bias,
                inject_weight,
                inject_bias,
                activation,
                down_scale,
            ),
        )


def hc_gate_mix(
    gate: torch.Tensor,
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional input naming
) -> torch.Tensor:
    """Compute FP32-accumulated ``(sigmoid(gate) * input).mean(dim=-2)`` over HC streams.

    Args:
        gate: Gate logits of shape ``[..., num_groups, hidden_dim]`` or flattened
            ``[..., num_groups * hidden_dim]`` on ``input.device`` with dtype matching
            ``input`` or ``float32``.
        input: Stream activations (typically grouped-normed hidden states) of shape
            ``[..., num_groups, hidden_dim]`` in ``float16``, ``bfloat16``, or ``float32``
            with ``num_groups >= 1``.

    Returns:
        Mixed activations of shape ``[..., hidden_dim]`` in ``input.dtype``. Runs a single
        fused Triton kernel on supported GPUs (eager, CUDA Graph, and ``torch.compile``),
        with GPU PyTorch fallback for autograd and non-Triton layouts.
    """
    x = input
    validate_hc_gate_mix(gate, x)
    out_shape = (*x.shape[:-2], x.shape[-1])
    all_tensors = (gate, x)
    needs_grad = _needs_autograd(all_tensors)
    return_empty, is_compiling, can_triton = _check_runtime_mode(
        x.device,
        all_tensors,
        op_name="hc_gate_mix",
        needs_grad=needs_grad,
        is_empty=x.numel() == 0,
    )
    if return_empty:
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)
    if can_triton and dispatch.can_launch_hc_gate_mix(gate, x):
        if is_compiling:
            x = _resolve_neg_conj(x)
            gate = _resolve_neg_conj(gate)
        return dispatch.hc_gate_mix_triton(gate, x)
    return hc_gate_mix_reference(gate, x)


def _collect_quant_check_tensors(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    prologue: HcPrologue | None,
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
    tensors.extend(b for b in (down_bias, up_bias, inject_bias) if b is not None)
    if prologue is not None:
        tensors.extend(prologue.tensors())
    return tuple(tensors)


def _call_hc_prepare_reference(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    activation: Literal["silu"] | None,
    down_scale: float | None,
    prologue: HcPrologue | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if prologue is None:
        return hc_prepare_reference(
            x,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            activation=activation,
            down_scale=down_scale,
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
        down_scale=down_scale,
        residual=prologue.residual,
        residual_scale=prologue.residual_scale,
        residual_scale_mode=prologue.residual_scale_mode,
        residual_aux=prologue.residual_aux,
        residual_aux_gate=prologue.residual_aux_gate,
        norm_weight=prologue.norm_weight,
        norm_eps=prologue.norm_eps if prologue.has_norm else None,
        norm_weight_offset=prologue.norm_weight_offset if prologue.has_norm else None,
    )


def _hc_gate_mix_safe(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if dispatch.can_launch_hc_gate_mix(gate, x):
        return dispatch.hc_gate_mix_triton(gate, x)
    return hc_gate_mix_reference(gate, x)


def _hc_prepare_convrot_int8(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    spec: HcPrepareSpec,
    activation: Literal["silu"] | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    prologue = spec.prologue
    stream_source = x if prologue is None else prologue.stream_source(x)
    all_tensors = _collect_quant_check_tensors(
        x,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        prologue=prologue,
    )
    return_empty, is_compiling, can_triton = _check_runtime_mode(
        x.device,
        all_tensors,
        op_name="hc_prepare",
        needs_grad=False,
        is_empty=stream_source.numel() == 0,
    )
    if return_empty:
        return _empty_hc_prepare_output(x, stream_source, inject_weight=inject_weight)
    if can_triton:
        if is_compiling:
            x = _resolve_neg_conj(x)
            down_bias = _resolve_neg_conj(down_bias)
            up_bias = _resolve_neg_conj(up_bias)
            inject_bias = _resolve_neg_conj(inject_bias)
            if prologue is not None:
                prologue = prologue.resolve_neg_conj()
            if not isinstance(inject_weight, ConvRotInt8Tensor):
                inject_weight = _resolve_neg_conj(inject_weight)
        return dispatch.hc_prepare_int8_triton(
            x,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            use_silu=spec.use_silu,
            down_scale=spec.down_scale,
            gate_mix_fn=_hc_gate_mix_safe,
            prologue=prologue,
        )
    return _call_hc_prepare_reference(
        x,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        activation=activation,
        down_scale=spec.down_scale,
        prologue=prologue,
    )


@overload
def hc_prepare(
    input: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: None = None,
    inject_bias: None = None,
    activation: Literal["silu"] | None = "silu",
    down_scale: float | None = None,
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
    input: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: torch.Tensor,
    inject_bias: torch.Tensor | None = None,
    activation: Literal["silu"] | None = "silu",
    down_scale: float | None = None,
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
    input: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: torch.Tensor | None = None,
    inject_bias: torch.Tensor | None = None,
    activation: Literal["silu"] | None = "silu",
    down_scale: float | None = None,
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
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional input naming
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    inject_weight: torch.Tensor | None = None,
    inject_bias: torch.Tensor | None = None,
    activation: Literal["silu"] | None = "silu",
    down_scale: float | None = None,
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

    Given multi-stream activations ``input`` of shape ``[..., G, H]`` (or previous branch
    outputs ``[..., H]`` together with in-place multi-stream ``residual`` ``[..., G, H]``
    and ``residual_scale`` ``[..., G]``), optionally updates ``residual`` in place and
    applies per-stream RMSNorm (matching :func:`~piper_kernels.ops.rms_norm`), then
    computes
    ``gate = act((x_flat @ down_weight^T) * down_scale + down_bias) @ up_weight^T + up_bias``
    and collapses streams via ``(sigmoid(gate) * x_streams).mean(dim=-2)`` without
    materializing the ``[..., G * H]`` gate tensor on decode and small-batch paths. When
    ``inject_weight`` is provided, fuses ``x_flat @ inject_weight^T + inject_bias`` into
    the down-projection pass and returns ``(branch_in, inject_logits)`` (unscaled by
    ``down_scale``).

    Args:
        input: Multi-stream activations ``[..., num_streams, hidden_dim]``, or branch outputs
            ``[..., hidden_dim]`` when ``residual_scale`` is provided (broadcast across
            streams), in ``float16``, ``bfloat16``, or ``float32``.
        down_weight: Low-rank down-projection weight ``[rank, num_streams * hidden_dim]``
            matching ``input.dtype`` or in ``float32``, or a 2-D untransposed
            :class:`~piper_kernels.weights.ConvRotInt8Tensor` with logical dtype ``input.dtype``.
        up_weight: Low-rank up-projection weight ``[num_streams * hidden_dim, rank]``
            matching ``down_weight``'s format (unquantized matching ``input.dtype`` / ``float32``,
            or :class:`~piper_kernels.weights.ConvRotInt8Tensor` with logical dtype
            ``input.dtype``).
        down_bias: Optional additive bias ``[rank]`` matching ``input.dtype`` or ``float32``.
        up_bias: Optional additive bias ``[num_streams * hidden_dim]`` matching ``input.dtype``
            or ``float32``.
        inject_weight: Optional residual-write gate weight
            ``[num_streams, num_streams * hidden_dim]`` matching ``input.dtype`` or ``float32``
            (or a :class:`~piper_kernels.weights.ConvRotInt8Tensor` when ``down_weight`` and
            ``up_weight`` are :class:`~piper_kernels.weights.ConvRotInt8Tensor`).
        inject_bias: Optional additive bias ``[num_streams]`` for ``inject_weight``
            (requires ``inject_weight``).
        activation: Bottleneck activation applied after ``down_weight`` (``"silu"`` or
            ``None``, default ``"silu"``).
        down_scale: Optional finite scalar multiplier applied in FP32 to the down-projection
            output ``x_flat @ down_weight^T`` before ``down_bias`` and ``activation`` (e.g.
            ``1.0 / num_streams``; defaults to ``1.0`` when ``None``). Does not scale
            ``inject_logits``.
        residual: Optional in-place multi-stream residual buffer ``[..., num_streams, hidden_dim]``
            matching ``input.dtype`` and ``input.device`` (inference-only; updated in place before
            normalization and stream mixing).
        residual_scale: Optional per-stream residual write scale ``[..., num_streams]``
            (requires ``residual``; broadcasts ``input`` ``[..., hidden_dim]`` across streams).
        residual_scale_mode: ``"identity"`` (default) or ``"hc_sigmoid"``
            (``2 * sigmoid(residual_scale / num_streams)``).
        residual_aux: Optional auxiliary branch delta matching ``input`` shape (requires
            ``residual``).
        residual_aux_gate: Optional scalar gate ``[...]`` or ``[..., 1]`` applied as
            ``sigmoid(residual_aux_gate) * residual_aux`` (requires ``residual_aux``).
        norm_weight: Optional 1-D ``[hidden_dim]`` or 2-D ``[num_streams, hidden_dim]``
            RMSNorm weight applied per stream before down/up/mix.
        norm_eps: Optional non-negative finite RMSNorm epsilon (enables RMSNorm; defaults
            to ``1e-6`` when any ``norm_*`` option is provided).
        norm_weight_offset: Optional additive offset added to ``norm_weight``
            (e.g. ``1.0`` for zero-centered RMSNorm; requires ``norm_weight``).

    Returns:
        ``branch_in`` of shape ``[..., hidden_dim]`` in ``input.dtype`` when ``inject_weight``
        is ``None``, or ``(branch_in, inject_logits)`` with ``inject_logits`` of shape
        ``[..., num_streams]`` in ``input.dtype`` when ``inject_weight`` is provided.
    """
    x = input
    spec = validate_hc_prepare(
        x,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        activation=activation,
        down_scale=down_scale,
        residual=residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
    )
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
        )

    prologue = spec.prologue
    stream_source = x if prologue is None else prologue.stream_source(x)

    all_tensors = tuple(
        t
        for t in (x, down_weight, up_weight, down_bias, up_bias, inject_weight, inject_bias)
        if t is not None
    ) + (() if prologue is None else prologue.tensors())
    needs_grad = _needs_autograd(all_tensors)
    return_empty, is_compiling, can_triton = _check_runtime_mode(
        x.device,
        all_tensors,
        op_name="hc_prepare",
        needs_grad=needs_grad,
        is_empty=stream_source.numel() == 0,
    )
    if return_empty:
        return _empty_hc_prepare_output(x, stream_source, inject_weight=inject_weight)
    if prologue is not None and can_triton:
        x_streams = dispatch.apply_hc_prologue_standalone(x, prologue)
        ref_prologue: HcPrologue | None = None
    else:
        x_streams = x
        ref_prologue = prologue
    if can_triton and dispatch.can_launch_hc_prepare(
        x_streams,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
    ):
        if is_compiling:
            x_streams = _resolve_neg_conj(x_streams)
            down_weight = _resolve_neg_conj(down_weight)
            up_weight = _resolve_neg_conj(up_weight)
            down_bias = _resolve_neg_conj(down_bias)
            up_bias = _resolve_neg_conj(up_bias)
            inject_weight = _resolve_neg_conj(inject_weight)
            inject_bias = _resolve_neg_conj(inject_bias)
        op_tensors = (
            x_streams,
            down_weight,
            up_weight,
            down_bias,
            up_bias,
            inject_weight,
            inject_bias,
        )
        with _PREVALIDATED_HC_PREPARE.bind(op_tensors, (spec.use_silu, spec.down_scale)):
            branch_in, inject_out = torch.ops.piper_kernels.hc_prepare.default(
                x_streams,
                down_weight,
                up_weight,
                down_bias,
                up_bias,
                inject_weight,
                inject_bias,
                "silu" if spec.use_silu else None,
                spec.down_scale,
            )
        return (branch_in, inject_out) if inject_weight is not None else branch_in
    return _call_hc_prepare_reference(
        x_streams,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        activation=activation,
        down_scale=spec.down_scale,
        prologue=ref_prologue,
    )


def mhc_prepare(
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional input naming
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
    single read of ``input`` (never materializing a normalized ``[..., G, H]`` copy), runs
    register-resident ``sinkhorn_iters`` Sinkhorn-Knopp normalization on each token's
    ``[G, G]`` residual mixing matrix, and collapses streams into the branch input
    ``sum_g(h_pre[..., g] * input[..., g, :])``.

    Models with separate per-channel ``norm_weight`` and per-head ``alpha_*`` scalars
    should fold them into ``weight`` once at load time
    (``W_eff = alpha_rows[:, None] * W * (norm_weight + offset)[None, :]``) and pack
    biases as ``bias = cat([bias_pre, bias_post, bias_res.flatten()])``. Keeping the
    folded ``weight`` in ``float32`` preserves full FP32 accuracy at tensor-core speed.

    Args:
        input: Multi-stream residual tensor ``[..., num_streams, hidden_dim]`` in
            ``float16``, ``bfloat16``, or ``float32``.
        weight: Routing projection weight ``[G * (G + 2), G * H]`` matching ``input.dtype``
            or in ``float32`` with row layout ``[pre (G) | post (G) | res (G * G)]``.
        bias: Optional packed additive logit bias ``[G * (G + 2)]`` matching ``input.dtype``
            or in ``float32`` with the same ``[pre | post | res]`` layout.
        norm_eps: Positive finite epsilon added inside flat RMSNorm (default ``1e-6``).
        sinkhorn_iters: Number of alternating row/column Sinkhorn-Knopp steps
            (``>= 1``, default ``20``).
        sinkhorn_eps: Non-negative finite epsilon added to row/column sums (default ``1e-6``).
        post_scale: Finite scalar multiplying ``sigmoid(post_logits)`` (default ``2.0``).

    Returns:
        ``(branch_in, h_res, h_post)`` where ``branch_in`` has shape ``[..., H]`` in
        ``input.dtype``, ``h_res`` has shape ``[..., G, G]`` in ``float32``, and ``h_post``
        has shape ``[..., G]`` in ``float32`` (matching :func:`mhc_combine` argument
        order).
    """
    x = input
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
    leading = x.shape[:-2]
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    all_tensors = (x, weight) if bias is None else (x, weight, bias)
    needs_grad = _needs_autograd(all_tensors)
    return_empty, is_compiling, can_triton = _check_runtime_mode(
        x.device,
        all_tensors,
        op_name="mhc_prepare",
        needs_grad=needs_grad,
        is_empty=x.numel() == 0,
    )
    if return_empty:
        return (
            torch.empty((*leading, hidden_dim), dtype=x.dtype, device=x.device),
            torch.empty((*leading, num_streams, num_streams), dtype=torch.float32, device=x.device),
            torch.empty((*leading, num_streams), dtype=torch.float32, device=x.device),
        )
    if can_triton and dispatch.can_launch_mhc_prepare(x, weight, bias=bias):
        if is_compiling:
            x = _resolve_neg_conj(x)
            weight = _resolve_neg_conj(weight)
            bias = _resolve_neg_conj(bias)
        return dispatch.mhc_prepare_triton(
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
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional input naming
    branch_out: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute fused FP32-accumulated ``h_res @ input + h_post * branch_out`` over mHC streams.

    Supports both out-of-place (``out=None`` or disjoint ``out``) and zero-extra-VRAM
    in-place (``out=input``) stream updates.

    Args:
        input: Multi-stream residual tensor ``[..., num_streams, hidden_dim]`` in
            ``float16``, ``bfloat16``, or ``float32``.
        branch_out: Sublayer output tensor ``[..., hidden_dim]`` matching ``input.dtype``
            or ``float32``.
        h_res: Per-token stream mixing matrix ``[..., num_streams, num_streams]`` in
            ``float32`` or ``input.dtype``.
        h_post: Per-token write-back weights ``[..., num_streams]`` in ``float32``
            or ``input.dtype``.
        out: Optional caller-owned destination tensor ``[..., num_streams, hidden_dim]``
            in ``input.dtype``. Must be non-overlapping internally, disjoint from
            ``branch_out``, ``h_res``, and ``h_post``, and either disjoint from ``input``
            or an identical full alias of ``input``. Eager calls validate these aliasing
            and mutability constraints up front; under ``torch.compile``, callers must
            uphold them as preconditions (matching :func:`rms_norm`).

    Returns:
        Updated multi-stream tensor ``[..., num_streams, hidden_dim]`` in ``input.dtype``
        (``out`` when provided).
    """
    x = input
    validate_mhc_combine(x, branch_out, h_res, h_post, out=out)

    all_tensors = tuple(t for t in (x, branch_out, h_res, h_post, out) if t is not None)
    needs_grad = _needs_autograd(all_tensors)
    return_empty, is_compiling, can_triton = _check_runtime_mode(
        x.device,
        all_tensors,
        op_name="mhc_combine",
        needs_grad=needs_grad,
        is_empty=x.numel() == 0,
    )
    if return_empty:
        return torch.empty(x.shape, dtype=x.dtype, device=x.device) if out is None else out
    if can_triton and dispatch.can_launch_mhc_combine(x, branch_out, h_res, h_post, out=out):
        if is_compiling:
            x = _resolve_neg_conj(x)
            branch_out = _resolve_neg_conj(branch_out)
            h_res = _resolve_neg_conj(h_res)
            h_post = _resolve_neg_conj(h_post)
        return dispatch.mhc_combine_triton(x, branch_out, h_res, h_post, out=out)
    return mhc_combine_reference(x, branch_out, h_res, h_post, out=out)


__all__ = [
    "hc_gate_mix",
    "hc_prepare",
    "mhc_combine",
    "mhc_prepare",
]
