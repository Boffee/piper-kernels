"""Triton-free boundary validation and dispatch for Hyper-Connections stream operators."""

from __future__ import annotations

from typing import Literal, cast, overload

import torch
from torch.autograd import forward_ad

from piper_kernels._rms_norm.validation import Norm
from piper_kernels._validation import PrevalidationSlot, in_fake_mode, reject_autograd
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from . import dispatch
from .reference import (
    hc_gate_mix_reference,
    hc_prepare_reference,
    mhc_prepare_reference,
    stream_combine_reference,
    stream_step_reference,
)
from .validation import (
    HcPrepareSpec,
    HcPrologue,
    ResidualScaleMode,
    SinkhornMode,
    StreamStepSpec,
    require_supported_hyper_connections_device,
    require_supported_hyper_connections_target,
    validate_hc_gate_mix,
    validate_hc_prepare,
    validate_mhc_prepare,
    validate_stream_combine,
    validate_stream_step,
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
    require_supported_hyper_connections_device(device, op_name=op_name)
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and in_fake_mode(all_tensors)
    if device.type == "cuda" and not is_compiling and not is_standalone_fake and not needs_grad:
        require_supported_hyper_connections_target(device, op_name=op_name)
    if (device.type == "meta" or is_empty) and not needs_grad:
        return True, False, False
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
        use_silu, resolved_scale = spec.use_silu, spec.down_scale
    else:
        use_silu, resolved_scale = cached
    require_supported_hyper_connections_target(input.device, op_name="hc_prepare")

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
    require_supported_hyper_connections_device(input.device, op_name="hc_prepare")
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
        norm=prologue.norm,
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
    norm: Norm | None = None,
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
    norm: Norm | None = None,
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
    norm: Norm | None = None,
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
    norm: Norm | None = None,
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
        norm: Optional ungated :meth:`Norm.rms` specification applied per stream before
            down/up/mix (supporting 1-D ``[hidden_dim]`` or 2-D
            ``[num_streams, hidden_dim]`` weights and ``weight_offset``).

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
        norm=norm,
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
    sinkhorn_mode: SinkhornMode = "softmax_row_col",
    post_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Manifold-Constrained Hyper-Connections (mHC) routing coefficients and branch input.

    Fuses flat ``RMSNorm(G * H)`` + routing projection ``[G * (G + 2), G * H]`` in a
    single read of ``input`` (never materializing a normalized ``[..., G, H]`` copy), runs
    register-resident ``sinkhorn_iters`` Sinkhorn-Knopp normalization on each token's
    ``[G, G]`` residual mixing matrix starting from ``softmax(res_logits, dim=-1) +
    sinkhorn_eps``, and collapses streams into the branch input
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
        sinkhorn_iters: Number of alternating row/column Sinkhorn-Knopp iterations
            (``>= 1``, default ``20``).
        sinkhorn_eps: Non-negative finite epsilon added as the post-softmax positivity floor
            and to row/column sums (default ``1e-6``).
        sinkhorn_mode: Sinkhorn-Knopp schedule initialized from
            ``m = softmax(res_logits, dim=-1) + sinkhorn_eps``:

            - ``"softmax_row_col"`` (default): applies one column normalization followed by
              ``sinkhorn_iters - 1`` alternating ``row -> col`` iterations (``2 * sinkhorn_iters``
              half-steps, ending on column normalization; matches DeepSeek-V4 / GLM-5-Next /
              ERNIE-5.5 / Xing-4.0—pass ``h_res.transpose(-1, -2)`` to :func:`stream_step` for
              ``comb^T @ streams``).
            - ``"softmax_col_row"``: applies ``sinkhorn_iters`` alternating ``col -> row``
              iterations (``2 * sinkhorn_iters + 1`` half-steps, ending on row normalization;
              matches MAGI-2—pass ``h_res`` directly to :func:`stream_step` for
              ``h_res @ streams``).
        post_scale: Finite scalar multiplying ``sigmoid(post_logits)`` (default ``2.0``).

    Returns:
        ``(branch_in, h_res, h_post)`` where ``branch_in`` has shape ``[..., H]`` in
        ``input.dtype``, ``h_res`` has shape ``[..., G, G]`` in ``float32``, and ``h_post``
        has shape ``[..., G]`` in ``float32`` (matching :func:`stream_step` argument
        order).
    """
    x = input
    (
        resolved_norm_eps,
        resolved_iters,
        resolved_sinkhorn_eps,
        resolved_sinkhorn_mode,
        resolved_post_scale,
    ) = validate_mhc_prepare(
        x,
        weight,
        bias,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        sinkhorn_eps=sinkhorn_eps,
        sinkhorn_mode=sinkhorn_mode,
        post_scale=post_scale,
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
            sinkhorn_mode=resolved_sinkhorn_mode,
            post_scale=resolved_post_scale,
        )
    return mhc_prepare_reference(
        x,
        weight,
        bias=bias,
        norm_eps=resolved_norm_eps,
        sinkhorn_iters=resolved_iters,
        sinkhorn_eps=resolved_sinkhorn_eps,
        sinkhorn_mode=resolved_sinkhorn_mode,
        post_scale=resolved_post_scale,
    )


def _resolve_norm_neg_conj(norm: Norm | None) -> Norm | None:
    if norm is None or norm._weight is None:
        return norm
    return Norm.rms(
        _resolve_neg_conj(norm._weight),
        eps=norm._eps_opt,
        weight_offset=norm._weight_offset_opt,
    )


def stream_combine(
    streams: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    norm: Norm | None = None,
) -> torch.Tensor:
    """Combine multi-stream activations ``sum_g(h_pre[..., g] * streams[..., g, :])`` (+ RMSNorm).

    Supports both static per-layer weights ``h_pre: [G]`` (e.g. Wide Residual) and
    per-token dynamic weights ``h_pre: [..., G]`` (e.g. mHC / layer-bank aggregation),
    accumulating in FP32 and optionally fusing ungated :meth:`Norm.rms` in a single
    GPU pass without materializing the unnormalized combined vector.

    Args:
        streams: Multi-stream residual tensor ``[..., num_streams, hidden_dim]`` in
            ``float16``, ``bfloat16``, or ``float32``.
        h_pre: Stream read weights ``[num_streams]`` (static) or ``[..., num_streams]``
            (per-token) on ``streams.device`` matching ``streams.dtype`` or ``float32``.
        norm: Optional ungated :meth:`Norm.rms` specification with 1-D weight
            ``[hidden_dim]`` (or ``weight=None``) applied to the combined vector in FP32.

    Returns:
        Combined activations ``[..., hidden_dim]`` in ``streams.dtype``.
    """
    h_pre_is_static, resolved_norm = validate_stream_combine(streams, h_pre, norm=norm)
    leading = streams.shape[:-2]
    hidden_dim = streams.shape[-1]
    norm_weight = None if resolved_norm is None else resolved_norm._weight
    all_tensors = tuple(t for t in (streams, h_pre, norm_weight) if t is not None)
    needs_grad = _needs_autograd(all_tensors)
    return_empty, is_compiling, can_triton = _check_runtime_mode(
        streams.device,
        all_tensors,
        op_name="stream_combine",
        needs_grad=needs_grad,
        is_empty=streams.numel() == 0,
    )
    if return_empty:
        return torch.empty((*leading, hidden_dim), dtype=streams.dtype, device=streams.device)
    if can_triton and dispatch.can_launch_stream_combine(
        streams, h_pre, h_pre_is_static=h_pre_is_static
    ):
        if is_compiling:
            streams = _resolve_neg_conj(streams)
            h_pre = _resolve_neg_conj(h_pre)
            resolved_norm = _resolve_norm_neg_conj(resolved_norm)
        return dispatch.stream_combine_triton(
            streams,
            h_pre,
            h_pre_is_static=h_pre_is_static,
            norm=resolved_norm,
        )
    return stream_combine_reference(streams, h_pre, norm=resolved_norm)


@overload
def stream_step(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: None = None,
    *,
    norm: None = None,
    h_pre_aux: None = None,
    norm_aux: None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor: ...


@overload
def stream_step(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    norm: Norm | None = None,
    h_pre_aux: None = None,
    norm_aux: None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def stream_step(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    norm: Norm | None = None,
    h_pre_aux: torch.Tensor,
    norm_aux: Norm | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


@overload
def stream_step(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor | None = None,
    *,
    norm: Norm | None = None,
    h_pre_aux: torch.Tensor | None = None,
    norm_aux: Norm | None = None,
    out: torch.Tensor | None = None,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
): ...


def stream_step(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor | None = None,
    *,
    norm: Norm | None = None,
    h_pre_aux: torch.Tensor | None = None,
    norm_aux: Norm | None = None,
    out: torch.Tensor | None = None,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Fused multi-stream residual update with optional 1-or-2 reads and independent RMSNorm(s).

    Computes ``updated = (res_term + h_post * branch_out).to(streams.dtype)`` in FP32
    (supporting out-of-place ``out=None`` or zero-extra-VRAM in-place ``out=streams``),
    where ``res_term`` is:

    - ``streams`` when ``h_res`` is ``None`` (identity retention),
    - ``h_res * streams`` when ``h_res`` has shape ``[G]`` (static diagonal retention)
      or ``[..., G, 1]`` (per-token diagonal retention), or
    - ``h_res @ streams`` when ``h_res`` has shape ``[G, G]`` (static mixing matrix)
      or ``[..., G, G]`` (per-token mixing matrix, e.g. from :func:`mhc_prepare`).

    When ``h_pre`` is provided, immediately reads ``sum_g(h_pre[..., g] * updated[..., g, :])``
    (with optional ungated :meth:`Norm.rms` via ``norm``) in the same GPU kernel pass.
    When ``h_pre_aux`` is also provided, computes a second independent read (with optional
    independent :meth:`Norm.rms` via ``norm_aux``, e.g. Shortcut MoE) in the same pass.

    Args:
        streams: Multi-stream residual tensor ``[..., num_streams, hidden_dim]`` in
            ``float16``, ``bfloat16``, or ``float32``.
        branch_out: Sublayer output tensor ``[..., hidden_dim]`` matching ``streams.dtype``
            or ``float32``.
        h_res: Residual retention/mixing weights (``None``, ``[G]``, ``[G, G]``,
            ``[..., G, G]``, or ``[..., G, 1]``) matching ``streams.dtype`` or ``float32``.
        h_post: Write-back weights ``[G]`` (static) or ``[..., G]`` (per-token) matching
            ``streams.dtype`` or ``float32``.
        h_pre: Optional primary read weights ``[G]`` or ``[..., G]``.
        norm: Optional ungated :meth:`Norm.rms` for the primary read (requires ``h_pre``).
        h_pre_aux: Optional secondary read weights ``[G]`` or ``[..., G]`` (requires ``h_pre``).
        norm_aux: Optional ungated :meth:`Norm.rms` for the secondary read (requires
            ``h_pre_aux``).
        out: Optional caller-owned destination tensor ``[..., num_streams, hidden_dim]``
            in ``streams.dtype``. Must be non-overlapping internally, disjoint from all
            read-only inputs, and either disjoint from ``streams`` or an identical full
            alias of ``streams``. Eager calls validate aliasing and mutability up front;
            under ``torch.compile``, callers must uphold them as preconditions.

    Returns:
        ``updated`` when ``h_pre`` is ``None``; ``(updated, read)`` when ``h_pre`` is
        provided and ``h_pre_aux`` is ``None``; or ``(updated, read, aux_read)`` when
        both ``h_pre`` and ``h_pre_aux`` are provided.
    """
    spec = validate_stream_step(
        streams,
        branch_out,
        h_res,
        h_post,
        h_pre,
        norm=norm,
        h_pre_aux=h_pre_aux,
        norm_aux=norm_aux,
        out=out,
    )
    leading = streams.shape[:-2]
    hidden_dim = streams.shape[-1]
    norm_weight = None if spec.norm is None else spec.norm._weight
    norm_aux_weight = None if spec.norm_aux is None else spec.norm_aux._weight
    all_tensors = tuple(
        t
        for t in (
            streams,
            branch_out,
            h_res,
            h_post,
            h_pre,
            h_pre_aux,
            norm_weight,
            norm_aux_weight,
            out,
        )
        if t is not None
    )
    needs_grad = _needs_autograd(all_tensors)
    return_empty, is_compiling, can_triton = _check_runtime_mode(
        streams.device,
        all_tensors,
        op_name="stream_step",
        needs_grad=needs_grad,
        is_empty=streams.numel() == 0,
    )
    if return_empty:
        updated_empty = (
            torch.empty(streams.shape, dtype=streams.dtype, device=streams.device)
            if out is None
            else out
        )
        if h_pre is None:
            return updated_empty
        read_empty = torch.empty((*leading, hidden_dim), dtype=streams.dtype, device=streams.device)
        if h_pre_aux is None:
            return updated_empty, read_empty
        aux_empty = torch.empty((*leading, hidden_dim), dtype=streams.dtype, device=streams.device)
        return updated_empty, read_empty, aux_empty

    if can_triton and dispatch.can_launch_stream_step(
        streams,
        branch_out,
        h_res,
        h_post,
        h_pre,
        h_pre_aux=h_pre_aux,
        out=out,
        spec=spec,
    ):
        if is_compiling:
            streams = _resolve_neg_conj(streams)
            branch_out = _resolve_neg_conj(branch_out)
            h_res = _resolve_neg_conj(h_res)
            h_post = _resolve_neg_conj(h_post)
            h_pre = _resolve_neg_conj(h_pre)
            h_pre_aux = _resolve_neg_conj(h_pre_aux)
            spec = StreamStepSpec(
                res_mode=spec.res_mode,
                h_res_is_static=spec.h_res_is_static,
                h_post_is_static=spec.h_post_is_static,
                h_pre_is_static=spec.h_pre_is_static,
                h_pre_aux_is_static=spec.h_pre_aux_is_static,
                norm=_resolve_norm_neg_conj(spec.norm),
                norm_aux=_resolve_norm_neg_conj(spec.norm_aux),
            )
        return dispatch.stream_step_triton(
            streams,
            branch_out,
            h_res,
            h_post,
            h_pre,
            h_pre_aux=h_pre_aux,
            out=out,
            spec=spec,
        )
    return stream_step_reference(
        streams,
        branch_out,
        h_res,
        h_post,
        h_pre,
        norm=spec.norm,
        h_pre_aux=h_pre_aux,
        norm_aux=spec.norm_aux,
        out=out,
    )


__all__ = [
    "hc_gate_mix",
    "hc_prepare",
    "mhc_prepare",
    "stream_combine",
    "stream_step",
]
