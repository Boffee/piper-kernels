"""Public API, ``torch.library.custom_op`` registrations, and fake impls for dynamic conv1d."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NoReturn, cast, overload

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._rms_norm.validation import Norm
from piper_kernels._validation import PrevalidationSlot, is_fake_or_compiling, reject_autograd
from piper_kernels.weights._convrot._prepare import wrap_prepared_activation

from . import dispatch
from .validation import (
    ValidatedDynamicConvArgs,
    parse_dynamic_conv_norm,
    require_supported_dynamic_conv_device,
    require_supported_dynamic_conv_target,
    validate_dynamic_conv_prepare_for,
    validate_grouped_dynamic_conv1d,
)

_PREVALIDATED_DYNAMIC_CONV: PrevalidationSlot[ValidatedDynamicConvArgs] = PrevalidationSlot(
    "piper_grouped_dynamic_conv1d_validated_state"
)


@dataclass(frozen=True, slots=True)
class _OpCall:
    """Validated-op arguments shared across stateless, residual, fake, and autograd hooks."""

    x: torch.Tensor
    base_kernel: torch.Tensor | None
    delta_kernel: torch.Tensor
    residual: torch.Tensor | None = None
    block_size: int | None = None
    norm_weight: torch.Tensor | None = None
    norm_eps: float | None = None
    norm_weight_offset: float = 0.0
    convrot_group_size: int = 0
    convrot_input_scale: torch.Tensor | None = None
    return_output: bool = False

    @property
    def tensors(self) -> tuple[torch.Tensor | None, ...]:
        return (
            self.x,
            self.base_kernel,
            self.delta_kernel,
            self.residual,
            self.norm_weight,
            self.convrot_input_scale,
        )

    @classmethod
    def from_args(cls, args: tuple[object, ...], *, has_residual: bool) -> _OpCall:
        flat: tuple[Any, ...] = args if has_residual else (*args[:3], None, *args[3:])
        return cls(*flat)


def _reject_dynamic_conv_neg_or_conj_views(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("grouped_dynamic_conv1d must not use negated or conjugated views")


def _validate_call(
    call: _OpCall,
    *,
    consume_prevalidated: bool = False,
) -> ValidatedDynamicConvArgs:
    tensors = call.tensors
    if consume_prevalidated:
        cached = _PREVALIDATED_DYNAMIC_CONV.consume(tensors)
        if cached is not None:
            return cached
    reject_autograd(*tensors, operator="grouped_dynamic_conv1d")
    validated = validate_grouped_dynamic_conv1d(
        call.x,
        call.base_kernel,
        call.delta_kernel,
        block_size=call.block_size,
        residual=call.residual,
        norm_weight=call.norm_weight,
        norm_eps=call.norm_eps,
        norm_weight_offset=call.norm_weight_offset,
        convrot_group_size=call.convrot_group_size,
        convrot_input_scale=call.convrot_input_scale,
    )
    require_supported_dynamic_conv_device(call.x.device, operator="grouped_dynamic_conv1d")
    if call.x.device.type == "cuda" and not is_fake_or_compiling(tensors):
        require_supported_dynamic_conv_target(call.x.device, operator="grouped_dynamic_conv1d")
    return validated


def _run_op(call: _OpCall) -> tuple[torch.Tensor, torch.Tensor]:
    validated = _validate_call(call, consume_prevalidated=True)
    assert isinstance(validated.resolved_block_size, int)
    return dispatch.launch_grouped_dynamic_conv1d(
        call.x,
        call.base_kernel,
        call.delta_kernel,
        block_size=validated.resolved_block_size,
        residual=call.residual,
        norm_weight=validated.norm_weight,
        norm_eps=validated.norm_eps,
        norm_weight_offset=validated.norm_weight_offset,
        convrot_group_size=validated.convrot_group_size,
        convrot_input_scale=call.convrot_input_scale,
        return_output=call.return_output,
    )


def _fake_op(call: _OpCall) -> tuple[torch.Tensor, torch.Tensor]:
    validated = _validate_call(call)
    if validated.convrot_group_size > 0:
        return (
            torch.empty(call.x.shape, dtype=torch.int8, device=call.x.device),
            torch.empty(call.x.shape[:-1], dtype=torch.float32, device=call.x.device),
        )
    needs_out = (call.residual is None) or (call.norm_eps is not None) or call.return_output
    out = (
        torch.empty(call.x.shape, dtype=call.x.dtype, device=call.x.device)
        if needs_out
        else call.x.new_empty((0,))
    )
    return out, torch.empty((0,), dtype=torch.float32, device=call.x.device)


# Split stateless (mutates_args=()) vs in-place residual (mutates_args=("residual",)) because
# PyTorch Inductor's auto-functionalizer fails when an optional mutates_args tensor is None.
@torch.library.custom_op("piper_kernels::grouped_dynamic_conv1d", mutates_args=())
def _grouped_dynamic_conv1d_op(
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional input naming
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    block_size: int | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float = 0.0,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_op(
        _OpCall(
            input,
            base_kernel,
            delta_kernel,
            None,
            block_size,
            norm_weight,
            norm_eps,
            norm_weight_offset,
            convrot_group_size,
            convrot_input_scale,
        )
    )


@_grouped_dynamic_conv1d_op.register_fake
def _grouped_dynamic_conv1d_fake(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
    return _fake_op(_OpCall.from_args(args, has_residual=False))


@torch.library.custom_op(
    "piper_kernels::grouped_dynamic_conv1d_residual_", mutates_args=("residual",)
)
def _grouped_dynamic_conv1d_residual_op(  # noqa: PLR0913, PLR0917 - flat custom_op schema
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional input naming
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    residual: torch.Tensor,
    block_size: int | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float = 0.0,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
    return_output: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_op(
        _OpCall(
            input,
            base_kernel,
            delta_kernel,
            residual,
            block_size,
            norm_weight,
            norm_eps,
            norm_weight_offset,
            convrot_group_size,
            convrot_input_scale,
            return_output,
        )
    )


@_grouped_dynamic_conv1d_residual_op.register_fake
def _grouped_dynamic_conv1d_residual_fake(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
    return _fake_op(_OpCall.from_args(args, has_residual=True))


@torch.library.impl("piper_kernels::grouped_dynamic_conv1d", "Autograd")
def _grouped_dynamic_conv1d_autograd(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
    reject_autograd(
        *(a for a in args if isinstance(a, torch.Tensor)), operator="grouped_dynamic_conv1d"
    )
    with torch._C._AutoDispatchBelowAutograd():
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            torch.ops.piper_kernels.grouped_dynamic_conv1d.default(*args),
        )


@torch.library.impl("piper_kernels::grouped_dynamic_conv1d_residual_", "Autograd")
def _grouped_dynamic_conv1d_residual_autograd(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
    call = _OpCall.from_args(args, has_residual=True)
    state: ValidatedDynamicConvArgs | None = None
    if not _PREVALIDATED_DYNAMIC_CONV.matches(call.tensors):
        if is_fake_or_compiling(call.tensors):
            reject_autograd(*call.tensors, operator="grouped_dynamic_conv1d")
        else:
            # Validate direct eager calls above ADInplaceOrView so rejections keep ._version.
            state = _validate_call(call)
    with (
        _PREVALIDATED_DYNAMIC_CONV.bind(call.tensors, state),
        torch._C._AutoDispatchBelowAutograd(),
    ):
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            torch.ops.piper_kernels.grouped_dynamic_conv1d_residual_.default(*args),
        )


for _op_name in (
    "piper_kernels::grouped_dynamic_conv1d",
    "piper_kernels::grouped_dynamic_conv1d_residual_",
):
    for _view_key in ("Negative", "Conjugate"):
        torch.library.impl(_op_name, _view_key)(_reject_dynamic_conv_neg_or_conj_views)


@overload
def grouped_dynamic_conv1d(
    input: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None = None,
    residual: torch.Tensor | None = None,
    norm: Norm | None = None,
    prepare_for: None = None,
) -> torch.Tensor: ...


@overload
def grouped_dynamic_conv1d(
    input: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None = None,
    residual: torch.Tensor | None = None,
    norm: Norm | None = None,
    prepare_for: torch.Tensor,
) -> PreparedActivation: ...


@overload
def grouped_dynamic_conv1d(
    input: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None = None,
    residual: torch.Tensor | None = None,
    norm: Norm | None = None,
    prepare_for: torch.Tensor | None = None,
) -> torch.Tensor | PreparedActivation: ...


def grouped_dynamic_conv1d(
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional input naming
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None = None,
    residual: torch.Tensor | None = None,
    norm: Norm | None = None,
    prepare_for: torch.Tensor | None = None,
) -> torch.Tensor | PreparedActivation:
    """Apply block-local grouped dynamic causal 1-D conv with optional residual, norm, and prep.

    Computes for each token position ``t`` (with block-local position ``pos = t % block_size``
    within each sequence) and channel ``c`` (group ``g = c // group_size``):

    ``y[t, c] = sum_{tap=0}^{min(pos, K - 1)} (base[tap, c] + delta[t, tap, g]) * x[t - tap, c]``

    where ``tap = 0`` weights the current token ``input[t]`` and ``tap = k`` weights
    ``input[t - k]`` with zero padding at block boundaries (taps never cross sequence or
    ``block_size`` boundaries). Accumulation runs in FP32.

    Args:
        input: Input activations of shape ``[total_tokens, channels]`` (2-D packed; requires
            ``block_size``) or ``[..., seq_len, channels]`` (3-D+ batched; ``block_size``
            defaults to ``seq_len``) in ``float16``, ``bfloat16``, or ``float32`` on a
            supported CUDA or ROCm GPU (or ``meta``).
        base_kernel: Optional static per-channel tap weights of shape ``[kernel_size, channels]``
            on ``input.device`` with dtype matching ``input`` or ``float32`` (or ``None`` for
            pure dynamic convolution).
        delta_kernel: Token-conditioned per-group tap offsets of shape
            ``[*input.shape[:-1], kernel_size, num_groups]`` where ``channels % num_groups == 0``
            (``group_size = channels // num_groups``), on ``input.device`` with dtype matching
            ``input`` or ``float32``. Arbitrary outer/token strides (such as zero-copy slices
            ``proj[..., side, :, :]`` of a fused pre/post projection) are read directly.
        block_size: Positive integer block length for causal reset boundaries. Required for
            2-D packed inputs; optional for 3-D+ inputs (defaults to ``input.shape[-2]``).
        residual: Optional caller-owned residual tensor matching ``input``'s shape, dtype, and
            device, disjoint from all read inputs. Updated in place to
            ``(residual + conv_out).to(residual.dtype)`` in FP32 accumulation. When ``norm``
            and ``prepare_for`` are both ``None``, returns ``residual``.
        norm: Optional ungated :meth:`Norm.rms` specification applied after convolution (or
            after the in-place ``residual`` update, matching rounding through ``input.dtype``)
            in one fused Triton kernel.
        prepare_for: Optional downstream 2-D projection (``[out, channels]``) or 3-D MoE
            (``[num_slots, out, channels]``) weight (``ConvRotInt8Tensor``,
            ``ConvRotTrellisTensor``, or unquantized floating-point tensor matching ``input.dtype``
            and ``input.device``). When provided, fuses ConvRot Hadamard rotation and INT8
            quantization directly into the conv (+ residual + RMSNorm) kernel for ConvRot weights
            (or wraps the unquantized result), returning a
            :class:`~piper_kernels.ops.PreparedActivation` ready for
            :func:`~piper_kernels.ops.linear`, :func:`~piper_kernels.ops.linear_projections`,
            :func:`~piper_kernels.ops.ffn`, or :func:`~piper_kernels.ops.moe_ffn`.

    Returns:
        When ``prepare_for is None``, an output tensor of shape ``input.shape`` and dtype
        ``input.dtype``: ``conv_out`` (when both ``residual`` and ``norm`` are ``None``),
        ``norm(conv_out)`` (when ``residual is None`` and ``norm`` is provided), the updated
        ``residual`` tensor (when ``residual`` is provided and ``norm is None``), or
        ``norm(residual)`` (when both ``residual`` and ``norm`` are provided).
        When ``prepare_for`` is provided, a :class:`~piper_kernels.ops.PreparedActivation`
        encoding that output (with ``residual`` still updated in place when supplied).
    """
    norm_weight, norm_eps, norm_weight_offset = parse_dynamic_conv_norm(norm)
    convrot_group_size, convrot_input_scale = validate_dynamic_conv_prepare_for(
        prepare_for, x=input
    )
    call = _OpCall(
        input,
        base_kernel,
        delta_kernel,
        residual,
        block_size,
        norm_weight,
        norm_eps,
        norm_weight_offset,
        convrot_group_size,
        convrot_input_scale,
        return_output=(
            residual is not None
            and prepare_for is not None
            and convrot_group_size == 0
            and norm_eps is None
        ),
    )
    state = _validate_call(call)
    with _PREVALIDATED_DYNAMIC_CONV.bind(call.tensors, state):
        if residual is None:
            out, qscale = _grouped_dynamic_conv1d_op(
                input,
                base_kernel,
                delta_kernel,
                block_size=block_size,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                norm_weight_offset=norm_weight_offset,
                convrot_group_size=convrot_group_size,
                convrot_input_scale=convrot_input_scale,
            )
        else:
            out, qscale = _grouped_dynamic_conv1d_residual_op(
                input,
                base_kernel,
                delta_kernel,
                residual,
                block_size=block_size,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                norm_weight_offset=norm_weight_offset,
                convrot_group_size=convrot_group_size,
                convrot_input_scale=convrot_input_scale,
                return_output=call.return_output,
            )
    if prepare_for is None:
        return out if (residual is None or norm_eps is not None) else residual
    return wrap_prepared_activation(
        out,
        logical_dtype=input.dtype,
        leading_shape=tuple(input.shape[:-1]),
        in_features=input.shape[-1],
        group_size=convrot_group_size,
        scale=qscale if convrot_group_size > 0 else None,
        input_scale_source=convrot_input_scale,
    )


__all__ = ["grouped_dynamic_conv1d"]
