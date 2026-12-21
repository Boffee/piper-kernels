"""Public API, ``torch.library.custom_op`` registrations, and fake impls for dynamic conv1d."""

from __future__ import annotations

import torch

from piper_kernels._rms_norm.validation import Norm
from piper_kernels._validation import PrevalidationSlot, is_fake_or_compiling, reject_autograd

from . import dispatch
from .validation import (
    ValidatedDynamicConvArgs,
    parse_dynamic_conv_norm,
    require_supported_dynamic_conv_device,
    require_supported_dynamic_conv_target,
    validate_grouped_dynamic_conv1d,
)

_PREVALIDATED_DYNAMIC_CONV: PrevalidationSlot[tuple[ValidatedDynamicConvArgs, bool]] = (
    PrevalidationSlot("piper_grouped_dynamic_conv1d_validated_state")
)


def _validate_call(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float,
    consume_prevalidated: bool = False,
) -> tuple[ValidatedDynamicConvArgs, tuple[torch.Tensor | None, ...], bool]:
    tensors: tuple[torch.Tensor | None, ...] = (x, base_kernel, delta_kernel, residual, norm_weight)
    if consume_prevalidated:
        cached = _PREVALIDATED_DYNAMIC_CONV.consume(tensors)
        if cached is not None:
            validated, target_checked = cached
            return validated, tensors, target_checked
    reject_autograd(*tensors, operator="grouped_dynamic_conv1d")
    validated = validate_grouped_dynamic_conv1d(
        x,
        base_kernel,
        delta_kernel,
        block_size=block_size,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
    )
    require_supported_dynamic_conv_device(x.device, operator="grouped_dynamic_conv1d")
    return validated, tensors, False


def _empty_result(
    x: torch.Tensor, residual: torch.Tensor | None, norm_eps: float | None
) -> torch.Tensor:
    if residual is not None and norm_eps is None:
        return x.new_empty((0,))
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


def _run_op(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float,
) -> torch.Tensor:
    validated, _, target_checked = _validate_call(
        x,
        base_kernel,
        delta_kernel,
        block_size=block_size,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
        consume_prevalidated=True,
    )
    if not target_checked:
        require_supported_dynamic_conv_target(x.device, operator="grouped_dynamic_conv1d")
    assert isinstance(validated.resolved_block_size, int)
    return dispatch.launch_grouped_dynamic_conv1d(
        x,
        base_kernel,
        delta_kernel,
        block_size=validated.resolved_block_size,
        residual=residual,
        norm_weight=validated.norm_weight,
        norm_eps=validated.norm_eps,
        norm_weight_offset=validated.norm_weight_offset,
    )


def _fake_op(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float,
) -> torch.Tensor:
    _validate_call(
        x,
        base_kernel,
        delta_kernel,
        block_size=block_size,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
    )
    return _empty_result(x, residual, norm_eps)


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
) -> torch.Tensor:
    return _run_op(
        input,
        base_kernel,
        delta_kernel,
        block_size=block_size,
        residual=None,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
    )


@_grouped_dynamic_conv1d_op.register_fake
def _grouped_dynamic_conv1d_fake(
    input: torch.Tensor,  # noqa: A002 - match custom_op schema
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    block_size: int | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float = 0.0,
) -> torch.Tensor:
    return _fake_op(
        input,
        base_kernel,
        delta_kernel,
        block_size=block_size,
        residual=None,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
    )


@torch.library.custom_op(
    "piper_kernels::grouped_dynamic_conv1d_residual_", mutates_args=("residual",)
)
def _grouped_dynamic_conv1d_residual_op(
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional input naming
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    residual: torch.Tensor,
    block_size: int | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float = 0.0,
) -> torch.Tensor:
    return _run_op(
        input,
        base_kernel,
        delta_kernel,
        block_size=block_size,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
    )


@_grouped_dynamic_conv1d_residual_op.register_fake
def _grouped_dynamic_conv1d_residual_fake(
    input: torch.Tensor,  # noqa: A002 - match custom_op schema
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    residual: torch.Tensor,
    block_size: int | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float = 0.0,
) -> torch.Tensor:
    return _fake_op(
        input,
        base_kernel,
        delta_kernel,
        block_size=block_size,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
    )


def grouped_dynamic_conv1d(
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional input naming
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None = None,
    residual: torch.Tensor | None = None,
    norm: Norm | None = None,
) -> torch.Tensor:
    """Apply block-local grouped dynamic causal 1-D convolution with optional residual and RMSNorm.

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
            is ``None``, returns ``residual``.
        norm: Optional ungated :meth:`Norm.rms` specification applied after convolution (or
            after the in-place ``residual`` update, matching rounding through ``input.dtype``)
            in one fused Triton kernel.

    Returns:
        Output tensor of shape ``input.shape`` and dtype ``input.dtype``:
        ``conv_out`` (when both ``residual`` and ``norm`` are ``None``),
        ``norm(conv_out)`` (when ``residual is None`` and ``norm`` is provided),
        the updated ``residual`` tensor (when ``residual`` is provided and ``norm is None``),
        or ``norm(residual)`` (when both ``residual`` and ``norm`` are provided).
    """
    norm_weight, norm_eps, norm_weight_offset = parse_dynamic_conv_norm(norm)
    validated, tensors, _ = _validate_call(
        input,
        base_kernel,
        delta_kernel,
        block_size=block_size,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
    )
    target_checked = (
        residual is not None and input.device.type == "cuda" and not is_fake_or_compiling(tensors)
    )
    if target_checked:
        # Validate target before ADInplaceOrView bumps residual._version on unsupported GPUs.
        require_supported_dynamic_conv_target(input.device, operator="grouped_dynamic_conv1d")
    with _PREVALIDATED_DYNAMIC_CONV.bind(tensors, (validated, target_checked)):
        if residual is None:
            return _grouped_dynamic_conv1d_op(
                input,
                base_kernel,
                delta_kernel,
                block_size=block_size,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                norm_weight_offset=norm_weight_offset,
            )
        out = _grouped_dynamic_conv1d_residual_op(
            input,
            base_kernel,
            delta_kernel,
            residual,
            block_size=block_size,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_weight_offset=norm_weight_offset,
        )
    return out if norm_eps is not None else residual


__all__ = ["grouped_dynamic_conv1d"]
