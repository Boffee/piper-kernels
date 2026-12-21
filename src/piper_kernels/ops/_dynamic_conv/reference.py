"""Pure-PyTorch FP32 reference implementation ("answer key") for grouped dynamic 1-D conv."""

from __future__ import annotations

import dataclasses
from typing import overload

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._rms_norm.reference import rms_norm_reference
from piper_kernels._rms_norm.validation import Norm
from piper_kernels.weights._convrot._prepare import prepare_activation_reference

from .validation import validate_dynamic_conv_prepare_for


@overload
def grouped_dynamic_conv1d_reference(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None = None,
    residual: torch.Tensor | None = None,
    norm: Norm | None = None,
    prepare_for: None = None,
) -> torch.Tensor: ...


@overload
def grouped_dynamic_conv1d_reference(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None = None,
    residual: torch.Tensor | None = None,
    norm: Norm | None = None,
    prepare_for: torch.Tensor,
) -> PreparedActivation: ...


@overload
def grouped_dynamic_conv1d_reference(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None = None,
    residual: torch.Tensor | None = None,
    norm: Norm | None = None,
    prepare_for: torch.Tensor | None = None,
) -> torch.Tensor | PreparedActivation: ...


def grouped_dynamic_conv1d_reference(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None = None,
    residual: torch.Tensor | None = None,
    norm: Norm | None = None,
    prepare_for: torch.Tensor | None = None,
) -> torch.Tensor | PreparedActivation:
    """Compute exact FP32-accumulated block-local grouped dynamic causal 1-D convolution.

    Matches the production Triton kernels, including optional ``base_kernel=None`` (pure
    dynamic conv), in-place ``residual`` update, optional post-residual ``Norm.rms``
    scaling (rounding through ``input.dtype`` before RMSNorm so fused and unfused paths match),
    and optional ConvRot / unquantized ``prepare_for`` activation snapshots.
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    seq_len = x.shape[-2]
    channels = x.shape[-1]
    kernel_size = delta_kernel.shape[-2]
    num_groups = delta_kernel.shape[-1]
    group_size = channels // num_groups

    convrot_group_size = 0
    convrot_input_scale: torch.Tensor | None = None
    if prepare_for is not None:
        convrot_group_size, convrot_input_scale = validate_dynamic_conv_prepare_for(
            prepare_for, x=x
        )

    def _finalize(out: torch.Tensor) -> torch.Tensor | PreparedActivation:
        if prepare_for is None:
            return out
        prepared = prepare_activation_reference(
            out,
            group_size=convrot_group_size,
            input_scale=convrot_input_scale,
            clone_unquantized=residual is not None and norm is None,
        )
        if prepared.logical_dtype is not orig_dtype:
            return dataclasses.replace(prepared, logical_dtype=orig_dtype)
        return prepared

    def _apply_norm(h: torch.Tensor) -> torch.Tensor:
        assert norm is not None
        # Keep post-RMSNorm activations in FP32 when fused directly into ConvRot INT8
        # preparation, matching the Triton row kernel and ``prepare_input(..., norm=...)``.
        norm_in = h.to(torch.float32) if convrot_group_size > 0 else h
        return rms_norm_reference(
            norm_in,
            norm._weight,
            eps=norm._eps_value,
            weight_offset=norm._weight_offset_value,
        )

    if x.numel() == 0:
        out = (
            residual
            if (residual is not None and norm is None)
            else torch.empty(orig_shape, dtype=orig_dtype, device=x.device)
        )
        return _finalize(out)

    resolved_block = seq_len if block_size is None else block_size
    x_3d = x.reshape(-1, seq_len, channels).to(torch.float32)
    base_f = None if base_kernel is None else base_kernel.to(torch.float32)
    delta_f = delta_kernel.reshape(-1, seq_len, kernel_size, num_groups).to(torch.float32)
    delta_expanded = delta_f.repeat_interleave(group_size, dim=-1)

    def _coeff(tap: int) -> torch.Tensor:
        d = delta_expanded[:, :, tap, :]
        return d if base_f is None else (base_f[tap].view(1, 1, channels) + d)

    pos = torch.arange(seq_len, device=x.device) % resolved_block
    acc = _coeff(0) * x_3d
    for tap in range(1, kernel_size):
        if tap >= seq_len:
            break
        shifted = torch.zeros_like(x_3d)
        shifted[:, tap:, :] = x_3d[:, :-tap, :]
        valid = (pos >= tap).view(1, seq_len, 1)
        acc = acc + torch.where(valid, _coeff(tap) * shifted, 0.0)

    if residual is not None:
        h = (residual.to(torch.float32) + acc.reshape(orig_shape)).to(orig_dtype)
        residual.copy_(h)
        if norm is None:
            return _finalize(residual)
        return _finalize(_apply_norm(residual))

    conv_out = acc.reshape(orig_shape).to(orig_dtype)
    if norm is None:
        return _finalize(conv_out)
    return _finalize(_apply_norm(conv_out))


__all__ = ["grouped_dynamic_conv1d_reference"]
