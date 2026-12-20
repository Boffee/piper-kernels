"""Pure-PyTorch FP32 reference implementation ("answer key") for grouped dynamic 1-D conv."""

from __future__ import annotations

import torch

from piper_kernels._rms_norm.reference import rms_norm_reference
from piper_kernels._rms_norm.validation import Norm


def grouped_dynamic_conv1d_reference(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int | None = None,
    residual: torch.Tensor | None = None,
    norm: Norm | None = None,
) -> torch.Tensor:
    """Compute exact FP32-accumulated block-local grouped dynamic causal 1-D convolution.

    Matches the production Triton kernels, including optional ``base_kernel=None`` (pure
    dynamic conv), in-place ``residual`` update, and optional post-residual ``Norm.rms``
    scaling (rounding through ``input.dtype`` before RMSNorm so fused and unfused paths match).
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    seq_len = x.shape[-2]
    channels = x.shape[-1]
    kernel_size = delta_kernel.shape[-2]
    num_groups = delta_kernel.shape[-1]
    group_size = channels // num_groups

    if x.numel() == 0:
        if residual is not None and norm is None:
            return residual
        return torch.empty(orig_shape, dtype=orig_dtype, device=x.device)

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
            return residual
        return rms_norm_reference(
            residual,
            norm._weight,
            eps=norm._eps_value,
            weight_offset=norm._weight_offset_value,
        )

    conv_out = acc.reshape(orig_shape).to(orig_dtype)
    if norm is None:
        return conv_out
    return rms_norm_reference(
        conv_out,
        norm._weight,
        eps=norm._eps_value,
        weight_offset=norm._weight_offset_value,
    )


__all__ = ["grouped_dynamic_conv1d_reference"]
