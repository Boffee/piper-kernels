"""Triton-free portable PyTorch reference for generalized single-stream normalization."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._validation import autocast_disabled

from .validation import Norm, NormGateType, unflatten_grouped_in_row


def apply_core_norm(x: torch.Tensor, spec: Norm) -> torch.Tensor:
    """Apply RMSNorm or LayerNorm (with optional static weight/bias) in ``x``'s float dtype."""
    calc_dtype = x.dtype
    if spec.name == "layer":
        centered = x - x.mean(dim=-1, keepdim=True)
        inv_std = torch.rsqrt(centered.pow(2).mean(dim=-1, keepdim=True) + spec._eps_value)
        out = centered * inv_std
    else:
        inv_std = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + spec._eps_value)
        out = x * inv_std
    weight = spec._weight
    if weight is not None:
        scale = weight.to(device=x.device, dtype=calc_dtype)
        offset = spec._weight_offset_value
        # Avoid branching on SymFloat under torch.compile(dynamic=True).
        if torch.compiler.is_compiling() or isinstance(offset, torch.SymFloat) or offset != 0.0:
            scale = scale + offset
        out = out * scale
    bias = spec._bias
    if bias is not None:
        out = out + bias.to(device=x.device, dtype=calc_dtype)
    return out


def _select_mod_f32(
    tensor: torch.Tensor,
    indices: torch.Tensor | None,
    leading_shape: tuple[int | torch.SymInt, ...],
    *,
    device: torch.device,
    python_indexing: bool,
) -> torch.Tensor:
    if indices is None:
        return tensor.to(device=device, dtype=torch.float32)
    flat_idx = indices.to(device=tensor.device).reshape(-1)
    if python_indexing:
        flat_idx = torch.where(flat_idx < 0, flat_idx + tensor.shape[0], flat_idx)
    return (
        tensor.index_select(0, flat_idx)
        .reshape(*leading_shape, tensor.shape[-1])
        .to(device=device, dtype=torch.float32)
    )


def _empty_norm_output(
    x: torch.Tensor,
    spec: Norm | None,
) -> torch.Tensor:
    out = x.new_zeros(x.shape, dtype=torch.float32)
    if x.requires_grad:
        out = out + (x.to(torch.float32) * 0.0).sum()
    if spec is not None:
        for _, tensor in spec._iter_tensors():
            if tensor.requires_grad:
                out = out + (tensor.to(torch.float32) * 0.0).sum()
    return out.to(x.dtype)


def norm_reference(
    x: torch.Tensor,
    spec: Norm | None = None,
    *,
    residual: torch.Tensor | None = None,
    input_norm: Norm | None = None,
) -> torch.Tensor:
    """Portable FP32 reference for RMSNorm, LayerNorm, grouped, gated, AdaLN, and sandwich norm."""
    with autocast_disabled(x.device):
        if x.numel() == 0:
            return _empty_norm_output(x, spec)

        x_f32 = x.to(torch.float32)
        if input_norm is not None:
            x_f32 = apply_core_norm(x_f32, input_norm)
        if residual is not None:
            updated = (residual.to(torch.float32) + x_f32).to(residual.dtype)
            residual.copy_(updated)
            if spec is None:
                return updated
            x_f32 = updated.to(torch.float32)
        elif spec is None:
            return x_f32.to(x.dtype)

        gate = spec._gate
        gate_act: torch.Tensor | None = None
        if gate is not None:
            gate_f32 = gate.to(device=x_f32.device, dtype=torch.float32)
            gate_act = F.silu(gate_f32) if spec._gate_type == "silu" else torch.sigmoid(gate_f32)
            if not spec._norm_before_gate:
                x_f32 = x_f32 * gate_act

        out = apply_core_norm(x_f32, spec)

        if gate_act is not None and spec._norm_before_gate:
            out = out * gate_act

        if spec.is_modulated:
            leading_shape = tuple(x.shape[:-1])
            if spec._mod_scale is not None:
                scale = _select_mod_f32(
                    spec._mod_scale,
                    spec._mod_indices,
                    leading_shape,
                    device=x_f32.device,
                    python_indexing=spec._mod_python_indexing,
                )
                s_offset = spec._mod_scale_offset_value
                if (
                    torch.compiler.is_compiling()
                    or isinstance(s_offset, torch.SymFloat)
                    or s_offset != 0.0
                ):
                    scale = scale + s_offset
                out = out * scale
            if spec._mod_shift is not None:
                shift = _select_mod_f32(
                    spec._mod_shift,
                    spec._mod_indices,
                    leading_shape,
                    device=x_f32.device,
                    python_indexing=spec._mod_python_indexing,
                )
                out = out + shift

        return out.to(x.dtype)


def apply_grouped_norm_reference(
    x: torch.Tensor,
    spec: Norm | None,
    *,
    grouped_in_row: bool = False,
    flatten_groups: bool = False,
) -> torch.Tensor:
    """Apply optional normalization (including grouped-in-row / flatten-groups) in pure PyTorch."""
    if spec is None:
        return x
    if grouped_in_row and not flatten_groups:
        x_unflat, norm_in = unflatten_grouped_in_row(x, spec)
        return norm_reference(x_unflat, norm_in).flatten(-2)
    normed = norm_reference(x, spec)
    return normed.flatten(-2) if flatten_groups else normed


__all__ = [
    "NormGateType",
    "apply_core_norm",
    "apply_grouped_norm_reference",
    "norm_reference",
]
