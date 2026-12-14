"""Triton-free portable PyTorch references for Hyper-Connections stream operators.

Every reference accumulates in FP32 under disabled autocast and avoids host
readbacks so CPU execution, numerical verification, and compiler tracing share
one exact mathematical contract.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Literal, overload

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._rms_norm.reference import (
    ResidualScaleMode,
    apply_residual_combine_reference,
    rms_norm_reference,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import QuantizedWeight


def _weight_as_fp32(weight: torch.Tensor) -> torch.Tensor:
    if isinstance(weight, ConvRotInt8Tensor):
        return weight.dequantize(output_dtype=torch.float32)
    if isinstance(weight, QuantizedWeight):
        return weight.dequantize().to(torch.float32)
    return weight.to(torch.float32)


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def hc_gate_mix_reference(
    gate: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Portable FP32-accumulated reference for ``(sigmoid(gate) * x).mean(dim=-2)``."""
    with _autocast_disabled(x.device):
        num_groups, hidden_dim = x.shape[-2], x.shape[-1]
        gate_view = (
            gate.unflatten(-1, (num_groups, hidden_dim)) if gate.ndim == x.ndim - 1 else gate
        )
        if x.numel() == 0:
            out = x.new_zeros((*x.shape[:-2], hidden_dim), dtype=torch.float32)
            if x.requires_grad:
                out = out + (x.to(torch.float32) * 0.0).sum()
            if gate.requires_grad:
                out = out + (gate_view.to(torch.float32) * 0.0).sum()
            return out.to(x.dtype)
        mixed = (torch.sigmoid(gate_view.to(torch.float32)) * x.to(torch.float32)).mean(dim=-2)
        return mixed.to(x.dtype)


@overload
def hc_prepare_reference(
    x: torch.Tensor,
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
def hc_prepare_reference(
    x: torch.Tensor,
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
def hc_prepare_reference(
    x: torch.Tensor,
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


def hc_prepare_reference(  # noqa: PLR0913
    x: torch.Tensor,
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
    """Portable FP32-accumulated reference for low-rank gated Hyper-Connections preparation."""
    with _autocast_disabled(x.device):
        has_norm = any(v is not None for v in (norm_weight, norm_eps, norm_weight_offset))
        if has_norm:
            x_streams = rms_norm_reference(
                x,
                norm_weight,
                eps=1e-6 if norm_eps is None else norm_eps,
                weight_offset=0.0 if norm_weight_offset is None else norm_weight_offset,
                residual=residual,
                residual_scale=residual_scale,
                residual_scale_mode=residual_scale_mode,
                residual_aux=residual_aux,
                residual_aux_gate=residual_aux_gate,
            )
            x_f32 = x_streams.to(torch.float32)
        elif residual is not None:
            if residual.numel() == 0:
                x_streams = residual
                x_f32 = residual.to(torch.float32)
            else:
                x_f32 = apply_residual_combine_reference(
                    x,
                    residual,
                    residual_scale=residual_scale,
                    residual_scale_mode=residual_scale_mode,
                    residual_aux=residual_aux,
                    residual_aux_gate=residual_aux_gate,
                )
                x_streams = residual
        else:
            x_streams = x
            x_f32 = x.to(torch.float32)

        leading = x_streams.shape[:-2]
        num_streams, hidden_dim = x_streams.shape[-2], x_streams.shape[-1]
        flat_dim = num_streams * hidden_dim
        x_flat = x_f32.reshape(*leading, flat_dim)

        resolved_down_scale = 1.0 if down_scale is None else down_scale
        h_low = (
            torch.matmul(x_flat, _weight_as_fp32(down_weight).transpose(-1, -2))
            * resolved_down_scale
        )
        if down_bias is not None:
            h_low = h_low + down_bias.to(torch.float32)
        if activation == "silu":
            h_low = F.silu(h_low)
        gate = torch.matmul(h_low, _weight_as_fp32(up_weight).transpose(-1, -2))
        if up_bias is not None:
            gate = gate + up_bias.to(torch.float32)
        gate_view = gate.reshape(*leading, num_streams, hidden_dim)
        branch_in = (torch.sigmoid(gate_view) * x_f32).mean(dim=-2).to(x.dtype)

        if inject_weight is None:
            return branch_in

        inject_logits = torch.matmul(x_flat, _weight_as_fp32(inject_weight).transpose(-1, -2))
        if inject_bias is not None:
            inject_logits = inject_logits + inject_bias.to(torch.float32)
        return branch_in, inject_logits.to(x.dtype)


def mhc_prepare_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    norm_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    sinkhorn_eps: float = 1e-6,
    post_scale: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Portable FP32 reference for Manifold-Constrained Hyper-Connections preparation."""
    with _autocast_disabled(x.device):
        leading = x.shape[:-2]
        num_streams, hidden_dim = x.shape[-2], x.shape[-1]
        flat_dim = num_streams * hidden_dim

        x_f32 = x.to(torch.float32)
        x_flat = x_f32.reshape(*leading, flat_dim)
        rms = torch.rsqrt(x_flat.square().mean(dim=-1, keepdim=True) + norm_eps)
        phi = torch.matmul(x_flat * rms, weight.to(torch.float32).transpose(-1, -2))
        if bias is not None:
            phi = phi + bias.to(torch.float32)

        h_pre = torch.sigmoid(phi[..., :num_streams])
        h_post = post_scale * torch.sigmoid(phi[..., num_streams : 2 * num_streams])
        res_logits = phi[..., 2 * num_streams :].reshape(*leading, num_streams, num_streams)

        if x.numel() == 0:
            layer_in = (h_pre.unsqueeze(-1) * x_f32).sum(dim=-2).to(x.dtype)
            return layer_in, res_logits, h_post

        mat_max = res_logits.amax(dim=(-2, -1), keepdim=True)
        m = torch.exp(res_logits - mat_max)
        for _ in range(sinkhorn_iters):
            m = m / (m.sum(dim=-1, keepdim=True) + sinkhorn_eps)
            m = m / (m.sum(dim=-2, keepdim=True) + sinkhorn_eps)

        layer_in = (h_pre.unsqueeze(-1) * x_f32).sum(dim=-2).to(x.dtype)
        return layer_in, m, h_post


def mhc_combine_reference(
    x: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Portable FP32 reference for ``h_res @ x + h_post * branch_out``."""
    with _autocast_disabled(x.device):
        x_f32 = x.to(torch.float32)
        br_f32 = branch_out.to(torch.float32)
        hr_f32 = h_res.to(torch.float32)
        hp_f32 = h_post.to(torch.float32)
        mixed = (torch.matmul(hr_f32, x_f32) + hp_f32.unsqueeze(-1) * br_f32.unsqueeze(-2)).to(
            x.dtype
        )
        if out is not None:
            out.copy_(mixed)
            return out
        return mixed


__all__ = [
    "hc_gate_mix_reference",
    "hc_prepare_reference",
    "mhc_combine_reference",
    "mhc_prepare_reference",
]
