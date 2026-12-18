"""Triton-free portable PyTorch references for Hyper-Connections and multi-stream residual ops.

Every reference accumulates in FP32 under disabled autocast and avoids host
readbacks so CPU execution, numerical verification, and compiler tracing share
one exact mathematical contract.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Literal, overload

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._rms_norm.validation import Norm, validate_norm_instance
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import QuantizedWeight

from .validation import ResidualScaleMode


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


def _apply_optional_rms_norm_f32(
    x_f32: torch.Tensor,
    norm: Norm | None,
) -> torch.Tensor:
    if norm is None:
        return x_f32
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + norm._eps_value)
    out = x_f32 * inv_rms
    weight = norm._weight
    if weight is not None:
        scale = weight.to(torch.float32)
        offset = norm._weight_offset_value
        if torch.compiler.is_compiling() or offset != 0.0:
            scale = scale + offset
        out = out * scale
    return out


def apply_hc_residual_combine_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    *,
    residual_scale: torch.Tensor | None,
    residual_scale_mode: ResidualScaleMode,
) -> torch.Tensor:
    """In-place FP32-accumulated HC residual combine returning rounded stream tensor as FP32."""
    delta_f32 = x.to(torch.float32)
    if residual_scale is not None:
        scale_f32 = residual_scale.to(torch.float32)
        if residual_scale_mode == "hc_sigmoid":
            scale_f32 = 2.0 * torch.sigmoid(scale_f32 / residual.shape[-2])
        delta_f32 = delta_f32.unsqueeze(-2) * scale_f32.unsqueeze(-1)
    updated = (residual.to(torch.float32) + delta_f32).to(residual.dtype)
    residual.copy_(updated)
    return updated.to(torch.float32)


def hc_prologue_reference(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    norm: Norm | None = None,
) -> torch.Tensor:
    """Portable FP32 reference for standalone ``hc_prepare`` residual + per-stream RMSNorm."""
    out_shape = residual.shape if residual is not None else x.shape
    with _autocast_disabled(x.device):
        if x.numel() == 0 or (residual is not None and residual.numel() == 0):
            if norm is None and residual is not None:
                return residual
            out = x.new_zeros(out_shape, dtype=torch.float32)
            if x.requires_grad:
                out = out + (x.to(torch.float32) * 0.0).sum()
            if norm is not None and norm._weight is not None:
                out = out + norm._weight.to(torch.float32) * 0.0
            return out.to(x.dtype)
        if residual is not None:
            x_f32 = apply_hc_residual_combine_reference(
                x,
                residual,
                residual_scale=residual_scale,
                residual_scale_mode=residual_scale_mode,
            )
            if norm is None:
                return residual
        else:
            x_f32 = x.to(torch.float32)
        return _apply_optional_rms_norm_f32(x_f32, norm).to(x.dtype)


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
    norm: Norm | None = None,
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
    norm: Norm | None = None,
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
    norm: Norm | None = None,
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
    norm: Norm | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Portable FP32-accumulated reference for low-rank gated Hyper-Connections preparation."""
    resolved_norm = (
        None
        if norm is None
        else validate_norm_instance(
            norm, operator="hc_prepare_reference", allowed_names=("rms",), allow_gate=False
        )
    )
    with _autocast_disabled(x.device):
        if resolved_norm is not None or residual is not None:
            x_streams = hc_prologue_reference(
                x,
                residual=residual,
                residual_scale=residual_scale,
                residual_scale_mode=residual_scale_mode,
                norm=resolved_norm,
            )
            x_f32 = x_streams.to(torch.float32)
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


def stream_combine_reference(
    streams: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    norm: Norm | None = None,
) -> torch.Tensor:
    """Portable FP32 reference for ``sum_g(h_pre[..., g] * streams[..., g, :])`` (+ RMSNorm)."""
    resolved_norm = (
        None
        if norm is None
        else validate_norm_instance(
            norm, operator="stream_combine_reference", allowed_names=("rms",), allow_gate=False
        )
    )
    with _autocast_disabled(streams.device):
        if streams.numel() == 0:
            out = streams.new_zeros((*streams.shape[:-2], streams.shape[-1]), dtype=torch.float32)
            if streams.requires_grad:
                out = out + (streams.to(torch.float32) * 0.0).sum()
            if h_pre.requires_grad:
                out = out + (h_pre.to(torch.float32) * 0.0).sum()
            if (
                resolved_norm is not None
                and resolved_norm._weight is not None
                and resolved_norm._weight.requires_grad
            ):
                out = out + resolved_norm._weight.to(torch.float32) * 0.0
            return out.to(streams.dtype)
        y_f32 = (h_pre.to(torch.float32).unsqueeze(-1) * streams.to(torch.float32)).sum(dim=-2)
        return _apply_optional_rms_norm_f32(y_f32, resolved_norm).to(streams.dtype)


@overload
def stream_step_reference(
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
def stream_step_reference(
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
def stream_step_reference(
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
def stream_step_reference(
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


def stream_step_reference(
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
    """Portable FP32 reference for fused stream update + optional 1-or-2 reads + RMSNorm(s)."""
    resolved_norm = (
        None
        if norm is None
        else validate_norm_instance(
            norm, operator="stream_step_reference", allowed_names=("rms",), allow_gate=False
        )
    )
    resolved_norm_aux = (
        None
        if norm_aux is None
        else validate_norm_instance(
            norm_aux, operator="stream_step_reference", allowed_names=("rms",), allow_gate=False
        )
    )
    with _autocast_disabled(streams.device):
        x_f32 = streams.to(torch.float32)
        br_f32 = branch_out.to(torch.float32)
        hp_f32 = h_post.to(torch.float32)
        if h_res is None:
            res_term = x_f32
        elif h_res.ndim == 1:
            res_term = h_res.to(torch.float32).unsqueeze(-1) * x_f32
        elif h_res.ndim == streams.ndim and h_res.shape[-1] == 1:
            res_term = h_res.to(torch.float32) * x_f32
        else:
            res_term = torch.matmul(h_res.to(torch.float32), x_f32)
        mixed = (res_term + hp_f32.unsqueeze(-1) * br_f32.unsqueeze(-2)).to(streams.dtype)
        if out is not None:
            out.copy_(mixed)
            updated = out
        else:
            updated = mixed
        if h_pre is None:
            return updated
        read = stream_combine_reference(updated, h_pre, norm=resolved_norm)
        if h_pre_aux is None:
            return updated, read
        aux_read = stream_combine_reference(updated, h_pre_aux, norm=resolved_norm_aux)
        return updated, read, aux_read


__all__ = [
    "apply_hc_residual_combine_reference",
    "hc_gate_mix_reference",
    "hc_prepare_reference",
    "hc_prologue_reference",
    "mhc_prepare_reference",
    "stream_combine_reference",
    "stream_step_reference",
]
