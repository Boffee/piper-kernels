"""Portable FP32 PyTorch reference for fused MoE routing."""

from __future__ import annotations

import contextlib
from typing import overload

import torch
import torch.nn.functional as F  # noqa: N812

from piper_kernels._input_activations import PreparedActivation
from piper_kernels.weights._convrot._rotation import rotate_groups
from piper_kernels.weights._convrot.int8._quantization import dynamic_quantize_rows

from .validation import (
    MoERouterScoring,
    validate_moe_router,
    validate_moe_router_prepare_for,
    validate_moe_router_scoring,
)

_RENORM_EPS = 1e-20


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[object]:
    if device.type in ("cpu", "cuda"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _stable_topk(values: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic top-k breaking equal-value ties by lowest expert index."""
    sorted_vals, sorted_ids = torch.sort(values, dim=-1, descending=True, stable=True)
    return sorted_vals[..., :top_k], sorted_ids[..., :top_k]


def _append_shared_experts_reference(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    num_shared_experts: int,
    shared_logits: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if num_shared_experts == 0:
        return topk_ids.contiguous(), topk_weights.contiguous()
    leading = topk_ids.shape[:-1]
    device = topk_ids.device
    shared_ids = torch.arange(
        num_experts,
        num_experts + num_shared_experts,
        device=device,
        dtype=torch.int32,
    ).expand(*leading, num_shared_experts)
    if shared_logits is not None:
        shared_weights = torch.sigmoid(shared_logits.to(torch.float32))
        if shared_weights.shape[-1] == 1 and num_shared_experts > 1:
            shared_weights = shared_weights.expand(*leading, num_shared_experts)
    else:
        shared_weights = torch.ones(
            (*leading, num_shared_experts), dtype=torch.float32, device=device
        )
    return (
        torch.cat((topk_ids, shared_ids), dim=-1).contiguous(),
        torch.cat((topk_weights, shared_weights), dim=-1).contiguous(),
    )


def moe_router_topk_reference(
    logits: torch.Tensor,
    *,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: MoERouterScoring = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
    num_shared_experts: int = 0,
    shared_logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply FP32 router scoring, top-k selection, renormalization, scaling, and shared append.

    Args:
        logits: Router logits of shape ``[..., num_experts]``.
        top_k: Number of experts selected per token (``1 <= top_k <= num_experts``).
        bias: Optional additive logit bias ``[num_experts]``.
        scoring: ``"softmax"`` or ``"sigmoid"``.
        renormalize: Whether to normalize selected weights so they sum to 1 before scaling.
        correction_bias: Optional selection-only bias ``[num_experts]`` added to routing
            scores strictly for expert selection (weights come from unbiased scores).
        scaling_factor: Scalar multiplier applied to the routed top-k weights.
        num_shared_experts: Number of always-on shared expert slots appended after ``top_k``
            with logical expert IDs ``[num_experts, ..., num_experts + num_shared_experts - 1]``.
        shared_logits: Optional pre-sigmoid shared-expert gate logits ``[..., 1]`` or
            ``[..., num_shared_experts]``; when ``None``, shared weights default to ``1.0``.

    Returns:
        ``(topk_ids, topk_weights)`` with shapes ``[..., top_k + num_shared_experts]`` in
        ``int32`` and ``float32``.
    """
    resolved_scoring = validate_moe_router_scoring(scoring)
    with _autocast_disabled(logits.device):
        z = logits.to(torch.float32)
        if bias is not None:
            z = z + bias.to(torch.float32)

        if resolved_scoring == "softmax" and renormalize and correction_bias is None:
            # renorm(topk(softmax(z))) == softmax(topk(z)) while avoiding exp underflow ties.
            topk_logits, topk_ids = _stable_topk(z, top_k)
            topk_weights = torch.softmax(topk_logits, dim=-1)
        elif resolved_scoring == "sigmoid" and correction_bias is None:
            # Sigmoid is strictly monotonic; selecting on raw logits avoids fp32 saturation.
            topk_logits, topk_ids = _stable_topk(z, top_k)
            topk_weights = torch.sigmoid(topk_logits)
            if renormalize:
                topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(
                    _RENORM_EPS
                )
        else:
            scores = torch.softmax(z, dim=-1) if resolved_scoring == "softmax" else torch.sigmoid(z)
            selection = (
                scores if correction_bias is None else scores + correction_bias.to(torch.float32)
            )
            _, topk_ids = _stable_topk(selection, top_k)
            topk_weights = torch.gather(scores, -1, topk_ids)
            if renormalize:
                topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(
                    _RENORM_EPS
                )

        if scaling_factor != 1.0:
            topk_weights = topk_weights * scaling_factor

        return _append_shared_experts_reference(
            topk_ids.to(torch.int32),
            topk_weights.to(torch.float32),
            num_experts=logits.shape[-1],
            num_shared_experts=num_shared_experts,
            shared_logits=shared_logits,
        )


def _prepare_activation_reference(
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    *,
    group_size: int,
    input_scale: torch.Tensor | None,
    clone_dense: bool = False,
) -> PreparedActivation:
    leading = tuple(input.shape[:-1])
    hidden_size = input.shape[-1]
    if group_size == 0:
        resolved = input.resolve_neg().resolve_conj()
        dense_data = (
            resolved.clone(memory_format=torch.contiguous_format)
            if clone_dense
            else resolved.contiguous()
        )
        return PreparedActivation(
            format="dense",
            data=dense_data,
            logical_dtype=input.dtype,
            leading_shape=leading,
            in_features=hidden_size,
        )
    if input.numel() == 0:
        return PreparedActivation(
            format="convrot_int8",
            data=torch.empty((*leading, hidden_size), dtype=torch.int8, device=input.device),
            logical_dtype=input.dtype,
            leading_shape=leading,
            in_features=hidden_size,
            scale=torch.empty(leading, dtype=torch.float32, device=input.device),
            group_size=group_size,
            input_scale_source=input_scale,
        )
    with _autocast_disabled(input.device):
        x_2d = input.reshape(-1, hidden_size)
        rotated = rotate_groups(x_2d.to(torch.float32), group_size)
        if input_scale is not None:
            scale = input_scale.to(device=input.device, dtype=torch.float32).reshape(())
            qdata = (rotated / scale).round().clamp(-128, 127).to(torch.int8)
            row_scales = scale.expand(x_2d.shape[0]).contiguous()
        else:
            qdata, row_scales = dynamic_quantize_rows(rotated)
            row_scales = row_scales.squeeze(-1).contiguous()
    return PreparedActivation(
        format="convrot_int8",
        data=qdata.reshape((*leading, hidden_size)).contiguous(),
        logical_dtype=input.dtype,
        leading_shape=leading,
        in_features=hidden_size,
        scale=row_scales.reshape(leading).contiguous(),
        group_size=group_size,
        input_scale_source=input_scale,
    )


@overload
def moe_router_reference(
    input: torch.Tensor,
    weight: torch.Tensor,
    *,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: MoERouterScoring = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
    num_shared_experts: int | None = None,
    shared_gate_weight: torch.Tensor | None = None,
    prepare_for: None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def moe_router_reference(
    input: torch.Tensor,
    weight: torch.Tensor,
    *,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: MoERouterScoring = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
    num_shared_experts: int | None = None,
    shared_gate_weight: torch.Tensor | None = None,
    prepare_for: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, PreparedActivation]: ...


def moe_router_reference(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    weight: torch.Tensor,
    *,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: MoERouterScoring = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
    num_shared_experts: int | None = None,
    shared_gate_weight: torch.Tensor | None = None,
    prepare_for: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, PreparedActivation]:
    """Reference FP32 MoE router projection, scoring, top-k selection, and shared-expert append."""
    resolved_scoring, resolved_scale, resolved_shared = validate_moe_router(
        input,
        weight,
        top_k=top_k,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=correction_bias,
        scaling_factor=scaling_factor,
        num_shared_experts=num_shared_experts,
        shared_gate_weight=shared_gate_weight,
    )
    prep_group_size = 0
    prep_input_scale: torch.Tensor | None = None
    if prepare_for is not None:
        prep_group_size, prep_input_scale = validate_moe_router_prepare_for(
            prepare_for, input=input
        )
    leading = input.shape[:-1]
    total_k = top_k + resolved_shared
    if input.numel() == 0:
        ids = torch.empty((*leading, total_k), dtype=torch.int32, device=input.device)
        wts = torch.empty((*leading, total_k), dtype=torch.float32, device=input.device)
        if prepare_for is not None:
            return (
                ids,
                wts,
                _prepare_activation_reference(
                    input,
                    group_size=prep_group_size,
                    input_scale=prep_input_scale,
                    clone_dense=prepare_for.ndim == 3,
                ),
            )
        return ids, wts
    with _autocast_disabled(input.device):
        x_f32 = input.to(torch.float32)
        logits = F.linear(x_f32, weight.to(torch.float32))
        shared_logits = (
            F.linear(x_f32, shared_gate_weight.to(torch.float32))
            if shared_gate_weight is not None
            else None
        )
        ids, wts = moe_router_topk_reference(
            logits,
            top_k=top_k,
            bias=bias,
            scoring=resolved_scoring,
            renormalize=renormalize,
            correction_bias=correction_bias,
            scaling_factor=resolved_scale,
            num_shared_experts=resolved_shared,
            shared_logits=shared_logits,
        )
    if prepare_for is not None:
        return (
            ids,
            wts,
            _prepare_activation_reference(
                input,
                group_size=prep_group_size,
                input_scale=prep_input_scale,
                clone_dense=prepare_for.ndim == 3,
            ),
        )
    return ids, wts


__all__ = [
    "MoERouterScoring",
    "moe_router_reference",
    "moe_router_topk_reference",
]
