"""Portable FP32 PyTorch reference for fused MoE routing."""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F  # noqa: N812

from .validation import MoERouterScoring, validate_moe_router, validate_moe_router_scoring

_RENORM_EPS = 1e-20


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[object]:
    if device.type in ("cpu", "cuda"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _stable_topk(values: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic top-k breaking equal-value ties by lowest expert index."""
    sorted_vals, sorted_ids = torch.sort(values, dim=-1, descending=True, stable=True)
    return sorted_vals[..., :top_k], sorted_ids[..., :top_k]


def moe_router_topk_reference(
    logits: torch.Tensor,
    *,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: MoERouterScoring = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply FP32 router scoring, top-k selection, renormalization, and scaling to logits.

    Args:
        logits: Router logits of shape ``[..., num_experts]``.
        top_k: Number of experts selected per token (``1 <= top_k <= num_experts``).
        bias: Optional additive logit bias ``[num_experts]``.
        scoring: ``"softmax"`` or ``"sigmoid"``.
        renormalize: Whether to normalize selected weights so they sum to 1 before scaling.
        correction_bias: Optional selection-only bias ``[num_experts]`` added to routing
            scores strictly for expert selection (weights come from unbiased scores).
        scaling_factor: Scalar multiplier applied to the final routing weights.

    Returns:
        ``(topk_ids, topk_weights)`` with shapes ``[..., top_k]`` in ``int32`` and ``float32``.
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

        return topk_ids.to(torch.int32).contiguous(), topk_weights.to(torch.float32).contiguous()


def moe_router_reference(
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    weight: torch.Tensor,
    *,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: MoERouterScoring = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference FP32 MoE router projection, scoring, top-k selection, and weighting."""
    resolved_scoring, resolved_scale = validate_moe_router(
        input,
        weight,
        top_k=top_k,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=correction_bias,
        scaling_factor=scaling_factor,
    )
    leading = input.shape[:-1]
    if input.numel() == 0:
        return (
            torch.empty((*leading, top_k), dtype=torch.int32, device=input.device),
            torch.empty((*leading, top_k), dtype=torch.float32, device=input.device),
        )
    with _autocast_disabled(input.device):
        logits = F.linear(input.to(torch.float32), weight.to(torch.float32))
        return moe_router_topk_reference(
            logits,
            top_k=top_k,
            bias=bias,
            scoring=resolved_scoring,
            renormalize=renormalize,
            correction_bias=correction_bias,
            scaling_factor=resolved_scale,
        )


__all__ = [
    "MoERouterScoring",
    "moe_router_reference",
    "moe_router_topk_reference",
]
