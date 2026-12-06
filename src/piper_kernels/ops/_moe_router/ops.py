"""Public API, ``torch.library.custom_op`` registration, and fake impl for ``moe_router``."""

from __future__ import annotations

import torch

from piper_kernels._triton import runtime
from piper_kernels._validation import reject_autograd

from . import kernels
from .validation import MoERouterScoring, validate_moe_router


@torch.library.custom_op("piper_kernels::moe_router", mutates_args=())
def _moe_router_op(
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    weight: torch.Tensor,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: str = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
    num_shared_experts: int | None = None,
    shared_gate_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    reject_autograd(
        input,
        weight,
        bias,
        correction_bias,
        shared_gate_weight,
        operator="moe_router",
    )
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
    total_k = top_k + resolved_shared
    if input.device.type == "meta":
        leading = input.shape[:-1]
        return (
            torch.empty((*leading, total_k), dtype=torch.int32, device=input.device),
            torch.empty((*leading, total_k), dtype=torch.float32, device=input.device),
        )
    if input.device.type != "cuda" or not runtime.supports_device(input.device):
        raise ValueError(f"moe_router requires a supported CUDA or ROCm GPU, got {input.device}")

    return kernels.moe_router_gpu(
        input,
        weight,
        top_k=top_k,
        bias=bias,
        scoring=resolved_scoring,
        renormalize=renormalize,
        correction_bias=correction_bias,
        scaling_factor=resolved_scale,
        num_shared_experts=resolved_shared,
        shared_gate_weight=shared_gate_weight,
    )


@_moe_router_op.register_fake
def _moe_router_fake(
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    weight: torch.Tensor,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: str = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
    num_shared_experts: int | None = None,
    shared_gate_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = (input, weight, bias, correction_bias, shared_gate_weight)
    reject_autograd(*tensors, operator="moe_router")
    _, _, resolved_shared = validate_moe_router(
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
    if input.device.type not in ("cuda", "meta"):
        raise ValueError(f"moe_router requires a supported CUDA or ROCm GPU, got {input.device}")
    leading = input.shape[:-1]
    total_k = top_k + resolved_shared
    return (
        torch.empty((*leading, total_k), dtype=torch.int32, device=input.device),
        torch.empty((*leading, total_k), dtype=torch.float32, device=input.device),
    )


def moe_router(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute MoE router top-k expert IDs and FP32 routing weights.

    Fuses router logit projection (``input @ weight.T + bias`` in FP32),
    ``softmax`` or ``sigmoid`` scoring, optional selection-only
    ``correction_bias`` (aux-loss-free load balancing), top-k selection,
    optional renormalization, ``scaling_factor`` multiplication, and optional
    always-on shared-expert appending (ungated weight ``1.0`` or sigmoid-gated
    ``sigmoid(input @ shared_gate_weight.T)``).

    Args:
        input: Hidden states of shape ``[..., hidden_size]`` in ``float16``,
            ``bfloat16``, or ``float32`` (arbitrary strided layouts supported).
        weight: Dense router gate weight ``[num_experts, hidden_size]`` matching
            ``input.dtype`` or in ``float32`` (mixed ``fp16/bf16`` input with
            ``float32`` router weight accumulates natively in FP32).
        top_k: Number of routed experts to select per token (``1 <= top_k <= num_experts``).
        bias: Optional 1-D additive logit bias ``[num_experts]``.
        scoring: Routing score function: ``"softmax"`` (default) or ``"sigmoid"``.
        renormalize: Whether to normalize each token's selected ``top_k`` routed weights
            to sum to 1 before applying ``scaling_factor`` (default ``True``; does not
            include appended shared experts).
        correction_bias: Optional 1-D selection-only bias ``[num_experts]`` added to
            routing scores strictly for top-k expert selection; returned weights use
            the unbiased scores.
        scaling_factor: Finite scalar multiplier applied to the final routed ``top_k``
            weights (default ``1.0``; does not scale appended shared experts).
        num_shared_experts: Optional number of always-on shared-expert slots appended
            after ``top_k`` with logical IDs ``[num_experts, ..., num_experts + S - 1]``.
            Defaults to ``0`` when ``shared_gate_weight`` is ``None`` and to
            ``shared_gate_weight.shape[0]`` when ``shared_gate_weight`` is provided.
            Pass ``num_shared_experts > 0`` without ``shared_gate_weight`` for ungated
            shared experts (weight ``1.0``), or with a 1-row ``shared_gate_weight`` to
            broadcast one sigmoid gate across ``num_shared_experts`` routed-width slices.
        shared_gate_weight: Optional 2-D sigmoid gate weight ``[num_shared_gates, hidden_size]``
            matching ``input.dtype`` or in ``float32``. When provided, appended shared
            experts receive FP32 ``sigmoid(input @ shared_gate_weight.T)``.

    Returns:
        ``(topk_ids, topk_weights)`` with shape ``(*input.shape[:-1], top_k + S)``:
        ``topk_ids`` in ``int32`` and ``topk_weights`` in ``float32``, ready to pass
        directly to :func:`~piper_kernels.ops.moe_ffn`.
    """
    reject_autograd(
        input,
        weight,
        bias,
        correction_bias,
        shared_gate_weight,
        operator="moe_router",
    )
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
    if input.device.type not in ("cuda", "meta"):
        raise ValueError(f"moe_router requires a supported CUDA or ROCm GPU, got {input.device}")
    return torch.ops.piper_kernels.moe_router.default(
        input,
        weight,
        top_k,
        bias,
        resolved_scoring,
        renormalize,
        correction_bias,
        resolved_scale,
        resolved_shared,
        shared_gate_weight,
    )


__all__ = [
    "MoERouterScoring",
    "moe_router",
]
