"""Public API, ``torch.library.custom_op`` registration, and fake impl for ``moe_router``."""

from __future__ import annotations

from typing import overload

import torch
import torch.nn.functional as F  # noqa: N812

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._validation import (
    PrevalidationSlot,
    autocast_disabled,
    in_fake_mode,
    is_unfused_linear_inputs,
    reject_autograd,
)
from piper_kernels.weights._convrot._prepare import wrap_prepared_activation
from piper_kernels.weights._dispatch import QuantizedWeight

from . import dispatch
from .reference import moe_router_topk_reference
from .validation import (
    MoERouterScoring,
    require_supported_moe_router_device,
    require_supported_moe_router_target,
    validate_moe_router,
    validate_moe_router_convrot_prep,
    validate_moe_router_prepare_for,
)

_PREVALIDATED_MOE_ROUTER: PrevalidationSlot[tuple[MoERouterScoring, float, int, int]] = (
    PrevalidationSlot("moe_router_validated_state")
)


def _alloc_router_outputs(
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    *,
    total_k: int,
    convrot_group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    leading = input.shape[:-1]
    device = input.device
    ids = torch.empty((*leading, total_k), dtype=torch.int32, device=device)
    weights = torch.empty((*leading, total_k), dtype=torch.float32, device=device)
    if convrot_group_size > 0:
        qdata = torch.empty((*leading, input.shape[-1]), dtype=torch.int8, device=device)
        scale = torch.empty(leading, dtype=torch.float32, device=device)
    else:
        qdata = torch.empty((0,), dtype=torch.int8, device=device)
        scale = torch.empty((0,), dtype=torch.float32, device=device)
    return ids, weights, qdata, scale


def _validate_router_op(  # noqa: PLR0913 - mirrors custom_op schema
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    weight: torch.Tensor,
    *,
    top_k: int,
    bias: torch.Tensor | None,
    scoring: str,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    scaling_factor: float,
    num_shared_experts: int | None,
    shared_gate_weight: torch.Tensor | None,
    convrot_group_size: int,
    convrot_input_scale: torch.Tensor | None,
) -> tuple[MoERouterScoring, float, int, int]:
    tensors = (input, weight, bias, correction_bias, shared_gate_weight, convrot_input_scale)
    reject_autograd(*tensors, operator="moe_router")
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
    resolved_group_size = validate_moe_router_convrot_prep(
        convrot_group_size,
        convrot_input_scale,
        hidden_size=input.shape[-1],
        device=input.device,
    )
    require_supported_moe_router_device(input.device)
    return resolved_scoring, resolved_scale, resolved_shared, resolved_group_size


@torch.library.custom_op("piper_kernels::moe_router", mutates_args=())
def _moe_router_op(  # noqa: PLR0913, PLR0917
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
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tensors = (input, weight, bias, correction_bias, shared_gate_weight, convrot_input_scale)
    cached = _PREVALIDATED_MOE_ROUTER.consume(tensors)
    if cached is None:
        resolved_scoring, resolved_scale, resolved_shared, resolved_group_size = (
            _validate_router_op(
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
                convrot_group_size=convrot_group_size,
                convrot_input_scale=convrot_input_scale,
            )
        )
    else:
        resolved_scoring, resolved_scale, resolved_shared, resolved_group_size = cached
    require_supported_moe_router_target(input.device)

    return dispatch.moe_router_dispatch(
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
        convrot_group_size=resolved_group_size,
        convrot_input_scale=convrot_input_scale,
    )


@_moe_router_op.register_fake
def _moe_router_fake(  # noqa: PLR0913, PLR0917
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
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, resolved_shared, resolved_group_size = _validate_router_op(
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
        convrot_group_size=convrot_group_size,
        convrot_input_scale=convrot_input_scale,
    )
    return _alloc_router_outputs(
        input, total_k=top_k + resolved_shared, convrot_group_size=resolved_group_size
    )


@overload
def moe_router(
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
def moe_router(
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


@overload
def moe_router(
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
    prepare_for: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, PreparedActivation]: ...


def moe_router(  # noqa: PLR0913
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
    """Compute MoE router top-k expert IDs and FP32 routing weights.

    Fuses router logit projection (``input @ weight.T + bias`` in FP32),
    ``softmax`` or ``sigmoid`` scoring, optional selection-only
    ``correction_bias`` (aux-loss-free load balancing), top-k selection,
    optional renormalization, ``scaling_factor`` multiplication, optional
    always-on shared-expert appending (ungated weight ``1.0`` or sigmoid-gated
    ``sigmoid(input @ shared_gate_weight.T)``), and optional piggybacked
    ConvRot INT8 input preparation via ``prepare_for``.

    Args:
        input: Hidden states of shape ``[..., hidden_size]`` in ``float16``,
            ``bfloat16``, or ``float32`` (arbitrary strided layouts supported).
        weight: Unquantized router gate weight ``[num_experts, hidden_size]`` matching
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
        prepare_for: Optional downstream 3-D MoE (``[num_slots, out, hidden_size]``) or
            2-D projection (``[out, hidden_size]``) weight (``ConvRotTrellisTensor``,
            ``ConvRotInt8Tensor``, or unquantized floating-point tensor matching ``input.dtype``
            and ``input.device``). When provided, piggybacks ConvRot INT8 activation
            preparation onto router execution and returns a third element,
            :class:`~piper_kernels.ops.PreparedActivation`, ready to pass directly into
            :func:`~piper_kernels.ops.moe_ffn`, :func:`~piper_kernels.ops.ffn`, or
            :func:`~piper_kernels.ops.linear`.

    Returns:
        ``(topk_ids, topk_weights)`` when ``prepare_for is None``, or
        ``(topk_ids, topk_weights, prepared_input)`` when ``prepare_for`` is provided.
        ``topk_ids`` (``int32``) and ``topk_weights`` (``float32``) have shape
        ``(*input.shape[:-1], top_k + S)``.
    """
    unfused = is_unfused_linear_inputs()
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
    convrot_group_size = 0
    convrot_input_scale: torch.Tensor | None = None
    if prepare_for is not None:
        convrot_group_size, convrot_input_scale = validate_moe_router_prepare_for(
            prepare_for, input=input
        )
    tensors = (input, weight, bias, correction_bias, shared_gate_weight, convrot_input_scale)
    require_supported_moe_router_device(input.device)
    if unfused:
        if input.device.type == "cuda" and not in_fake_mode(tensors):
            require_supported_moe_router_target(input.device)
        if input.numel() == 0 or input.device.type == "meta":
            topk_ids, topk_weights, prep_qdata, prep_scale = _alloc_router_outputs(
                input, total_k=top_k + resolved_shared, convrot_group_size=0
            )
        else:
            with autocast_disabled(input.device):
                x_w = input.to(weight.dtype)
                logits = F.linear(x_w, weight)
                shared_logits = (
                    None
                    if shared_gate_weight is None
                    else F.linear(
                        x_w
                        if shared_gate_weight.dtype is x_w.dtype
                        else input.to(shared_gate_weight.dtype),
                        shared_gate_weight,
                    )
                )
                topk_ids, topk_weights = moe_router_topk_reference(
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
            prep_qdata, prep_scale = input, None
    else:
        with _PREVALIDATED_MOE_ROUTER.bind(
            tensors, (resolved_scoring, resolved_scale, resolved_shared, convrot_group_size)
        ):
            topk_ids, topk_weights, prep_qdata, prep_scale = (
                torch.ops.piper_kernels.moe_router.default(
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
                    convrot_group_size,
                    convrot_input_scale,
                )
            )
    if prepare_for is None:
        return topk_ids, topk_weights
    prepared = wrap_prepared_activation(
        prep_qdata if convrot_group_size > 0 else input,
        logical_dtype=input.dtype,
        leading_shape=tuple(input.shape[:-1]),
        in_features=input.shape[-1],
        group_size=convrot_group_size,
        scale=prep_scale,
        input_scale_source=convrot_input_scale,
        clone_unquantized=(
            prepare_for.ndim == 3 or (unfused and isinstance(prepare_for, QuantizedWeight))
        ),
    )
    return topk_ids, topk_weights, prepared


__all__ = [
    "MoERouterScoring",
    "moe_router",
]
