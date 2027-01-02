"""Public MoE FFN front door and stable ``torch.library.custom_op`` registrations."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import cast

import torch

from piper_kernels._input_activations import (
    DEFAULT_SWIGLU_ACTIVATION,
    Activation,
    PreparedActivation,
    validate_activation_op_args,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    is_fake_or_compiling,
    is_unfused_linear_inputs,
    tensors_may_overlap,
    validate_workspace_bytes,
)
from piper_kernels.weights._dispatch import QuantizedWeight

from . import dispatch, validation
from .contracts import MoEOperands, MoEWeightKind, MoEWeightOperands

_PREVALIDATED_STATE: ContextVar[
    tuple[tuple[object, ...], tuple[MoEWeightKind, int, int, AcceleratorTarget | None]] | None
] = ContextVar("piper_moe_prevalidated_state", default=None)


def _is_eager_execution(ops: MoEOperands) -> bool:
    tensors = (ops.input,) if ops.out is None else (ops.input, ops.out)
    return not is_fake_or_compiling(tensors)


def _validate_before_mutating(
    ops: MoEOperands,
) -> tuple[MoEWeightKind, int, int, AcceleratorTarget | None]:
    validated = validation.validate_op_operands(ops)
    if ops.input.device.type == "meta":
        return (*validated, None)
    validation.reject_weight_aliasing(ops)
    target = dispatch.require_gpu_target(ops.input.device, validated[0])
    return (*validated, target)


@contextmanager
def _prevalidated_inplace(ops: MoEOperands) -> Generator[None]:
    validated = _validate_before_mutating(ops)
    token = _PREVALIDATED_STATE.set((ops.validation_key(), validated))
    try:
        yield
    finally:
        _PREVALIDATED_STATE.reset(token)


def _consume_prevalidated(
    ops: MoEOperands,
) -> tuple[MoEWeightKind, int, int, AcceleratorTarget | None] | None:
    entry = _PREVALIDATED_STATE.get()
    if entry is None:
        return None
    key, validated = entry
    if key != ops.validation_key():
        return None
    _PREVALIDATED_STATE.set(None)
    return validated


def _run_moe_ffn(ops: MoEOperands) -> torch.Tensor:
    prevalidated = _consume_prevalidated(ops) if ops.out is not None else None
    if prevalidated is not None:
        weight_format, num_slots, rows, cached_target = prevalidated
    else:
        weight_format, num_slots, rows = validation.validate_op_operands(ops)
        if ops.out is not None:
            validation.reject_weight_aliasing(ops)
        cached_target = None

    target = (
        dispatch.require_gpu_target(ops.input.device, weight_format)
        if cached_target is None
        else cached_target
    )

    out = ops.out
    out_dtype = ops.input.dtype if ops.logical_dtype is None else ops.logical_dtype
    top_k = ops.topk_ids.shape[-1]
    num_experts = num_slots if ops.expert_to_slot is None else ops.expert_to_slot.shape[0]
    if rows == 0 or top_k == 0 or num_slots == 0 or num_experts == 0:
        if out is None:
            return torch.zeros(ops.input.shape, device=ops.input.device, dtype=out_dtype)
        if not ops.accumulate:
            out.zero_()
        return out

    resolved_input = ops.input.resolve_neg().resolve_conj()
    topk_weights = ops.topk_weights.resolve_neg().resolve_conj().contiguous()
    topk_ids = ops.topk_ids.contiguous()
    expert_to_slot = None if ops.expert_to_slot is None else ops.expert_to_slot.contiguous()
    prepared_scale = ops.prepared_scale

    if out is not None:
        if tensors_may_overlap(out, topk_ids, conservative_under_compile=True):
            topk_ids = topk_ids.clone()
        if tensors_may_overlap(out, topk_weights, conservative_under_compile=True):
            topk_weights = topk_weights.clone()
        if expert_to_slot is not None and tensors_may_overlap(
            out, expert_to_slot, conservative_under_compile=True
        ):
            expert_to_slot = expert_to_slot.clone()
        if prepared_scale is not None and tensors_may_overlap(
            out, prepared_scale, conservative_under_compile=True
        ):
            prepared_scale = prepared_scale.clone()
        if (rows > 1 or prepared_scale is not None) and tensors_may_overlap(
            out, resolved_input, conservative_under_compile=True
        ):
            resolved_input = resolved_input.clone()

    return dispatch.run_moe_ffn(
        replace(
            ops,
            input=resolved_input,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            expert_to_slot=expert_to_slot,
            prepared_scale=prepared_scale,
        ),
        target=target,
    )


@torch.library.custom_op("piper_kernels::moe_ffn", mutates_args=())
def _moe_ffn_op(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_qdata: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_qdata: torch.Tensor,
    down_scale: torch.Tensor | None,
    expert_to_slot: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    group_size: int = 0,
    activation: str = "swiglu",
    up_first: bool = False,
    active_slots_hint: int = 0,
    gate_up_block_scales: torch.Tensor | None = None,
    down_block_scales: torch.Tensor | None = None,
    gate_up_row_offsets: torch.Tensor | None = None,
    down_row_offsets: torch.Tensor | None = None,
    gate_up_slot_offsets: torch.Tensor | None = None,
    down_slot_offsets: torch.Tensor | None = None,
    gate_up_block_size: int = 0,
    down_block_size: int = 0,
    act_params: Sequence[float] | None = None,
    logical_dtype: torch.dtype | None = None,
    workspace_bytes: int | None = None,
) -> torch.Tensor:
    """Execute a slot-indirect unquantized or quantized MoE FFN and return a fresh output tensor."""
    validated_activation = validate_activation_op_args(
        activation,
        up_first=up_first,
        act_params=act_params,
        require_activation=True,
        name="MoE",
    )
    return _run_moe_ffn(
        MoEOperands(
            input,
            topk_ids,
            topk_weights,
            MoEWeightOperands(
                gate_up_qdata,
                gate_up_scale,
                down_qdata,
                down_scale,
                group_size,
                validated_activation,
                gate_up_block_scales,
                down_block_scales,
                gate_up_row_offsets,
                down_row_offsets,
                gate_up_slot_offsets,
                down_slot_offsets,
                gate_up_block_size,
                down_block_size,
            ),
            expert_to_slot,
            prepared_scale,
            None,
            False,
            active_slots_hint,
            logical_dtype,
            workspace_bytes,
        )
    )


@_moe_ffn_op.register_fake
def _moe_ffn_fake(*args: object) -> torch.Tensor:
    ops = MoEOperands.from_op_args(*args, inplace=False)
    validation.reject_autograd(ops)
    weight_format, _, _ = validation.validate_op_operands(ops)
    if ops.input.device.type not in ("cuda", "meta"):
        raise ValueError(
            f"MoE FFN ({weight_format}) requires a supported CUDA or ROCm GPU, "
            f"got {ops.input.device}"
        )
    out_dtype = ops.input.dtype if ops.logical_dtype is None else ops.logical_dtype
    return torch.empty(ops.input.shape, device=ops.input.device, dtype=out_dtype)


@torch.library.custom_op("piper_kernels::moe_ffn_", mutates_args=("out",))
def _moe_ffn_inplace_op(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_qdata: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_qdata: torch.Tensor,
    down_scale: torch.Tensor | None,
    out: torch.Tensor,
    expert_to_slot: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    accumulate: bool = False,
    group_size: int = 0,
    activation: str = "swiglu",
    up_first: bool = False,
    active_slots_hint: int = 0,
    gate_up_block_scales: torch.Tensor | None = None,
    down_block_scales: torch.Tensor | None = None,
    gate_up_row_offsets: torch.Tensor | None = None,
    down_row_offsets: torch.Tensor | None = None,
    gate_up_slot_offsets: torch.Tensor | None = None,
    down_slot_offsets: torch.Tensor | None = None,
    gate_up_block_size: int = 0,
    down_block_size: int = 0,
    act_params: Sequence[float] | None = None,
    logical_dtype: torch.dtype | None = None,
    workspace_bytes: int | None = None,
) -> None:
    """Execute a slot-indirect unquantized or quantized MoE FFN into caller-owned ``out``."""
    validated_activation = validate_activation_op_args(
        activation,
        up_first=up_first,
        act_params=act_params,
        require_activation=True,
        name="MoE",
    )
    _run_moe_ffn(
        MoEOperands(
            input,
            topk_ids,
            topk_weights,
            MoEWeightOperands(
                gate_up_qdata,
                gate_up_scale,
                down_qdata,
                down_scale,
                group_size,
                validated_activation,
                gate_up_block_scales,
                down_block_scales,
                gate_up_row_offsets,
                down_row_offsets,
                gate_up_slot_offsets,
                down_slot_offsets,
                gate_up_block_size,
                down_block_size,
            ),
            expert_to_slot,
            prepared_scale,
            out,
            accumulate,
            active_slots_hint,
            logical_dtype,
            workspace_bytes,
        )
    )


@_moe_ffn_inplace_op.register_fake
def _moe_ffn_inplace_fake(*args: object) -> None:
    ops = MoEOperands.from_op_args(*args, inplace=True)
    validation.reject_autograd(ops)
    weight_format, _, _ = validation.validate_op_operands(ops)
    validation.reject_weight_aliasing(ops)
    if ops.input.device.type not in ("cuda", "meta"):
        raise ValueError(
            f"MoE FFN ({weight_format}) requires a supported CUDA or ROCm GPU, "
            f"got {ops.input.device}"
        )


@torch.library.impl("piper_kernels::moe_ffn", "Autograd")
def _moe_ffn_autograd(*args: object) -> torch.Tensor:
    ops = MoEOperands.from_op_args(*args, inplace=False)
    validation.reject_autograd(ops)
    with torch._C._AutoDispatchBelowAutograd():
        return cast(torch.Tensor, torch.ops.piper_kernels.moe_ffn.default(*args))


@torch.library.impl("piper_kernels::moe_ffn_", "Autograd")
def _moe_ffn_inplace_autograd(*args: object) -> None:
    ops = MoEOperands.from_op_args(*args, inplace=True)
    validation.reject_autograd(ops)
    # Validate eagerly above ADInplaceOrView so rejected calls leave out._version intact.
    if _is_eager_execution(ops):
        with (
            _prevalidated_inplace(ops),
            torch._C._AutoDispatchBelowAutograd(),
        ):
            torch.ops.piper_kernels.moe_ffn_.default(*args)
        return
    with torch._C._AutoDispatchBelowAutograd():
        torch.ops.piper_kernels.moe_ffn_.default(*args)


def _dispatch_moe_ffn_op(ops: MoEOperands) -> torch.Tensor:
    out = ops.out
    if out is None:
        return _moe_ffn_op(*ops.op_args(inplace=False))
    # InferenceMode skips the Autograd key; validate eager out calls once before ADInplaceOrView.
    if _is_eager_execution(ops) and torch.is_inference_mode_enabled():
        with _prevalidated_inplace(ops):
            _moe_ffn_inplace_op(*ops.op_args(inplace=True))
    else:
        _moe_ffn_inplace_op(*ops.op_args(inplace=True))
    return out


def moe_ffn(  # noqa: PLR0913 - public MoE FFN API
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    activation: Activation = DEFAULT_SWIGLU_ACTIVATION,
    expert_to_slot: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    accumulate: bool = False,
    active_slots_hint: int | None = None,
    workspace_bytes: int | None = None,
) -> torch.Tensor:
    """Execute a routed MoE FFN over 3-D unquantized or quantized slot weights.

    ``input`` may be an unquantized floating-point tensor or a :class:`PreparedActivation`
    (from ``piper_kernels.ops.prepare_input`` or a ``prepare_for=`` producer) matching
    ``gate_up_weight``. ``gate_up_weight`` (``[num_slots, gate_up_out, H]``) and
    ``down_weight`` (``[num_slots, H, I]``) may be plain FP16/BF16/FP32 tensors, 3-D
    :class:`~piper_kernels.weights.ConvRotInt8Tensor` weights, or 3-D
    :class:`~piper_kernels.weights.ConvRotTrellisTensor` weights (including
    zero-copy byte-slab or paged-arena views built via ``from_storage``).
    ``activation`` is an :class:`Activation` configuration (default
    ``Activation.swiglu()``). Negative or out-of-range ``expert_to_slot`` entries
    skip cleanly on-device; with ``accumulate=True`` into caller-owned ``out``,
    all-miss rows leave ``out`` intact. Caller-supplied ``out`` must have
    ``stride(-1) == 1`` with disjoint rows for ``M > 1`` (``out is input`` is
    supported zero-copy at ``M == 1``) and must not alias weight storage or use
    negated/conjugated views.

    ``workspace_bytes`` sets an optional positive soft byte cap on ephemeral per-chunk
    routed activation scratch buffers (default 512 MiB; clamped to at least one row;
    excludes caller inputs and the returned output tensor).
    """
    if not isinstance(accumulate, bool):
        raise TypeError("MoE accumulate must be a bool")
    if accumulate and out is None:
        raise ValueError("accumulate=True requires a caller-owned out tensor")
    validate_workspace_bytes(workspace_bytes, operator="MoE")
    is_unfused_linear_inputs()

    storage, logical_dtype, hidden_size, device, weight_format = validation.extract_weight_storage(
        gate_up_weight,
        down_weight,
        activation=activation,
    )
    if isinstance(input, PreparedActivation):
        input_tensor, prepared_scale, op_logical_dtype = validation.unwrap_prepared_activation(
            input,
            weight_format=weight_format,
            logical_dtype=logical_dtype,
            hidden_size=hidden_size,
            device=device,
            group_size=storage.group_size,
        )
    elif isinstance(input, torch.Tensor) and not isinstance(input, QuantizedWeight):
        if input.dtype is not logical_dtype:
            raise ValueError(
                f"MoE input dtype {input.dtype} must match weight logical_dtype {logical_dtype}"
            )
        input_tensor = input
        prepared_scale = None
        op_logical_dtype = None
    else:
        raise TypeError(
            f"MoE input must be an unquantized torch.Tensor or PreparedActivation, "
            f"got {type(input).__name__}"
        )

    hint = validation.validate_active_slots_hint(active_slots_hint)
    return _dispatch_moe_ffn_op(
        MoEOperands(
            input=input_tensor,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            weights=storage,
            expert_to_slot=expert_to_slot,
            prepared_scale=prepared_scale,
            out=out,
            accumulate=accumulate,
            active_slots_hint=hint,
            logical_dtype=op_logical_dtype,
            workspace_bytes=workspace_bytes,
        )
    )


__all__ = ["moe_ffn"]
