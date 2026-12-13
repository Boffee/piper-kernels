"""Portable PyTorch reference for offload-friendly quantized MoE FFNs."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable

import torch

from piper_kernels._input_activations import (
    ActivationSpec,
    apply_activation_spec,
    validate_activation_spec,
)
from piper_kernels.ops._linear.convrot.int8 import reference as int8_ref
from piper_kernels.weights._convrot._rotation import rotate_groups
from piper_kernels.weights.trellis._reference import decode_variable_rows_reference


def is_gated_activation(activation_fn: str) -> bool:
    """Return whether a MoE activation consumes paired ``[gate, up]`` projections."""
    return activation_fn == "swiglu"


def validate_moe_activation(
    activation_fn: str,
    *,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> ActivationSpec:
    """Validate MoE activation name, half order, bounds, slope, and up bias (SymFloat-safe)."""
    return validate_activation_spec(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        require_activation=True,
        name="MoE",
    )


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[object]:
    if device.type in ("cpu", "cuda"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _resolve_slot_tensor(
    expert_id: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    num_slots: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    expert_i64 = expert_id.to(torch.int64)
    if expert_to_slot is None:
        slot = expert_i64
        in_expert_range = torch.ones((), device=expert_i64.device, dtype=torch.bool)
    else:
        num_experts = expert_to_slot.shape[0]
        in_expert_range = (expert_i64 >= 0) & (expert_i64 < num_experts)
        safe_expert = torch.where(in_expert_range, expert_i64, 0).unsqueeze(0)
        slot = torch.index_select(expert_to_slot, 0, safe_expert).squeeze(0).to(torch.int64)
    is_hit = in_expert_range & (slot >= 0) & (slot < num_slots)
    safe_slot_1d = torch.where(is_hit, slot, 0).unsqueeze(0)
    return safe_slot_1d, is_hit


def _decode_trellis_slot(
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
    safe_slot_1d: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    slot_block_scales = torch.index_select(block_scales, 0, safe_slot_1d).squeeze(0)
    slot_row_offsets = torch.index_select(row_offsets, 0, safe_slot_1d).squeeze(0)
    base_offset = torch.index_select(slot_offsets, 0, safe_slot_1d).squeeze(0)
    return decode_variable_rows_reference(
        qdata,
        slot_block_scales,
        slot_row_offsets,
        block_size,
        base_offset=base_offset,
    )


def _select_rows(tensor: torch.Tensor, row_sel: slice | torch.Tensor) -> torch.Tensor:
    if isinstance(row_sel, slice):
        return tensor[row_sel]
    return torch.index_select(tensor, 0, row_sel)


def _make_slot_evaluator(  # noqa: PLR0913 - mirrors flat custom-op weight tensors
    input_2d: torch.Tensor,
    gate_up_qdata: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_qdata: torch.Tensor,
    down_scale: torch.Tensor | None,
    *,
    logical_dtype: torch.dtype,
    prepared_scale: torch.Tensor | None,
    group_size: int,
    activation: ActivationSpec,
    gate_up_block_scales: torch.Tensor | None,
    down_block_scales: torch.Tensor | None,
    gate_up_row_offsets: torch.Tensor | None,
    down_row_offsets: torch.Tensor | None,
    gate_up_slot_offsets: torch.Tensor | None,
    down_slot_offsets: torch.Tensor | None,
    gate_up_block_size: int,
    down_block_size: int,
) -> Callable[[slice | torch.Tensor, torch.Tensor], torch.Tensor]:
    rows, hidden_size = input_2d.shape
    if gate_up_block_scales is not None:
        assert down_block_scales is not None
        assert gate_up_scale is not None
        assert down_scale is not None
        assert gate_up_row_offsets is not None
        assert down_row_offsets is not None
        assert gate_up_slot_offsets is not None
        assert down_slot_offsets is not None
        if prepared_scale is not None:
            active_2d = input_2d.float() * prepared_scale.reshape(rows, 1).float()
        else:
            active_2d = rotate_groups(input_2d.float(), group_size)

        def eval_trellis(row_sel: slice | torch.Tensor, safe_slot_1d: torch.Tensor) -> torch.Tensor:
            up_q = _decode_trellis_slot(
                gate_up_qdata,
                gate_up_block_scales,
                gate_up_row_offsets,
                gate_up_slot_offsets,
                safe_slot_1d,
                gate_up_block_size,
            )
            up_s = torch.index_select(gate_up_scale, 0, safe_slot_1d).squeeze(0)
            up_w = up_q.float() * up_s.unsqueeze(1)
            mid = _select_rows(active_2d, row_sel).float() @ up_w.t()
            activated = apply_activation_spec(mid, activation).to(logical_dtype)
            act_rot = rotate_groups(activated.float(), group_size)
            down_q = _decode_trellis_slot(
                down_qdata,
                down_block_scales,
                down_row_offsets,
                down_slot_offsets,
                safe_slot_1d,
                down_block_size,
            )
            down_s = torch.index_select(down_scale, 0, safe_slot_1d).squeeze(0)
            down_w = down_q.float() * down_s.unsqueeze(1)
            return act_rot @ down_w.t()

        return eval_trellis

    if gate_up_qdata.is_floating_point():

        def eval_unquantized(
            row_sel: slice | torch.Tensor, safe_slot_1d: torch.Tensor
        ) -> torch.Tensor:
            up_w = torch.index_select(gate_up_qdata, 0, safe_slot_1d).squeeze(0)
            down_w = torch.index_select(down_qdata, 0, safe_slot_1d).squeeze(0)
            mid = torch.nn.functional.linear(_select_rows(input_2d, row_sel).float(), up_w.float())
            activated = apply_activation_spec(mid, activation).to(logical_dtype)
            return torch.nn.functional.linear(activated.float(), down_w.float())

        return eval_unquantized

    assert gate_up_scale is not None
    assert down_scale is not None

    if prepared_scale is None:
        input_q_2d, input_s_1d = int8_ref.prepare_input(input_2d, group_size)
    else:
        input_q_2d = input_2d.reshape(rows, hidden_size)
        input_s_1d = prepared_scale.reshape(rows)

    def eval_int8(row_sel: slice | torch.Tensor, safe_slot_1d: torch.Tensor) -> torch.Tensor:
        up_q = torch.index_select(gate_up_qdata, 0, safe_slot_1d).squeeze(0)
        up_s = torch.index_select(gate_up_scale, 0, safe_slot_1d).squeeze(0)
        down_q_w = torch.index_select(down_qdata, 0, safe_slot_1d).squeeze(0)
        down_s_w = torch.index_select(down_scale, 0, safe_slot_1d).squeeze(0)
        mid = int8_ref.linear_prepared(
            _select_rows(input_q_2d, row_sel),
            _select_rows(input_s_1d, row_sel),
            up_q,
            up_s,
            logical_dtype,
        )
        activated = apply_activation_spec(mid, activation)
        down_q, down_s = int8_ref.prepare_input(activated, group_size)
        return int8_ref.linear_prepared(
            down_q,
            down_s,
            down_q_w,
            down_s_w,
            torch.float32,
        )

    return eval_int8


def _run_slot_batched_reference(
    eval_slot: Callable[[slice | torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    topk_ids_2d: torch.Tensor,
    topk_weights_2d: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    out_2d: torch.Tensor,
    out_dtype: torch.dtype,
    num_slots: int,
    num_experts: int,
    accumulate: bool,
) -> None:
    rows, hidden_size = out_2d.shape
    device = out_2d.device
    expert_i64 = topk_ids_2d.to(torch.int64)
    if expert_to_slot is None:
        slots_2d = expert_i64
        in_range = torch.ones_like(expert_i64, dtype=torch.bool)
    else:
        in_range = (expert_i64 >= 0) & (expert_i64 < num_experts)
        safe_exp = torch.where(in_range, expert_i64, 0)
        slots_2d = expert_to_slot[safe_exp].to(torch.int64)
    is_hit_2d = in_range & (slots_2d >= 0) & (slots_2d < num_slots)
    accumulated_2d = torch.zeros((rows, hidden_size), device=device, dtype=torch.float32)
    had_hit_1d = is_hit_2d.any(dim=1)
    for slot_idx in range(num_slots):
        hits = torch.nonzero(is_hit_2d & (slots_2d == slot_idx), as_tuple=False)
        if hits.shape[0] == 0:
            continue
        hit_rows = hits[:, 0]
        hit_ks = hits[:, 1]
        safe_slot_1d = torch.tensor([slot_idx], device=device, dtype=torch.int64)
        expert_out = eval_slot(hit_rows, safe_slot_1d)
        router_weights = topk_weights_2d[hit_rows, hit_ks].float().unsqueeze(-1)
        accumulated_2d.index_add_(0, hit_rows, expert_out.float() * router_weights)

    if accumulate:
        updated_2d = (out_2d.float() + accumulated_2d).to(out_dtype)
        out_2d.copy_(torch.where(had_hit_1d.unsqueeze(-1), updated_2d, out_2d))
    else:
        out_2d.copy_(accumulated_2d.to(out_dtype))


def moe_ffn_reference(  # noqa: PLR0913 - mirrors flat custom-op signature
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_qdata: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_qdata: torch.Tensor,
    down_scale: torch.Tensor | None,
    expert_to_slot: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    *,
    accumulate: bool = False,
    group_size: int = 0,
    activation_fn: str = "swiglu",
    up_first: bool = False,
    gate_up_block_scales: torch.Tensor | None = None,
    down_block_scales: torch.Tensor | None = None,
    gate_up_row_offsets: torch.Tensor | None = None,
    down_row_offsets: torch.Tensor | None = None,
    gate_up_slot_offsets: torch.Tensor | None = None,
    down_slot_offsets: torch.Tensor | None = None,
    gate_up_block_size: int = 0,
    down_block_size: int = 0,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    logical_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run an independent PyTorch reference across routed expert slots."""
    act = validate_moe_activation(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    rows = math.prod(input.shape[:-1])
    hidden_size = input.shape[-1]
    top_k = topk_ids.shape[-1]
    out_dtype = input.dtype if logical_dtype is None else logical_dtype
    num_slots = down_block_scales.shape[0] if down_block_scales is not None else down_qdata.shape[0]
    result = torch.zeros(input.shape, device=input.device, dtype=out_dtype) if out is None else out
    out_2d = result.view(rows, hidden_size) if rows else result.reshape(0, hidden_size)

    num_experts = num_slots if expert_to_slot is None else expert_to_slot.shape[0]
    if rows == 0 or top_k == 0 or num_slots == 0 or num_experts == 0:
        if out is not None and not accumulate:
            out.zero_()
        return result

    with _autocast_disabled(input.device):
        eval_slot = _make_slot_evaluator(
            input.reshape(rows, hidden_size),
            gate_up_qdata,
            gate_up_scale,
            down_qdata,
            down_scale,
            logical_dtype=out_dtype,
            prepared_scale=prepared_scale,
            group_size=group_size,
            activation=act,
            gate_up_block_scales=gate_up_block_scales,
            down_block_scales=down_block_scales,
            gate_up_row_offsets=gate_up_row_offsets,
            down_row_offsets=down_row_offsets,
            gate_up_slot_offsets=gate_up_slot_offsets,
            down_slot_offsets=down_slot_offsets,
            gate_up_block_size=gate_up_block_size,
            down_block_size=down_block_size,
        )
        topk_ids_2d = topk_ids.reshape(rows, top_k)
        topk_weights_2d = topk_weights.reshape(rows, top_k)

        if (
            input.device.type != "meta"
            and not torch.compiler.is_compiling()
            and not (input.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        ):
            _run_slot_batched_reference(
                eval_slot,
                topk_ids_2d=topk_ids_2d,
                topk_weights_2d=topk_weights_2d,
                expert_to_slot=expert_to_slot,
                out_2d=out_2d,
                out_dtype=out_dtype,
                num_slots=num_slots,
                num_experts=num_experts,
                accumulate=accumulate,
            )
            return result

        for row_index in range(rows):
            accumulated = torch.zeros((hidden_size,), device=input.device, dtype=torch.float32)
            had_hit = torch.zeros((), device=input.device, dtype=torch.bool)
            row_slice = slice(row_index, row_index + 1)
            for k_index in range(top_k):
                safe_slot_1d, is_hit = _resolve_slot_tensor(
                    topk_ids_2d[row_index, k_index], expert_to_slot, num_slots
                )
                if input.device.type == "cpu" and not bool(is_hit):
                    continue
                expert_out = eval_slot(row_slice, safe_slot_1d)
                router_weight = topk_weights_2d[row_index, k_index].float()
                accumulated = accumulated + torch.where(
                    is_hit,
                    expert_out[0].float() * router_weight,
                    torch.zeros_like(accumulated),
                )
                had_hit = had_hit | is_hit

            if accumulate:
                updated = (out_2d[row_index].float() + accumulated).to(out_dtype)
                out_2d[row_index].copy_(torch.where(had_hit, updated, out_2d[row_index]))
            else:
                out_2d[row_index].copy_(accumulated.to(out_dtype))
    return result


__all__ = ["moe_ffn_reference"]
