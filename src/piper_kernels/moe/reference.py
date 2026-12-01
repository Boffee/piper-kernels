"""Portable PyTorch reference for offload-friendly quantized MoE FFNs."""

# Custom-op aligned signature mirrors the flat tensor arguments passed from _ops.py.
# ruff: noqa: PLR0913, PLR0917

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, cast

import torch

from piper_kernels._input_activations import apply_input_activation
from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.trellis._layout import TrellisLayout
from piper_kernels.trellis._reference import decode_reference, decode_variable_rows_reference
from piper_kernels.weights.convrot._rotation import rotate_groups

type MoEActivation = Literal["gelu_tanh", "swiglu", "swiglu_clamped"]

_MOE_ACTIVATIONS = ("gelu_tanh", "swiglu", "swiglu_clamped")
_GATED_MOE_ACTIVATIONS = ("swiglu", "swiglu_clamped")


def is_gated_activation(activation_fn: str) -> bool:
    """Return whether a MoE activation consumes paired ``[gate, up]`` projections."""
    return activation_fn in _GATED_MOE_ACTIVATIONS


@dataclass(frozen=True, slots=True)
class _ActivationConfig:
    """Normalized MoE intermediate activation configuration."""

    activation_fn: str = "swiglu"
    up_first: bool = False
    gate_bound: float | None = None
    up_bound: float | None = None

    @property
    def is_gated(self) -> bool:
        return is_gated_activation(self.activation_fn)

    @property
    def gate_bound_value(self) -> float:
        return 0.0 if self.gate_bound is None else float(self.gate_bound)

    @property
    def up_bound_value(self) -> float:
        return 0.0 if self.up_bound is None else float(self.up_bound)


def parse_moe_activation(activation_fn: str, *, name: str = "MoE") -> MoEActivation:
    """Validate and narrow a MoE activation name."""
    if activation_fn not in _MOE_ACTIVATIONS:
        raise ValueError(
            f"{name} activation_fn must be 'gelu_tanh', 'swiglu', or 'swiglu_clamped', "
            f"got {activation_fn!r}"
        )
    return cast(MoEActivation, activation_fn)


def validate_moe_activation_bounds(
    activation_fn: str,
    gate_bound: float | None,
    up_bound: float | None,
) -> tuple[float | None, float | None]:
    """Validate ``activation_fn`` alongside optional bounded-SwiGLU bounds (SymFloat-safe)."""
    parsed = parse_moe_activation(activation_fn, name="MoE")
    if parsed == "swiglu_clamped":
        if gate_bound is None or up_bound is None:
            raise ValueError("MoE 'swiglu_clamped' requires both gate_bound and up_bound")
        return (
            validate_positive_finite_float(
                gate_bound, "MoE gate_bound must be finite and positive"
            ),
            validate_positive_finite_float(up_bound, "MoE up_bound must be finite and positive"),
        )
    if gate_bound is not None or up_bound is not None:
        raise ValueError(f"MoE activation_fn={parsed!r} does not accept gate_bound or up_bound")
    return None, None


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[object]:
    if device.type in ("cpu", "cuda"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _activate_intermediate(
    values: torch.Tensor,
    activation_fn: str,
    *,
    up_first: bool,
    gate_bound: float | None = None,
    up_bound: float | None = None,
) -> torch.Tensor:
    activated_fn = parse_moe_activation(activation_fn, name="MoE")
    if is_gated_activation(activated_fn):
        first, second = values.float().chunk(2, dim=-1)
        up, gate = (first, second) if up_first else (second, first)
        if gate_bound is not None:
            gate = torch.clamp(gate, max=gate_bound)
        if up_bound is not None:
            up = torch.clamp(up, min=-up_bound, max=up_bound)
        return torch.nn.functional.silu(gate) * up
    return apply_input_activation(values, "gelu_tanh")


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


def _prepare_nvfp4_reference_rows(
    input_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    group_size: int,
) -> torch.Tensor:
    if prepared_data is not None:
        return prepared_data.reshape(input_2d.shape)
    if group_size > 0:
        return rotate_groups(input_2d.float(), group_size)
    return input_2d


def _decode_trellis_slot(
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    safe_slot_1d: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    slot_block_scales = torch.index_select(block_scales, 0, safe_slot_1d).squeeze(0)
    if row_offsets is None:
        layout = TrellisLayout.from_storage(block_size, qdata.shape[3])
        slot_qdata = torch.index_select(qdata, 0, safe_slot_1d).squeeze(0)
        return decode_reference(slot_qdata, slot_block_scales, layout, round_int8=False).reshape(
            slot_block_scales.shape[0], -1
        )
    slot_row_offsets = torch.index_select(row_offsets, 0, safe_slot_1d).squeeze(0)
    if slot_offsets is None:
        stream = torch.index_select(qdata, 0, safe_slot_1d).squeeze(0)
        base_offset = None
    else:
        stream = qdata
        base_offset = torch.index_select(slot_offsets, 0, safe_slot_1d).squeeze(0)
    return decode_variable_rows_reference(
        stream,
        slot_block_scales,
        slot_row_offsets,
        block_size,
        base_offset=base_offset,
        round_int8=False,
    )


def _nvfp4_w4a4_row_proj(
    row_fp32: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor | None,
    *,
    high_first: bool,
    proj_group_size: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    from piper_kernels.linear.nvfp4 import reference as nvfp4_ref  # noqa: PLC0415
    from piper_kernels.weights.nvfp4._quantization import dequantize_nvfp4  # noqa: PLC0415

    a_q, a_s, a_rs = nvfp4_ref.prepare_input(
        row_fp32,
        None,
        dynamic_activation_scale=True,
        high_first=high_first,
        group_size=proj_group_size,
    )
    acc = (
        dequantize_nvfp4(a_q, a_s, swizzled=True, high_first=high_first)
        @ dequantize_nvfp4(weight_qdata, weight_scale, swizzled=True, high_first=high_first).T
    )
    a_rs_f = a_rs.to(device=acc.device, dtype=torch.float32)
    if weight_global_scale is not None:
        b_gs = weight_global_scale.to(device=acc.device, dtype=torch.float32)
        combine = (a_rs_f.abs() < 1.0) != (b_gs.abs() < 1.0)
        scaled = torch.where(combine, acc * (a_rs_f * b_gs), (acc * a_rs_f) * b_gs)
        result = torch.where((a_rs_f == 0.0) | (b_gs == 0.0), torch.zeros_like(acc), scaled)
    else:
        result = torch.where(a_rs_f == 0.0, torch.zeros_like(acc), acc * a_rs_f)
    return result.to(output_dtype)


def _make_slot_evaluator(
    input_2d: torch.Tensor,
    up_gate_qdata: torch.Tensor,
    up_gate_scale: torch.Tensor,
    down_qdata: torch.Tensor,
    down_scale: torch.Tensor,
    *,
    logical_dtype: torch.dtype,
    up_gate_global_scale: torch.Tensor | None,
    down_global_scale: torch.Tensor | None,
    prepared_data: torch.Tensor | None,
    prepared_scale: torch.Tensor | None,
    group_size: int,
    activation_fn: str,
    up_first: bool,
    high_first: bool,
    up_gate_block_scales: torch.Tensor | None,
    down_block_scales: torch.Tensor | None,
    up_gate_row_offsets: torch.Tensor | None,
    down_row_offsets: torch.Tensor | None,
    up_gate_slot_offsets: torch.Tensor | None,
    down_slot_offsets: torch.Tensor | None,
    up_gate_block_size: int,
    down_block_size: int,
    act_quant: str | None = None,
    gate_bound: float | None = None,
    up_bound: float | None = None,
) -> Callable[[int, torch.Tensor], torch.Tensor]:
    rows, hidden_size = input_2d.shape
    if up_gate_block_scales is not None:
        assert down_block_scales is not None
        if prepared_data is not None and prepared_scale is not None:
            active_2d = (
                prepared_data.reshape(rows, hidden_size).float()
                * prepared_scale.reshape(rows, 1).float()
            )
        else:
            active_2d = _prepare_nvfp4_reference_rows(input_2d, prepared_data, group_size)

        def eval_trellis(row_index: int, safe_slot_1d: torch.Tensor) -> torch.Tensor:
            up_q = _decode_trellis_slot(
                up_gate_qdata,
                up_gate_block_scales,
                up_gate_row_offsets,
                up_gate_slot_offsets,
                safe_slot_1d,
                up_gate_block_size,
            )
            up_s = torch.index_select(up_gate_scale, 0, safe_slot_1d).squeeze(0)
            up_w = up_q.float() * up_s.unsqueeze(1)
            mid = active_2d[row_index : row_index + 1].float() @ up_w.t()
            activated = _activate_intermediate(
                mid,
                activation_fn,
                up_first=up_first,
                gate_bound=gate_bound,
                up_bound=up_bound,
            ).to(logical_dtype)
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

    if up_gate_qdata.dtype is torch.int8:
        from piper_kernels.linear.convrot.int8 import reference as int8_ref  # noqa: PLC0415

        if prepared_data is None:
            input_q_2d, input_s_1d = int8_ref.prepare_input(input_2d, group_size)
        else:
            if prepared_scale is None:
                raise ValueError("ConvRot INT8 prepared_data requires prepared_scale")
            input_q_2d = prepared_data.reshape(rows, hidden_size)
            input_s_1d = prepared_scale.reshape(rows)

        def eval_int8(row_index: int, safe_slot_1d: torch.Tensor) -> torch.Tensor:
            up_q = torch.index_select(up_gate_qdata, 0, safe_slot_1d).squeeze(0)
            up_s = torch.index_select(up_gate_scale, 0, safe_slot_1d).squeeze(0)
            down_q_w = torch.index_select(down_qdata, 0, safe_slot_1d).squeeze(0)
            down_s_w = torch.index_select(down_scale, 0, safe_slot_1d).squeeze(0)
            mid = int8_ref.linear_prepared(
                input_q_2d[row_index : row_index + 1],
                input_s_1d[row_index : row_index + 1],
                up_q,
                up_s,
                logical_dtype,
            )
            activated = _activate_intermediate(
                mid,
                activation_fn,
                up_first=up_first,
                gate_bound=gate_bound,
                up_bound=up_bound,
            )
            down_q, down_s = int8_ref.prepare_input(activated, group_size)
            return int8_ref.linear_prepared(
                down_q,
                down_s,
                down_q_w,
                down_s_w,
                torch.float32,
            )

        return eval_int8

    from piper_kernels.linear.nvfp4 import reference as nvfp4_ref  # noqa: PLC0415

    active_2d = _prepare_nvfp4_reference_rows(input_2d, prepared_data, group_size)

    def eval_nvfp4(row_index: int, safe_slot_1d: torch.Tensor) -> torch.Tensor:
        up_q = torch.index_select(up_gate_qdata, 0, safe_slot_1d).squeeze(0)
        up_s = torch.index_select(up_gate_scale, 0, safe_slot_1d).squeeze(0)
        down_q = torch.index_select(down_qdata, 0, safe_slot_1d).squeeze(0)
        down_s = torch.index_select(down_scale, 0, safe_slot_1d).squeeze(0)
        up_gs = (
            None
            if up_gate_global_scale is None
            else torch.index_select(up_gate_global_scale, 0, safe_slot_1d).squeeze(0)
        )
        down_gs = (
            None
            if down_global_scale is None
            else torch.index_select(down_global_scale, 0, safe_slot_1d).squeeze(0)
        )
        if act_quant == "dynamic":
            mid = _nvfp4_w4a4_row_proj(
                active_2d[row_index : row_index + 1].float(),
                up_q,
                up_s,
                up_gs,
                high_first=high_first,
                proj_group_size=0,
                output_dtype=logical_dtype,
            )
            activated = _activate_intermediate(
                mid,
                activation_fn,
                up_first=up_first,
                gate_bound=gate_bound,
                up_bound=up_bound,
            )
            return _nvfp4_w4a4_row_proj(
                activated,
                down_q,
                down_s,
                down_gs,
                high_first=high_first,
                proj_group_size=group_size,
                output_dtype=torch.float32,
            )
        mid = nvfp4_ref.linear_w4a16(
            active_2d[row_index : row_index + 1].float(),
            up_q,
            up_s,
            up_gs,
            None,
            high_first=high_first,
            group_size=0,
        )
        activated = _activate_intermediate(
            mid,
            activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
        ).to(logical_dtype)
        return nvfp4_ref.linear_w4a16(
            activated.float(),
            down_q,
            down_s,
            down_gs,
            None,
            high_first=high_first,
            group_size=group_size,
        )

    return eval_nvfp4


def moe_ffn_reference(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    up_gate_qdata: torch.Tensor,
    up_gate_scale: torch.Tensor,
    down_qdata: torch.Tensor,
    down_scale: torch.Tensor,
    up_gate_global_scale: torch.Tensor | None = None,
    down_global_scale: torch.Tensor | None = None,
    expert_to_slot: torch.Tensor | None = None,
    prepared_data: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    *,
    accumulate: bool = False,
    group_size: int = 0,
    activation_fn: str = "swiglu",
    up_first: bool = False,
    high_first: bool = False,
    up_gate_block_scales: torch.Tensor | None = None,
    down_block_scales: torch.Tensor | None = None,
    up_gate_row_offsets: torch.Tensor | None = None,
    down_row_offsets: torch.Tensor | None = None,
    up_gate_slot_offsets: torch.Tensor | None = None,
    down_slot_offsets: torch.Tensor | None = None,
    up_gate_block_size: int = 0,
    down_block_size: int = 0,
    act_quant: str | None = None,
    gate_bound: float | None = None,
    up_bound: float | None = None,
) -> torch.Tensor:
    """Run an independent PyTorch reference across routed expert slots."""
    resolved_gate_bound, resolved_up_bound = validate_moe_activation_bounds(
        activation_fn, gate_bound, up_bound
    )
    rows = math.prod(input.shape[:-1])
    hidden_size = input.shape[-1]
    top_k = topk_ids.shape[-1]
    num_slots = down_block_scales.shape[0] if down_block_scales is not None else down_qdata.shape[0]
    result = torch.zeros_like(input, memory_format=torch.contiguous_format) if out is None else out
    out_2d = result.view(rows, hidden_size) if rows else result.reshape(0, hidden_size)

    num_experts = num_slots if expert_to_slot is None else expert_to_slot.shape[0]
    if rows == 0 or top_k == 0 or num_slots == 0 or num_experts == 0:
        if out is not None and not accumulate:
            out.zero_()
        return result

    with _autocast_disabled(input.device):
        eval_slot = _make_slot_evaluator(
            input.reshape(rows, hidden_size),
            up_gate_qdata,
            up_gate_scale,
            down_qdata,
            down_scale,
            logical_dtype=input.dtype,
            up_gate_global_scale=up_gate_global_scale,
            down_global_scale=down_global_scale,
            prepared_data=prepared_data,
            prepared_scale=prepared_scale,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            high_first=high_first,
            up_gate_block_scales=up_gate_block_scales,
            down_block_scales=down_block_scales,
            up_gate_row_offsets=up_gate_row_offsets,
            down_row_offsets=down_row_offsets,
            up_gate_slot_offsets=up_gate_slot_offsets,
            down_slot_offsets=down_slot_offsets,
            up_gate_block_size=up_gate_block_size,
            down_block_size=down_block_size,
            act_quant=act_quant,
            gate_bound=resolved_gate_bound,
            up_bound=resolved_up_bound,
        )
        topk_ids_2d = topk_ids.reshape(rows, top_k)
        topk_weights_2d = topk_weights.reshape(rows, top_k)

        for row_index in range(rows):
            accumulated = torch.zeros((hidden_size,), device=input.device, dtype=torch.float32)
            had_hit = torch.zeros((), device=input.device, dtype=torch.bool)
            for k_index in range(top_k):
                safe_slot_1d, is_hit = _resolve_slot_tensor(
                    topk_ids_2d[row_index, k_index], expert_to_slot, num_slots
                )
                if input.device.type == "cpu" and not bool(is_hit):
                    continue
                expert_out = eval_slot(row_index, safe_slot_1d)
                router_weight = topk_weights_2d[row_index, k_index].float()
                accumulated = accumulated + torch.where(
                    is_hit,
                    expert_out[0].float() * router_weight,
                    torch.zeros_like(accumulated),
                )
                had_hit = had_hit | is_hit

            if accumulate:
                updated = (out_2d[row_index].float() + accumulated).to(input.dtype)
                out_2d[row_index].copy_(torch.where(had_hit, updated, out_2d[row_index]))
            else:
                out_2d[row_index].copy_(accumulated.to(input.dtype))
    return result


__all__ = ["moe_ffn_reference"]
