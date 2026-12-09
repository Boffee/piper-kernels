"""Leaf MoE operand/storage dataclasses and ConvRot width checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch

from piper_kernels._input_activations import ActivationSpec, InputActivation
from piper_kernels.ops._linear._splitk import INT8_MAX_REDUCTION_WIDTH
from piper_kernels.weights._convrot._rotation import validate_group_size

_OP_MID_DEFAULTS: tuple[object, ...] = (None, None)
_OP_TAIL_DEFAULTS: tuple[object, ...] = (
    0,
    "swiglu",
    False,
    0,
    None,
    None,
    None,
    None,
    None,
    None,
    0,
    0,
    None,
    None,
    None,
    None,
    None,
)


@dataclass(frozen=True, slots=True)
class _TrellisProjMeta:
    block_scales: torch.Tensor
    row_offsets: torch.Tensor
    slot_offsets: torch.Tensor
    block_size: int


@dataclass(frozen=True, slots=True)
class _MoEWeightStorage:
    gate_up_qdata: torch.Tensor
    gate_up_scale: torch.Tensor | None
    down_qdata: torch.Tensor
    down_scale: torch.Tensor | None
    group_size: int = 0
    activation_fn: str = "swiglu"
    up_first: bool = False
    gate_up_block_scales: torch.Tensor | None = None
    down_block_scales: torch.Tensor | None = None
    gate_up_row_offsets: torch.Tensor | None = None
    down_row_offsets: torch.Tensor | None = None
    gate_up_slot_offsets: torch.Tensor | None = None
    down_slot_offsets: torch.Tensor | None = None
    gate_up_block_size: int = 0
    down_block_size: int = 0
    gate_bound: float | None = None
    up_bound: float | None = None
    gate_alpha: float | None = None
    up_bias: float | None = None

    @property
    def activation(self) -> ActivationSpec:
        return ActivationSpec(
            activation_fn=cast(InputActivation, self.activation_fn),
            up_first=self.up_first,
            gate_bound=self.gate_bound,
            up_bound=self.up_bound,
            gate_alpha=self.gate_alpha,
            up_bias=self.up_bias,
        )

    @property
    def has_trellis(self) -> bool:
        return (
            any(
                tensor is not None
                for tensor in (
                    self.gate_up_block_scales,
                    self.down_block_scales,
                    self.gate_up_row_offsets,
                    self.down_row_offsets,
                    self.gate_up_slot_offsets,
                    self.down_slot_offsets,
                )
            )
            or self.gate_up_block_size != 0
            or self.down_block_size != 0
        )

    def trellis_proj(self, *, is_down: bool) -> _TrellisProjMeta | None:
        block_scales = self.down_block_scales if is_down else self.gate_up_block_scales
        if block_scales is None:
            return None
        row_offsets = self.down_row_offsets if is_down else self.gate_up_row_offsets
        slot_offsets = self.down_slot_offsets if is_down else self.gate_up_slot_offsets
        assert row_offsets is not None
        assert slot_offsets is not None
        return _TrellisProjMeta(
            block_scales=block_scales,
            row_offsets=row_offsets,
            slot_offsets=slot_offsets,
            block_size=self.down_block_size if is_down else self.gate_up_block_size,
        )

    def tensors(self) -> tuple[torch.Tensor | None, ...]:
        return (
            self.gate_up_qdata,
            self.gate_up_scale,
            self.down_qdata,
            self.down_scale,
            self.gate_up_block_scales,
            self.down_block_scales,
            self.gate_up_row_offsets,
            self.down_row_offsets,
            self.gate_up_slot_offsets,
            self.down_slot_offsets,
        )


@dataclass(frozen=True, slots=True)
class _MoEOperands:
    input: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    weights: _MoEWeightStorage
    expert_to_slot: torch.Tensor | None = None
    prepared_scale: torch.Tensor | None = None
    out: torch.Tensor | None = None
    accumulate: bool = False
    active_slots_hint: int = 0
    logical_dtype: torch.dtype | None = None

    @classmethod
    def from_op_args(cls, *args: object, inplace: bool) -> _MoEOperands:
        # PyTorch custom_op dispatch passes positional args with trailing schema defaults trimmed.
        defaults = (
            (*_OP_MID_DEFAULTS, False, *_OP_TAIL_DEFAULTS)
            if inplace
            else (*_OP_MID_DEFAULTS, *_OP_TAIL_DEFAULTS)
        )
        req = 8 if inplace else 7
        a: Any = args + defaults[len(args) - req :]
        if inplace:
            out, mid, acc, tail = a[7], a[8:10], a[10], a[11:]
        else:
            out, mid, acc, tail = None, a[7:9], False, a[9:]
        return cls(
            input=a[0],
            topk_ids=a[1],
            topk_weights=a[2],
            weights=_MoEWeightStorage(*a[3:7], *tail[:3], *tail[4:16]),
            expert_to_slot=mid[0],
            prepared_scale=mid[1],
            out=out,
            accumulate=acc,
            active_slots_hint=tail[3],
            logical_dtype=tail[16],
        )

    def op_args(self, *, inplace: bool) -> tuple[Any, ...]:
        w = self.weights
        head: tuple[Any, ...] = (
            self.input,
            self.topk_ids,
            self.topk_weights,
            w.gate_up_qdata,
            w.gate_up_scale,
            w.down_qdata,
            w.down_scale,
        )
        mid: tuple[Any, ...] = (
            self.expert_to_slot,
            self.prepared_scale,
        )
        tail: tuple[Any, ...] = (
            w.group_size,
            w.activation_fn,
            w.up_first,
            self.active_slots_hint,
            w.gate_up_block_scales,
            w.down_block_scales,
            w.gate_up_row_offsets,
            w.down_row_offsets,
            w.gate_up_slot_offsets,
            w.down_slot_offsets,
            w.gate_up_block_size,
            w.down_block_size,
            w.gate_bound,
            w.up_bound,
            w.gate_alpha,
            w.up_bias,
            self.logical_dtype,
        )
        if inplace:
            assert self.out is not None
            return (*head, self.out, *mid, self.accumulate, *tail)
        return (*head, *mid, *tail)

    def validation_key(self) -> tuple[object, ...]:
        w = self.weights
        return (
            *(
                None if tensor is None else id(tensor)
                for tensor in (
                    self.input,
                    self.topk_ids,
                    self.topk_weights,
                    self.expert_to_slot,
                    self.prepared_scale,
                    self.out,
                    *w.tensors(),
                )
            ),
            self.accumulate,
            w.group_size,
            w.activation_fn,
            w.up_first,
            self.active_slots_hint,
            w.gate_up_block_size,
            w.down_block_size,
            w.gate_bound,
            w.up_bound,
            w.gate_alpha,
            w.up_bias,
            self.logical_dtype,
        )


def _validate_convrot_widths(
    label: str,
    group_size: int,
    hidden_size: int,
    intermediate_size: int,
) -> None:
    validate_group_size(group_size)
    if hidden_size % group_size or intermediate_size % group_size:
        raise ValueError(f"{label} dimensions must be divisible by group_size {group_size}")
    if hidden_size > INT8_MAX_REDUCTION_WIDTH or intermediate_size > INT8_MAX_REDUCTION_WIDTH:
        raise ValueError(
            f"{label} widths must not exceed {INT8_MAX_REDUCTION_WIDTH} "
            f"for INT32 accumulation, got hidden_size={hidden_size}, "
            f"intermediate_size={intermediate_size}"
        )


__all__ = [
    "_MoEOperands",
    "_MoEWeightStorage",
    "_TrellisProjMeta",
    "_validate_convrot_widths",
]
