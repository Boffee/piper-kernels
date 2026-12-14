"""Alignment and slot-strided layout guards for Trellis KV page pools."""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import FakeTensor

_ALIGNMENT_BYTES = 16

type _SymInt = int | torch.SymInt


def _validate_alignment(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.numel() == 0:
        return
    elem_size = tensor.element_size()
    if (tensor.storage_offset() * elem_size) % _ALIGNMENT_BYTES != 0:
        raise ValueError(
            f"{name} storage_offset byte address must be {_ALIGNMENT_BYTES}-byte aligned"
        )
    if (
        not torch.compiler.is_compiling()
        and not isinstance(tensor, FakeTensor)
        and tensor.device.type != "meta"
    ):
        ptr = tensor.data_ptr()
        if ptr != 0 and ptr % _ALIGNMENT_BYTES != 0:
            raise ValueError(f"{name} data pointer must be {_ALIGNMENT_BYTES}-byte aligned")


def _validate_slot_strided(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.layout is not torch.strided:
        raise ValueError(f"{name} must use strided layout")
    if not torch.compiler.is_compiling() and (tensor.is_neg() or tensor.is_conj()):
        raise ValueError(f"{name} must not use negated or conjugated views")

    expected_stride: _SymInt = 1
    for dim in range(tensor.ndim - 1, 0, -1):
        size = tensor.shape[dim]
        stride = tensor.stride(dim)
        if size != 1 and stride != expected_stride:
            raise ValueError(
                f"{name} must be dense row-major within each slot, "
                f"expected stride({dim}) == {expected_stride}, got {stride}"
            )
        expected_stride *= size

    num_slots = tensor.shape[0]
    stride0 = tensor.stride(0)
    if num_slots > 1:
        if stride0 < expected_stride:
            raise ValueError(
                f"{name} stride(0) ({stride0}) must be >= per-slot elements ({expected_stride})"
            )
        if (stride0 * tensor.element_size()) % _ALIGNMENT_BYTES != 0:
            raise ValueError(f"{name} stride(0) byte step must be {_ALIGNMENT_BYTES}-byte aligned")
    _validate_alignment(tensor, name=name)


__all__ = [
    "_SymInt",
    "_validate_alignment",
    "_validate_slot_strided",
]
