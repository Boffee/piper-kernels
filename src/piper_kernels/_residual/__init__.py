"""Residual-update operands and metadata validation shared by operators and fusions.

Entry points validate once; internal chunk execution relies on that contract and
never examines index or gate contents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from piper_kernels._triton import runtime as triton_runtime


@dataclass(frozen=True, slots=True)
class ReusableUpdate:
    """A computed gated update whose ``update`` storage receives the residual sum."""

    update: torch.Tensor
    gate: torch.Tensor


@dataclass(frozen=True, slots=True)
class ResidualAdd:
    """Add ``gate[i] * projection`` to each row of ``base`` after each projected chunk.

    Each row becomes ``base + gate[i] * projection``, stored in ``base``. With a
    ``reusable`` update, it becomes ``base + reusable.gate[i] * reusable.update +
    gate[i] * projection``, stored over ``reusable.update`` so ``base`` is unchanged.
    Gate rows are selected by ``gate_indices``, which wrap negative values under
    ``python_indexing``. Indices must be in each gate's row range (or its negative
    row range with Python indexing); values are not checked.
    Arithmetic is FP32 with one rounding to the storage dtype.
    The projection is rounded to its logical dtype before residual arithmetic;
    native GEMM epilogues preserve that boundary without materializing a tensor.
    FP32 multiply-add contraction can differ between native and standalone paths.
    ``base`` and a reusable update have disjoint storage. Operands must not alias
    a GEMM's prepared input, weights, or scales, which other tiles may still read.
    """

    base: torch.Tensor
    gate: torch.Tensor
    gate_indices: torch.Tensor
    python_indexing: bool
    reusable: ReusableUpdate | None = None

    @property
    def output(self) -> torch.Tensor:
        """Storage that receives the updated rows."""
        return self.base if self.reusable is None else self.reusable.update

    @classmethod
    def from_update(
        cls,
        output: torch.Tensor,
        base: torch.Tensor | None,
        update_gate: torch.Tensor | None,
        gate: torch.Tensor,
        gate_indices: torch.Tensor,
        python_indexing: bool,
        *,
        name: str = "residual",
    ) -> ResidualAdd:
        """Construct an in-place or reusable residual update from optional update operands."""
        if (base is None) != (update_gate is None):
            raise ValueError(
                f"{name} update base and update_gate must both be provided or both omitted"
            )
        if base is None:
            return cls(
                base=output,
                gate=gate,
                gate_indices=gate_indices,
                python_indexing=python_indexing,
            )
        assert update_gate is not None
        return cls(
            base=base,
            gate=gate,
            gate_indices=gate_indices,
            python_indexing=python_indexing,
            reusable=ReusableUpdate(output, update_gate),
        )


def validate_residual_add(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    residual_add: ResidualAdd,
    output_features: int | torch.SymInt,
) -> None:
    """Validate update metadata for one row per leading position of ``input``.

    ``input`` supplies the row shape, dtype, and device. Index values are caller
    preconditions under the library validation contract.
    """
    reusable = residual_add.reusable
    expected_shape = (*input.shape[:-1], output_features)
    for name, tensor in (
        ("base", residual_add.base),
        ("reusable update", None if reusable is None else reusable.update),
    ):
        if tensor is None:
            continue
        if (
            tensor.shape != expected_shape
            or tensor.dtype is not input.dtype
            or tensor.device != input.device
            or tensor.layout is not torch.strided
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"residual add {name} must be a contiguous strided tensor "
                f"with shape {expected_shape}, dtype {input.dtype}, and device {input.device}"
            )
    gates = (residual_add.gate, *(() if reusable is None else (reusable.gate,)))
    for gate in gates:
        if (
            gate.dtype is not input.dtype
            or gate.device != input.device
            or gate.layout is not torch.strided
            or gate.ndim != 2
            or gate.shape[0] < 1
            or gate.shape[-1] != output_features
            or gate.stride(-1) != 1
        ):
            raise ValueError(
                "residual add gates must be nonempty two-dimensional column-contiguous "
                f"strided tensors with last dimension {output_features}, dtype "
                f"{input.dtype}, and device {input.device}"
            )
    rows = math.prod(input.shape[:-1])
    gate_indices = residual_add.gate_indices
    if (
        gate_indices.numel() != rows
        or gate_indices.ndim != 1
        or gate_indices.dtype not in (torch.int32, torch.int64)
        or gate_indices.device != input.device
        or gate_indices.layout is not torch.strided
        or not gate_indices.is_contiguous()
    ):
        raise ValueError(
            "residual add indices must be a one-dimensional contiguous INT32 or INT64 "
            f"tensor with {rows} elements on {input.device}"
        )
    tensors = (residual_add.base, *gates, *(() if reusable is None else (reusable.update,)))
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        raise RuntimeError("residual adds are inference-only and do not support autograd")


def apply_residual_add(
    projection: torch.Tensor,
    residual_add: ResidualAdd,
    row_offset: int = 0,
) -> torch.Tensor:
    """Apply a validated ``ResidualAdd`` via Triton when supported or PyTorch otherwise."""
    if triton_runtime.supports_device(projection.device):
        from . import triton as triton_residual  # noqa: PLC0415 - keep GPU kernels lazy on CPU

        return triton_residual.apply_residual_add(projection, residual_add, row_offset)

    features = projection.shape[-1]
    projection_rows = projection.view(-1, features)
    rows = projection_rows.shape[0]
    base = residual_add.base.view(-1, features)[row_offset : row_offset + rows]
    output = residual_add.output.view(-1, features)[row_offset : row_offset + rows]
    if projection.numel():
        indices = residual_add.gate_indices[row_offset : row_offset + rows]
        if residual_add.python_indexing:
            gate_idx = torch.where(indices < 0, indices + residual_add.gate.shape[0], indices)
        else:
            gate_idx = indices
        total = base.float() + (
            residual_add.gate.index_select(0, gate_idx).float() * projection_rows.float()
        )
        reusable = residual_add.reusable
        if reusable is not None:
            reusable_idx = (
                torch.where(indices < 0, indices + reusable.gate.shape[0], indices)
                if residual_add.python_indexing
                else indices
            )
            total = total + reusable.gate.index_select(0, reusable_idx).float() * output.float()
        output.copy_(total.to(output.dtype))
    return output.view(projection.shape)


def apply_optional_residual(
    projection: torch.Tensor,
    *,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Apply optional gated/indexed FP32 residual addition and optional copy into ``out``."""
    if residual is None:
        if out is None:
            return projection
        out.copy_(projection)
        return out
    if residual_gate is None:
        result = (residual.float() + projection.float()).to(projection.dtype)
    elif residual_gate_indices is not None:
        indices = (
            torch.where(
                residual_gate_indices < 0,
                residual_gate_indices + residual_gate.shape[0],
                residual_gate_indices,
            )
            if python_indexing
            else residual_gate_indices
        )
        selected = residual_gate.index_select(0, indices).reshape(projection.shape)
        result = (residual.float() + selected.float() * projection.float()).to(projection.dtype)
    else:
        result = (residual.float() + residual_gate.float() * projection.float()).to(
            projection.dtype
        )
    if out is None:
        return result
    out.copy_(result)
    return out
