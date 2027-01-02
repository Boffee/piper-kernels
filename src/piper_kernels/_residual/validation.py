"""Residual-update operands and metadata validation shared by operators and fusions.

Entry points validate once; internal chunk execution relies on that contract and
never examines index or gate contents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from piper_kernels._validation import check_tensor_mutability, reject_autograd, require_strided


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
    *,
    dtype: torch.dtype | None = None,
    row_offset: int | None = None,
) -> None:
    """Validate update metadata for one row per leading position of ``input``.

    When ``row_offset`` is ``None``, storage and indices must match ``input``'s
    shape/rows exactly; otherwise they must cover ``[row_offset : row_offset + rows]``.
    """
    if row_offset is not None and (
        isinstance(row_offset, bool) or not isinstance(row_offset, int) or row_offset < 0
    ):
        raise ValueError(f"residual add row_offset must be a non-negative int, got {row_offset}")
    expected_dtype = input.dtype if dtype is None else dtype
    reusable = residual_add.reusable
    expected_shape = (*input.shape[:-1], output_features)
    rows = math.prod(input.shape[:-1])
    required_rows = rows if row_offset is None else row_offset + rows
    compiling = torch.compiler.is_compiling()
    for name, tensor in (
        ("base", residual_add.base),
        ("reusable update", None if reusable is None else reusable.update),
    ):
        if tensor is None:
            continue
        shape_ok = (
            tensor.shape == expected_shape
            if row_offset is None
            else (
                tensor.ndim >= 1
                and tensor.shape[-1] == output_features
                and required_rows <= math.prod(tensor.shape[:-1])
            )
        )
        if (
            not shape_ok
            or tensor.dtype is not expected_dtype
            or tensor.device != input.device
            or tensor.layout is not torch.strided
            or not tensor.is_contiguous()
            or (not compiling and (tensor.is_neg() or tensor.is_conj()))
        ):
            raise ValueError(
                f"residual add {name} must be a contiguous strided {expected_dtype} tensor "
                f"with trailing width {output_features} on {input.device}"
            )
    gates = (residual_add.gate, *(() if reusable is None else (reusable.gate,)))
    for gate in gates:
        if (
            gate.dtype is not expected_dtype
            or gate.device != input.device
            or gate.layout is not torch.strided
            or gate.ndim != 2
            or gate.shape[0] < 1
            or gate.shape[-1] != output_features
            or gate.stride(-1) != 1
            or (not compiling and (gate.is_neg() or gate.is_conj()))
        ):
            raise ValueError(
                "residual add gates must be nonempty two-dimensional column-contiguous "
                f"strided tensors with last dimension {output_features}, dtype "
                f"{expected_dtype}, and device {input.device}"
            )
    idx = residual_add.gate_indices
    if (
        (idx.numel() != rows if row_offset is None else idx.numel() < required_rows)
        or idx.ndim != 1
        or idx.dtype not in (torch.int32, torch.int64)
        or idx.device != input.device
        or idx.layout is not torch.strided
        or not idx.is_contiguous()
    ):
        raise ValueError(
            "residual add indices must be a one-dimensional contiguous INT32 or INT64 "
            f"tensor covering {required_rows} elements on {input.device}"
        )
    reject_autograd(
        input,
        residual_add.base,
        *gates,
        None if reusable is None else reusable.update,
        operator="residual add",
    )
    check_tensor_mutability(
        residual_add.output, name="residual output", allow_non_inference_view=True
    )


def validate_optional_residual_gate(
    gate: torch.Tensor | None,
    gate_indices: torch.Tensor | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    out_shape: tuple[int | torch.SymInt, int | torch.SymInt, int | torch.SymInt],
    allowed_dtypes: tuple[torch.dtype, ...] | None = None,
    operator: str = "",
) -> None:
    """Validate optional broadcast or indexed ``residual_gate`` and ``residual_gate_indices``."""
    if gate_indices is not None and gate is None:
        raise ValueError("residual_gate_indices requires residual_gate")
    if gate is None:
        return
    if hasattr(gate, "_storage_tensors"):
        raise TypeError(
            f"residual_gate must be an unquantized torch.Tensor, got {type(gate).__name__}"
        )
    checked = require_strided(gate, name="residual_gate", allow_neg_conj=True)
    prefix = f"{operator} " if operator else ""
    dtype_ok = (
        checked.dtype in allowed_dtypes
        if allowed_dtypes is not None
        else checked.is_floating_point()
    )
    if checked.device != device or not dtype_ok:
        raise ValueError(
            f"{prefix}residual_gate must be a strided floating-point tensor on {device}"
        )
    if gate_indices is not None:
        if hasattr(gate_indices, "_storage_tensors"):
            raise TypeError(
                "residual_gate_indices must be an unquantized torch.Tensor, "
                f"got {type(gate_indices).__name__}"
            )
        rows = out_shape[0] * out_shape[1]
        if (
            checked.ndim != 2
            or checked.shape[-1] != out_shape[2]
            or checked.stride(-1) != 1
            or checked.dtype is not dtype
        ):
            raise ValueError(
                "indexed residual_gate must be a 2-D column-contiguous tensor of shape "
                f"[G, {out_shape[2]}] and dtype {dtype}"
            )
        g_rows = checked.shape[0]
        if torch.compiler.is_compiling() or isinstance(g_rows, torch.SymInt):
            torch._check(g_rows >= 1, lambda: "indexed residual_gate must have at least 1 row")
        elif g_rows < 1:
            raise ValueError(
                "indexed residual_gate must be a 2-D column-contiguous tensor of shape "
                f"[G, {out_shape[2]}] and dtype {dtype}"
            )
        idx = require_strided(gate_indices, name="residual_gate_indices", allow_neg_conj=False)
        if (
            idx.ndim != 1
            or idx.numel() != rows
            or idx.dtype not in (torch.int32, torch.int64)
            or idx.device != device
            or not idx.is_contiguous()
        ):
            raise ValueError(
                f"residual_gate_indices must be a 1-D contiguous int32/int64 tensor "
                f"with {rows} elements on {device}"
            )
        return
    try:
        broadcast = torch.broadcast_shapes(checked.shape, out_shape)
    except RuntimeError as error:
        raise ValueError(
            f"residual_gate shape {tuple(checked.shape)} is not broadcastable "
            f"to output shape {out_shape}"
        ) from error
    if broadcast != out_shape:
        raise ValueError(
            f"residual_gate shape {tuple(checked.shape)} expands beyond output shape {out_shape}"
        )


__all__ = [
    "ResidualAdd",
    "ReusableUpdate",
    "validate_optional_residual_gate",
    "validate_residual_add",
]
