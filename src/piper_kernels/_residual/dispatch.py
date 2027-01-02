"""Host orchestration, target preparation, and Triton launches for residual updates."""

# Triton's JIT launcher accepts compile-time options outside its Python signature.
# pyright: reportCallIssue=false

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import triton as _triton
from torch.autograd import forward_ad

from piper_kernels._triton.runtime import device_context, supports_device
from piper_kernels._validation import (
    SUPPORTED_LOGICAL_DTYPES,
    check_tensor_mutability,
    is_aligned_inplace_pair,
    is_fake_or_compiling,
    resolve_neg_conj,
    slice_seq_broadcast,
    slice_seq_indices,
    tensors_may_overlap,
)

from . import kernels as _kernels
from .validation import ResidualAdd

_EPILOGUE_BLOCK_SIZE = 256


def _slice_residual_rows(
    projection: torch.Tensor,
    residual_add: ResidualAdd,
    row_offset: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    features = projection.shape[-1]
    rows = math.prod(projection.shape[:-1])
    end = row_offset + rows
    base = residual_add.base.view(math.prod(residual_add.base.shape[:-1]), features)
    output = residual_add.output.view(math.prod(residual_add.output.shape[:-1]), features)
    return projection.view(rows, features), base[row_offset:end], output[row_offset:end], rows


def apply_residual_add_triton(
    projection: torch.Tensor,
    residual_add: ResidualAdd,
    row_offset: int = 0,
) -> torch.Tensor:
    """Add a materialized projection to validated residual rows via Triton.

    ``projection`` is one chunk in the residual's dtype and device: rows in its
    leading dimensions, which flatten without a copy, and column-contiguous
    features. It may alias its output at matching element positions.
    ``row_offset`` locates its rows in the flattened residual and gate indices;
    the chunk must fit there. The result has ``projection``'s shape.
    The owning entry point validates the full residual before chunk execution.
    """
    projection_rows, base, output, _rows = _slice_residual_rows(
        projection, residual_add, row_offset
    )
    features = projection.shape[-1]
    elements = projection.numel()
    if elements:
        gate = residual_add.gate
        reusable = residual_add.reusable
        reusable_gate = None if reusable is None else reusable.gate
        with device_context(projection.device):
            _kernels.residual_add_kernel[(_triton.cdiv(elements, _EPILOGUE_BLOCK_SIZE),)](
                projection_rows,
                base,
                output,
                reusable_gate,
                gate,
                residual_add.gate_indices,
                elements,
                row_offset,
                features=features,
                projection_row_stride=projection_rows.stride(0),
                reusable_gate_row_stride=0 if reusable_gate is None else reusable_gate.stride(0),
                gate_row_stride=gate.stride(0),
                reusable_gate_rows=0 if reusable_gate is None else reusable_gate.shape[0],
                gate_rows=gate.shape[0],
                has_reusable_update=reusable is not None,
                python_indexing=residual_add.python_indexing,
                block_size=_EPILOGUE_BLOCK_SIZE,
                num_warps=4,
            )
    return output.view(projection.shape)


def apply_residual_add(
    projection: torch.Tensor,
    residual_add: ResidualAdd,
    row_offset: int = 0,
) -> torch.Tensor:
    """Apply a validated ``ResidualAdd`` via Triton when supported or PyTorch otherwise."""
    if not torch.compiler.is_compiling() and supports_device(projection.device):
        return apply_residual_add_triton(projection, residual_add, row_offset)

    projection_rows, base, output, rows = _slice_residual_rows(projection, residual_add, row_offset)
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


def _is_unit_broadcast_gate(
    shape: tuple[int | torch.SymInt, ...],
    leading_ndim: int,
    out_features: int | torch.SymInt,
) -> bool:
    return bool(
        1 <= len(shape) <= leading_ndim + 1
        and shape[-1] == out_features
        and all(dim == 1 for dim in shape[:-1])
    )


def prepare_residual_target(
    residual: torch.Tensor,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Prepare the contiguous target buffer receiving a fused residual update."""
    if out is residual:
        return residual
    if out is not None and is_aligned_inplace_pair(out, residual):
        return out
    if out is None:
        return residual.clone(memory_format=torch.contiguous_format)
    out.copy_(residual)
    return out


def can_use_fused_residual(
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    out_features: int | torch.SymInt,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_aliases_operand: bool = False,
) -> bool:
    """Return whether a residual update matches the fused GEMM/epilogue contract."""
    if out_aliases_operand or (out is not None and not out.is_contiguous()):
        return False
    if residual_gate is None:
        return True
    if residual is not None and (
        residual_gate.dtype is not residual.dtype or residual_gate.device != residual.device
    ):
        return False
    if residual_gate_indices is not None:
        rows = math.prod(leading_shape)
        return bool(
            residual_gate.ndim == 2
            and residual_gate.shape[0] >= 1
            and residual_gate.shape[-1] == out_features
            and residual_gate.stride(-1) == 1
            and residual_gate_indices.ndim == 1
            and residual_gate_indices.numel() == rows
            and residual_gate_indices.dtype in (torch.int32, torch.int64)
            and residual_gate_indices.device == residual_gate.device
            and residual_gate_indices.layout is torch.strided
            and residual_gate_indices.is_contiguous()
        )
    shape = tuple(residual_gate.shape)
    if _is_unit_broadcast_gate(shape, len(leading_shape), out_features):
        return residual_gate.stride(-1) == 1
    return (
        shape == (*leading_shape, out_features)
        or (len(leading_shape) == 2 and shape == (leading_shape[0], 1, out_features))
    ) and residual_gate.is_contiguous()


def build_fused_residual(
    *,
    target: torch.Tensor,
    leading_shape: tuple[int | torch.SymInt, ...],
    rows: int | torch.SymInt,
    out_features: int | torch.SymInt,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = False,
) -> ResidualAdd | None:
    """Construct a ``ResidualAdd`` when ``target`` and gate match the fused epilogue contract."""
    if not target.is_contiguous():
        return None
    if residual_gate is None:
        gate = target.new_ones((1, out_features))
        indices = torch.zeros((rows,), dtype=torch.int32, device=target.device)
        return ResidualAdd(base=target, gate=gate, gate_indices=indices, python_indexing=False)
    if residual_gate_indices is not None:
        return ResidualAdd(
            base=target,
            gate=residual_gate,
            gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
        )
    shape = tuple(residual_gate.shape)
    gate_and_indices: tuple[torch.Tensor, torch.Tensor] | None = None
    if (
        _is_unit_broadcast_gate(shape, len(leading_shape), out_features)
        and residual_gate.stride(-1) == 1
    ):
        gate_and_indices = (
            residual_gate.reshape(1, out_features),
            torch.zeros((rows,), dtype=torch.int32, device=target.device),
        )
    elif shape == (*leading_shape, out_features) and residual_gate.is_contiguous():
        gate_and_indices = (
            residual_gate.reshape(rows, out_features),
            torch.arange(rows, dtype=torch.int32, device=target.device),
        )
    elif (
        len(leading_shape) == 2
        and shape == (leading_shape[0], 1, out_features)
        and residual_gate.is_contiguous()
    ):
        batch, seq_q = leading_shape
        gate_and_indices = (
            residual_gate.reshape(batch, out_features),
            torch.arange(batch, dtype=torch.int32, device=target.device).repeat_interleave(seq_q),
        )
    if gate_and_indices is None:
        return None
    gate, indices = gate_and_indices
    return ResidualAdd(base=target, gate=gate, gate_indices=indices, python_indexing=False)


def _can_apply_optional_residual_triton(
    projection: torch.Tensor,
    residual: torch.Tensor,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    out: torch.Tensor | None,
) -> bool:
    """Return whether ``apply_optional_residual`` can run zero-scratch via Triton."""
    if (
        is_fake_or_compiling((projection, residual, residual_gate, residual_gate_indices, out))
        or not supports_device(projection.device)
        or projection.ndim < 1
        or projection.dtype not in SUPPORTED_LOGICAL_DTYPES
        or not projection.is_contiguous()
    ):
        return False
    grad_on = torch.is_grad_enabled()
    spec = (projection.shape, projection.dtype, projection.device)
    if any(
        t is not None
        and (
            t.layout is not torch.strided
            or t.is_neg()
            or t.is_conj()
            or (grad_on and t.requires_grad)
            or forward_ad.unpack_dual(t).tangent is not None
        )
        for t in (projection, residual, residual_gate, out)
    ) or any(
        t is not None and ((t.shape, t.dtype, t.device) != spec or not t.is_contiguous())
        for t in (residual, out)
    ):
        return False
    if out is not None:
        aligned_res = is_aligned_inplace_pair(out, residual)
        aligned_both = aligned_res and is_aligned_inplace_pair(out, projection)
        if any(
            t is not None and not ok and tensors_may_overlap(out, t)
            for t, ok in (
                (residual, aligned_res),
                (projection, aligned_both),
                (residual_gate, False),
                (residual_gate_indices, False),
            )
        ):
            return False
    return can_use_fused_residual(
        leading_shape=tuple(projection.shape[:-1]),
        out_features=projection.shape[-1],
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        out=out,
    )


def slice_seq_residual(
    residual: torch.Tensor | None,
    gate: torch.Tensor | None,
    gate_indices: torch.Tensor | None,
    *,
    batch: int,
    seq_len: int,
    start: int,
    stop: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Slice ``[start:stop]`` from optional 3-D residual and its broadcast or indexed gate."""
    if residual is None:
        return None, None, None
    chunk_res = residual[:, start:stop]
    if gate is None:
        return chunk_res, None, None
    if gate_indices is not None:
        return chunk_res, gate, slice_seq_indices(gate_indices, batch, seq_len, start, stop)
    return chunk_res, slice_seq_broadcast(gate, start, stop), None


def build_chunk_fused_residuals(
    slices: Sequence[tuple[int | None, torch.Tensor, torch.Tensor]],
    *,
    batch: int,
    seq_chunk: int,
    out_features: int,
    dtype: torch.dtype,
    gate: torch.Tensor | None,
    gate_indices: torch.Tensor | None,
    python_indexing: bool,
) -> list[ResidualAdd] | None:
    """Build per-slice ``ResidualAdd`` descriptors when eligible, or return ``None``."""
    if gate is not None and gate.dtype is not dtype:
        return None
    clean_gate = None if gate is None else resolve_neg_conj(gate)
    idx_2d = None if gate_indices is None else gate_indices.view(batch, seq_chunk)
    fused_adds: list[ResidualAdd] = []
    for b, merged_2d, target_view in slices:
        s_idx = gate_indices if (b is None or idx_2d is None) else idx_2d[b]
        s_gate = (
            clean_gate[0 if clean_gate.shape[0] == 1 else b]
            if (
                b is not None
                and clean_gate is not None
                and gate_indices is None
                and clean_gate.ndim == 3
            )
            else clean_gate
        )
        fused = build_fused_residual(
            target=target_view,
            leading_shape=tuple(target_view.shape[:-1]),
            rows=merged_2d.shape[0],
            out_features=out_features,
            residual_gate=s_gate,
            residual_gate_indices=s_idx,
            python_indexing=python_indexing,
        )
        if fused is None:
            return None
        fused_adds.append(fused)
    return fused_adds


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
    if out is not None:
        check_tensor_mutability(out, name="out", allow_non_inference_view=True)
    if residual is None:
        if out is None:
            return projection
        out.copy_(projection)
        return out
    if _can_apply_optional_residual_triton(
        projection, residual, residual_gate, residual_gate_indices, out
    ):
        leading_shape = tuple(projection.shape[:-1])
        target = prepare_residual_target(residual, out)
        residual_add = build_fused_residual(
            target=target,
            leading_shape=leading_shape,
            rows=math.prod(leading_shape),
            out_features=projection.shape[-1],
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
        )
        assert residual_add is not None
        apply_residual_add_triton(projection, residual_add)
        if out is not None:
            torch.autograd.graph.increment_version(out)
        return target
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


__all__ = [
    "apply_optional_residual",
    "apply_residual_add",
    "apply_residual_add_triton",
    "build_chunk_fused_residuals",
    "build_fused_residual",
    "can_use_fused_residual",
    "prepare_residual_target",
    "slice_seq_residual",
]
