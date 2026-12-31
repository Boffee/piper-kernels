"""Zero-I/O StoragePlan builders and unified tensor plan executor for FP8 weights."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Protocol, cast

import torch

from piper_kernels.weights._storage import (
    ConcatSlotSpan,
    GatherSlotSpan,
    SliceSpan,
    SlotSpan,
    StoragePlan,
    StridedSlotSpan,
    WeightStorageLike,
    fixed_slot_slice_plans,
    merge_slot_spec,
    strided_2d_slot_span,
    validate_col_slice_bounds,
    validate_cpu_slot_mapping,
    validate_empty_cpu_slots,
    validate_row_slice_bounds,
)

from .validation import Fp8Layout, cdiv, resolve_fp8_layout


class _Fp8WeightLike(WeightStorageLike, Protocol):
    qdata: torch.Tensor
    scale: torch.Tensor
    block_shape: tuple[int, int] | None


def _layout_of(weight: _Fp8WeightLike) -> Fp8Layout:
    return resolve_fp8_layout(
        tuple(int(d) for d in weight.qdata.shape),
        tuple(int(d) for d in weight.scale.shape),
        block_shape=weight.block_shape,
    )


def _out_block_shape(rows: int, sm: int, sk: int, bm: int, bk: int) -> tuple[int, int] | None:
    """Return canonical derived ``block_shape`` (``None`` for scalar/per-row, else ``(bm, bk)``)."""
    if (sm == 1 and sk == 1) or (sk == 1 and bm == 1 and sm == rows):
        return None
    return (bm, bk)


def _extract_span(
    src: torch.Tensor, span: SlotSpan | StridedSlotSpan | GatherSlotSpan
) -> torch.Tensor:
    flat = src.reshape(-1)
    if isinstance(span, SlotSpan):
        return (
            flat.narrow(0, span.offset, math.prod(span.shape))
            .view(span.shape)
            .clone(memory_format=torch.contiguous_format)
        )
    if isinstance(span, StridedSlotSpan):
        if span.num_chunks == 0 or span.chunk == 0:
            return flat.new_empty(span.shape)
        return (
            flat.as_strided(
                (span.num_chunks, span.chunk), (span.stride, 1), flat.storage_offset() + span.offset
            )
            .clone(memory_format=torch.contiguous_format)
            .view(span.shape)
        )
    if span.offsets.numel() == 0 or math.prod(span.shape) == 0:
        return flat.new_empty(span.shape)
    chunk = int(span.lengths[0])
    idx = (span.offsets // chunk).to(device=src.device, dtype=torch.long)
    return flat.view(-1, chunk).index_select(0, idx).reshape(span.shape).contiguous()


def _apply_fp8_plan(
    weights: Sequence[_Fp8WeightLike], plan: StoragePlan, *, clone_shared: bool
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]:
    out: dict[str, torch.Tensor] = {}
    for name in ("qdata", "scale"):
        spec = plan.slots[name]
        if isinstance(spec, ConcatSlotSpan):
            parts = [
                _extract_span(getattr(weights[i], name), s)
                if s is not None
                else getattr(weights[i], name).reshape(-1)
                for i, s in spec.parts
            ]
            merged = (
                (
                    parts[0].clone(memory_format=torch.contiguous_format)
                    if spec.parts[0][1] is None
                    else parts[0]
                )
                if len(parts) == 1
                else torch.cat([p.reshape(-1) for p in parts], dim=0)
            )
            out[name] = merged.view(spec.shape)
        elif spec is None:
            src = getattr(weights[0], name)
            out[name] = src.clone(memory_format=torch.contiguous_format) if clone_shared else src
        else:
            out[name] = _extract_span(
                getattr(weights[0], name),
                cast("SlotSpan | StridedSlotSpan | GatherSlotSpan", spec),
            )
    return out["qdata"], out["scale"], cast("tuple[int, int] | None", plan.metadata["block_shape"])


def _expand_scale_span(
    layout: Fp8Layout,
    *,
    is_3d: bool,
    target_slots: int,
    target_sm: int,
    target_sk: int,
    target_bm: int,
) -> SliceSpan:
    """Build a contiguous ``SlotSpan`` or ``GatherSlotSpan`` promoting ``scale`` to target grid."""
    out_shape: tuple[int, ...] = (
        (target_slots, target_sm, target_sk) if is_3d else (target_sm, target_sk)
    )
    if (
        target_slots == 0
        or target_sm == 0
        or target_sk == 0
        or (
            layout.scale_slots == target_slots
            and layout.scale_m == target_sm
            and layout.scale_k == target_sk
        )
    ):
        return SlotSpan(0, out_shape)

    slot_idx = (
        torch.zeros(target_slots, dtype=torch.int64)
        if layout.scale_slots == 1
        else torch.arange(target_slots, dtype=torch.int64)
    )
    if layout.scale_m == 1:
        row_map = torch.zeros(target_sm, dtype=torch.int64)
    elif layout.scale_m == target_sm and layout.block_m == target_bm:
        row_map = torch.arange(target_sm, dtype=torch.int64)
    else:
        row_map = (torch.arange(target_sm, dtype=torch.int64) * target_bm) // layout.block_m

    base_rows = (slot_idx[:, None] * layout.scale_m + row_map[None, :]).reshape(-1)
    if layout.scale_k == target_sk:
        offsets = base_rows * layout.scale_k
        lengths = torch.full((offsets.numel(),), target_sk, dtype=torch.int64)
    else:
        offsets = base_rows.repeat_interleave(target_sk)
        lengths = torch.ones((offsets.numel(),), dtype=torch.int64)
    return GatherSlotSpan(offsets=offsets, lengths=lengths, shape=out_shape)


def plan_fp8_row_slice(
    weight: _Fp8WeightLike,
    start: int,
    end: int,
    *,
    cpu_slots: Mapping[str, torch.Tensor] | None = None,
) -> StoragePlan:
    """Build a zero-I/O 2-D row slice plan (using ``GatherSlotSpan`` on misaligned tiled rows)."""
    rows, cols, _, metadata = validate_row_slice_bounds(weight, start, end, cpu_slots=cpu_slots)
    layout = _layout_of(weight)
    length = end - start
    q_span = SlotSpan(start * cols, (length, cols))
    bm, bk, sm, sk = layout.block_m, layout.block_k, layout.scale_m, layout.scale_k

    if layout.is_global_scalar:
        s_span: SliceSpan = None
        out_bs: tuple[int, int] | None = None
    elif length == 0:
        s_span = SlotSpan(0, (0,) if weight.scale.ndim == 1 else (0, sk))
        out_bs = weight.block_shape or (None if (weight.scale.ndim == 1 or sk == 1) else (bm, bk))
    elif sm == 1:
        s_span = None
        out_bs = weight.block_shape or _out_block_shape(length, 1, sk, length, bk)
    elif start % bm == 0 and (end % bm == 0 or end == rows):
        t0, nt = start // bm, cdiv(end, bm) - start // bm
        s_span = SlotSpan(t0, (nt,)) if weight.scale.ndim == 1 else SlotSpan(t0 * sk, (nt, sk))
        out_bs = (
            None
            if weight.scale.ndim == 1
            else (weight.block_shape or _out_block_shape(length, nt, sk, bm, bk))
        )
    elif sk == 0:
        s_span = SlotSpan(0, (length, 0))
        out_bs = (1, bk)
    else:
        tile_indices = torch.arange(start, end, dtype=torch.int64) // bm
        s_span = GatherSlotSpan(
            offsets=tile_indices * sk,
            lengths=torch.full((length,), sk, dtype=torch.int64),
            shape=(length, sk),
        )
        out_bs = None if sk == 1 else (1, bk)
    return StoragePlan(
        slots={"qdata": q_span, "scale": s_span}, metadata={**metadata, "block_shape": out_bs}
    )


def plan_fp8_col_slice(
    weight: _Fp8WeightLike,
    start: int,
    end: int,
    *,
    cpu_slots: Mapping[str, torch.Tensor] | None = None,
) -> StoragePlan:
    """Build a zero-I/O 2-D column slice plan (block_k-aligned when ``scale_k > 1``)."""
    rows, cols, _, metadata = validate_col_slice_bounds(weight, start, end, cpu_slots=cpu_slots)
    layout = _layout_of(weight)
    length = end - start
    bm, bk, sm, sk = layout.block_m, layout.block_k, layout.scale_m, layout.scale_k
    q_span = strided_2d_slot_span(rows, cols, start, end, shape=(rows, length))

    if length == 0:
        if layout.is_global_scalar or (weight.block_shape is None and bm == 1 and sk == 1):
            s_span: SliceSpan = None
            out_bs: tuple[int, int] | None = None
        else:
            s_span = SlotSpan(0, (sm, 0))
            out_bs = weight.block_shape or (bm, bk)
    elif sk > 1 and (start % bk or (end % bk and end != cols)):
        raise ValueError(
            f"Fp8Tensor col slice requires alignment to FP8 block_k={bk}, got [{start}, {end})"
        )
    elif sk == 1:
        s_span = None
        out_bs = weight.block_shape or _out_block_shape(rows, sm, 1, bm, length)
    else:
        c0, nc = start // bk, cdiv(end, bk) - start // bk
        s_span = strided_2d_slot_span(sm, sk, c0, c0 + nc, shape=(sm, nc))
        out_bs = weight.block_shape or _out_block_shape(rows, sm, nc, bm, bk)
    return StoragePlan(
        slots={"qdata": q_span, "scale": s_span}, metadata={**metadata, "block_shape": out_bs}
    )


def plan_fp8_slot_slices(
    weight: _Fp8WeightLike,
    indices: Sequence[int],
    *,
    exported: Mapping[str, torch.Tensor],
    cpu_slots: Mapping[str, torch.Tensor] | None,
    metadata: Mapping[str, object],
) -> tuple[StoragePlan, ...]:
    """Build 3-D→2-D slot slice plans handling both per-slot and global-scalar FP8 scales."""
    validate_cpu_slot_mapping(
        weight, {} if cpu_slots is None else cpu_slots, operation="slot_slice_plans"
    )
    if _layout_of(weight).is_global_scalar:
        return fixed_slot_slice_plans(
            exported,
            {**metadata, "block_shape": None},
            indices,
            skip=frozenset({"scale"}),
            extra_slots=lambda _idx: {"scale": SlotSpan(0, ())},
        )
    return fixed_slot_slice_plans(exported, metadata, indices)


def _resolve_merge_grid(
    weights: Sequence[_Fp8WeightLike], *, stack: bool
) -> tuple[
    tuple[Fp8Layout, ...],
    tuple[int, ...],
    tuple[int, ...],
    int,
    int,
    tuple[int, int] | None,
]:
    layouts = tuple(_layout_of(w) for w in weights)
    cols = layouts[0].cols
    non_unit_bks = {ly.block_k for ly in layouts if ly.scale_k != 1}
    if len(non_unit_bks) > 1:
        op = "stack" if stack else "cat"
        raise ValueError(
            f"Fp8Tensor {op} requires compatible column block_shape across inputs, "
            f"got {sorted(non_unit_bks)}"
        )
    target_bk = next(iter(non_unit_bks)) if non_unit_bks else (cols if cols > 0 else 1)
    target_sk = cdiv(cols, target_bk) if non_unit_bks else 1

    if stack or weights[0].ndim == 3:
        rows = layouts[0].rows
        per_slots = tuple(1 if stack else ly.num_slots for ly in layouts)
        non_unit_bms = {ly.block_m for ly in layouts if ly.scale_m != 1}
        if not non_unit_bms:
            target_sm, target_bm = 1, (rows if rows > 0 else 1)
        elif len(non_unit_bms) == 1:
            target_bm = next(iter(non_unit_bms))
            target_sm = cdiv(rows, target_bm)
        else:
            target_sm, target_bm = rows, 1
        out_bs = _out_block_shape(rows, target_sm, target_sk, target_bm, target_bk)
        return layouts, per_slots, (target_sm,) * len(layouts), target_sk, target_bm, out_bs

    # 2-D row concatenation along dim=0.
    total_rows = sum(ly.rows for ly in layouts)
    per_slots = (1,) * len(layouts)
    non_empty = [ly for ly in layouts if ly.rows > 0]
    unique_bms = {ly.block_m for ly in non_empty}
    if (
        len(unique_bms) == 1
        and all(ly.scale_m == cdiv(ly.rows, ly.block_m) for ly in non_empty)
        and all(ly.rows % ly.block_m == 0 for ly in non_empty[:-1])
    ):
        target_bm = next(iter(unique_bms))
        per_sm = tuple(0 if ly.rows == 0 else ly.scale_m for ly in layouts)
    elif all(ly.scale_m == 1 for ly in layouts):
        target_bm = math.gcd(*(ly.rows for ly in non_empty)) if non_empty else 1
        per_sm = tuple(ly.rows // target_bm for ly in layouts) if non_empty else (0,) * len(layouts)
    else:
        target_bm = 1
        per_sm = tuple(ly.rows for ly in layouts)
    out_bs = _out_block_shape(total_rows, sum(per_sm), target_sk, target_bm, target_bk)
    return layouts, per_slots, per_sm, target_sk, target_bm, out_bs


def plan_fp8_merge_dim0(
    weights: Sequence[_Fp8WeightLike],
    *,
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    stack: bool,
) -> StoragePlan:
    """Build a zero-I/O ``cat_plan`` or ``stack_plan`` reconciling compatible FP8 scale layouts."""
    validate_empty_cpu_slots(weights, cpu_slots, operation="stack_plan" if stack else "cat_plan")
    layouts, per_slots, per_sm, target_sk, target_bm, out_bs = _resolve_merge_grid(
        weights, stack=stack
    )
    first = weights[0]
    is_3d_out = stack or first.ndim == 3
    total_q = len(weights) if stack else sum(int(w.qdata.shape[0]) for w in weights)
    q_tail = tuple(int(d) for d in first.qdata.shape[0 if stack else 1 :])
    q_spec = merge_slot_spec(len(weights), total_dim0=total_q, tail_shape=q_tail, stack=stack)
    s_parts = tuple(
        (
            i,
            _expand_scale_span(
                ly,
                is_3d=is_3d_out,
                target_slots=slots_i,
                target_sm=sm_i,
                target_sk=target_sk,
                target_bm=target_bm,
            ),
        )
        for i, (ly, slots_i, sm_i) in enumerate(zip(layouts, per_slots, per_sm, strict=True))
    )
    s_shape: tuple[int, ...] = (
        (sum(per_slots), per_sm[0], target_sk) if is_3d_out else (sum(per_sm), target_sk)
    )
    return StoragePlan(
        slots={"qdata": q_spec, "scale": ConcatSlotSpan(s_parts, s_shape)},
        metadata={"dtype": first.dtype, "block_shape": out_bs},
    )


def plan_fp8_align_storage_layout(
    weight: _Fp8WeightLike, target: _Fp8WeightLike
) -> StoragePlan | None:
    """Return a zero-I/O ``StoragePlan`` promoting ``weight``'s FP8 scale grid to ``target``."""
    w_ly, t_ly = _layout_of(weight), _layout_of(target)
    target_slots = (
        (1 if target.ndim == 3 else w_ly.scale_slots) if t_ly.is_global_scalar else w_ly.num_slots
    )
    if target.block_shape is not None:
        target_bm, target_bk = target.block_shape
        target_sm, target_sk = cdiv(w_ly.rows, target_bm), cdiv(w_ly.cols, target_bk)
        out_bs: tuple[int, int] | None = target.block_shape
    elif t_ly.scale_m != 1 and t_ly.block_m == 1 and t_ly.scale_k == 1:
        target_sm, target_sk, target_bm, target_bk = w_ly.rows, 1, 1, (w_ly.cols or 1)
        out_bs = None
    elif t_ly.scale_m > 1 or t_ly.scale_k > 1:
        target_bm = t_ly.block_m if t_ly.scale_m > 1 else (w_ly.rows or 1)
        target_bk = t_ly.block_k if t_ly.scale_k > 1 else (w_ly.cols or 1)
        target_sm, target_sk = cdiv(w_ly.rows, target_bm), cdiv(w_ly.cols, target_bk)
        out_bs = _out_block_shape(w_ly.rows, target_sm, target_sk, target_bm, target_bk)
    else:
        target_sm, target_sk, target_bm, target_bk = 1, 1, (w_ly.rows or 1), (w_ly.cols or 1)
        out_bs = None

    if (
        w_ly.scale_slots == target_slots
        and w_ly.scale_m == target_sm
        and w_ly.scale_k == target_sk
        and (target_sm <= 1 or w_ly.block_m == target_bm)
        and (target_sk <= 1 or w_ly.block_k == target_bk)
        and (target.block_shape is None or weight.block_shape == target.block_shape)
    ):
        return None
    if w_ly.scale_slots != 1 and target_slots == 1:
        raise ValueError("Fp8Tensor cannot coarsen per-slot scale to target global scalar layout")
    if w_ly.scale_k != 1 and (target_sk != w_ly.scale_k or target_bk != w_ly.block_k):
        raise ValueError(
            f"Fp8Tensor cannot align column block_k={w_ly.block_k} to target block_k={target_bk}"
        )
    if w_ly.scale_m != 1:
        if target_sm == 1:
            raise ValueError(
                f"Fp8Tensor cannot coarsen row block_m={w_ly.block_m} to target scalar layout"
            )
        if target_bm not in (w_ly.block_m, 1) and w_ly.block_m % target_bm != 0:
            raise ValueError(
                f"Fp8Tensor cannot align row block_m={w_ly.block_m} to target block_m={target_bm}"
            )
    s_span = _expand_scale_span(
        w_ly,
        is_3d=(weight.ndim == 3),
        target_slots=target_slots,
        target_sm=target_sm,
        target_sk=target_sk,
        target_bm=target_bm,
    )
    return StoragePlan(
        slots={"qdata": None, "scale": s_span},
        metadata={"dtype": weight.dtype, "block_shape": out_bs},
    )


def shard_fp8_weight(
    weight: _Fp8WeightLike, dim: int, start: int, length: int
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]:
    """Copy one 2-D row or column shard of an FP8 weight via its zero-I/O slice plan."""
    plan = (
        plan_fp8_row_slice(weight, start, start + length)
        if dim == 0
        else plan_fp8_col_slice(weight, start, start + length)
    )
    return _apply_fp8_plan((weight,), plan, clone_shared=True)


def merge_fp8_dim0_tensors(
    weights: Sequence[_Fp8WeightLike], *, stack: bool
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]:
    """Runtime ``torch.cat`` / ``torch.stack`` along ``dim=0`` executed from its ``StoragePlan``."""
    plan = plan_fp8_merge_dim0(weights, cpu_slots=None, stack=stack)
    return _apply_fp8_plan(weights, plan, clone_shared=True)


def align_fp8_storage_layout(
    weight: _Fp8WeightLike, target: _Fp8WeightLike
) -> tuple[torch.Tensor, tuple[int, int] | None] | None:
    """Promote ``weight``'s FP8 scale tensor to match ``target``'s layout, or return ``None``."""
    plan = plan_fp8_align_storage_layout(weight, target)
    if plan is None:
        return None
    _, scale, block_shape = _apply_fp8_plan((weight,), plan, clone_shared=False)
    return scale, block_shape


__all__ = [
    "align_fp8_storage_layout",
    "merge_fp8_dim0_tensors",
    "plan_fp8_align_storage_layout",
    "plan_fp8_col_slice",
    "plan_fp8_merge_dim0",
    "plan_fp8_row_slice",
    "plan_fp8_slot_slices",
    "shard_fp8_weight",
]
