"""Single-CTA-per-row fused ``all_reduce`` + generalized normalization epilogue kernel."""

# Triton JIT kernels use Triton DSL types and constexpr annotations.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._norm.kernels import (
    apply_norm_affine_and_post,
    apply_norm_residual_tile,
    load_norm_gate_act,
    resolve_mod_row_offsets,
)
from piper_kernels._triton.collectives import (
    _advance_step,
    _aligned_ptrs,
    _all_reduce_canonical_sum,
    _all_reduce_single_chunk_exchange,
    _tile_offs,
)


@triton.jit(
    do_not_specialize=(
        "x_ptr",
        "res_ptr",
        "w_ptr",
        "b_ptr",
        "gate_ptr",
        "ms_ptr",
        "mt_ptr",
        "mod_idx_ptr",
        "out_ptr",
        "data_ptrs_ptr",
        "flag_ptrs_ptr",
        "state_ptr",
        "rank",
        "rows",
        "num_cond",
        "row_units",
        "slot_units",
        "row_slot_units",
        "flag_row_stride",
        "sr_row",
        "sw",
        "sb",
        "sg_row",
        "ms_row_stride",
        "mt_row_stride",
        "mod_repeat",
        "mod_period",
        "timeout_ns",
        "in_w_ptr",
        "in_sw",
        "in_b_ptr",
        "in_sb",
    ),
)
def collective_all_reduce_fused_rows_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    gate_ptr,
    ms_ptr,
    mt_ptr,
    mod_idx_ptr,
    out_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    rank: tl.int32,
    rows: tl.int32,
    num_cond: tl.int32,
    row_units: tl.int32,
    slot_units: tl.int64,
    row_slot_units: tl.int32,
    flag_row_stride: tl.int32,
    sr_row: tl.int64,
    sw: tl.int64,
    sb: tl.int64,
    sg_row: tl.int64,
    ms_row_stride: tl.int64,
    mt_row_stride: tl.int64,
    mod_repeat: tl.int64,
    mod_period: tl.int64,
    eps,
    weight_offset,
    mod_scale_offset,
    timeout_ns: tl.int64,
    in_w_ptr,
    in_sw: tl.int64,
    in_b_ptr,
    in_sb: tl.int64,
    in_eps,
    in_weight_offset,
    world_size: tl.constexpr,
    num_slots: tl.constexpr,
    block_k: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    has_residual: tl.constexpr,
    has_norm: tl.constexpr,
    is_layer_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_bias: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_mod_scale: tl.constexpr,
    has_mod_shift: tl.constexpr,
    mod_is_indexed: tl.constexpr,
    mod_python_indexing: tl.constexpr,
    mod_has_repeat: tl.constexpr,
    mod_has_period: tl.constexpr,
    store_out: tl.constexpr,
    norm_before_gate: tl.constexpr = True,
    has_input_norm: tl.constexpr = False,
    input_norm_is_layer: tl.constexpr = False,
    has_input_norm_weight: tl.constexpr = False,
    has_input_norm_bias: tl.constexpr = False,
    affine_unit_stride: tl.constexpr = False,
):
    """Single-CTA-per-row fused ``all_reduce (+ input_norm + residual) (+ norm)`` for decode."""
    if tl.load(state_ptr + 2) != 0:
        return

    pid = tl.program_id(0)
    row = pid.to(tl.int64)
    base_step = tl.load(state_ptr) + 1
    elem_ty: tl.constexpr = x_ptr.dtype.element_ty
    elem_ptr_ty: tl.constexpr = tl.pointer_type(elem_ty)
    unit_scale: tl.constexpr = vec_elems if is_vec16 else 1
    row_width = tl.cast(row_units, tl.int64) * unit_scale
    slot_elems = tl.cast(slot_units, tl.int64) * unit_scale
    row_stride_slot = tl.cast(row_slot_units, tl.int64) * vec_elems

    offs = _tile_offs(tl.cast(0, tl.int64), block_k, vec_elems, is_vec16)
    mask = offs < row_width
    x_row_off = row * row_width
    row_slot_off = row * row_stride_slot

    ok, x, slot_base_row = _all_reduce_single_chunk_exchange(
        x_ptr + x_row_off,
        data_ptrs_ptr,
        flag_ptrs_ptr,
        pid,
        base_step,
        row_slot_off,
        offs,
        mask,
        slot_elems,
        timeout_ns,
        rank,
        flag_row_stride,
        elem_ptr_ty,
        world_size,
        num_slots,
        vec_elems,
        is_p2p_push,
        is_vec16,
    )
    if ok:
        acc = _all_reduce_canonical_sum(
            x,
            data_ptrs_ptr,
            slot_base_row,
            offs,
            mask,
            slot_elems,
            rank,
            elem_ptr_ty,
            world_size,
            vec_elems,
            is_p2p_push,
            is_vec16,
        )
        # Round reduced sum to x.dtype before epilogue to match unfused all_reduce + norm.
        vals = acc.to(elem_ty).to(tl.float32)
        vals = apply_norm_residual_tile(
            vals,
            res_ptr,
            row * sr_row,
            in_w_ptr,
            in_b_ptr,
            offs,
            in_sw,
            in_sb,
            mask,
            row_width,
            in_eps,
            in_weight_offset,
            has_input_norm=has_input_norm,
            has_input_norm_weight=has_input_norm_weight,
            has_residual=has_residual,
            input_norm_is_layer=input_norm_is_layer,
            has_input_norm_bias=has_input_norm_bias,
            in_w_is_unit_stride=affine_unit_stride,
            in_b_is_unit_stride=affine_unit_stride,
        )
        if has_norm:
            if has_norm_gate and not norm_before_gate:
                vals = vals * load_norm_gate_act(
                    gate_ptr, row * sg_row, offs, mask, gate_is_sigmoid
                )
            vals = tl.where(mask, vals, 0.0)
            width_f = row_width.to(tl.float32)
            if is_layer_norm:
                mean = tl.sum(vals, axis=0) / width_f
                vals = tl.where(mask, vals - mean, 0.0)
            inv_std = tl.rsqrt(tl.sum(vals * vals, axis=0) / width_f + eps)
            ms_row_off, mt_row_off = resolve_mod_row_offsets(
                row,
                mod_idx_ptr,
                num_cond,
                ms_row_stride,
                mt_row_stride,
                mod_repeat,
                mod_period,
                has_mod_scale=has_mod_scale,
                has_mod_shift=has_mod_shift,
                mod_is_indexed=mod_is_indexed,
                mod_python_indexing=mod_python_indexing,
                mod_has_repeat=mod_has_repeat,
                mod_has_period=mod_has_period,
            )
            vals = apply_norm_affine_and_post(
                vals * inv_std,
                w_ptr,
                0,
                b_ptr,
                0,
                gate_ptr,
                row * sg_row,
                ms_ptr,
                ms_row_off,
                mt_ptr,
                mt_row_off,
                offs,
                sw,
                sb,
                mask,
                weight_offset,
                mod_scale_offset,
                has_weight=has_norm_weight,
                has_bias=has_norm_bias,
                has_gate=has_norm_gate and norm_before_gate,
                gate_is_sigmoid=gate_is_sigmoid,
                has_mod_scale=has_mod_scale,
                has_mod_shift=has_mod_shift,
                affine_unit_stride=affine_unit_stride,
            )
        if store_out:
            tl.store(
                _aligned_ptrs(out_ptr + x_row_off, offs, vec_elems, is_vec16),
                vals.to(out_ptr.dtype.element_ty),
                mask=mask,
            )
    else:
        tl.atomic_store(state_ptr + 2, base_step, sem="release", scope="gpu")

    _advance_step(state_ptr, base_step, rows)


__all__ = [
    "collective_all_reduce_fused_rows_kernel",
]
