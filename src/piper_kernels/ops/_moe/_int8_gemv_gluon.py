"""Shared zero-SMEM Gluon warp32/wave32 ConvRot INT8 MoE GEMV (NVIDIA SM80+ & AMD RDNA4)."""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

from typing import Protocol

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context

from ._routing_triton import ChunkRouting, moe_2d_tile_grid
from ._schedule import Int8GemvSchedule


@gluon.jit
def _gluon_unpack_2d_tile_pid(n_tiles):
    """Unpack ``(pid_n, item_idx)`` from ``(n_tiles * items_per_x, grid_y[, split_k])``."""
    pid_0 = gl.program_id(0)
    pid_n = pid_0 % n_tiles
    item_idx = pid_0 // n_tiles
    if gl.num_programs(1) > 1:
        items_per_x = gl.num_programs(0) // n_tiles
        item_idx = gl.program_id(1) * items_per_x + item_idx
    return pid_n, item_idx


@gluon.jit
def _gluon_resolve_slot(
    topk_ids_ptr, expert_to_slot_ptr, k_idx, num_experts, num_slots, has_slot_map: gl.constexpr
):
    """Resolve logical expert ID for ``k_idx`` to a slot index, or ``-1`` on miss."""
    expert_id = gl.load(topk_ids_ptr + k_idx).to(gl.int64)
    if has_slot_map:
        in_range = (expert_id >= 0) & (expert_id < num_experts)
        slot = gl.load(expert_to_slot_ptr + gl.where(in_range, expert_id, 0)).to(gl.int64)
        slot = gl.where(in_range, slot, -1)
    else:
        slot = expert_id
    return gl.where((slot >= 0) & (slot < num_slots), slot, -1)


@gluon.jit
def _dot4_s8(a, b, acc, is_amd_hip: gl.constexpr):
    """Accumulate packed 4xINT8 signed dot product into INT32 via ``v_dot4_i32_i8`` or ``dp4a``."""
    asm: gl.constexpr = (
        "v_dot4_i32_i8 $0, $1, $2, $3" if is_amd_hip else "dp4a.s32.s32 $0, $1, $2, $3;"
    )
    constraints: gl.constexpr = "=v,v,v,v" if is_amd_hip else "=r,r,r,r"
    return gl.inline_asm_elementwise(
        asm=asm, constraints=constraints, args=[a, b, acc], dtype=gl.int32, is_pure=True, pack=1
    )


@gluon.jit
def _weighted_mul_f32(val, weight, is_amd_hip: gl.constexpr):
    """Multiply by router weight; unfused ``mul.rn.f32`` on CUDA matches ``weighted_reduce``."""
    if is_amd_hip:
        return val * weight
    return gl.inline_asm_elementwise(
        asm="mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[val, weight],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _gluon_splitk_bounds(total_iters, pid_k, split_k, is_splitk: gl.constexpr):
    """Return balanced Split-K iteration interval ``[it_start, it_end)`` for ``pid_k``."""
    if not is_splitk:
        return gl.full((), 0, gl.int32), total_iters
    base = total_iters // split_k
    rem = total_iters % split_k
    start = pid_k * base + gl.minimum(pid_k, rem)
    return start, start + base + gl.where(pid_k < rem, 1, 0)


@gluon.jit
def _dot4_vec_multi(
    w_u32,
    x_u32,
    acc,
    out_layout: gl.constexpr,
    warps_n: gl.constexpr,
    vec_u32: gl.constexpr,
    is_amd_hip: gl.constexpr,
):
    """Accumulate ``vec_u32`` packed 4xINT8 words/lane into a 1-reg/lane INT32 accumulator."""
    if vec_u32 == 1:
        return _dot4_s8(
            gl.convert_layout(w_u32, out_layout),
            gl.convert_layout(x_u32, out_layout),
            acc,
            is_amd_hip,
        )
    elif vec_u32 == 2:
        w0, w1 = gl.split(gl.reshape(w_u32, (warps_n, 32, 2)))
        x0, x1 = gl.split(gl.reshape(x_u32, (warps_n, 32, 2)))
        acc = _dot4_s8(
            gl.convert_layout(w0, out_layout), gl.convert_layout(x0, out_layout), acc, is_amd_hip
        )
        return _dot4_s8(
            gl.convert_layout(w1, out_layout), gl.convert_layout(x1, out_layout), acc, is_amd_hip
        )
    else:
        w_e, w_o = gl.split(gl.reshape(w_u32, (warps_n, 32, 2, 2)))
        x_e, x_o = gl.split(gl.reshape(x_u32, (warps_n, 32, 2, 2)))
        w0, w2 = gl.split(w_e)
        w1, w3 = gl.split(w_o)
        x0, x2 = gl.split(x_e)
        x1, x3 = gl.split(x_o)
        acc = _dot4_s8(
            gl.convert_layout(w0, out_layout), gl.convert_layout(x0, out_layout), acc, is_amd_hip
        )
        acc = _dot4_s8(
            gl.convert_layout(w1, out_layout), gl.convert_layout(x1, out_layout), acc, is_amd_hip
        )
        acc = _dot4_s8(
            gl.convert_layout(w2, out_layout), gl.convert_layout(x2, out_layout), acc, is_amd_hip
        )
        return _dot4_s8(
            gl.convert_layout(w3, out_layout), gl.convert_layout(x3, out_layout), acc, is_amd_hip
        )


@gluon.jit
def _load_u32_vec(ptr, kb, z_w, k64, masked: gl.constexpr, evict_first: gl.constexpr):
    """Load one coalesced vector of packed 4xINT8 words with optional tail mask and eviction."""
    if not masked:
        return gl.load(ptr, eviction_policy="evict_first") if evict_first else gl.load(ptr)
    k_mask = (kb + z_w) < k64
    if evict_first:
        return gl.load(ptr, mask=k_mask, other=0, eviction_policy="evict_first")
    return gl.load(ptr, mask=k_mask, other=0)


@gluon.jit
def _load_tile_lane(
    tile_pair_ids_ptr,
    pair_base,
    lane: gl.constexpr,
    m0,
    top_k,
    per_expert_input: gl.constexpr,
    enabled: gl.constexpr,
):
    """Load one batched tile lane ``(pair_id, valid, input_row_idx)`` when ``enabled``."""
    if not enabled:
        return gl.full((), 0, gl.int64), False, m0
    p = gl.load(tile_pair_ids_ptr + pair_base + lane).to(gl.int64)
    v = p >= 0
    return p, v, (p if per_expert_input else (p // top_k)) if v else m0


@gluon.jit
def _accum_lane(
    w0, xq_u32_ptr, m_i, v_i, acc, z_w, kb, k64,
    acc_layout: gl.constexpr, warps_n: gl.constexpr, vec_u32: gl.constexpr,
    masked: gl.constexpr, is_amd_hip: gl.constexpr,
):  # fmt: skip
    """Load one active input vector and accumulate against already-loaded weight slice ``w0``."""
    if v_i:
        x_i = _load_u32_vec(xq_u32_ptr + m_i * k64 + z_w + kb, kb, z_w, k64, masked, False)
        return _dot4_vec_multi(w0, x_i, acc, acc_layout, warps_n, vec_u32, is_amd_hip)
    return acc


@gluon.jit
def _gemv_k_step(
    xq_u32_ptr, wq_u32_ptr, w_row_base, z_w, kb, k64,
    m0, m1, m2, m3, m4, m5, m6, m7,
    v1, v2, v3, v4, v5, v6, v7,
    a0, a1, a2, a3, a4, a5, a6, a7,
    acc_layout: gl.constexpr, warps_n: gl.constexpr, vec_u32: gl.constexpr,
    block_m: gl.constexpr, masked: gl.constexpr, is_amd_hip: gl.constexpr,
):  # fmt: skip
    """Accumulate one warp32/wave32 K-slice of active inputs and weights."""
    if is_amd_hip and block_m == 4:
        # Batch x0..x3 + w0 loads on RDNA4 to overlap global_load_b128 latency before v_dot4.
        x0 = _load_u32_vec(xq_u32_ptr + m0 * k64 + z_w + kb, kb, z_w, k64, masked, False)
        x1, x2, x3 = x0, x0, x0
        if v1:
            x1 = _load_u32_vec(xq_u32_ptr + m1 * k64 + z_w + kb, kb, z_w, k64, masked, False)
            if v2:
                x2 = _load_u32_vec(xq_u32_ptr + m2 * k64 + z_w + kb, kb, z_w, k64, masked, False)
                if v3:
                    x3 = _load_u32_vec(
                        xq_u32_ptr + m3 * k64 + z_w + kb, kb, z_w, k64, masked, False
                    )
        w0 = _load_u32_vec(wq_u32_ptr + w_row_base + kb, kb, z_w, k64, masked, True)
        a0 = _dot4_vec_multi(w0, x0, a0, acc_layout, warps_n, vec_u32, is_amd_hip)
        if v1:
            a1 = _dot4_vec_multi(w0, x1, a1, acc_layout, warps_n, vec_u32, is_amd_hip)
            if v2:
                a2 = _dot4_vec_multi(w0, x2, a2, acc_layout, warps_n, vec_u32, is_amd_hip)
                if v3:
                    a3 = _dot4_vec_multi(w0, x3, a3, acc_layout, warps_n, vec_u32, is_amd_hip)
        return a0, a1, a2, a3, a4, a5, a6, a7

    # Load weights once and stream active inputs one at a time to stay spill-free up to block_m=8.
    w0 = _load_u32_vec(wq_u32_ptr + w_row_base + kb, kb, z_w, k64, masked, True)
    a0 = _accum_lane(
        w0, xq_u32_ptr, m0, True, a0, z_w, kb, k64, acc_layout, warps_n, vec_u32, masked, is_amd_hip
    )
    if block_m >= 4:  # noqa: SIM102 - constexpr outer guard
        if v1:
            a1 = _accum_lane(
                w0, xq_u32_ptr, m1, True, a1, z_w, kb, k64,
                acc_layout, warps_n, vec_u32, masked, is_amd_hip,
            )  # fmt: skip
            a2 = _accum_lane(
                w0, xq_u32_ptr, m2, v2, a2, z_w, kb, k64,
                acc_layout, warps_n, vec_u32, masked, is_amd_hip,
            )  # fmt: skip
            a3 = _accum_lane(
                w0, xq_u32_ptr, m3, v3, a3, z_w, kb, k64,
                acc_layout, warps_n, vec_u32, masked, is_amd_hip,
            )  # fmt: skip
            if block_m >= 8:  # noqa: SIM102 - constexpr outer guard
                if v4:
                    a4 = _accum_lane(
                        w0, xq_u32_ptr, m4, True, a4, z_w, kb, k64,
                        acc_layout, warps_n, vec_u32, masked, is_amd_hip,
                    )  # fmt: skip
                    a5 = _accum_lane(
                        w0, xq_u32_ptr, m5, v5, a5, z_w, kb, k64,
                        acc_layout, warps_n, vec_u32, masked, is_amd_hip,
                    )  # fmt: skip
                    a6 = _accum_lane(
                        w0, xq_u32_ptr, m6, v6, a6, z_w, kb, k64,
                        acc_layout, warps_n, vec_u32, masked, is_amd_hip,
                    )  # fmt: skip
                    a7 = _accum_lane(
                        w0, xq_u32_ptr, m7, v7, a7, z_w, kb, k64,
                        acc_layout, warps_n, vec_u32, masked, is_amd_hip,
                    )  # fmt: skip
    return a0, a1, a2, a3, a4, a5, a6, a7


@gluon.jit
def _down_fused_k_step(
    xq_u32_ptr, wq_u32_ptr, x_row_base, w0_base, w1_base, z_w, kb, k64, a0, a1,
    acc_layout: gl.constexpr, warps_n: gl.constexpr, rows_per_warp: gl.constexpr,
    vec_u32: gl.constexpr, masked: gl.constexpr, is_amd_hip: gl.constexpr,
):  # fmt: skip
    """Load one K-slice of input and 1-2 down_proj rows and accumulate INT8 dot products."""
    xv = _load_u32_vec(xq_u32_ptr + x_row_base + z_w + kb, kb, z_w, k64, masked, False)
    w0 = _load_u32_vec(wq_u32_ptr + w0_base + kb, kb, z_w, k64, masked, True)
    w1 = (
        _load_u32_vec(wq_u32_ptr + w1_base + kb, kb, z_w, k64, masked, True)
        if rows_per_warp == 2
        else w0
    )
    a0 = _dot4_vec_multi(w0, xv, a0, acc_layout, warps_n, vec_u32, is_amd_hip)
    if rows_per_warp == 2:
        a1 = _dot4_vec_multi(w1, xv, a1, acc_layout, warps_n, vec_u32, is_amd_hip)
    return a0, a1


@gluon.jit
def _store_lane(
    acc, v_i, x_scale_ptr, w_scale_vec, output_ptr, m_i, pair_i, pid_k,
    n_idx_acc, n_valid_acc, num_pairs, out64, is_splitk: gl.constexpr,
):  # fmt: skip
    """Reduce one active lane's INT32 accumulator across K and store output or Split-K partial."""
    if v_i:
        s = gl.sum(acc, axis=1)
        if is_splitk:
            off = (pid_k.to(gl.int64) * num_pairs.to(gl.int64) + pair_i) * out64 + n_idx_acc
            gl.store(output_ptr + off, s, mask=n_valid_acc)
        else:
            xs = gl.load(x_scale_ptr + m_i).to(gl.float32)
            val = ((s.to(gl.float32) * xs) * w_scale_vec).to(output_ptr.dtype.element_ty)
            gl.store(output_ptr + pair_i * out64 + n_idx_acc, val, mask=n_valid_acc)


@gluon.jit
def _store_down_fused_row(out_row_ptr, n_acc, n_valid, tot, had_hit, accumulate: gl.constexpr):
    """Store or accumulate one fused ``down_proj`` output row vector."""
    if accumulate:
        if had_hit != 0:
            ex = gl.load(out_row_ptr + n_acc, mask=n_valid, other=0.0).to(gl.float32)
            gl.store(out_row_ptr + n_acc, (ex + tot).to(out_row_ptr.dtype.element_ty), mask=n_valid)
    else:
        gl.store(out_row_ptr + n_acc, tot.to(out_row_ptr.dtype.element_ty), mask=n_valid)


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "k_vec",
        "w_slot_stride_vec",
        "w_scale_slot_stride",
        "num_experts",
        "num_slots",
        "num_pairs",
        "top_k",
        "grid_tiles",
        "split_k",
    ]
)
def int8_moe_gemv_kernel(
    xq_u32_ptr, x_scale_ptr, wq_i8_ptr, w_scale_ptr,
    topk_ids_ptr, expert_to_slot_ptr, tile_slots_ptr, tile_pair_ids_ptr, output_ptr,
    out_features, k_vec, w_slot_stride_vec, w_scale_slot_stride,
    num_experts, num_slots, num_pairs, top_k, grid_tiles, split_k,
    block_m: gl.constexpr, warps_n: gl.constexpr, vec_u32: gl.constexpr,
    batched: gl.constexpr, has_slot_map: gl.constexpr, per_expert_input: gl.constexpr,
    is_splitk: gl.constexpr, is_amd_hip: gl.constexpr,
):  # fmt: skip
    """Zero-SMEM multi-warp-N warp32/wave32 ConvRot INT8 MoE GEMV (NVIDIA SM80+ & AMD RDNA4)."""
    gl.static_assert((block_m == 1) | (block_m == 4) | (block_m == 8))
    gl.static_assert((vec_u32 == 1) | (vec_u32 == 2) | (vec_u32 == 4))

    n_tiles = tl.cdiv(out_features, warps_n)
    pid_n, pid_tile = _gluon_unpack_2d_tile_pid(n_tiles)
    if pid_tile >= grid_tiles:
        return
    pid_k = gl.program_id(2) if is_splitk else gl.full((), 0, gl.int32)
    zero_i64 = gl.full((), 0, gl.int64)

    if batched:
        slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
        if slot < 0:
            return
        pair_base = pid_tile.to(gl.int64) * block_m
        p0 = gl.load(tile_pair_ids_ptr + pair_base).to(gl.int64)
        if p0 < 0:
            return
        m0 = p0 if per_expert_input else (p0 // top_k)
        p1, v1, m1 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 1, m0, top_k, per_expert_input, block_m >= 4
        )
        p2, v2, m2 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 2, m0, top_k, per_expert_input, block_m >= 4
        )
        p3, v3, m3 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 3, m0, top_k, per_expert_input, block_m >= 4
        )
        p4, v4, m4 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 4, m0, top_k, per_expert_input, block_m >= 8
        )
        p5, v5, m5 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 5, m0, top_k, per_expert_input, block_m >= 8
        )
        p6, v6, m6 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 6, m0, top_k, per_expert_input, block_m >= 8
        )
        p7, v7, m7 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 7, m0, top_k, per_expert_input, block_m >= 8
        )
    else:
        slot = _gluon_resolve_slot(
            topk_ids_ptr, expert_to_slot_ptr, pid_tile, num_experts, num_slots, has_slot_map
        )
        if slot < 0:
            return
        p0 = pid_tile.to(gl.int64)
        p1, p2, p3, p4, p5, p6, p7 = (
            zero_i64, zero_i64, zero_i64, zero_i64, zero_i64, zero_i64, zero_i64,
        )  # fmt: skip
        v1, v2, v3, v4, v5, v6, v7 = False, False, False, False, False, False, False
        m0 = p0 if per_expert_input else (p0 // top_k)
        m1, m2, m3, m4, m5, m6, m7 = m0, m0, m0, m0, m0, m0, m0

    step_u32: gl.constexpr = 32 * vec_u32
    w_layout: gl.constexpr = gl.BlockedLayout([1, vec_u32], [1, 32], [warps_n, 1], [1, 0])
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [warps_n, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, w_layout)
    acc_row_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    k_layout: gl.constexpr = gl.SliceLayout(0, w_layout)

    n_idx = pid_n * warps_n + gl.arange(0, warps_n, layout=row_layout)
    n_safe_64 = gl.minimum(n_idx, out_features - 1).to(gl.int64)
    n_idx_acc = gl.convert_layout(n_safe_64, acc_row_layout)
    n_valid_acc = gl.convert_layout(n_idx < out_features, acc_row_layout)

    k_offs = gl.arange(0, step_u32, layout=k_layout).to(gl.int64)
    out64 = out_features.to(gl.int64)
    # Scaling by constexpr vec_u32 preserves 16-byte alignment proof despite do_not_specialize.
    k64 = k_vec.to(gl.int64) * vec_u32
    w_slot_stride_u32 = w_slot_stride_vec.to(gl.int64) * vec_u32
    wq_u32_ptr = wq_i8_ptr.to(gl.pointer_type(gl.uint32))
    z_w = gl.zeros((warps_n,), dtype=gl.int64, layout=row_layout)[:, None]
    w_row_base = (slot * w_slot_stride_u32 + n_safe_64 * k64)[:, None]

    a0 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout)
    a1 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout) if block_m >= 4 else a0
    a2 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout) if block_m >= 4 else a0
    a3 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout) if block_m >= 4 else a0
    a4 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout) if block_m >= 8 else a0
    a5 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout) if block_m >= 8 else a0
    a6 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout) if block_m >= 8 else a0
    a7 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout) if block_m >= 8 else a0

    n_full = k_vec // 32
    it_start, it_end = _gluon_splitk_bounds(tl.cdiv(k_vec, 32), pid_k, split_k, is_splitk)
    full_end = gl.maximum(it_start, gl.minimum(it_end, n_full))
    for it in tl.range(it_start, full_end, loop_unroll_factor=1):
        kb = (it.to(gl.int64) * step_u32 + k_offs)[None, :]
        a0, a1, a2, a3, a4, a5, a6, a7 = _gemv_k_step(
            xq_u32_ptr, wq_u32_ptr, w_row_base, z_w, kb, k64,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            a0, a1, a2, a3, a4, a5, a6, a7,
            acc_layout, warps_n, vec_u32, block_m, False, is_amd_hip,
        )  # fmt: skip
    if (it_start <= n_full) & (it_end > n_full):
        kb = (n_full.to(gl.int64) * step_u32 + k_offs)[None, :]
        a0, a1, a2, a3, a4, a5, a6, a7 = _gemv_k_step(
            xq_u32_ptr, wq_u32_ptr, w_row_base, z_w, kb, k64,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            a0, a1, a2, a3, a4, a5, a6, a7,
            acc_layout, warps_n, vec_u32, block_m, True, is_amd_hip,
        )  # fmt: skip

    ws = (
        gl.full((warps_n,), 1.0, gl.float32, layout=acc_row_layout)
        if is_splitk
        else gl.load(w_scale_ptr + slot * w_scale_slot_stride + n_idx_acc).to(gl.float32)
    )
    _store_lane(
        a0, True, x_scale_ptr, ws, output_ptr, m0, p0, pid_k, n_idx_acc, n_valid_acc,
        num_pairs, out64, is_splitk,
    )  # fmt: skip
    if block_m >= 4:  # noqa: SIM102 - constexpr outer guard
        if v1:
            _store_lane(
                a1, True, x_scale_ptr, ws, output_ptr, m1, p1, pid_k, n_idx_acc, n_valid_acc,
                num_pairs, out64, is_splitk,
            )  # fmt: skip
            _store_lane(
                a2, v2, x_scale_ptr, ws, output_ptr, m2, p2, pid_k, n_idx_acc, n_valid_acc,
                num_pairs, out64, is_splitk,
            )  # fmt: skip
            _store_lane(
                a3, v3, x_scale_ptr, ws, output_ptr, m3, p3, pid_k, n_idx_acc, n_valid_acc,
                num_pairs, out64, is_splitk,
            )  # fmt: skip
            if block_m >= 8:  # noqa: SIM102 - constexpr outer guard
                if v4:
                    _store_lane(
                        a4, True, x_scale_ptr, ws, output_ptr, m4, p4, pid_k, n_idx_acc,
                        n_valid_acc, num_pairs, out64, is_splitk,
                    )  # fmt: skip
                    _store_lane(
                        a5, v5, x_scale_ptr, ws, output_ptr, m5, p5, pid_k, n_idx_acc,
                        n_valid_acc, num_pairs, out64, is_splitk,
                    )  # fmt: skip
                    _store_lane(
                        a6, v6, x_scale_ptr, ws, output_ptr, m6, p6, pid_k, n_idx_acc,
                        n_valid_acc, num_pairs, out64, is_splitk,
                    )  # fmt: skip
                    _store_lane(
                        a7, v7, x_scale_ptr, ws, output_ptr, m7, p7, pid_k, n_idx_acc,
                        n_valid_acc, num_pairs, out64, is_splitk,
                    )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "out_row_stride",
        "k_vec",
        "w_slot_stride_vec",
        "w_scale_slot_stride",
        "num_experts",
        "num_slots",
        "top_k",
    ]
)
def int8_moe_down_fused_kernel(
    xq_u32_ptr, x_scale_ptr, wq_i8_ptr, w_scale_ptr,
    topk_ids_ptr, topk_weights_ptr, expert_to_slot_ptr, output_ptr,
    out_features, out_row_stride, k_vec, w_slot_stride_vec, w_scale_slot_stride,
    num_experts, num_slots, top_k,
    warps_n: gl.constexpr, rows_per_warp: gl.constexpr, vec_u32: gl.constexpr,
    has_slot_map: gl.constexpr, accumulate: gl.constexpr, is_amd_hip: gl.constexpr,
):  # fmt: skip
    """Fused M=1 zero-SMEM Gluon ConvRot INT8 ``down_proj`` + weighted reduce."""
    gl.static_assert((rows_per_warp == 1) | (rows_per_warp == 2))
    gl.static_assert((vec_u32 == 1) | (vec_u32 == 2) | (vec_u32 == 4))

    pid_n = gl.program_id(0)
    row_idx = gl.program_id(1).to(gl.int64)
    step_u32: gl.constexpr = 32 * vec_u32
    w_layout: gl.constexpr = gl.BlockedLayout([1, vec_u32], [1, 32], [warps_n, 1], [1, 0])
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [warps_n, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, w_layout)
    acc_row_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    k_layout: gl.constexpr = gl.SliceLayout(0, w_layout)

    w_ids = gl.arange(0, warps_n, layout=row_layout)
    n0_idx = pid_n * (warps_n * rows_per_warp) + w_ids * rows_per_warp
    n0_64 = gl.minimum(n0_idx, out_features - 1).to(gl.int64)
    n0_acc = gl.convert_layout(n0_64, acc_row_layout)
    n0_valid = gl.convert_layout(n0_idx < out_features, acc_row_layout)
    if rows_per_warp == 2:
        n1_idx = n0_idx + 1
        n1_64 = gl.minimum(n1_idx, out_features - 1).to(gl.int64)
        n1_acc = gl.convert_layout(n1_64, acc_row_layout)
        n1_valid = gl.convert_layout(n1_idx < out_features, acc_row_layout)
    else:
        n1_64, n1_acc, n1_valid = n0_64, n0_acc, n0_valid

    k_offs = gl.arange(0, step_u32, layout=k_layout).to(gl.int64)
    k64 = k_vec.to(gl.int64) * vec_u32
    w_slot_stride_u32 = w_slot_stride_vec.to(gl.int64) * vec_u32
    n_full = k_vec // 32
    wq_u32_ptr = wq_i8_ptr.to(gl.pointer_type(gl.uint32))
    z_w = gl.zeros((warps_n,), dtype=gl.int64, layout=row_layout)[:, None]
    pair_base = row_idx * top_k.to(gl.int64)

    t0 = gl.zeros((warps_n,), dtype=gl.float32, layout=acc_row_layout)
    t1 = gl.zeros((warps_n,), dtype=gl.float32, layout=acc_row_layout)
    had_hit = gl.full((), 0, gl.int32)

    for k in tl.range(top_k):
        pair_idx = pair_base + k.to(gl.int64)
        slot = _gluon_resolve_slot(
            topk_ids_ptr, expert_to_slot_ptr, pair_idx, num_experts, num_slots, has_slot_map
        )
        if slot >= 0:
            had_hit = gl.full((), 1, gl.int32)
            in_scale = gl.load(x_scale_ptr + pair_idx).to(gl.float32)
            router_w = gl.load(topk_weights_ptr + pair_idx).to(gl.float32)
            slot_scale_base = slot * w_scale_slot_stride
            ws0 = gl.load(w_scale_ptr + slot_scale_base + n0_acc).to(gl.float32)
            ws1 = (
                gl.load(w_scale_ptr + slot_scale_base + n1_acc).to(gl.float32)
                if rows_per_warp == 2
                else ws0
            )
            slot_w_base = slot * w_slot_stride_u32
            w0_base = (slot_w_base + n0_64 * k64)[:, None]
            w1_base = (slot_w_base + n1_64 * k64)[:, None]
            x_row_base = pair_idx * k64

            a0 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout)
            a1 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout)
            for it in tl.range(0, n_full, loop_unroll_factor=1):
                kb = (it.to(gl.int64) * step_u32 + k_offs)[None, :]
                a0, a1 = _down_fused_k_step(
                    xq_u32_ptr, wq_u32_ptr, x_row_base, w0_base, w1_base, z_w,
                    kb, k64, a0, a1, acc_layout, warps_n, rows_per_warp, vec_u32, False, is_amd_hip,
                )  # fmt: skip
            if n_full * 32 < k_vec:
                kb = (n_full.to(gl.int64) * step_u32 + k_offs)[None, :]
                a0, a1 = _down_fused_k_step(
                    xq_u32_ptr, wq_u32_ptr, x_row_base, w0_base, w1_base, z_w,
                    kb, k64, a0, a1, acc_layout, warps_n, rows_per_warp, vec_u32, True, is_amd_hip,
                )  # fmt: skip
            t0 = t0 + _weighted_mul_f32(
                (gl.sum(a0, axis=1).to(gl.float32) * in_scale) * ws0, router_w, is_amd_hip
            )
            if rows_per_warp == 2:
                t1 = t1 + _weighted_mul_f32(
                    (gl.sum(a1, axis=1).to(gl.float32) * in_scale) * ws1, router_w, is_amd_hip
                )

    out_row_ptr = output_ptr + row_idx * out_row_stride.to(gl.int64)
    _store_down_fused_row(out_row_ptr, n0_acc, n0_valid, t0, had_hit, accumulate)
    if rows_per_warp == 2:
        _store_down_fused_row(out_row_ptr, n1_acc, n1_valid, t1, had_hit, accumulate)


def resolve_int8_vec_u32(in_features: int, weight_ptr: int = 0, weight_slot_stride: int = 0) -> int:
    """Select the widest aligned warp32/wave32 packed-u32 vector width (4, 2, or 1)."""
    if (
        in_features >= 512
        and in_features % 16 == 0
        and weight_ptr % 16 == 0
        and weight_slot_stride % 16 == 0
    ):
        return 4
    if (
        in_features >= 256
        and in_features % 8 == 0
        and weight_ptr % 8 == 0
        and weight_slot_stride % 8 == 0
    ):
        return 2
    return 1


def _prepare_gemv_u32_args(
    x_q: torch.Tensor, w_q: torch.Tensor, in_features: int
) -> tuple[torch.Tensor, int, int, int]:
    w_slot_stride = w_q.stride(0)
    vec_u32 = resolve_int8_vec_u32(in_features, w_q.data_ptr(), w_slot_stride)
    if x_q.data_ptr() % (4 * vec_u32) != 0:
        x_q = x_q.clone()
    return (
        x_q.contiguous().view(torch.uint32),
        vec_u32,
        (in_features // 4) // vec_u32,
        (w_slot_stride // 4) // vec_u32,
    )


def launch_int8_gemv(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    routing: ChunkRouting,
    output: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    num_slots: int,
    split_k: int,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    is_amd_hip: bool,
    schedule: Int8GemvSchedule,
) -> None:
    """Launch shared zero-SMEM Gluon ConvRot INT8 MoE GEMV."""
    if out_features <= 0 or in_features <= 0:
        return
    if batched:
        assert routing.tile_slots is not None
        assert routing.tile_pair_ids is not None
        grid_tiles = routing.tile_slots.shape[0]
    else:
        grid_tiles = routing.num_pairs
    if grid_tiles <= 0:
        return

    x_u32, vec_u32, k_vec, w_slot_stride_vec = _prepare_gemv_u32_args(x_q, w_q, in_features)
    grid = moe_2d_tile_grid(
        triton.cdiv(out_features, schedule.warps_n),
        grid_tiles,
        num_warps=schedule.warps_n,
        is_amd_hip=is_amd_hip,
        split_k=split_k,
    )
    with device_context(x_q.device):
        int8_moe_gemv_kernel[grid](
            x_u32, x_scale.reshape(-1), w_q, w_scale,
            None if batched else routing.topk_ids_flat,
            None if batched else routing.expert_to_slot,
            routing.tile_slots, routing.tile_pair_ids, output,
            out_features, k_vec, w_slot_stride_vec, w_scale.stride(0),
            routing.num_experts, num_slots, routing.num_pairs, routing.top_k, grid_tiles, split_k,
            block_m=schedule.block_m, warps_n=schedule.warps_n, vec_u32=vec_u32,
            batched=batched, has_slot_map=False if batched else routing.has_slot_map,
            per_expert_input=per_expert_input, is_splitk=is_splitk, is_amd_hip=is_amd_hip,
            num_warps=schedule.warps_n,
        )  # fmt: skip


def launch_int8_down_fused(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    routing: ChunkRouting,
    topk_weights_flat: torch.Tensor,
    output: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    num_slots: int,
    accumulate: bool,
    is_amd_hip: bool,
    schedule: Int8GemvSchedule,
) -> None:
    """Launch shared fused sparse-decode Gluon ConvRot INT8 ``down_proj`` + weighted reduce."""
    if out_features <= 0 or in_features <= 0 or output.shape[0] <= 0:
        return
    x_u32, vec_u32, k_vec, w_slot_stride_vec = _prepare_gemv_u32_args(x_q, w_q, in_features)
    grid = (triton.cdiv(out_features, schedule.warps_n * schedule.rows_per_warp), output.shape[0])
    with device_context(x_q.device):
        int8_moe_down_fused_kernel[grid](
            x_u32, x_scale.reshape(-1), w_q, w_scale,
            routing.topk_ids_flat, topk_weights_flat, routing.expert_to_slot, output,
            out_features, output.stride(0), k_vec, w_slot_stride_vec, w_scale.stride(0),
            routing.num_experts, num_slots, routing.top_k,
            warps_n=schedule.warps_n, rows_per_warp=schedule.rows_per_warp, vec_u32=vec_u32,
            has_slot_map=routing.has_slot_map, accumulate=accumulate, is_amd_hip=is_amd_hip,
            num_warps=schedule.warps_n,
        )  # fmt: skip


class _GluonKernel(Protocol):
    arg_names: list[str]


_COMMON_GEMV_SIG: dict[str, str] = {
    "xq_u32_ptr": "*u32",
    "x_scale_ptr": "*fp32",
    "wq_i8_ptr": "*i8",
    "w_scale_ptr": "*fp32",
}


def _compile_gluon(
    kernel: _GluonKernel,
    signature: dict[str, str],
    constexprs: dict[str, object],
    target: GPUTarget,
    num_warps: int,
    compile_fn: TritonCompileFn,
) -> triton.compiler.CompiledKernel:
    """Compile a Gluon kernel offline with 16-byte pointer divisibility attributes."""
    attrs = {
        (kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        GluonASTSource(kernel, signature, attrs=attrs, constexprs=constexprs),
        target,
        {"num_warps": num_warps},
    )


def compile_int8_gemv(
    target: GPUTarget,
    *,
    schedule: Int8GemvSchedule,
    in_features: int,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the shared Gluon ConvRot INT8 MoE GEMV kernel offline."""
    out_ty = "*i32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    signature: dict[str, str] = {
        **_COMMON_GEMV_SIG,
        **({} if batched else {"topk_ids_ptr": "*i64"}),
        **({"expert_to_slot_ptr": "*i64"} if (not batched and has_slot_map) else {}),
        **({"tile_slots_ptr": "*i32", "tile_pair_ids_ptr": "*i32"} if batched else {}),
        "output_ptr": out_ty,
        "out_features": "i32",
        "k_vec": "i32",
        "w_slot_stride_vec": "i64",
        "w_scale_slot_stride": "i64",
        "num_experts": "i32",
        "num_slots": "i32",
        "num_pairs": "i32",
        "top_k": "i32",
        "grid_tiles": "i32",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({"topk_ids_ptr": None} if batched else {}),
        **({} if (not batched and has_slot_map) else {"expert_to_slot_ptr": None}),
        **({} if batched else {"tile_slots_ptr": None, "tile_pair_ids_ptr": None}),
        "block_m": schedule.block_m,
        "warps_n": schedule.warps_n,
        "vec_u32": resolve_int8_vec_u32(in_features),
        "batched": batched,
        "has_slot_map": False if batched else has_slot_map,
        "per_expert_input": per_expert_input,
        "is_splitk": is_splitk,
        "is_amd_hip": target.backend == "hip",
    }
    return _compile_gluon(
        int8_moe_gemv_kernel, signature, constexprs, target, schedule.warps_n, compile_fn
    )


def compile_int8_down_fused(
    target: GPUTarget,
    *,
    schedule: Int8GemvSchedule,
    in_features: int,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    accumulate: bool,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile shared fused sparse-decode Gluon ConvRot INT8 ``down_proj`` + reduce offline."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    signature: dict[str, str] = {
        **_COMMON_GEMV_SIG,
        "topk_ids_ptr": "*i64",
        "topk_weights_ptr": out_ty,
        **({"expert_to_slot_ptr": "*i64"} if has_slot_map else {}),
        "output_ptr": out_ty,
        "out_features": "i32",
        "out_row_stride": "i64",
        "k_vec": "i32",
        "w_slot_stride_vec": "i64",
        "w_scale_slot_stride": "i64",
        "num_experts": "i32",
        "num_slots": "i32",
        "top_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({} if has_slot_map else {"expert_to_slot_ptr": None}),
        "warps_n": schedule.warps_n,
        "rows_per_warp": schedule.rows_per_warp,
        "vec_u32": resolve_int8_vec_u32(in_features),
        "has_slot_map": has_slot_map,
        "accumulate": accumulate,
        "is_amd_hip": target.backend == "hip",
    }
    return _compile_gluon(
        int8_moe_down_fused_kernel, signature, constexprs, target, schedule.warps_n, compile_fn
    )


__all__ = [
    "_gluon_resolve_slot",
    "_gluon_unpack_2d_tile_pid",
    "compile_int8_down_fused",
    "compile_int8_gemv",
    "int8_moe_down_fused_kernel",
    "int8_moe_gemv_kernel",
    "launch_int8_down_fused",
    "launch_int8_gemv",
    "resolve_int8_vec_u32",
]
