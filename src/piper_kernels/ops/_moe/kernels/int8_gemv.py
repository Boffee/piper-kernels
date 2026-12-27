"""Pure Gluon zero-SMEM warp32/wave32 ConvRot INT8 MoE GEMV kernels."""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import arrive_last_cta, gdc_launch_dependents, gdc_wait
from piper_kernels._triton.warp32 import dot4_i8_s32

from ._tile_helpers import (
    _gluon_reduce_splitk_rows,
    _gluon_resolve_slot,
    _gluon_unpack_2d_tile_pid,
    _load_tile_lane_i32,
    _weighted_mul_f32,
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
    accelerator_backend: gl.constexpr,
):
    """Accumulate ``vec_u32`` packed 4xINT8 words/lane into a 1-reg/lane INT32 accumulator."""
    if vec_u32 == 1:
        return dot4_i8_s32(
            gl.convert_layout(w_u32, out_layout),
            gl.convert_layout(x_u32, out_layout),
            acc,
            accelerator_backend,
        )
    elif vec_u32 == 2:
        w0, w1 = gl.split(gl.reshape(w_u32, (warps_n, 32, 2)))
        x0, x1 = gl.split(gl.reshape(x_u32, (warps_n, 32, 2)))
        acc = dot4_i8_s32(
            gl.convert_layout(w0, out_layout),
            gl.convert_layout(x0, out_layout),
            acc,
            accelerator_backend,
        )
        return dot4_i8_s32(
            gl.convert_layout(w1, out_layout),
            gl.convert_layout(x1, out_layout),
            acc,
            accelerator_backend,
        )
    else:
        w_e, w_o = gl.split(gl.reshape(w_u32, (warps_n, 32, 2, 2)))
        x_e, x_o = gl.split(gl.reshape(x_u32, (warps_n, 32, 2, 2)))
        w0, w2 = gl.split(w_e)
        w1, w3 = gl.split(w_o)
        x0, x2 = gl.split(x_e)
        x1, x3 = gl.split(x_o)
        acc = dot4_i8_s32(
            gl.convert_layout(w0, out_layout),
            gl.convert_layout(x0, out_layout),
            acc,
            accelerator_backend,
        )
        acc = dot4_i8_s32(
            gl.convert_layout(w1, out_layout),
            gl.convert_layout(x1, out_layout),
            acc,
            accelerator_backend,
        )
        acc = dot4_i8_s32(
            gl.convert_layout(w2, out_layout),
            gl.convert_layout(x2, out_layout),
            acc,
            accelerator_backend,
        )
        return dot4_i8_s32(
            gl.convert_layout(w3, out_layout),
            gl.convert_layout(x3, out_layout),
            acc,
            accelerator_backend,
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
def _accum_lane(
    w0, xq_u32_ptr, m_i, v_i, acc, z_w, kb, k64,
    acc_layout: gl.constexpr, warps_n: gl.constexpr, vec_u32: gl.constexpr,
    masked: gl.constexpr, accelerator_backend: gl.constexpr,
):  # fmt: skip
    """Load one active input vector and accumulate against already-loaded weight slice ``w0``."""
    if v_i:
        x_i = _load_u32_vec(
            xq_u32_ptr + m_i.to(gl.int64) * k64 + z_w + kb, kb, z_w, k64, masked, False
        )
        return _dot4_vec_multi(w0, x_i, acc, acc_layout, warps_n, vec_u32, accelerator_backend)
    return acc


@gluon.jit
def _gemv_k_step(
    xq_u32_ptr, wq_u32_ptr, w_row_base, z_w, kb, k64,
    m0, m1, m2, m3, m4, m5, m6, m7,
    v1, v2, v3, v4, v5, v6, v7,
    a0, a1, a2, a3, a4, a5, a6, a7,
    acc_layout: gl.constexpr, warps_n: gl.constexpr, vec_u32: gl.constexpr,
    block_m: gl.constexpr, masked: gl.constexpr,
    accelerator_backend: gl.constexpr, batch_x_loads: gl.constexpr,
):  # fmt: skip
    """Accumulate one warp32/wave32 K-slice of active inputs and weights."""
    if batch_x_loads and block_m == 4:
        # Batch x0..x3 + w0 loads to overlap global_load_b128 latency before v_dot4.
        x0 = _load_u32_vec(
            xq_u32_ptr + m0.to(gl.int64) * k64 + z_w + kb, kb, z_w, k64, masked, False
        )
        x1, x2, x3 = x0, x0, x0
        if v1:
            x1 = _load_u32_vec(
                xq_u32_ptr + m1.to(gl.int64) * k64 + z_w + kb, kb, z_w, k64, masked, False
            )
            if v2:
                x2 = _load_u32_vec(
                    xq_u32_ptr + m2.to(gl.int64) * k64 + z_w + kb, kb, z_w, k64, masked, False
                )
                if v3:
                    x3 = _load_u32_vec(
                        xq_u32_ptr + m3.to(gl.int64) * k64 + z_w + kb,
                        kb,
                        z_w,
                        k64,
                        masked,
                        False,
                    )
        w0 = _load_u32_vec(wq_u32_ptr + w_row_base + kb, kb, z_w, k64, masked, True)
        a0 = _dot4_vec_multi(w0, x0, a0, acc_layout, warps_n, vec_u32, accelerator_backend)
        if v1:
            a1 = _dot4_vec_multi(w0, x1, a1, acc_layout, warps_n, vec_u32, accelerator_backend)
            if v2:
                a2 = _dot4_vec_multi(w0, x2, a2, acc_layout, warps_n, vec_u32, accelerator_backend)
                if v3:
                    a3 = _dot4_vec_multi(
                        w0, x3, a3, acc_layout, warps_n, vec_u32, accelerator_backend
                    )
        return a0, a1, a2, a3, a4, a5, a6, a7

    # Load weights once and stream active inputs one at a time to stay spill-free up to block_m=8.
    w0 = _load_u32_vec(wq_u32_ptr + w_row_base + kb, kb, z_w, k64, masked, True)
    return _gemv_accum_w_lanes(
        w0, xq_u32_ptr, z_w, kb, k64,
        m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
        a0, a1, a2, a3, a4, a5, a6, a7,
        acc_layout, warps_n, vec_u32, block_m, masked, accelerator_backend,
    )  # fmt: skip


@gluon.jit
def _gemv_accum_w_lanes(
    w0, xq_u32_ptr, z_w, kb, k64,
    m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
    a0, a1, a2, a3, a4, a5, a6, a7,
    acc_layout: gl.constexpr, warps_n: gl.constexpr, vec_u32: gl.constexpr,
    block_m: gl.constexpr, masked: gl.constexpr, accelerator_backend: gl.constexpr,
):  # fmt: skip
    """Stream active inputs one at a time against already-loaded ``w0`` to stay spill-free."""
    a0 = _accum_lane(
        w0, xq_u32_ptr, m0, True, a0, z_w, kb, k64,
        acc_layout, warps_n, vec_u32, masked, accelerator_backend,
    )  # fmt: skip
    if block_m >= 4:  # noqa: SIM102 - constexpr outer guard
        if v1:
            a1 = _accum_lane(
                w0, xq_u32_ptr, m1, True, a1, z_w, kb, k64,
                acc_layout, warps_n, vec_u32, masked, accelerator_backend,
            )  # fmt: skip
            a2 = _accum_lane(
                w0, xq_u32_ptr, m2, v2, a2, z_w, kb, k64,
                acc_layout, warps_n, vec_u32, masked, accelerator_backend,
            )  # fmt: skip
            a3 = _accum_lane(
                w0, xq_u32_ptr, m3, v3, a3, z_w, kb, k64,
                acc_layout, warps_n, vec_u32, masked, accelerator_backend,
            )  # fmt: skip
            if block_m >= 8:  # noqa: SIM102 - constexpr outer guard
                if v4:
                    a4 = _accum_lane(
                        w0, xq_u32_ptr, m4, True, a4, z_w, kb, k64,
                        acc_layout, warps_n, vec_u32, masked, accelerator_backend,
                    )  # fmt: skip
                    a5 = _accum_lane(
                        w0, xq_u32_ptr, m5, v5, a5, z_w, kb, k64,
                        acc_layout, warps_n, vec_u32, masked, accelerator_backend,
                    )  # fmt: skip
                    a6 = _accum_lane(
                        w0, xq_u32_ptr, m6, v6, a6, z_w, kb, k64,
                        acc_layout, warps_n, vec_u32, masked, accelerator_backend,
                    )  # fmt: skip
                    a7 = _accum_lane(
                        w0, xq_u32_ptr, m7, v7, a7, z_w, kb, k64,
                        acc_layout, warps_n, vec_u32, masked, accelerator_backend,
                    )  # fmt: skip
    return a0, a1, a2, a3, a4, a5, a6, a7


@gluon.jit
def _down_fused_accum_w(
    w0, w1, xq_u32_ptr, x_row_base, z_w, kb, k64, a0, a1,
    acc_layout: gl.constexpr, warps_n: gl.constexpr, rows_per_warp: gl.constexpr,
    vec_u32: gl.constexpr, masked: gl.constexpr, accelerator_backend: gl.constexpr,
):  # fmt: skip
    """Load one K-slice of input and accumulate INT8 dot products against ``(w0, w1)``."""
    xv = _load_u32_vec(xq_u32_ptr + x_row_base + z_w + kb, kb, z_w, k64, masked, False)
    a0 = _dot4_vec_multi(w0, xv, a0, acc_layout, warps_n, vec_u32, accelerator_backend)
    if rows_per_warp == 2:
        a1 = _dot4_vec_multi(w1, xv, a1, acc_layout, warps_n, vec_u32, accelerator_backend)
    return a0, a1


@gluon.jit
def _load_down_scales(w_scale_ptr, slot_scale_base, n0_acc, n1_acc, rows_per_warp: gl.constexpr):
    """Load 1-2 per-row weight scales for ``moe_int8_down_fused_kernel``."""
    ws0 = gl.load(w_scale_ptr + slot_scale_base + n0_acc).to(gl.float32)
    ws1 = (
        gl.load(w_scale_ptr + slot_scale_base + n1_acc).to(gl.float32)
        if rows_per_warp == 2
        else ws0
    )
    return ws0, ws1


@gluon.jit
def _down_fused_k_step(
    xq_u32_ptr, wq_u32_ptr, x_row_base, w0_base, w1_base, z_w, kb, k64, a0, a1,
    acc_layout: gl.constexpr, warps_n: gl.constexpr, rows_per_warp: gl.constexpr,
    vec_u32: gl.constexpr, masked: gl.constexpr, accelerator_backend: gl.constexpr,
):  # fmt: skip
    """Load one K-slice of input and 1-2 down_proj rows and accumulate INT8 dot products."""
    w0 = _load_u32_vec(wq_u32_ptr + w0_base + kb, kb, z_w, k64, masked, True)
    w1 = (
        _load_u32_vec(wq_u32_ptr + w1_base + kb, kb, z_w, k64, masked, True)
        if rows_per_warp == 2
        else w0
    )
    return _down_fused_accum_w(
        w0, w1, xq_u32_ptr, x_row_base, z_w, kb, k64, a0, a1,
        acc_layout, warps_n, rows_per_warp, vec_u32, masked, accelerator_backend,
    )  # fmt: skip


@gluon.jit
def _store_lane(
    acc, v_i, x_scale_ptr, w_scale_vec, output_ptr, m_i, pair_i, pid_k,
    n_idx_acc, n_valid_acc, num_pairs, out64,
    write_raw_int32: gl.constexpr, is_splitk: gl.constexpr, use_cg: gl.constexpr = False,
):  # fmt: skip
    """Reduce one active lane's INT32 accumulator across K and store output or Split-K partial."""
    if v_i:
        s = gl.sum(acc, axis=1)
        pair64 = pair_i.to(gl.int64)
        if write_raw_int32:
            base = (pid_k.to(gl.int64) * num_pairs.to(gl.int64) + pair64) if is_splitk else pair64
            gl.store(
                output_ptr + base * out64 + n_idx_acc,
                s,
                mask=n_valid_acc,
                cache_modifier=".cg" if use_cg else None,
            )
        else:
            xs = gl.load(x_scale_ptr + m_i.to(gl.int64)).to(gl.float32)
            val = ((s.to(gl.float32) * xs) * w_scale_vec).to(output_ptr.dtype.element_ty)
            gl.store(output_ptr + pair64 * out64 + n_idx_acc, val, mask=n_valid_acc)


@gluon.jit
def _store_all_lanes(
    a0, a1, a2, a3, a4, a5, a6, a7,
    v1, v2, v3, v4, v5, v6, v7,
    m0, m1, m2, m3, m4, m5, m6, m7,
    p0, p1, p2, p3, p4, p5, p6, p7,
    x_scale_ptr, ws, store_ptr, pid_k, n_idx_acc, n_valid_acc, num_pairs, out64,
    block_m: gl.constexpr, write_raw_int32: gl.constexpr,
    is_splitk: gl.constexpr, fuse_splitk: gl.constexpr,
):  # fmt: skip
    """Store all active lanes' reduced INT32/scaled outputs for ``moe_int8_gemv_kernel``."""
    _store_lane(
        a0, True, x_scale_ptr, ws, store_ptr, m0, p0, pid_k, n_idx_acc, n_valid_acc,
        num_pairs, out64, write_raw_int32, is_splitk, fuse_splitk,
    )  # fmt: skip
    if block_m >= 4:  # noqa: SIM102 - constexpr outer guard
        if v1:
            _store_lane(
                a1, True, x_scale_ptr, ws, store_ptr, m1, p1, pid_k, n_idx_acc, n_valid_acc,
                num_pairs, out64, write_raw_int32, is_splitk, fuse_splitk,
            )  # fmt: skip
            _store_lane(
                a2, v2, x_scale_ptr, ws, store_ptr, m2, p2, pid_k, n_idx_acc, n_valid_acc,
                num_pairs, out64, write_raw_int32, is_splitk, fuse_splitk,
            )  # fmt: skip
            _store_lane(
                a3, v3, x_scale_ptr, ws, store_ptr, m3, p3, pid_k, n_idx_acc, n_valid_acc,
                num_pairs, out64, write_raw_int32, is_splitk, fuse_splitk,
            )  # fmt: skip
            if block_m >= 8:  # noqa: SIM102 - constexpr outer guard
                if v4:
                    _store_lane(
                        a4, True, x_scale_ptr, ws, store_ptr, m4, p4, pid_k, n_idx_acc,
                        n_valid_acc, num_pairs, out64, write_raw_int32, is_splitk, fuse_splitk,
                    )  # fmt: skip
                    _store_lane(
                        a5, v5, x_scale_ptr, ws, store_ptr, m5, p5, pid_k, n_idx_acc,
                        n_valid_acc, num_pairs, out64, write_raw_int32, is_splitk, fuse_splitk,
                    )  # fmt: skip
                    _store_lane(
                        a6, v6, x_scale_ptr, ws, store_ptr, m6, p6, pid_k, n_idx_acc,
                        n_valid_acc, num_pairs, out64, write_raw_int32, is_splitk, fuse_splitk,
                    )  # fmt: skip
                    _store_lane(
                        a7, v7, x_scale_ptr, ws, store_ptr, m7, p7, pid_k, n_idx_acc,
                        n_valid_acc, num_pairs, out64, write_raw_int32, is_splitk, fuse_splitk,
                    )  # fmt: skip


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
def moe_int8_gemv_kernel(
    xq_u32_ptr, x_scale_ptr, wq_i8_ptr, w_scale_ptr,
    topk_ids_ptr, expert_to_slot_ptr, tile_slots_ptr, tile_pair_ids_ptr,
    output_ptr, partial_ptr, done_cnt_ptr,
    out_features, k_vec, w_slot_stride_vec, w_scale_slot_stride,
    num_experts, num_slots, num_pairs, top_k, grid_tiles, split_k,
    block_m: gl.constexpr, warps_n: gl.constexpr, vec_u32: gl.constexpr,
    batched: gl.constexpr, has_slot_map: gl.constexpr, per_expert_input: gl.constexpr,
    is_splitk: gl.constexpr, accelerator_backend: gl.constexpr,
    batch_x_loads: gl.constexpr = False,
    pdl_wait: gl.constexpr = False, pdl_launch_dependents: gl.constexpr = False,
):  # fmt: skip
    """Zero-SMEM multi-warp-N warp32/wave32 ConvRot INT8 MoE GEMV (NVIDIA SM80+ & AMD RDNA4)."""
    gl.static_assert((block_m == 1) | (block_m == 4) | (block_m == 8))
    gl.static_assert((vec_u32 == 1) | (vec_u32 == 2) | (vec_u32 == 4))
    gl.static_assert((accelerator_backend == "cuda") | (accelerator_backend == "hip"))

    wait_before_bucket: gl.constexpr = pdl_wait and batched and (not per_expert_input)
    wait_before_x: gl.constexpr = pdl_wait and (not wait_before_bucket)

    n_tiles = tl.cdiv(out_features, warps_n)
    pid_n, pid_tile = _gluon_unpack_2d_tile_pid(n_tiles)
    if pid_tile >= grid_tiles:
        return
    pid_k = gl.program_id(2) if is_splitk else gl.full((), 0, gl.int32)
    zero_i32 = gl.full((), 0, gl.int32)

    if batched:
        gdc_wait(wait_before_bucket)
        slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
        if slot < 0:
            return
        pair_base = pid_tile.to(gl.int64) * block_m
        p0 = gl.load(tile_pair_ids_ptr + pair_base)
        if p0 < 0:
            return
        m0 = p0 if per_expert_input else (p0 // top_k)
        p1, v1, m1 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 1, m0, top_k, per_expert_input, block_m >= 4
        )
        p2, v2, m2 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 2, m0, top_k, per_expert_input, block_m >= 4
        )
        p3, v3, m3 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 3, m0, top_k, per_expert_input, block_m >= 4
        )
        p4, v4, m4 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 4, m0, top_k, per_expert_input, block_m >= 8
        )
        p5, v5, m5 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 5, m0, top_k, per_expert_input, block_m >= 8
        )
        p6, v6, m6 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 6, m0, top_k, per_expert_input, block_m >= 8
        )
        p7, v7, m7 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 7, m0, top_k, per_expert_input, block_m >= 8
        )
    else:
        slot = _gluon_resolve_slot(
            topk_ids_ptr, expert_to_slot_ptr, pid_tile, num_experts, num_slots, has_slot_map
        )
        if slot < 0:
            return
        p0 = pid_tile
        p1, p2, p3, p4, p5, p6, p7 = (
            zero_i32, zero_i32, zero_i32, zero_i32, zero_i32, zero_i32, zero_i32,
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
    if wait_before_x:
        if it_start < full_end:
            kb0 = (it_start.to(gl.int64) * step_u32 + k_offs)[None, :]
            w_pre = _load_u32_vec(wq_u32_ptr + w_row_base + kb0, kb0, z_w, k64, False, True)
            gdc_wait(True)
            a0, a1, a2, a3, a4, a5, a6, a7 = _gemv_accum_w_lanes(
                w_pre, xq_u32_ptr, z_w, kb0, k64,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                a0, a1, a2, a3, a4, a5, a6, a7,
                acc_layout, warps_n, vec_u32, block_m, False, accelerator_backend,
            )  # fmt: skip
            loop_start = it_start + 1
        else:
            gdc_wait(True)
            loop_start = it_start
    else:
        loop_start = it_start
    for it in tl.range(loop_start, full_end, loop_unroll_factor=1):
        kb = (it.to(gl.int64) * step_u32 + k_offs)[None, :]
        a0, a1, a2, a3, a4, a5, a6, a7 = _gemv_k_step(
            xq_u32_ptr, wq_u32_ptr, w_row_base, z_w, kb, k64,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            a0, a1, a2, a3, a4, a5, a6, a7,
            acc_layout, warps_n, vec_u32, block_m, False, accelerator_backend, batch_x_loads,
        )  # fmt: skip
    if (it_start <= n_full) & (it_end > n_full):
        kb = (n_full.to(gl.int64) * step_u32 + k_offs)[None, :]
        a0, a1, a2, a3, a4, a5, a6, a7 = _gemv_k_step(
            xq_u32_ptr, wq_u32_ptr, w_row_base, z_w, kb, k64,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            a0, a1, a2, a3, a4, a5, a6, a7,
            acc_layout, warps_n, vec_u32, block_m, True, accelerator_backend, batch_x_loads,
        )  # fmt: skip

    fuse_splitk: gl.constexpr = (not per_expert_input) and is_splitk
    write_raw_int32: gl.constexpr = per_expert_input or fuse_splitk
    if batched and not per_expert_input:
        # Reload pair IDs after K-loop so p0..p7 do not occupy live registers across K.
        pair_base = pid_tile.to(gl.int64) * block_m
        p0 = gl.load(tile_pair_ids_ptr + pair_base)
        if block_m >= 4:
            p1 = gl.load(tile_pair_ids_ptr + pair_base + 1)
            p2 = gl.load(tile_pair_ids_ptr + pair_base + 2)
            p3 = gl.load(tile_pair_ids_ptr + pair_base + 3)
            if block_m >= 8:
                p4 = gl.load(tile_pair_ids_ptr + pair_base + 4)
                p5 = gl.load(tile_pair_ids_ptr + pair_base + 5)
                p6 = gl.load(tile_pair_ids_ptr + pair_base + 6)
                p7 = gl.load(tile_pair_ids_ptr + pair_base + 7)
    store_ptr = partial_ptr if fuse_splitk else output_ptr
    ws = (
        gl.full((warps_n,), 1.0, gl.float32, layout=acc_row_layout)
        if write_raw_int32
        else gl.load(w_scale_ptr + slot * w_scale_slot_stride + n_idx_acc).to(gl.float32)
    )
    if not fuse_splitk:
        gdc_launch_dependents(pdl_launch_dependents)
    _store_all_lanes(
        a0, a1, a2, a3, a4, a5, a6, a7,
        v1, v2, v3, v4, v5, v6, v7,
        m0, m1, m2, m3, m4, m5, m6, m7,
        p0, p1, p2, p3, p4, p5, p6, p7,
        x_scale_ptr, ws, store_ptr, pid_k, n_idx_acc, n_valid_acc, num_pairs, out64,
        block_m, write_raw_int32, is_splitk, fuse_splitk,
    )  # fmt: skip
    if fuse_splitk:
        tile_id = pid_tile.to(gl.int64) * n_tiles + pid_n
        if arrive_last_cta(
            done_cnt_ptr + tile_id, split_k, accelerator_backend, reset_on_last=True
        ):
            ws_last = gl.load(w_scale_ptr + slot * w_scale_slot_stride + n_idx_acc).to(gl.float32)
            gdc_launch_dependents(pdl_launch_dependents)
            split_stride = num_pairs.to(gl.int64) * out64
            zero_acc = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout)
            _gluon_reduce_splitk_rows(
                partial_ptr, x_scale_ptr, ws_last, output_ptr, n_idx_acc, n_valid_acc, zero_acc,
                out64, split_stride, split_k,
                (p0, p1, p2, p3), (m0, m1, m2, m3), (True, v1, v2, v3),
                4 if block_m >= 4 else 1,
            )  # fmt: skip
            if block_m >= 8:  # noqa: SIM102 - constexpr outer guard
                if v4:
                    _gluon_reduce_splitk_rows(
                        partial_ptr, x_scale_ptr, ws_last, output_ptr, n_idx_acc, n_valid_acc,
                        zero_acc, out64, split_stride, split_k,
                        (p4, p5, p6, p7), (m4, m5, m6, m7), (True, v5, v6, v7), 4,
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
def moe_int8_down_fused_kernel(
    xq_u32_ptr, x_scale_ptr, wq_i8_ptr, w_scale_ptr,
    topk_ids_ptr, topk_weights_ptr, expert_to_slot_ptr, output_ptr,
    out_features, out_row_stride, k_vec, w_slot_stride_vec, w_scale_slot_stride,
    num_experts, num_slots, top_k,
    warps_n: gl.constexpr, rows_per_warp: gl.constexpr, vec_u32: gl.constexpr,
    has_slot_map: gl.constexpr, accumulate: gl.constexpr, accelerator_backend: gl.constexpr,
    pdl_wait: gl.constexpr = False,
):  # fmt: skip
    """Fused M=1 zero-SMEM Gluon ConvRot INT8 ``down_proj`` + weighted reduce."""
    gl.static_assert((rows_per_warp == 1) | (rows_per_warp == 2))
    gl.static_assert((vec_u32 == 1) | (vec_u32 == 2) | (vec_u32 == 4))
    gl.static_assert((accelerator_backend == "cuda") | (accelerator_backend == "hip"))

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

    if pdl_wait:
        has_pre = (top_k > 0) & (n_full > 0)
        slot0 = (
            _gluon_resolve_slot(
                topk_ids_ptr, expert_to_slot_ptr, pair_base, num_experts, num_slots, has_slot_map
            )
            if has_pre
            else gl.full((), -1, gl.int64)
        )
        pre_ok = has_pre & (slot0 >= 0)
        s0_safe = gl.where(pre_ok, slot0, 0)
        w0_pre_base = (s0_safe * w_slot_stride_u32 + n0_64 * k64)[:, None]
        w1_pre_base = (s0_safe * w_slot_stride_u32 + n1_64 * k64)[:, None]
        kb0 = k_offs[None, :]
        w0_pre = _load_u32_vec(wq_u32_ptr + w0_pre_base + kb0, kb0, z_w, k64, False, True)
        w1_pre = (
            _load_u32_vec(wq_u32_ptr + w1_pre_base + kb0, kb0, z_w, k64, False, True)
            if rows_per_warp == 2
            else w0_pre
        )
        ws0_pre, ws1_pre = _load_down_scales(
            w_scale_ptr, s0_safe * w_scale_slot_stride, n0_acc, n1_acc, rows_per_warp
        )
        gdc_wait(True)
    else:
        pre_ok = False
        w0_pre, w1_pre, ws0_pre, ws1_pre = 0, 0, 0, 0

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
            use_pre = (k == 0) & pre_ok if pdl_wait else False
            if pdl_wait and use_pre:
                ws0, ws1 = ws0_pre, ws1_pre
            else:
                ws0, ws1 = _load_down_scales(
                    w_scale_ptr, slot_scale_base, n0_acc, n1_acc, rows_per_warp
                )
            slot_w_base = slot * w_slot_stride_u32
            w0_base = (slot_w_base + n0_64 * k64)[:, None]
            w1_base = (slot_w_base + n1_64 * k64)[:, None]
            x_row_base = pair_idx * k64

            a0 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout)
            a1 = gl.zeros((warps_n, 32), dtype=gl.int32, layout=acc_layout)
            if pdl_wait and use_pre:
                a0, a1 = _down_fused_accum_w(
                    w0_pre, w1_pre, xq_u32_ptr, x_row_base, z_w, k_offs[None, :], k64, a0, a1,
                    acc_layout, warps_n, rows_per_warp, vec_u32, False, accelerator_backend,
                )  # fmt: skip
                it_first = 1
            else:
                it_first = 0
            for it in tl.range(it_first, n_full, loop_unroll_factor=1):
                kb = (it.to(gl.int64) * step_u32 + k_offs)[None, :]
                a0, a1 = _down_fused_k_step(
                    xq_u32_ptr, wq_u32_ptr, x_row_base, w0_base, w1_base, z_w,
                    kb, k64, a0, a1, acc_layout, warps_n, rows_per_warp, vec_u32, False,
                    accelerator_backend,
                )  # fmt: skip
            if n_full * 32 < k_vec:
                kb = (n_full.to(gl.int64) * step_u32 + k_offs)[None, :]
                a0, a1 = _down_fused_k_step(
                    xq_u32_ptr, wq_u32_ptr, x_row_base, w0_base, w1_base, z_w,
                    kb, k64, a0, a1, acc_layout, warps_n, rows_per_warp, vec_u32, True,
                    accelerator_backend,
                )  # fmt: skip
            t0 = t0 + _weighted_mul_f32(
                (gl.sum(a0, axis=1).to(gl.float32) * in_scale) * ws0, router_w, accelerator_backend
            )
            if rows_per_warp == 2:
                t1 = t1 + _weighted_mul_f32(
                    (gl.sum(a1, axis=1).to(gl.float32) * in_scale) * ws1,
                    router_w,
                    accelerator_backend,
                )

    out_row_ptr = output_ptr + row_idx * out_row_stride.to(gl.int64)
    _store_down_fused_row(out_row_ptr, n0_acc, n0_valid, t0, had_hit, accumulate)
    if rows_per_warp == 2:
        _store_down_fused_row(out_row_ptr, n1_acc, n1_valid, t1, had_hit, accumulate)
