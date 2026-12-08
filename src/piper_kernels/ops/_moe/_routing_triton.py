"""Shared MoE Triton routing, reduction, and activation kernels."""

# Triton's JIT launcher, constexpr arguments, and wide kernel signatures are not
# fully represented by Python typing rules.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from piper_kernels._input_activations.triton import gelu_tanh, swiglu
from piper_kernels._triton.primitives import gdc_launch_dependents, gdc_wait
from piper_kernels.weights._convrot.triton import rotate_hadamard_groups

_CUDA_MAX_GRID_X = 0x7FFF_FFFF
_HIP_MAX_WORKITEMS_X = 0xFFFF_FFFF
# Conservative wave64 bound covers both wave32 (RDNA) and wave64 (CDNA) HIP targets.
_HIP_MAX_WARP_SIZE = 64


def moe_2d_tile_grid(
    n_tiles: int,
    item_count: int,
    *,
    num_warps: int,
    is_amd_hip: bool,
    split_k: int = 1,
) -> tuple[int, int, int]:
    """Pack ``(n_tiles, item_count)`` across ``(grid_x, grid_y, split_k)`` safely."""
    if n_tiles <= 0 or item_count <= 0:
        return (0, 0, split_k)
    max_grid_x = (
        _HIP_MAX_WORKITEMS_X // (num_warps * _HIP_MAX_WARP_SIZE) if is_amd_hip else _CUDA_MAX_GRID_X
    )
    if n_tiles * item_count <= max_grid_x:
        return (n_tiles * item_count, 1, split_k)
    items_per_x = max(1, max_grid_x // n_tiles)
    return (n_tiles * items_per_x, triton.cdiv(item_count, items_per_x), split_k)


@triton.jit
def _unpack_2d_tile_pid(n_tiles):
    """Unpack ``(pid_n, item_idx)`` from ``(n_tiles * items_per_x, grid_y[, split_k])``."""
    pid_0 = tl.program_id(0)
    pid_n = pid_0 % n_tiles
    item_idx = pid_0 // n_tiles
    if tl.num_programs(1) > 1:
        items_per_x = tl.num_programs(0) // n_tiles
        item_idx = tl.program_id(1) * items_per_x + item_idx
    return pid_n, item_idx


@triton.jit
def _resolve_slot(
    topk_ids_ptr,
    expert_to_slot_ptr,
    k_idx,
    num_experts,
    num_slots,
    has_slot_map: tl.constexpr,
):
    """Resolve logical expert ID for ``k_idx`` to a slot index, or ``-1`` on miss."""
    expert_id = tl.load(topk_ids_ptr + k_idx).to(tl.int64)
    if has_slot_map:
        in_range = (expert_id >= 0) & (expert_id < num_experts)
        safe_expert = tl.where(in_range, expert_id, 0)
        slot = tl.load(expert_to_slot_ptr + safe_expert).to(tl.int64)
        slot = tl.where(in_range, slot, -1)
    else:
        slot = expert_id
    return tl.where((slot >= 0) & (slot < num_slots), slot, -1)


@triton.jit
def _segmented_count_combine(slot_a, cnt_a, slot_b, cnt_b):
    """Segmented inclusive-scan combiner for counting positions within each sorted slot run."""
    same = slot_a == slot_b
    return slot_b, tl.where(same, cnt_a + cnt_b, cnt_b)


@triton.jit
def moe_bucket_tokens_kernel(
    topk_ids_ptr,
    expert_to_slot_ptr,
    tile_slots_ptr,
    tile_pair_ids_ptr,
    num_experts,
    num_slots,
    num_pairs,
    max_tiles,
    block_p: tl.constexpr,
    block_m: tl.constexpr,
    has_slot_map: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Group ``[0, num_pairs)`` hit assignments into fixed-width ``block_m`` slot tiles."""
    p_offs = tl.arange(0, block_p)
    valid = p_offs < num_pairs
    safe_p = tl.where(valid, p_offs, 0)
    slot = _resolve_slot(
        topk_ids_ptr,
        expert_to_slot_ptr,
        safe_p,
        num_experts,
        num_slots,
        has_slot_map,
    )
    sort_slot = tl.where(valid & (slot >= 0), slot, num_slots)

    keys = (sort_slot << 32) | p_offs.to(tl.int64)
    sorted_keys = tl.sort(keys)
    # Triton's sort stub returns a tensor-or-tuple union.
    sorted_slot = (sorted_keys >> 32).to(tl.int32)  # pyright: ignore[reportOperatorIssue]
    sorted_pair = (sorted_keys & 0xFFFFFFFF).to(tl.int32)  # pyright: ignore[reportOperatorIssue]
    is_hit = sorted_slot < num_slots

    _, run_pos_1based = tl.associative_scan(
        (sorted_slot, tl.where(is_hit, 1, 0).to(tl.int32)),
        axis=0,
        combine_fn=_segmented_count_combine,
    )
    pos_in_run = run_pos_1based - 1
    lane_in_tile = pos_in_run % block_m
    is_tile_start = is_hit & (lane_in_tile == 0)
    tile_id = tl.cumsum(is_tile_start.to(tl.int32), axis=0) - 1
    num_active_tiles = tl.sum(is_tile_start.to(tl.int32))

    # Reverse segmented scan over active tile IDs yields each tile's fill count at its start lane,
    # allowing every unused lane to be initialized to -1 with strictly disjoint writes (no barrier).
    scan_tile = tl.where(is_hit, tile_id, -1)
    _, tile_fill = tl.associative_scan(
        (scan_tile, tl.where(is_hit, 1, 0).to(tl.int32)),
        axis=0,
        combine_fn=_segmented_count_combine,
        reverse=True,
    )

    neg_one = tl.full((block_p,), -1, tl.int32)
    inactive_tile = (p_offs >= num_active_tiles) & (p_offs < max_tiles)
    # Active tiles fill [0, num_active_tiles); inactive tail fills [num_active_tiles, max_tiles).
    tl.store(tile_slots_ptr + tile_id.to(tl.int64), sorted_slot, mask=is_tile_start)
    tl.store(tile_slots_ptr + p_offs.to(tl.int64), neg_one, mask=inactive_tile)
    tile_base = tile_id.to(tl.int64) * block_m
    tl.store(
        tile_pair_ids_ptr + tile_base + lane_in_tile.to(tl.int64),
        sorted_pair,
        mask=is_hit,
    )
    for lane in range(1, block_m):
        tl.store(
            tile_pair_ids_ptr + tile_base + lane,
            neg_one,
            mask=is_tile_start & (tile_fill <= lane),
        )
    inactive_base = p_offs.to(tl.int64) * block_m
    for lane in range(block_m):
        tl.store(
            tile_pair_ids_ptr + inactive_base + lane,
            neg_one,
            mask=inactive_tile,
        )
    gdc_launch_dependents(use_pdl)


@triton.jit
def _load_activate_rotate_tile(
    mid_ptr,
    pair_idx,
    k_offs,
    k_valid,
    intermediate_size,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    block_k: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    up_first: tl.constexpr,
    accelerator_backend: tl.constexpr,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
):
    """Load intermediates, apply parameterized ``activation_fn``, and optional ConvRot."""
    inter_i64 = intermediate_size.to(tl.int64)
    k_offs_i64 = k_offs.to(tl.int64)
    if activation_fn == "swiglu":
        base = pair_idx * (inter_i64 * 2) + k_offs_i64
        first = tl.load(mid_ptr + base, mask=k_valid, other=0.0).to(tl.float32)
        second = tl.load(mid_ptr + base + inter_i64, mask=k_valid, other=0.0).to(tl.float32)
        up = first if up_first else second
        gate = second if up_first else first
        vals = swiglu(
            up,
            gate,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            is_clamped=is_clamped,
            has_affine=has_affine,
        )
    elif activation_fn == "gelu_tanh":
        vals = tl.load(
            mid_ptr + pair_idx * inter_i64 + k_offs_i64,
            mask=k_valid,
            other=0.0,
        ).to(tl.float32)
        vals = gelu_tanh(vals, accelerator_backend)
    else:
        vals = tl.load(
            mid_ptr + pair_idx * inter_i64 + k_offs_i64,
            mask=k_valid,
            other=0.0,
        ).to(tl.float32)
    vals = tl.where(k_valid, vals, 0.0)
    if group_size > 0:
        vals = rotate_hadamard_groups(
            vals,
            block_k,
            group_size,
            normalize=True,
            use_warp32=use_warp32,
            accelerator_backend=accelerator_backend,
        )
    return vals


@triton.jit(do_not_specialize=["num_pairs", "gate_bound", "up_bound", "gate_alpha", "up_bias"])
def moe_activate_kernel(
    mid_ptr,
    act_ptr,
    compact_to_pair_ptr,
    intermediate_size,
    num_pairs,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    block_size: tl.constexpr,
    activation_fn: tl.constexpr,
    up_first: tl.constexpr,
    accelerator_backend: tl.constexpr,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
):
    """Apply parameterized SwiGLU or GeLU-tanh for compacted unquantized MoE pairs."""
    n_tiles = tl.cdiv(intermediate_size, block_size)
    tile_idx, k_idx = _unpack_2d_tile_pid(n_tiles)
    if k_idx >= num_pairs:
        return
    if tl.load(compact_to_pair_ptr + k_idx) < 0:
        return

    offs = tile_idx * block_size + tl.arange(0, block_size)
    valid = offs < intermediate_size
    pair_i64 = k_idx.to(tl.int64)
    act = _load_activate_rotate_tile(
        mid_ptr,
        pair_i64,
        offs,
        valid,
        intermediate_size,
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        block_k=block_size,
        group_size=0,
        activation_fn=activation_fn,
        up_first=up_first,
        accelerator_backend=accelerator_backend,
        is_clamped=is_clamped,
        has_affine=has_affine,
    )
    tl.store(
        act_ptr + pair_i64 * intermediate_size + offs.to(tl.int64),
        act.to(act_ptr.dtype.element_ty),
        mask=valid,
    )


@triton.jit
def _reduce_splitk_int8_slot_value(
    partial_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    pair_idx,
    slot,
    offs_n_i64,
    n_valid,
    out_features,
    weight_scale_slot_stride,
    split_stride,
    split_k,
    block_n: tl.constexpr,
    top_k=1,
    scale_by_token: tl.constexpr = False,
):
    base_ptr = partial_ptr + pair_idx * out_features + offs_n_i64
    acc_i32 = tl.zeros((block_n,), dtype=tl.int32)
    ptr = base_ptr
    for _ in range(split_k):
        acc_i32 += tl.load(ptr, mask=n_valid, other=0)
        ptr += split_stride
    in_scale = tl.load(input_scale_ptr + (pair_idx // top_k if scale_by_token else pair_idx))
    w_scale = tl.load(
        weight_scale_ptr + slot * weight_scale_slot_stride + offs_n_i64,
        mask=n_valid,
        other=0.0,
    )
    return acc_i32.to(tl.float32) * in_scale * w_scale


@triton.jit(do_not_specialize=["weight_scale_slot_stride", "split_k"])
def moe_splitk_reduce_kernel(
    partial_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    topk_ids_ptr,
    expert_to_slot_ptr,
    output_ptr,
    out_features,
    weight_scale_slot_stride,
    num_experts,
    num_slots,
    num_pairs,
    top_k,
    split_k,
    block_n: tl.constexpr,
    has_slot_map: tl.constexpr,
):
    """Deterministically reduce Split-K W8A8 gate/up INT32 partials across active slots."""
    n_tiles = tl.cdiv(out_features, block_n)
    pid_n, k_idx = _unpack_2d_tile_pid(n_tiles)
    if k_idx >= num_pairs:
        return
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    offs_n_i64 = offs_n.to(tl.int64)
    n_valid = offs_n < out_features
    slot = _resolve_slot(
        topk_ids_ptr,
        expert_to_slot_ptr,
        k_idx,
        num_experts,
        num_slots,
        has_slot_map,
    )
    if slot < 0:
        return

    split_stride = tl.full((), num_pairs, tl.int64) * out_features
    reduced = _reduce_splitk_int8_slot_value(
        partial_ptr,
        input_scale_ptr,
        weight_scale_ptr,
        k_idx.to(tl.int64),
        slot,
        offs_n_i64,
        n_valid,
        out_features,
        weight_scale_slot_stride,
        split_stride,
        split_k,
        block_n,
        top_k=top_k,
        scale_by_token=True,
    )
    tl.store(
        output_ptr + k_idx.to(tl.int64) * out_features + offs_n_i64,
        reduced.to(output_ptr.dtype.element_ty),
        mask=n_valid,
    )


@triton.jit
def _weighted_reduce_vec_k(
    partial_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    expert_to_slot_ptr,
    pair_base,
    offs_n_i64,
    n_valid,
    out_f_i64,
    w_stride_i64,
    split_stride,
    num_experts,
    num_slots,
    top_k,
    split_k,
    vec_k_block: tl.constexpr,
    block_n: tl.constexpr,
    is_int8: tl.constexpr,
    has_slot_map: tl.constexpr,
    use_compact_map: tl.constexpr,
    is_splitk: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Vectorized 2-D weighted reduce over ``[vec_k_block, block_n]`` with parallel K loads."""
    zero_i64 = tl.full((), 0, tl.int64)
    offs_k = tl.arange(0, vec_k_block)
    k_valid = offs_k < top_k
    pair_ids = pair_base + offs_k.to(tl.int64)
    safe_pair = tl.where(k_valid, pair_ids, zero_i64)
    if use_compact_map:
        compact_idx = tl.load(topk_ids_ptr + safe_pair, mask=k_valid, other=-1).to(tl.int64)
        hits = k_valid & (compact_idx >= 0)
        src_rows = tl.where(hits, compact_idx, zero_i64)
        safe_slots = zero_i64
    else:
        slots = _resolve_slot(
            topk_ids_ptr,
            expert_to_slot_ptr,
            safe_pair,
            num_experts,
            num_slots,
            has_slot_map,
        )
        hits = k_valid & (slots >= 0)
        src_rows = tl.where(hits, pair_ids, zero_i64)
        safe_slots = tl.where(hits, slots, zero_i64)

    had_hit = tl.sum(hits.to(tl.int32), axis=0)
    safe_hit_pair = tl.where(hits, pair_ids, zero_i64)
    router_weights = tl.load(topk_weights_ptr + safe_hit_pair, mask=hits, other=0.0).to(tl.float32)
    mask_2d = hits[:, None] & n_valid[None, :]
    row_offs = src_rows[:, None] * out_f_i64 + offs_n_i64[None, :]

    if is_int8:
        # Prefetch independent activation and cold weight scales before waiting on down_proj.
        in_scales = tl.load(input_scale_ptr + safe_hit_pair, mask=hits, other=0.0).to(tl.float32)
        w_scales = tl.load(
            weight_scale_ptr + safe_slots[:, None] * w_stride_i64 + offs_n_i64[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)
        gdc_wait(use_pdl)
        if is_splitk:
            acc_i32 = tl.zeros((vec_k_block, block_n), dtype=tl.int32)
            for s_idx in range(split_k):
                acc_i32 += tl.load(
                    partial_ptr + tl.full((), s_idx, tl.int64) * split_stride + row_offs,
                    mask=mask_2d,
                    other=0,
                )
        else:
            acc_i32 = tl.load(partial_ptr + row_offs, mask=mask_2d, other=0)
        expert_vals = acc_i32.to(tl.float32) * in_scales[:, None] * w_scales
    else:
        gdc_wait(use_pdl)
        expert_vals = tl.load(partial_ptr + row_offs, mask=mask_2d, other=0.0).to(tl.float32)
    return tl.sum(expert_vals * router_weights[:, None], axis=0), had_hit


@triton.jit
def _weighted_reduce_scalar_k(
    partial_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    expert_to_slot_ptr,
    pair_base,
    offs_n_i64,
    n_valid,
    out_features,
    weight_scale_slot_stride,
    split_stride,
    num_experts,
    num_slots,
    top_k,
    split_k,
    block_n: tl.constexpr,
    has_slot_map: tl.constexpr,
    use_compact_map: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Scalar loop weighted reduce over ``range(top_k)`` for wide ``top_k``."""
    gdc_wait(use_pdl)
    total = tl.zeros((block_n,), dtype=tl.float32)
    had_hit = tl.full((), 0, tl.int32)
    for k_idx in range(top_k):
        pair_idx = pair_base + k_idx
        if use_compact_map:
            compact_idx = tl.load(topk_ids_ptr + pair_idx).to(tl.int64)
            if compact_idx >= 0:
                had_hit = tl.full((), 1, tl.int32)
                expert_val = tl.load(
                    partial_ptr + compact_idx * out_features + offs_n_i64,
                    mask=n_valid,
                    other=0.0,
                )
                router_weight = tl.load(topk_weights_ptr + pair_idx).to(tl.float32)
                total += expert_val * router_weight
        else:
            slot = _resolve_slot(
                topk_ids_ptr,
                expert_to_slot_ptr,
                pair_idx,
                num_experts,
                num_slots,
                has_slot_map,
            )
            if slot >= 0:
                had_hit = tl.full((), 1, tl.int32)
                expert_val = _reduce_splitk_int8_slot_value(
                    partial_ptr,
                    input_scale_ptr,
                    weight_scale_ptr,
                    pair_idx,
                    slot,
                    offs_n_i64,
                    n_valid,
                    out_features,
                    weight_scale_slot_stride,
                    split_stride,
                    split_k,
                    block_n,
                )
                router_weight = tl.load(topk_weights_ptr + pair_idx).to(tl.float32)
                total += expert_val * router_weight
    return total, had_hit


@triton.jit(do_not_specialize=["weight_scale_slot_stride", "split_k"])
def moe_m1_weighted_reduce_kernel(
    partial_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    expert_to_slot_ptr,
    output_ptr,
    out_features,
    out_row_stride,
    weight_scale_slot_stride,
    num_experts,
    num_slots,
    num_pairs,
    top_k,
    split_k,
    block_n: tl.constexpr,
    is_int8: tl.constexpr,
    has_slot_map: tl.constexpr,
    accumulate: tl.constexpr,
    use_compact_map: tl.constexpr = False,
    vec_k_block: tl.constexpr = 0,
    is_splitk: tl.constexpr = False,
    use_pdl: tl.constexpr = False,
):
    """Deterministically combine active expert ``down`` partials across ``(N, rows)``."""
    if use_compact_map:
        n_tiles = tl.cdiv(out_features, block_n)
        pid_n, row_idx_i32 = _unpack_2d_tile_pid(n_tiles)
        row_idx = row_idx_i32.to(tl.int64)
        pair_base = row_idx * top_k
        if pair_base >= num_pairs:
            return
    else:
        pid_n = tl.program_id(0)
        row_idx = tl.program_id(1).to(tl.int64)
        pair_base = row_idx * top_k
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    offs_n_i64 = offs_n.to(tl.int64)
    n_valid = offs_n < out_features
    out_f_i64 = out_features.to(tl.int64)
    split_stride = tl.full((), num_pairs, tl.int64) * out_f_i64

    if vec_k_block > 0:
        total, had_hit = _weighted_reduce_vec_k(
            partial_ptr,
            input_scale_ptr,
            weight_scale_ptr,
            topk_ids_ptr,
            topk_weights_ptr,
            expert_to_slot_ptr,
            pair_base,
            offs_n_i64,
            n_valid,
            out_f_i64,
            weight_scale_slot_stride.to(tl.int64),
            split_stride,
            num_experts,
            num_slots,
            top_k,
            split_k,
            vec_k_block,
            block_n,
            is_int8,
            has_slot_map,
            use_compact_map,
            is_splitk,
            use_pdl,
        )
    else:
        total, had_hit = _weighted_reduce_scalar_k(
            partial_ptr,
            input_scale_ptr,
            weight_scale_ptr,
            topk_ids_ptr,
            topk_weights_ptr,
            expert_to_slot_ptr,
            pair_base,
            offs_n_i64,
            n_valid,
            out_features,
            weight_scale_slot_stride,
            split_stride,
            num_experts,
            num_slots,
            top_k,
            split_k,
            block_n,
            has_slot_map,
            use_compact_map,
            use_pdl,
        )

    out_row_ptr = output_ptr + row_idx * out_row_stride.to(tl.int64) + offs_n_i64
    if accumulate:
        if had_hit != 0:
            existing = tl.load(out_row_ptr, mask=n_valid, other=0.0).to(tl.float32)
            tl.store(
                out_row_ptr,
                (existing + total).to(output_ptr.dtype.element_ty),
                mask=n_valid,
            )
    else:
        tl.store(out_row_ptr, total.to(output_ptr.dtype.element_ty), mask=n_valid)


@triton.jit
def moe_prefill_bucket_count_kernel(
    topk_ids_ptr,
    expert_to_slot_ptr,
    slot_counts_ptr,
    pair_slots_ptr,
    pair_pos_ptr,
    num_experts,
    num_slots,
    num_pairs,
    block_p: tl.constexpr,
    has_slot_map: tl.constexpr,
):
    """Resolve slot IDs and atomically count per-slot hit positions without CPU syncs."""
    p_offs = tl.program_id(0).to(tl.int64) * block_p + tl.arange(0, block_p)
    valid = p_offs < num_pairs
    safe_p = tl.where(valid, p_offs, 0)
    slot = _resolve_slot(
        topk_ids_ptr,
        expert_to_slot_ptr,
        safe_p,
        num_experts,
        num_slots,
        has_slot_map,
    )
    slot = tl.where(valid, slot, -1)
    tl.store(pair_slots_ptr + p_offs, slot.to(tl.int32), mask=valid)
    is_hit = valid & (slot >= 0)
    safe_slot = tl.where(is_hit, slot, 0)
    pos = tl.atomic_add(slot_counts_ptr + safe_slot, 1, mask=is_hit)
    tl.store(pair_pos_ptr + p_offs, pos, mask=is_hit)


@triton.jit(do_not_specialize=["num_slots", "max_tiles", "num_pairs"])
def moe_prefill_bucket_scan_kernel(
    slot_counts_ptr,
    slot_offsets_ptr,
    slot_tile_base_ptr,
    tile_slots_ptr,
    compact_to_pair_ptr,
    num_slots,
    max_tiles,
    num_pairs,
    block_s: tl.constexpr,
    block_m: tl.constexpr,
):
    """Compute exclusive slot/tile offsets and mark inactive tail entries in one CTA."""
    s_lane = tl.arange(0, block_s)
    running_hits = tl.full((), 0, tl.int32)
    running_tiles = tl.full((), 0, tl.int32)
    for s_base in range(0, num_slots, block_s):
        s_offs = s_base + s_lane
        s_valid = s_offs < num_slots
        cnt = tl.load(slot_counts_ptr + s_offs.to(tl.int64), mask=s_valid, other=0)
        inc_off = tl.cumsum(cnt, axis=0)
        tl.store(
            slot_offsets_ptr + s_offs.to(tl.int64),
            running_hits + inc_off - cnt,
            mask=s_valid,
        )
        tiles = (cnt + (block_m - 1)) // block_m
        inc_tiles = tl.cumsum(tiles, axis=0)
        tl.store(
            slot_tile_base_ptr + s_offs.to(tl.int64),
            running_tiles + inc_tiles - tiles,
            mask=s_valid,
        )
        running_hits += tl.sum(cnt, axis=0)
        running_tiles += tl.sum(tiles, axis=0)

    neg_one = tl.full((block_s,), -1, tl.int32)
    for t_base in range(running_tiles, max_tiles, block_s):
        t_offs = t_base + s_lane
        tl.store(tile_slots_ptr + t_offs.to(tl.int64), neg_one, mask=t_offs < max_tiles)
    for p_base in range(running_hits, num_pairs, block_s):
        p_offs = p_base + s_lane
        tl.store(compact_to_pair_ptr + p_offs.to(tl.int64), neg_one, mask=p_offs < num_pairs)


@triton.jit
def moe_prefill_bucket_scatter_kernel(
    pair_slots_ptr,
    pair_pos_ptr,
    slot_counts_ptr,
    slot_offsets_ptr,
    slot_tile_base_ptr,
    compact_to_pair_ptr,
    pair_to_compact_ptr,
    tile_slots_ptr,
    tile_m_start_ptr,
    tile_m_len_ptr,
    num_pairs,
    block_p: tl.constexpr,
    block_m: tl.constexpr,
):
    """Scatter active ``(row, k)`` pairs into compacted rows and ``block_m`` tiles."""
    p_offs = tl.program_id(0).to(tl.int64) * block_p + tl.arange(0, block_p)
    valid = p_offs < num_pairs
    slot = tl.load(pair_slots_ptr + p_offs, mask=valid, other=-1).to(tl.int64)
    is_hit = valid & (slot >= 0)
    safe_slot = tl.where(is_hit, slot, 0)
    pos = tl.load(pair_pos_ptr + p_offs, mask=is_hit, other=0).to(tl.int64)
    slot_off = tl.load(slot_offsets_ptr + safe_slot, mask=is_hit, other=0).to(tl.int64)
    compact_idx = slot_off + pos
    tl.store(compact_to_pair_ptr + compact_idx, p_offs.to(tl.int32), mask=is_hit)
    tl.store(
        pair_to_compact_ptr + p_offs,
        tl.where(is_hit, compact_idx.to(tl.int32), -1),
        mask=valid,
    )

    is_tile_start = is_hit & ((pos % block_m) == 0)
    tile_base = tl.load(slot_tile_base_ptr + safe_slot, mask=is_tile_start, other=0).to(tl.int64)
    slot_cnt = tl.load(slot_counts_ptr + safe_slot, mask=is_tile_start, other=0).to(tl.int64)
    tile_id = tile_base + (pos // block_m)
    tile_len = tl.minimum(slot_cnt - pos, block_m).to(tl.int32)
    tl.store(tile_slots_ptr + tile_id, slot.to(tl.int32), mask=is_tile_start)
    tl.store(tile_m_start_ptr + tile_id, compact_idx.to(tl.int32), mask=is_tile_start)
    tl.store(tile_m_len_ptr + tile_id, tile_len, mask=is_tile_start)


@dataclass(frozen=True, slots=True)
class ChunkRouting:
    topk_ids_flat: torch.Tensor
    expert_to_slot: torch.Tensor | None
    tile_slots: torch.Tensor | None
    tile_pair_ids: torch.Tensor | None
    num_experts: int
    num_pairs: int
    top_k: int
    has_slot_map: bool


@dataclass(frozen=True, slots=True)
class PrefillBuckets:
    tile_slots: torch.Tensor
    tile_m_start: torch.Tensor
    tile_m_len: torch.Tensor
    compact_to_pair: torch.Tensor
    pair_to_compact: torch.Tensor
    max_tiles: int
    slot_counts: torch.Tensor
