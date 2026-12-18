"""Pure Triton ConvRot INT8 MoE activation-quantization and grouped GEMM kernels."""

# Triton's JIT constexpr args and wide kernel signatures are not fully modeled by static typing.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    gdc_wait,
    int8_scale_from_max,
    swizzle_grouped_pid,
)
from piper_kernels.ops._linear.convrot.int8.kernels.gemm import _accumulate_int8_tile
from piper_kernels.weights._convrot.int8.kernels import quantize_int8

from .routing import _load_activate_rotate_tile, _resolve_slot


@triton.jit(
    do_not_specialize=[
        "num_pairs",
        "num_tiles",
        "gate_bound",
        "up_bound",
        "gate_alpha",
        "up_bias",
        "input_softcap",
    ]
)
def moe_int8_activate_quant_kernel(
    mid_ptr,
    routing_ids_ptr,
    expert_to_slot_ptr,
    q_out_ptr,
    scale_out_ptr,
    rot_out_ptr,
    partial_amax_ptr,
    intermediate_size,
    num_experts,
    num_slots,
    num_pairs,
    num_tiles,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    input_softcap,
    block_k: tl.constexpr,
    group_size: tl.constexpr,
    single_tile: tl.constexpr,
    split_i: tl.constexpr,
    activation_fn: tl.constexpr,
    up_first: tl.constexpr,
    has_slot_map: tl.constexpr,
    use_compact_map: tl.constexpr,
    accelerator_backend: tl.constexpr,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
    has_softcap: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
    use_pdl: tl.constexpr = False,
):
    """Apply MoE activation (with optional bounds), ConvRot Hadamard rotation, and INT8 quant."""
    pair = tl.program_id(0).to(tl.int64)
    if pair >= num_pairs:
        return
    tile = tl.program_id(1) if split_i else 0
    if split_i and tile >= num_tiles:
        return
    if use_compact_map:
        orig_pair = tl.load(routing_ids_ptr + pair)
        is_inactive = orig_pair < 0
    else:
        slot = _resolve_slot(
            routing_ids_ptr,
            expert_to_slot_ptr,
            pair,
            num_experts,
            num_slots,
            has_slot_map,
        )
        is_inactive = slot < 0
    if is_inactive:
        if (not split_i) or (tile == 0):
            tl.store(scale_out_ptr + pair, tl.full((), 1e-30, tl.float32))
            if split_i:
                tl.store(
                    partial_amax_ptr + pair * num_tiles.to(tl.int64),
                    tl.full((), -1.0, tl.float32),
                )
        return

    gdc_wait(use_pdl)
    gdc_launch_dependents(use_pdl, 128)

    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    aligned_inter = (
        tl.cast((tl.cast(intermediate_size, tl.uint32) // group_size) * group_size, tl.int32)
        if group_size > 0
        else intermediate_size
    )
    inter_i64 = aligned_inter.to(tl.int64)
    if split_i:
        k_offs = tile * block_k + tl.arange(0, block_k)
        k_valid = k_offs < aligned_inter
        vals = _load_activate_rotate_tile(
            mid_ptr,
            pair,
            k_offs,
            k_valid,
            aligned_inter,
            gate_bound,
            up_bound,
            gate_alpha,
            up_bias,
            input_softcap,
            block_k=block_k,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            accelerator_backend=accelerator_backend,
            is_clamped=is_clamped,
            has_affine=has_affine,
            has_softcap=has_softcap,
            use_warp32=use_warp32,
        )
        tl.store(rot_out_ptr + pair * inter_i64 + k_offs.to(tl.int64), vals, mask=k_valid)
        tl.store(
            partial_amax_ptr + pair * num_tiles.to(tl.int64) + tl.program_id(1).to(tl.int64),
            tl.max(tl.abs(vals), axis=0),
        )
    elif single_tile:
        k_offs = tl.arange(0, block_k)
        k_valid = k_offs < aligned_inter
        vals = _load_activate_rotate_tile(
            mid_ptr,
            pair,
            k_offs,
            k_valid,
            aligned_inter,
            gate_bound,
            up_bound,
            gate_alpha,
            up_bias,
            input_softcap,
            block_k=block_k,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            accelerator_backend=accelerator_backend,
            is_clamped=is_clamped,
            has_affine=has_affine,
            has_softcap=has_softcap,
            use_warp32=use_warp32,
        )
        row_amax = tl.max(tl.abs(vals), axis=0)
        row_scale = tl.maximum(
            int8_scale_from_max(row_amax, reciprocal_scale=reciprocal_scale),
            1e-30,
        )
        tl.store(scale_out_ptr + pair, row_scale)
        quantized = quantize_int8(vals, row_scale)
        tl.store(q_out_ptr + pair * inter_i64 + k_offs.to(tl.int64), quantized, mask=k_valid)
    else:
        row_amax = tl.full((), 0.0, dtype=tl.float32)
        for k_base in range(0, aligned_inter, block_k):
            k_offs = k_base + tl.arange(0, block_k)
            k_valid = k_offs < aligned_inter
            vals = _load_activate_rotate_tile(
                mid_ptr,
                pair,
                k_offs,
                k_valid,
                aligned_inter,
                gate_bound,
                up_bound,
                gate_alpha,
                up_bias,
                input_softcap,
                block_k=block_k,
                group_size=group_size,
                activation_fn=activation_fn,
                up_first=up_first,
                accelerator_backend=accelerator_backend,
                is_clamped=is_clamped,
                has_affine=has_affine,
                has_softcap=has_softcap,
                use_warp32=use_warp32,
            )
            row_amax = tl.maximum(row_amax, tl.max(tl.abs(vals), axis=0))

        row_scale = tl.maximum(
            int8_scale_from_max(row_amax, reciprocal_scale=reciprocal_scale),
            1e-30,
        )
        tl.store(scale_out_ptr + pair, row_scale)
        for k_base in range(0, aligned_inter, block_k):
            k_offs = k_base + tl.arange(0, block_k)
            k_valid = k_offs < aligned_inter
            vals = _load_activate_rotate_tile(
                mid_ptr,
                pair,
                k_offs,
                k_valid,
                aligned_inter,
                gate_bound,
                up_bound,
                gate_alpha,
                up_bias,
                input_softcap,
                block_k=block_k,
                group_size=group_size,
                activation_fn=activation_fn,
                up_first=up_first,
                accelerator_backend=accelerator_backend,
                is_clamped=is_clamped,
                has_affine=has_affine,
                has_softcap=has_softcap,
                use_warp32=use_warp32,
            )
            quantized = quantize_int8(vals, row_scale)
            tl.store(q_out_ptr + pair * inter_i64 + k_offs.to(tl.int64), quantized, mask=k_valid)


@triton.jit(do_not_specialize=["num_pairs", "num_tiles"])
def moe_int8_quantize_split_kernel(
    rot_ptr,
    partial_amax_ptr,
    q_out_ptr,
    scale_out_ptr,
    intermediate_size,
    num_pairs,
    num_tiles,
    block_k: tl.constexpr,
    reduce_block: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Finalize row scales from split-I partial amaxes and quantize rotated FP32 tiles."""
    pair = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if pair >= num_pairs or tile >= num_tiles:
        return
    amax_base = pair * num_tiles.to(tl.int64)
    if tl.load(partial_amax_ptr + amax_base) < 0.0:
        return
    row_amax = tl.full((), 0.0, dtype=tl.float32)
    for t_base in range(0, num_tiles, reduce_block):
        t_offs = t_base + tl.arange(0, reduce_block)
        t_valid = t_offs < num_tiles
        v = tl.load(partial_amax_ptr + amax_base + t_offs.to(tl.int64), mask=t_valid, other=0.0)
        row_amax = tl.maximum(row_amax, tl.max(v, axis=0))
    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    row_scale = tl.maximum(
        int8_scale_from_max(row_amax, reciprocal_scale=reciprocal_scale),
        1e-30,
    )
    if tile == 0:
        tl.store(scale_out_ptr + pair, row_scale)
    inter_i64 = intermediate_size.to(tl.int64)
    k_offs = tile * block_k + tl.arange(0, block_k)
    k_valid = k_offs < intermediate_size
    vals = tl.load(rot_ptr + pair * inter_i64 + k_offs.to(tl.int64), mask=k_valid, other=0.0)
    quantized = quantize_int8(vals, row_scale)
    tl.store(q_out_ptr + pair * inter_i64 + k_offs.to(tl.int64), quantized, mask=k_valid)


@triton.jit(
    do_not_specialize=[
        "max_tiles",
        "num_input_rows",
        "slot_start",
        "slot_end",
        "n_start",
        "n_rows",
    ]
)
def moe_int8_grouped_gemm_kernel(
    input_ptr,
    weight_ptr,
    tile_slots_ptr,
    tile_m_start_ptr,
    tile_m_len_ptr,
    compact_to_pair_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    output_ptr,
    max_tiles,
    out_features,
    in_features,
    weight_slot_stride,
    weight_scale_slot_stride,
    num_input_rows,
    top_k,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
    aligned_nk: tl.constexpr,
    accumulator_seed: tl.constexpr = 0,
    slot_start=0,
    slot_end=0,
    n_start=0,
    n_rows=0,
    slot_window: tl.constexpr = False,
    gather_free: tl.constexpr = False,
):
    """Grouped ConvRot INT8 W8A8 GEMM over slot-compacted tiles (optionally gather-free)."""
    active_n_rows = n_rows if slot_window else out_features
    n_base = n_start if slot_window else 0
    num_pid_n = tl.cdiv(active_n_rows, block_n)
    tile_idx, pid_n = swizzle_grouped_pid(tl.program_id(0), max_tiles, num_pid_n, group_m)
    slot = tl.load(tile_slots_ptr + tile_idx).to(tl.int64)
    if slot < 0:
        return
    if slot_window:  # noqa: SIM102 - keep constexpr guard outer so LLVM strips bounds checks
        if slot < slot_start or slot >= slot_end:
            return
    m_start = tl.load(tile_m_start_ptr + tile_idx).to(tl.int64)
    tile_len = tl.load(tile_m_len_ptr + tile_idx)

    offs_n_local = pid_n * block_n + tl.arange(0, block_n)
    offs_n_global_i64 = (n_base + offs_n_local).to(tl.int64)
    n_valid = offs_n_local < active_n_rows
    k_stride = in_features.to(tl.int64)
    weight_slot = (slot - slot_start) if slot_window else slot
    slot_weight_ptr = weight_ptr + weight_slot * weight_slot_stride

    # Narrow M-tile height on partial aligned 128-row tiles to skip dead A loads and WMMAs.
    n_levels: tl.constexpr = 3 if (block_m >= 128 and aligned_nk) else 1  # pyright: ignore[reportAssignmentType]
    for lvl in tl.static_range(n_levels):  # pyright: ignore[reportGeneralTypeIssues]
        if (tile_len > (0 if lvl == 0 else (block_m >> (n_levels - lvl)))) & (
            (lvl == n_levels - 1) | (tile_len <= (block_m >> (n_levels - 1 - lvl)))
        ):
            offs_m = tl.arange(0, block_m >> (n_levels - 1 - lvl))
            offs_m_i64 = offs_m.to(tl.int64)
            m_valid = offs_m < tile_len
            # Hoist input-scale loads before the K-loop so 64-bit gather indices do not stay live.
            if gather_free:
                orig_pair = tl.load(
                    compact_to_pair_ptr + m_start + offs_m_i64,
                    mask=m_valid,
                    other=-1,
                )
                pair_valid = m_valid & (orig_pair >= 0)
                safe_pair = tl.where(pair_valid, orig_pair, 0)
                src_rows = tl.where(pair_valid, safe_pair // top_k, num_input_rows)
                slot_input_ptr = input_ptr
                a_offs_m = src_rows
                a_m_bound = num_input_rows
                in_scale = tl.load(
                    input_scale_ptr + src_rows.to(tl.int64), mask=pair_valid, other=0.0
                )
            else:
                slot_input_ptr = input_ptr + m_start * k_stride
                a_offs_m = offs_m
                a_m_bound = tile_len
                in_scale = tl.load(input_scale_ptr + m_start + offs_m_i64, mask=m_valid, other=0.0)

            acc = _accumulate_int8_tile(
                slot_input_ptr,
                slot_weight_ptr,
                a_offs_m,
                offs_n_local,
                a_m_bound,
                active_n_rows,
                in_features,
                0,
                tl.cdiv(in_features, block_k),
                block_m >> (n_levels - 1 - lvl),
                block_n,
                block_k,
                False,
                aligned_nk,
                accumulator_seed,
            )
            w_scale = tl.load(
                weight_scale_ptr + slot * weight_scale_slot_stride + offs_n_global_i64,
                mask=n_valid,
                other=0.0,
            )
            out_vals = (
                (acc - accumulator_seed).to(tl.float32) * in_scale[:, None] * w_scale[None, :]
            ).to(output_ptr.dtype.element_ty)

            tl.store(
                output_ptr
                + (m_start + offs_m_i64)[:, None] * out_features
                + offs_n_global_i64[None, :],
                out_vals,
                mask=m_valid[:, None] & n_valid[None, :],
            )
