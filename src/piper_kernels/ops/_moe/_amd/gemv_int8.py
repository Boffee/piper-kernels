"""RDNA4 Gluon wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` W8A8 MoE GEMV."""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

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
from piper_kernels.weights.trellis._amd.gemv_int8 import (
    gluon_int8_dot4_gemv_accumulate_k_blocks,
)

from .._routing_triton import ChunkRouting, moe_2d_tile_grid
from .policy import Rdna4MoeInt8GemvSchedule


@gluon.jit
def _gluon_unpack_2d_tile_pid(n_tiles):
    """Unpack ``(pid_n, item_idx)`` from ``moe_2d_tile_grid`` layout."""
    pid_0 = gl.program_id(0)
    pid_n = pid_0 % n_tiles
    item_idx = pid_0 // n_tiles
    if gl.num_programs(1) > 1:
        items_per_x = gl.num_programs(0) // n_tiles
        item_idx = gl.program_id(1) * items_per_x + item_idx
    return pid_n, item_idx


@gluon.jit
def _gluon_resolve_slot(
    topk_ids_ptr,
    expert_to_slot_ptr,
    k_idx,
    num_experts,
    num_slots,
    has_slot_map: gl.constexpr,
):
    """Resolve logical expert ID for ``k_idx`` to a slot index, or ``-1`` on miss."""
    expert_id = gl.load(topk_ids_ptr + k_idx).to(gl.int64)
    if has_slot_map:
        in_range = (expert_id >= 0) & (expert_id < num_experts)
        safe_expert = gl.where(in_range, expert_id, 0)
        slot = gl.load(expert_to_slot_ptr + safe_expert).to(gl.int64)
        slot = gl.where(in_range, slot, -1)
    else:
        slot = expert_id
    return gl.where((slot >= 0) & (slot < num_slots), slot, -1)


@gluon.jit
def _store_moe_int8_row(
    acc,
    x_scale_ptr,
    row_scale_ptr,
    output_ptr,
    slot,
    rscale_slot_stride,
    m_idx,
    safe_pair,
    pair_valid,
    pid_k,
    pid_n,
    n_valid,
    num_pairs,
    out_features,
    is_splitk: gl.constexpr,
):
    """Finalize one MoE output scalar for ``(safe_pair, pid_n)`` or store Split-K INT32 partial."""
    total_i32 = gl.sum(acc, axis=0)
    valid = n_valid & pair_valid
    if is_splitk:
        partial_off = (
            pid_k.to(gl.int64) * num_pairs.to(gl.int64) + safe_pair
        ) * out_features + pid_n
        gl.store(output_ptr + partial_off, total_i32, mask=valid)
    else:
        xs = gl.load(x_scale_ptr + m_idx, mask=pair_valid, other=0.0).to(gl.float32)
        rs = gl.load(row_scale_ptr + slot * rscale_slot_stride + pid_n, mask=n_valid, other=0.0).to(
            gl.float32
        )
        val = (total_i32.to(gl.float32) * xs) * rs
        gl.store(
            output_ptr + safe_pair * out_features + pid_n,
            val.to(output_ptr.dtype.element_ty),
            mask=valid,
        )


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "blocks_per_row",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "num_experts",
        "num_slots",
        "num_pairs",
        "top_k",
        "grid_tiles",
        "split_k",
    ]
)
def trellis_moe_int8_dot4_gemv_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    topk_ids_ptr,
    expert_to_slot_ptr,
    tile_slots_ptr,
    tile_pair_ids_ptr,
    output_ptr,
    out_features,
    blocks_per_row,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    num_experts,
    num_slots,
    num_pairs,
    top_k,
    grid_tiles,
    split_k,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    bucket_block_m: gl.constexpr,
    batched: gl.constexpr,
    has_slot_map: gl.constexpr,
    per_expert_input: gl.constexpr,
    is_splitk: gl.constexpr,
    unroll_k: gl.constexpr,
):
    """Fused RDNA4 wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` Split-K W8A8 MoE GEMV."""
    gl.static_assert((block_m >= 1) & (block_m <= 8))

    pid_n, pid_tile = _gluon_unpack_2d_tile_pid(out_features)
    if pid_tile >= grid_tiles:
        return
    pid_k = gl.program_id(2) if is_splitk else gl.full((), 0, gl.int32)
    n0 = pid_n
    n0_in = n0 < out_features
    n0_safe = gl.minimum(n0, out_features - 1)

    zero_i64 = gl.full((), 0, gl.int64)
    if batched:
        sub_tiles: gl.constexpr = bucket_block_m // block_m
        if sub_tiles == 1:
            bucket_idx = pid_tile
            pair_base = bucket_idx.to(gl.int64) * bucket_block_m
        else:
            bucket_idx = pid_tile // sub_tiles
            sub_idx = pid_tile - bucket_idx * sub_tiles
            pair_base = bucket_idx.to(gl.int64) * bucket_block_m + sub_idx * block_m
        slot = gl.load(tile_slots_ptr + bucket_idx).to(gl.int64)
        if slot < 0:
            return
        p0 = gl.load(tile_pair_ids_ptr + pair_base).to(gl.int64)
        v0 = p0 >= 0
        if not v0:
            return
        p1 = gl.load(tile_pair_ids_ptr + pair_base + 1).to(gl.int64) if block_m >= 2 else zero_i64
        v1 = (p1 >= 0) if block_m >= 2 else False
        p2 = gl.load(tile_pair_ids_ptr + pair_base + 2).to(gl.int64) if block_m >= 3 else zero_i64
        v2 = (p2 >= 0) if block_m >= 3 else False
        p3 = gl.load(tile_pair_ids_ptr + pair_base + 3).to(gl.int64) if block_m >= 4 else zero_i64
        v3 = (p3 >= 0) if block_m >= 4 else False
        p4 = gl.load(tile_pair_ids_ptr + pair_base + 4).to(gl.int64) if block_m >= 5 else zero_i64
        v4 = (p4 >= 0) if block_m >= 5 else False
        p5 = gl.load(tile_pair_ids_ptr + pair_base + 5).to(gl.int64) if block_m >= 6 else zero_i64
        v5 = (p5 >= 0) if block_m >= 6 else False
        p6 = gl.load(tile_pair_ids_ptr + pair_base + 6).to(gl.int64) if block_m >= 7 else zero_i64
        v6 = (p6 >= 0) if block_m >= 7 else False
        p7 = gl.load(tile_pair_ids_ptr + pair_base + 7).to(gl.int64) if block_m >= 8 else zero_i64
        v7 = (p7 >= 0) if block_m >= 8 else False
        sp0 = p0
        sp1 = gl.where(v1, p1, 0)
        sp2 = gl.where(v2, p2, 0)
        sp3 = gl.where(v3, p3, 0)
        sp4 = gl.where(v4, p4, 0)
        sp5 = gl.where(v5, p5, 0)
        sp6 = gl.where(v6, p6, 0)
        sp7 = gl.where(v7, p7, 0)
        m0 = sp0 if per_expert_input else (sp0 // top_k)
        m1 = gl.where(v1, sp1 if per_expert_input else (sp1 // top_k), m0)
        m2 = gl.where(v2, sp2 if per_expert_input else (sp2 // top_k), m0)
        m3 = gl.where(v3, sp3 if per_expert_input else (sp3 // top_k), m0)
        m4 = gl.where(v4, sp4 if per_expert_input else (sp4 // top_k), m0)
        m5 = gl.where(v5, sp5 if per_expert_input else (sp5 // top_k), m0)
        m6 = gl.where(v6, sp6 if per_expert_input else (sp6 // top_k), m0)
        m7 = gl.where(v7, sp7 if per_expert_input else (sp7 // top_k), m0)
    else:
        slot = _gluon_resolve_slot(
            topk_ids_ptr,
            expert_to_slot_ptr,
            pid_tile,
            num_experts,
            num_slots,
            has_slot_map,
        )
        if slot < 0:
            return
        sp0 = pid_tile.to(gl.int64)
        v0 = True
        sp1, sp2, sp3, sp4, sp5, sp6, sp7 = (
            zero_i64,
            zero_i64,
            zero_i64,
            zero_i64,
            zero_i64,
            zero_i64,
            zero_i64,
        )
        v1, v2, v3, v4, v5, v6, v7 = False, False, False, False, False, False, False
        m0 = sp0 if per_expert_input else zero_i64
        m1, m2, m3, m4, m5, m6, m7 = m0, m0, m0, m0, m0, m0, m0

    bpr64 = blocks_per_row.to(gl.int64)
    num_steps: gl.constexpr = block_size // 2
    row_blk0 = slot * bscale_slot_stride + n0_safe.to(gl.int64) * bpr64
    slot_off_base = slot * roff_slot_stride
    off_idx = slot_off_base + n0_safe
    raw_slot_base = gl.load(slot_offsets_ptr + slot).to(gl.int64)
    base_offset = gl.load(row_offsets_ptr + slot_off_base).to(gl.int64)
    row_offset = gl.load(row_offsets_ptr + off_idx).to(gl.int64)
    row_next = gl.load(row_offsets_ptr + off_idx + 1).to(gl.int64)
    rel_offset = row_offset - base_offset
    width_bytes = (row_next - row_offset).to(gl.int32)
    safe_row_offset = gl.maximum(rel_offset, 0)
    valid_row = (rel_offset >= 0) & (width_bytes > 0)
    eff_code_bits = gl.minimum(gl.maximum(width_bytes, 0) * 8, num_steps * 12)
    eff_sb = eff_code_bits // num_steps
    eff_ws = eff_code_bits - eff_sb * num_steps
    valid_base = (raw_slot_base >= 0) & ((raw_slot_base & 3) == 0)
    slot_base = gl.where(valid_base, raw_slot_base, 0)
    row_base0 = slot_base + safe_row_offset * bpr64
    limit_bytes = gl.where(valid_base, bitstreams_bytes.to(gl.int64), 0)
    ne0 = valid_base & valid_row & n0_in

    a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = gluon_int8_dot4_gemv_accumulate_k_blocks(
        xq_u32_ptr,
        bitstreams_ptr,
        block_scales_ptr,
        row_blk0,
        row_base0,
        width_bytes,
        eff_sb,
        eff_ws,
        ne0,
        m0,
        m1,
        m2,
        m3,
        m4,
        m5,
        m6,
        m7,
        pid_k,
        blocks_per_row,
        limit_bytes,
        split_k,
        block_size=block_size,
        block_m=block_m,
        is_splitk=is_splitk,
        unroll_k=unroll_k,
        v1=v1,
        v2=v2,
        v3=v3,
        v4=v4,
        v5=v5,
        v6=v6,
        v7=v7,
        sparse_m=batched,
    )

    _store_moe_int8_row(
        a0_0, x_scale_ptr, row_scale_ptr, output_ptr, slot, rscale_slot_stride, m0, sp0, v0,
        pid_k, n0_safe, n0_in, num_pairs, out_features, is_splitk=is_splitk,
    )  # fmt: skip
    if block_m >= 2:  # noqa: SIM102 - constexpr outer guard
        if v1:
            _store_moe_int8_row(
                a0_1, x_scale_ptr, row_scale_ptr, output_ptr, slot, rscale_slot_stride, m1, sp1,
                v1, pid_k, n0_safe, n0_in, num_pairs, out_features, is_splitk=is_splitk,
            )  # fmt: skip
            if block_m >= 3:  # noqa: SIM102 - constexpr outer guard
                if v2:
                    _store_moe_int8_row(
                        a0_2, x_scale_ptr, row_scale_ptr, output_ptr, slot, rscale_slot_stride,
                        m2, sp2, v2, pid_k, n0_safe, n0_in, num_pairs, out_features,
                        is_splitk=is_splitk,
                    )  # fmt: skip
                    if block_m >= 4:  # noqa: SIM102 - constexpr outer guard
                        if v3:
                            _store_moe_int8_row(
                                a0_3, x_scale_ptr, row_scale_ptr, output_ptr, slot,
                                rscale_slot_stride, m3, sp3, v3, pid_k, n0_safe, n0_in,
                                num_pairs, out_features, is_splitk=is_splitk,
                            )  # fmt: skip
                            if block_m >= 5:  # noqa: SIM102 - constexpr outer guard
                                if v4:
                                    _store_moe_int8_row(
                                        a0_4, x_scale_ptr, row_scale_ptr, output_ptr, slot,
                                        rscale_slot_stride, m4, sp4, v4, pid_k, n0_safe, n0_in,
                                        num_pairs, out_features, is_splitk=is_splitk,
                                    )  # fmt: skip
                                    if block_m >= 6:  # noqa: SIM102 - constexpr outer guard
                                        if v5:
                                            _store_moe_int8_row(
                                                a0_5, x_scale_ptr, row_scale_ptr, output_ptr, slot,
                                                rscale_slot_stride, m5, sp5, v5, pid_k, n0_safe,
                                                n0_in, num_pairs, out_features, is_splitk=is_splitk,
                                            )  # fmt: skip
                                            if block_m >= 7:  # noqa: SIM102
                                                if v6:
                                                    _store_moe_int8_row(
                                                        a0_6, x_scale_ptr, row_scale_ptr,
                                                        output_ptr, slot, rscale_slot_stride,
                                                        m6, sp6, v6, pid_k, n0_safe, n0_in,
                                                        num_pairs, out_features,
                                                        is_splitk=is_splitk,
                                                    )  # fmt: skip
                                                    if block_m >= 8:  # noqa: SIM102
                                                        if v7:
                                                            _store_moe_int8_row(
                                                                a0_7, x_scale_ptr, row_scale_ptr,
                                                                output_ptr, slot,
                                                                rscale_slot_stride, m7, sp7, v7,
                                                                pid_k, n0_safe, n0_in, num_pairs,
                                                                out_features, is_splitk=is_splitk,
                                                            )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "out_row_stride",
        "blocks_per_row",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "num_experts",
        "num_slots",
        "top_k",
    ]
)
def trellis_moe_int8_dot4_down_fused_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    expert_to_slot_ptr,
    output_ptr,
    out_features,
    out_row_stride,
    blocks_per_row,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    num_experts,
    num_slots,
    top_k,
    block_size: gl.constexpr,
    has_slot_map: gl.constexpr,
    accumulate: gl.constexpr,
    unroll_k: gl.constexpr,
    fast_bpr2: gl.constexpr = False,
):
    """Fused M=1 RDNA4 wave32 ``v_dot4_i32_i8`` Trellis ``down_proj`` + weighted reduction."""
    n0 = gl.program_id(0)
    if n0 >= out_features:
        return
    row_idx = gl.program_id(1).to(gl.int64)
    n0_64 = n0.to(gl.int64)
    bpr64 = blocks_per_row.to(gl.int64)
    num_steps: gl.constexpr = block_size // 2
    zero_i32 = gl.full((), 0, gl.int32)
    one_i32 = gl.full((), 1, gl.int32)
    pair_base = row_idx * top_k.to(gl.int64)

    tot0 = gl.full((), 0.0, gl.float32)
    had_hit = gl.full((), 0, gl.int32)

    for k in tl.range(top_k):
        pair_idx = pair_base + k.to(gl.int64)
        slot = _gluon_resolve_slot(
            topk_ids_ptr,
            expert_to_slot_ptr,
            pair_idx,
            num_experts,
            num_slots,
            has_slot_map,
        )
        in_scale = gl.load(x_scale_ptr + pair_idx).to(gl.float32)
        router_w = gl.load(topk_weights_ptr + pair_idx).to(gl.float32)
        if slot >= 0:
            had_hit = gl.full((), 1, gl.int32)
            row_blk0 = slot * bscale_slot_stride + n0_64 * bpr64
            slot_off_base = slot * roff_slot_stride
            off_idx = slot_off_base + n0_64
            # Issue all slot-dependent scalar metadata together to avoid serialized loadcnt waits.
            raw_slot_base = gl.load(slot_offsets_ptr + slot).to(gl.int64)
            base_offset = gl.load(row_offsets_ptr + slot_off_base).to(gl.int64)
            row_offset = gl.load(row_offsets_ptr + off_idx).to(gl.int64)
            row_next = gl.load(row_offsets_ptr + off_idx + 1).to(gl.int64)
            rs0 = gl.load(row_scale_ptr + slot * rscale_slot_stride + n0_64).to(gl.float32)
            rel_offset = row_offset - base_offset
            width_bytes = (row_next - row_offset).to(gl.int32)
            safe_row_offset = gl.maximum(rel_offset, 0)
            valid_row = (rel_offset >= 0) & (width_bytes > 0)
            eff_code_bits = gl.minimum(gl.maximum(width_bytes, 0) * 8, num_steps * 12)
            eff_sb = eff_code_bits // num_steps
            eff_ws = eff_code_bits - eff_sb * num_steps
            valid_base = (raw_slot_base >= 0) & ((raw_slot_base & 3) == 0)
            slot_base = gl.where(valid_base, raw_slot_base, 0)
            row_base0 = slot_base + safe_row_offset * bpr64
            limit_bytes = gl.where(valid_base, bitstreams_bytes.to(gl.int64), 0)
            ne0 = valid_base & valid_row

            a0_0, _, _, _, _, _, _, _ = gluon_int8_dot4_gemv_accumulate_k_blocks(
                xq_u32_ptr,
                bitstreams_ptr,
                block_scales_ptr,
                row_blk0,
                row_base0,
                width_bytes,
                eff_sb,
                eff_ws,
                ne0,
                pair_idx,
                pair_idx,
                pair_idx,
                pair_idx,
                pair_idx,
                pair_idx,
                pair_idx,
                pair_idx,
                zero_i32,
                blocks_per_row,
                limit_bytes,
                one_i32,
                block_size=block_size,
                block_m=1,
                is_splitk=False,
                unroll_k=unroll_k,
                fast_bpr2=fast_bpr2,
            )
            tot0 = tot0 + ((gl.sum(a0_0, axis=0).to(gl.float32) * in_scale) * rs0) * router_w

    out_ptr = output_ptr + row_idx * out_row_stride.to(gl.int64) + n0_64
    if accumulate:
        if had_hit != 0:
            existing = gl.load(out_ptr).to(gl.float32)
            gl.store(out_ptr, (existing + tot0).to(output_ptr.dtype.element_ty))
    else:
        gl.store(out_ptr, tot0.to(output_ptr.dtype.element_ty))


def launch_trellis_int8_proj(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
    block_size: int,
    routing: ChunkRouting,
    output: torch.Tensor,
    *,
    out_features: int,
    num_slots: int,
    split_k: int,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    schedule: Rdna4MoeInt8GemvSchedule,
) -> None:
    """Launch the RDNA4 Gluon wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` W8A8 MoE GEMV."""
    blocks_per_row = block_scales.shape[2]

    if batched:
        assert routing.tile_slots is not None
        assert routing.tile_pair_ids is not None
        bucket_block_m = int(routing.tile_pair_ids.shape[1])
        sub_tiles = bucket_block_m // schedule.block_m
        grid_tiles = routing.tile_slots.shape[0] * sub_tiles
    else:
        bucket_block_m = 1
        grid_tiles = routing.top_k

    roff_slot_stride = row_offsets.stride(0)
    bscale_slot_stride = block_scales.stride(0)
    rscale_slot_stride = row_scale.stride(0)
    bitstreams_bytes = qdata.numel()
    x_align = 8 if block_size == 256 else 4
    if x_q.data_ptr() % x_align != 0:
        x_q = x_q.clone()
    grid = moe_2d_tile_grid(
        out_features,
        grid_tiles,
        num_warps=schedule.num_warps,
        is_amd_hip=True,
        split_k=split_k,
    )
    with device_context(x_q.device):
        trellis_moe_int8_dot4_gemv_kernel[grid](
            x_q.view(torch.uint32),
            x_scale.reshape(-1),
            qdata,
            block_scales,
            row_scale,
            row_offsets,
            slot_offsets,
            None if batched else routing.topk_ids_flat,
            None if batched else routing.expert_to_slot,
            routing.tile_slots,
            routing.tile_pair_ids,
            output,
            out_features,
            blocks_per_row,
            bitstreams_bytes,
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            routing.num_experts,
            num_slots,
            routing.num_pairs,
            routing.top_k,
            grid_tiles,
            split_k,
            block_size=block_size,
            block_m=schedule.block_m,
            bucket_block_m=bucket_block_m,
            batched=batched,
            has_slot_map=False if batched else routing.has_slot_map,
            per_expert_input=per_expert_input,
            is_splitk=is_splitk,
            unroll_k=schedule.unroll_k,
            num_warps=schedule.num_warps,
        )


def launch_trellis_int8_down_fused(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
    block_size: int,
    routing: ChunkRouting,
    topk_weights_flat: torch.Tensor,
    output: torch.Tensor,
    *,
    out_features: int,
    num_slots: int,
    accumulate: bool,
    schedule: Rdna4MoeInt8GemvSchedule,
) -> None:
    """Launch fused M=1 RDNA4 wave32 ``v_dot4_i32_i8`` Trellis ``down_proj`` + weighted reduce."""
    blocks_per_row = block_scales.shape[2]
    if out_features <= 0 or output.shape[0] <= 0:
        return
    roff_slot_stride = row_offsets.stride(0)
    bscale_slot_stride = block_scales.stride(0)
    rscale_slot_stride = row_scale.stride(0)
    bitstreams_bytes = qdata.numel()
    x_align = 8 if block_size == 256 else 4
    if x_q.data_ptr() % x_align != 0:
        x_q = x_q.clone()
    # Dodge gfx1201's ~11 us dispatch stall cliff at 2033..2048 wave32 CTAs (65056..65536 threads);
    # extra CTAs immediately return on `n0 >= out_features`.
    grid_n = (
        2064
        if (schedule.num_warps == 1 and output.shape[0] == 1 and 2033 <= out_features <= 2048)
        else out_features
    )
    grid = (grid_n, output.shape[0])
    with device_context(x_q.device):
        trellis_moe_int8_dot4_down_fused_kernel[grid](
            x_q.view(torch.uint32),
            x_scale.reshape(-1),
            qdata,
            block_scales,
            row_scale,
            row_offsets,
            slot_offsets,
            routing.topk_ids_flat,
            topk_weights_flat,
            routing.expert_to_slot,
            output,
            out_features,
            output.stride(0),
            blocks_per_row,
            bitstreams_bytes,
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            routing.num_experts,
            num_slots,
            routing.top_k,
            block_size=block_size,
            has_slot_map=routing.has_slot_map,
            accumulate=accumulate,
            unroll_k=schedule.unroll_k,
            fast_bpr2=(blocks_per_row == 2),
            num_warps=schedule.num_warps,
        )


def compile_moe_int8_gemv(
    target: GPUTarget,
    *,
    schedule: Rdna4MoeInt8GemvSchedule,
    block_size: int,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    bucket_block_m: int | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon INT8 ``v_dot4_i32_i8`` W8A8 MoE GEMV kernel offline."""
    eff_bucket_bm = (
        bucket_block_m if bucket_block_m is not None else (schedule.block_m if batched else 1)
    )
    out_ty = "*i32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    signature: dict[str, str] = {
        "xq_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bitstreams_ptr": "*u8",
        "block_scales_ptr": "*u8",
        "row_scale_ptr": "*fp32",
        "row_offsets_ptr": "*i32",
        "slot_offsets_ptr": "*i64",
        **({} if batched else {"topk_ids_ptr": "*i64"}),
        **({"expert_to_slot_ptr": "*i64"} if (not batched and has_slot_map) else {}),
        **({"tile_slots_ptr": "*i32", "tile_pair_ids_ptr": "*i32"} if batched else {}),
        "output_ptr": out_ty,
        "out_features": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "bscale_slot_stride": "i64",
        "rscale_slot_stride": "i64",
        "roff_slot_stride": "i64",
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
        "block_size": block_size,
        "block_m": schedule.block_m,
        "bucket_block_m": eff_bucket_bm,
        "batched": batched,
        "has_slot_map": False if batched else has_slot_map,
        "per_expert_input": per_expert_input,
        "is_splitk": is_splitk,
        "unroll_k": schedule.unroll_k,
    }
    attrs = {
        (trellis_moe_int8_dot4_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        GluonASTSource(
            trellis_moe_int8_dot4_gemv_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        {"num_warps": schedule.num_warps},
    )


def compile_moe_int8_down_fused(
    target: GPUTarget,
    *,
    schedule: Rdna4MoeInt8GemvSchedule,
    block_size: int,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    accumulate: bool,
    fast_bpr2: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the fused M=1 RDNA4 Gluon ``v_dot4_i32_i8`` Trellis ``down_proj`` + reduce."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    signature: dict[str, str] = {
        "xq_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bitstreams_ptr": "*u8",
        "block_scales_ptr": "*u8",
        "row_scale_ptr": "*fp32",
        "row_offsets_ptr": "*i32",
        "slot_offsets_ptr": "*i64",
        "topk_ids_ptr": "*i64",
        "topk_weights_ptr": out_ty,
        **({"expert_to_slot_ptr": "*i64"} if has_slot_map else {}),
        "output_ptr": out_ty,
        "out_features": "i32",
        "out_row_stride": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "bscale_slot_stride": "i64",
        "rscale_slot_stride": "i64",
        "roff_slot_stride": "i64",
        "num_experts": "i32",
        "num_slots": "i32",
        "top_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({} if has_slot_map else {"expert_to_slot_ptr": None}),
        "block_size": block_size,
        "has_slot_map": has_slot_map,
        "accumulate": accumulate,
        "unroll_k": schedule.unroll_k,
        "fast_bpr2": fast_bpr2,
    }
    attrs = {
        (trellis_moe_int8_dot4_down_fused_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        GluonASTSource(
            trellis_moe_int8_dot4_down_fused_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        {"num_warps": schedule.num_warps},
    )


__all__ = [
    "compile_moe_int8_down_fused",
    "compile_moe_int8_gemv",
    "launch_trellis_int8_down_fused",
    "launch_trellis_int8_proj",
    "trellis_moe_int8_dot4_down_fused_kernel",
    "trellis_moe_int8_dot4_gemv_kernel",
]
