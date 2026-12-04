"""ConvRot Trellis W4A16 MoE Triton kernels and leaf kernel launcher."""

# Triton's JIT launcher, constexpr arguments, and wide kernel signatures are not
# fully represented by Python typing rules.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._layout import TrellisLayout
from piper_kernels.weights.trellis._triton import (
    gemv_accumulate_k_blocks,
    le_step_bits_2,
)

from . import _ops, _schedule
from ._routing_triton import ChunkRouting, _resolve_slot, _unpack_2d_tile_pid, moe_2d_tile_grid

_BATCH_BLOCK_M_TL = tl.constexpr(_schedule.BATCH_BLOCK_M)


@triton.jit
def _trellis_slot_row_params(
    row_offsets_ptr,
    slot_offsets_ptr,
    slot,
    pid_n,
    blocks_per_row,
    bitstreams_bytes,
    qdata_slot_stride,
    roff_slot_stride,
    denom_steps,
    step_bits,
    num_wide_steps,
    bytes_per_block,
    slot_bytes,
    variable_rows: tl.constexpr,
    has_slot_offsets: tl.constexpr,
):
    """Resolve slot/row bitstream offsets, byte bounds, word count, and V=2 step widths."""
    if variable_rows:
        slot_off_base = slot * roff_slot_stride
        off_idx = slot_off_base + pid_n
        base_offset = tl.load(row_offsets_ptr + slot_off_base).to(tl.int64)
        row_offset = tl.load(row_offsets_ptr + off_idx).to(tl.int64)
        row_next = tl.load(row_offsets_ptr + off_idx + 1).to(tl.int64)
        rel_offset = row_offset - base_offset
        width = (row_next - row_offset).to(tl.int32)
        width64 = width.to(tl.int64)
        safe_row_offset = tl.maximum(rel_offset, 0)
        valid_row = (rel_offset >= 0) & (width > 0)
        eff_code_bits = tl.minimum(tl.maximum(width, 0) * 8, denom_steps * 12)
        eff_step_bits = eff_code_bits // denom_steps
        eff_wide_steps = eff_code_bits - eff_step_bits * denom_steps
        wpb = tl.maximum(width >> 2, 1)
        if has_slot_offsets:
            raw_slot_base = tl.load(slot_offsets_ptr + slot).to(tl.int64)
            valid_base = raw_slot_base >= 0
            slot_base = tl.where(valid_base, raw_slot_base, 0)
            row_base_bytes = slot_base + safe_row_offset * blocks_per_row
            limit_bytes = tl.where(valid_base, bitstreams_bytes.to(tl.int64), 0)
            non_empty = valid_base & valid_row
        else:
            slot_base = slot * qdata_slot_stride
            row_base_bytes = slot_base + safe_row_offset * blocks_per_row
            limit_bytes = tl.minimum(
                slot_base + slot_bytes.to(tl.int64), bitstreams_bytes.to(tl.int64)
            )
            non_empty = valid_row
    else:
        width64 = bytes_per_block.to(tl.int64)
        row_base_bytes = slot * qdata_slot_stride + pid_n.to(tl.int64) * blocks_per_row * width64
        limit_bytes = bitstreams_bytes.to(tl.int64)
        eff_step_bits = step_bits
        eff_wide_steps = num_wide_steps
        wpb = bytes_per_block >> 2
        non_empty = True
    return row_base_bytes, width64, limit_bytes, eff_step_bits, eff_wide_steps, wpb, non_empty


@triton.jit
def _trellis_slot_row_step(
    row_offsets_ptr,
    slot_offsets_ptr,
    slot,
    pid_n,
    blocks_per_row,
    bitstreams_bytes,
    qdata_slot_stride,
    bscale_slot_stride,
    roff_slot_stride,
    denom_steps,
    num_steps,
    first_step,
    step_bits,
    num_wide_steps,
    bytes_per_block,
    slot_bytes,
    variable_rows: tl.constexpr,
    has_slot_offsets: tl.constexpr,
    exact_pow2: tl.constexpr,
):
    """Resolve one MoE trellis output row's storage offsets and V=2 circular word indices."""
    row_base, width64, limit_bytes, esb, ews, wpb, non_empty = _trellis_slot_row_params(
        row_offsets_ptr, slot_offsets_ptr, slot, pid_n,
        blocks_per_row, bitstreams_bytes, qdata_slot_stride, roff_slot_stride,
        denom_steps, step_bits, num_wide_steps, bytes_per_block, slot_bytes,
        variable_rows=variable_rows, has_slot_offsets=has_slot_offsets,
    )  # fmt: skip
    sb0, sb1 = le_step_bits_2(first_step, esb, ews, denom_steps, num_steps, exact_pow2)
    fw0 = sb0 >> 5
    fw1 = tl.where(fw0 + 1 < wpb, fw0 + 1, 0)
    rel0 = sb0 & 31
    d1 = sb1 - sb0
    row_blk = slot * bscale_slot_stride + pid_n.to(tl.int64) * blocks_per_row
    return row_blk, row_base, width64, limit_bytes, fw0, fw1, rel0, d1, non_empty


@triton.jit
def _trellis_slot_second_row(
    row_offsets_ptr,
    slot_offsets_ptr,
    slot,
    n1,
    n1_in_bounds,
    blocks_per_row,
    bitstreams_bytes,
    qdata_slot_stride,
    bscale_slot_stride,
    roff_slot_stride,
    denom_steps,
    num_steps,
    first_step,
    step_bits,
    num_wide_steps,
    bytes_per_block,
    slot_bytes,
    width64_0,
    fw0_0,
    fw1_0,
    rel0_0,
    d1_0,
    variable_rows: tl.constexpr,
    has_slot_offsets: tl.constexpr,
    exact_pow2: tl.constexpr,
):
    """Resolve the paired second output row for ``block_n == 2`` MoE Trellis GEMV."""
    if variable_rows:
        row_blk1, row_base1, width64_1, _, fw0_1, fw1_1, rel0_1, d1_1, ne1_raw = (
            _trellis_slot_row_step(
                row_offsets_ptr, slot_offsets_ptr, slot, n1,
                blocks_per_row, bitstreams_bytes, qdata_slot_stride,
                bscale_slot_stride, roff_slot_stride, denom_steps, num_steps, first_step,
                step_bits, num_wide_steps, bytes_per_block, slot_bytes, variable_rows=True,
                has_slot_offsets=has_slot_offsets, exact_pow2=exact_pow2,
            )
        )  # fmt: skip
        ne1 = ne1_raw & n1_in_bounds
    else:
        row_blk1 = slot * bscale_slot_stride + n1.to(tl.int64) * blocks_per_row
        width64_1 = width64_0
        row_base1 = slot * qdata_slot_stride + n1.to(tl.int64) * blocks_per_row * width64_1
        fw0_1, fw1_1, rel0_1, d1_1 = fw0_0, fw1_0, rel0_0, d1_0
        ne1 = n1_in_bounds
    return row_blk1, row_base1, width64_1, fw0_1, fw1_1, rel0_1, d1_1, ne1


@triton.jit
def _store_moe_trellis_row(
    acc,
    row_scale_ptr,
    output_ptr,
    slot,
    rscale_slot_stride,
    safe_pairs,
    m_mask,
    pid_k,
    pid_n,
    n_in_bounds,
    num_pairs,
    out_features,
    is_splitk: tl.constexpr,
):
    """Reduce K-group accumulators for one MoE output row and store partials or outputs."""
    sums = tl.sum(acc, axis=1)
    n_valid = m_mask & n_in_bounds
    if is_splitk:
        partial_offsets = (
            pid_k.to(tl.int64) * (num_pairs.to(tl.int64) * out_features)
            + safe_pairs * out_features
            + pid_n
        )
        tl.store(output_ptr + partial_offsets, sums, mask=n_valid)
    else:
        row_scale = tl.load(
            row_scale_ptr + slot * rscale_slot_stride + pid_n,
            mask=n_in_bounds,
            other=0.0,
        ).to(tl.float32)
        tl.store(output_ptr + safe_pairs * out_features + pid_n, sums * row_scale, mask=n_valid)


@triton.jit(
    do_not_specialize=[
        "out_features",
        "in_features",
        "blocks_per_row",
        "bitstreams_bytes",
        "qdata_slot_stride",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "block_size",
        "step_bits",
        "num_wide_steps",
        "bytes_per_block",
        "slot_bytes",
        "num_experts",
        "num_slots",
        "num_pairs",
        "top_k",
        "grid_tiles",
        "split_k",
    ]
)
def trellis_moe_gemv_kernel(
    x_rot_ptr,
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
    in_features,
    blocks_per_row,
    bitstreams_bytes,
    qdata_slot_stride,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    block_size,
    step_bits,
    num_wide_steps,
    bytes_per_block,
    slot_bytes,
    num_experts,
    num_slots,
    num_pairs,
    top_k,
    grid_tiles,
    split_k,
    tile_steps: tl.constexpr,
    block_m: tl.constexpr,
    batched: tl.constexpr,
    has_slot_map: tl.constexpr,
    per_expert_input: tl.constexpr,
    is_splitk: tl.constexpr,
    variable_rows: tl.constexpr,
    has_slot_offsets: tl.constexpr,
    exact_pow2: tl.constexpr,
    use_dp4a: tl.constexpr,
    has_tail_bytes: tl.constexpr,
    ptr_aligned: tl.constexpr,
    x_mul4: tl.constexpr,
    unroll_k: tl.constexpr = 1,
    block_n: tl.constexpr = 1,
    use_sad_u8: tl.constexpr = False,
    split_x_loads: tl.constexpr = False,
):
    """Fused in-register LE Trellis -> A16 Split-K GEMV for ``m1`` and bucketed ``batched`` MoE."""
    tl.static_assert((block_n == 1) | (block_n == 2))
    n_tiles = tl.cdiv(out_features, block_n)
    pid_n_tile, pid_tile = _unpack_2d_tile_pid(n_tiles)
    if pid_tile >= grid_tiles:
        return
    pid_k = tl.program_id(2)
    n0 = pid_n_tile * block_n

    if batched:
        sub_tiles = _BATCH_BLOCK_M_TL // block_m
        bucket_idx = pid_tile // sub_tiles
        sub_idx = pid_tile - bucket_idx * sub_tiles
        slot = tl.load(tile_slots_ptr + bucket_idx).to(tl.int64)
        if slot < 0:
            return
        pair_offs = (
            bucket_idx.to(tl.int64) * _BATCH_BLOCK_M_TL + sub_idx * block_m + tl.arange(0, block_m)
        )
        pair_ids = tl.load(tile_pair_ids_ptr + pair_offs)
        m_mask = pair_ids >= 0
        if tl.sum(m_mask.to(tl.int32)) == 0:
            return
        safe_pairs = tl.where(m_mask, pair_ids, 0).to(tl.int64)
        ms = safe_pairs if per_expert_input else (safe_pairs // top_k)
        m0 = tl.full((), 0, tl.int64)
    else:
        slot = _resolve_slot(
            topk_ids_ptr,
            expert_to_slot_ptr,
            pid_tile,
            num_experts,
            num_slots,
            has_slot_map,
        )
        if slot < 0:
            return
        m_mask = tl.arange(0, 1) >= 0
        safe_pairs = tl.full((1,), pid_tile, tl.int64)
        m0 = pid_tile.to(tl.int64) if per_expert_input else tl.full((), 0, tl.int64)
        ms = tl.full((1,), pid_tile if per_expert_input else 0, tl.int64)

    num_steps = block_size >> 1
    denom_steps = (tile_steps // 2) if exact_pow2 else num_steps
    first_step = tl.arange(0, tile_steps // 4) * 2

    row_blk0, row_base0, width64_0, limit_bytes, fw0_0, fw1_0, rel0_0, d1_0, ne0 = (
        _trellis_slot_row_step(
            row_offsets_ptr, slot_offsets_ptr, slot, n0,
            blocks_per_row, bitstreams_bytes, qdata_slot_stride,
            bscale_slot_stride, roff_slot_stride, denom_steps, num_steps, first_step,
            step_bits, num_wide_steps, bytes_per_block, slot_bytes, variable_rows=variable_rows,
            has_slot_offsets=has_slot_offsets, exact_pow2=exact_pow2,
        )
    )  # fmt: skip

    if block_n == 2:
        n1_in_bounds = (n0 + 1) < out_features
        n1 = tl.minimum(n0 + 1, out_features - 1)
        row_blk1, row_base1, width64_1, fw0_1, fw1_1, rel0_1, d1_1, ne1 = (
            _trellis_slot_second_row(
                row_offsets_ptr, slot_offsets_ptr, slot, n1,
                n1_in_bounds, blocks_per_row, bitstreams_bytes, qdata_slot_stride,
                bscale_slot_stride, roff_slot_stride, denom_steps,
                num_steps, first_step, step_bits, num_wide_steps, bytes_per_block, slot_bytes,
                width64_0, fw0_0, fw1_0, rel0_0, d1_0, variable_rows=variable_rows,
                has_slot_offsets=has_slot_offsets, exact_pow2=exact_pow2,
            )
        )  # fmt: skip
    else:
        n1_in_bounds = False
        n1 = n0
        row_blk1, row_base1, width64_1, fw0_1, fw1_1, rel0_1, d1_1, ne1 = (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    acc0, acc1 = gemv_accumulate_k_blocks(
        x_rot_ptr, bitstreams_ptr, block_scales_ptr, row_blk0, row_base0, width64_0,
        fw0_0, fw1_0, rel0_0, d1_0, m0, ms, m_mask, pid_k, blocks_per_row,
        limit_bytes, block_size, in_features, split_k, ne0, row_blk1, row_base1, width64_1,
        fw0_1, fw1_1, rel0_1, d1_1, ne1, tile_steps=tile_steps, block_m=block_m,
        exact_pow2=exact_pow2, use_dp4a=use_dp4a,
        has_tail_bytes=has_tail_bytes, ptr_aligned=ptr_aligned,
        may_be_unaligned=variable_rows, x_mul4=x_mul4,
        unroll_k=unroll_k, block_n=block_n, use_sad_u8=use_sad_u8,
        split_x_loads=split_x_loads,
        uniform_aligned=(not variable_rows) and ptr_aligned and (not has_tail_bytes),
    )  # fmt: skip
    _store_moe_trellis_row(
        acc0, row_scale_ptr, output_ptr, slot, rscale_slot_stride, safe_pairs, m_mask, pid_k, n0,
        n0 < out_features, num_pairs, out_features, is_splitk=is_splitk,
    )  # fmt: skip
    if block_n == 2:
        _store_moe_trellis_row(
            acc1, row_scale_ptr, output_ptr, slot, rscale_slot_stride, safe_pairs, m_mask, pid_k,
            n1, n1_in_bounds, num_pairs, out_features, is_splitk=is_splitk,
        )  # fmt: skip


def launch_trellis_proj(
    x_rot: torch.Tensor,
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    block_size: int,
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
    schedule: _schedule.TrellisMoeSchedule,
    is_amd_hip: bool = False,
) -> None:
    blocks_per_row = block_scales.shape[2]
    tile_steps = triton.next_power_of_2(block_size)
    exact_pow2 = block_size == tile_steps
    variable_rows = row_offsets is not None
    has_slot_offsets = slot_offsets is not None

    if batched:
        assert routing.tile_slots is not None
        assert routing.tile_pair_ids is not None
        sub_tiles = _schedule.BATCH_BLOCK_M // schedule.block_m
        grid_tiles = routing.tile_slots.shape[0] * sub_tiles
    else:
        grid_tiles = routing.top_k

    per_slot_2d = variable_rows and not has_slot_offsets
    if variable_rows:
        assert row_offsets is not None
        roff_slot_stride = row_offsets.stride(0)
        slot_bytes = 0 if has_slot_offsets else qdata.shape[1]
        step_bits = num_wide_steps = bytes_per_block = 0
    else:
        layout = TrellisLayout.from_storage(block_size, qdata.shape[3])
        roff_slot_stride = 0
        slot_bytes = 0
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        bytes_per_block = layout.bytes_per_block

    qdata_slot_stride = 0 if has_slot_offsets else qdata.stride(0)
    bscale_slot_stride = block_scales.stride(0)
    rscale_slot_stride = row_scale.stride(0)
    bitstreams_bytes = _ops._slot_backing_numel(qdata)
    ptr_aligned = qdata.data_ptr() % 4 == 0 and (
        variable_rows or num_slots <= 1 or qdata_slot_stride % 4 == 0
    )
    has_tail_bytes = per_slot_2d or (bitstreams_bytes % 4 != 0)
    x_mul4 = block_size % 4 == 0 and in_features % 4 == 0

    grid = moe_2d_tile_grid(
        triton.cdiv(out_features, schedule.block_n),
        grid_tiles,
        num_warps=schedule.num_warps,
        is_amd_hip=is_amd_hip,
        split_k=split_k,
    )
    with device_context(x_rot.device):
        trellis_moe_gemv_kernel[grid](
            x_rot,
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
            in_features,
            blocks_per_row,
            bitstreams_bytes,
            qdata_slot_stride,
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            block_size,
            step_bits,
            num_wide_steps,
            bytes_per_block,
            slot_bytes,
            routing.num_experts,
            num_slots,
            routing.num_pairs,
            routing.top_k,
            grid_tiles,
            split_k,
            tile_steps=tile_steps,
            block_m=schedule.block_m,
            batched=batched,
            has_slot_map=False if batched else routing.has_slot_map,
            per_expert_input=per_expert_input,
            is_splitk=is_splitk,
            variable_rows=variable_rows,
            has_slot_offsets=has_slot_offsets,
            exact_pow2=exact_pow2,
            use_dp4a=schedule.use_dp4a,
            has_tail_bytes=has_tail_bytes,
            ptr_aligned=ptr_aligned,
            x_mul4=x_mul4,
            unroll_k=schedule.unroll_k,
            block_n=schedule.block_n,
            use_sad_u8=schedule.use_sad_u8,
            split_x_loads=schedule.split_x_loads,
            num_warps=schedule.num_warps,
        )
