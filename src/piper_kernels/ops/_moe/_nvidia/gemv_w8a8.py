"""NVIDIA SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV kernel and offline compiler (Trellis v4)."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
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
from piper_kernels.weights.trellis._nvidia.gemv_w8a8 import dp4a_w8a8_gemv_accumulate

from .. import _schedule
from .._routing_triton import ChunkRouting, moe_2d_tile_grid
from .policy import NvidiaMoeW8A8GemvSchedule

_BATCH_BLOCK_M_GL = gl.constexpr(_schedule.BATCH_BLOCK_M)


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
def _store_moe_w8a8_row(
    acc_2d,
    rs,
    x_scale_ptr,
    m_idx,
    output_ptr,
    safe_pair,
    pair_valid,
    pid_k,
    rn,
    n_mask,
    num_pairs,
    out_features,
    write_raw_int32: gl.constexpr,
):
    """Reduce one MoE output row vector across warp lanes and store raw ``int32`` or scaled."""
    acc_1d = gl.sum(acc_2d, axis=1)
    valid = n_mask & pair_valid
    if write_raw_int32:
        partial_off = (pid_k.to(gl.int64) * num_pairs.to(gl.int64) + safe_pair) * out_features.to(
            gl.int64
        ) + rn.to(gl.int64)
        gl.store(output_ptr + partial_off, acc_1d, mask=valid)
    else:
        a_sc = gl.load(x_scale_ptr + m_idx)
        out_val = (acc_1d.to(gl.float32) * a_sc) * rs
        out_off = safe_pair * out_features.to(gl.int64) + rn.to(gl.int64)
        gl.store(output_ptr + out_off, out_val.to(output_ptr.dtype.element_ty), mask=valid)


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
def trellis_moe_dp4a_w8a8_gemv_kernel(
    x_u32_ptr,
    x_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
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
    block_m: gl.constexpr,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    rows_per_warp: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    batched: gl.constexpr,
    has_slot_map: gl.constexpr,
    per_expert_input: gl.constexpr,
    is_splitk: gl.constexpr,
    write_raw_int32: gl.constexpr,
    bucket_block_m: gl.constexpr = _BATCH_BLOCK_M_GL,
    has_slot_stride: gl.constexpr = False,
):
    """Fused SM80+ zero-SMEM Gluon ``dp4a`` W8A8 Split-K GEMV for ``m1`` and ``batched`` MoE."""
    gl.static_assert(
        (block_size == 64) | (block_size == 128) | (block_size == 192) | (block_size == 256)
    )
    gl.static_assert(block_k == 128)
    gl.static_assert((block_m >= 1) & (block_m <= 4))

    block_u32: gl.constexpr = block_size // 4
    num_steps: gl.constexpr = block_size // 2
    k_u32: gl.constexpr = 32
    block_n: gl.constexpr = rows_per_warp * num_warps_cfg

    n_tiles = (out_features + block_n - 1) // block_n
    pid_n_tile, pid_tile = _gluon_unpack_2d_tile_pid(n_tiles)
    if pid_tile >= grid_tiles:
        return
    pid_k = gl.program_id(2) if is_splitk else 0

    zero_i64 = gl.full((), 0, gl.int64)
    if batched:
        sub_tiles: gl.constexpr = bucket_block_m // block_m
        bucket_idx = pid_tile // sub_tiles
        sub_idx = pid_tile - bucket_idx * sub_tiles
        slot = gl.load(tile_slots_ptr + bucket_idx).to(gl.int64)
        if slot < 0:
            return
        pair_base = bucket_idx.to(gl.int64) * bucket_block_m + sub_idx * block_m
        p0 = gl.load(tile_pair_ids_ptr + pair_base).to(gl.int64)
        v0 = p0 >= 0
        p1 = gl.load(tile_pair_ids_ptr + pair_base + 1).to(gl.int64) if block_m >= 2 else zero_i64
        v1 = (p1 >= 0) if block_m >= 2 else False
        p2 = gl.load(tile_pair_ids_ptr + pair_base + 2).to(gl.int64) if block_m >= 3 else zero_i64
        v2 = (p2 >= 0) if block_m >= 3 else False
        p3 = gl.load(tile_pair_ids_ptr + pair_base + 3).to(gl.int64) if block_m >= 4 else zero_i64
        v3 = (p3 >= 0) if block_m >= 4 else False
        if not (v0 | v1 | v2 | v3):
            return
        sp0 = gl.where(v0, p0, 0)
        sp1 = gl.where(v1, p1, 0)
        sp2 = gl.where(v2, p2, 0)
        sp3 = gl.where(v3, p3, 0)
        m0 = sp0 if per_expert_input else (sp0 // top_k)
        m1 = gl.where(v1, sp1 if per_expert_input else (sp1 // top_k), m0)
        m2 = gl.where(v2, sp2 if per_expert_input else (sp2 // top_k), m0)
        m3 = gl.where(v3, sp3 if per_expert_input else (sp3 // top_k), m0)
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
        sp1, sp2, sp3 = zero_i64, zero_i64, zero_i64
        v1, v2, v3 = False, False, False
        m0 = sp0 if per_expert_input else zero_i64
        m1, m2, m3 = m0, m0, m0

    b_per_split = (blocks_per_row + split_k - 1) // split_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else 0
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row

    b_layout: gl.constexpr = gl.BlockedLayout(
        [rows_per_warp, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0]
    )
    g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_layout))

    acc0 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout)
    acc1 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if block_m >= 2 else acc0
    acc2 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if block_m >= 3 else acc0
    acc3 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if block_m >= 4 else acc0

    rn = pid_n_tile * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_layout))
    n_mask = rn < out_features

    if b_start < b_end:
        rn_safe = gl.minimum(rn, out_features - 1)
        bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))
        slot_bscale_off = (
            slot * bscale_slot_stride
            if has_slot_stride
            else slot * out_features.to(gl.int64) * blocks_per_row.to(gl.int64)
        )
        slot_b_scale_ptr = b_scale_ptr + slot_bscale_off
        row_bscale_base = rn_safe.to(gl.int64) * blocks_per_row
        zero_b = gl.zeros([block_n, k_u32], gl.uint32, layout=b_layout)
        k_u32_stride = blocks_per_row.to(gl.int64) * block_u32

        raw_slot_base = gl.load(slot_offsets_ptr + slot).to(gl.int64)
        valid_slot = (
            (raw_slot_base >= 0) & (raw_slot_base < bitstreams_bytes) & ((raw_slot_base & 3) == 0)
        )
        safe_slot_base = gl.where(valid_slot, raw_slot_base, 0)
        slot_limit_bytes = gl.where(valid_slot, bitstreams_bytes, 0)
        slot_bs_u32_ptr = bs_u32_ptr + (safe_slot_base >> 2)

        slot_off_base = (
            slot * roff_slot_stride if has_slot_stride else slot * (out_features.to(gl.int64) + 1)
        )
        off_idx = slot_off_base + rn_safe.to(gl.int64)
        base_off = gl.load(row_offsets_ptr + slot_off_base).to(gl.int32)
        row_off = gl.load(row_offsets_ptr + off_idx).to(gl.int32)
        row_next = gl.load(row_offsets_ptr + off_idx + 1).to(gl.int32)
        valid_off = (base_off >= 0) & (row_off >= base_off) & (row_next >= row_off)
        rel_off = gl.where(valid_off, row_off - base_off, 0)
        rel_end = gl.where(valid_off, row_next - base_off, 0)
        width = gl.where(valid_off, row_next - row_off, 0)
        max_width: gl.constexpr = (6 * block_size) // 8
        valid_w = valid_off & (width >= 4) & (width <= max_width)
        safe_width = gl.where(valid_w, width, 0)
        eff_bits = safe_width * 8
        eff_step_bits = eff_bits // num_steps
        eff_wide_steps = eff_bits - eff_step_bits * num_steps
        row_in_slot_bytes = rel_off.to(gl.int64) * blocks_per_row.to(gl.int64)
        row_end_bytes = safe_slot_base + rel_end.to(gl.int64) * blocks_per_row.to(gl.int64)
        row_safe_1d = valid_slot & valid_w & n_mask & (row_end_bytes <= slot_limit_bytes)
        row_safe_2d = row_safe_1d[:, None]
        row_wb = gl.where(row_safe_2d, (row_in_slot_bytes >> 2)[:, None], 0).to(gl.int32)
        wpb = gl.where(row_safe_2d, (safe_width >> 2)[:, None], 0)

        acc0, acc1, acc2, acc3, _, _, _, _ = dp4a_w8a8_gemv_accumulate(
            acc0, acc1, acc2, acc3, acc0, acc0, acc0, acc0,
            slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32,
            eff_step_bits, eff_wide_steps, zero_b,
            m0 * k_u32_stride, m1 * k_u32_stride, m2 * k_u32_stride, m3 * k_u32_stride,
            zero_i64, zero_i64, zero_i64, zero_i64,
            b_start, b_end,
            block_size=block_size,
            block_m=block_m,
            single_warp=(num_warps_cfg == 1),
        )  # fmt: skip

    rs = (
        gl.full([block_n], 1.0, gl.float32, layout=gl.SliceLayout(1, b_layout))
        if write_raw_int32
        else gl.load(
            r_scale_ptr
            + (slot * rscale_slot_stride if has_slot_stride else slot * out_features.to(gl.int64))
            + rn.to(gl.int64),
            mask=n_mask,
            other=0.0,
        ).to(gl.float32)
    )
    _store_moe_w8a8_row(
        acc0, rs, x_scale_ptr, m0, output_ptr, sp0, v0, pid_k, rn, n_mask, num_pairs,
        out_features, write_raw_int32=write_raw_int32,
    )  # fmt: skip
    if block_m >= 2:
        _store_moe_w8a8_row(
            acc1, rs, x_scale_ptr, m1, output_ptr, sp1, v1, pid_k, rn, n_mask, num_pairs,
            out_features, write_raw_int32=write_raw_int32,
        )  # fmt: skip
    if block_m >= 3:
        _store_moe_w8a8_row(
            acc2, rs, x_scale_ptr, m2, output_ptr, sp2, v2, pid_k, rn, n_mask, num_pairs,
            out_features, write_raw_int32=write_raw_int32,
        )  # fmt: skip
    if block_m >= 4:
        _store_moe_w8a8_row(
            acc3, rs, x_scale_ptr, m3, output_ptr, sp3, v3, pid_k, rn, n_mask, num_pairs,
            out_features, write_raw_int32=write_raw_int32,
        )  # fmt: skip


def launch_trellis_w8a8_proj(
    x_q: torch.Tensor,
    x_scales: torch.Tensor,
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
    write_raw_int32: bool,
    schedule: NvidiaMoeW8A8GemvSchedule,
) -> None:
    """Launch the SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV kernel."""
    blocks_per_row = block_scales.shape[2]

    if batched:
        assert routing.tile_slots is not None
        assert routing.tile_pair_ids is not None
        bucket_block_m = routing.tile_pair_ids.shape[1]
        sub_tiles = bucket_block_m // schedule.block_m
        grid_tiles = routing.tile_slots.shape[0] * sub_tiles
    else:
        bucket_block_m = _schedule.BATCH_BLOCK_M
        grid_tiles = routing.top_k

    roff_slot_stride = row_offsets.stride(0)
    bscale_slot_stride = block_scales.stride(0)
    rscale_slot_stride = row_scale.stride(0)
    has_slot_stride = (
        not block_scales.is_contiguous()
        or not row_scale.is_contiguous()
        or not row_offsets.is_contiguous()
    )
    bitstreams_bytes = qdata.numel()
    grid = moe_2d_tile_grid(
        triton.cdiv(out_features, schedule.block_n),
        grid_tiles,
        num_warps=schedule.num_warps,
        is_amd_hip=False,
        split_k=split_k if is_splitk else 1,
    )
    launch_opts: dict[str, int] = {"num_warps": schedule.num_warps}
    if schedule.maxnreg is not None:
        launch_opts["maxnreg"] = schedule.maxnreg
    with device_context(x_q.device):
        trellis_moe_dp4a_w8a8_gemv_kernel[grid](
            x_q.view(-1).view(torch.uint32),
            x_scales.view(-1),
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
            block_m=schedule.block_m,
            block_k=schedule.block_k,
            block_size=block_size,
            rows_per_warp=schedule.rows_per_warp,
            num_warps_cfg=schedule.num_warps,
            batched=batched,
            has_slot_map=False if batched else routing.has_slot_map,
            per_expert_input=per_expert_input,
            is_splitk=is_splitk,
            write_raw_int32=write_raw_int32,
            bucket_block_m=bucket_block_m,
            has_slot_stride=has_slot_stride,
            **launch_opts,
        )


def compile_moe_w8a8_gemv(
    target: GPUTarget,
    *,
    schedule: NvidiaMoeW8A8GemvSchedule,
    block_size: int,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    write_raw_int32: bool,
    bucket_block_m: int = _schedule.BATCH_BLOCK_M,
    has_slot_stride: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV kernel offline."""
    out_ty = "*i32" if write_raw_int32 else TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    signature: dict[str, str] = {
        "x_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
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
        "block_m": schedule.block_m,
        "block_k": schedule.block_k,
        "block_size": block_size,
        "rows_per_warp": schedule.rows_per_warp,
        "num_warps_cfg": schedule.num_warps,
        "batched": batched,
        "has_slot_map": False if batched else has_slot_map,
        "per_expert_input": per_expert_input,
        "is_splitk": is_splitk,
        "write_raw_int32": write_raw_int32,
        "bucket_block_m": bucket_block_m,
        "has_slot_stride": has_slot_stride,
    }
    attrs = {
        (trellis_moe_dp4a_w8a8_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    compile_opts: dict[str, int] = {"num_warps": schedule.num_warps}
    if schedule.maxnreg is not None:
        compile_opts["maxnreg"] = schedule.maxnreg
    return compile_fn(
        GluonASTSource(
            trellis_moe_dp4a_w8a8_gemv_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        compile_opts,
    )


__all__ = [
    "compile_moe_w8a8_gemv",
    "launch_trellis_w8a8_proj",
    "trellis_moe_dp4a_w8a8_gemv_kernel",
]
