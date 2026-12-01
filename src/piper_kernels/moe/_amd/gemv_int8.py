"""RDNA4 fused INT8 (``v_sad_u8`` + magic-float pack + ``v_dot4_i32_i8``) W8A8 MoE GEMV."""

# Triton JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.trellis._amd.gemv_int8 import int8_dot4_gemv_accumulate_k_blocks
from piper_kernels.trellis._layout import TrellisLayout, default_layout_for_block_size

from .. import _schedule
from .._routing_triton import ChunkRouting, _resolve_slot, _unpack_2d_tile_pid, moe_2d_tile_grid
from .._trellis_triton import _trellis_slot_row_step, _trellis_slot_second_row
from .policy import Rdna4MoeInt8GemvSchedule

_BATCH_BLOCK_M_TL = tl.constexpr(_schedule.BATCH_BLOCK_M)


@triton.jit
def _store_moe_int8_row(
    acc,
    x_scale_ptr,
    row_scale_ptr,
    output_ptr,
    slot,
    m_idx,
    safe_pair,
    pair_valid,
    pid_k,
    pid_n,
    n_valid,
    num_pairs,
    out_features,
    is_splitk: tl.constexpr,
):
    """Finalize one MoE output scalar for ``(safe_pair, pid_n)`` or store Split-K INT32 partial."""
    total_i32 = tl.sum(acc, axis=0)
    valid = n_valid & pair_valid
    if is_splitk:
        partial_off = (
            pid_k.to(tl.int64) * num_pairs.to(tl.int64) + safe_pair
        ) * out_features + pid_n
        tl.store(output_ptr + partial_off, total_i32, mask=valid)
    else:
        xs = tl.load(x_scale_ptr + m_idx, mask=pair_valid, other=0.0).to(tl.float32)
        rs = tl.load(row_scale_ptr + slot * out_features + pid_n, mask=n_valid, other=0.0).to(
            tl.float32
        )
        val = (total_i32.to(tl.float32) * xs) * rs
        tl.store(
            output_ptr + safe_pair * out_features + pid_n,
            val.to(output_ptr.dtype.element_ty),
            mask=valid,
        )


@triton.jit(
    do_not_specialize=[
        "out_features",
        "blocks_per_row",
        "bitstreams_bytes",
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
    exact_pow2: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    batched: tl.constexpr,
    has_slot_map: tl.constexpr,
    per_expert_input: tl.constexpr,
    is_splitk: tl.constexpr,
    variable_rows: tl.constexpr,
    has_slot_offsets: tl.constexpr,
    needs_w2: tl.constexpr,
    has_tail_bytes: tl.constexpr,
    unroll_k: tl.constexpr,
):
    """Fused RDNA4 INT8 ``v_dot4_i32_i8`` Split-K W8A8 GEMV for ``m1`` and ``batched`` MoE."""
    tl.static_assert((block_m >= 1) & (block_m <= 8))
    tl.static_assert((block_n == 1) | (block_n == 2))

    n_tiles = tl.cdiv(out_features, block_n)
    pid_n_tile, pid_tile = _unpack_2d_tile_pid(n_tiles)
    if pid_tile >= grid_tiles:
        return
    pid_k = tl.program_id(2) if is_splitk else tl.full((), 0, tl.int32)
    n0 = pid_n_tile * block_n
    n0_in = n0 < out_features
    n0_safe = tl.minimum(n0, out_features - 1)

    zero_i64 = tl.full((), 0, tl.int64)
    if batched:
        sub_tiles: tl.constexpr = _BATCH_BLOCK_M_TL // block_m
        bucket_idx = pid_tile // sub_tiles
        sub_idx = pid_tile - bucket_idx * sub_tiles
        slot = tl.load(tile_slots_ptr + bucket_idx).to(tl.int64)
        if slot < 0:
            return
        pair_base = bucket_idx.to(tl.int64) * _BATCH_BLOCK_M_TL + sub_idx * block_m
        p0 = tl.load(tile_pair_ids_ptr + pair_base).to(tl.int64)
        v0 = p0 >= 0
        p1 = tl.load(tile_pair_ids_ptr + pair_base + 1).to(tl.int64) if block_m >= 2 else zero_i64
        v1 = (p1 >= 0) if block_m >= 2 else False
        p2 = tl.load(tile_pair_ids_ptr + pair_base + 2).to(tl.int64) if block_m >= 3 else zero_i64
        v2 = (p2 >= 0) if block_m >= 3 else False
        p3 = tl.load(tile_pair_ids_ptr + pair_base + 3).to(tl.int64) if block_m >= 4 else zero_i64
        v3 = (p3 >= 0) if block_m >= 4 else False
        p4 = tl.load(tile_pair_ids_ptr + pair_base + 4).to(tl.int64) if block_m >= 5 else zero_i64
        v4 = (p4 >= 0) if block_m >= 5 else False
        p5 = tl.load(tile_pair_ids_ptr + pair_base + 5).to(tl.int64) if block_m >= 6 else zero_i64
        v5 = (p5 >= 0) if block_m >= 6 else False
        p6 = tl.load(tile_pair_ids_ptr + pair_base + 6).to(tl.int64) if block_m >= 7 else zero_i64
        v6 = (p6 >= 0) if block_m >= 7 else False
        p7 = tl.load(tile_pair_ids_ptr + pair_base + 7).to(tl.int64) if block_m >= 8 else zero_i64
        v7 = (p7 >= 0) if block_m >= 8 else False
        if not (v0 | v1 | v2 | v3 | v4 | v5 | v6 | v7):
            return
        sp0 = tl.where(v0, p0, 0)
        sp1 = tl.where(v1, p1, 0)
        sp2 = tl.where(v2, p2, 0)
        sp3 = tl.where(v3, p3, 0)
        sp4 = tl.where(v4, p4, 0)
        sp5 = tl.where(v5, p5, 0)
        sp6 = tl.where(v6, p6, 0)
        sp7 = tl.where(v7, p7, 0)
        m0 = sp0 if per_expert_input else (sp0 // top_k)
        m1 = tl.where(v1, sp1 if per_expert_input else (sp1 // top_k), m0)
        m2 = tl.where(v2, sp2 if per_expert_input else (sp2 // top_k), m0)
        m3 = tl.where(v3, sp3 if per_expert_input else (sp3 // top_k), m0)
        m4 = tl.where(v4, sp4 if per_expert_input else (sp4 // top_k), m0)
        m5 = tl.where(v5, sp5 if per_expert_input else (sp5 // top_k), m0)
        m6 = tl.where(v6, sp6 if per_expert_input else (sp6 // top_k), m0)
        m7 = tl.where(v7, sp7 if per_expert_input else (sp7 // top_k), m0)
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
        sp0 = pid_tile.to(tl.int64)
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

    num_groups: tl.constexpr = tile_steps // 4
    first_step = tl.arange(0, num_groups) * 4
    denom = tile_steps if exact_pow2 else block_size

    row_blk0, row_base0, width64_0, limit_bytes, sb0_0, sb0_1, sb0_2, sb0_3, fb0, ne0_raw = (
        _trellis_slot_row_step(
            row_offsets_ptr, slot_offsets_ptr, slot, n0_safe,
            out_features, blocks_per_row, bitstreams_bytes, denom, block_size, first_step,
            step_bits, num_wide_steps, bytes_per_block, slot_bytes, variable_rows=variable_rows,
            has_slot_offsets=has_slot_offsets, exact_pow2=exact_pow2,
        )
    )  # fmt: skip
    ne0 = ne0_raw & n0_in

    if block_n == 2:
        n1_in = (n0 + 1) < out_features
        n1 = tl.minimum(n0 + 1, out_features - 1)
        row_blk1, row_base1, width64_1, sb1_0, sb1_1, sb1_2, sb1_3, _, ne1 = (
            _trellis_slot_second_row(
                row_offsets_ptr, slot_offsets_ptr, slot, n1,
                n1_in, out_features, blocks_per_row, bitstreams_bytes, denom, block_size,
                first_step, step_bits, num_wide_steps, bytes_per_block, slot_bytes, width64_0,
                sb0_0, sb0_1, sb0_2, sb0_3, fb0, variable_rows=variable_rows,
                has_slot_offsets=has_slot_offsets, exact_pow2=exact_pow2,
            )
        )  # fmt: skip
    else:
        n1_in = False
        n1 = n0_safe
        row_blk1, row_base1, width64_1 = row_blk0, row_base0, width64_0
        sb1_0, sb1_1, sb1_2, sb1_3 = sb0_0, sb0_1, sb0_2, sb0_3
        ne1 = False

    word_aligned_rows: tl.constexpr = not has_tail_bytes  # pyright: ignore[reportAssignmentType]
    bs_u32_ptr = bitstreams_ptr.to(tl.pointer_type(tl.uint32))
    (
        a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
        a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
    ) = int8_dot4_gemv_accumulate_k_blocks(
        xq_u32_ptr,
        bs_u32_ptr,
        bitstreams_ptr,
        block_scales_ptr,
        row_blk0,
        row_base0,
        width64_0,
        sb0_0,
        sb0_1,
        sb0_2,
        sb0_3,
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
        block_size,
        split_k,
        row_blk1=row_blk1,
        row_base1=row_base1,
        width64_1=width64_1,
        sb1_0=sb1_0,
        sb1_1=sb1_1,
        sb1_2=sb1_2,
        sb1_3=sb1_3,
        non_empty1=ne1,
        tile_steps=tile_steps,
        exact_pow2=exact_pow2,
        block_m=block_m,
        block_n=block_n,
        variable_rows=variable_rows,
        word_aligned_rows=word_aligned_rows,
        needs_w2=needs_w2,
        has_tail_bytes=has_tail_bytes,
        is_splitk=is_splitk,
        unroll_k=unroll_k,
    )  # fmt: skip

    for mi in tl.static_range(block_m):
        acc0 = (
            a0_0 if mi == 0 else a0_1 if mi == 1 else a0_2 if mi == 2 else a0_3 if mi == 3 else
            a0_4 if mi == 4 else a0_5 if mi == 5 else a0_6 if mi == 6 else a0_7
        )  # fmt: skip
        m_i = (
            m0 if mi == 0 else m1 if mi == 1 else m2 if mi == 2 else m3 if mi == 3 else
            m4 if mi == 4 else m5 if mi == 5 else m6 if mi == 6 else m7
        )  # fmt: skip
        sp_i = (
            sp0 if mi == 0 else sp1 if mi == 1 else sp2 if mi == 2 else sp3 if mi == 3 else
            sp4 if mi == 4 else sp5 if mi == 5 else sp6 if mi == 6 else sp7
        )  # fmt: skip
        v_i = (
            v0 if mi == 0 else v1 if mi == 1 else v2 if mi == 2 else v3 if mi == 3 else
            v4 if mi == 4 else v5 if mi == 5 else v6 if mi == 6 else v7
        )  # fmt: skip
        _store_moe_int8_row(
            acc0, x_scale_ptr, row_scale_ptr, output_ptr, slot, m_i, sp_i, v_i, pid_k, n0_safe,
            n0_in, num_pairs, out_features, is_splitk=is_splitk,
        )  # fmt: skip
        if block_n == 2:
            acc1 = (
                a1_0 if mi == 0 else a1_1 if mi == 1 else a1_2 if mi == 2 else a1_3 if mi == 3 else
                a1_4 if mi == 4 else a1_5 if mi == 5 else a1_6 if mi == 6 else a1_7
            )  # fmt: skip
            _store_moe_int8_row(
                acc1, x_scale_ptr, row_scale_ptr, output_ptr, slot, m_i, sp_i, v_i, pid_k, n1,
                n1_in, num_pairs, out_features, is_splitk=is_splitk,
            )  # fmt: skip


def launch_trellis_int8_proj(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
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
    num_slots: int,
    split_k: int,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    schedule: Rdna4MoeInt8GemvSchedule,
) -> None:
    """Launch the RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 MoE GEMV kernel."""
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
        row_offsets_arg = row_offsets.contiguous().view(-1)
        slot_bytes = 0 if has_slot_offsets else qdata.shape[1]
        step_bits = num_wide_steps = bytes_per_block = 0
        needs_w2 = True
    else:
        layout = TrellisLayout.from_storage(block_size, qdata.shape[3])
        row_offsets_arg = None
        slot_bytes = 0
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        bytes_per_block = layout.bytes_per_block
        needs_w2 = layout.block_bits > 5 * layout.block_size

    flat_qdata = qdata.view(-1)
    has_tail_bytes = (qdata.numel() % 4 != 0) or (
        per_slot_2d and (qdata.shape[1] % 4 != 0 or qdata.shape[1] < 8)
    )
    grid = moe_2d_tile_grid(
        triton.cdiv(out_features, schedule.block_n),
        grid_tiles,
        num_warps=schedule.num_warps,
        is_amd_hip=True,
        split_k=split_k,
    )
    with device_context(x_q.device):
        trellis_moe_int8_dot4_gemv_kernel[grid](
            x_q.view(torch.uint32),
            x_scale.reshape(-1),
            flat_qdata,
            block_scales,
            row_scale,
            row_offsets_arg,
            slot_offsets,
            None if batched else routing.topk_ids_flat,
            None if batched else routing.expert_to_slot,
            routing.tile_slots,
            routing.tile_pair_ids,
            output,
            out_features,
            blocks_per_row,
            qdata.numel(),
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
            exact_pow2=exact_pow2,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            batched=batched,
            has_slot_map=False if batched else routing.has_slot_map,
            per_expert_input=per_expert_input,
            is_splitk=is_splitk,
            variable_rows=variable_rows,
            has_slot_offsets=has_slot_offsets,
            needs_w2=needs_w2,
            has_tail_bytes=has_tail_bytes,
            unroll_k=schedule.unroll_k,
            num_warps=schedule.num_warps,
        )


def compile_moe_int8_gemv(
    target: GPUTarget,
    *,
    schedule: Rdna4MoeInt8GemvSchedule,
    block_size: int,
    bytes_per_block: int | None,
    logical_dtype: torch.dtype,
    variable_rows: bool,
    has_slot_offsets: bool,
    has_slot_map: bool,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    has_tail_bytes: bool,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 MoE GEMV kernel offline for ``target``."""
    tile_steps = triton.next_power_of_2(block_size)
    exact_pow2 = block_size == tile_steps
    if variable_rows:
        needs_w2 = True
    else:
        layout = default_layout_for_block_size(block_size, bytes_per_block)
        needs_w2 = layout.block_bits > 5 * layout.block_size

    out_ty = "*i32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    signature: dict[str, str] = {
        "xq_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bitstreams_ptr": "*u8",
        "block_scales_ptr": "*u8",
        "row_scale_ptr": "*fp32",
        **({"row_offsets_ptr": "*i32"} if variable_rows else {}),
        **({"slot_offsets_ptr": "*i64"} if variable_rows and has_slot_offsets else {}),
        **({} if batched else {"topk_ids_ptr": "*i64"}),
        **({"expert_to_slot_ptr": "*i64"} if (not batched and has_slot_map) else {}),
        **({"tile_slots_ptr": "*i32", "tile_pair_ids_ptr": "*i32"} if batched else {}),
        "output_ptr": out_ty,
        "out_features": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "block_size": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "bytes_per_block": "i32",
        "slot_bytes": "i32",
        "num_experts": "i32",
        "num_slots": "i32",
        "num_pairs": "i32",
        "top_k": "i32",
        "grid_tiles": "i32",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({} if variable_rows else {"row_offsets_ptr": None}),
        **({} if (variable_rows and has_slot_offsets) else {"slot_offsets_ptr": None}),
        **({"topk_ids_ptr": None} if batched else {}),
        **({} if (not batched and has_slot_map) else {"expert_to_slot_ptr": None}),
        **({} if batched else {"tile_slots_ptr": None, "tile_pair_ids_ptr": None}),
        "tile_steps": tile_steps,
        "exact_pow2": exact_pow2,
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "batched": batched,
        "has_slot_map": False if batched else has_slot_map,
        "per_expert_input": per_expert_input,
        "is_splitk": is_splitk,
        "variable_rows": variable_rows,
        "has_slot_offsets": has_slot_offsets,
        "needs_w2": needs_w2,
        "has_tail_bytes": has_tail_bytes,
        "unroll_k": schedule.unroll_k,
    }
    attrs = {
        (trellis_moe_int8_dot4_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        ASTSource(
            trellis_moe_int8_dot4_gemv_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        {"num_warps": schedule.num_warps},
    )


__all__ = [
    "compile_moe_int8_gemv",
    "launch_trellis_int8_proj",
    "trellis_moe_int8_dot4_gemv_kernel",
]
