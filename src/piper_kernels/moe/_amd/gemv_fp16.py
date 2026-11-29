"""RDNA4 fused FP16x2 (v_sad_u8 + v_pk_add_f16 + v_dot2_f32_f16) continuous A16 MoE GEMV."""

# Triton JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.primitives import (
    TritonCompileFn,
    default_triton_compile,
    splitk_tile_bounds,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.trellis._amd.isa import (
    decode_fp16x2_pairs_from_3words,
    decode_fp16x2_pairs_packed32,
    dot2_f32_f16,
    dot2_f32_f16_zero,
)
from piper_kernels.trellis._layout import TrellisLayout, default_layout_for_block_size
from piper_kernels.trellis.triton import (
    _decode_words_4,
    compute_row_offsets_2d,
    decode_ue4m4,
)

from .. import _schedule
from .._routing_triton import ChunkRouting, _resolve_slot, _unpack_2d_tile_pid, moe_2d_tile_grid
from .._trellis_triton import (
    _resolve_m1_active_slots,
    _trellis_slot_row_step,
    _trellis_slot_second_row,
)
from .policy import Rdna4MoeFp16GemvSchedule

_BATCH_BLOCK_M_TL = tl.constexpr(_schedule.BATCH_BLOCK_M)


@triton.jit
def _decode_moe_fp16_row_block(
    bs_u32_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    row_blk,
    row_w,
    row_base_bytes,
    b,
    words_per_block,
    width64,
    bitstreams_words,
    limit_bytes,
    rel0,
    d1,
    d2,
    d3,
    first_byte,
    sb0,
    sb1,
    sb2,
    sb3,
    g_valid,
    non_empty,
    exact_pow2: tl.constexpr,
    uniform_aligned: tl.constexpr,
    needs_w2: tl.constexpr,
    has_tail_bytes: tl.constexpr,
):
    """Decode one MoE Trellis block into packed ``fp16x2`` pairs and UE4M4 multiplier."""
    if uniform_aligned:
        idx = row_w + b.to(tl.int64) * words_per_block
        if exact_pow2:
            w0 = tl.load(bs_u32_ptr + idx, eviction_policy="evict_first")
            w1 = tl.load(bs_u32_ptr + idx + 1, eviction_policy="evict_first")
        else:
            w0 = tl.load(bs_u32_ptr + idx, mask=g_valid, other=0, eviction_policy="evict_first")
            w1 = tl.load(bs_u32_ptr + idx + 1, mask=g_valid, other=0, eviction_policy="evict_first")
        sc_u8 = tl.load(bscale_u8_ptr + row_blk + b, eviction_policy="evict_first")
        sc = decode_ue4m4(sc_u8)
        if not needs_w2:
            p01, p23 = decode_fp16x2_pairs_packed32(w0, w1, rel0, d1, d2, d3)
            return p01, p23, sc
        m_w2 = (idx + 2) < bitstreams_words
        if not exact_pow2:
            m_w2 = m_w2 & g_valid
        w2 = tl.load(bs_u32_ptr + idx + 2, mask=m_w2, other=0, eviction_policy="evict_first")
        bit_bias = -((first_byte >> 2) << 5)
    else:
        base_byte = row_base_bytes + b.to(tl.int64) * width64
        decode_valid = non_empty if exact_pow2 else (non_empty & g_valid)
        w0, w1, w2, bit_bias = _decode_words_4(
            bs_u32_ptr,
            bs_u8_ptr,
            base_byte,
            first_byte,
            limit_bytes >> 2,
            limit_bytes,
            decode_valid,
            needs_w2=True,
            has_tail_bytes=has_tail_bytes,
            ptr_aligned=True,
            evict_first=True,
            uniform_aligned=False,
        )
        sc_u8 = tl.load(
            bscale_u8_ptr + row_blk + b,
            mask=non_empty,
            other=0,
            eviction_policy="evict_first",
        )
        sc = tl.where(non_empty, decode_ue4m4(sc_u8), 0.0)
    r0 = (sb0 + bit_bias).to(tl.uint32)
    r1 = (sb1 + bit_bias).to(tl.uint32)
    r2 = (sb2 + bit_bias).to(tl.uint32)
    r3 = (sb3 + bit_bias).to(tl.uint32)
    p01, p23 = decode_fp16x2_pairs_from_3words(w0, w1, w2, r0, r1, r2, r3)
    return p01, p23, sc


@triton.jit
def _load_moe_x_row_block(
    x_u32_ptr,
    x_scale_ptr,
    row_idx,
    b,
    blocks_per_row,
    stride_xm,
    xb_base,
    g_valid,
    exact_pow2: tl.constexpr,
):
    """Load packed ``fp16x2`` activation words and per-block exponent scale."""
    offs_x = row_idx * stride_xm + xb_base
    if exact_pow2:
        x01 = tl.load(x_u32_ptr + offs_x)
        x23 = tl.load(x_u32_ptr + offs_x + 1)
    else:
        x01 = tl.load(x_u32_ptr + offs_x, mask=g_valid, other=0)
        x23 = tl.load(x_u32_ptr + offs_x + 1, mask=g_valid, other=0)
    xsc = tl.load(x_scale_ptr + row_idx * blocks_per_row + b)
    return x01, x23, xsc


@triton.jit
def _store_moe_fp16_row(
    acc,
    row_scale_ptr,
    output_ptr,
    slot,
    safe_pair,
    pair_valid,
    pid_k,
    pid_n,
    n_valid,
    num_pairs,
    out_features,
    is_splitk: tl.constexpr,
):
    """Finalize one MoE output scalar for ``(safe_pair, pid_n)`` or store Split-K partial."""
    total = tl.sum(acc, axis=0)
    valid = n_valid & pair_valid
    if is_splitk:
        partial_off = (
            pid_k.to(tl.int64) * num_pairs.to(tl.int64) + safe_pair
        ) * out_features + pid_n
        tl.store(output_ptr + partial_off, total, mask=valid)
    else:
        rs = tl.load(row_scale_ptr + slot * out_features + pid_n, mask=n_valid, other=0.0).to(
            tl.float32
        )
        tl.store(
            output_ptr + safe_pair * out_features + pid_n,
            (total * rs).to(output_ptr.dtype.element_ty),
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
def trellis_moe_fp16x2_gemv_kernel(
    x_u32_ptr,
    x_scale_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_scale_ptr,
    row_widths_ptr,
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
):
    """Fused RDNA4 FP16x2 continuous A16 Split-K GEMV for ``m1`` and bucketed ``batched`` MoE."""
    tl.static_assert((block_m >= 1) & (block_m <= 4))
    tl.static_assert((block_n == 1) | (block_n == 2))
    tl.static_assert((not variable_rows) | (block_n == 1))

    n_tiles = tl.cdiv(out_features, block_n)
    pid_n_tile, pid_tile = _unpack_2d_tile_pid(n_tiles)
    if pid_tile >= grid_tiles:
        return
    pid_k = tl.program_id(2)
    n0 = pid_n_tile * block_n
    n0_in = n0 < out_features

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
        if not (v0 | v1 | v2 | v3):
            return
        sp0 = tl.where(v0, p0, 0)
        sp1 = tl.where(v1, p1, 0)
        sp2 = tl.where(v2, p2, 0)
        sp3 = tl.where(v3, p3, 0)
        m0 = sp0 if per_expert_input else (sp0 // top_k)
        m1 = tl.where(v1, sp1 if per_expert_input else (sp1 // top_k), m0)
        m2 = tl.where(v2, sp2 if per_expert_input else (sp2 // top_k), m0)
        m3 = tl.where(v3, sp3 if per_expert_input else (sp3 // top_k), m0)
        width_slot_idx = bucket_idx.to(tl.int64)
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
        sp1 = zero_i64
        sp2 = zero_i64
        sp3 = zero_i64
        v1 = False
        v2 = False
        v3 = False
        m0 = sp0 if per_expert_input else zero_i64
        m1 = m0
        m2 = m0
        m3 = m0
        width_slot_idx = sp0

    num_groups: tl.constexpr = tile_steps // 4
    g = tl.arange(0, num_groups)
    first_step = g * 4
    denom = tile_steps if exact_pow2 else block_size

    row_blk0, row_base0, width64_0, limit_bytes, sb0_0, sb0_1, sb0_2, sb0_3, fb0, ne0 = (
        _trellis_slot_row_step(
            row_widths_ptr, row_offsets_ptr, slot_offsets_ptr, slot, width_slot_idx, n0,
            out_features, blocks_per_row, bitstreams_bytes, denom, block_size, first_step,
            step_bits, num_wide_steps, bytes_per_block, slot_bytes, variable_rows=variable_rows,
            has_slot_offsets=has_slot_offsets, exact_pow2=exact_pow2,
        )
    )  # fmt: skip

    if block_n == 2:
        n1_in = (n0 + 1) < out_features
        n1 = tl.minimum(n0 + 1, out_features - 1)
        row_blk1, row_base1, width64_1, sb1_0, sb1_1, sb1_2, sb1_3, fb1, ne1 = (
            _trellis_slot_second_row(
                row_widths_ptr, row_offsets_ptr, slot_offsets_ptr, slot, width_slot_idx, n1,
                n1_in, out_features, blocks_per_row, bitstreams_bytes, denom, block_size,
                first_step, step_bits, num_wide_steps, bytes_per_block, slot_bytes, width64_0,
                sb0_0, sb0_1, sb0_2, sb0_3, fb0, variable_rows=variable_rows,
                has_slot_offsets=has_slot_offsets, exact_pow2=exact_pow2,
            )
        )  # fmt: skip
    else:
        n1_in = False
        n1 = n0
        row_blk1, row_base1, width64_1, sb1_0, sb1_1, sb1_2, sb1_3, fb1, ne1 = (
            row_blk0,
            row_base0,
            width64_0,
            sb0_0,
            sb0_1,
            sb0_2,
            sb0_3,
            fb0,
            False,
        )

    uniform_aligned: tl.constexpr = (  # pyright: ignore[reportAssignmentType]
        (not variable_rows) and (not has_tail_bytes)
    )
    bs_u32_ptr = bitstreams_ptr.to(tl.pointer_type(tl.uint32))
    bitstreams_words = bitstreams_bytes.to(tl.int64) >> 2
    words_per_block = bytes_per_block >> 2

    fw0 = fb0 >> 2
    rel0_0 = (sb0_0 - (fw0 << 5)).to(tl.uint32)
    d0_1 = (sb0_1 - sb0_0).to(tl.uint32)
    d0_2 = (sb0_2 - sb0_0).to(tl.uint32)
    d0_3 = (sb0_3 - sb0_0).to(tl.uint32)
    row0_w = row_blk0 * words_per_block + fw0.to(tl.int64)
    if block_n == 2:
        fw1 = fb1 >> 2
        rel1_0 = (sb1_0 - (fw1 << 5)).to(tl.uint32)
        d1_1 = (sb1_1 - sb1_0).to(tl.uint32)
        d1_2 = (sb1_2 - sb1_0).to(tl.uint32)
        d1_3 = (sb1_3 - sb1_0).to(tl.uint32)
        row1_w = row_blk1 * words_per_block + fw1.to(tl.int64)
    else:
        rel1_0 = rel0_0
        d1_1 = rel0_0
        d1_2 = rel0_0
        d1_3 = rel0_0
        row1_w = row0_w

    g_valid = first_step < block_size
    b_start, b_end = splitk_tile_bounds(blocks_per_row, pid_k, split_k)
    half_bs = block_size >> 1
    stride_xm = blocks_per_row.to(tl.int64) * half_bs

    a0_0 = tl.zeros((num_groups,), dtype=tl.float32)
    a0_1 = tl.zeros((num_groups,), dtype=tl.float32)
    a0_2 = tl.zeros((num_groups,), dtype=tl.float32)
    a0_3 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_0 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_1 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_2 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_3 = tl.zeros((num_groups,), dtype=tl.float32)
    zero_x = tl.zeros((num_groups,), dtype=tl.uint32)
    x01_1 = zero_x
    x23_1 = zero_x
    x01_2 = zero_x
    x23_2 = zero_x
    x01_3 = zero_x
    x23_3 = zero_x
    xsc_1 = 0.0
    xsc_2 = 0.0
    xsc_3 = 0.0

    for b in range(b_start, b_end):
        p01_a, p23_a, sc0 = _decode_moe_fp16_row_block(
            bs_u32_ptr, bitstreams_ptr, block_scales_ptr, row_blk0, row0_w, row_base0, b,
            words_per_block, width64_0, bitstreams_words, limit_bytes, rel0_0, d0_1, d0_2, d0_3,
            fb0, sb0_0, sb0_1, sb0_2, sb0_3, g_valid, ne0, exact_pow2, uniform_aligned,
            needs_w2, has_tail_bytes,
        )  # fmt: skip
        xb_base = tl.full((), b, tl.int64) * half_bs + g * 2
        x01_0, x23_0, xsc_0 = _load_moe_x_row_block(
            x_u32_ptr, x_scale_ptr, m0, b, blocks_per_row, stride_xm, xb_base, g_valid, exact_pow2
        )
        a0_0 += dot2_f32_f16(p23_a, x23_0, dot2_f32_f16_zero(p01_a, x01_0)) * (sc0 * xsc_0)

        if block_m >= 2:
            x01_1, x23_1, xsc_1 = _load_moe_x_row_block(
                x_u32_ptr,
                x_scale_ptr,
                m1,
                b,
                blocks_per_row,
                stride_xm,
                xb_base,
                g_valid,
                exact_pow2,
            )
            a0_1 += dot2_f32_f16(p23_a, x23_1, dot2_f32_f16_zero(p01_a, x01_1)) * (sc0 * xsc_1)
        if block_m >= 3:
            x01_2, x23_2, xsc_2 = _load_moe_x_row_block(
                x_u32_ptr,
                x_scale_ptr,
                m2,
                b,
                blocks_per_row,
                stride_xm,
                xb_base,
                g_valid,
                exact_pow2,
            )
            a0_2 += dot2_f32_f16(p23_a, x23_2, dot2_f32_f16_zero(p01_a, x01_2)) * (sc0 * xsc_2)
        if block_m >= 4:
            x01_3, x23_3, xsc_3 = _load_moe_x_row_block(
                x_u32_ptr,
                x_scale_ptr,
                m3,
                b,
                blocks_per_row,
                stride_xm,
                xb_base,
                g_valid,
                exact_pow2,
            )
            a0_3 += dot2_f32_f16(p23_a, x23_3, dot2_f32_f16_zero(p01_a, x01_3)) * (sc0 * xsc_3)

        if block_n == 2:
            p01_b, p23_b, sc1 = _decode_moe_fp16_row_block(
                bs_u32_ptr, bitstreams_ptr, block_scales_ptr, row_blk1, row1_w, row_base1, b,
                words_per_block, width64_1, bitstreams_words, limit_bytes, rel1_0, d1_1, d1_2, d1_3,
                fb1, sb1_0, sb1_1, sb1_2, sb1_3, g_valid, ne1, exact_pow2, uniform_aligned,
                needs_w2, has_tail_bytes,
            )  # fmt: skip
            a1_0 += dot2_f32_f16(p23_b, x23_0, dot2_f32_f16_zero(p01_b, x01_0)) * (sc1 * xsc_0)
            if block_m >= 2:
                a1_1 += dot2_f32_f16(p23_b, x23_1, dot2_f32_f16_zero(p01_b, x01_1)) * (sc1 * xsc_1)
            if block_m >= 3:
                a1_2 += dot2_f32_f16(p23_b, x23_2, dot2_f32_f16_zero(p01_b, x01_2)) * (sc1 * xsc_2)
            if block_m >= 4:
                a1_3 += dot2_f32_f16(p23_b, x23_3, dot2_f32_f16_zero(p01_b, x01_3)) * (sc1 * xsc_3)

    _store_moe_fp16_row(
        a0_0, row_scale_ptr, output_ptr, slot, sp0, v0, pid_k, n0, n0_in, num_pairs,
        out_features, is_splitk=is_splitk,
    )  # fmt: skip
    if block_m >= 2:
        _store_moe_fp16_row(
            a0_1, row_scale_ptr, output_ptr, slot, sp1, v1, pid_k, n0, n0_in, num_pairs,
            out_features, is_splitk=is_splitk,
        )  # fmt: skip
    if block_m >= 3:
        _store_moe_fp16_row(
            a0_2, row_scale_ptr, output_ptr, slot, sp2, v2, pid_k, n0, n0_in, num_pairs,
            out_features, is_splitk=is_splitk,
        )  # fmt: skip
    if block_m >= 4:
        _store_moe_fp16_row(
            a0_3, row_scale_ptr, output_ptr, slot, sp3, v3, pid_k, n0, n0_in, num_pairs,
            out_features, is_splitk=is_splitk,
        )  # fmt: skip

    if block_n == 2:
        _store_moe_fp16_row(
            a1_0, row_scale_ptr, output_ptr, slot, sp0, v0, pid_k, n1, n1_in, num_pairs,
            out_features, is_splitk=is_splitk,
        )  # fmt: skip
        if block_m >= 2:
            _store_moe_fp16_row(
                a1_1, row_scale_ptr, output_ptr, slot, sp1, v1, pid_k, n1, n1_in, num_pairs,
                out_features, is_splitk=is_splitk,
            )  # fmt: skip
        if block_m >= 3:
            _store_moe_fp16_row(
                a1_2, row_scale_ptr, output_ptr, slot, sp2, v2, pid_k, n1, n1_in, num_pairs,
                out_features, is_splitk=is_splitk,
            )  # fmt: skip
        if block_m >= 4:
            _store_moe_fp16_row(
                a1_3, row_scale_ptr, output_ptr, slot, sp3, v3, pid_k, n1, n1_in, num_pairs,
                out_features, is_splitk=is_splitk,
            )  # fmt: skip


def launch_trellis_fp16_proj(
    x_f16: torch.Tensor,
    x_scales: torch.Tensor,
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_widths: torch.Tensor | None,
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
    schedule: Rdna4MoeFp16GemvSchedule,
) -> None:
    """Launch the RDNA4 FP16x2 continuous A16 MoE GEMV kernel."""
    blocks_per_row = block_scales.shape[2]
    tile_steps = triton.next_power_of_2(block_size)
    exact_pow2 = block_size == tile_steps
    variable_rows = row_widths is not None
    has_slot_offsets = slot_offsets is not None

    if batched:
        assert routing.tile_slots is not None
        assert routing.tile_pair_ids is not None
        sub_tiles = _schedule.BATCH_BLOCK_M // schedule.block_m
        grid_tiles = routing.tile_slots.shape[0] * sub_tiles
        active_slots = (
            routing.tile_slots.clamp(0, num_slots - 1).to(torch.int64) if variable_rows else None
        )
    else:
        grid_tiles = routing.top_k
        active_slots = (
            _resolve_m1_active_slots(routing.topk_ids_flat, routing.expert_to_slot, num_slots)
            if variable_rows
            else None
        )

    per_slot_2d = variable_rows and not has_slot_offsets
    if variable_rows:
        assert row_widths is not None
        assert active_slots is not None
        active_widths = row_widths.index_select(0, active_slots).contiguous()
        active_offsets = compute_row_offsets_2d(active_widths, dtype=torch.int32)
        slot_bytes = 0 if has_slot_offsets else qdata.shape[1]
        step_bits = num_wide_steps = bytes_per_block = 0
        needs_w2 = True
    else:
        layout = TrellisLayout.from_storage(block_size, qdata.shape[3])
        active_widths = active_offsets = None
        slot_bytes = 0
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        bytes_per_block = layout.bytes_per_block
        needs_w2 = layout.block_bits > 5 * layout.block_size

    flat_qdata = qdata.view(-1)
    has_tail_bytes = per_slot_2d or (qdata.numel() % 4 != 0)
    grid = moe_2d_tile_grid(
        triton.cdiv(out_features, schedule.block_n),
        grid_tiles,
        num_warps=schedule.num_warps,
        is_amd_hip=True,
        split_k=split_k,
    )
    with device_context(x_f16.device):
        trellis_moe_fp16x2_gemv_kernel[grid](
            x_f16.view(torch.uint32),
            x_scales.view(-1),
            flat_qdata,
            block_scales,
            row_scale,
            active_widths,
            active_offsets,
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
            num_warps=schedule.num_warps,
        )


def compile_moe_fp16_gemv(
    target: GPUTarget,
    *,
    schedule: Rdna4MoeFp16GemvSchedule,
    block_size: int,
    bytes_per_block: int | None,
    variable_rows: bool,
    has_slot_offsets: bool,
    has_slot_map: bool,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    has_tail_bytes: bool,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 FP16x2 A16 MoE GEMV kernel offline for ``target``."""
    tile_steps = triton.next_power_of_2(block_size)
    exact_pow2 = block_size == tile_steps
    if variable_rows:
        needs_w2 = True
    else:
        layout = default_layout_for_block_size(block_size, bytes_per_block)
        needs_w2 = layout.block_bits > 5 * layout.block_size

    signature: dict[str, str] = {
        "x_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bitstreams_ptr": "*u8",
        "block_scales_ptr": "*u8",
        "row_scale_ptr": "*fp32",
        **({"row_widths_ptr": "*u8", "row_offsets_ptr": "*i32"} if variable_rows else {}),
        **({"slot_offsets_ptr": "*i64"} if variable_rows and has_slot_offsets else {}),
        **({} if batched else {"topk_ids_ptr": "*i64"}),
        **({"expert_to_slot_ptr": "*i64"} if (not batched and has_slot_map) else {}),
        **({"tile_slots_ptr": "*i32", "tile_pair_ids_ptr": "*i32"} if batched else {}),
        "output_ptr": "*fp32",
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
        **({} if variable_rows else {"row_widths_ptr": None, "row_offsets_ptr": None}),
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
    }
    attrs = {
        (trellis_moe_fp16x2_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        ASTSource(
            trellis_moe_fp16x2_gemv_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        {"num_warps": schedule.num_warps},
    )


__all__ = [
    "compile_moe_fp16_gemv",
    "launch_trellis_fp16_proj",
    "trellis_moe_fp16x2_gemv_kernel",
]
