"""NVIDIA SM80+ Gluon ``dp4a`` W8A8 MoE GEMV kernels and offline compilers (Trellis v4)."""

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
from triton.experimental.gluon import language as gl

from piper_kernels._input_activations import ActivationSpec
from piper_kernels._input_activations.gluon import (
    LOGICAL_DTYPE_KINDS,
    round_logical_dtype,
    swiglu,
)
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
    gluon_gdc_launch_dependents,
    gluon_gdc_wait,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights.trellis._nvidia import gluon_w8a8_launch_opts
from piper_kernels.weights.trellis._nvidia.gemv_w8a8 import dp4a_w8a8_gemv_accumulate
from piper_kernels.weights.trellis._nvidia.isa import gluon_decode_row_bounds

from .._gluon_common import (
    MAX_GRID_Y,
    _gluon_resolve_slot,
    _gluon_unpack_2d_tile_pid,
    _weighted_mul_f32,
    compile_gluon_kernel,
    opt_ptr,
)
from .._routing_triton import ChunkRouting, moe_2d_tile_grid
from .policy import (
    FUSED_DOWN_ROWS_PER_WARP,
    FUSED_DOWN_WARPS_K,
    FUSED_UP_SWIGLU_WARPS,
    NvidiaMoeW8A8GemvSchedule,
)

_FUSED_UP_SWIGLU_WARPS_GL = gl.constexpr(FUSED_UP_SWIGLU_WARPS)
_FUSED_DOWN_WARPS_K_GL = gl.constexpr(FUSED_DOWN_WARPS_K)
_FUSED_DOWN_ROWS_PER_WARP_GL = gl.constexpr(FUSED_DOWN_ROWS_PER_WARP)


def _slot_strides(
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor,
) -> tuple[int, int, int, bool]:
    """Return ``(bscale, rscale, roff)`` slot strides and whether any metadata tensor is strided."""
    has_slot_stride = (
        not block_scales.is_contiguous()
        or not row_scale.is_contiguous()
        or not row_offsets.is_contiguous()
    )
    return block_scales.stride(0), row_scale.stride(0), row_offsets.stride(0), has_slot_stride


@gluon.jit
def _decode_trellis_slot(
    bs_ptr,
    b_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    slot,
    slot_ok,
    rn_safe,
    n_mask,
    out_features,
    blocks_per_row,
    bitstreams_bytes,
    bscale_slot_stride,
    roff_slot_stride,
    block_size: gl.constexpr,
    has_slot_stride: gl.constexpr,
    per_warp_slot: gl.constexpr,
):
    """Validate slot bitstream offset and decode Trellis row bounds and block-scale pointers."""
    out_i64 = out_features.to(gl.int64)
    bpr_i64 = blocks_per_row.to(gl.int64)
    bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))

    min_slot_bytes: gl.constexpr = 8 if block_size == 256 else 4
    slot_align_mask: gl.constexpr = 7 if block_size == 256 else 3
    raw_slot_base = gl.load(slot_offsets_ptr + slot).to(gl.int64)
    valid_slot = (
        slot_ok
        & (raw_slot_base >= 0)
        & (raw_slot_base <= bitstreams_bytes - min_slot_bytes)
        & ((raw_slot_base & slot_align_mask) == 0)
    )
    safe_slot_base = gl.where(valid_slot, raw_slot_base, 0)
    slot_avail_bytes = gl.where(valid_slot, bitstreams_bytes - safe_slot_base, 0)
    slot_words = safe_slot_base >> 2
    slot_bs_u32_ptr = bs_u32_ptr + (slot_words[:, None] if per_warp_slot else slot_words)

    slot_off_base = slot * roff_slot_stride if has_slot_stride else slot * (out_i64 + 1)
    row_mask = n_mask & valid_slot if per_warp_slot else n_mask
    eff_step_bits, row_safe_1d, row_safe_2d, row_wb, wpb = gluon_decode_row_bounds(
        row_offsets_ptr + slot_off_base,
        rn_safe,
        row_mask,
        blocks_per_row,
        slot_avail_bytes,
        block_size=block_size,
    )
    slot_bscale_off = slot * bscale_slot_stride if has_slot_stride else slot * out_i64 * bpr_i64
    if per_warp_slot:
        slot_b_scale_ptr = b_scale_ptr
        row_bscale_base = slot_bscale_off + rn_safe.to(gl.int64) * bpr_i64
    else:
        slot_b_scale_ptr = b_scale_ptr + slot_bscale_off
        row_bscale_base = rn_safe.to(gl.int64) * blocks_per_row
    return (
        slot_bs_u32_ptr,
        slot_b_scale_ptr,
        row_bscale_base,
        eff_step_bits,
        row_safe_1d,
        row_safe_2d,
        row_wb,
        wpb,
    )


@gluon.jit
def _load_tile_lane_i32(
    tile_pair_ids_ptr,
    pair_base,
    lane: gl.constexpr,
    m0,
    top_k,
    per_expert_input: gl.constexpr,
    enabled: gl.constexpr,
):
    """Load one batched tile lane ``(pair_id, valid, input_row_idx)`` in 32-bit integers."""
    if not enabled:
        return gl.full((), 0, gl.int32), False, m0
    p = gl.load(tile_pair_ids_ptr + pair_base + lane)
    v = p >= 0
    safe_p = gl.where(v, p, 0)
    m = gl.where(v, safe_p if per_expert_input else (safe_p // top_k), m0)
    return safe_p, v, m


@gluon.jit
def _store_moe_w8a8_row(
    acc_2d,
    rs,
    x_scale_ptr,
    m_idx,
    output_ptr,
    safe_pair,
    pid_k,
    rn,
    n_mask,
    num_pairs,
    out_features,
    write_raw_int32: gl.constexpr,
):
    """Reduce one MoE output row vector across warp lanes and store raw ``int32`` or scaled."""
    acc_1d = gl.sum(acc_2d, axis=1)
    pair_i64 = safe_pair.to(gl.int64)
    if write_raw_int32:
        partial_off = (pid_k.to(gl.int64) * num_pairs.to(gl.int64) + pair_i64) * out_features.to(
            gl.int64
        ) + rn.to(gl.int64)
        gl.store(output_ptr + partial_off, acc_1d, mask=n_mask)
    else:
        a_sc = gl.load(x_scale_ptr + m_idx.to(gl.int64))
        out_val = (acc_1d.to(gl.float32) * a_sc) * rs
        out_off = pair_i64 * out_features.to(gl.int64) + rn.to(gl.int64)
        gl.store(output_ptr + out_off, out_val.to(output_ptr.dtype.element_ty), mask=n_mask)


@gluon.jit
def _run_moe_w8a8_gemv_branch(
    slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr, x_scale_ptr, r_scale_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, eff_step_bits, zero_b,
    slot, output_ptr, pid_k, rn, n_mask, num_pairs, out_features, rscale_slot_stride,
    b_start, b_end, k_u32_stride,
    p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3,
    b_layout: gl.constexpr,
    block_n: gl.constexpr,
    block_size: gl.constexpr,
    active_m: gl.constexpr,
    is_splitk: gl.constexpr,
    write_raw_int32: gl.constexpr,
    has_slot_stride: gl.constexpr,
    wait_before_x: gl.constexpr,
    pdl_launch_dependents: gl.constexpr,
    split_bs_pair: gl.constexpr = False,
):  # fmt: skip
    """Accumulate ``active_m`` rows of one Trellis slot and store all valid outputs."""
    k_u32: gl.constexpr = 32
    zero_i64 = gl.full((), 0, gl.int64)
    acc0 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout)
    acc1 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if active_m >= 2 else acc0
    acc2 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if active_m >= 3 else acc0
    acc3 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if active_m >= 4 else acc0

    if (not is_splitk) or (b_start < b_end):
        acc0, acc1, acc2, acc3, _, _, _, _ = dp4a_w8a8_gemv_accumulate(
            acc0, acc1, acc2, acc3, acc0, acc0, acc0, acc0,
            slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32,
            eff_step_bits, zero_b,
            m0.to(gl.int64) * k_u32_stride,
            m1.to(gl.int64) * k_u32_stride if active_m >= 2 else zero_i64,
            m2.to(gl.int64) * k_u32_stride if active_m >= 3 else zero_i64,
            m3.to(gl.int64) * k_u32_stride if active_m >= 4 else zero_i64,
            zero_i64, zero_i64, zero_i64, zero_i64,
            b_start, b_end,
            block_size=block_size,
            block_m=active_m,
            pdl_wait=wait_before_x,
            split_bs_pair=split_bs_pair,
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
    gluon_gdc_launch_dependents(pdl_launch_dependents)
    _store_moe_w8a8_row(
        acc0, rs, x_scale_ptr, m0, output_ptr, p0, pid_k, rn, n_mask, num_pairs,
        out_features, write_raw_int32=write_raw_int32,
    )  # fmt: skip
    if active_m >= 2 and v1:
        _store_moe_w8a8_row(
            acc1, rs, x_scale_ptr, m1, output_ptr, p1, pid_k, rn, n_mask, num_pairs,
            out_features, write_raw_int32=write_raw_int32,
        )  # fmt: skip
    if active_m >= 3 and v2:
        _store_moe_w8a8_row(
            acc2, rs, x_scale_ptr, m2, output_ptr, p2, pid_k, rn, n_mask, num_pairs,
            out_features, write_raw_int32=write_raw_int32,
        )  # fmt: skip
    if active_m >= 4 and v3:
        _store_moe_w8a8_row(
            acc3, rs, x_scale_ptr, m3, output_ptr, p3, pid_k, rn, n_mask, num_pairs,
            out_features, write_raw_int32=write_raw_int32,
        )  # fmt: skip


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
    has_slot_stride: gl.constexpr = False,
    pdl_wait: gl.constexpr = False,
    pdl_launch_dependents: gl.constexpr = False,
):
    """Fused SM80+ zero-SMEM Gluon ``dp4a`` W8A8 Split-K GEMV for ``m1`` and ``batched`` MoE."""
    gl.static_assert((block_size == 64) | (block_size == 128) | (block_size == 256))
    gl.static_assert(block_k == 128)
    gl.static_assert((block_m >= 1) & (block_m <= 4))

    block_u32: gl.constexpr = block_size // 4
    k_u32: gl.constexpr = 32
    block_n: gl.constexpr = rows_per_warp * num_warps_cfg
    wait_before_bucket: gl.constexpr = pdl_wait and batched and (not per_expert_input)
    wait_before_x: gl.constexpr = pdl_wait and (not wait_before_bucket)

    n_tiles = (out_features + block_n - 1) // block_n
    pid_n_tile, pid_tile = _gluon_unpack_2d_tile_pid(n_tiles)
    if pid_tile >= grid_tiles:
        return
    pid_k = gl.program_id(2) if is_splitk else 0

    zero_i32 = gl.full((), 0, gl.int32)
    if batched:
        gluon_gdc_wait(wait_before_bucket)
        slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
        if slot < 0:
            return
        pair_base = pid_tile.to(gl.int64) * block_m
        p0 = gl.load(tile_pair_ids_ptr + pair_base)
        if p0 < 0:
            return
        m0 = p0 if per_expert_input else (p0 // top_k)
        p1, v1, m1 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 1, m0, top_k, per_expert_input, block_m >= 2
        )
        p2, v2, m2 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 2, m0, top_k, per_expert_input, block_m >= 3
        )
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
        pair_base = gl.full((), 0, gl.int64)
        p0 = pid_tile
        p1, p2 = zero_i32, zero_i32
        v1, v2 = False, False
        m0 = p0 if per_expert_input else zero_i32
        m1, m2 = m0, m0

    b_per_split = (blocks_per_row + split_k - 1) // split_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else zero_i32
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row

    b_layout: gl.constexpr = gl.BlockedLayout(
        [rows_per_warp, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0]
    )
    g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_layout))
    rn = pid_n_tile * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_layout))
    n_mask = rn < out_features
    rn_safe = gl.minimum(rn, out_features - 1)
    zero_b = gl.zeros([block_n, k_u32], gl.uint32, layout=b_layout)
    k_u32_stride = blocks_per_row.to(gl.int64) * block_u32

    (
        slot_bs_u32_ptr,
        slot_b_scale_ptr,
        row_bscale_base,
        eff_step_bits,
        row_safe_1d,
        row_safe_2d,
        row_wb,
        wpb,
    ) = _decode_trellis_slot(
        bs_ptr,
        b_scale_ptr,
        row_offsets_ptr,
        slot_offsets_ptr,
        slot,
        True,
        rn_safe,
        n_mask,
        out_features,
        blocks_per_row,
        bitstreams_bytes,
        bscale_slot_stride,
        roff_slot_stride,
        block_size=block_size,
        has_slot_stride=has_slot_stride,
        per_warp_slot=False,
    )

    # Zero runtime branches for M=1, bm=2, and Split-K; one uniform 2-vs-4 branch for non-Split-K
    # bm=4 so 1-2 token tiles halve activation reads while 3-4 token tiles amortize weights across
    # 4 tokens (skipping 2-vs-4 under Split-K avoids register pressure on SM86/89/90).
    if (not batched) or (block_m == 1):
        _run_moe_w8a8_gemv_branch(
            slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr, x_scale_ptr, r_scale_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, eff_step_bits, zero_b,
            slot, output_ptr, pid_k, rn, n_mask, num_pairs, out_features, rscale_slot_stride,
            b_start, b_end, k_u32_stride,
            p0, zero_i32, zero_i32, zero_i32, m0, m0, m0, m0, False, False, False,
            b_layout=b_layout, block_n=block_n, block_size=block_size, active_m=1,
            is_splitk=is_splitk, write_raw_int32=write_raw_int32,
            has_slot_stride=has_slot_stride, wait_before_x=wait_before_x,
            pdl_launch_dependents=pdl_launch_dependents,
        )  # fmt: skip
    elif (block_m == 2) or ((not is_splitk) and (not v2)):
        _run_moe_w8a8_gemv_branch(
            slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr, x_scale_ptr, r_scale_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, eff_step_bits, zero_b,
            slot, output_ptr, pid_k, rn, n_mask, num_pairs, out_features, rscale_slot_stride,
            b_start, b_end, k_u32_stride,
            p0, p1, zero_i32, zero_i32, m0, m1, m0, m0, v1, False, False,
            b_layout=b_layout, block_n=block_n, block_size=block_size, active_m=2,
            is_splitk=is_splitk, write_raw_int32=write_raw_int32,
            has_slot_stride=has_slot_stride, wait_before_x=wait_before_x,
            pdl_launch_dependents=pdl_launch_dependents,
        )  # fmt: skip
    else:
        p3, v3, m3 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 3, m0, top_k, per_expert_input, block_m >= 4
        )
        # In the 2-vs-4 branched 4-row/warp down_proj kernel (non-Split-K bm=4), split the
        # active_m=4 bs=256 pair loads into grouped u32.cs loads so ptxas-blackwell stays in the
        # 128-reg (4-CTA/SM) tier (110r vs 150r) while Split-K and active_m=2 keep 64-bit v2.u32.
        split_bs_pair: gl.constexpr = (not is_splitk) and (rows_per_warp >= 4) and (block_m == 4)
        _run_moe_w8a8_gemv_branch(
            slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr, x_scale_ptr, r_scale_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, eff_step_bits, zero_b,
            slot, output_ptr, pid_k, rn, n_mask, num_pairs, out_features, rscale_slot_stride,
            b_start, b_end, k_u32_stride,
            p0, p1, p2, p3, m0, m1, m2, m3,
            v1 if is_splitk else True,
            v2 if is_splitk else True,
            v3,
            b_layout=b_layout, block_n=block_n, block_size=block_size, active_m=block_m,
            is_splitk=is_splitk, write_raw_int32=write_raw_int32,
            has_slot_stride=has_slot_stride, wait_before_x=wait_before_x,
            pdl_launch_dependents=pdl_launch_dependents,
            split_bs_pair=split_bs_pair,
        )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "inter_size",
        "blocks_per_row",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "num_experts",
        "num_slots",
        "top_k",
        "gate_bound",
        "up_bound",
        "gate_alpha",
        "up_bias",
    ]
)
def trellis_moe_dp4a_w8a8_up_swiglu_kernel(
    x_u32_ptr,
    x_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    topk_ids_ptr,
    expert_to_slot_ptr,
    output_ptr,
    inter_size,
    blocks_per_row,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    num_experts,
    num_slots,
    top_k,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    block_size: gl.constexpr,
    has_slot_map: gl.constexpr,
    has_slot_stride: gl.constexpr = False,
    up_first: gl.constexpr = False,
    is_clamped: gl.constexpr = False,
    has_affine: gl.constexpr = False,
    logical_dtype_kind: gl.constexpr = "bf16",
    pdl_wait: gl.constexpr = False,
    pdl_launch_dependents: gl.constexpr = False,
):
    """Fused M=1 zero-SMEM Gluon ``dp4a`` W8A8 Trellis ``up_proj`` + SwiGLU (variable-row)."""
    gl.static_assert((block_size == 64) | (block_size == 128) | (block_size == 256))

    num_warps_cfg: gl.constexpr = _FUSED_UP_SWIGLU_WARPS_GL
    rows_per_warp: gl.constexpr = 2
    k_u32: gl.constexpr = 32
    block_n: gl.constexpr = rows_per_warp * num_warps_cfg

    pid_n = gl.program_id(0)
    pid_tile = gl.program_id(1) + gl.program_id(2) * gl.num_programs(1)
    if pid_tile >= top_k:
        return

    slot = _gluon_resolve_slot(
        topk_ids_ptr, expert_to_slot_ptr, pid_tile, num_experts, num_slots, has_slot_map
    )
    if slot < 0:
        return

    b_layout: gl.constexpr = gl.BlockedLayout(
        [rows_per_warp, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0]
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, b_layout)
    g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_layout))

    # Each warp owns one paired (col, col + inter_size) column with independent row bounds.
    flat_id = gl.arange(0, block_n, layout=row_layout)
    col = pid_n * num_warps_cfg + (flat_id >> 1)
    is_second = (flat_id & 1) != 0
    col_mask = col < inter_size
    col_safe = gl.minimum(col, inter_size - 1)
    rn_safe = gl.where(is_second, col_safe + inter_size, col_safe)
    out_features = inter_size * 2

    zero_b = gl.zeros([block_n, k_u32], gl.uint32, layout=b_layout)
    (
        slot_bs_u32_ptr,
        slot_b_scale_ptr,
        row_bscale_base,
        eff_step_bits,
        row_safe_1d,
        row_safe_2d,
        row_wb,
        wpb,
    ) = _decode_trellis_slot(
        bs_ptr,
        b_scale_ptr,
        row_offsets_ptr,
        slot_offsets_ptr,
        slot,
        True,
        rn_safe,
        col_mask,
        out_features,
        blocks_per_row,
        bitstreams_bytes,
        bscale_slot_stride,
        roff_slot_stride,
        block_size=block_size,
        has_slot_stride=has_slot_stride,
        per_warp_slot=False,
    )

    acc = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout)
    z32 = gl.full((), 0, gl.int32)
    z64 = gl.full((), 0, gl.int64)
    acc, _, _, _, _, _, _, _ = dp4a_w8a8_gemv_accumulate(
        acc, acc, acc, acc, acc, acc, acc, acc,
        slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr,
        row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32,
        eff_step_bits, zero_b,
        z64, z64, z64, z64, z64, z64, z64, z64,
        z32, blocks_per_row,
        block_size=block_size,
        block_m=1,
        pdl_wait=pdl_wait,
    )  # fmt: skip

    acc_1d = gl.sum(acc, axis=1)
    a_sc = gl.load(x_scale_ptr).to(gl.float32)
    rscale_base = slot * rscale_slot_stride if has_slot_stride else slot * out_features.to(gl.int64)
    rs = gl.load(r_scale_ptr + rscale_base + rn_safe.to(gl.int64), mask=col_mask, other=0.0).to(
        gl.float32
    )
    val = round_logical_dtype((acc_1d.to(gl.float32) * a_sc) * rs, logical_dtype_kind)

    first, second = gl.split(gl.reshape(val, [num_warps_cfg, 2]))
    up = first if up_first else second
    gate = second if up_first else first
    act = swiglu(up, gate, gate_bound, up_bound, gate_alpha, up_bias, is_clamped, has_affine)

    out_layout: gl.constexpr = gl.SliceLayout(
        1, gl.BlockedLayout([1, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0])
    )
    out_col = pid_n * num_warps_cfg + gl.arange(0, num_warps_cfg, layout=out_layout)
    out_off = pid_tile.to(gl.int64) * inter_size.to(gl.int64) + out_col.to(gl.int64)
    gluon_gdc_launch_dependents(pdl_launch_dependents)
    gl.store(
        output_ptr + out_off,
        gl.convert_layout(act, out_layout).to(output_ptr.dtype.element_ty),
        mask=out_col < inter_size,
    )


@gluon.jit
def _down_fused_pass_step(
    tot, hit, k_idx, k_valid, blk_off, n_blks,
    pair_base, k_u32_stride,
    x_u32_ptr, x_scale_ptr, bs_ptr, b_scale_ptr, r_scale_ptr,
    row_offsets_ptr, slot_offsets_ptr, topk_ids_ptr, topk_weights_ptr, expert_to_slot_ptr,
    rn_safe, rn_i64, n_mask, g_u32, zero_b,
    out_features, blocks_per_row, bitstreams_bytes,
    bscale_slot_stride, rscale_slot_stride, roff_slot_stride,
    num_experts, num_slots,
    block_size: gl.constexpr,
    has_slot_map: gl.constexpr,
    has_slot_stride: gl.constexpr,
    has_blk_off: gl.constexpr,
    check_k_valid: gl.constexpr,
    n_rows: gl.constexpr,
    acc_layout: gl.constexpr,
    pdl_wait: gl.constexpr = False,
):  # fmt: skip
    """Resolve slot, run ``dp4a`` GEMV, and accumulate weighted output for one fused-down pass."""
    block_u32: gl.constexpr = block_size // 4
    k_u32: gl.constexpr = 32

    pair = pair_base + (gl.where(k_valid, k_idx, 0) if check_k_valid else k_idx).to(gl.int64)
    slot = _gluon_resolve_slot(
        topk_ids_ptr, expert_to_slot_ptr, pair, num_experts, num_slots, has_slot_map
    )
    slot_ok = (k_valid & (slot >= 0)) if check_k_valid else (slot >= 0)
    safe_slot = gl.where(slot_ok, slot, 0)
    hit = gl.where(slot_ok, 1, hit)
    (
        slot_bs_ptr, slot_bscale_ptr, bscale_base, step_bits,
        safe_1d, safe_2d, row_wb, wpb,
    ) = _decode_trellis_slot(
        bs_ptr, b_scale_ptr, row_offsets_ptr, slot_offsets_ptr,
        safe_slot, slot_ok, rn_safe, n_mask,
        out_features, blocks_per_row, bitstreams_bytes,
        bscale_slot_stride, roff_slot_stride,
        block_size=block_size, has_slot_stride=has_slot_stride, per_warp_slot=True,
    )  # fmt: skip
    if has_blk_off:
        row_wb = row_wb + gl.where(safe_2d, blk_off[:, None] * wpb, 0)
        bscale_base = bscale_base + gl.where(safe_1d, blk_off.to(gl.int64), 0)
        x_row = (pair * k_u32_stride + gl.where(slot_ok, blk_off.to(gl.int64) * block_u32, 0))[
            :, None
        ]
    else:
        x_row = (pair * k_u32_stride)[:, None]

    acc = gl.zeros([n_rows, k_u32], gl.int32, layout=acc_layout)
    z32 = gl.full((), 0, gl.int32)
    z64 = gl.full((), 0, gl.int64)
    acc, _, _, _, _, _, _, _ = dp4a_w8a8_gemv_accumulate(
        acc, acc, acc, acc, acc, acc, acc, acc,
        slot_bs_ptr, slot_bscale_ptr, x_u32_ptr,
        bscale_base, row_wb, wpb, safe_1d, safe_2d, g_u32, step_bits, zero_b,
        x_row, z64, z64, z64, z64, z64, z64, z64,
        z32, n_blks,
        block_size=block_size,
        block_m=1,
        pdl_wait=pdl_wait,
    )  # fmt: skip

    acc_1d = gl.sum(acc, axis=1)
    a_sc = gl.load(x_scale_ptr + pair).to(gl.float32)
    rw = gl.load(topk_weights_ptr + pair).to(gl.float32)
    rscale_off = (
        safe_slot * rscale_slot_stride if has_slot_stride else safe_slot * out_features.to(gl.int64)
    )
    r_sc = gl.load(r_scale_ptr + rscale_off + rn_i64, mask=n_mask, other=0.0).to(gl.float32)
    tot = tot + gl.where(slot_ok, _weighted_mul_f32((acc_1d.to(gl.float32) * a_sc) * r_sc, rw), 0.0)
    return tot, hit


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
def trellis_moe_dp4a_w8a8_down_fused_kernel(
    x_u32_ptr,
    x_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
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
    has_slot_stride: gl.constexpr = False,
    has_full: gl.constexpr = True,
    tail_mode: gl.constexpr = 0,
    pdl_wait: gl.constexpr = False,
):
    """Fused M=1 parallel-expert Gluon ``dp4a`` W8A8 Trellis ``down_proj`` + weighted reduce."""
    gl.static_assert((block_size == 64) | (block_size == 128) | (block_size == 256))
    gl.static_assert((tail_mode == 0) | (tail_mode == 1) | (tail_mode == 2))

    warps_k: gl.constexpr = _FUSED_DOWN_WARPS_K_GL
    rows_per_warp: gl.constexpr = _FUSED_DOWN_ROWS_PER_WARP_GL
    block_u32: gl.constexpr = block_size // 4
    k_u32: gl.constexpr = 32
    total_rows_cta: gl.constexpr = warps_k * rows_per_warp
    use_coop_tail: gl.constexpr = tail_mode > 0

    pid_n = gl.program_id(0)
    row_idx = gl.program_id(1).to(gl.int64)
    k_u32_stride = blocks_per_row.to(gl.int64) * block_u32
    pair_base = row_idx * top_k.to(gl.int64)
    full_k = (top_k // warps_k) * warps_k if use_coop_tail else top_k

    red_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, k_u32], [warps_k, 1], [1, 0])
    t_row_layout: gl.constexpr = gl.SliceLayout(1, red_layout)
    b_layout: gl.constexpr = gl.BlockedLayout([rows_per_warp, 1], [1, k_u32], [warps_k, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, b_layout)

    warp_tot = gl.zeros([total_rows_cta], gl.float32, layout=row_layout)
    warp_hit = gl.zeros([total_rows_cta], gl.int32, layout=row_layout)

    if has_full:
        g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_layout))
        flat_id = gl.arange(0, total_rows_cta, layout=row_layout)
        warp_id = flat_id // rows_per_warp
        rn = pid_n * rows_per_warp + (flat_id % rows_per_warp)
        n_mask = rn < out_features
        rn_safe = gl.minimum(rn, out_features - 1)
        rn_i64 = rn_safe.to(gl.int64)
        zero_b = gl.zeros([total_rows_cta, k_u32], gl.uint32, layout=b_layout)

        for k_base in range(0, full_k, warps_k):
            k_idx = k_base + warp_id
            warp_tot, warp_hit = _down_fused_pass_step(
                warp_tot, warp_hit, k_idx, k_idx < full_k, warp_id, blocks_per_row,
                pair_base, k_u32_stride,
                x_u32_ptr, x_scale_ptr, bs_ptr, b_scale_ptr, r_scale_ptr,
                row_offsets_ptr, slot_offsets_ptr, topk_ids_ptr, topk_weights_ptr,
                expert_to_slot_ptr,
                rn_safe, rn_i64, n_mask, g_u32, zero_b,
                out_features, blocks_per_row, bitstreams_bytes,
                bscale_slot_stride, rscale_slot_stride, roff_slot_stride,
                num_experts, num_slots,
                block_size=block_size, has_slot_map=has_slot_map,
                has_slot_stride=has_slot_stride,
                has_blk_off=False, check_k_valid=not use_coop_tail,
                n_rows=total_rows_cta, acc_layout=b_layout,
                pdl_wait=pdl_wait,
            )  # fmt: skip

    t_tot = gl.zeros([warps_k], gl.float32, layout=t_row_layout)
    t_hit = gl.zeros([warps_k], gl.int32, layout=t_row_layout)
    if use_coop_tail:
        t_wid = gl.arange(0, warps_k, layout=t_row_layout)
        t_grp = t_wid // rows_per_warp
        t_rn = pid_n * rows_per_warp + (t_wid % rows_per_warp)
        t_n_mask = t_rn < out_features
        t_rn_safe = gl.minimum(t_rn, out_features - 1)
        t_rn_i64 = t_rn_safe.to(gl.int64)
        t_g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, red_layout))
        t_zero_b = gl.zeros([warps_k, k_u32], gl.uint32, layout=red_layout)
        tail_pdl_wait: gl.constexpr = pdl_wait and (not has_full)

        if tail_mode == 2:
            # 2 remainder experts: warps (0, 1) own expert full_k, warps (2, 3) own full_k + 1.
            t_tot, t_hit = _down_fused_pass_step(
                t_tot, t_hit, full_k + t_grp, t_grp >= 0, t_grp, blocks_per_row,
                pair_base, k_u32_stride,
                x_u32_ptr, x_scale_ptr, bs_ptr, b_scale_ptr, r_scale_ptr,
                row_offsets_ptr, slot_offsets_ptr, topk_ids_ptr, topk_weights_ptr,
                expert_to_slot_ptr,
                t_rn_safe, t_rn_i64, t_n_mask, t_g_u32, t_zero_b,
                out_features, blocks_per_row, bitstreams_bytes,
                bscale_slot_stride, rscale_slot_stride, roff_slot_stride,
                num_experts, num_slots,
                block_size=block_size, has_slot_map=has_slot_map,
                has_slot_stride=has_slot_stride,
                has_blk_off=False, check_k_valid=False,
                n_rows=warps_k, acc_layout=red_layout,
                pdl_wait=tail_pdl_wait,
            )  # fmt: skip
        else:
            # 1 remainder expert: split K across groups 0 and 1 (1 row/warp, all 4 warps active),
            # plus a 1-block pass for odd blocks_per_row (including blocks_per_row == 1).
            half_b = blocks_per_row // 2
            s_start = gl.where(half_b > 0, 0, 1)
            s_end = gl.where((blocks_per_row & 1) != 0, 2, 1)
            for s in range(s_start, s_end):
                is_split = s == 0
                t_tot, t_hit = _down_fused_pass_step(
                    t_tot, t_hit,
                    full_k + gl.zeros_like(t_grp),
                    (t_grp >= 0) if is_split else (t_grp == 0),
                    t_grp * half_b if is_split else (blocks_per_row - 1 + gl.zeros_like(t_grp)),
                    half_b if is_split else gl.full((), 1, gl.int32),
                    pair_base, k_u32_stride,
                    x_u32_ptr, x_scale_ptr, bs_ptr, b_scale_ptr, r_scale_ptr,
                    row_offsets_ptr, slot_offsets_ptr, topk_ids_ptr, topk_weights_ptr,
                    expert_to_slot_ptr,
                    t_rn_safe, t_rn_i64, t_n_mask, t_g_u32, t_zero_b,
                    out_features, blocks_per_row, bitstreams_bytes,
                    bscale_slot_stride, rscale_slot_stride, roff_slot_stride,
                    num_experts, num_slots,
                    block_size=block_size, has_slot_map=has_slot_map,
                    has_slot_stride=has_slot_stride,
                    has_blk_off=True, check_k_valid=True,
                    n_rows=warps_k, acc_layout=red_layout,
                    pdl_wait=tail_pdl_wait,
                )  # fmt: skip

    # Defer red_layout conversion until after the tail so main and tail live ranges stay disjoint.
    col_idx = gl.arange(0, rows_per_warp, layout=gl.SliceLayout(0, red_layout))
    if has_full:
        tot_2d = gl.convert_layout(gl.reshape(warp_tot, (warps_k, rows_per_warp)), red_layout)
        hit_2d = gl.convert_layout(gl.reshape(warp_hit, (warps_k, rows_per_warp)), red_layout)
    else:
        tot_2d = gl.zeros([warps_k, rows_per_warp], gl.float32, layout=red_layout)
        hit_2d = gl.zeros([warps_k, rows_per_warp], gl.int32, layout=red_layout)
    if use_coop_tail:
        t_loc_r_fin = gl.arange(0, warps_k, layout=t_row_layout) % rows_per_warp
        tot_2d = tot_2d + gl.where(t_loc_r_fin[:, None] == col_idx[None, :], t_tot[:, None], 0.0)
        if accumulate:
            hit_2d = hit_2d | gl.where(t_loc_r_fin[:, None] == col_idx[None, :], t_hit[:, None], 0)

    final_tot = gl.sum(tot_2d, axis=0)
    r_offs = pid_n * rows_per_warp + col_idx
    r_mask = r_offs < out_features
    out_ptrs = output_ptr + row_idx * out_row_stride.to(gl.int64) + r_offs.to(gl.int64)
    if accumulate:
        any_hit = gl.max(hit_2d, axis=0) != 0
        store_mask = r_mask & any_hit
        ex = gl.load(out_ptrs, mask=store_mask, other=0.0).to(gl.float32)
        gl.store(out_ptrs, (ex + final_tot).to(output_ptr.dtype.element_ty), mask=store_mask)
    else:
        gl.store(out_ptrs, final_tot.to(output_ptr.dtype.element_ty), mask=r_mask)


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
    pdl_wait: bool = False,
    pdl_launch_dependents: bool = False,
) -> None:
    """Launch the SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV kernel."""
    blocks_per_row = block_scales.shape[2]
    if batched:
        assert routing.tile_slots is not None
        assert routing.tile_pair_ids is not None
        assert routing.tile_pair_ids.shape[1] == schedule.block_m
        grid_tiles = routing.tile_slots.shape[0]
    else:
        grid_tiles = routing.top_k

    bscale_slot_stride, rscale_slot_stride, roff_slot_stride, has_slot_stride = _slot_strides(
        block_scales, row_scale, row_offsets
    )
    grid = moe_2d_tile_grid(
        triton.cdiv(out_features, schedule.block_n),
        grid_tiles,
        num_warps=schedule.num_warps,
        is_amd_hip=False,
        split_k=split_k if is_splitk else 1,
    )
    launch_opts = gluon_w8a8_launch_opts(
        schedule.num_warps,
        schedule.maxnreg,
        launch_pdl=pdl_wait,
    )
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
            qdata.numel(),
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
            has_slot_stride=has_slot_stride,
            pdl_wait=pdl_wait,
            pdl_launch_dependents=pdl_launch_dependents,
            **launch_opts,
        )


def launch_trellis_w8a8_up_swiglu(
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
    inter_size: int,
    num_slots: int,
    logical_dtype: torch.dtype,
    activation: ActivationSpec,
    schedule: NvidiaMoeW8A8GemvSchedule,
    pdl_wait: bool = False,
    pdl_launch_dependents: bool = False,
) -> None:
    """Launch fused M=1 zero-SMEM Gluon ``dp4a`` W8A8 Trellis ``up_proj`` + SwiGLU."""
    min_bs = 8 if block_size == 256 else 4
    if inter_size <= 0 or routing.top_k <= 0 or num_slots <= 0 or qdata.numel() < min_bs:
        return

    blocks_per_row = block_scales.shape[2]
    bscale_slot_stride, rscale_slot_stride, roff_slot_stride, has_slot_stride = _slot_strides(
        block_scales, row_scale, row_offsets
    )
    n_tiles = triton.cdiv(inter_size, FUSED_UP_SWIGLU_WARPS)
    grid_y = min(routing.top_k, MAX_GRID_Y)
    grid = (n_tiles, grid_y, triton.cdiv(routing.top_k, grid_y))
    launch_opts = gluon_w8a8_launch_opts(
        FUSED_UP_SWIGLU_WARPS,
        schedule.fused_up_maxnreg,
        launch_pdl=pdl_wait,
    )
    with device_context(x_q.device):
        trellis_moe_dp4a_w8a8_up_swiglu_kernel[grid](
            x_q.view(-1).view(torch.uint32),
            x_scales.view(-1),
            qdata,
            block_scales,
            row_scale,
            row_offsets,
            slot_offsets,
            routing.topk_ids_flat,
            routing.expert_to_slot,
            output,
            inter_size,
            blocks_per_row,
            qdata.numel(),
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            routing.num_experts,
            num_slots,
            routing.top_k,
            float(activation.gate_bound_value),
            float(activation.up_bound_value),
            float(activation.gate_alpha_value),
            float(activation.up_bias_value),
            block_size=block_size,
            has_slot_map=routing.has_slot_map,
            has_slot_stride=has_slot_stride,
            up_first=activation.up_first,
            is_clamped=activation.is_clamped,
            has_affine=activation.has_affine,
            logical_dtype_kind=LOGICAL_DTYPE_KINDS[logical_dtype],
            pdl_wait=pdl_wait,
            pdl_launch_dependents=pdl_launch_dependents,
            **launch_opts,
        )


def launch_trellis_w8a8_down_fused(
    x_q: torch.Tensor,
    x_scales: torch.Tensor,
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
    schedule: NvidiaMoeW8A8GemvSchedule,
    pdl_wait: bool = False,
) -> None:
    """Launch fused M=1 parallel-expert Gluon ``dp4a`` W8A8 Trellis ``down_proj`` + reduce."""
    if out_features <= 0 or output.shape[0] <= 0:
        return
    min_bs = 8 if block_size == 256 else 4
    if num_slots <= 0 or qdata.numel() < min_bs:
        if not accumulate:
            output.zero_()
        return

    bscale_slot_stride, rscale_slot_stride, roff_slot_stride, has_slot_stride = _slot_strides(
        block_scales, row_scale, row_offsets
    )
    grid = (triton.cdiv(out_features, FUSED_DOWN_ROWS_PER_WARP), output.shape[0])
    launch_opts = gluon_w8a8_launch_opts(
        FUSED_DOWN_WARPS_K,
        schedule.fused_down_maxnreg,
        launch_pdl=pdl_wait,
    )
    with device_context(x_q.device):
        trellis_moe_dp4a_w8a8_down_fused_kernel[grid](
            x_q.view(-1).view(torch.uint32),
            x_scales.view(-1),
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
            block_scales.shape[2],
            qdata.numel(),
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            routing.num_experts,
            num_slots,
            routing.top_k,
            block_size=block_size,
            has_slot_map=routing.has_slot_map,
            accumulate=accumulate,
            has_slot_stride=has_slot_stride,
            has_full=schedule.fused_down_has_full,
            tail_mode=schedule.fused_down_tail_mode,
            pdl_wait=pdl_wait,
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
    has_slot_stride: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV kernel offline."""
    use_pdl = AcceleratorTarget.from_compiler_target(target).supports_pdl
    pdl_wait = use_pdl and (per_expert_input or batched)
    pdl_launch_dependents = use_pdl and (per_expert_input or (not is_splitk))
    compile_opts: dict[str, object] = (
        {"maxnreg": schedule.maxnreg} if schedule.maxnreg is not None else {}
    )
    if pdl_wait:
        compile_opts["launch_pdl"] = True
    return compile_gluon_kernel(
        trellis_moe_dp4a_w8a8_gemv_kernel,
        target,
        constexprs={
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
            "has_slot_stride": has_slot_stride,
            "pdl_wait": pdl_wait,
            "pdl_launch_dependents": pdl_launch_dependents,
        },
        overrides={
            "topk_ids_ptr": opt_ptr(not batched, "*i64"),
            "expert_to_slot_ptr": opt_ptr(not batched and has_slot_map, "*i64"),
            "tile_slots_ptr": opt_ptr(batched, "*i32"),
            "tile_pair_ids_ptr": opt_ptr(batched, "*i32"),
            "output_ptr": "*i32" if write_raw_int32 else TRITON_FLOAT_POINTER_TYPES[logical_dtype],
        },
        options=compile_opts,
        num_warps=schedule.num_warps,
        compile_fn=compile_fn,
    )


def compile_moe_w8a8_up_swiglu(
    target: GPUTarget,
    *,
    schedule: NvidiaMoeW8A8GemvSchedule,
    block_size: int,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    activation: ActivationSpec,
    has_slot_stride: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ fused M=1 Gluon ``dp4a`` W8A8 Trellis ``up_proj`` + SwiGLU kernel."""
    use_pdl = AcceleratorTarget.from_compiler_target(target).supports_pdl
    compile_opts: dict[str, object] = (
        {"maxnreg": schedule.fused_up_maxnreg} if schedule.fused_up_maxnreg is not None else {}
    )
    if use_pdl:
        compile_opts["launch_pdl"] = True
    return compile_gluon_kernel(
        trellis_moe_dp4a_w8a8_up_swiglu_kernel,
        target,
        constexprs={
            "block_size": block_size,
            "has_slot_map": has_slot_map,
            "has_slot_stride": has_slot_stride,
            "up_first": activation.up_first,
            "is_clamped": activation.is_clamped,
            "has_affine": activation.has_affine,
            "logical_dtype_kind": LOGICAL_DTYPE_KINDS[logical_dtype],
            "pdl_wait": use_pdl,
            "pdl_launch_dependents": use_pdl,
        },
        overrides={
            "topk_ids_ptr": "*i64",
            "expert_to_slot_ptr": opt_ptr(has_slot_map, "*i64"),
            "output_ptr": "*fp32",
        },
        options=compile_opts,
        num_warps=FUSED_UP_SWIGLU_WARPS,
        compile_fn=compile_fn,
    )


def compile_moe_w8a8_down_fused(
    target: GPUTarget,
    *,
    schedule: NvidiaMoeW8A8GemvSchedule,
    block_size: int,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    accumulate: bool,
    has_slot_stride: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ fused M=1 parallel-expert Gluon ``dp4a`` W8A8 Trellis ``down_proj``."""
    use_pdl = AcceleratorTarget.from_compiler_target(target).supports_pdl
    out_ty = TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    compile_opts: dict[str, object] = (
        {"maxnreg": schedule.fused_down_maxnreg} if schedule.fused_down_maxnreg is not None else {}
    )
    if use_pdl:
        compile_opts["launch_pdl"] = True
    return compile_gluon_kernel(
        trellis_moe_dp4a_w8a8_down_fused_kernel,
        target,
        constexprs={
            "block_size": block_size,
            "has_slot_map": has_slot_map,
            "accumulate": accumulate,
            "has_slot_stride": has_slot_stride,
            "has_full": schedule.fused_down_has_full,
            "tail_mode": schedule.fused_down_tail_mode,
            "pdl_wait": use_pdl,
        },
        overrides={
            "topk_ids_ptr": "*i64",
            "topk_weights_ptr": out_ty,
            "expert_to_slot_ptr": opt_ptr(has_slot_map, "*i64"),
            "output_ptr": out_ty,
            "out_row_stride": "i64",
        },
        options=compile_opts,
        num_warps=FUSED_DOWN_WARPS_K,
        compile_fn=compile_fn,
    )


__all__ = [
    "compile_moe_w8a8_down_fused",
    "compile_moe_w8a8_gemv",
    "compile_moe_w8a8_up_swiglu",
    "launch_trellis_w8a8_down_fused",
    "launch_trellis_w8a8_proj",
    "launch_trellis_w8a8_up_swiglu",
    "trellis_moe_dp4a_w8a8_down_fused_kernel",
    "trellis_moe_dp4a_w8a8_gemv_kernel",
    "trellis_moe_dp4a_w8a8_up_swiglu_kernel",
]
