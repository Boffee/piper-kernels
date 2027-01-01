"""Pure NVIDIA SM80+ Gluon ``dp4a`` W8A8 MoE GEMV kernels (Trellis v4)."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._input_activations.gated_rounding import (
    gluon_swiglu,
    round_logical_dtype,
)
from piper_kernels._triton.primitives import (
    arrive_last_cta,
    gdc_launch_dependents,
    gdc_wait,
)
from piper_kernels.weights.trellis._nvidia.gemv_w8a8 import dp4a_w8a8_gemv_accumulate
from piper_kernels.weights.trellis._nvidia.isa import (
    gluon_cta_rows_win64,
    gluon_decode_row_bounds,
    gluon_resolve_slot_base,
)

from ...kernels._tile_helpers import (
    _gluon_reduce_splitk_rows,
    _gluon_resolve_slot,
    _gluon_unpack_2d_tile_pid,
    _load_tile_lane_i32,
    _weighted_mul_f32,
)

FUSED_UP_SWIGLU_WARPS = 4
FUSED_DOWN_WARPS_K = 4
FUSED_DOWN_ROWS_PER_WARP = 2

_FUSED_UP_SWIGLU_WARPS_GL = gl.constexpr(FUSED_UP_SWIGLU_WARPS)
_FUSED_DOWN_WARPS_K_GL = gl.constexpr(FUSED_DOWN_WARPS_K)
_FUSED_DOWN_ROWS_PER_WARP_GL = gl.constexpr(FUSED_DOWN_ROWS_PER_WARP)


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
    slot_byte_stride=0,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Validate slot bitstream offset and decode Trellis row bounds and block-scale pointers."""
    out_i64 = out_features.to(gl.int64)
    bpr_i64 = blocks_per_row.to(gl.int64)
    bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))

    valid_slot, safe_slot_base, slot_avail_bytes = gluon_resolve_slot_base(
        slot_offsets_ptr,
        slot,
        slot_ok,
        bitstreams_bytes,
        slot_byte_stride,
        block_size=block_size,
        has_row_offsets=has_row_offsets,
    )
    slot_words = safe_slot_base >> 2
    slot_bs_u32_ptr = bs_u32_ptr + (slot_words[:, None] if per_warp_slot else slot_words)

    slot_roff_ptr = (
        row_offsets_ptr + (slot * roff_slot_stride if has_slot_stride else slot * (out_i64 + 1))
        if has_row_offsets
        else None
    )
    row_mask = n_mask & valid_slot if per_warp_slot else n_mask
    eff_step_bits, row_safe_1d, row_safe_2d, row_wb, wpb = gluon_decode_row_bounds(
        slot_roff_ptr,
        rn_safe,
        row_mask,
        blocks_per_row,
        slot_avail_bytes,
        block_size=block_size,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    slot_bscale_off = slot * bscale_slot_stride if has_slot_stride else slot * out_i64 * bpr_i64
    if per_warp_slot:
        slot_b_scale_ptr = b_scale_ptr
        row_bscale_base = slot_bscale_off + rn_safe.to(gl.int64) * bpr_i64
    else:
        slot_b_scale_ptr = b_scale_ptr + slot_bscale_off
        row_bscale_base = rn_safe.to(gl.int64) * blocks_per_row
    # Return the parameter directly when has_row_offsets is False so it stays constexpr(None)
    # in the tuple return (assigning to a local unwraps constexpr(None) to Python None).
    return (
        slot_bs_u32_ptr,
        slot_b_scale_ptr,
        slot_roff_ptr if has_row_offsets else row_offsets_ptr,
        row_bscale_base,
        eff_step_bits,
        row_safe_1d,
        row_safe_2d,
        row_wb,
        wpb,
    )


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
    use_cg: gl.constexpr = False,
):
    """Reduce one MoE output row vector across warp lanes and store raw ``int32`` or scaled."""
    acc_1d = gl.sum(acc_2d, axis=1)
    pair_i64 = safe_pair.to(gl.int64)
    if write_raw_int32:
        partial_off = (pid_k.to(gl.int64) * num_pairs.to(gl.int64) + pair_i64) * out_features.to(
            gl.int64
        ) + rn.to(gl.int64)
        gl.store(
            output_ptr + partial_off,
            acc_1d,
            mask=n_mask,
            cache_modifier=".cg" if use_cg else None,
        )
    else:
        a_sc = gl.load(x_scale_ptr + m_idx.to(gl.int64))
        out_val = (acc_1d.to(gl.float32) * a_sc) * rs
        out_off = pair_i64 * out_features.to(gl.int64) + rn.to(gl.int64)
        gl.store(output_ptr + out_off, out_val.to(output_ptr.dtype.element_ty), mask=n_mask)


@gluon.jit
def _run_moe_w8a8_gemv_branch(
    slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr, x_scale_ptr, r_scale_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, eff_step_bits, zero_b,
    slot, output_ptr, partial_ptr, done_cnt_ptr, pid_k, split_k, tile_id, rn, n_mask, num_pairs,
    out_features, rscale_slot_stride, b_start, b_end, k_u32_stride,
    pairs, m_ids, valids,
    b_layout: gl.constexpr,
    block_n: gl.constexpr,
    block_size: gl.constexpr,
    active_m: gl.constexpr,
    is_splitk: gl.constexpr,
    write_raw_int32: gl.constexpr,
    has_slot_stride: gl.constexpr,
    wait_before_x: gl.constexpr,
    pdl_launch_dependents: gl.constexpr,
    cta_win64=False,
    split_bs_pair: gl.constexpr = False,
    static_bpr: gl.constexpr = 0,
):  # fmt: skip
    """Accumulate ``active_m`` rows of one Trellis slot and store all valid outputs."""
    k_u32: gl.constexpr = 32
    accs = ()
    for _ in gl.static_range(active_m):
        accs += (gl.zeros([block_n, k_u32], gl.int32, layout=b_layout),)

    if (not is_splitk) or (b_start < b_end):
        x_rows = ()
        for i in gl.static_range(active_m):
            x_rows += (m_ids[i].to(gl.int64) * k_u32_stride,)
        accs = dp4a_w8a8_gemv_accumulate(
            accs,
            slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32,
            eff_step_bits, zero_b, x_rows,
            b_start, b_end,
            block_size=block_size,
            block_m=active_m,
            cta_win64=cta_win64,
            pdl_wait=wait_before_x,
            split_bs_pair=split_bs_pair,
            static_bpr=static_bpr,
        )  # fmt: skip
    else:
        gdc_wait(wait_before_x)

    out_layout: gl.constexpr = gl.SliceLayout(1, b_layout)
    fuse_splitk: gl.constexpr = is_splitk and (not write_raw_int32)
    if fuse_splitk:
        dummy_rs = gl.full([block_n], 1.0, gl.float32, layout=out_layout)
        for i in gl.static_range(active_m):
            if i == 0 or valids[i]:
                _store_moe_w8a8_row(
                    accs[i], dummy_rs, x_scale_ptr, m_ids[i], partial_ptr, pairs[i], pid_k, rn,
                    n_mask, num_pairs, out_features, write_raw_int32=True, use_cg=True,
                )  # fmt: skip
        if arrive_last_cta(done_cnt_ptr + tile_id, split_k, "cuda", reset_on_last=True):
            rs = gl.load(
                r_scale_ptr
                + (
                    slot * rscale_slot_stride
                    if has_slot_stride
                    else slot * out_features.to(gl.int64)
                )
                + rn.to(gl.int64),
                mask=n_mask,
                other=0.0,
            ).to(gl.float32)
            out64 = out_features.to(gl.int64)
            gdc_launch_dependents(pdl_launch_dependents)
            _gluon_reduce_splitk_rows(
                partial_ptr, x_scale_ptr, rs, output_ptr, rn.to(gl.int64), n_mask,
                gl.zeros([block_n, k_u32], gl.int32, layout=b_layout),
                out64, num_pairs.to(gl.int64) * out64, split_k,
                pairs, m_ids, valids, active_m,
            )  # fmt: skip
    else:
        rs = (
            gl.full([block_n], 1.0, gl.float32, layout=out_layout)
            if write_raw_int32
            else gl.load(
                r_scale_ptr
                + (
                    slot * rscale_slot_stride
                    if has_slot_stride
                    else slot * out_features.to(gl.int64)
                )
                + rn.to(gl.int64),
                mask=n_mask,
                other=0.0,
            ).to(gl.float32)
        )
        gdc_launch_dependents(pdl_launch_dependents)
        for i in gl.static_range(active_m):
            if i == 0 or valids[i]:
                _store_moe_w8a8_row(
                    accs[i], rs, x_scale_ptr, m_ids[i], output_ptr, pairs[i], pid_k, rn, n_mask,
                    num_pairs, out_features, write_raw_int32=write_raw_int32,
                )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "blocks_per_row",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "slot_byte_stride",
        "uniform_bpb",
        "num_experts",
        "num_slots",
        "num_pairs",
        "top_k",
        "grid_tiles",
        "split_k",
    ]
)
def moe_trellis_dp4a_w8a8_gemv_nvidia_kernel(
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
    partial_ptr,
    done_cnt_ptr,
    out_features,
    blocks_per_row,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    slot_byte_stride,
    uniform_bpb,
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
    static_bpr: gl.constexpr = 0,
    has_row_offsets: gl.constexpr = True,
):
    """Fused SM80+ zero-SMEM Gluon ``dp4a`` W8A8 Split-K GEMV for ``m1`` and ``batched`` MoE."""
    gl.static_assert((block_size == 64) | (block_size == 128) | (block_size == 256))
    gl.static_assert(block_k == 128)
    gl.static_assert((block_m >= 1) & (block_m <= 4))
    gl.static_assert((static_bpr == 0) | ((not is_splitk) & (block_size >= 128)))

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

    eff_bpr = gl.full((), static_bpr, gl.int32) if static_bpr > 0 else blocks_per_row
    b_per_split = (eff_bpr + split_k - 1) // split_k if is_splitk else eff_bpr
    b_start = pid_k * b_per_split if is_splitk else zero_i32
    b_end = gl.minimum(b_start + b_per_split, eff_bpr) if is_splitk else eff_bpr

    b_layout: gl.constexpr = gl.BlockedLayout(
        [rows_per_warp, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0]
    )
    g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_layout))
    rn = pid_n_tile * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_layout))
    n_mask = rn < out_features
    rn_safe = gl.minimum(rn, out_features - 1)
    zero_b = gl.zeros([block_n, k_u32], gl.uint32, layout=b_layout)
    k_u32_stride = eff_bpr.to(gl.int64) * block_u32

    (
        slot_bs_u32_ptr,
        slot_b_scale_ptr,
        slot_roff_ptr,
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
        eff_bpr,
        bitstreams_bytes,
        bscale_slot_stride,
        roff_slot_stride,
        block_size=block_size,
        has_slot_stride=has_slot_stride,
        per_warp_slot=False,
        slot_byte_stride=slot_byte_stride,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )

    tile_id = pid_tile.to(gl.int64) * n_tiles + pid_n_tile
    if block_size == 256 and static_bpr == 0 and (not is_splitk):
        cta_win64 = gluon_cta_rows_win64(
            slot_roff_ptr,
            pid_n_tile * block_n,
            out_features,
            block_n,
            uniform_bpb=uniform_bpb,
            has_row_offsets=has_row_offsets,
        )
    else:
        cta_win64 = False
    # Zero runtime branches for M=1, bm=2, and Split-K; one uniform 2-vs-4 branch for non-Split-K
    # bm=4 so 1-2 token tiles halve activation reads while 3-4 token tiles amortize weights across
    # 4 tokens (skipping 2-vs-4 under Split-K avoids register pressure on SM86/89/90).
    if (not batched) or (block_m == 1):
        _run_moe_w8a8_gemv_branch(
            slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr, x_scale_ptr, r_scale_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, eff_step_bits, zero_b,
            slot, output_ptr, partial_ptr, done_cnt_ptr, pid_k, split_k, tile_id, rn, n_mask,
            num_pairs, out_features, rscale_slot_stride, b_start, b_end, k_u32_stride,
            (p0,), (m0,), (True,),
            b_layout=b_layout, block_n=block_n, block_size=block_size, active_m=1,
            is_splitk=is_splitk, write_raw_int32=write_raw_int32,
            has_slot_stride=has_slot_stride, wait_before_x=wait_before_x,
            pdl_launch_dependents=pdl_launch_dependents,
            cta_win64=cta_win64,
            static_bpr=static_bpr,
        )  # fmt: skip
    elif (block_m == 2) or ((not is_splitk) and (not v2)):
        _run_moe_w8a8_gemv_branch(
            slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr, x_scale_ptr, r_scale_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, eff_step_bits, zero_b,
            slot, output_ptr, partial_ptr, done_cnt_ptr, pid_k, split_k, tile_id, rn, n_mask,
            num_pairs, out_features, rscale_slot_stride, b_start, b_end, k_u32_stride,
            (p0, p1), (m0, m1), (True, v1),
            b_layout=b_layout, block_n=block_n, block_size=block_size, active_m=2,
            is_splitk=is_splitk, write_raw_int32=write_raw_int32,
            has_slot_stride=has_slot_stride, wait_before_x=wait_before_x,
            pdl_launch_dependents=pdl_launch_dependents,
            cta_win64=cta_win64,
            static_bpr=static_bpr,
        )  # fmt: skip
    else:
        p3, v3, m3 = _load_tile_lane_i32(
            tile_pair_ids_ptr, pair_base, 3, m0, top_k, per_expert_input, block_m >= 4
        )
        # In the dynamic-loop 2-vs-4 branched 4-row/warp down_proj kernel (non-Split-K bm=4),
        # split the active_m=4 bs=256 pair loads into grouped u32.cs loads so ptxas-blackwell
        # stays in the 128-reg (4-CTA/SM) tier (110r vs 150r); unrolled short-K (static_bpr in
        # {1, 2}), Split-K, and active_m=2 stay <=64r on full 64-bit v2.u32 loads.
        split_bs_pair: gl.constexpr = (
            (static_bpr == 0) and (not is_splitk) and (rows_per_warp >= 4) and (block_m == 4)
        )
        _run_moe_w8a8_gemv_branch(
            slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr, x_scale_ptr, r_scale_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, eff_step_bits, zero_b,
            slot, output_ptr, partial_ptr, done_cnt_ptr, pid_k, split_k, tile_id, rn, n_mask,
            num_pairs, out_features, rscale_slot_stride, b_start, b_end, k_u32_stride,
            (p0, p1, p2, p3), (m0, m1, m2, m3),
            (True, v1 if is_splitk else True, v2 if is_splitk else True, v3),
            b_layout=b_layout, block_n=block_n, block_size=block_size, active_m=block_m,
            is_splitk=is_splitk, write_raw_int32=write_raw_int32,
            has_slot_stride=has_slot_stride, wait_before_x=wait_before_x,
            pdl_launch_dependents=pdl_launch_dependents,
            cta_win64=cta_win64,
            split_bs_pair=split_bs_pair,
            static_bpr=static_bpr,
        )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "inter_size",
        "blocks_per_row",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "slot_byte_stride",
        "uniform_bpb",
        "num_experts",
        "num_slots",
        "top_k",
        "gate_bound",
        "up_bound",
        "gate_alpha",
        "up_bias",
    ]
)
def moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel(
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
    slot_byte_stride,
    uniform_bpb,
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
    has_row_offsets: gl.constexpr = True,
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
        slot_roff_ptr,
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
        slot_byte_stride=slot_byte_stride,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )

    if block_size == 256:
        c0 = pid_n * num_warps_cfg
        cta_win64 = gluon_cta_rows_win64(
            slot_roff_ptr,
            c0,
            inter_size,
            num_warps_cfg,
            uniform_bpb=uniform_bpb,
            has_row_offsets=has_row_offsets,
        )
        if has_row_offsets:
            cta_win64 = cta_win64 & gluon_cta_rows_win64(
                slot_roff_ptr,
                c0 + inter_size,
                out_features,
                num_warps_cfg,
                uniform_bpb=uniform_bpb,
                has_row_offsets=True,
            )
    else:
        cta_win64 = False

    acc = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout)
    z32 = gl.full((), 0, gl.int32)
    z64 = gl.full((), 0, gl.int64)
    (acc,) = dp4a_w8a8_gemv_accumulate(
        (acc,),
        slot_bs_u32_ptr, slot_b_scale_ptr, x_u32_ptr,
        row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32,
        eff_step_bits, zero_b, (z64,),
        z32, blocks_per_row,
        block_size=block_size,
        block_m=1,
        cta_win64=cta_win64,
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
    act = gluon_swiglu(up, gate, gate_bound, up_bound, gate_alpha, up_bias, is_clamped, has_affine)

    out_layout: gl.constexpr = gl.SliceLayout(
        1, gl.BlockedLayout([1, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0])
    )
    out_col = pid_n * num_warps_cfg + gl.arange(0, num_warps_cfg, layout=out_layout)
    out_off = pid_tile.to(gl.int64) * inter_size.to(gl.int64) + out_col.to(gl.int64)
    gdc_launch_dependents(pdl_launch_dependents)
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
    bscale_slot_stride, rscale_slot_stride, roff_slot_stride, slot_byte_stride, uniform_bpb,
    num_experts, num_slots,
    block_size: gl.constexpr,
    has_slot_map: gl.constexpr,
    has_slot_stride: gl.constexpr,
    has_blk_off: gl.constexpr,
    check_k_valid: gl.constexpr,
    n_rows: gl.constexpr,
    acc_layout: gl.constexpr,
    pdl_wait: gl.constexpr = False,
    has_row_offsets: gl.constexpr = True,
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
        slot_bs_ptr, slot_bscale_ptr, _slot_roff_ptr, bscale_base, step_bits,
        safe_1d, safe_2d, row_wb, wpb,
    ) = _decode_trellis_slot(
        bs_ptr, b_scale_ptr, row_offsets_ptr, slot_offsets_ptr,
        safe_slot, slot_ok, rn_safe, n_mask,
        out_features, blocks_per_row, bitstreams_bytes,
        bscale_slot_stride, roff_slot_stride,
        block_size=block_size, has_slot_stride=has_slot_stride, per_warp_slot=True,
        slot_byte_stride=slot_byte_stride, uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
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
    (acc,) = dp4a_w8a8_gemv_accumulate(
        (acc,),
        slot_bs_ptr, slot_bscale_ptr, x_u32_ptr,
        bscale_base, row_wb, wpb, safe_1d, safe_2d, g_u32, step_bits, zero_b, (x_row,),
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
        "slot_byte_stride",
        "uniform_bpb",
        "num_experts",
        "num_slots",
        "top_k",
    ]
)
def moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel(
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
    slot_byte_stride,
    uniform_bpb,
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
    has_row_offsets: gl.constexpr = True,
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
                bscale_slot_stride, rscale_slot_stride, roff_slot_stride, slot_byte_stride,
                uniform_bpb, num_experts, num_slots,
                block_size=block_size, has_slot_map=has_slot_map,
                has_slot_stride=has_slot_stride,
                has_blk_off=False, check_k_valid=not use_coop_tail,
                n_rows=total_rows_cta, acc_layout=b_layout,
                pdl_wait=pdl_wait, has_row_offsets=has_row_offsets,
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
                bscale_slot_stride, rscale_slot_stride, roff_slot_stride, slot_byte_stride,
                uniform_bpb, num_experts, num_slots,
                block_size=block_size, has_slot_map=has_slot_map,
                has_slot_stride=has_slot_stride,
                has_blk_off=False, check_k_valid=False,
                n_rows=warps_k, acc_layout=red_layout,
                pdl_wait=tail_pdl_wait, has_row_offsets=has_row_offsets,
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
                    bscale_slot_stride, rscale_slot_stride, roff_slot_stride, slot_byte_stride,
                    uniform_bpb, num_experts, num_slots,
                    block_size=block_size, has_slot_map=has_slot_map,
                    has_slot_stride=has_slot_stride,
                    has_blk_off=True, check_k_valid=True,
                    n_rows=warps_k, acc_layout=red_layout,
                    pdl_wait=tail_pdl_wait, has_row_offsets=has_row_offsets,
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
