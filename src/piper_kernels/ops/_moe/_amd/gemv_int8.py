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
from triton.experimental.gluon import language as gl

from piper_kernels._input_activations import ActivationSpec
from piper_kernels._input_activations.gluon import (
    LOGICAL_DTYPE_KINDS,
    round_logical_dtype,
    swiglu,
)
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._amd.gemv_int8 import (
    gluon_decode_row_groups,
    gluon_int8_dot4_gemv_accumulate_k_blocks,
    gluon_step_bits_v2_2,
)
from piper_kernels.weights.trellis._amd.isa import gluon_dot4_i32_i8

from .._gluon_common import (
    MAX_GRID_Y,
    _gluon_resolve_slot,
    _gluon_unpack_2d_tile_pid,
    _load_tile_lane,
    compile_gluon_kernel,
    opt_ptr,
)
from .._routing_triton import ChunkRouting, moe_2d_tile_grid
from .policy import (
    FUSED_DOWN_COOP_WARPS_K,
    FUSED_UP_SWIGLU_WARPS,
    Rdna4MoeInt8GemvSchedule,
    resolve_trellis_down_fused_coop_grid_n,
    resolve_trellis_up_swiglu_grid_n,
    use_trellis_down_fused_coop,
)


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
        sp0 = p0
        m0 = sp0 if per_expert_input else (sp0 // top_k)
        sp1, v1, m1 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 1, m0, top_k, per_expert_input, block_m >= 2
        )
        sp2, v2, m2 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 2, m0, top_k, per_expert_input, block_m >= 3
        )
        sp3, v3, m3 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 3, m0, top_k, per_expert_input, block_m >= 4
        )
        sp4, v4, m4 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 4, m0, top_k, per_expert_input, block_m >= 5
        )
        sp5, v5, m5 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 5, m0, top_k, per_expert_input, block_m >= 6
        )
        sp6, v6, m6 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 6, m0, top_k, per_expert_input, block_m >= 7
        )
        sp7, v7, m7 = _load_tile_lane(
            tile_pair_ids_ptr, pair_base, 7, m0, top_k, per_expert_input, block_m >= 8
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
        m0 = sp0 if per_expert_input else (sp0 // top_k)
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
    valid_base = (raw_slot_base >= 0) & ((raw_slot_base & 3) == 0)
    slot_base = gl.where(valid_base, raw_slot_base, 0)
    row_base0 = slot_base + safe_row_offset * bpr64
    ne0 = valid_base & valid_row & n0_in

    a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = gluon_int8_dot4_gemv_accumulate_k_blocks(
        xq_u32_ptr,
        bitstreams_ptr,
        block_scales_ptr,
        row_blk0,
        row_base0,
        width_bytes,
        eff_sb,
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
    """Fused sparse-decode RDNA4 wave32 ``v_dot4_i32_i8`` Trellis ``down_proj`` + reduce."""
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
            valid_base = (raw_slot_base >= 0) & ((raw_slot_base & 3) == 0)
            slot_base = gl.where(valid_base, raw_slot_base, 0)
            row_base0 = slot_base + safe_row_offset * bpr64
            ne0 = valid_base & valid_row

            a0_0, _, _, _, _, _, _, _ = gluon_int8_dot4_gemv_accumulate_k_blocks(
                xq_u32_ptr,
                bitstreams_ptr,
                block_scales_ptr,
                row_blk0,
                row_base0,
                width_bytes,
                eff_sb,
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


@gluon.jit
def _coop_basis():
    """Return shared ``(4, 32)`` lane coordinates and zero tensors for 4-warp cooperative decode."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    t_layout: gl.constexpr = gl.SliceLayout(0, acc_layout)
    z_i32 = gl.zeros((4, 32), dtype=gl.int32, layout=acc_layout)
    z_i64 = gl.zeros((4, 32), dtype=gl.int64, layout=acc_layout)
    z_u8 = gl.zeros((4, 32), dtype=gl.uint8, layout=acc_layout)
    t_1d = gl.arange(0, 32, layout=t_layout)
    return t_1d, t_1d[None, :] + z_i32, z_i32, z_i64, z_u8


@gluon.jit
def _load_xq_blk(xq_u64, p_base, blk_idx: gl.constexpr, t_1d, is_scalar_p: gl.constexpr):
    """Load one ``bs=256`` INT8 activation block (32 x uint64) for scalar or per-warp ``p_base``."""
    off = p_base + blk_idx * 32
    if is_scalar_p:
        return gl.load(xq_u64 + off + t_1d)[None, :]
    return gl.load(xq_u64 + off + t_1d[None, :])


@gluon.jit
def _load_expert_meta_2d(
    topk_ids_ptr,
    expert_to_slot_ptr,
    x_scale_ptr,
    topk_weights_ptr,
    slot_offsets_ptr,
    row_offsets_ptr,
    p_idx,
    k_in,
    num_experts,
    num_slots,
    roff_slot_stride,
    bscale_slot_stride,
    rscale_slot_stride,
    has_slot_map: gl.constexpr,
):
    """Resolve per-warp routed expert slot, scale, and base bitstream metadata."""
    raw_id = gl.load(topk_ids_ptr + p_idx).to(gl.int64)
    id_ok = (raw_id >= 0) & (raw_id < num_experts)
    if has_slot_map:
        mapped = gl.load(expert_to_slot_ptr + gl.where(id_ok, raw_id, 0)).to(gl.int64)
        slot = gl.where(id_ok & (mapped >= 0) & (mapped < num_slots), mapped, -1)
    else:
        slot = gl.where(id_ok & (raw_id < num_slots), raw_id, -1)
    hit = k_in & (slot >= 0)
    safe_slot = gl.where(hit, slot, 0)
    ir_scale = gl.load(x_scale_ptr + p_idx).to(gl.float32) * gl.load(topk_weights_ptr + p_idx).to(
        gl.float32
    )
    sob = safe_slot * roff_slot_stride
    raw_sb = gl.load(slot_offsets_ptr + safe_slot).to(gl.int64)
    boff = gl.load(row_offsets_ptr + sob).to(gl.int64)
    vbase = hit & (raw_sb >= 0) & ((raw_sb & 3) == 0)
    sbase = gl.where(vbase, raw_sb, 0)
    return (
        hit,
        ir_scale,
        sob,
        boff,
        vbase,
        sbase,
        safe_slot * bscale_slot_stride,
        safe_slot * rscale_slot_stride,
    )


@gluon.jit
def _prep_b64_row_2d(off_lo, off_hi, boff, sbase, valid_in, bpr: gl.constexpr, t_2d, z_i32, z_i64):
    """Compute clamped 2-D ``(warps_k, 32)`` unified ``b64`` metadata for one output row."""
    rel = off_lo - boff
    wb = (off_hi - off_lo).to(gl.int32)
    ne = valid_in & (rel >= 0) & (wb > 0)
    rw = gl.where(ne, (sbase + gl.maximum(rel, 0) * bpr) >> 2, 0)[:, None] + z_i64
    wpb = gl.where(ne, (wb >> 2).to(gl.int32), 0)[:, None] + z_i32
    sb = (gl.minimum(gl.maximum(wb, 0) * 8, 128 * 12) // 128)[:, None] + z_i32
    loff = gl.minimum(t_2d << 1, (gl.maximum(wpb - 1, 0) >> 1) << 1)
    return ne, rw, wpb, sb, loff


@gluon.jit
def _decode_b64_1blk_dot4(
    w01, sc, x64, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, acc
):
    """Decode one ``bs=256`` unified ``b64`` block and accumulate both ``v_dot4_i32_i8`` halves."""
    pa, pb = gluon_decode_row_groups(
        w01.to(gl.uint32), (w01 >> 32).to(gl.uint32), sc,
        le_a, lo_a, odd_a, r0_a, d1_a, d1_a, d1_a,
        le_b, lo_b, odd_b, r0_b, d1_b, True, False, False,
    )  # fmt: skip
    acc = gluon_dot4_i32_i8(pa, x64.to(gl.uint32), acc)
    return gluon_dot4_i32_i8(pb, (x64 >> 32).to(gl.uint32), acc)


@gluon.jit
def _decode_blocks_1or2(
    w0, w1, sc0, sc1, x0, x1, sb, wpb, ne, ir_rs, t_2d, z_i32, bpr: gl.constexpr
):
    """Decode 1 or 2 prefetched ``bs=256`` blocks and apply combined ``ir_scale * row_scale``."""
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    acc = _decode_b64_1blk_dot4(
        w0, sc0, x0, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, z_i32
    )
    if bpr == 2:
        acc = _decode_b64_1blk_dot4(
            w1, sc1, x1, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, acc
        )
    return acc.to(gl.float32) * gl.where(ne, ir_rs, 0.0)[:, None]


@gluon.jit
def _decode_row_bpr(
    bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
    sob, boff, sbase, vbase, n_row, out_features, blk_slot, rs_slot, ir_scale,
    bpr: gl.constexpr, is_scalar_p: gl.constexpr,
):  # fmt: skip
    """Decode one output row across ``bpr in (1, 2, 3)`` ``bs=256`` blocks."""
    t_1d, t_2d, z_i32, z_i64, z_u8 = _coop_basis()
    n_ok = n_row < out_features
    n_64 = gl.minimum(n_row, out_features - 1).to(gl.int64)
    off_lo = gl.load(row_offsets_ptr + sob + n_64).to(gl.int64)
    off_hi = gl.load(row_offsets_ptr + sob + n_64 + 1).to(gl.int64)
    ne, rw, wpb, sb, loff = _prep_b64_row_2d(
        off_lo, off_hi, boff, sbase, vbase & n_ok, bpr, t_2d, z_i32, z_i64
    )
    wpb64 = wpb.to(gl.int64)
    blk = blk_slot + n_64 * bpr
    w0 = gl.load(
        (bs_u32_ptr + rw + loff).to(gl.pointer_type(gl.uint64)), eviction_policy="evict_first"
    )
    w1 = (
        gl.load(
            (bs_u32_ptr + rw + wpb64 + loff).to(gl.pointer_type(gl.uint64)),
            eviction_policy="evict_first",
        )
        if bpr >= 2
        else w0
    )
    sc0 = gl.load(block_scales_ptr + blk)[:, None] + z_u8
    sc1 = gl.load(block_scales_ptr + blk + 1)[:, None] + z_u8 if bpr >= 2 else sc0
    rs = gl.load(row_scale_ptr + rs_slot + n_64).to(gl.float32)
    x0 = _load_xq_blk(xq_u64, p_base, 0, t_1d, is_scalar_p)
    if bpr <= 2:
        x1 = _load_xq_blk(xq_u64, p_base, 1, t_1d, is_scalar_p) if bpr == 2 else x0
        return _decode_blocks_1or2(
            w0, w1, sc0, sc1, x0, x1, sb, wpb, ne, ir_scale * rs, t_2d, z_i32, bpr
        )

    # bpr == 3: 1-block-ahead unrolled pipeline avoids holding all 3 bitstreams live at once.
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    acc = _decode_b64_1blk_dot4(
        w0, sc0, x0, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, z_i32
    )
    w2 = gl.load(
        (bs_u32_ptr + rw + 2 * wpb64 + loff).to(gl.pointer_type(gl.uint64)),
        eviction_policy="evict_first",
    )
    sc2 = gl.load(block_scales_ptr + blk + 2)[:, None] + z_u8
    x1 = _load_xq_blk(xq_u64, p_base, 1, t_1d, is_scalar_p)
    acc = _decode_b64_1blk_dot4(
        w1, sc1, x1, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, acc
    )
    x2 = _load_xq_blk(xq_u64, p_base, 2, t_1d, is_scalar_p)
    acc = _decode_b64_1blk_dot4(
        w2, sc2, x2, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, acc
    )
    return acc.to(gl.float32) * gl.where(ne, ir_scale * rs, 0.0)[:, None]


@gluon.jit
def _decode_pair_bpr(
    bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
    x0, x1, sob, boff, sbase, vbase, na, out_features, blk_slot, rs_slot, ir_scale,
    bpr: gl.constexpr,
):  # fmt: skip
    """Decode row pair ``(na, na + 1)``, issuing bitstream loads together for ``bpr <= 2``."""
    if bpr <= 2:
        _, t_2d, z_i32, z_i64, z_u8 = _coop_basis()
        na_ok = na < out_features
        nb_ok = (na + 1) < out_features
        na_64 = gl.minimum(na, out_features - 1).to(gl.int64)
        nb_64 = gl.minimum(na + 1, out_features - 1).to(gl.int64)
        off_a = gl.load(row_offsets_ptr + sob + na_64).to(gl.int64)
        off_b = gl.load(row_offsets_ptr + sob + na_64 + 1).to(gl.int64)
        off_c = gl.load(row_offsets_ptr + sob + nb_64 + 1).to(gl.int64)
        off_bs = gl.where(nb_ok, off_b, off_a)
        ne_a, rw_a, wpb_a, sb_a, loff_a = _prep_b64_row_2d(
            off_a, off_b, boff, sbase, vbase & na_ok, bpr, t_2d, z_i32, z_i64
        )
        ne_b, rw_b, wpb_b, sb_b, loff_b = _prep_b64_row_2d(
            off_bs, off_c, boff, sbase, vbase & nb_ok, bpr, t_2d, z_i32, z_i64
        )
        wa0 = gl.load(
            (bs_u32_ptr + rw_a + loff_a).to(gl.pointer_type(gl.uint64)),
            eviction_policy="evict_first",
        )
        wa1 = (
            gl.load(
                (bs_u32_ptr + rw_a + wpb_a.to(gl.int64) + loff_a).to(gl.pointer_type(gl.uint64)),
                eviction_policy="evict_first",
            )
            if bpr == 2
            else wa0
        )
        wb0 = gl.load(
            (bs_u32_ptr + rw_b + loff_b).to(gl.pointer_type(gl.uint64)),
            eviction_policy="evict_first",
        )
        wb1 = (
            gl.load(
                (bs_u32_ptr + rw_b + wpb_b.to(gl.int64) + loff_b).to(gl.pointer_type(gl.uint64)),
                eviction_policy="evict_first",
            )
            if bpr == 2
            else wb0
        )
        blka = blk_slot + na_64 * bpr
        blkb = blk_slot + nb_64 * bpr
        sca0 = gl.load(block_scales_ptr + blka)[:, None] + z_u8
        sca1 = gl.load(block_scales_ptr + blka + 1)[:, None] + z_u8 if bpr == 2 else sca0
        scb0 = gl.load(block_scales_ptr + blkb)[:, None] + z_u8
        scb1 = gl.load(block_scales_ptr + blkb + 1)[:, None] + z_u8 if bpr == 2 else scb0
        rsa = gl.load(row_scale_ptr + rs_slot + na_64).to(gl.float32)
        rsb = gl.load(row_scale_ptr + rs_slot + nb_64).to(gl.float32)
        ca = _decode_blocks_1or2(
            wa0, wa1, sca0, sca1, x0, x1, sb_a, wpb_a, ne_a, ir_scale * rsa, t_2d, z_i32, bpr
        )
        cb = _decode_blocks_1or2(
            wb0, wb1, scb0, scb1, x0, x1, sb_b, wpb_b, ne_b, ir_scale * rsb, t_2d, z_i32, bpr
        )
        return ca, cb

    ca = _decode_row_bpr(
        bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
        sob, boff, sbase, vbase, na, out_features, blk_slot, rs_slot, ir_scale, bpr, False,
    )  # fmt: skip
    cb = _decode_row_bpr(
        bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
        sob, boff, sbase, vbase, na + 1, out_features, blk_slot, rs_slot, ir_scale, bpr, False,
    )  # fmt: skip
    return ca, cb


@gluon.jit
def _epilogue_1bar_4rows(
    tot0, tot1, tot2, tot3, whit, output_ptr, row_idx, out_row_stride,
    n0, out_features, w_ids, w_2d, accumulate: gl.constexpr,
):  # fmt: skip
    """Reduce 4 output rows across 4 warps in 1 barrier; warp ``r`` owns and stores row ``n0+r``."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    t_layout: gl.constexpr = gl.SliceLayout(0, acc_layout)
    t_1d, t_2d, _, _, _ = _coop_basis()
    smem_1d: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    buf = gl.allocate_shared_memory(gl.float32, [32], smem_1d)
    buf.slice(0, 4, dim=0).store(gl.sum(tot0, axis=1))
    buf.slice(4, 4, dim=0).store(gl.sum(tot1, axis=1))
    buf.slice(8, 4, dim=0).store(gl.sum(tot2, axis=1))
    buf.slice(12, 4, dim=0).store(gl.sum(tot3, axis=1))
    if accumulate:
        buf.slice(16, 4, dim=0).store(whit.to(gl.float32))
    gl.barrier()

    vals_1d = buf.load(t_layout)
    row_lo = w_2d * 4
    row_val = gl.where((t_2d >= row_lo) & (t_2d < row_lo + 4), vals_1d[None, :], 0.0)
    tot_w = gl.sum(row_val, axis=1)

    n_w = n0 + w_ids
    n_ok = n_w < out_features
    n_safe = gl.minimum(n_w, out_features - 1).to(gl.int64)
    out_p = output_ptr + row_idx * out_row_stride.to(gl.int64) + n_safe
    if accumulate:
        had_hit = gl.max(gl.where((t_1d >= 16) & (t_1d < 20), vals_1d, 0.0), axis=0)
        if had_hit != 0.0:
            existing = gl.load(out_p, mask=n_ok, other=0.0).to(gl.float32)
            gl.store(out_p, (existing + tot_w).to(output_ptr.dtype.element_ty), mask=n_ok)
    else:
        gl.store(out_p, tot_w.to(output_ptr.dtype.element_ty), mask=n_ok)


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "out_row_stride",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "num_experts",
        "num_slots",
        "top_k",
    ]
)
def trellis_moe_int8_dot4_down_fused_coop_kernel(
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
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    num_experts,
    num_slots,
    top_k,
    has_slot_map: gl.constexpr,
    accumulate: gl.constexpr,
    bpr: gl.constexpr,
):
    """Cooperative 4-warp x 4-row RDNA4 ``bs=256`` Trellis ``down_proj`` + weighted reduce.

    Four warps process 4 experts in parallel across 4 adjacent output rows (sharing ``x_q`` and
    expert metadata, hitting full 32 waves/CU occupancy for ``bpr in (1, 2)``, and reducing once
    per CTA in 1 barrier). Runtime remainder tails handle ``top_k % 4 == 1`` (1 row/warp) and
    ``top_k % 4 == 2`` (2 experts at 2 rows/warp) without multiplying compiled variants.
    """
    n0 = gl.program_id(0) * 4
    if n0 >= out_features:
        return
    row_idx = gl.program_id(1).to(gl.int64)
    pair_base = row_idx * top_k.to(gl.int64)

    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    w_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    t_1d, _, z_i32, z_i64, _ = _coop_basis()
    w_ids = gl.arange(0, 4, layout=w_layout)
    w_2d = w_ids[:, None] + z_i32
    bs_u32_ptr = bitstreams_ptr.to(gl.pointer_type(gl.uint32))
    xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
    k_u64: gl.constexpr = bpr * 32

    tot0 = gl.zeros((4, 32), dtype=gl.float32, layout=acc_layout)
    tot1 = gl.zeros((4, 32), dtype=gl.float32, layout=acc_layout)
    tot2 = gl.zeros((4, 32), dtype=gl.float32, layout=acc_layout)
    tot3 = gl.zeros((4, 32), dtype=gl.float32, layout=acc_layout)
    whit = gl.zeros((4,), dtype=gl.int32, layout=w_layout)

    rem = top_k & 3
    main_rounds = (top_k // 4) + gl.where(rem == 3, 1, 0)
    for rd in tl.range(main_rounds):
        k_idx = rd * 4 + w_ids
        p_idx = pair_base + gl.minimum(k_idx, top_k - 1).to(gl.int64)
        hit, ir_scale, sob, boff, vbase, sbase, blk_slot, rs_slot = _load_expert_meta_2d(
            topk_ids_ptr, expert_to_slot_ptr, x_scale_ptr, topk_weights_ptr,
            slot_offsets_ptr, row_offsets_ptr, p_idx, k_idx < top_k, num_experts, num_slots,
            roff_slot_stride, bscale_slot_stride, rscale_slot_stride, has_slot_map,
        )  # fmt: skip
        whit = gl.where(hit, 1, whit)
        p_base = p_idx[:, None] * k_u64
        x0 = _load_xq_blk(xq_u64, p_base, 0, t_1d, False) if bpr <= 2 else z_i64
        x1 = _load_xq_blk(xq_u64, p_base, 1, t_1d, False) if bpr == 2 else x0
        c0, c1 = _decode_pair_bpr(
            bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
            x0, x1, sob, boff, sbase, vbase, n0, out_features, blk_slot, rs_slot, ir_scale, bpr,
        )  # fmt: skip
        c2, c3 = _decode_pair_bpr(
            bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
            x0, x1, sob, boff, sbase, vbase, n0 + 2, out_features, blk_slot, rs_slot, ir_scale, bpr,
        )  # fmt: skip
        tot0, tot1, tot2, tot3 = tot0 + c0, tot1 + c1, tot2 + c2, tot3 + c3

    if rem == 1:
        p_tail = pair_base + (top_k - 1).to(gl.int64)
        t_slot = _gluon_resolve_slot(
            topk_ids_ptr, expert_to_slot_ptr, p_tail, num_experts, num_slots, has_slot_map
        )
        if t_slot >= 0:
            whit = whit | 1
            ir_t = gl.load(x_scale_ptr + p_tail).to(gl.float32) * gl.load(
                topk_weights_ptr + p_tail
            ).to(gl.float32)
            sob = t_slot * roff_slot_stride
            raw_sb = gl.load(slot_offsets_ptr + t_slot).to(gl.int64)
            boff = gl.load(row_offsets_ptr + sob).to(gl.int64)
            vbase = (raw_sb >= 0) & ((raw_sb & 3) == 0)
            sbase = gl.where(vbase, raw_sb, 0)
            ct = _decode_row_bpr(
                bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64,
                p_tail * k_u64, sob, boff, sbase, vbase, n0 + w_ids, out_features,
                t_slot * bscale_slot_stride, t_slot * rscale_slot_stride, ir_t, bpr, True,
            )  # fmt: skip
            tot0 = tot0 + gl.where(w_2d == 0, ct, 0.0)
            tot1 = tot1 + gl.where(w_2d == 1, ct, 0.0)
            tot2 = tot2 + gl.where(w_2d == 2, ct, 0.0)
            tot3 = tot3 + gl.where(w_2d == 3, ct, 0.0)
    elif rem == 2:
        p_t = pair_base + ((top_k - 2) + (w_ids >> 1)).to(gl.int64)
        hit, ir_t, sob, boff, vbase, sbase, blk_slot, rs_slot = _load_expert_meta_2d(
            topk_ids_ptr, expert_to_slot_ptr, x_scale_ptr, topk_weights_ptr,
            slot_offsets_ptr, row_offsets_ptr, p_t, w_ids >= 0, num_experts, num_slots,
            roff_slot_stride, bscale_slot_stride, rscale_slot_stride, has_slot_map,
        )  # fmt: skip
        whit = gl.where(hit, 1, whit)
        hi_pair = (w_ids & 1) != 0
        p_base = p_t[:, None] * k_u64
        x0_t = _load_xq_blk(xq_u64, p_base, 0, t_1d, False) if bpr <= 2 else z_i64
        x1_t = _load_xq_blk(xq_u64, p_base, 1, t_1d, False) if bpr == 2 else x0_t
        ca, cb = _decode_pair_bpr(
            bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
            x0_t, x1_t, sob, boff, sbase, vbase, gl.where(hi_pair, n0 + 2, n0), out_features,
            blk_slot, rs_slot, ir_t, bpr,
        )  # fmt: skip
        hi_2d = hi_pair[:, None]
        tot0 = tot0 + gl.where(hi_2d, 0.0, ca)
        tot1 = tot1 + gl.where(hi_2d, 0.0, cb)
        tot2 = tot2 + gl.where(hi_2d, ca, 0.0)
        tot3 = tot3 + gl.where(hi_2d, cb, 0.0)

    _epilogue_1bar_4rows(
        tot0, tot1, tot2, tot3, whit, output_ptr, row_idx, out_row_stride,
        n0, out_features, w_ids, w_2d, accumulate,
    )  # fmt: skip


@gluon.jit
def _fence_i32(acc):
    """Zero-instruction scheduling barrier bounding VGPR live ranges across K-blocks."""
    return gl.inline_asm_elementwise(
        asm="; fence",
        constraints="=v,0",
        args=[acc],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _load_bscales_u32(bscale_u32_ptr, row_u32_base, bpr: gl.constexpr):
    """Bulk-load ``bpr in (4, 8, 12, 16)`` uint8 block scales as 1..4 uint32 words."""
    n_u32: gl.constexpr = bpr // 4
    w0 = gl.load(bscale_u32_ptr + row_u32_base)
    w1 = gl.load(bscale_u32_ptr + row_u32_base + 1) if n_u32 >= 2 else w0
    w2 = gl.load(bscale_u32_ptr + row_u32_base + 2) if n_u32 >= 3 else w0
    w3 = gl.load(bscale_u32_ptr + row_u32_base + 3) if n_u32 >= 4 else w0
    return w0, w1, w2, w3


@gluon.jit
def _extract_bscale_u8(w0, w1, w2, w3, kb: gl.constexpr):
    w = w0 if kb < 4 else (w1 if kb < 8 else (w2 if kb < 12 else w3))
    sh: gl.constexpr = (kb % 4) * 8
    return ((w >> sh) & 0xFF).to(gl.uint8)


@gluon.jit
def _load_b64_evict(bs_u32, off):
    return gl.load((bs_u32 + off).to(gl.pointer_type(gl.uint64)), eviction_policy="evict_first")


@gluon.jit
def _prep_up_row(
    row_offsets_ptr, sob, row_safe, boff, sbase, valid, bpr: gl.constexpr, t_2d, z_i32, z_i64
):
    off = gl.load(row_offsets_ptr + sob + row_safe).to(gl.int64)
    off_n = gl.load(row_offsets_ptr + sob + row_safe + 1).to(gl.int64)
    ne, rw, wpb, sb, loff = _prep_b64_row_2d(
        off, off_n, boff, sbase, valid, bpr, t_2d, z_i32, z_i64
    )
    return ne, rw + loff, wpb, wpb.to(gl.int64), sb


@gluon.jit
def _decode_pipelined_row(
    bs_u32,
    smem_xq,
    base,
    wpb,
    wpb64,
    sb,
    w0,
    w1,
    w2,
    ne,
    t_2d,
    z_i32,
    z_u8,
    z_u64,
    bs_words,
    bpr: gl.constexpr,
    has_next_row: gl.constexpr,
    bscale_u32=None,
    row_offsets_ptr=None,
    sob=None,
    next_row_safe=None,
    boff=None,
    sbase=None,
    row_ok=None,
    bs_slot=None,
    z_i64=None,
):
    """Decode one ``bpr``-block row with 3-block-ahead prefetch and optional next-row handoff."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    acc = z_i32
    lead_end: gl.constexpr = bpr - 3
    for kb in gl.static_range(lead_end):
        wn = _load_b64_evict(bs_u32, base + (kb + 3) * wpb64)
        x64 = smem_xq.slice(kb, 1, dim=0).load(acc_layout) + z_u64
        sc = (
            _extract_bscale_u8(bs_words[0], bs_words[1], bs_words[2], bs_words[3], kb)[:, None]
            + z_u8
        )
        acc = _fence_i32(
            _decode_b64_1blk_dot4(
                w0, sc, x64, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, acc
            )
        )
        w0, w1, w2 = w1, w2, wn

    if has_next_row:
        ne1, base1, wpb1, wpb1_64, sb1 = _prep_up_row(
            row_offsets_ptr, sob, next_row_safe, boff, sbase, row_ok, bpr, t_2d, z_i32, z_i64
        )
        bs1 = _load_bscales_u32(bscale_u32, (bs_slot + next_row_safe * bpr) >> 2, bpr)
    else:
        ne1, base1, wpb1, wpb1_64, sb1 = ne, base, wpb, wpb64, sb
        bs1 = bs_words

    for kb_t in gl.static_range(lead_end, bpr):
        wn = _load_b64_evict(bs_u32, base1 + (kb_t - lead_end) * wpb1_64) if has_next_row else w0
        x64 = smem_xq.slice(kb_t, 1, dim=0).load(acc_layout) + z_u64
        sc = (
            _extract_bscale_u8(bs_words[0], bs_words[1], bs_words[2], bs_words[3], kb_t)[:, None]
            + z_u8
        )
        acc = _decode_b64_1blk_dot4(
            w0, sc, x64, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, acc
        )
        if kb_t < bpr - 1:
            acc = _fence_i32(acc)
        w0, w1, w2 = w1, w2, wn
    return gl.where(ne, gl.sum(acc, axis=1), 0), w0, w1, w2, ne1, base1, wpb1, wpb1_64, sb1, bs1


@gluon.jit(
    do_not_specialize=[
        "inter_size",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "num_experts",
        "num_slots",
        "num_pairs",
        "top_k",
        "gate_bound",
        "up_bound",
        "gate_alpha",
        "up_bias",
    ]
)
def trellis_moe_int8_dot4_up_swiglu_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    topk_ids_ptr,
    expert_to_slot_ptr,
    output_ptr,
    inter_size,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    num_experts,
    num_slots,
    num_pairs,
    top_k,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    bpr: gl.constexpr,
    has_slot_map: gl.constexpr,
    up_first: gl.constexpr = False,
    is_clamped: gl.constexpr = False,
    has_affine: gl.constexpr = False,
    logical_dtype_kind: gl.constexpr = "bf16",
):
    """Fused 4-warp RDNA4 ``bs=256`` Trellis ``up_proj`` + SwiGLU (variable-row native).

    Caches ``x_q`` in compact LDS (``1..4 KiB``) so ``ds_load_b64`` separates activation loads
    from ``s_wait_loadcnt``, keeping a 3-block-ahead cold-DRAM weight pipeline continuously in
    flight across ``gate -> up`` with deferred ``up`` metadata for ``<= 64`` VGPRs (32 waves/CU).
    """
    gl.static_assert((bpr == 4) | (bpr == 8) | (bpr == 12) | (bpr == 16))
    pid_n = gl.program_id(0)
    if pid_n * 4 >= inter_size:
        return
    pair = gl.program_id(1) + gl.program_id(2) * gl.num_programs(1)
    if pair >= num_pairs:
        return
    slot = _gluon_resolve_slot(
        topk_ids_ptr, expert_to_slot_ptr, pair, num_experts, num_slots, has_slot_map
    )
    if slot < 0:
        return

    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    w_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    _, t_2d, z_i32, z_i64, z_u8 = _coop_basis()
    z_u64 = gl.zeros((4, 32), dtype=gl.uint64, layout=acc_layout)
    w_ids = gl.arange(0, 4, layout=w_layout)
    w_2d = w_ids[:, None] + z_i32

    col = pid_n * 4 + w_ids
    col_ok = col < inter_size
    col_safe = gl.minimum(col, inter_size - 1).to(gl.int64)
    up_safe = col_safe + inter_size.to(gl.int64)

    sob = slot * roff_slot_stride
    raw_sb = gl.load(slot_offsets_ptr + slot).to(gl.int64)
    boff = gl.load(row_offsets_ptr + sob).to(gl.int64)
    vbase = (raw_sb >= 0) & ((raw_sb & 3) == 0)
    sbase = gl.where(vbase, raw_sb, 0)
    bs_u32 = bitstreams_ptr.to(gl.pointer_type(gl.uint32))
    xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
    bscale_u32 = block_scales_ptr.to(gl.pointer_type(gl.uint32))

    # Kick off first-row metadata + 3-block cold-DRAM weight prefetch before LDS barrier.
    ne0, base0, wpb0, wpb0_64, sb0 = _prep_up_row(
        row_offsets_ptr, sob, col_safe, boff, sbase, vbase & col_ok, bpr, t_2d, z_i32, z_i64
    )
    w0 = _load_b64_evict(bs_u32, base0)
    w1 = _load_b64_evict(bs_u32, base0 + wpb0_64)
    w2 = _load_b64_evict(bs_u32, base0 + 2 * wpb0_64)

    smem_bpr: gl.constexpr = 4 if bpr == 4 else (8 if bpr == 8 else 16)
    smem_lay: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    smem_xq = gl.allocate_shared_memory(gl.uint64, [smem_bpr, 32], smem_lay)
    token_idx = (pair // top_k).to(gl.int64)
    xq_row_u64 = xq_u64 + token_idx * (bpr * 32)
    for xp in gl.static_range(bpr // 4):
        xb = (xp * 4 + w_2d).to(gl.int64)
        smem_xq.slice(xp * 4, 4, dim=0).store(gl.load(xq_row_u64 + xb * 32 + t_2d.to(gl.int64)))

    bs_slot = slot * bscale_slot_stride
    bs0 = _load_bscales_u32(bscale_u32, (bs_slot + col_safe * bpr) >> 2, bpr)
    gl.barrier()

    sum0, w0, w1, w2, ne1, base1, wpb1, wpb1_64, sb1, bs1 = _decode_pipelined_row(
        bs_u32, smem_xq, base0, wpb0, wpb0_64, sb0, w0, w1, w2, ne0,
        t_2d, z_i32, z_u8, z_u64, bs0, bpr, True,
        bscale_u32, row_offsets_ptr, sob, up_safe, boff, sbase, vbase & col_ok, bs_slot, z_i64,
    )  # fmt: skip
    sum1, _, _, _, _, _, _, _, _, _ = _decode_pipelined_row(
        bs_u32, smem_xq, base1, wpb1, wpb1_64, sb1, w0, w1, w2, ne1,
        t_2d, z_i32, z_u8, z_u64, bs1, bpr, False,
    )  # fmt: skip

    xs = gl.load(x_scale_ptr + token_idx).to(gl.float32)
    rs0 = gl.load(row_scale_ptr + slot * rscale_slot_stride + col_safe).to(gl.float32)
    rs1 = gl.load(row_scale_ptr + slot * rscale_slot_stride + up_safe).to(gl.float32)
    v0 = round_logical_dtype((sum0.to(gl.float32) * xs) * rs0, logical_dtype_kind)
    v1 = round_logical_dtype((sum1.to(gl.float32) * xs) * rs1, logical_dtype_kind)

    up_val = v0 if up_first else v1
    gate_val = v1 if up_first else v0
    act = swiglu(
        up_val, gate_val, gate_bound, up_bound, gate_alpha, up_bias, is_clamped, has_affine
    )
    gl.store(
        output_ptr + pair.to(gl.int64) * inter_size.to(gl.int64) + col_safe,
        act.to(output_ptr.dtype.element_ty),
        mask=col_ok,
    )


def launch_trellis_int8_up_swiglu(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
    routing: ChunkRouting,
    output: torch.Tensor,
    *,
    inter_size: int,
    num_slots: int,
    logical_dtype: torch.dtype,
    activation: ActivationSpec,
) -> None:
    """Launch fused 4-warp RDNA4 ``bs=256`` Trellis ``up_proj`` + SwiGLU."""
    if inter_size <= 0 or routing.num_pairs <= 0 or num_slots <= 0:
        return
    blocks_per_row = block_scales.shape[2]
    if not x_q.is_contiguous() or x_q.data_ptr() % 8 != 0:
        x_q = x_q.clone(memory_format=torch.contiguous_format)
    if (
        block_scales.stride(2) != 1
        or block_scales.stride(1) != blocks_per_row
        or block_scales.stride(0) % 4 != 0
        or block_scales.data_ptr() % 4 != 0
    ):
        block_scales = block_scales.contiguous()
    grid_y = min(routing.num_pairs, MAX_GRID_Y)
    grid_z = triton.cdiv(routing.num_pairs, grid_y)
    grid_n = resolve_trellis_up_swiglu_grid_n(inter_size, grid_y * grid_z)
    fence_opts = lds_only_fence_options(True)
    with device_context(x_q.device):
        trellis_moe_int8_dot4_up_swiglu_kernel[(grid_n, grid_y, grid_z)](
            x_q.view(torch.uint32),
            x_scale.reshape(-1),
            qdata,
            block_scales,
            row_scale,
            row_offsets,
            slot_offsets,
            routing.topk_ids_flat,
            routing.expert_to_slot,
            output,
            inter_size,
            block_scales.stride(0),
            row_scale.stride(0),
            row_offsets.stride(0),
            routing.num_experts,
            num_slots,
            routing.num_pairs,
            routing.top_k,
            activation.gate_bound_value,
            activation.up_bound_value,
            activation.gate_alpha_value,
            activation.up_bias_value,
            bpr=blocks_per_row,
            has_slot_map=routing.has_slot_map,
            up_first=activation.up_first,
            is_clamped=activation.is_clamped,
            has_affine=activation.has_affine,
            logical_dtype_kind=LOGICAL_DTYPE_KINDS[logical_dtype],
            num_warps=FUSED_UP_SWIGLU_WARPS,
            **fence_opts,
        )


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
        grid_tiles = routing.num_pairs

    roff_slot_stride = row_offsets.stride(0)
    bscale_slot_stride = block_scales.stride(0)
    rscale_slot_stride = row_scale.stride(0)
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
    """Launch fused sparse-decode RDNA4 wave32 ``v_dot4_i32_i8`` Trellis ``down_proj`` + reduce."""
    blocks_per_row = block_scales.shape[2]
    if out_features <= 0 or output.shape[0] <= 0:
        return
    roff_slot_stride = row_offsets.stride(0)
    bscale_slot_stride = block_scales.stride(0)
    rscale_slot_stride = row_scale.stride(0)
    x_align = 8 if block_size == 256 else 4
    if x_q.data_ptr() % x_align != 0:
        x_q = x_q.clone()
    if (
        schedule.num_warps == 1
        and qdata.data_ptr() % 8 == 0
        and qdata.numel() >= 8
        and use_trellis_down_fused_coop(
            top_k=routing.top_k,
            block_size=block_size,
            blocks_per_row=blocks_per_row,
        )
    ):
        grid_n = resolve_trellis_down_fused_coop_grid_n(out_features)
        grid = (grid_n, output.shape[0])
        fence_opts = lds_only_fence_options(True)
        with device_context(x_q.device):
            trellis_moe_int8_dot4_down_fused_coop_kernel[grid](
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
                bscale_slot_stride,
                rscale_slot_stride,
                roff_slot_stride,
                routing.num_experts,
                num_slots,
                routing.top_k,
                has_slot_map=routing.has_slot_map,
                accumulate=accumulate,
                bpr=blocks_per_row,
                num_warps=FUSED_DOWN_COOP_WARPS_K,
                **fence_opts,
            )
        return
    # Dodge gfx1201's dispatch stall cliff at grid_x in 2033..2048 wave32 CTAs;
    # extra CTAs immediately return on `n0 >= out_features`.
    grid_n = 2064 if (schedule.num_warps == 1 and 2033 <= out_features <= 2048) else out_features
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
    return compile_gluon_kernel(
        trellis_moe_int8_dot4_gemv_kernel,
        target,
        constexprs={
            "block_size": block_size,
            "block_m": schedule.block_m,
            "bucket_block_m": eff_bucket_bm,
            "batched": batched,
            "has_slot_map": False if batched else has_slot_map,
            "per_expert_input": per_expert_input,
            "is_splitk": is_splitk,
            "unroll_k": schedule.unroll_k,
        },
        overrides={
            "topk_ids_ptr": opt_ptr(not batched, "*i64"),
            "expert_to_slot_ptr": opt_ptr(not batched and has_slot_map, "*i64"),
            "tile_slots_ptr": opt_ptr(batched, "*i32"),
            "tile_pair_ids_ptr": opt_ptr(batched, "*i32"),
            "output_ptr": "*i32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[logical_dtype],
        },
        num_warps=schedule.num_warps,
        compile_fn=compile_fn,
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
    """Compile fused sparse-decode RDNA4 Gluon ``v_dot4_i32_i8`` Trellis ``down_proj`` + reduce."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    return compile_gluon_kernel(
        trellis_moe_int8_dot4_down_fused_kernel,
        target,
        constexprs={
            "block_size": block_size,
            "has_slot_map": has_slot_map,
            "accumulate": accumulate,
            "unroll_k": schedule.unroll_k,
            "fast_bpr2": fast_bpr2,
        },
        overrides={
            "topk_weights_ptr": out_ty,
            "expert_to_slot_ptr": opt_ptr(has_slot_map, "*i64"),
            "output_ptr": out_ty,
        },
        num_warps=schedule.num_warps,
        compile_fn=compile_fn,
    )


def compile_moe_int8_down_fused_coop(
    target: GPUTarget,
    *,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    accumulate: bool,
    bpr: int,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the cooperative 4-warp x 4-row RDNA4 Trellis ``down_proj`` + reduce kernel."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    return compile_gluon_kernel(
        trellis_moe_int8_dot4_down_fused_coop_kernel,
        target,
        constexprs={
            "has_slot_map": has_slot_map,
            "accumulate": accumulate,
            "bpr": bpr,
        },
        overrides={
            "topk_weights_ptr": out_ty,
            "expert_to_slot_ptr": opt_ptr(has_slot_map, "*i64"),
            "output_ptr": out_ty,
        },
        options=lds_only_fence_options(True),
        num_warps=FUSED_DOWN_COOP_WARPS_K,
        compile_fn=compile_fn,
    )


def compile_moe_int8_up_swiglu(
    target: GPUTarget,
    *,
    bpr: int,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    activation: ActivationSpec,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the fused 4-warp RDNA4 ``bs=256`` Trellis ``up_proj`` + SwiGLU kernel offline."""
    return compile_gluon_kernel(
        trellis_moe_int8_dot4_up_swiglu_kernel,
        target,
        constexprs={
            "bpr": bpr,
            "has_slot_map": has_slot_map,
            "up_first": activation.up_first,
            "is_clamped": activation.is_clamped,
            "has_affine": activation.has_affine,
            "logical_dtype_kind": LOGICAL_DTYPE_KINDS[logical_dtype],
        },
        overrides={
            "expert_to_slot_ptr": opt_ptr(has_slot_map, "*i64"),
            "output_ptr": "*fp32",
        },
        options=lds_only_fence_options(True),
        num_warps=FUSED_UP_SWIGLU_WARPS,
        compile_fn=compile_fn,
    )


__all__ = [
    "compile_moe_int8_down_fused",
    "compile_moe_int8_down_fused_coop",
    "compile_moe_int8_gemv",
    "compile_moe_int8_up_swiglu",
    "launch_trellis_int8_down_fused",
    "launch_trellis_int8_proj",
    "launch_trellis_int8_up_swiglu",
    "trellis_moe_int8_dot4_down_fused_coop_kernel",
    "trellis_moe_int8_dot4_down_fused_kernel",
    "trellis_moe_int8_dot4_gemv_kernel",
    "trellis_moe_int8_dot4_up_swiglu_kernel",
]
