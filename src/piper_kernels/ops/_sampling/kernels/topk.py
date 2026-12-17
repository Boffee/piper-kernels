"""Triton JIT kernels for standalone exact ``vocab_topk`` (``1 <= k <= 64``)."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import f32_to_sortable_u32

from ._primitives import (
    _U32_NEG_INF,
    _U32_POS_INF,
    _merge_chunk_histograms,
    _pack_topk_keys,
    _radix_find_topk_threshold,
    _unpack_topk_keys,
)


@triton.jit
def sampling_topk_stage1_reduce_kernel(
    chunk_max_ptr,
    chunk_arg_ptr,
    chunk_anchor_ptr,
    chunk_hist_ptr,
    out_vals_ptr,
    out_ids_ptr,
    cnt_ptr,
    tau_ptr,
    fb_bounds_ptr,
    resolved_ptr,
    k,
    num_chunks,
    is_k1: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
    hist_bins: tl.constexpr,
    bin_scale: tl.constexpr,
    max_chunks: tl.constexpr,
    chunk_tile: tl.constexpr,
):
    """Stage 1b for ``vocab_topk``: reduce chunks, resolve k=1/all--inf, merge hist, pick tau."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    row_c_base = row_i64 * num_chunks
    offs_c = tl.arange(0, max_chunks)
    c_valid = offs_c < num_chunks

    cm = tl.load(chunk_max_ptr + row_c_base + offs_c, mask=c_valid, other=-float("inf"))
    ck = tl.load(chunk_arg_ptr + row_c_base + offs_c, mask=c_valid, other=0).to(
        tl.uint64, bitcast=True
    )
    g_max = tl.max(cm, axis=0)
    best_key = tl.max(ck, axis=0)
    top1_id = (
        (tl.cast(0xFFFFFFFF, tl.uint32) - (best_key & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        if best_key != tl.cast(0, tl.uint64)
        else tl.cast(0, tl.int32)
    )

    if is_k1:
        tl.store(out_vals_ptr + row_i64, g_max.to(out_vals_ptr.dtype.element_ty))
        tl.store(out_ids_ptr + row_i64, top1_id.to(tl.int64))
    else:
        k_i64 = tl.cast(k, tl.int64)
        if g_max == -float("inf"):
            offs_k = tl.arange(0, fast_k)
            k_mask = offs_k < k
            tl.store(
                out_vals_ptr + row_i64 * k_i64 + offs_k,
                tl.full([fast_k], -float("inf"), dtype=tl.float32).to(
                    out_vals_ptr.dtype.element_ty
                ),
                mask=k_mask,
            )
            tl.store(out_ids_ptr + row_i64 * k_i64 + offs_k, offs_k.to(tl.int64), mask=k_mask)
            tl.store(tau_ptr + row_i64, tl.cast(float("inf"), tl.float32))
            tl.store(resolved_ptr + row_i64, tl.cast(1, tl.int32))
            return

        inv_scale: tl.constexpr = 1.0 / bin_scale
        last_bin: tl.constexpr = hist_bins - 1
        lattice_ok = tl.abs(g_max) <= 1e5
        g_anchor = tl.where(lattice_ok, tl.ceil(g_max * bin_scale) * inv_scale, g_max)
        h_total = _merge_chunk_histograms(
            chunk_anchor_ptr,
            chunk_hist_ptr,
            row_c_base,
            g_anchor,
            num_chunks,
            hist_bins=hist_bins,
            bin_scale=bin_scale,
            chunk_tile=chunk_tile,
        )

        total_finite = tl.sum(h_total, axis=0).to(tl.int64)
        min_all_u = tl.cast(_U32_NEG_INF, tl.int64)
        max_all_u = tl.cast(_U32_POS_INF, tl.int64)
        max_u_i64 = tl.minimum(f32_to_sortable_u32(g_max).to(tl.int64), max_all_u)

        if (not lattice_ok) | (total_finite < k_i64):
            tau = tl.cast(float("inf"), tl.float32)
            fb_lo_u = min_all_u
            fb_hi_u = max_u_i64
        else:
            offs_h = tl.arange(0, hist_bins)
            cum = tl.cumsum(h_total, axis=0).to(tl.int64)
            hit = (offs_h < last_bin) & (cum >= k_i64)
            b_cut = tl.min(tl.where(hit, offs_h, last_bin), axis=0)
            n_cand = tl.sum(tl.where(offs_h == b_cut, cum, tl.cast(0, tl.int64)), axis=0)
            eps = tl.maximum(1e-4, tl.abs(g_max) * 1e-5)
            tau_cut = g_anchor - (b_cut + 1).to(tl.float32) * inv_scale - eps

            if total_finite <= compact_cap:
                tau = tl.cast(-float("inf"), tl.float32)
            elif (b_cut < last_bin) & (n_cand <= compact_cap):
                tau = tau_cut
            else:
                tau = tl.cast(float("inf"), tl.float32)

            eps_b = tl.maximum(1e-3, tl.abs(g_max) * 1e-4)
            hi_f = tl.minimum(g_max, g_anchor - b_cut.to(tl.float32) * inv_scale + eps_b)
            fb_hi_u = tl.minimum(f32_to_sortable_u32(hi_f).to(tl.int64), max_u_i64)
            lo_f = g_anchor - (b_cut + 1).to(tl.float32) * inv_scale - eps_b
            lo_raw = tl.where(b_cut < last_bin, f32_to_sortable_u32(lo_f).to(tl.int64), min_all_u)
            fb_lo_u = tl.minimum(tl.maximum(lo_raw, min_all_u), fb_hi_u)

        tl.store(tau_ptr + row_i64, tau)
        fb_base = row_i64 * 2
        tl.store(fb_bounds_ptr + fb_base + 0, fb_lo_u)
        tl.store(fb_bounds_ptr + fb_base + 1, fb_hi_u)
        tl.store(cnt_ptr + row_i64, tl.cast(0, tl.int32))
        tl.store(resolved_ptr + row_i64, tl.cast(0, tl.int32))


@triton.jit
def sampling_topk_stage4_top64_kernel(
    cand_keys_ptr,
    cnt_ptr,
    tau_ptr,
    out_vals_ptr,
    out_ids_ptr,
    resolved_ptr,
    k,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Stage 4 for ``vocab_topk``: ``tl.topk(256, 64)`` and write sorted ``(vals, ids)``."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    if tl.load(resolved_ptr + row_i64) != 0:
        return
    if tl.load(tau_ptr + row_i64) == float("inf"):
        return

    actual_cnt = tl.load(cnt_ptr + row_i64)
    if (actual_cnt < k) | (actual_cnt > compact_cap):
        return

    offs_c = tl.arange(0, compact_cap)
    cand_keys = tl.load(
        cand_keys_ptr + row_i64 * compact_cap + offs_c,
        mask=offs_c < actual_cnt,
        other=0,
    ).to(tl.uint64, bitcast=True)
    top_keys = tl.topk(cand_keys, fast_k, descending=True)
    vals, ids, _finite_k = _unpack_topk_keys(top_keys)

    offs_k = tl.arange(0, fast_k)
    k_mask = offs_k < k
    k_i64 = tl.cast(k, tl.int64)
    tl.store(
        out_vals_ptr + row_i64 * k_i64 + offs_k,
        vals.to(out_vals_ptr.dtype.element_ty),
        mask=k_mask,
    )
    tl.store(out_ids_ptr + row_i64 * k_i64 + offs_k, ids.to(tl.int64), mask=k_mask)
    tl.store(resolved_ptr + row_i64, tl.cast(1, tl.int32))


@triton.jit
def sampling_topk_stage5_fallback_kernel(
    logits_ptr,
    fb_bounds_ptr,
    resolved_ptr,
    cand_keys_ptr,
    out_vals_ptr,
    out_ids_ptr,
    vocab_size,
    k,
    stride_logits_row,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
    block_v: tl.constexpr,
    radix_bins: tl.constexpr,
):
    """Guarded Stage 5: exact 8-bit radix top-k over ``[-inf, +inf]`` for unresolved rows."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    if tl.load(resolved_ptr + row_i64) != 0:
        return

    logits_row_ptr = logits_ptr + row_i64 * stride_logits_row
    keys_row_ptr = cand_keys_ptr + row_i64 * compact_cap
    total_tiles = tl.cdiv(vocab_size, block_v)
    k_i64 = tl.cast(k, tl.int64)
    min_all_u = tl.cast(_U32_NEG_INF, tl.int64)
    max_all_u = tl.cast(_U32_POS_INF, tl.int64)

    if k_i64 < tl.cast(vocab_size, tl.int64):
        fb_base = row_i64 * 2
        tau_k_u, best_n_gt, found_k = _radix_find_topk_threshold(
            logits_row_ptr,
            logits_row_ptr,
            logits_row_ptr,
            logits_row_ptr,
            vocab_size,
            k_i64,
            tl.load(fb_bounds_ptr + fb_base + 0),
            tl.load(fb_bounds_ptr + fb_base + 1),
            min_all_u,
            max_all_u,
            False,
            0,
            0.0,
            0.0,
            1.0,
            1.0,
            has_bitmask=False,
            penalty_state_mode=0,
            has_intra_round=False,
            include_infs=True,
            block_v=block_v,
            radix_bins=radix_bins,
        )
        tie_quota_k = tl.where(found_k, k_i64 - best_n_gt, tl.cast(vocab_size, tl.int64))
    else:
        tau_k_u = min_all_u
        tie_quota_k = tl.cast(vocab_size, tl.int64)

    tau_k_u32 = tau_k_u.to(tl.uint32)
    eq_seen = tl.cast(0, tl.int64)
    write_pos = tl.cast(0, tl.int64)
    for tile_idx in range(total_tiles):
        if write_pos < k_i64:
            offs = tile_idx * block_v + tl.arange(0, block_v)
            valid = offs < vocab_size
            z = tl.load(logits_row_ptr + offs.to(tl.int64), mask=valid, other=-float("inf")).to(
                tl.float32
            )
            u32 = f32_to_sortable_u32(z)
            is_gt = valid & (u32 > tau_k_u32)
            is_eq = valid & (u32 == tau_k_u32)
            eq_cnt = tl.sum(is_eq.to(tl.int32), axis=0)
            if eq_cnt > 0:
                eq_cnt64 = eq_cnt.to(tl.int64)
                if eq_seen + eq_cnt64 <= tie_quota_k:
                    take_eq = is_eq
                elif eq_seen >= tie_quota_k:
                    take_eq = tl.zeros([block_v], dtype=tl.int1)
                else:
                    eq_rank = eq_seen + tl.cumsum(is_eq.to(tl.int32), axis=0).to(tl.int64) - 1
                    take_eq = is_eq & (eq_rank < tie_quota_k)
                eq_seen += eq_cnt64
            else:
                take_eq = tl.zeros([block_v], dtype=tl.int1)

            take = is_gt | take_eq
            take_cnt = tl.sum(take.to(tl.int32), axis=0)
            if take_cnt > 0:
                local_pos = tl.cumsum(take.to(tl.int32), axis=0).to(tl.int64) - 1
                dst = write_pos + local_pos
                keys = _pack_topk_keys(z, offs, take)
                tl.store(
                    keys_row_ptr + dst, keys.to(tl.int64, bitcast=True), mask=take & (dst < k_i64)
                )
                write_pos += take_cnt.to(tl.int64)

    offs_k = tl.arange(0, fast_k)
    k_mask = offs_k < k
    keys = tl.load(keys_row_ptr + offs_k, mask=k_mask, other=0).to(tl.uint64, bitcast=True)
    vals, ids, _finite_k = _unpack_topk_keys(tl.sort(keys, descending=True))
    tl.store(
        out_vals_ptr + row_i64 * k_i64 + offs_k,
        vals.to(out_vals_ptr.dtype.element_ty),
        mask=k_mask,
    )
    tl.store(out_ids_ptr + row_i64 * k_i64 + offs_k, ids.to(tl.int64), mask=k_mask)
