"""Triton JIT kernels for standalone exact ``vocab_topk`` (``1 <= k <= 64``)."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import (
    f32_to_sortable_u32,
    pack_f32_topk_key,
    splitk_tile_bounds,
    unpack_f32_topk_key,
)

from ._fallback import _radix_find_topk_threshold, _topk_tie_quota_mask
from ._primitives import (
    _U32_NEG_INF,
    _U32_POS_INF,
    _apply_logit_transforms,
    _bins_to_u32_bracket,
    _load_compacted_top64,
    _merge_chunk_histograms,
    _reduce_chunk_max_and_argmax,
    _shift_update_chunk_hist,
    _snap_hist_anchor,
)


@triton.jit
def _load_topk_logits_tile(
    logits_row_ptr,
    tile_idx,
    vocab_size,
    logit_scale,
    logit_softcap,
    accelerator_backend: tl.constexpr,
    block_v: tl.constexpr,
):
    offs = tile_idx * block_v + tl.arange(0, block_v)
    valid = offs < vocab_size
    load_other: tl.constexpr = (
        0.0 if ((logit_scale is not None) or (logit_softcap is not None)) else -float("inf")
    )
    z = tl.load(logits_row_ptr + offs.to(tl.int64), mask=valid, other=load_other).to(tl.float32)
    z = _apply_logit_transforms(
        z, valid, logit_scale, logit_softcap, accelerator_backend=accelerator_backend
    )
    return z, offs, valid


@triton.jit
def _store_topk_row(out_vals_ptr, out_ids_ptr, row_i64, k, vals, ids, fast_k: tl.constexpr):
    """Store masked ``k <= fast_k`` top-k ``(vals, ids)`` for one flattened row."""
    offs_k = tl.arange(0, fast_k)
    k_mask = offs_k < k
    k_i64 = tl.cast(k, tl.int64)
    tl.store(
        out_vals_ptr + row_i64 * k_i64 + offs_k,
        vals.to(out_vals_ptr.dtype.element_ty),
        mask=k_mask,
    )
    tl.store(out_ids_ptr + row_i64 * k_i64 + offs_k, ids.to(tl.int64), mask=k_mask)


@triton.jit
def sampling_topk_stats_kernel(
    logits_ptr,
    chunk_max_ptr,
    chunk_arg_ptr,
    chunk_anchor_ptr,
    chunk_hist_ptr,
    vocab_size,
    num_chunks,
    stride_logits_row,
    logit_scale,
    logit_softcap,
    need_hist: tl.constexpr,
    accelerator_backend: tl.constexpr,
    block_v: tl.constexpr,
    hist_bins: tl.constexpr,
    bin_scale: tl.constexpr,
):
    """Chunked raw-logit max, argmax key, and gap histogram for ``vocab_topk``."""
    row = tl.program_id(0)
    chunk_id = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    logits_row_ptr = logits_ptr + row_i64 * stride_logits_row
    total_tiles = tl.cdiv(vocab_size, block_v)
    t_start, t_end = splitk_tile_bounds(total_tiles, chunk_id, num_chunks)

    chunk_max = tl.cast(-float("inf"), tl.float32)
    best_key = tl.cast(0, tl.uint64)
    anchor = tl.cast(-float("inf"), tl.float32)
    h = tl.zeros([hist_bins], dtype=tl.int32)
    offs_h = tl.arange(0, hist_bins)

    for tile_idx in range(t_start, t_end):
        z, offs, valid = _load_topk_logits_tile(
            logits_row_ptr,
            tile_idx,
            vocab_size,
            logit_scale,
            logit_softcap,
            accelerator_backend=accelerator_backend,
            block_v=block_v,
        )
        tile_max = tl.max(z)
        if tile_max > -float("inf"):
            if tile_max >= chunk_max:
                tile_arg = tl.min(tl.where(valid & (z == tile_max), offs, vocab_size))
                best_key = tl.maximum(best_key, pack_f32_topk_key(tile_max, tile_arg))
            chunk_max = tl.maximum(chunk_max, tile_max)
            if need_hist:
                h, anchor = _shift_update_chunk_hist(
                    h,
                    anchor,
                    tile_max,
                    z,
                    valid,
                    block_v=block_v,
                    hist_bins=hist_bins,
                    bin_scale=bin_scale,
                )

    out_slot = row_i64 * num_chunks + chunk_id.to(tl.int64)
    tl.store(chunk_max_ptr + out_slot, chunk_max)
    tl.store(chunk_arg_ptr + out_slot, best_key.to(tl.int64, bitcast=True))
    if need_hist:
        tl.store(chunk_anchor_ptr + out_slot, anchor)
        tl.store(chunk_hist_ptr + out_slot * hist_bins + offs_h, h)


@triton.jit
def sampling_topk_reduce_kernel(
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
    """Reduce chunks, resolve k=1/all--inf, merge hist, and pick tau for ``vocab_topk``."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    row_c_base = row_i64 * num_chunks
    _cm, _c_valid, g_max, top1_id = _reduce_chunk_max_and_argmax(
        chunk_max_ptr, chunk_arg_ptr, row_c_base, num_chunks, max_chunks=max_chunks
    )

    if is_k1:
        tl.store(out_vals_ptr + row_i64, g_max.to(out_vals_ptr.dtype.element_ty))
        tl.store(out_ids_ptr + row_i64, top1_id.to(tl.int64))
    else:
        k_i64 = tl.cast(k, tl.int64)
        if g_max == -float("inf"):
            offs_k = tl.arange(0, fast_k)
            _store_topk_row(
                out_vals_ptr,
                out_ids_ptr,
                row_i64,
                k,
                tl.full([fast_k], -float("inf"), dtype=tl.float32),
                offs_k,
                fast_k=fast_k,
            )
            tl.store(tau_ptr + row_i64, tl.cast(float("inf"), tl.float32))
            tl.store(resolved_ptr + row_i64, tl.cast(1, tl.int32))
            return

        inv_scale: tl.constexpr = 1.0 / bin_scale
        last_bin: tl.constexpr = hist_bins - 1
        lattice_ok = tl.abs(g_max) <= 1e5
        g_anchor = _snap_hist_anchor(g_max, 1e5, bin_scale=bin_scale)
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

            fb_lo_u, fb_hi_u = _bins_to_u32_bracket(
                g_max,
                g_anchor,
                b_cut,
                b_cut,
                min_all_u,
                max_u_i64,
                hist_bins=hist_bins,
                bin_scale=bin_scale,
            )

        tl.store(tau_ptr + row_i64, tau)
        fb_base = row_i64 * 2
        tl.store(fb_bounds_ptr + fb_base + 0, fb_lo_u)
        tl.store(fb_bounds_ptr + fb_base + 1, fb_hi_u)
        tl.store(cnt_ptr + row_i64, tl.cast(0, tl.int32))
        tl.store(resolved_ptr + row_i64, tl.cast(0, tl.int32))


@triton.jit
def sampling_topk_compact_kernel(
    logits_ptr,
    tau_ptr,
    cnt_ptr,
    cand_keys_ptr,
    vocab_size,
    num_chunks,
    stride_logits_row,
    logit_scale,
    logit_softcap,
    accelerator_backend: tl.constexpr,
    block_v: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Pass 2 for ``vocab_topk``: compact raw tokens with ``z >= tau`` into ``cand_keys``."""
    row = tl.program_id(0)
    chunk_id = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    tau = tl.load(tau_ptr + row_i64)
    if tau == float("inf"):
        return

    logits_row_ptr = logits_ptr + row_i64 * stride_logits_row
    total_tiles = tl.cdiv(vocab_size, block_v)
    t_start, t_end = splitk_tile_bounds(total_tiles, chunk_id, num_chunks)
    cand_row_ptr = cand_keys_ptr + row_i64 * compact_cap

    for tile_idx in range(t_start, t_end):
        z, offs, valid = _load_topk_logits_tile(
            logits_row_ptr,
            tile_idx,
            vocab_size,
            logit_scale,
            logit_softcap,
            accelerator_backend=accelerator_backend,
            block_v=block_v,
        )
        tile_max = tl.max(z)
        if (tile_max > -float("inf")) & (tile_max >= tau):
            hit = valid & (z > -float("inf")) & (z >= tau)
            pos = tl.atomic_add(
                cnt_ptr + row_i64 + tl.zeros(z.shape, dtype=tl.int64),
                tl.full(z.shape, 1, dtype=tl.int32),
                mask=hit,
            )
            ok = hit & (pos < compact_cap)
            keys = pack_f32_topk_key(z, offs, hit)
            tl.store(cand_row_ptr + pos.to(tl.int64), keys.to(tl.int64, bitcast=True), mask=ok)


@triton.jit
def sampling_topk_top64_kernel(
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
    """Fast path for ``vocab_topk``: ``tl.topk(256, 64)`` and write sorted ``(vals, ids)``."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    if tl.load(resolved_ptr + row_i64) != 0:
        return
    if tl.load(tau_ptr + row_i64) == float("inf"):
        return

    actual_cnt = tl.load(cnt_ptr + row_i64)
    if (actual_cnt < k) | (actual_cnt > compact_cap):
        return

    vals, ids = _load_compacted_top64(
        cand_keys_ptr, row_i64, actual_cnt, fast_k=fast_k, compact_cap=compact_cap
    )
    _store_topk_row(out_vals_ptr, out_ids_ptr, row_i64, k, vals, ids, fast_k=fast_k)
    tl.store(resolved_ptr + row_i64, tl.cast(1, tl.int32))


@triton.jit
def sampling_topk_fallback_kernel(
    logits_ptr,
    fb_bounds_ptr,
    resolved_ptr,
    cand_keys_ptr,
    out_vals_ptr,
    out_ids_ptr,
    vocab_size,
    k,
    stride_logits_row,
    logit_scale,
    logit_softcap,
    accelerator_backend: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
    block_v: tl.constexpr,
    radix_bins: tl.constexpr,
):
    """Guarded fallback: exact 8-bit radix top-k over ``[-inf, +inf]`` for unresolved rows."""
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
            logit_scale,
            logit_softcap,
            has_bitmask=False,
            penalty_state_mode=0,
            has_intra_round=False,
            accelerator_backend=accelerator_backend,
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
            z, offs, valid = _load_topk_logits_tile(
                logits_row_ptr,
                tile_idx,
                vocab_size,
                logit_scale,
                logit_softcap,
                accelerator_backend=accelerator_backend,
                block_v=block_v,
            )
            u32 = f32_to_sortable_u32(z)
            take, eq_seen = _topk_tie_quota_mask(valid, u32, tau_k_u32, tie_quota_k, eq_seen)
            take_cnt = tl.sum(take.to(tl.int32), axis=0)
            if take_cnt > 0:
                local_pos = tl.cumsum(take.to(tl.int32), axis=0).to(tl.int64) - 1
                dst = write_pos + local_pos
                keys = pack_f32_topk_key(z, offs, take)
                tl.store(
                    keys_row_ptr + dst, keys.to(tl.int64, bitcast=True), mask=take & (dst < k_i64)
                )
                write_pos += take_cnt.to(tl.int64)

    offs_k = tl.arange(0, fast_k)
    keys = tl.load(keys_row_ptr + offs_k, mask=offs_k < k, other=0).to(tl.uint64, bitcast=True)
    vals, ids = unpack_f32_topk_key(tl.sort(keys, descending=True))
    _store_topk_row(out_vals_ptr, out_ids_ptr, row_i64, k, vals, ids, fast_k=fast_k)
