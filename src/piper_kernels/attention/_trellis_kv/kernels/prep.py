"""Pure shared Triton GPU query-prep and sparse tail-mask kernel for Trellis KV."""

# Triton JIT kernels use wide pointer signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_launch_dependents, round_to_int8

from ._primitives import LOG2E, _signed_hadamard_signs, _wht_warp32


@triton.jit
def _or_u32(a, b):
    """Associative bitwise OR reduction helper for sparse-tail block bitmasks."""
    return a | b


@triton.jit
def trellis_kv_prep_query_int8_kernel(
    q_ptr,  # [B, seq_q, Hq, D] fp16/bf16 (strided outer dims)
    q_int8_ptr,  # [B, H_eff, M_pad, D] int8 contiguous
    q_scale_ptr,  # [B, H_eff, M_pad] fp32 contiguous (pre-scaled by sm_scale * LOG2E)
    q_sb,
    q_sh,
    q_ss,
    num_q_heads,
    num_kv_heads,
    seq_q,
    m_pad,
    sm_scale,
    q_prep_ctas,
    num_pages_ptr,  # [B] int32 (used when HAS_TAIL_MASK)
    bt_ptr,  # [B, (seq_q,) (Hkv,) max_blocks] int32 (used when HAS_TAIL_MASK)
    nb_ptr,  # [B, (seq_q,)] int32 (used when HAS_TAIL_MASK)
    tail_mask_ptr,  # [B, (seq_q,) (Hkv,) mask_words] int32 contiguous (used when HAS_TAIL_MASK)
    bt_sb,
    bt_sh,
    bt_sq,
    nb_sb,
    nb_sq,
    max_pages,
    max_blocks,
    tail_mask_words,
    gqa: tl.constexpr,
    pack_gqa: tl.constexpr,
    head_dim: tl.constexpr,
    pack_per_query: tl.constexpr = False,
    m_pad_per_q: tl.constexpr = 1,
    frozen_group_q: tl.constexpr = 1,
    pdl_launch_dependents: tl.constexpr = False,
    pdl_max_grid_x: tl.constexpr = 0,
    has_q_prep: tl.constexpr = True,
    has_tail_mask: tl.constexpr = False,
    sparse_per_head: tl.constexpr = False,
    sparse_per_query: tl.constexpr = False,
    blks_per_page: tl.constexpr = 16,
    has_num_pages: tl.constexpr = False,
    has_num_blocks: tl.constexpr = True,
    accelerator_backend: tl.constexpr = "cuda",
):
    """Apply signed-RHT INT8 query prep and/or sparse live-tail block bitmask packing."""
    gdc_launch_dependents(pdl_launch_dependents, pdl_max_grid_x)
    row_global = tl.program_id(0).to(tl.int64)

    if has_q_prep:  # noqa: SIM102
        if (not has_tail_mask) or (row_global < q_prep_ctas):
            m = row_global % m_pad
            bh_eff = row_global // m_pad
            num_eff_heads = num_kv_heads if (pack_gqa or pack_per_query) else num_q_heads
            b = bh_eff // num_eff_heads
            h_eff = bh_eff % num_eff_heads
            if has_num_pages:  # noqa: SIM102 - guard dummy pointer in Triton JIT
                if tl.load(num_pages_ptr + b).to(tl.int32) <= 0:
                    return
            d = tl.arange(0, head_dim)

            if pack_per_query:
                if frozen_group_q > 1:
                    grp = m // m_pad_per_q
                    rem = m % m_pad_per_q
                    q_loc = rem // gqa
                    g = rem % gqa
                    sq = grp * frozen_group_q + q_loc
                    valid = (q_loc < frozen_group_q) & (sq < seq_q)
                else:
                    sq = m // m_pad_per_q
                    g = m % m_pad_per_q
                    valid = (sq < seq_q) & (g < gqa)
                hq = h_eff * gqa + g
            elif pack_gqa:
                m_real = gqa * seq_q
                valid = m < m_real
                g = m // seq_q
                sq = m % seq_q
                hq = h_eff * gqa + g
            else:
                valid = m < seq_q
                sq = m
                hq = h_eff

            if not valid:
                tl.store(
                    q_int8_ptr + row_global * head_dim + d, tl.zeros((head_dim,), dtype=tl.int8)
                )
                tl.store(q_scale_ptr + row_global, 0.0)
            else:
                signs_v = _signed_hadamard_signs(d, head_dim)
                q_f = tl.load(q_ptr + b * q_sb + hq * q_sh + sq * q_ss + d).to(tl.float32) * signs_v
                q_rot = _wht_warp32(q_f, head_dim, accelerator_backend)

                amax = tl.max(tl.abs(q_rot), axis=0)
                q_s = tl.maximum(amax * (1.0 / 127.0), 1e-12)
                q_q = round_to_int8(q_rot * (1.0 / q_s), symmetric=True)
                tl.store(q_int8_ptr + row_global * head_dim + d, q_q)
                tl.store(q_scale_ptr + row_global, q_s * sm_scale * LOG2E)

    if has_tail_mask:  # noqa: SIM102
        if (not has_q_prep) or (row_global >= q_prep_ctas):
            tail_pid = (row_global - q_prep_ctas) if has_q_prep else row_global
            w_idx = tail_pid % tail_mask_words
            rem = tail_pid // tail_mask_words
            if sparse_per_head:
                h_kv = rem % num_kv_heads
                rem = rem // num_kv_heads
            else:
                h_kv = tl.zeros((), dtype=tl.int64)
            if sparse_per_query:
                q_idx = rem % seq_q
                b = rem // seq_q
            else:
                q_idx = tl.zeros((), dtype=tl.int64)
                b = rem

            active_pages = tl.maximum(
                0, tl.minimum(tl.load(num_pages_ptr + b).to(tl.int32), max_pages)
            )
            word_blk_start = active_pages.to(tl.int64) * blks_per_page + w_idx * 32
            if has_num_blocks:
                nb_off = b * nb_sb + (q_idx * nb_sq if sparse_per_query else 0)
                active_blks = tl.maximum(
                    0, tl.minimum(tl.load(nb_ptr + nb_off).to(tl.int32), max_blocks)
                )
            else:
                active_blks = tl.zeros((), dtype=tl.int32) + max_blocks

            scan_blk: tl.constexpr = 256
            scan_lim = tl.where(word_blk_start <= 0x7FFFFFFF, active_blks, 0)
            t0_u32 = word_blk_start.to(tl.uint32)
            bt_base = (
                bt_ptr
                + b * bt_sb
                + (q_idx * bt_sq if sparse_per_query else 0)
                + (h_kv * bt_sh if sparse_per_head else 0)
            )
            word_mask = tl.zeros((), dtype=tl.uint32)
            for s_base in range(0, scan_lim, scan_blk):
                s_offs = s_base + tl.arange(0, scan_blk)
                s_ok = s_offs < active_blks
                blk_val = tl.load(bt_base + s_offs.to(tl.int64), mask=s_ok, other=-1).to(tl.int32)
                rel_u32 = blk_val.to(tl.uint32) - t0_u32
                in_word = s_ok & (blk_val >= 0) & (rel_u32 < 32)
                safe_rel = tl.where(in_word, rel_u32, 0)
                bit = tl.where(
                    in_word,
                    tl.full((scan_blk,), 1, dtype=tl.uint32) << safe_rel,
                    tl.zeros((scan_blk,), dtype=tl.uint32),
                )
                word_mask = word_mask | tl.reduce(bit, axis=0, combine_fn=_or_u32)

            tl.store(tail_mask_ptr + tail_pid, word_mask.to(tl.int32))


__all__ = ["trellis_kv_prep_query_int8_kernel"]
