"""Pure shared Triton GPU query-prep and sparse tail-mask kernel for Trellis KV."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_launch_dependents

from ._primitives import LOG2E, _signed_hadamard_signs, _wht_inreg_rows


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
    Hq,
    Hkv,
    seq_q,
    M_pad,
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
    GQA: tl.constexpr,
    PACK_GQA: tl.constexpr,
    D: tl.constexpr,
    PACK_PER_QUERY: tl.constexpr = False,
    M_PAD_PER_Q: tl.constexpr = 1,
    FROZEN_GROUP_Q: tl.constexpr = 1,
    PDL_LAUNCH_DEPENDENTS: tl.constexpr = False,
    PDL_MAX_GRID_X: tl.constexpr = 0,
    HAS_Q_PREP: tl.constexpr = True,
    HAS_TAIL_MASK: tl.constexpr = False,
    SPARSE_PER_HEAD: tl.constexpr = False,
    SPARSE_PER_QUERY: tl.constexpr = False,
    BLKS4_PER_PAGE: tl.constexpr = 16,
    done_cnt_ptr=None,
    total_tokens=0,
    ZERO_DONE_CNT: tl.constexpr = False,
):
    """Apply signed-RHT INT8 query prep and/or sparse live-tail 4-token block bitmask packing."""
    gdc_launch_dependents(PDL_LAUNCH_DEPENDENTS, PDL_MAX_GRID_X)
    row_global = tl.program_id(0).to(tl.int64)

    if ZERO_DONE_CNT:  # noqa: SIM102
        if row_global == 0:
            for t0 in range(0, total_tokens, 256):
                offs = t0 + tl.arange(0, 256)
                tl.store(done_cnt_ptr + offs, 0, mask=offs < total_tokens)

    if HAS_Q_PREP:  # noqa: SIM102
        if (not HAS_TAIL_MASK) or (row_global < q_prep_ctas):
            m = row_global % M_pad
            bh_eff = row_global // M_pad
            H_eff = Hkv if (PACK_GQA or PACK_PER_QUERY) else Hq
            b = bh_eff // H_eff
            h_eff = bh_eff % H_eff
            d = tl.arange(0, D)

            if PACK_PER_QUERY:
                if FROZEN_GROUP_Q > 1:
                    grp = m // M_PAD_PER_Q
                    rem = m % M_PAD_PER_Q
                    q_loc = rem // GQA
                    g = rem % GQA
                    sq = grp * FROZEN_GROUP_Q + q_loc
                    valid = (q_loc < FROZEN_GROUP_Q) & (sq < seq_q)
                else:
                    sq = m // M_PAD_PER_Q
                    g = m % M_PAD_PER_Q
                    valid = (sq < seq_q) & (g < GQA)
                hq = h_eff * GQA + g
            elif PACK_GQA:
                M_real = GQA * seq_q
                valid = m < M_real
                g = m // seq_q
                sq = m % seq_q
                hq = h_eff * GQA + g
            else:
                valid = m < seq_q
                sq = m
                hq = h_eff

            if not valid:
                tl.store(q_int8_ptr + row_global * D + d, tl.zeros((D,), dtype=tl.int8))
                tl.store(q_scale_ptr + row_global, 0.0)
            else:
                signs_v = _signed_hadamard_signs(d, D)
                q_f = tl.load(q_ptr + b * q_sb + hq * q_sh + sq * q_ss + d).to(tl.float32) * signs_v
                q_rot = tl.reshape(_wht_inreg_rows(tl.reshape(q_f, (1, D)), 1, D), (D,))

                amax = tl.max(tl.abs(q_rot), axis=0)
                q_s = tl.maximum(amax * (1.0 / 127.0), 1e-12)
                q_q = tl.floor(q_rot * (1.0 / q_s) + 0.5)
                q_q = tl.minimum(tl.maximum(q_q, -127.0), 127.0).to(tl.int8)
                tl.store(q_int8_ptr + row_global * D + d, q_q)
                tl.store(q_scale_ptr + row_global, q_s * sm_scale * LOG2E)

    if HAS_TAIL_MASK:  # noqa: SIM102
        if (not HAS_Q_PREP) or (row_global >= q_prep_ctas):
            tail_pid = (row_global - q_prep_ctas) if HAS_Q_PREP else row_global
            w_idx = tail_pid % tail_mask_words
            rem = tail_pid // tail_mask_words
            if SPARSE_PER_HEAD:
                h_kv = rem % Hkv
                rem = rem // Hkv
            else:
                h_kv = tl.zeros((), dtype=tl.int64)
            if SPARSE_PER_QUERY:
                q_idx = rem % seq_q
                b = rem // seq_q
            else:
                q_idx = tl.zeros((), dtype=tl.int64)
                b = rem

            active_pages = tl.maximum(
                0, tl.minimum(tl.load(num_pages_ptr + b).to(tl.int32), max_pages)
            )
            word_blk_start = active_pages.to(tl.int64) * BLKS4_PER_PAGE + w_idx * 32
            nb_off = b * nb_sb + (q_idx * nb_sq if SPARSE_PER_QUERY else 0)
            active_blks = tl.maximum(
                0, tl.minimum(tl.load(nb_ptr + nb_off).to(tl.int32), max_blocks)
            )

            SCAN_BLK: tl.constexpr = 256
            scan_lim = tl.where(word_blk_start <= 0x7FFFFFFF, active_blks, 0)
            t0_u32 = word_blk_start.to(tl.uint32)
            bt_base = (
                bt_ptr
                + b * bt_sb
                + (q_idx * bt_sq if SPARSE_PER_QUERY else 0)
                + (h_kv * bt_sh if SPARSE_PER_HEAD else 0)
            )
            word_mask = tl.zeros((), dtype=tl.uint32)
            for s_base in range(0, scan_lim, SCAN_BLK):
                s_offs = s_base + tl.arange(0, SCAN_BLK)
                s_ok = s_offs < active_blks
                blk_val = tl.load(bt_base + s_offs.to(tl.int64), mask=s_ok, other=-1).to(tl.int32)
                rel_u32 = blk_val.to(tl.uint32) - t0_u32
                in_word = s_ok & (blk_val >= 0) & (rel_u32 < 32)
                safe_rel = tl.where(in_word, rel_u32, 0)
                bit = tl.where(
                    in_word,
                    tl.full((SCAN_BLK,), 1, dtype=tl.uint32) << safe_rel,
                    tl.zeros((SCAN_BLK,), dtype=tl.uint32),
                )
                word_mask = word_mask | tl.reduce(bit, axis=0, combine_fn=_or_u32)

            tl.store(tail_mask_ptr + tail_pid, word_mask.to(tl.int32))


__all__ = ["trellis_kv_prep_query_int8_kernel"]
