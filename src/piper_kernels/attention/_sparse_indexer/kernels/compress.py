"""Qwen4 block-key compression (pool -> RMSNorm -> group-start M-RoPE) and open-tail kernels."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from ._common import _as_f32, _as_i64, _round_symmetric_i8


@triton.jit
def _compress_one_group(
    raw_k_ptr,
    tail_k_ptr,
    pooled_k_ptr,
    key_scales_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    norm_w_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_pkb,
    stride_pkblk,
    stride_ksb,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tsb,
    b_idx,
    g_idx,
    old_blocks,
    old_tail_len,
    max_blocks,
    k_group,
    D_idx,
    D_rope,
    norm_eps,
    weight_offset,
    HAS_TAIL: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_PASS: tl.constexpr,
    QUANTIZE_INT8: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    PASS_PAD: tl.constexpr,
):
    """Compress one ``k_group``-token block: mean -> optional RMSNorm -> group-start RoPE."""
    dest_block = old_blocks + g_idx
    if dest_block >= max_blocks:
        return

    b_i64 = _as_i64(b_idx)
    inv_k_group = 1.0 / _as_f32(k_group)

    if HAS_ROPE:
        half_rope = D_rope // 2
        r_offs = tl.arange(0, HALF_ROPE_PAD)
        r_mask = r_offs < half_rope
        r_lo = r_offs.to(tl.int64)
        r_hi = (half_rope + r_offs).to(tl.int64)

        acc_lo = tl.zeros((HALF_ROPE_PAD,), dtype=tl.float32)
        acc_hi = tl.zeros((HALF_ROPE_PAD,), dtype=tl.float32)
        if HAS_PASS:
            pass_len = D_idx - D_rope
            p_offs = tl.arange(0, PASS_PAD)
            p_mask = p_offs < pass_len
            p_d = (D_rope + p_offs).to(tl.int64)
            acc_pass = tl.zeros((PASS_PAD,), dtype=tl.float32)

        for t in range(k_group):
            vpos = g_idx * k_group + t
            if HAS_TAIL:
                if vpos < old_tail_len:
                    base = tail_k_ptr + b_i64 * stride_tkb + _as_i64(vpos) * stride_tks
                else:
                    raw_t = _as_i64(vpos - old_tail_len)
                    base = raw_k_ptr + b_i64 * stride_rkb + raw_t * stride_rks
            else:
                raw_t = _as_i64(vpos)
                base = raw_k_ptr + b_i64 * stride_rkb + raw_t * stride_rks
            acc_lo += tl.load(base + r_lo, mask=r_mask, other=0.0).to(tl.float32)
            acc_hi += tl.load(base + r_hi, mask=r_mask, other=0.0).to(tl.float32)
            if HAS_PASS:
                acc_pass += tl.load(base + p_d, mask=p_mask, other=0.0).to(tl.float32)

        acc_lo = acc_lo * inv_k_group
        acc_hi = acc_hi * inv_k_group
        if HAS_PASS:
            acc_pass = acc_pass * inv_k_group

        if HAS_NORM:
            sq = tl.sum(tl.where(r_mask, acc_lo * acc_lo + acc_hi * acc_hi, 0.0), axis=0)
            if HAS_PASS:
                sq += tl.sum(tl.where(p_mask, acc_pass * acc_pass, 0.0), axis=0)
            inv_rms = tl.rsqrt(sq / _as_f32(D_idx) + norm_eps)
            w_lo = weight_offset + tl.load(norm_w_ptr + r_lo, mask=r_mask, other=0.0).to(tl.float32)
            w_hi = weight_offset + tl.load(norm_w_ptr + r_hi, mask=r_mask, other=0.0).to(tl.float32)
            acc_lo = (acc_lo * inv_rms) * w_lo
            acc_hi = (acc_hi * inv_rms) * w_hi
            if HAS_PASS:
                w_p = weight_offset + tl.load(norm_w_ptr + p_d, mask=p_mask, other=0.0).to(
                    tl.float32
                )
                acc_pass = (acc_pass * inv_rms) * w_p

        if HAS_TAIL:
            if g_idx == 0 and old_tail_len > 0:
                c_base = tail_cos_ptr + b_i64 * stride_tcb
                s_base = tail_sin_ptr + b_i64 * stride_tsb
            else:
                raw_start = _as_i64(g_idx * k_group - old_tail_len)
                c_base = cos_ptr + b_i64 * stride_cb + raw_start * stride_cs
                s_base = sin_ptr + b_i64 * stride_sb + raw_start * stride_ss
        else:
            raw_start = _as_i64(g_idx * k_group)
            c_base = cos_ptr + b_i64 * stride_cb + raw_start * stride_cs
            s_base = sin_ptr + b_i64 * stride_sb + raw_start * stride_ss

        c_lo = tl.load(c_base + r_lo, mask=r_mask, other=0.0).to(tl.float32)
        c_hi = tl.load(c_base + r_hi, mask=r_mask, other=0.0).to(tl.float32)
        s_lo = tl.load(s_base + r_lo, mask=r_mask, other=0.0).to(tl.float32)
        s_hi = tl.load(s_base + r_hi, mask=r_mask, other=0.0).to(tl.float32)

        rot_lo = acc_lo * c_lo - acc_hi * s_lo
        rot_hi = acc_hi * c_hi + acc_lo * s_hi

        out_base = pooled_k_ptr + b_i64 * stride_pkb + _as_i64(dest_block) * stride_pkblk
        if QUANTIZE_INT8:
            amax = tl.max(
                tl.where(r_mask, tl.maximum(tl.abs(rot_lo), tl.abs(rot_hi)), 0.0),
                axis=0,
            )
            if HAS_PASS:
                amax = tl.maximum(amax, tl.max(tl.where(p_mask, tl.abs(acc_pass), 0.0), axis=0))
            k_sc = amax / 127.0
            inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
            tl.store(out_base + r_lo, _round_symmetric_i8(rot_lo * inv_sc), mask=r_mask)
            tl.store(out_base + r_hi, _round_symmetric_i8(rot_hi * inv_sc), mask=r_mask)
            if HAS_PASS:
                tl.store(out_base + p_d, _round_symmetric_i8(acc_pass * inv_sc), mask=p_mask)
            tl.store(key_scales_ptr + b_i64 * stride_ksb + _as_i64(dest_block), k_sc)
        else:
            out_dtype = pooled_k_ptr.dtype.element_ty
            tl.store(out_base + r_lo, rot_lo.to(out_dtype), mask=r_mask)
            tl.store(out_base + r_hi, rot_hi.to(out_dtype), mask=r_mask)
            if HAS_PASS:
                tl.store(out_base + p_d, acc_pass.to(out_dtype), mask=p_mask)
    else:
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_idx
        d_i64 = d_offs.to(tl.int64)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(k_group):
            vpos = g_idx * k_group + t
            if HAS_TAIL:
                if vpos < old_tail_len:
                    base = tail_k_ptr + b_i64 * stride_tkb + _as_i64(vpos) * stride_tks
                else:
                    raw_t = _as_i64(vpos - old_tail_len)
                    base = raw_k_ptr + b_i64 * stride_rkb + raw_t * stride_rks
            else:
                raw_t = _as_i64(vpos)
                base = raw_k_ptr + b_i64 * stride_rkb + raw_t * stride_rks
            acc += tl.load(base + d_i64, mask=d_mask, other=0.0).to(tl.float32)

        pooled = acc * inv_k_group
        if HAS_NORM:
            sq = tl.sum(tl.where(d_mask, pooled * pooled, 0.0), axis=0)
            inv_rms = tl.rsqrt(sq / _as_f32(D_idx) + norm_eps)
            w = weight_offset + tl.load(norm_w_ptr + d_i64, mask=d_mask, other=0.0).to(tl.float32)
            pooled = (pooled * inv_rms) * w

        out_base = pooled_k_ptr + b_i64 * stride_pkb + _as_i64(dest_block) * stride_pkblk
        if QUANTIZE_INT8:
            amax = tl.max(tl.where(d_mask, tl.abs(pooled), 0.0), axis=0)
            k_sc = amax / 127.0
            inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
            tl.store(out_base + d_i64, _round_symmetric_i8(pooled * inv_sc), mask=d_mask)
            tl.store(key_scales_ptr + b_i64 * stride_ksb + _as_i64(dest_block), k_sc)
        else:
            out_dtype = pooled_k_ptr.dtype.element_ty
            tl.store(out_base + d_i64, pooled.to(out_dtype), mask=d_mask)


@triton.jit
def _commit_tail_for_batch(
    raw_k_ptr,
    tail_k_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    num_tokens_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tsb,
    b_idx,
    old_tokens,
    old_tail_len,
    n_valid,
    new_blocks,
    new_tail_len,
    k_group,
    D_idx,
    D_rope,
    HAS_TAIL: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Update open-group tail buffers and committed token count for one batch item."""
    b_i64 = _as_i64(b_idx)
    if HAS_TAIL and new_tail_len > 0:
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_idx
        d_i64 = d_offs.to(tl.int64)
        if new_blocks > 0:
            tail_src_start = new_blocks * k_group - old_tail_len
            for t in range(new_tail_len):
                raw_t = _as_i64(tail_src_start + t)
                src = raw_k_ptr + b_i64 * stride_rkb + raw_t * stride_rks
                dst = tail_k_ptr + b_i64 * stride_tkb + _as_i64(t) * stride_tks
                val = tl.load(src + d_i64, mask=d_mask, other=0.0)
                tl.store(dst + d_i64, val, mask=d_mask)
            if HAS_ROPE:
                r_mask = d_offs < D_rope
                c_src = cos_ptr + b_i64 * stride_cb + _as_i64(tail_src_start) * stride_cs
                s_src = sin_ptr + b_i64 * stride_sb + _as_i64(tail_src_start) * stride_ss
                c_dst = tail_cos_ptr + b_i64 * stride_tcb
                s_dst = tail_sin_ptr + b_i64 * stride_tsb
                tl.store(c_dst + d_i64, tl.load(c_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)
                tl.store(s_dst + d_i64, tl.load(s_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)
        elif n_valid > 0:
            for t in range(n_valid):
                src = raw_k_ptr + b_i64 * stride_rkb + _as_i64(t) * stride_rks
                dst = tail_k_ptr + b_i64 * stride_tkb + _as_i64(old_tail_len + t) * stride_tks
                val = tl.load(src + d_i64, mask=d_mask, other=0.0)
                tl.store(dst + d_i64, val, mask=d_mask)
            if HAS_ROPE and old_tail_len == 0:
                r_mask = d_offs < D_rope
                c_src = cos_ptr + b_i64 * stride_cb
                s_src = sin_ptr + b_i64 * stride_sb
                c_dst = tail_cos_ptr + b_i64 * stride_tcb
                s_dst = tail_sin_ptr + b_i64 * stride_tsb
                tl.store(c_dst + d_i64, tl.load(c_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)
                tl.store(s_dst + d_i64, tl.load(s_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)

    tl.store(num_tokens_ptr + b_idx, (old_tokens + n_valid).to(tl.int32))


@triton.jit
def _compress_and_update_small_kernel(
    raw_k_ptr,
    tail_k_ptr,
    pooled_k_ptr,
    key_scales_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    norm_w_ptr,
    num_tokens_ptr,
    valid_tokens_ptr,
    out_num_blocks_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_pkb,
    stride_pkblk,
    stride_ksb,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tsb,
    seq_len,
    max_blocks,
    k_group,
    D_idx,
    D_rope,
    norm_eps,
    weight_offset,
    HAS_TAIL: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    COMMIT: tl.constexpr,
    QUANTIZE_INT8: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    PASS_PAD: tl.constexpr,
):
    """Single-launch decode / small-MTP update (``S <= k_group``): zero cross-CTA races."""
    b_idx = tl.program_id(0)
    old_tokens = tl.maximum(tl.load(num_tokens_ptr + b_idx), 0)
    if HAS_VALID_TOKENS:
        n_valid = tl.minimum(tl.maximum(tl.load(valid_tokens_ptr + b_idx), 0), seq_len)
    else:
        n_valid = seq_len

    old_blocks = old_tokens // k_group
    old_tail_len = old_tokens % k_group
    total_avail = old_tail_len + n_valid
    new_blocks = total_avail // k_group
    new_tail_len = total_avail % k_group

    for g_idx in range(new_blocks):
        _compress_one_group(
            raw_k_ptr,
            tail_k_ptr,
            pooled_k_ptr,
            key_scales_ptr,
            cos_ptr,
            sin_ptr,
            tail_cos_ptr,
            tail_sin_ptr,
            norm_w_ptr,
            stride_rkb,
            stride_rks,
            stride_tkb,
            stride_tks,
            stride_pkb,
            stride_pkblk,
            stride_ksb,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_tcb,
            stride_tsb,
            b_idx,
            g_idx,
            old_blocks,
            old_tail_len,
            max_blocks,
            k_group,
            D_idx,
            D_rope,
            norm_eps,
            weight_offset,
            HAS_TAIL=HAS_TAIL,
            HAS_NORM=HAS_NORM,
            HAS_ROPE=HAS_ROPE,
            HAS_PASS=HAS_PASS,
            QUANTIZE_INT8=QUANTIZE_INT8,
            BLOCK_D=BLOCK_D,
            HALF_ROPE_PAD=HALF_ROPE_PAD,
            PASS_PAD=PASS_PAD,
        )

    if COMMIT:
        _commit_tail_for_batch(
            raw_k_ptr,
            tail_k_ptr,
            cos_ptr,
            sin_ptr,
            tail_cos_ptr,
            tail_sin_ptr,
            num_tokens_ptr,
            stride_rkb,
            stride_rks,
            stride_tkb,
            stride_tks,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_tcb,
            stride_tsb,
            b_idx,
            old_tokens,
            old_tail_len,
            n_valid,
            new_blocks,
            new_tail_len,
            k_group,
            D_idx,
            D_rope,
            HAS_TAIL=HAS_TAIL,
            HAS_ROPE=HAS_ROPE,
            BLOCK_D=BLOCK_D,
        )

    eff_blocks = tl.minimum(old_blocks + new_blocks, max_blocks)
    tl.store(out_num_blocks_ptr + b_idx, eff_blocks.to(tl.int32))


@triton.jit
def _compress_blocks_parallel_kernel(
    raw_k_ptr,
    tail_k_ptr,
    pooled_k_ptr,
    key_scales_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    norm_w_ptr,
    num_tokens_ptr,
    valid_tokens_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_pkb,
    stride_pkblk,
    stride_ksb,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tsb,
    seq_len,
    max_blocks,
    k_group,
    D_idx,
    D_rope,
    norm_eps,
    weight_offset,
    HAS_TAIL: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    QUANTIZE_INT8: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    PASS_PAD: tl.constexpr,
):
    """Parallel block compression for prefill / multi-block updates (read-only on tail)."""
    g_idx = tl.program_id(0)
    b_idx = tl.program_id(1)

    old_tokens = tl.maximum(tl.load(num_tokens_ptr + b_idx), 0)
    if HAS_VALID_TOKENS:
        n_valid = tl.minimum(tl.maximum(tl.load(valid_tokens_ptr + b_idx), 0), seq_len)
    else:
        n_valid = seq_len

    old_blocks = old_tokens // k_group
    old_tail_len = old_tokens % k_group
    new_blocks = (old_tail_len + n_valid) // k_group
    if g_idx >= new_blocks:
        return

    _compress_one_group(
        raw_k_ptr,
        tail_k_ptr,
        pooled_k_ptr,
        key_scales_ptr,
        cos_ptr,
        sin_ptr,
        tail_cos_ptr,
        tail_sin_ptr,
        norm_w_ptr,
        stride_rkb,
        stride_rks,
        stride_tkb,
        stride_tks,
        stride_pkb,
        stride_pkblk,
        stride_ksb,
        stride_cb,
        stride_cs,
        stride_sb,
        stride_ss,
        stride_tcb,
        stride_tsb,
        b_idx,
        g_idx,
        old_blocks,
        old_tail_len,
        max_blocks,
        k_group,
        D_idx,
        D_rope,
        norm_eps,
        weight_offset,
        HAS_TAIL=HAS_TAIL,
        HAS_NORM=HAS_NORM,
        HAS_ROPE=HAS_ROPE,
        HAS_PASS=HAS_PASS,
        QUANTIZE_INT8=QUANTIZE_INT8,
        BLOCK_D=BLOCK_D,
        HALF_ROPE_PAD=HALF_ROPE_PAD,
        PASS_PAD=PASS_PAD,
    )


@triton.jit
def _finalize_tail_and_counts_kernel(
    raw_k_ptr,
    tail_k_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    num_tokens_ptr,
    valid_tokens_ptr,
    out_num_blocks_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tsb,
    seq_len,
    max_blocks,
    k_group,
    D_idx,
    D_rope,
    HAS_TAIL: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    COMMIT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Post-compression tail update and effective block count output (1 CTA per batch item)."""
    b_idx = tl.program_id(0)
    old_tokens = tl.maximum(tl.load(num_tokens_ptr + b_idx), 0)
    if HAS_VALID_TOKENS:
        n_valid = tl.minimum(tl.maximum(tl.load(valid_tokens_ptr + b_idx), 0), seq_len)
    else:
        n_valid = seq_len

    old_blocks = old_tokens // k_group
    old_tail_len = old_tokens % k_group
    total_avail = old_tail_len + n_valid
    new_blocks = total_avail // k_group
    new_tail_len = total_avail % k_group

    if COMMIT:
        _commit_tail_for_batch(
            raw_k_ptr,
            tail_k_ptr,
            cos_ptr,
            sin_ptr,
            tail_cos_ptr,
            tail_sin_ptr,
            num_tokens_ptr,
            stride_rkb,
            stride_rks,
            stride_tkb,
            stride_tks,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_tcb,
            stride_tsb,
            b_idx,
            old_tokens,
            old_tail_len,
            n_valid,
            new_blocks,
            new_tail_len,
            k_group,
            D_idx,
            D_rope,
            HAS_TAIL=HAS_TAIL,
            HAS_ROPE=HAS_ROPE,
            BLOCK_D=BLOCK_D,
        )

    eff_blocks = tl.minimum(old_blocks + new_blocks, max_blocks)
    tl.store(out_num_blocks_ptr + b_idx, eff_blocks.to(tl.int32))
