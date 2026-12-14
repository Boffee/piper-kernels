"""Qwen4 block-key compression (pool -> RMSNorm -> group-start M-RoPE) and open-tail kernels."""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import round_to_int8

from ._bounds import _as_f32, _as_i64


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
    idx_dim,
    rope_dim,
    norm_eps,
    weight_offset,
    has_tail: tl.constexpr,
    has_norm: tl.constexpr,
    has_rope: tl.constexpr,
    quantize_int8: tl.constexpr,
    block_d: tl.constexpr,
):
    """Compress one ``k_group``-token block: mean -> optional RMSNorm -> group-start RoPE."""
    dest_block = old_blocks + g_idx
    if dest_block >= max_blocks:
        return

    b_i64 = _as_i64(b_idx)
    d_offs = tl.arange(0, block_d)
    d_mask = d_offs < idx_dim
    d_i64 = d_offs.to(tl.int64)
    eff_tail = old_tail_len if has_tail else 0

    acc = tl.zeros((block_d,), dtype=tl.float32)
    for t in range(k_group):
        vpos = g_idx * k_group + t
        if has_tail and vpos < old_tail_len:
            base = tail_k_ptr + b_i64 * stride_tkb + _as_i64(vpos) * stride_tks
        else:
            base = raw_k_ptr + b_i64 * stride_rkb + _as_i64(vpos - eff_tail) * stride_rks
        acc += tl.load(base + d_i64, mask=d_mask, other=0.0).to(tl.float32)

    pooled = acc * (1.0 / _as_f32(k_group))
    if has_norm:
        sq = tl.sum(tl.where(d_mask, pooled * pooled, 0.0), axis=0)
        inv_rms = tl.rsqrt(sq / _as_f32(idx_dim) + norm_eps)
        w = weight_offset + tl.load(norm_w_ptr + d_i64, mask=d_mask, other=0.0).to(tl.float32)
        pooled = (pooled * inv_rms) * w

    if has_rope:
        if has_tail and g_idx == 0 and old_tail_len > 0:
            c_base = tail_cos_ptr + b_i64 * stride_tcb
            s_base = tail_sin_ptr + b_i64 * stride_tsb
        else:
            raw_start = _as_i64(g_idx * k_group - eff_tail)
            c_base = cos_ptr + b_i64 * stride_cb + raw_start * stride_cs
            s_base = sin_ptr + b_i64 * stride_sb + raw_start * stride_ss

        half_rope = rope_dim // 2
        in_rope = d_offs < rope_dim
        is_first = d_offs < half_rope
        partner_idx = tl.where(
            in_rope,
            tl.where(is_first, d_offs + half_rope, d_offs - half_rope),
            d_offs,
        )
        partner = tl.gather(pooled, partner_idx, axis=0)
        c_val = tl.load(c_base + d_i64, mask=in_rope, other=1.0).to(tl.float32)
        s_val = tl.load(s_base + d_i64, mask=in_rope, other=0.0).to(tl.float32)
        rot = tl.where(is_first, -partner, partner)
        pooled = tl.where(in_rope, pooled * c_val + rot * s_val, pooled)

    out_base = pooled_k_ptr + b_i64 * stride_pkb + _as_i64(dest_block) * stride_pkblk
    if quantize_int8:
        amax = tl.max(tl.where(d_mask, tl.abs(pooled), 0.0), axis=0)
        k_sc = amax / 127.0
        inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        tl.store(out_base + d_i64, round_to_int8(pooled * inv_sc, symmetric=True), mask=d_mask)
        tl.store(key_scales_ptr + b_i64 * stride_ksb + _as_i64(dest_block), k_sc)
    else:
        tl.store(out_base + d_i64, pooled.to(pooled_k_ptr.dtype.element_ty), mask=d_mask)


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
    stride_ntb,
    b_idx,
    old_tokens,
    old_tail_len,
    n_valid,
    new_blocks,
    new_tail_len,
    k_group,
    idx_dim,
    rope_dim,
    has_tail: tl.constexpr,
    has_rope: tl.constexpr,
    block_d: tl.constexpr,
):
    """Update open-group tail buffers and committed token count for one batch item."""
    b_i64 = _as_i64(b_idx)
    if has_tail and new_tail_len > 0:
        d_offs = tl.arange(0, block_d)
        d_mask = d_offs < idx_dim
        d_i64 = d_offs.to(tl.int64)
        copy_len = new_tail_len if new_blocks > 0 else n_valid
        src_start = new_blocks * k_group - old_tail_len if new_blocks > 0 else 0
        dst_start = 0 if new_blocks > 0 else old_tail_len
        for t in range(copy_len):
            src = raw_k_ptr + b_i64 * stride_rkb + _as_i64(src_start + t) * stride_rks
            dst = tail_k_ptr + b_i64 * stride_tkb + _as_i64(dst_start + t) * stride_tks
            tl.store(dst + d_i64, tl.load(src + d_i64, mask=d_mask, other=0.0), mask=d_mask)
        if has_rope and (new_blocks > 0 or old_tail_len == 0):
            r_mask = d_offs < rope_dim
            c_src = cos_ptr + b_i64 * stride_cb + _as_i64(src_start) * stride_cs
            s_src = sin_ptr + b_i64 * stride_sb + _as_i64(src_start) * stride_ss
            c_dst = tail_cos_ptr + b_i64 * stride_tcb
            s_dst = tail_sin_ptr + b_i64 * stride_tsb
            tl.store(c_dst + d_i64, tl.load(c_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)
            tl.store(s_dst + d_i64, tl.load(s_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)

    tl.store(num_tokens_ptr + b_i64 * stride_ntb, (old_tokens + n_valid).to(tl.int32))


@triton.jit
def sparse_indexer_compress_keys_kernel(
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
    stride_ntb,
    seq_len,
    max_blocks,
    k_group,
    idx_dim,
    rope_dim,
    norm_eps,
    weight_offset,
    has_tail: tl.constexpr,
    has_norm: tl.constexpr,
    has_rope: tl.constexpr,
    has_valid_tokens: tl.constexpr,
    fused_commit: tl.constexpr,
    write_out_num_blocks: tl.constexpr,
    quantize_int8: tl.constexpr,
    block_d: tl.constexpr,
):
    """Unified block-key compression kernel (single-CTA fused commit or parallel per-block)."""
    b_idx = tl.program_id(1)
    old_tokens = tl.maximum(tl.load(num_tokens_ptr + _as_i64(b_idx) * stride_ntb), 0)
    if has_valid_tokens:
        n_valid = tl.minimum(tl.maximum(tl.load(valid_tokens_ptr + b_idx), 0), seq_len)
    else:
        n_valid = seq_len

    old_blocks = old_tokens // k_group
    old_tail_len = old_tokens % k_group
    total_avail = old_tail_len + n_valid
    new_blocks = total_avail // k_group

    if fused_commit:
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
                idx_dim,
                rope_dim,
                norm_eps,
                weight_offset,
                has_tail=has_tail,
                has_norm=has_norm,
                has_rope=has_rope,
                quantize_int8=quantize_int8,
                block_d=block_d,
            )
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
            stride_ntb,
            b_idx,
            old_tokens,
            old_tail_len,
            n_valid,
            new_blocks,
            total_avail % k_group,
            k_group,
            idx_dim,
            rope_dim,
            has_tail=has_tail,
            has_rope=has_rope,
            block_d=block_d,
        )
        eff_blocks = tl.minimum(old_blocks + new_blocks, max_blocks)
        tl.store(out_num_blocks_ptr + b_idx, eff_blocks.to(tl.int32))
    else:
        g_idx = tl.program_id(0)
        if write_out_num_blocks and g_idx == 0:
            eff_blocks = tl.minimum(old_blocks + new_blocks, max_blocks)
            tl.store(out_num_blocks_ptr + b_idx, eff_blocks.to(tl.int32))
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
            idx_dim,
            rope_dim,
            norm_eps,
            weight_offset,
            has_tail=has_tail,
            has_norm=has_norm,
            has_rope=has_rope,
            quantize_int8=quantize_int8,
            block_d=block_d,
        )


@triton.jit
def sparse_indexer_finalize_tail_and_counts_kernel(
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
    stride_ntb,
    seq_len,
    max_blocks,
    k_group,
    idx_dim,
    rope_dim,
    has_tail: tl.constexpr,
    has_rope: tl.constexpr,
    has_valid_tokens: tl.constexpr,
    block_d: tl.constexpr,
):
    """Post-compression tail commit and effective block count output (1 CTA per batch item)."""
    b_idx = tl.program_id(0)
    old_tokens = tl.maximum(tl.load(num_tokens_ptr + _as_i64(b_idx) * stride_ntb), 0)
    if has_valid_tokens:
        n_valid = tl.minimum(tl.maximum(tl.load(valid_tokens_ptr + b_idx), 0), seq_len)
    else:
        n_valid = seq_len

    old_blocks = old_tokens // k_group
    old_tail_len = old_tokens % k_group
    total_avail = old_tail_len + n_valid
    new_blocks = total_avail // k_group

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
        stride_ntb,
        b_idx,
        old_tokens,
        old_tail_len,
        n_valid,
        new_blocks,
        total_avail % k_group,
        k_group,
        idx_dim,
        rope_dim,
        has_tail=has_tail,
        has_rope=has_rope,
        block_d=block_d,
    )

    eff_blocks = tl.minimum(old_blocks + new_blocks, max_blocks)
    tl.store(out_num_blocks_ptr + b_idx, eff_blocks.to(tl.int32))
