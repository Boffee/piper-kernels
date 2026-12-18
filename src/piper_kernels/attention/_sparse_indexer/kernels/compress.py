"""Block-key compression (pool -> RMSNorm/LayerNorm -> group-start RoPE) and circular tail ring."""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import round_to_int8

from ._bounds import _as_f32, _as_i64


@triton.jit
def _write_tail_ring_for_batch(
    raw_k_ptr,
    tail_k_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tcs,
    stride_tsb,
    stride_tss,
    b_i64,
    start_pos,
    seq_len,
    block_tokens_i64,
    tail_ring_size,
    num_rope_slots,
    idx_dim,
    rope_dim,
    has_rope: tl.constexpr,
    block_d: tl.constexpr,
):
    """Persist trailing raw keys and group-start RoPE into the circular tail ring."""
    write_cnt = tl.minimum(seq_len, tail_ring_size)
    if write_cnt <= 0:
        return

    d_offs = tl.arange(0, block_d)
    d_mask = d_offs < idx_dim
    d_i64 = d_offs.to(tl.int64)
    r_mask = d_offs < rope_dim
    t_start = _as_i64(seq_len - write_cnt)
    ring_i64 = _as_i64(tail_ring_size)
    rope_slots_i64 = _as_i64(num_rope_slots)

    # Hoist all 64-bit divisions/modulos out of the per-token ring loop.
    pos0 = start_pos + t_start
    ring_slot = pos0 % ring_i64
    group_off = pos0 % block_tokens_i64
    rope_slot = (pos0 // block_tokens_i64) % rope_slots_i64

    for i in range(write_cnt):
        t = t_start + _as_i64(i)
        src = raw_k_ptr + b_i64 * stride_rkb + t * stride_rks
        dst = tail_k_ptr + b_i64 * stride_tkb + ring_slot * stride_tks
        tl.store(dst + d_i64, tl.load(src + d_i64, mask=d_mask, other=0.0), mask=d_mask)
        if has_rope and (group_off == 0):
            c_src = cos_ptr + b_i64 * stride_cb + t * stride_cs
            s_src = sin_ptr + b_i64 * stride_sb + t * stride_ss
            c_dst = tail_cos_ptr + b_i64 * stride_tcb + rope_slot * stride_tcs
            s_dst = tail_sin_ptr + b_i64 * stride_tsb + rope_slot * stride_tss
            tl.store(c_dst + d_i64, tl.load(c_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)
            tl.store(s_dst + d_i64, tl.load(s_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)
        next_ring = ring_slot + 1
        ring_slot = tl.where(next_ring < ring_i64, next_ring, _as_i64(0))
        next_off = group_off + 1
        wrapped = next_off == block_tokens_i64
        group_off = tl.where(wrapped, _as_i64(0), next_off)
        next_rope = rope_slot + 1
        next_rope = tl.where(next_rope < rope_slots_i64, next_rope, _as_i64(0))
        rope_slot = tl.where(wrapped, next_rope, rope_slot)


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
    norm_b_ptr,
    start_pos_ptr,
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
    stride_tcs,
    stride_tsb,
    stride_tss,
    stride_sp,
    start_pos_scalar,
    seq_len,
    max_blocks,
    block_tokens,
    tail_ring_size,
    num_rope_slots,
    idx_dim,
    rope_dim,
    norm_eps,
    weight_offset,
    has_tail: tl.constexpr,
    has_norm: tl.constexpr,
    is_layer_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_bias: tl.constexpr,
    has_rope: tl.constexpr,
    has_start_pos_tensor: tl.constexpr,
    quantize_int8: tl.constexpr,
    block_d: tl.constexpr,
):
    """Single-launch block-key compression and circular tail-ring update (grid: (blocks, B)).

    Every newly completed block ``g_idx`` is compressed in parallel. Because only ``g_idx == 0``
    ever reads prior open-group slots from ``tail_*`` (``old_tail_len < block_tokens``), CTA
    ``g_idx == 0`` orders its tail reads with ``tl.debug_barrier()`` and then persists the
    trailing circular ring entries in the same launch—race-free across all sequence lengths.
    """
    g_idx = tl.program_id(0)
    b_i64 = _as_i64(tl.program_id(1))
    if has_start_pos_tensor:
        start_pos = tl.maximum(tl.load(start_pos_ptr + b_i64 * stride_sp).to(tl.int64), 0)
    else:
        start_pos = tl.maximum(_as_i64(start_pos_scalar), 0)

    block_tokens_i64 = _as_i64(block_tokens)
    old_blocks = start_pos // block_tokens_i64
    old_tail_len = start_pos % block_tokens_i64
    new_blocks = ((old_tail_len + _as_i64(seq_len)) // block_tokens_i64).to(tl.int32)

    if g_idx == 0:
        eff_blocks = tl.minimum(old_blocks + _as_i64(new_blocks), _as_i64(max_blocks))
        tl.store(out_num_blocks_ptr + b_i64, eff_blocks.to(tl.int32))

    g_i64 = _as_i64(g_idx)
    dest_block = old_blocks + g_i64
    if g_idx < new_blocks and dest_block < _as_i64(max_blocks):
        d_offs = tl.arange(0, block_d)
        d_mask = d_offs < idx_dim
        d_i64 = d_offs.to(tl.int64)
        eff_tail = old_tail_len if has_tail else _as_i64(0)
        rope_slot_0 = old_blocks % _as_i64(num_rope_slots) if has_tail else _as_i64(0)
        ring_base_0 = rope_slot_0 * block_tokens_i64

        acc = tl.zeros((block_d,), dtype=tl.float32)
        for t in range(block_tokens):
            vpos = g_i64 * block_tokens_i64 + _as_i64(t)
            if has_tail and vpos < old_tail_len:
                # vpos < old_tail_len < block_tokens and tail_ring_size is a multiple of
                # block_tokens, so (old_blocks * block_tokens + vpos) % tail_ring_size ==
                # ring_base_0 + vpos.
                base = tail_k_ptr + b_i64 * stride_tkb + (ring_base_0 + vpos) * stride_tks
            else:
                base = raw_k_ptr + b_i64 * stride_rkb + (vpos - eff_tail) * stride_rks
            acc += tl.load(base + d_i64, mask=d_mask, other=0.0).to(tl.float32)

        pooled = acc * (1.0 / _as_f32(block_tokens))
        if has_norm:
            if is_layer_norm:
                mean = tl.sum(tl.where(d_mask, pooled, 0.0), axis=0) / _as_f32(idx_dim)
                centered = tl.where(d_mask, pooled - mean, 0.0)
                var = tl.sum(centered * centered, axis=0) / _as_f32(idx_dim)
                pooled = centered * tl.rsqrt(var + norm_eps)
            else:
                sq = tl.sum(tl.where(d_mask, pooled * pooled, 0.0), axis=0)
                pooled = pooled * tl.rsqrt(sq / _as_f32(idx_dim) + norm_eps)
            if has_norm_weight:
                w = weight_offset + tl.load(norm_w_ptr + d_i64, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                pooled = pooled * w
            if has_norm_bias:
                b_val = tl.load(norm_b_ptr + d_i64, mask=d_mask, other=0.0).to(tl.float32)
                pooled = tl.where(d_mask, pooled + b_val, 0.0)

        if has_rope:
            if has_tail and g_idx == 0 and old_tail_len > 0:
                c_base = tail_cos_ptr + b_i64 * stride_tcb + rope_slot_0 * stride_tcs
                s_base = tail_sin_ptr + b_i64 * stride_tsb + rope_slot_0 * stride_tss
            else:
                raw_start = g_i64 * block_tokens_i64 - eff_tail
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

        out_base = pooled_k_ptr + b_i64 * stride_pkb + dest_block * stride_pkblk
        if quantize_int8:
            amax = tl.max(tl.where(d_mask, tl.abs(pooled), 0.0), axis=0)
            k_sc = amax / 127.0
            inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
            tl.store(out_base + d_i64, round_to_int8(pooled * inv_sc, symmetric=True), mask=d_mask)
            tl.store(key_scales_ptr + b_i64 * stride_ksb + dest_block, k_sc)
        else:
            tl.store(out_base + d_i64, pooled.to(pooled_k_ptr.dtype.element_ty), mask=d_mask)

    if has_tail and g_idx == 0:
        tl.debug_barrier()
        _write_tail_ring_for_batch(
            raw_k_ptr,
            tail_k_ptr,
            cos_ptr,
            sin_ptr,
            tail_cos_ptr,
            tail_sin_ptr,
            stride_rkb,
            stride_rks,
            stride_tkb,
            stride_tks,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_tcb,
            stride_tcs,
            stride_tsb,
            stride_tss,
            b_i64,
            start_pos,
            seq_len,
            block_tokens_i64,
            tail_ring_size,
            num_rope_slots,
            idx_dim,
            rope_dim,
            has_rope=has_rope,
            block_d=block_d,
        )
