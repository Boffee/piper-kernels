"""Shared Triton GPU kernels for ``ring_kv_attention``."""

# Triton JIT kernels use wide pointer signatures and tensor-valued block masks.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_launch_dependents, splitk_tile_bounds
from piper_kernels.weights._convrot.int8.kernels import convrot_store_head_epilogue

_LOG2E: tl.constexpr = tl.constexpr(1.4426950408889634)
_LN2: tl.constexpr = tl.constexpr(0.6931471805599453)


@triton.jit
def _clamp_rel_bound(total_kv64, seq_q64, q_idx64, bound, window_span, sign: tl.constexpr):
    """Return overflow-safe shifted KV bound ``total_kv - seq_q + q_idx + sign * eff``."""
    zero64 = tl.zeros((), dtype=tl.int64)
    eff = tl.minimum(zero64 + bound, window_span)
    raw = total_kv64 - seq_q64 + q_idx64 + (eff if sign > 0 else -eff)
    return tl.maximum(-1, tl.minimum(raw, total_kv64)).to(tl.int32), eff


@triton.jit
def _segment_tile_range(lo, hi, seg_len, block_n: tl.constexpr):
    """Return ``(tile_lo, num_tiles)`` covering ``[lo, hi]`` intersected with ``[0, seg_len)``."""
    zero64 = tl.zeros((), dtype=tl.int64)
    seg_lo = tl.maximum(zero64, lo)
    seg_hi = tl.minimum(seg_len - 1, hi)
    t_lo = (seg_lo // block_n).to(tl.int32)
    t_hi = tl.where(seg_lo <= seg_hi, ((seg_hi // block_n) + 1).to(tl.int32), t_lo)
    return t_lo, tl.maximum(0, t_hi - t_lo)


@triton.jit
def _decode_m_rows(m_offs, seq_q, h_eff, h_kv, gqa: tl.constexpr, pack_gqa: tl.constexpr):
    """Map packed/unpacked M offsets to ``(m_valid, q_idx, hq)``."""
    if pack_gqa:
        m_valid = m_offs < (seq_q * gqa)
        q_idx = m_offs // gqa
        hq = h_kv * gqa + (m_offs % gqa)
    else:
        m_valid = m_offs < seq_q
        q_idx = m_offs
        hq = h_eff
    return m_valid, q_idx, hq


@triton.jit
def _finalize_log2_lse(m_i, l_i):
    """Return ``(inv_l, lse_log2)`` with ``0.0``/``-inf`` when empty and ``NaN`` on NaN/+inf."""
    is_nan = (l_i != l_i) | (m_i != m_i) | (m_i == float("inf"))  # noqa: PLR0124
    has_any = (~is_nan) & (l_i > 0.0)
    safe_l = tl.where(has_any, tl.maximum(l_i, 1e-30), 1.0)
    inv_l = tl.where(is_nan, float("nan"), tl.where(has_any, 1.0 / safe_l, 0.0))
    lse_log2 = tl.where(
        is_nan,
        float("nan"),
        tl.where(has_any, m_i + tl.math.log2(safe_l), -float("inf")),
    )
    return inv_l, lse_log2


@triton.jit
def _fold_natural_sink(lse_nat, sink):
    """Return ``(out_scale, kv_valid, is_nan, folded_lse)`` with exact ``-inf``/``NaN`` rules."""
    kv_nan = (lse_nat != lse_nat) | (lse_nat == float("inf"))  # noqa: PLR0124
    sink_nan = (sink != sink) | (sink == float("inf"))  # noqa: PLR0124
    is_nan = kv_nan | sink_nan
    kv_valid = (lse_nat > -float("inf")) & (~kv_nan)
    sink_valid = (sink > -float("inf")) & (~sink_nan)
    both_valid = kv_valid & sink_valid

    safe_kv = tl.where(both_valid, lse_nat, 0.0)
    safe_sink = tl.where(both_valid, sink, 0.0)
    m = tl.maximum(safe_kv, safe_sink)
    w_kv = tl.exp(safe_kv - m)
    w_sink = tl.exp(safe_sink - m)
    den = w_kv + w_sink
    out_scale = tl.where(both_valid, w_kv / den, 1.0)
    folded_lse = tl.where(
        is_nan,
        float("nan"),
        tl.where(
            both_valid,
            m + tl.log(den),
            tl.where(kv_valid, lse_nat, tl.where(sink_valid, sink, -float("inf"))),
        ),
    )
    return out_scale, kv_valid, is_nan, folded_lse


@triton.jit
def _online_softmax_update(
    q_blk,
    k_blk,
    v_blk,
    u_offs,
    n_in_bounds,
    u_lo,
    u_hi,
    m_i,
    l_i,
    acc,
    scale_log2,
    has_left: tl.constexpr,
    has_right: tl.constexpr,
):
    """Run one FlashAttention tile update over ``[block_m, block_n]`` in FP32."""
    qk = tl.dot(q_blk, tl.trans(k_blk), out_dtype=tl.float32) * scale_log2
    valid = n_in_bounds[None, :]
    if has_left:
        valid = valid & (u_offs[None, :] >= u_lo[:, None])
    if has_right:
        valid = valid & (u_offs[None, :] <= u_hi[:, None])
    qk = tl.where(valid, qk, -float("inf"))

    tile_max = tl.max(qk, axis=1)
    m_new = tl.maximum(m_i, tile_max)
    has_valid = m_new > -float("inf")
    safe_m_new = tl.where(has_valid, m_new, 0.0)
    alpha = tl.where(has_valid & (m_i > -float("inf")), tl.math.exp2(m_i - safe_m_new), 0.0)
    p = tl.where(valid, tl.math.exp2(qk - safe_m_new[:, None]), 0.0)
    acc = acc * alpha[:, None]
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = tl.dot(p.to(q_blk.dtype), v_blk, acc=acc, out_dtype=tl.float32)
    return m_new, l_i, acc


@triton.jit
def ring_kv_attention_kernel(
    q_ptr,  # [B, seq_q, Hq, D] fp16/bf16
    kc_ptr,  # [B, cache_cap, Hkv, D] fp16/bf16
    vc_ptr,  # [B, cache_cap, Hkv, D] fp16/bf16
    cache_len_ptr,  # [B] int32/int64
    ke_ptr,  # optional [B, seq_extra, Hkv, D] fp16/bf16
    ve_ptr,  # optional [B, seq_extra, Hkv, D] fp16/bf16
    out_ptr,  # [B, seq_q, Hq, D] (direct) or [B, H_eff, split_k, m_real, D] fp32 (partials)
    lse_ptr,  # [B, seq_q, Hq] (direct, store_lse) or [B, H_eff, split_k, m_real] fp32 (partials)
    q_sb,
    q_sq,
    q_sh,
    kc_sb,
    kc_st,
    kc_sh,
    vc_sb,
    vc_st,
    vc_sh,
    cl_sb,
    ke_sb,
    ke_st,
    ke_sh,
    ve_sb,
    ve_st,
    ve_sh,
    seq_q,
    cache_cap,
    seq_extra,
    num_q_heads,
    num_eff_heads,
    m_blocks,
    m_real,
    split_k,
    sm_scale,
    win_left,
    win_right,
    gqa: tl.constexpr,
    pack_gqa: tl.constexpr,
    has_extra: tl.constexpr,
    has_left: tl.constexpr,
    has_right: tl.constexpr,
    emit_partials: tl.constexpr,
    store_lse: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    head_dim: tl.constexpr,
):
    """BF16/FP16 FlashAttention over a circular ring KV buffer plus optional ephemeral suffix KV."""
    pid0 = tl.program_id(0)
    m_block = pid0 % m_blocks
    bh_eff = pid0 // m_blocks
    b = bh_eff // num_eff_heads
    h_eff = bh_eff % num_eff_heads
    h_kv = h_eff if pack_gqa else (h_eff // gqa)
    b64 = b.to(tl.int64)
    bh_eff64 = bh_eff.to(tl.int64)
    h_kv64 = h_kv.to(tl.int64)
    split_id = tl.program_id(1) if emit_partials else tl.zeros((), dtype=tl.int32)

    m_offs = m_block * block_m + tl.arange(0, block_m)
    d = tl.arange(0, head_dim)
    m_valid, q_idx, hq = _decode_m_rows(m_offs, seq_q, h_eff, h_kv, gqa, pack_gqa)
    hq_off = hq[:, None].to(tl.int64) * q_sh if pack_gqa else hq.to(tl.int64) * q_sh
    q_ptrs = q_ptr + b64 * q_sb + q_idx[:, None].to(tl.int64) * q_sq + hq_off + d[None, :]
    q_blk = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)

    zero64 = tl.zeros((), dtype=tl.int64)
    length64 = tl.maximum(zero64, tl.load(cache_len_ptr + b64 * cl_sb).to(tl.int64))
    cap64 = zero64 + cache_cap
    r_len64 = tl.minimum(length64, cap64)
    base_slot = ((length64 - r_len64) % cap64).to(tl.int32)
    wrap_at = cache_cap - base_slot
    r_len = r_len64.to(tl.int32)

    extra64 = (zero64 + seq_extra) if has_extra else zero64
    total_kv64 = r_len64 + extra64
    seq_q64 = zero64 + seq_q
    q_idx64 = q_idx.to(tl.int64)
    window_span = total_kv64 + seq_q64
    m_block64 = m_block.to(tl.int64)
    if pack_gqa:
        min_q_in_blk = (m_block64 * block_m) // gqa
        max_q_in_blk = tl.minimum(seq_q64 - 1, ((m_block64 + 1) * block_m - 1) // gqa)
    else:
        min_q_in_blk = m_block64 * block_m
        max_q_in_blk = tl.minimum(seq_q64 - 1, (m_block64 + 1) * block_m - 1)

    if has_left:
        u_lo, eff_left = _clamp_rel_bound(total_kv64, seq_q64, q_idx64, win_left, window_span, -1)
        cta_lo = tl.maximum(zero64, total_kv64 - seq_q64 + min_q_in_blk - eff_left)
    else:
        u_lo = tl.zeros((block_m,), dtype=tl.int32)
        cta_lo = zero64

    if has_right:
        u_hi, eff_right = _clamp_rel_bound(total_kv64, seq_q64, q_idx64, win_right, window_span, 1)
        cta_hi = tl.minimum(total_kv64 - 1, total_kv64 - seq_q64 + max_q_in_blk + eff_right)
    else:
        u_hi = tl.zeros((block_m,), dtype=tl.int32)
        cta_hi = total_kv64 - 1

    r_tile_lo, n_ring_tiles = _segment_tile_range(cta_lo, cta_hi, r_len64, block_n)
    if has_extra:
        e_tile_lo, n_extra_tiles = _segment_tile_range(
            cta_lo - r_len64, cta_hi - r_len64, extra64, block_n
        )
    else:
        e_tile_lo, n_extra_tiles = 0, 0

    total_tiles = n_ring_tiles + n_extra_tiles
    if emit_partials:
        g_start, g_end = splitk_tile_bounds(total_tiles, split_id, split_k)
    else:
        g_start, g_end = tl.zeros((), dtype=tl.int32), total_tiles

    kc_base = kc_ptr + b64 * kc_sb + h_kv64 * kc_sh
    vc_base = vc_ptr + b64 * vc_sb + h_kv64 * vc_sh
    if has_extra:
        ke_base = ke_ptr + b64 * ke_sb + h_kv64 * ke_sh
        ve_base = ve_ptr + b64 * ve_sb + h_kv64 * ve_sh
    n_in_tile = tl.arange(0, block_n)

    m_i = tl.full((block_m,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((block_m,), dtype=tl.float32)
    acc = tl.zeros((block_m, head_dim), dtype=tl.float32)
    scale_log2 = sm_scale * _LOG2E

    for g_tile in range(g_start, g_end):
        if (not has_extra) or (g_tile < n_ring_tiles):
            u_offs = (r_tile_lo + g_tile) * block_n + n_in_tile
            n_in_bounds = u_offs < r_len
            slot64 = tl.where(u_offs >= wrap_at, u_offs - wrap_at, base_slot + u_offs).to(tl.int64)
            k_blk = tl.load(
                kc_base + slot64[:, None] * kc_st + d[None, :],
                mask=n_in_bounds[:, None],
                other=0.0,
            )
            v_blk = tl.load(
                vc_base + slot64[:, None] * vc_st + d[None, :],
                mask=n_in_bounds[:, None],
                other=0.0,
            )
        else:
            e_offs = (e_tile_lo + (g_tile - n_ring_tiles)) * block_n + n_in_tile
            n_in_bounds = e_offs < seq_extra
            e_offs64 = e_offs.to(tl.int64)
            k_blk = tl.load(
                ke_base + e_offs64[:, None] * ke_st + d[None, :],
                mask=n_in_bounds[:, None],
                other=0.0,
            )
            v_blk = tl.load(
                ve_base + e_offs64[:, None] * ve_st + d[None, :],
                mask=n_in_bounds[:, None],
                other=0.0,
            )
            u_offs = r_len + e_offs
        m_i, l_i, acc = _online_softmax_update(
            q_blk,
            k_blk,
            v_blk,
            u_offs,
            n_in_bounds,
            u_lo,
            u_hi,
            m_i,
            l_i,
            acc,
            scale_log2,
            has_left,
            has_right,
        )

    inv_l, lse_log2 = _finalize_log2_lse(m_i, l_i)
    out_blk = acc * inv_l[:, None]

    # Recompute row coordinates after the MMA loop so m_offs/q_idx/hq/m_valid stay dead in-loop.
    # Passing m_real separately from seq_q prevents LLVM from CSE-hoisting ep_valid across the
    # MMA loop on CUDA (keeping d64 zero-spill).
    ep_m = m_block * block_m + tl.arange(0, block_m)
    if emit_partials:
        ep_valid = ep_m < m_real
        out_base = (bh_eff64 * split_k + split_id.to(tl.int64)) * m_real
        tl.store(
            out_ptr + (out_base + ep_m[:, None].to(tl.int64)) * head_dim + d[None, :],
            out_blk,
            mask=ep_valid[:, None],
        )
        tl.store(lse_ptr + out_base + ep_m.to(tl.int64), lse_log2, mask=ep_valid)
    else:
        ep_valid, ep_q, ep_hq = _decode_m_rows(ep_m, seq_q, h_eff, h_kv, gqa, pack_gqa)
        row_id = (b64 * seq_q + ep_q.to(tl.int64)) * num_q_heads + ep_hq.to(tl.int64)
        tl.store(
            out_ptr + row_id[:, None] * head_dim + d[None, :],
            out_blk.to(out_ptr.dtype.element_ty),
            mask=ep_valid[:, None],
        )
        if store_lse:
            tl.store(lse_ptr + row_id, lse_log2 * _LN2, mask=ep_valid)


@triton.jit
def ring_kv_split_reduce_kernel(
    split_out_ptr,  # [B, H_eff, split_k, m_real, D] fp32
    split_lse_ptr,  # [B, H_eff, split_k, m_real] fp32 (base-2 log)
    sinks_ptr,  # optional [Hq] fp16/bf16/fp32
    gate_ptr,  # optional [B, seq_q, Hq, 1|D] fp16/bf16/fp32
    out_ptr,  # [B, seq_q, Hq, D] fp16/bf16
    lse_ptr,  # optional [B, seq_q, Hq] fp32 (natural log)
    sinks_sh,
    gate_sb,
    gate_sq,
    gate_sh,
    gate_sd,
    seq_q,
    num_q_heads,
    num_kv_heads,
    split_k,
    gqa: tl.constexpr,
    pack_gqa: tl.constexpr,
    store_lse: tl.constexpr,
    has_sinks: tl.constexpr,
    has_gate: tl.constexpr,
    gate_is_scalar: tl.constexpr,
    block_s: tl.constexpr,
    head_dim: tl.constexpr,
    rot_buf_ptr=None,
    grp_amax_ptr=None,
    done_cnt_ptr=None,
    static_scale_ptr=None,
    scale_ptr=None,
    convrot_h4_groups: tl.constexpr = 0,
    needs_stride64: tl.constexpr = False,
    has_static_scale: tl.constexpr = False,
    use_last_cta_quant: tl.constexpr = False,
    num_heads_pad: tl.constexpr = 1,
    accelerator_backend: tl.constexpr = "cuda",
    pdl_launch_dependents: tl.constexpr = False,
):
    """Merge Split-KV FP32 partials (or 1-split epilogue), fold sinks/gate, and emit outputs."""
    gdc_launch_dependents(pdl_launch_dependents)
    pid = tl.program_id(0)
    hq = pid % num_q_heads
    bsq = pid // num_q_heads
    b = bsq // seq_q
    sq = bsq % seq_q
    row_id = pid.to(tl.int64)
    b64 = b.to(tl.int64)
    sq64 = sq.to(tl.int64)
    hq64 = hq.to(tl.int64)

    if pack_gqa:
        bh_eff = b64 * num_kv_heads + (hq // gqa)
        m_row = sq * gqa + (hq % gqa)
        m_real = seq_q * gqa
    else:
        bh_eff = b64 * num_q_heads + hq
        m_row = sq
        m_real = seq_q

    d = tl.arange(0, head_dim)
    if block_s == 1:
        base = bh_eff * m_real + m_row
        lse_log2 = tl.load(split_lse_ptr + base)
        out_vec = tl.load(split_out_ptr + base * head_dim + d)
        nan_flag = (lse_log2 != lse_log2) | (lse_log2 == float("inf"))  # noqa: PLR0124
        out_vec = tl.where(nan_flag, float("nan"), out_vec)
        lse_nat = tl.where(nan_flag, float("nan"), lse_log2 * _LN2)
    else:
        s_base_offs = tl.arange(0, block_s)
        m_i = tl.full((), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((), dtype=tl.float32)
        acc = tl.zeros((head_dim,), dtype=tl.float32)

        for s0 in range(0, split_k, block_s):
            s_idx = s0 + s_base_offs
            s_mask = s_idx < split_k
            lse_blk = tl.load(
                split_lse_ptr + (bh_eff * split_k + s_idx.to(tl.int64)) * m_real + m_row,
                mask=s_mask,
                other=-float("inf"),
            )
            split_bad = s_mask & ((lse_blk != lse_blk) | (lse_blk == float("inf")))  # noqa: PLR0124
            safe_lse = tl.where(split_bad, -float("inf"), lse_blk)

            chunk_max = tl.max(safe_lse, axis=0)
            m_new = tl.maximum(m_i, chunk_max)
            has_valid = m_new > -float("inf")
            safe_m = tl.where(has_valid, m_new, 0.0)
            alpha = tl.where(has_valid & (m_i > -float("inf")), tl.math.exp2(m_i - safe_m), 0.0)
            valid_s = s_mask & (safe_lse > -float("inf"))
            # Propagate NaN/+inf splits natively into l_i without an extra warp reduction.
            w_blk = tl.where(
                split_bad,
                float("nan"),
                tl.where(valid_s, tl.math.exp2(safe_lse - safe_m), 0.0),
            )

            o_blk = tl.load(
                split_out_ptr
                + ((bh_eff * split_k + s_idx[:, None].to(tl.int64)) * m_real + m_row) * head_dim
                + d[None, :],
                mask=s_mask[:, None],
                other=0.0,
            )
            acc = acc * alpha + tl.sum(
                tl.where(valid_s[:, None], o_blk * w_blk[:, None], 0.0), axis=0
            )
            l_i = l_i * alpha + tl.sum(w_blk, axis=0)
            m_i = m_new

        inv_l, lse_log2 = _finalize_log2_lse(m_i, l_i)
        out_vec = acc * inv_l
        lse_nat = lse_log2 * _LN2

    if has_sinks:
        sink_val = tl.load(sinks_ptr + hq64 * sinks_sh).to(tl.float32)
        out_scale, kv_valid, is_nan, lse_nat = _fold_natural_sink(lse_nat, sink_val)
        out_vec = tl.where(
            is_nan,
            float("nan"),
            tl.where(kv_valid, out_vec * out_scale, 0.0),
        )

    if has_gate:
        gate_base = gate_ptr + b64 * gate_sb + sq64 * gate_sq + hq64 * gate_sh
        if gate_is_scalar:
            gate_val = tl.load(gate_base).to(tl.float32)
        else:
            gate_val = tl.load(gate_base + d.to(tl.int64) * gate_sd).to(tl.float32)
        out_vec = out_vec * tl.sigmoid(gate_val)

    if store_lse:
        tl.store(lse_ptr + row_id, lse_nat)
    convrot_store_head_epilogue(
        out_vec,
        row_id,
        bsq.to(tl.int64),
        hq,
        d,
        out_ptr,
        scale_ptr,
        rot_buf_ptr,
        grp_amax_ptr,
        done_cnt_ptr,
        static_scale_ptr,
        num_q_heads,
        head_dim,
        num_heads_pad,
        convrot_h4_groups,
        needs_stride64,
        has_static_scale,
        use_last_cta_quant,
        accelerator_backend,
    )


__all__ = ["ring_kv_attention_kernel", "ring_kv_split_reduce_kernel"]
