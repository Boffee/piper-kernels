"""Pure Triton JIT kernels for chunked WY parallel Gated DeltaNet prefill."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from .gdn_recurrent import _apply_rms_norm_gate, _eval_decay_f32


@triton.jit
def _dot(lhs, rhs, *, is_fp32: tl.constexpr):
    if is_fp32:
        return tl.dot(lhs, rhs, input_precision="ieee")
    return tl.dot(lhs, rhs)


@triton.jit
def _dot_acc(lhs, rhs, acc, *, is_fp32: tl.constexpr):
    if is_fp32:
        return tl.dot(lhs, rhs, acc=acc, input_precision="ieee")
    return tl.dot(lhs, rhs, acc=acc)


@triton.jit
def _decompose_dp_index(c, n_h, chunk_size: tl.constexpr):
    """Split chunk micro-step indices into ``(tok_t, step_p, step_p_i32)`` using 32-bit div."""
    offs_t_i32 = c.to(tl.int32) * chunk_size + tl.arange(0, chunk_size)
    tok_t_i32 = offs_t_i32 // n_h
    step_p_i32 = offs_t_i32 - tok_t_i32 * n_h
    return tok_t_i32.to(tl.int64), step_p_i32.to(tl.int64), step_p_i32


@triton.jit
def _prep_k_step(
    k_base,
    ko_base,
    offs_t,
    offs_m,
    offs_k,
    m2,
    l2norm_eps,
    stride_kt,
    stride_kd,
    stride_kot,
    *,
    use_qk_l2norm: tl.constexpr,
):
    k_val = tl.load(
        k_base + offs_t[:, None] * stride_kt + offs_k[None, :] * stride_kd,
        mask=m2,
        other=0.0,
    ).to(tl.float32)
    if use_qk_l2norm:
        k_val = k_val * tl.rsqrt(tl.sum(k_val * k_val, axis=1) + l2norm_eps)[:, None]
    tl.store(
        ko_base + offs_m[:, None] * stride_kot + offs_k[None, :],
        k_val.to(ko_base.dtype.element_ty),
        mask=m2,
    )


@triton.jit
def gdn_prepare_qk_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    seq_len,
    h_k,
    d_k,
    n_h,
    l2norm_eps,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_kp,
    stride_kd,
    stride_qob,
    stride_qot,
    stride_qoh,
    stride_kob,
    stride_kot,
    stride_koh,
    is_multi_step: tl.constexpr,
    use_qk_l2norm: tl.constexpr,
    block_t: tl.constexpr,
    block_k: tl.constexpr,
):
    """Coalesce and optionally L2-normalize ``block_t`` rows of ``query`` and ``key`` per CTA."""
    bhk = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    b = bhk // h_k
    hk = bhk % h_k

    offs_t = pid_t * block_t + tl.arange(0, block_t).to(tl.int64)
    t_mask = offs_t < seq_len
    offs_k = tl.arange(0, block_k).to(tl.int64)
    k_mask = offs_k < d_k
    m2 = t_mask[:, None] & k_mask[None, :]

    q_val = tl.load(
        q_ptr
        + b * stride_qb
        + offs_t[:, None] * stride_qt
        + hk * stride_qh
        + offs_k[None, :] * stride_qd,
        mask=m2,
        other=0.0,
    ).to(tl.float32)
    if use_qk_l2norm:
        q_val = q_val * tl.rsqrt(tl.sum(q_val * q_val, axis=1) + l2norm_eps)[:, None]
    q_out_off = b * stride_qob + offs_t[:, None] * stride_qot + hk * stride_qoh + offs_k[None, :]
    tl.store(q_out_ptr + q_out_off, q_val.to(q_out_ptr.dtype.element_ty), mask=m2)

    k_base = k_ptr + b * stride_kb + hk * stride_kh
    ko_base = k_out_ptr + b * stride_kob + hk * stride_koh
    if is_multi_step:
        for step in range(n_h):
            _prep_k_step(
                k_base + step * stride_kp,
                ko_base,
                offs_t,
                offs_t * n_h + step,
                offs_k,
                m2,
                l2norm_eps,
                stride_kt,
                stride_kd,
                stride_kot,
                use_qk_l2norm=use_qk_l2norm,
            )
    else:
        _prep_k_step(
            k_base,
            ko_base,
            offs_t,
            offs_t,
            offs_k,
            m2,
            l2norm_eps,
            stride_kt,
            stride_kd,
            stride_kot,
            use_qk_l2norm=use_qk_l2norm,
        )


@triton.jit
def gdn_chunk_kkt_cumsum_kernel(
    k_ptr,
    g_ptr,
    beta_ptr,
    a_log_ptr,
    dt_bias_ptr,
    g_cum_ptr,
    a_ptr,
    seq_len,
    h_v,
    d_k,
    n_h,
    gqa_ratio,
    decay_lower_bound,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_gb,
    stride_gt,
    stride_gh,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_bp,
    stride_alog,
    stride_dt,
    stride_gcb,
    stride_gct,
    stride_gch,
    stride_abh,
    stride_ac,
    stride_ar,
    is_multi_step: tl.constexpr,
    has_g: tl.constexpr,
    fuse_softplus: tl.constexpr,
    has_dt_bias: tl.constexpr,
    has_decay_lower_bound: tl.constexpr,
    is_fp32: tl.constexpr,
    chunk_size: tl.constexpr,
    block_k: tl.constexpr,
):
    """Compute chunk-local cumsum ``G`` and strictly lower-triangular ``A``."""
    bh = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    b = bh // h_v
    hv = bh % h_v
    hk = hv // gqa_ratio

    offs_i = tl.arange(0, chunk_size).to(tl.int64)
    offs_t = c * chunk_size + offs_i
    t_mask = offs_t < seq_len
    offs_k = tl.arange(0, block_k).to(tl.int64)
    k_mask = offs_k < d_k

    if is_multi_step:
        tok_t, step_p, step_p_i32 = _decompose_dp_index(c, n_h, chunk_size)
        beta_ptr_t = (
            beta_ptr + b * stride_bb + tok_t * stride_bt + hv * stride_bh + step_p * stride_bp
        )
        g_mask = t_mask & (step_p_i32 == 0)
    else:
        tok_t = offs_t
        beta_ptr_t = beta_ptr + b * stride_bb + offs_t * stride_bt + hv * stride_bh
        g_mask = t_mask

    beta_val = tl.load(beta_ptr_t, mask=t_mask, other=0.0).to(tl.float32)
    if fuse_softplus:
        beta_val = tl.where(t_mask, tl.sigmoid(beta_val), 0.0)

    if has_g:
        g_val = tl.load(
            g_ptr + b * stride_gb + tok_t * stride_gt + hv * stride_gh,
            mask=g_mask,
            other=0.0,
        ).to(tl.float32)
        neg_exp_alog = (
            -tl.exp(tl.load(a_log_ptr + hv * stride_alog).to(tl.float32)) if fuse_softplus else 0.0
        )
        dt_val = (
            tl.load(dt_bias_ptr + hv * stride_dt).to(tl.float32)
            if (fuse_softplus and has_dt_bias)
            else 0.0
        )
        g_val = _eval_decay_f32(
            g_val,
            neg_exp_alog,
            dt_val,
            decay_lower_bound,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            has_decay_lower_bound=has_decay_lower_bound,
        )
        # Clamp at FP32 exp underflow (-104 -> exp=0) so hard resets keep local diffs intact.
        g_val = tl.where(g_mask, tl.maximum(g_val, -104.0), 0.0)
        g_cum = tl.cumsum(g_val, axis=0)
        tl.store(
            g_cum_ptr + b * stride_gcb + offs_t * stride_gct + hv * stride_gch,
            g_cum,
            mask=t_mask,
        )
    else:
        g_cum = tl.zeros([chunk_size], dtype=tl.float32)

    k_tile = tl.load(
        k_ptr + b * stride_kb + offs_t[:, None] * stride_kt + hk * stride_kh + offs_k[None, :],
        mask=t_mask[:, None] & k_mask[None, :],
        other=0.0,
    )
    kk = _dot(k_tile, tl.trans(k_tile), is_fp32=is_fp32)

    strict_mask = (offs_i[:, None] > offs_i[None, :]) & t_mask[:, None] & t_mask[None, :]
    if has_g:
        g_diff = tl.where(strict_mask, g_cum[:, None] - g_cum[None, :], 0.0)
        a_mat = tl.where(strict_mask, kk * beta_val[:, None] * tl.exp(g_diff), 0.0)
    else:
        a_mat = tl.where(strict_mask, kk * beta_val[:, None], 0.0)

    a_base = a_ptr + bh * stride_abh + c * stride_ac
    tl.store(a_base + offs_i[:, None] * stride_ar + offs_i[None, :], a_mat)


@triton.jit
def gdn_chunk_solve_tril_kernel(
    a_ptr,
    t_ptr,
    stride_abh,
    stride_ac,
    stride_ar,
    stride_tbh,
    stride_tc,
    stride_tr,
):
    """Invert 64x64 unit lower-triangular ``I + A`` in FP32 via batched 4x(16x16) + block merges.

    Reads ``a_ptr`` strictly read-only and writes ``T = (I + A)^{-1}`` to a disjoint
    ``t_ptr`` (avoiding intra-CTA write/read races across warps and allowing narrower
    ``bf16``/``fp16`` storage for downstream WY matmuls).
    """
    bh = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    abase = a_ptr + bh * stride_abh + c * stride_ac
    tbase = t_ptr + bh * stride_tbh + c * stride_tc
    out_ty = t_ptr.dtype.element_ty

    # Batch all four 16x16 diagonal blocks into [4, 16, 16]: 15 serial steps instead of 60.
    blk = tl.arange(0, 4).to(tl.int64)
    o16 = tl.arange(0, 16).to(tl.int64)
    row_base = blk * 16

    inv4 = tl.where(o16[None, :, None] == o16[None, None, :], 1.0, 0.0).to(tl.float32)
    inv4 = tl.broadcast_to(inv4, (4, 16, 16))
    for i in range(1, 16):
        row_a = tl.load(
            abase + (row_base[:, None] + i) * stride_ar + (row_base[:, None] + o16[None, :])
        ).to(tl.float32)
        row_a = tl.where(o16[None, :] < i, row_a, 0.0)
        new_row = -tl.sum(row_a[:, :, None] * inv4, axis=1)
        new_row = tl.where(o16[None, :] == i, 1.0, new_row)
        inv4 = tl.where(o16[None, :, None] == i, new_row[:, None, :], inv4)

    tl.store(
        tbase
        + (row_base[:, None, None] + o16[None, :, None]) * stride_tr
        + (row_base[:, None, None] + o16[None, None, :]),
        inv4.to(out_ty),
    )

    o0 = o16
    o1 = o16 + 16
    o2 = o16 + 32
    o3 = o16 + 48
    z16 = tl.zeros([16, 16], dtype=out_ty)
    tl.store(tbase + o0[:, None] * stride_tr + o1[None, :], z16)
    tl.store(tbase + o0[:, None] * stride_tr + o2[None, :], z16)
    tl.store(tbase + o0[:, None] * stride_tr + o3[None, :], z16)
    tl.store(tbase + o1[:, None] * stride_tr + o2[None, :], z16)
    tl.store(tbase + o1[:, None] * stride_tr + o3[None, :], z16)
    tl.store(tbase + o2[:, None] * stride_tr + o3[None, :], z16)

    t00 = tl.sum(tl.where(blk[:, None, None] == 0, inv4, 0.0), axis=0)
    t11 = tl.sum(tl.where(blk[:, None, None] == 1, inv4, 0.0), axis=0)
    t22 = tl.sum(tl.where(blk[:, None, None] == 2, inv4, 0.0), axis=0)
    t33 = tl.sum(tl.where(blk[:, None, None] == 3, inv4, 0.0), axis=0)

    a10 = tl.load(abase + o1[:, None] * stride_ar + o0[None, :])
    a32 = tl.load(abase + o3[:, None] * stride_ar + o2[None, :])
    t10 = -tl.dot(tl.dot(t11, a10, input_precision="ieee"), t00, input_precision="ieee")
    t32 = -tl.dot(tl.dot(t33, a32, input_precision="ieee"), t22, input_precision="ieee")
    tl.store(tbase + o1[:, None] * stride_tr + o0[None, :], t10.to(out_ty))
    tl.store(tbase + o3[:, None] * stride_tr + o2[None, :], t32.to(out_ty))

    a20 = tl.load(abase + o2[:, None] * stride_ar + o0[None, :])
    a21 = tl.load(abase + o2[:, None] * stride_ar + o1[None, :])
    a30 = tl.load(abase + o3[:, None] * stride_ar + o0[None, :])
    a31 = tl.load(abase + o3[:, None] * stride_ar + o1[None, :])

    b20 = tl.dot(t22, a20, input_precision="ieee")
    b21 = tl.dot(t22, a21, input_precision="ieee")
    b30 = tl.dot(t32, a20, input_precision="ieee") + tl.dot(t33, a30, input_precision="ieee")
    b31 = tl.dot(t32, a21, input_precision="ieee") + tl.dot(t33, a31, input_precision="ieee")

    t21 = -tl.dot(b21, t11, input_precision="ieee")
    t20 = -(tl.dot(b20, t00, input_precision="ieee") + tl.dot(b21, t10, input_precision="ieee"))
    t31 = -tl.dot(b31, t11, input_precision="ieee")
    t30 = -(tl.dot(b30, t00, input_precision="ieee") + tl.dot(b31, t10, input_precision="ieee"))

    tl.store(tbase + o2[:, None] * stride_tr + o0[None, :], t20.to(out_ty))
    tl.store(tbase + o2[:, None] * stride_tr + o1[None, :], t21.to(out_ty))
    tl.store(tbase + o3[:, None] * stride_tr + o0[None, :], t30.to(out_ty))
    tl.store(tbase + o3[:, None] * stride_tr + o1[None, :], t31.to(out_ty))


@triton.jit
def gdn_chunk_wy_kernel(
    t_ptr,
    k_ptr,
    v_ptr,
    g_cum_ptr,
    beta_ptr,
    w_ptr,
    u_ptr,
    seq_len,
    h_v,
    d_k,
    d_v,
    n_h,
    gqa_ratio,
    stride_tbh,
    stride_tc,
    stride_tr,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_vp,
    stride_vd,
    stride_gcb,
    stride_gct,
    stride_gch,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_bp,
    stride_wb,
    stride_wt,
    stride_wh,
    stride_ub,
    stride_ut,
    stride_uh,
    is_multi_step: tl.constexpr,
    has_g: tl.constexpr,
    fuse_softplus: tl.constexpr,
    is_fp32: tl.constexpr,
    chunk_size: tl.constexpr,
    block_d: tl.constexpr,
):
    """Compute both WY factors ``U = T @ (beta * V)`` and ``W = T @ (beta * exp(G) * K)``."""
    bh = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    b = bh // h_v
    hv = bh % h_v
    hk = hv // gqa_ratio

    offs_i = tl.arange(0, chunk_size).to(tl.int64)
    offs_t = c * chunk_size + offs_i
    t_mask = offs_t < seq_len
    dot_ty = k_ptr.dtype.element_ty

    if is_multi_step:
        tok_t, step_p, _ = _decompose_dp_index(c, n_h, chunk_size)
        beta_val = tl.load(
            beta_ptr + b * stride_bb + tok_t * stride_bt + hv * stride_bh + step_p * stride_bp,
            mask=t_mask,
            other=0.0,
        ).to(tl.float32)
        v_row_ptr = v_ptr + b * stride_vb + hv * stride_vh + tok_t * stride_vt + step_p * stride_vp
    else:
        beta_val = tl.load(
            beta_ptr + b * stride_bb + offs_t * stride_bt + hv * stride_bh,
            mask=t_mask,
            other=0.0,
        ).to(tl.float32)
        v_row_ptr = v_ptr + b * stride_vb + hv * stride_vh + offs_t * stride_vt
    if fuse_softplus:
        beta_val = tl.where(t_mask, tl.sigmoid(beta_val), 0.0)

    t_mat = tl.load(
        t_ptr + bh * stride_tbh + c * stride_tc + offs_i[:, None] * stride_tr + offs_i[None, :]
    )
    if not is_fp32:
        t_mat = t_mat.to(dot_ty)

    for v_start in range(0, d_v, block_d):
        offs_v = v_start + tl.arange(0, block_d).to(tl.int64)
        v_mask = offs_v < d_v
        v_tile = tl.load(
            v_row_ptr[:, None] + offs_v[None, :] * stride_vd,
            mask=t_mask[:, None] & v_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        v_scaled = v_tile * beta_val[:, None]
        u_tile = _dot(t_mat, v_scaled if is_fp32 else v_scaled.to(dot_ty), is_fp32=is_fp32)
        tl.store(
            u_ptr + b * stride_ub + offs_t[:, None] * stride_ut + hv * stride_uh + offs_v[None, :],
            u_tile.to(u_ptr.dtype.element_ty),
            mask=t_mask[:, None] & v_mask[None, :],
        )

    if has_g:
        g_cum = tl.load(
            g_cum_ptr + b * stride_gcb + offs_t * stride_gct + hv * stride_gch,
            mask=t_mask,
            other=0.0,
        ).to(tl.float32)
        k_scale = beta_val * tl.exp(g_cum)
    else:
        k_scale = beta_val
    for k_start in range(0, d_k, block_d):
        offs_k = k_start + tl.arange(0, block_d).to(tl.int64)
        k_mask = offs_k < d_k
        k_tile = tl.load(
            k_ptr + b * stride_kb + offs_t[:, None] * stride_kt + hk * stride_kh + offs_k[None, :],
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        k_scaled = k_tile * k_scale[:, None]
        w_tile = _dot(t_mat, k_scaled if is_fp32 else k_scaled.to(dot_ty), is_fp32=is_fp32)
        tl.store(
            w_ptr + b * stride_wb + offs_t[:, None] * stride_wt + hv * stride_wh + offs_k[None, :],
            w_tile.to(w_ptr.dtype.element_ty),
            mask=t_mask[:, None] & k_mask[None, :],
        )


@triton.jit
def gdn_chunk_state_scan_kernel(
    k_ptr,
    w_ptr,
    u_ptr,
    g_cum_ptr,
    state_ptr,
    state_idx_ptr,
    h_ptr,
    v_new_ptr,
    seq_len,
    num_chunks,
    h_v,
    d_k,
    d_v,
    n_h,
    gqa_ratio,
    num_slots,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_wb,
    stride_wt,
    stride_wh,
    stride_ub,
    stride_ut,
    stride_uh,
    stride_gcb,
    stride_gct,
    stride_gch,
    stride_sb,
    stride_sh,
    stride_sk,
    stride_sv,
    stride_si,
    stride_hbh,
    stride_hc,
    stride_hk,
    stride_vnb,
    stride_vnt,
    stride_vnh,
    is_multi_step: tl.constexpr,
    has_g: tl.constexpr,
    has_state: tl.constexpr,
    has_state_indices: tl.constexpr,
    commit_x: tl.constexpr,
    is_fp32: tl.constexpr,
    has_k2: tl.constexpr,
    chunk_size: tl.constexpr,
    slice_k: tl.constexpr,
    block_v: tl.constexpr,
):
    """Sequential chunk state scan keeping ``S`` in FP32 registers across chunks.

    Uses scalar chunk-pointer stepping (avoiding live 2-D ``int64`` offset tiles across
    loop iterations) with either a single unified ``[slice_k, block_v]`` state tile
    (``has_k2=False``) or two ``[64, block_v]`` slices for FP32 ``d_k > 64``.
    """
    bh = tl.program_id(0).to(tl.int64)
    pid_v = tl.program_id(1).to(tl.int64)
    b = bh // h_v
    hv = bh % h_v
    hk = hv // gqa_ratio
    dot_ty = k_ptr.dtype.element_ty
    h_ty = h_ptr.dtype.element_ty
    vn_ty = v_new_ptr.dtype.element_ty

    offs_i = tl.arange(0, chunk_size)
    offs_k0 = tl.arange(0, slice_k)
    offs_k1 = offs_k0 + slice_k
    offs_v = (pid_v * block_v).to(tl.int32) + tl.arange(0, block_v)
    k0_mask = offs_k0 < d_k
    k1_mask = offs_k1 < d_k
    v_mask = offs_v < d_v
    s0_mask = k0_mask[:, None] & v_mask[None, :]
    s1_mask = k1_mask[:, None] & v_mask[None, :]

    if has_state:
        if has_state_indices:
            slot = tl.load(state_idx_ptr + b * stride_si).to(tl.int64)
            valid_slot = (slot >= 0) & (slot < num_slots)
        else:
            slot = b
            valid_slot = True
        state_base = state_ptr + slot * stride_sb + hv * stride_sh
        s0 = tl.load(
            state_base + offs_k0[:, None] * stride_sk + offs_v[None, :] * stride_sv,
            mask=s0_mask & valid_slot,
            other=0.0,
        ).to(tl.float32)
        s1 = (
            tl.load(
                state_base + offs_k1[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                mask=s1_mask & valid_slot,
                other=0.0,
            ).to(tl.float32)
            if has_k2
            else tl.zeros([slice_k, block_v], dtype=tl.float32)
        )
    else:
        slot = tl.full((), 0, dtype=tl.int64)
        valid_slot = False
        s0 = tl.zeros([slice_k, block_v], dtype=tl.float32)
        s1 = tl.zeros([slice_k, block_v], dtype=tl.float32)

    w_c = w_ptr + b * stride_wb + hv * stride_wh
    k_c = k_ptr + b * stride_kb + hk * stride_kh
    u_c = u_ptr + b * stride_ub + hv * stride_uh
    vn_c = v_new_ptr + b * stride_vnb + hv * stride_vnh
    h_c = h_ptr + bh * stride_hbh
    gc_c = g_cum_ptr + b * stride_gcb + hv * stride_gch if has_g else g_cum_ptr

    w_step = chunk_size * stride_wt
    k_step = chunk_size * stride_kt
    u_step = chunk_size * stride_ut
    vn_step = chunk_size * stride_vnt
    gc_step = chunk_size * stride_gct

    h_next_c = 0
    for c in range(num_chunks):
        is_save = (c == h_next_c) if is_multi_step else True
        tl.store(
            h_c + offs_k0[:, None] * stride_hk + offs_v[None, :],
            s0.to(h_ty),
            mask=s0_mask & is_save if is_multi_step else s0_mask,
        )
        if has_k2:
            tl.store(
                h_c + offs_k1[:, None] * stride_hk + offs_v[None, :],
                s1.to(h_ty),
                mask=s1_mask & is_save if is_multi_step else s1_mask,
            )
        if is_multi_step:
            h_c = tl.where(is_save, h_c + stride_hc, h_c)
            h_next_c = tl.where(is_save, h_next_c + n_h, h_next_c)
        else:
            h_c += stride_hc

        rem_t = seq_len - c * chunk_size
        t_mask = offs_i < rem_t

        w0 = tl.load(
            w_c + offs_i[:, None] * stride_wt + offs_k0[None, :],
            mask=t_mask[:, None] & k0_mask[None, :],
            other=0.0,
        )
        ws = _dot(w0, s0 if is_fp32 else s0.to(dot_ty), is_fp32=is_fp32)
        if has_k2:
            w1 = tl.load(
                w_c + offs_i[:, None] * stride_wt + offs_k1[None, :],
                mask=t_mask[:, None] & k1_mask[None, :],
                other=0.0,
            )
            ws = _dot_acc(w1, s1 if is_fp32 else s1.to(dot_ty), ws, is_fp32=is_fp32)

        u_tile = tl.load(
            u_c + offs_i[:, None] * stride_ut + offs_v[None, :],
            mask=t_mask[:, None] & v_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        v_new = tl.where(t_mask[:, None], u_tile - ws, 0.0)
        tl.store(
            vn_c + offs_i[:, None] * stride_vnt + offs_v[None, :],
            v_new.to(vn_ty),
            mask=t_mask[:, None] & v_mask[None, :],
        )

        # Apply per-token chunk-end decay to v_new instead of k so k0/k1 stay in dot_ty.
        if has_g:
            last_i = tl.minimum(chunk_size, rem_t) - 1
            g_last = tl.load(gc_c + last_i * stride_gct).to(tl.float32)
            g_chunk = tl.load(gc_c + offs_i * stride_gct, mask=t_mask, other=0.0).to(tl.float32)
            decay_last = tl.exp(g_last)
            s0 = s0 * decay_last
            if has_k2:
                s1 = s1 * decay_last
            v_decay = tl.where(t_mask, tl.exp(tl.where(t_mask, g_last - g_chunk, 0.0)), 0.0)
            v_new_dec = v_new * v_decay[:, None]
        else:
            v_new_dec = v_new

        v_dot = v_new_dec if is_fp32 else v_new_dec.to(dot_ty)
        k0 = tl.load(
            k_c + offs_i[:, None] * stride_kt + offs_k0[None, :],
            mask=t_mask[:, None] & k0_mask[None, :],
            other=0.0,
        )
        s0 = _dot_acc(tl.trans(k0), v_dot, s0, is_fp32=is_fp32)
        if has_k2:
            k1 = tl.load(
                k_c + offs_i[:, None] * stride_kt + offs_k1[None, :],
                mask=t_mask[:, None] & k1_mask[None, :],
                other=0.0,
            )
            s1 = _dot_acc(tl.trans(k1), v_dot, s1, is_fp32=is_fp32)

        w_c += w_step
        k_c += k_step
        u_c += u_step
        vn_c += vn_step
        if has_g:
            gc_c += gc_step

    if has_state and commit_x:  # noqa: SIM102
        if valid_slot:
            state_base = state_ptr + slot * stride_sb + hv * stride_sh
            tl.store(
                state_base + offs_k0[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                s0.to(state_ptr.dtype.element_ty),
                mask=s0_mask,
            )
            if has_k2:
                tl.store(
                    state_base + offs_k1[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                    s1.to(state_ptr.dtype.element_ty),
                    mask=s1_mask,
                )


@triton.jit
def _accum_qh_tile(
    q_ptr,
    h_ptr,
    b,
    bh,
    hk,
    c,
    offs_t,
    t_mask,
    offs_v,
    v_mask,
    d_k,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_hbh,
    stride_hc,
    stride_hk,
    g_exp,
    out,
    *,
    apply_g: tl.constexpr,
    is_fp32: tl.constexpr,
    block_k: tl.constexpr,
):
    dot_ty = q_ptr.dtype.element_ty
    for k_start in range(0, d_k, block_k):
        offs_k = k_start + tl.arange(0, block_k).to(tl.int64)
        k_mask = offs_k < d_k
        q_k = tl.load(
            q_ptr + b * stride_qb + offs_t[:, None] * stride_qt + hk * stride_qh + offs_k[None, :],
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        if apply_g:
            q_k = (
                (q_k.to(tl.float32) * g_exp) if is_fp32 else (q_k.to(tl.float32) * g_exp).to(dot_ty)
            )
        h_k = tl.load(
            h_ptr + bh * stride_hbh + c * stride_hc + offs_k[:, None] * stride_hk + offs_v[None, :],
            mask=k_mask[:, None] & v_mask[None, :],
            other=0.0,
        )
        out = _dot_acc(q_k, h_k, out, is_fp32=is_fp32)
    return out


@triton.jit
def _accum_intra_step(
    q_ptr,
    k_step_base,
    vn_step_base,
    b,
    hk,
    offs_t,
    t_mask,
    offs_v,
    v_mask,
    causal_mask,
    g_chunk,
    d_k,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_kt_tok,
    stride_vnt_tok,
    out,
    *,
    has_g: tl.constexpr,
    is_fp32: tl.constexpr,
    chunk_size: tl.constexpr,
    block_k: tl.constexpr,
):
    dot_ty = q_ptr.dtype.element_ty
    qk = tl.zeros([chunk_size, chunk_size], dtype=tl.float32)
    for k_start in range(0, d_k, block_k):
        offs_k = k_start + tl.arange(0, block_k).to(tl.int64)
        k_mask = offs_k < d_k
        q_k = tl.load(
            q_ptr + b * stride_qb + offs_t[:, None] * stride_qt + hk * stride_qh + offs_k[None, :],
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        k_k = tl.load(
            k_step_base + offs_t[:, None] * stride_kt_tok + offs_k[None, :],
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        qk = _dot_acc(q_k, tl.trans(k_k), qk, is_fp32=is_fp32)
    if has_g:
        g_diff = tl.where(causal_mask, g_chunk[:, None] - g_chunk[None, :], 0.0)
        attn = tl.where(causal_mask, qk * tl.exp(g_diff), 0.0)
    else:
        attn = tl.where(causal_mask, qk, 0.0)
    v_new = tl.load(
        vn_step_base + offs_t[:, None] * stride_vnt_tok + offs_v[None, :],
        mask=t_mask[:, None] & v_mask[None, :],
        other=0.0,
    )
    return _dot_acc(attn if is_fp32 else attn.to(dot_ty), v_new, out, is_fp32=is_fp32)


@triton.jit
def gdn_chunk_output_kernel(
    q_ptr,
    k_ptr,
    h_ptr,
    v_new_ptr,
    g_cum_ptr,
    g_ptr,
    a_log_ptr,
    dt_bias_ptr,
    nw_ptr,
    z_ptr,
    o_ptr,
    seq_len,
    h_v,
    d_k,
    d_v,
    n_h,
    gqa_ratio,
    scale,
    decay_lower_bound,
    norm_eps,
    norm_weight_offset,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_hbh,
    stride_hc,
    stride_hk,
    stride_vnb,
    stride_vnt,
    stride_vnh,
    stride_gcb,
    stride_gct,
    stride_gch,
    stride_gb,
    stride_gt,
    stride_gh,
    stride_alog,
    stride_dt,
    stride_nwh,
    stride_nw,
    stride_zb,
    stride_zt,
    stride_zh,
    stride_zd,
    stride_ob,
    stride_ot,
    stride_oh,
    is_multi_step: tl.constexpr,
    has_g: tl.constexpr,
    fuse_softplus: tl.constexpr,
    has_dt_bias: tl.constexpr,
    has_decay_lower_bound: tl.constexpr,
    fuse_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_gate: tl.constexpr,
    norm_gate_silu: tl.constexpr,
    norm_before_gate: tl.constexpr,
    is_fp32: tl.constexpr,
    pre_decay_q: tl.constexpr,
    chunk_size: tl.constexpr,
    block_k: tl.constexpr,
    block_v: tl.constexpr,
):
    """Parallel tiled inter+intra chunk output ``scale * (exp(G) * QH + tril(QK * dG) @ V_new)``."""
    bh = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    pid_v = tl.program_id(2).to(tl.int64)
    b = bh // h_v
    hv = bh % h_v
    hk = hv // gqa_ratio

    offs_i = tl.arange(0, chunk_size).to(tl.int64)
    offs_t = c * chunk_size + offs_i
    t_mask = offs_t < seq_len
    offs_v = pid_v * block_v + tl.arange(0, block_v).to(tl.int64)
    v_mask = offs_v < d_v
    dot_ty = q_ptr.dtype.element_ty

    causal_mask = (offs_i[:, None] >= offs_i[None, :]) & t_mask[:, None] & t_mask[None, :]
    if has_g:
        if is_multi_step:
            g_val = tl.load(
                g_ptr + b * stride_gb + offs_t * stride_gt + hv * stride_gh,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
            neg_exp_alog = (
                -tl.exp(tl.load(a_log_ptr + hv * stride_alog).to(tl.float32))
                if fuse_softplus
                else 0.0
            )
            dt_val = (
                tl.load(dt_bias_ptr + hv * stride_dt).to(tl.float32)
                if (fuse_softplus and has_dt_bias)
                else 0.0
            )
            g_val = _eval_decay_f32(
                g_val,
                neg_exp_alog,
                dt_val,
                decay_lower_bound,
                fuse_softplus=fuse_softplus,
                has_dt_bias=has_dt_bias,
                has_decay_lower_bound=has_decay_lower_bound,
            )
            g_chunk = tl.cumsum(tl.where(t_mask, tl.maximum(g_val, -104.0), 0.0), axis=0)
        else:
            g_chunk = tl.load(
                g_cum_ptr + b * stride_gcb + offs_t * stride_gct + hv * stride_gch,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
    else:
        g_chunk = tl.zeros([chunk_size], dtype=tl.float32)

    # With pre_decay_q=True (BF16), finish intra-chunk attn @ V_new before loading H so
    # qk/attn die first and block_v=128 fits zero-spill; with pre_decay_q=False (FP16/FP32),
    # multiply exp(G) in FP32 after Q @ H to avoid subnormal underflow on strong decay.
    if pre_decay_q or is_multi_step:
        out = tl.zeros([chunk_size, block_v], dtype=tl.float32)
        if not pre_decay_q:
            out = _accum_qh_tile(
                q_ptr,
                h_ptr,
                b,
                bh,
                hk,
                c,
                offs_t,
                t_mask,
                offs_v,
                v_mask,
                d_k,
                stride_qb,
                stride_qt,
                stride_qh,
                stride_hbh,
                stride_hc,
                stride_hk,
                g_chunk,
                out,
                apply_g=False,
                is_fp32=is_fp32,
                block_k=block_k,
            )
            if has_g:
                out = out * tl.exp(g_chunk)[:, None]

        k_step_base = k_ptr + b * stride_kb + hk * stride_kh
        vn_step_base = v_new_ptr + b * stride_vnb + hv * stride_vnh
        if is_multi_step:
            stride_kt_tok = n_h * stride_kt
            stride_vnt_tok = n_h * stride_vnt
            for _step in range(n_h):
                out = _accum_intra_step(
                    q_ptr,
                    k_step_base,
                    vn_step_base,
                    b,
                    hk,
                    offs_t,
                    t_mask,
                    offs_v,
                    v_mask,
                    causal_mask,
                    g_chunk,
                    d_k,
                    stride_qb,
                    stride_qt,
                    stride_qh,
                    stride_kt_tok,
                    stride_vnt_tok,
                    out,
                    has_g=has_g,
                    is_fp32=is_fp32,
                    chunk_size=chunk_size,
                    block_k=block_k,
                )
                k_step_base += stride_kt
                vn_step_base += stride_vnt
        else:
            out = _accum_intra_step(
                q_ptr,
                k_step_base,
                vn_step_base,
                b,
                hk,
                offs_t,
                t_mask,
                offs_v,
                v_mask,
                causal_mask,
                g_chunk,
                d_k,
                stride_qb,
                stride_qt,
                stride_qh,
                stride_kt,
                stride_vnt,
                out,
                has_g=has_g,
                is_fp32=is_fp32,
                chunk_size=chunk_size,
                block_k=block_k,
            )

        if pre_decay_q:
            g_exp = (
                tl.exp(g_chunk)[:, None] if has_g else tl.zeros([chunk_size, 1], dtype=tl.float32)
            )
            out = _accum_qh_tile(
                q_ptr,
                h_ptr,
                b,
                bh,
                hk,
                c,
                offs_t,
                t_mask,
                offs_v,
                v_mask,
                d_k,
                stride_qb,
                stride_qt,
                stride_qh,
                stride_hbh,
                stride_hc,
                stride_hk,
                g_exp,
                out,
                apply_g=has_g,
                is_fp32=is_fp32,
                block_k=block_k,
            )
    else:
        # Single-step FP16/FP32: fuse Q @ H and Q @ K^T to load each q_k tile only once.
        inter = tl.zeros([chunk_size, block_v], dtype=tl.float32)
        qk = tl.zeros([chunk_size, chunk_size], dtype=tl.float32)
        for k_start in range(0, d_k, block_k):
            offs_k = k_start + tl.arange(0, block_k).to(tl.int64)
            k_mask = offs_k < d_k
            q_k = tl.load(
                q_ptr
                + b * stride_qb
                + offs_t[:, None] * stride_qt
                + hk * stride_qh
                + offs_k[None, :],
                mask=t_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            h_k = tl.load(
                h_ptr
                + bh * stride_hbh
                + c * stride_hc
                + offs_k[:, None] * stride_hk
                + offs_v[None, :],
                mask=k_mask[:, None] & v_mask[None, :],
                other=0.0,
            )
            inter = _dot_acc(q_k, h_k, inter, is_fp32=is_fp32)
            k_k = tl.load(
                k_ptr
                + b * stride_kb
                + offs_t[:, None] * stride_kt
                + hk * stride_kh
                + offs_k[None, :],
                mask=t_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            qk = _dot_acc(q_k, tl.trans(k_k), qk, is_fp32=is_fp32)

        if has_g:
            inter = inter * tl.exp(g_chunk)[:, None]
            g_diff = tl.where(causal_mask, g_chunk[:, None] - g_chunk[None, :], 0.0)
            attn = tl.where(causal_mask, qk * tl.exp(g_diff), 0.0)
        else:
            attn = tl.where(causal_mask, qk, 0.0)

        v_new = tl.load(
            v_new_ptr
            + b * stride_vnb
            + offs_t[:, None] * stride_vnt
            + hv * stride_vnh
            + offs_v[None, :],
            mask=t_mask[:, None] & v_mask[None, :],
            other=0.0,
        )
        out = _dot_acc(attn if is_fp32 else attn.to(dot_ty), v_new, inter, is_fp32=is_fp32)
    out = out * scale
    if fuse_norm:
        nw_val = (
            tl.load(nw_ptr + hv * stride_nwh + offs_v * stride_nw, mask=v_mask, other=0.0).to(
                tl.float32
            )
            + norm_weight_offset
            if has_norm_weight
            else tl.zeros([block_v], dtype=tl.float32)
        )
        z_val = (
            tl.load(
                z_ptr
                + b * stride_zb
                + offs_t[:, None] * stride_zt
                + hv * stride_zh
                + offs_v[None, :] * stride_zd,
                mask=t_mask[:, None] & v_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            if has_norm_gate
            else tl.zeros([chunk_size, block_v], dtype=tl.float32)
        )
        out = _apply_rms_norm_gate(
            out,
            d_v,
            v_mask,
            norm_eps,
            nw_val,
            z_val,
            has_norm_weight=has_norm_weight,
            has_norm_gate=has_norm_gate,
            norm_gate_silu=norm_gate_silu,
            reduce_axis=1,
            norm_before_gate=norm_before_gate,
        )

    tl.store(
        o_ptr + b * stride_ob + offs_t[:, None] * stride_ot + hv * stride_oh + offs_v[None, :],
        out.to(o_ptr.dtype.element_ty),
        mask=t_mask[:, None] & v_mask[None, :],
    )
