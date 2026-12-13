"""Pure Triton JIT kernels for fused recurrent Gated DeltaNet and softplus decay gates."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from .conv1d import _ring_wrap


@triton.jit
def _gdn_recurrent_step(
    s_tile,
    k_val,
    v_val,
    g_val,
    beta_val,
    has_g: tl.constexpr,
):
    """Advance ``s_tile [block_k, block_v]`` by one Gated DeltaNet recurrence step."""
    if has_g:
        s_tile = s_tile * tl.exp(g_val)
    kv_mem = tl.sum(s_tile * k_val[:, None], axis=0)
    delta = (v_val - kv_mem) * beta_val
    return s_tile + k_val[:, None] * delta[None, :]


@triton.jit
def _l2_normalize_1d(vec, eps):
    return vec * tl.rsqrt(tl.sum(vec * vec, axis=0) + eps)


@triton.jit
def _l2_normalize_pair(q_val, k_val, eps, keep_1d_layout: tl.constexpr = False):
    """L2-normalize Q and K together in a single cross-warp reduction."""
    qk = tl.join(q_val, k_val)
    qk_sq = tl.sum(qk * qk, axis=0)
    if keep_1d_layout:
        # Scaling inside joined [block_k, 2] form prevents Triton's layout-conversion pass
        # from cloning 1-D conv shift registers into the wide 2-D state slice layout.
        return tl.split(qk * tl.rsqrt(qk_sq + eps)[None, :])
    q_sq, k_sq = tl.split(qk_sq)
    return q_val * tl.rsqrt(q_sq + eps), k_val * tl.rsqrt(k_sq + eps)


@triton.jit
def _softplus_decay_f32(a_val, b_val, neg_exp_alog, dt_val, has_dt_bias: tl.constexpr):
    """Compute exact FP32 ``g = neg_exp_alog * softplus(a + dt_bias)`` and ``beta = sigmoid(b)``."""
    if has_dt_bias:
        a_val = a_val + dt_val
    safe_a = tl.where(a_val > 20.0, 0.0, a_val)
    exp_a = tl.exp(safe_a)
    # Higham cancellation-free log1p(exp_a): exact across the entire FP32 negative tail.
    one_plus = 1.0 + exp_a
    log1p_exp = tl.where(one_plus == 1.0, exp_a, exp_a * (tl.log(one_plus) / (one_plus - 1.0)))
    softplus_a = tl.where(a_val > 20.0, a_val, log1p_exp)
    return neg_exp_alog * softplus_a, tl.sigmoid(b_val)


@triton.jit
def _apply_rms_norm_gate(
    out_val,
    d_v,
    v_mask,
    norm_eps,
    nw_val,
    z_val,
    has_norm_weight: tl.constexpr,
    has_norm_gate: tl.constexpr,
    norm_gate_silu: tl.constexpr,
    reduce_axis: tl.constexpr,
):
    """Apply FP32 per-head RMSNorm and optional SiLU/sigmoid gate along ``reduce_axis``."""
    if reduce_axis == 0:
        sq = tl.where(v_mask, out_val * out_val, 0.0)
        rstd = tl.rsqrt(tl.sum(sq, axis=0) / d_v + norm_eps)
        out_val = out_val * rstd
        if has_norm_weight:
            out_val = out_val * nw_val
    else:
        sq = tl.where(v_mask[None, :], out_val * out_val, 0.0)
        rstd = tl.rsqrt(tl.sum(sq, axis=1) / d_v + norm_eps)
        out_val = out_val * rstd[:, None]
        if has_norm_weight:
            out_val = out_val * nw_val[None, :]
    if has_norm_gate:
        gate_act = z_val * tl.sigmoid(z_val) if norm_gate_silu else tl.sigmoid(z_val)
        out_val = out_val * gate_act
    return out_val


@triton.jit
def _load_conv_shift(
    cw_ptr,
    cb_ptr,
    cs_base,
    ch_base,
    offs_d,
    c_mask,
    c_valid,
    ring_pos,
    ring_size,
    stride_wc,
    stride_wk,
    stride_cb,
    stride_cst,
    has_bias: tl.constexpr,
    has_conv_state: tl.constexpr,
    pow2_ring: tl.constexpr,
    kernel_size: tl.constexpr,
):
    """Preload right-aligned weights and up to 3 history tokens in input dtype (``K <= 4, d=1``)."""
    offs_c = ch_base + offs_d
    w_off = offs_c * stride_wc
    w_last = tl.load((cw_ptr + (kernel_size - 1) * stride_wk) + w_off, mask=c_mask, other=0.0)
    z = tl.zeros_like(w_last)
    # Keep loop-carried history registers in activation dtype even when conv_weight is FP32.
    z_h = z.to(cs_base.dtype.element_ty)
    w0 = tl.load(cw_ptr + w_off, mask=c_mask, other=0.0) if kernel_size >= 4 else z
    w1 = (
        tl.load((cw_ptr + (kernel_size - 3) * stride_wk) + w_off, mask=c_mask, other=0.0)
        if kernel_size >= 3
        else z
    )
    w2 = (
        tl.load((cw_ptr + (kernel_size - 2) * stride_wk) + w_off, mask=c_mask, other=0.0)
        if kernel_size >= 2
        else z
    )
    b = tl.load(cb_ptr + offs_c * stride_cb, mask=c_mask, other=0.0) if has_bias else z
    if has_conv_state and kernel_size >= 4:
        r0 = _ring_wrap(ring_pos - 3, ring_size, pow2_ring=pow2_ring)
        h0 = tl.load(cs_base + r0 * stride_cst + offs_c, mask=c_mask & c_valid, other=0.0)
    else:
        h0 = z_h
    if has_conv_state and kernel_size >= 3:
        r1 = _ring_wrap(ring_pos - 2, ring_size, pow2_ring=pow2_ring)
        h1 = tl.load(cs_base + r1 * stride_cst + offs_c, mask=c_mask & c_valid, other=0.0)
    else:
        h1 = z_h
    if has_conv_state and kernel_size >= 2:
        r2 = _ring_wrap(ring_pos - 1, ring_size, pow2_ring=pow2_ring)
        h2 = tl.load(cs_base + r2 * stride_cst + offs_c, mask=c_mask & c_valid, other=0.0)
    else:
        h2 = z_h
    return w0, w1, w2, w_last, b, h0, h1, h2


@triton.jit
def _eval_conv_shift(
    x_raw,
    h0,
    h1,
    h2,
    w0,
    w1,
    w2,
    w_last,
    b,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    kernel_size: tl.constexpr,
):
    """Apply one right-aligned shift-register conv1d step and shift history registers."""
    acc = x_raw.to(tl.float32) * w_last.to(tl.float32)
    if kernel_size >= 4:
        acc += h0.to(tl.float32) * w0.to(tl.float32)
    if kernel_size >= 3:
        acc += h1.to(tl.float32) * w1.to(tl.float32)
    if kernel_size >= 2:
        acc += h2.to(tl.float32) * w2.to(tl.float32)
    if has_bias:
        acc += b.to(tl.float32)
    if apply_silu:
        acc = acc * tl.sigmoid(acc)
    # Match standalone causal_conv1d -> gated_delta_net rounding identically.
    return acc.to(x_raw.dtype).to(tl.float32), h1, h2, x_raw


@triton.jit(do_not_specialize=("seq_len",))
def gdn_recurrent_kernel(  # noqa: C901 - fused speculative GDN recurrent kernel
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    a_log_ptr,
    dt_bias_ptr,
    nw_ptr,
    z_ptr,
    cw_ptr,
    cb_ptr,
    cs_ptr,
    cpos_ptr,
    state_ptr,
    state_idx_ptr,
    pk_ptr,
    pv_ptr,
    pg_ptr,
    pb_ptr,
    plen_ptr,
    o_ptr,
    seq_len,
    h_k,
    h_v,
    d_k,
    d_v,
    gqa_ratio,
    num_slots,
    num_conv_slots,
    ring_size,
    pend_cap,
    scale,
    l2norm_eps,
    norm_eps,
    norm_weight_offset,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_gb,
    stride_gt,
    stride_gh,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_alog,
    stride_dt,
    stride_nwh,
    stride_nw,
    stride_zb,
    stride_zt,
    stride_zh,
    stride_zd,
    stride_wc,
    stride_wk,
    stride_cb,
    stride_csb,
    stride_cst,
    stride_cp,
    stride_sb,
    stride_sh,
    stride_sk,
    stride_sv,
    stride_si,
    stride_pkb,
    stride_pkt,
    stride_pkh,
    stride_pkd,
    stride_pvb,
    stride_pvt,
    stride_pvh,
    stride_pvd,
    stride_pgb,
    stride_pgt,
    stride_pgh,
    stride_pbb,
    stride_pbt,
    stride_pbh,
    stride_pl,
    stride_ob,
    stride_ot,
    stride_oh,
    has_g: tl.constexpr,
    fuse_softplus: tl.constexpr,
    has_dt_bias: tl.constexpr,
    use_qk_l2norm: tl.constexpr,
    fuse_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_gate: tl.constexpr,
    norm_gate_silu: tl.constexpr,
    has_state: tl.constexpr,
    has_state_indices: tl.constexpr,
    has_pending: tl.constexpr,
    has_conv: tl.constexpr,
    has_conv_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    has_conv_state: tl.constexpr,
    pow2_ring: tl.constexpr,
    kernel_size: tl.constexpr,
    commit_x: tl.constexpr,
    block_k: tl.constexpr,
    block_v: tl.constexpr,
):
    """Unified recurrent decode, speculative verify, pending-replay, and fused conv1d kernel."""
    bh = tl.program_id(0).to(tl.int64)
    pid_v = tl.program_id(1)
    b = bh // h_v
    hv = bh % h_v
    hk = hv // gqa_ratio

    offs_k = tl.arange(0, block_k)
    offs_v = pid_v * block_v + tl.arange(0, block_v)
    k_mask = offs_k < d_k
    v_mask = offs_v < d_v
    sv_mask = k_mask[:, None] & v_mask[None, :]

    if has_state_indices:
        raw_slot = tl.load(state_idx_ptr + b * stride_si).to(tl.int64)
        s_valid = (raw_slot >= 0) & (raw_slot < num_slots) if has_state else False
        c_valid = (
            (raw_slot >= 0) & (raw_slot < num_conv_slots)
            if (has_conv and has_conv_state)
            else False
        )
        s_slot = raw_slot
        c_slot = raw_slot
    else:
        s_slot = b
        c_slot = b
        s_valid = has_state
        c_valid = has_conv and has_conv_state

    if fuse_softplus:
        neg_exp_alog = -tl.exp(tl.load(a_log_ptr + hv * stride_alog).to(tl.float32))
        dt_val = tl.load(dt_bias_ptr + hv * stride_dt).to(tl.float32) if has_dt_bias else 0.0
    else:
        neg_exp_alog = 0.0
        dt_val = 0.0

    if fuse_norm and has_norm_weight:
        nw_val = (
            tl.load(nw_ptr + hv * stride_nwh + offs_v * stride_nw, mask=v_mask, other=0.0).to(
                tl.float32
            )
            + norm_weight_offset
        )
    else:
        nw_val = tl.zeros([block_v], dtype=tl.float32)

    if has_conv:
        ring_pos = (
            tl.load(cpos_ptr + b * stride_cp).to(tl.int64)
            if has_conv_state
            else tl.full((), 0, dtype=tl.int64)
        )
        cs_base = cs_ptr + c_slot * stride_csb if has_conv_state else q_ptr
        is_qk_owner = (hv % gqa_ratio == 0) & (pid_v == 0)
        qk_dim = h_k * d_k
        q_ch_base = (hk * d_k).to(tl.int32)
        k_ch_base = qk_dim + (hk * d_k).to(tl.int32)
        v_ch_base = 2 * qk_dim + (hv * d_v).to(tl.int32)
    else:
        ring_pos = tl.full((), 0, dtype=tl.int64)
        cs_base = q_ptr
        is_qk_owner = False
        q_ch_base = 0
        k_ch_base = 0
        v_ch_base = 0

    if has_conv:
        qw0, qw1, qw2, qwl, qb, qh0, qh1, qh2 = _load_conv_shift(
            cw_ptr,
            cb_ptr,
            cs_base,
            q_ch_base,
            offs_k,
            k_mask,
            c_valid,
            ring_pos,
            ring_size,
            stride_wc,
            stride_wk,
            stride_cb,
            stride_cst,
            has_bias=has_conv_bias,
            has_conv_state=has_conv_state,
            pow2_ring=pow2_ring,
            kernel_size=kernel_size,
        )
        kw0, kw1, kw2, kwl, kb, kh0, kh1, kh2 = _load_conv_shift(
            cw_ptr,
            cb_ptr,
            cs_base,
            k_ch_base,
            offs_k,
            k_mask,
            c_valid,
            ring_pos,
            ring_size,
            stride_wc,
            stride_wk,
            stride_cb,
            stride_cst,
            has_bias=has_conv_bias,
            has_conv_state=has_conv_state,
            pow2_ring=pow2_ring,
            kernel_size=kernel_size,
        )
        vw0, vw1, vw2, vwl, vb, vh0, vh1, vh2 = _load_conv_shift(
            cw_ptr,
            cb_ptr,
            cs_base,
            v_ch_base,
            offs_v,
            v_mask,
            c_valid,
            ring_pos,
            ring_size,
            stride_wc,
            stride_wk,
            stride_cb,
            stride_cst,
            has_bias=has_conv_bias,
            has_conv_state=has_conv_state,
            pow2_ring=pow2_ring,
            kernel_size=kernel_size,
        )
    else:
        z_k = tl.zeros([block_k], dtype=tl.float32)
        z_v = tl.zeros([block_v], dtype=tl.float32)
        qw0, qw1, qw2, qwl, qb, qh0, qh1, qh2 = z_k, z_k, z_k, z_k, z_k, z_k, z_k, z_k
        kw0, kw1, kw2, kwl, kb, kh0, kh1, kh2 = z_k, z_k, z_k, z_k, z_k, z_k, z_k, z_k
        vw0, vw1, vw2, vwl, vb, vh0, vh1, vh2 = z_v, z_v, z_v, z_v, z_v, z_v, z_v, z_v

    if has_state:
        state_base = state_ptr + s_slot * stride_sb + hv * stride_sh
        s_tile = tl.load(
            state_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
            mask=sv_mask & s_valid,
            other=0.0,
        ).to(tl.float32)
    else:
        s_tile = tl.zeros([block_k, block_v], dtype=tl.float32)

    if has_pending and (not has_conv):
        raw_p = tl.load(plen_ptr + b * stride_pl).to(tl.int64)
        p_len = tl.minimum(tl.maximum(raw_p, 0), pend_cap)
        for p in range(p_len):
            pk_val = tl.load(
                pk_ptr + b * stride_pkb + p * stride_pkt + hk * stride_pkh + offs_k * stride_pkd,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            pv_val = tl.load(
                pv_ptr + b * stride_pvb + p * stride_pvt + hv * stride_pvh + offs_v * stride_pvd,
                mask=v_mask,
                other=0.0,
            ).to(tl.float32)
            pb_val = tl.load(pb_ptr + b * stride_pbb + p * stride_pbt + hv * stride_pbh).to(
                tl.float32
            )
            pg_val = (
                tl.load(pg_ptr + b * stride_pgb + p * stride_pgt + hv * stride_pgh).to(tl.float32)
                if has_g
                else 0.0
            )
            if fuse_softplus:
                pg_val, pb_val = _softplus_decay_f32(
                    pg_val, pb_val, neg_exp_alog, dt_val, has_dt_bias=has_dt_bias
                )
            if use_qk_l2norm:
                pk_val = _l2_normalize_1d(pk_val, l2norm_eps)
            s_tile = _gdn_recurrent_step(s_tile, pk_val, pv_val, pg_val, pb_val, has_g=has_g)

        # Keep constexpr has_state guard separate from runtime s_valid predicate.
        if has_state and (not commit_x):  # noqa: SIM102
            if s_valid & (p_len > 0):
                state_base = state_ptr + s_slot * stride_sb + hv * stride_sh
                tl.store(
                    (state_base + offs_v[None, :] * stride_sv) + offs_k[:, None] * stride_sk,
                    s_tile.to(state_ptr.dtype.element_ty),
                    mask=sv_mask,
                )
    else:
        p_len = tl.full((), 0, dtype=tl.int64)

    q_head_ptr = q_ptr + b * stride_qb + hk * stride_qh
    k_head_ptr = k_ptr + b * stride_kb + hk * stride_kh
    v_head_ptr = v_ptr + b * stride_vb + hv * stride_vh
    g_head_ptr = g_ptr + b * stride_gb + hv * stride_gh if has_g else beta_ptr
    b_head_ptr = beta_ptr + b * stride_bb + hv * stride_bh
    z_head_ptr = z_ptr + b * stride_zb + hv * stride_zh if (fuse_norm and has_norm_gate) else o_ptr
    o_head_ptr = o_ptr + b * stride_ob + hv * stride_oh

    for t in range(seq_len):
        # Load/evaluate decay gates early so scalar LDG + softplus overlaps conv & L2-norm.
        qx = tl.load(q_head_ptr + t * stride_qt + offs_k * stride_qd, mask=k_mask, other=0.0)
        kx = tl.load(k_head_ptr + t * stride_kt + offs_k * stride_kd, mask=k_mask, other=0.0)
        vx = tl.load(v_head_ptr + t * stride_vt + offs_v * stride_vd, mask=v_mask, other=0.0)
        b_val = tl.load(b_head_ptr + t * stride_bt).to(tl.float32)
        g_val = tl.load(g_head_ptr + t * stride_gt).to(tl.float32) if has_g else 0.0
        if fuse_softplus:
            g_val, b_val = _softplus_decay_f32(
                g_val, b_val, neg_exp_alog, dt_val, has_dt_bias=has_dt_bias
            )
        if has_conv:
            k_val, kh0, kh1, kh2 = _eval_conv_shift(
                kx,
                kh0,
                kh1,
                kh2,
                kw0,
                kw1,
                kw2,
                kwl,
                kb,
                has_bias=has_conv_bias,
                apply_silu=apply_silu,
                kernel_size=kernel_size,
            )
            v_val, vh0, vh1, vh2 = _eval_conv_shift(
                vx,
                vh0,
                vh1,
                vh2,
                vw0,
                vw1,
                vw2,
                vwl,
                vb,
                has_bias=has_conv_bias,
                apply_silu=apply_silu,
                kernel_size=kernel_size,
            )
            q_val, qh0, qh1, qh2 = _eval_conv_shift(
                qx,
                qh0,
                qh1,
                qh2,
                qw0,
                qw1,
                qw2,
                qwl,
                qb,
                has_bias=has_conv_bias,
                apply_silu=apply_silu,
                kernel_size=kernel_size,
            )
        else:
            q_val = qx.to(tl.float32)
            k_val = kx.to(tl.float32)
            v_val = vx.to(tl.float32)

        if use_qk_l2norm:
            q_val, k_val = _l2_normalize_pair(q_val, k_val, l2norm_eps, keep_1d_layout=has_conv)
        q_val = q_val * scale
        s_tile = _gdn_recurrent_step(s_tile, k_val, v_val, g_val, b_val, has_g=has_g)
        o_val = tl.sum(s_tile * q_val[:, None], axis=0)
        if fuse_norm:
            z_val = (
                tl.load(z_head_ptr + t * stride_zt + offs_v * stride_zd, mask=v_mask, other=0.0).to(
                    tl.float32
                )
                if has_norm_gate
                else tl.zeros([block_v], dtype=tl.float32)
            )
            o_val = _apply_rms_norm_gate(
                o_val,
                d_v,
                v_mask,
                norm_eps,
                nw_val,
                z_val,
                has_norm_weight=has_norm_weight,
                has_norm_gate=has_norm_gate,
                norm_gate_silu=norm_gate_silu,
                reduce_axis=0,
            )
        tl.store(
            o_head_ptr + t * stride_ot + offs_v,
            o_val.to(o_head_ptr.dtype.element_ty),
            mask=v_mask,
        )

    if has_conv and has_conv_state and commit_x and kernel_size >= 2:  # noqa: SIM102
        # Inline fused commit only runs when ring_size >= state_len + seq_len, so writing every
        # raw token to (ring_pos + t) % ring_size in the epilogue is cross-CTA race-free,
        # preserves every speculative prefix 0..seq_len for conv_state_pos += n_acc, and keeps
        # ring-store address registers out of the main recurrence loop.
        if c_valid:
            for t in range(seq_len):
                dst_row = (
                    cs_base + _ring_wrap(ring_pos + t, ring_size, pow2_ring=pow2_ring) * stride_cst
                )
                if is_qk_owner:
                    qx_w = tl.load(
                        q_head_ptr + t * stride_qt + offs_k * stride_qd, mask=k_mask, other=0.0
                    )
                    kx_w = tl.load(
                        k_head_ptr + t * stride_kt + offs_k * stride_kd, mask=k_mask, other=0.0
                    )
                    tl.store(dst_row + q_ch_base + offs_k, qx_w, mask=k_mask)
                    tl.store(dst_row + k_ch_base + offs_k, kx_w, mask=k_mask)
                vx_w = tl.load(
                    v_head_ptr + t * stride_vt + offs_v * stride_vd, mask=v_mask, other=0.0
                )
                tl.store(dst_row + v_ch_base + offs_v, vx_w, mask=v_mask)

    if has_state and commit_x:
        did_step = (seq_len > 0) | (p_len > 0) if (has_pending and not has_conv) else (seq_len > 0)
        if did_step:
            state_base = state_ptr + s_slot * stride_sb + hv * stride_sh
            tl.store(
                state_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                s_tile.to(state_ptr.dtype.element_ty),
                mask=sv_mask & s_valid,
            )


@triton.jit
def softplus_decay_gates_kernel(
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    g_ptr,
    beta_ptr,
    num_heads,
    n1,
    n2,
    sa0,
    sa1,
    sa2,
    sa_last,
    sb0,
    sb1,
    sb2,
    sb_last,
    sa_log,
    sdt_bias,
    sout_row,
    is_2d_strided: tl.constexpr,
    has_dt_bias: tl.constexpr,
    block_h: tl.constexpr,
):
    """Compute fused FP32 ``g = -exp(a_log) * softplus(a + dt_bias)`` and ``beta = sigmoid(b)``."""
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if is_2d_strided:
        a_row_off = row * sa2
        b_row_off = row * sb2
    else:
        r2 = row % n2
        rem = row // n2
        r1 = rem % n1
        r0 = rem // n1
        a_row_off = r0 * sa0 + r1 * sa1 + r2 * sa2
        b_row_off = r0 * sb0 + r1 * sb1 + r2 * sb2
    out_row_off = row * sout_row

    offs_h = pid_h * block_h + tl.arange(0, block_h).to(tl.int64)
    h_mask = offs_h < num_heads
    a_val = tl.load(a_ptr + a_row_off + offs_h * sa_last, mask=h_mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + b_row_off + offs_h * sb_last, mask=h_mask, other=0.0).to(tl.float32)
    neg_exp_alog = -tl.exp(
        tl.load(a_log_ptr + offs_h * sa_log, mask=h_mask, other=0.0).to(tl.float32)
    )
    dt_val = (
        tl.load(dt_bias_ptr + offs_h * sdt_bias, mask=h_mask, other=0.0).to(tl.float32)
        if has_dt_bias
        else 0.0
    )
    g_val, beta_val = _softplus_decay_f32(
        a_val, b_val, neg_exp_alog, dt_val, has_dt_bias=has_dt_bias
    )

    tl.store(g_ptr + out_row_off + offs_h, g_val, mask=h_mask)
    tl.store(beta_ptr + out_row_off + offs_h, beta_val, mask=h_mask)
