"""Pure Triton JIT kernels for fused recurrent Gated DeltaNet and softplus decay gates."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._rms_norm.kernels import eval_norm_gate
from piper_kernels._triton.primitives import arrive_last_cta

from .conv1d import _ring_wrap


@triton.jit
def _gdn_rank1_step(s_tile, k_val, v_val, beta_val):
    """Advance ``s_tile [block_k, block_v]`` by one rank-1 DeltaNet update."""
    kv_mem = tl.sum(s_tile * k_val[:, None], axis=0)
    delta = (v_val - kv_mem) * beta_val
    return s_tile + k_val[:, None] * delta[None, :]


@triton.jit
def _keep_1d_layout(vec):
    """Anchor ``vec`` in a compact 1-D layout without cross-lane shuffles (bit-exact in RN)."""
    neg_zero = tl.full(vec.shape, -0.0, dtype=vec.dtype)
    return tl.sum(tl.join(vec, neg_zero), axis=1)


@triton.jit
def _l2_normalize_1d(vec, eps, keep_1d_layout: tl.constexpr = False):
    if keep_1d_layout:
        # Normalize inside a joined [block_k, 2] tensor so Triton keeps upstream conv loads in
        # compact 1-D layout instead of cloning them into the wide 2-D state slice layout.
        v2 = tl.join(vec, tl.zeros_like(vec))
        v2_sq = tl.sum(v2 * v2, axis=0)
        out, _ = tl.split(v2 * tl.rsqrt(v2_sq + eps)[None, :])
        return out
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
def _eval_decay_f32(
    g_val,
    neg_exp_alog,
    dt_val,
    decay_lower_bound,
    *,
    fuse_softplus: tl.constexpr,
    has_dt_bias: tl.constexpr,
    has_decay_lower_bound: tl.constexpr,
):
    """Evaluate FP32 log-decay with optional softplus transform and lower-bound clamp."""
    if fuse_softplus:
        a_val = g_val + dt_val if has_dt_bias else g_val
        safe_a = tl.where(a_val > 20.0, 0.0, a_val)
        exp_a = tl.exp(safe_a)
        # Higham cancellation-free log1p(exp_a): exact across the entire FP32 negative tail.
        one_plus = 1.0 + exp_a
        log1p_exp = tl.where(one_plus == 1.0, exp_a, exp_a * (tl.log(one_plus) / (one_plus - 1.0)))
        softplus_a = tl.where(a_val > 20.0, a_val, log1p_exp)
        g_val = neg_exp_alog * softplus_a
    if has_decay_lower_bound:
        g_val = tl.maximum(g_val, decay_lower_bound)
    return g_val


@triton.jit
def _eval_beta_f32(
    beta_val,
    *,
    fuse_softplus: tl.constexpr,
    allow_neg_eigval: tl.constexpr,
):
    """Evaluate FP32 update gate with optional sigmoid and 2x negative-eigenvalue scaling."""
    if fuse_softplus:
        beta_val = tl.sigmoid(beta_val)
    if allow_neg_eigval:
        beta_val = beta_val * 2.0
    return beta_val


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
    norm_before_gate: tl.constexpr = True,
):
    """Apply FP32 per-head RMSNorm and optional SiLU/sigmoid gate along ``reduce_axis``."""
    if has_norm_gate and not norm_before_gate:
        out_val = out_val * eval_norm_gate(z_val, not norm_gate_silu)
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
    if has_norm_gate and norm_before_gate:
        out_val = out_val * eval_norm_gate(z_val, not norm_gate_silu)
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


@triton.jit
def _eval_conv_rows(
    x_raw,
    t,
    x_step_ptr,
    cw_ptr,
    cb_ptr,
    cs_base,
    ch_base,
    offs_d,
    c_mask,
    c_valid,
    ring_pos,
    ring_size,
    stride_xt,
    stride_xd,
    stride_wc,
    stride_wk,
    stride_cb,
    stride_cst,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    has_conv_state: tl.constexpr,
    pow2_ring: tl.constexpr,
    kernel_size: tl.constexpr,
):
    """Evaluate causal depthwise conv1d directly from ``x`` and ring ``conv_state``."""
    offs_c = ch_base + offs_d
    # Compute cw_ptr + offs_c * stride_wc first so Triton does not CSE (cw_ptr + k*stride_wk)
    # against _load_conv_shift and keep 4 extra 64-bit base pointers live across the outer loop.
    w_base = cw_ptr + offs_c * stride_wc
    w_last = tl.load(w_base + (kernel_size - 1) * stride_wk, mask=c_mask, other=0.0).to(tl.float32)
    acc = x_raw.to(tl.float32) * w_last
    zero_h = tl.zeros_like(x_raw)
    for lag in tl.static_range(1, kernel_size):
        if t >= lag:
            h_tap = tl.load(
                x_step_ptr + (t - lag) * stride_xt + offs_d * stride_xd, mask=c_mask, other=0.0
            )
        elif has_conv_state:
            r_idx = _ring_wrap(ring_pos + t - lag, ring_size, pow2_ring=pow2_ring)
            h_tap = tl.load(
                cs_base + r_idx.to(tl.int64) * stride_cst + offs_c,
                mask=c_mask & c_valid,
                other=0.0,
            )
        else:
            h_tap = zero_h
        w_tap = tl.load(w_base + (kernel_size - 1 - lag) * stride_wk, mask=c_mask, other=0.0).to(
            tl.float32
        )
        acc += h_tap.to(tl.float32) * w_tap
    if has_bias:
        acc += tl.load(cb_ptr + offs_c * stride_cb, mask=c_mask, other=0.0).to(tl.float32)
    if apply_silu:
        acc = acc * tl.sigmoid(acc)
    # Match standalone causal_conv1d -> gated_delta_net rounding identically.
    return acc.to(x_raw.dtype).to(tl.float32)


@triton.jit
def _store_pending_step(
    pk_step_ptr,
    pv_step_ptr,
    pb_step_ptr,
    k_val,
    v_val,
    raw_b,
    offs_k,
    offs_v,
    k_mask,
    v_mask,
    stride_pkd,
    stride_pvd,
    write_pk,
    write_ab,
):
    """Store one token micro-step into ``pending_key`` / ``pending_value`` / ``pending_beta``."""
    if write_pk:
        tl.store(
            pk_step_ptr + offs_k * stride_pkd, k_val.to(pk_step_ptr.dtype.element_ty), mask=k_mask
        )
    tl.store(pv_step_ptr + offs_v * stride_pvd, v_val.to(pv_step_ptr.dtype.element_ty), mask=v_mask)
    if write_ab:
        tl.store(pb_step_ptr, raw_b.to(pb_step_ptr.dtype.element_ty))


@triton.jit
def _replay_rank1_step(
    s_tile,
    pk_p,
    pv_p,
    pb_p,
    offs_k,
    offs_v,
    k_mask,
    v_mask,
    stride_pkd,
    stride_pvd,
    l2norm_eps,
    *,
    fuse_softplus: tl.constexpr,
    allow_neg_eigval: tl.constexpr,
    use_qk_l2norm: tl.constexpr,
    keep_1d_layout: tl.constexpr,
):
    pk_val = tl.load(pk_p + offs_k * stride_pkd, mask=k_mask, other=0.0).to(tl.float32)
    pv_val = tl.load(pv_p + offs_v * stride_pvd, mask=v_mask, other=0.0).to(tl.float32)
    pb_val = _eval_beta_f32(
        tl.load(pb_p).to(tl.float32),
        fuse_softplus=fuse_softplus,
        allow_neg_eigval=allow_neg_eigval,
    )
    if use_qk_l2norm:
        pk_val = _l2_normalize_1d(pk_val, l2norm_eps, keep_1d_layout=keep_1d_layout)
    return _gdn_rank1_step(s_tile, pk_val, pv_val, pb_val)


@triton.jit
def _replay_pending_prefix(
    s_tile,
    pk_head_ptr,
    pv_head_ptr,
    pg_head_ptr,
    pb_head_ptr,
    plen_ptr,
    state_ptr,
    b,
    hv,
    s_slot,
    s_valid,
    offs_k,
    offs_v,
    k_mask,
    v_mask,
    sv_mask,
    pend_cap,
    n_h,
    neg_exp_alog,
    dt_val,
    decay_lower_bound,
    l2norm_eps,
    stride_pkt,
    stride_pkp,
    stride_pkd,
    stride_pvt,
    stride_pvp,
    stride_pvd,
    stride_pgt,
    stride_pbt,
    stride_pbp,
    stride_pl,
    stride_sb,
    stride_sh,
    stride_sk,
    stride_sv,
    has_g: tl.constexpr,
    fuse_softplus: tl.constexpr,
    has_dt_bias: tl.constexpr,
    has_decay_lower_bound: tl.constexpr,
    allow_neg_eigval: tl.constexpr,
    use_qk_l2norm: tl.constexpr,
    has_state: tl.constexpr,
    commit_x: tl.constexpr,
    keep_1d_layout: tl.constexpr,
):
    """Replay ``pending_*[:p_len]`` into ``s_tile`` and commit to ``state`` if not ``commit_x``."""
    raw_p = tl.load(plen_ptr + b * stride_pl).to(tl.int64)
    p_len = tl.minimum(tl.maximum(raw_p, 0), pend_cap)
    for p in range(p_len):
        if has_g:
            pg_val = tl.load(pg_head_ptr + p * stride_pgt).to(tl.float32)
            pg_val = _eval_decay_f32(
                pg_val,
                neg_exp_alog,
                dt_val,
                decay_lower_bound,
                fuse_softplus=fuse_softplus,
                has_dt_bias=has_dt_bias,
                has_decay_lower_bound=has_decay_lower_bound,
            )
            s_tile = s_tile * tl.exp(pg_val)
        pk_p = pk_head_ptr + p * stride_pkt
        pv_p = pv_head_ptr + p * stride_pvt
        pb_p = pb_head_ptr + p * stride_pbt
        for _step in range(n_h):
            s_tile = _replay_rank1_step(
                s_tile,
                pk_p,
                pv_p,
                pb_p,
                offs_k,
                offs_v,
                k_mask,
                v_mask,
                stride_pkd,
                stride_pvd,
                l2norm_eps,
                fuse_softplus=fuse_softplus,
                allow_neg_eigval=allow_neg_eigval,
                use_qk_l2norm=use_qk_l2norm,
                keep_1d_layout=keep_1d_layout,
            )
            pk_p += stride_pkp
            pv_p += stride_pvp
            pb_p += stride_pbp

    # Keep constexpr has_state guard separate from runtime s_valid predicate.
    if has_state and (not commit_x):  # noqa: SIM102
        if s_valid & (p_len > 0):
            state_base = state_ptr + s_slot * stride_sb + hv * stride_sh
            tl.store(
                (state_base + offs_v[None, :] * stride_sv) + offs_k[:, None] * stride_sk,
                s_tile.to(state_ptr.dtype.element_ty),
                mask=sv_mask,
            )
    return s_tile, p_len


@triton.jit
def _claim_pending_writeback(
    bar_ptr,
    b,
    bh,
    hk,
    h_k,
    gqa_ratio,
    ab_bar_off,
    pk_multi_cta: tl.constexpr,
    ab_multi_cta: tl.constexpr,
    grid_v: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Wait-free last-CTA-wins claim for shared ``pending_key`` and ``pending_g/beta`` writes."""
    if pk_multi_cta:
        write_pk = arrive_last_cta(
            bar_ptr + b * h_k + hk,
            gqa_ratio * grid_v,
            accelerator_backend,
            reset_on_last=True,
        )
    else:
        # Single-CTA path (gqa_ratio == 1 and grid_v == 1): order peer warps' pending_* reads in
        # _replay_pending_prefix before warp 0 overwrites pending_*[:, 0..seq_len-1].
        tl.debug_barrier()
        write_pk = True
    if ab_multi_cta:
        write_ab = arrive_last_cta(
            bar_ptr + ab_bar_off + bh,
            grid_v,
            accelerator_backend,
            reset_on_last=True,
        )
    elif grid_v > 1:
        # gqa_ratio == 1 and grid_v > 1: pk_bar already synced the exact same grid_v CTAs.
        write_ab = write_pk
    else:
        write_ab = True
    return write_pk, write_ab


@triton.jit
def _split_v_epilogue_rms_norm(
    bar_ptr,
    ot_head_ptr,
    nw_ptr,
    z_ptr,
    o_ptr,
    b,
    bh,
    hv,
    seq_len,
    d_v,
    norm_bar_off,
    norm_eps,
    norm_weight_offset,
    stride_ott,
    stride_nwh,
    stride_nw,
    stride_zb,
    stride_zt,
    stride_zh,
    stride_zd,
    stride_ob,
    stride_ot,
    stride_oh,
    has_norm_weight: tl.constexpr,
    has_norm_gate: tl.constexpr,
    norm_gate_silu: tl.constexpr,
    norm_before_gate: tl.constexpr,
    full_v: tl.constexpr,
    grid_v: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Wait-free last-CTA-wins full-head RMSNorm + gate over split-V ``o_tmp`` tiles."""
    if arrive_last_cta(
        bar_ptr + norm_bar_off + bh,
        grid_v,
        accelerator_backend,
        reset_on_last=True,
    ):
        z_head_ptr = z_ptr + b * stride_zb + hv * stride_zh if has_norm_gate else o_ptr
        o_head_ptr = o_ptr + b * stride_ob + hv * stride_oh
        offs_full = tl.arange(0, full_v)
        f_mask = offs_full < d_v
        if has_norm_weight:
            nw_full = (
                tl.load(
                    nw_ptr + hv * stride_nwh + offs_full * stride_nw,
                    mask=f_mask,
                    other=0.0,
                ).to(tl.float32)
                + norm_weight_offset
            )
        else:
            nw_full = tl.zeros([full_v], dtype=tl.float32)
        for t in range(seq_len):
            of = tl.load(
                ot_head_ptr + t * stride_ott + offs_full,
                mask=f_mask,
                other=0.0,
                cache_modifier=".cg",
            ).to(tl.float32)
            zf = (
                tl.load(
                    z_head_ptr + t * stride_zt + offs_full * stride_zd,
                    mask=f_mask,
                    other=0.0,
                ).to(tl.float32)
                if has_norm_gate
                else tl.zeros([full_v], dtype=tl.float32)
            )
            of = _apply_rms_norm_gate(
                of,
                d_v,
                f_mask,
                norm_eps,
                nw_full,
                zf,
                has_norm_weight=has_norm_weight,
                has_norm_gate=has_norm_gate,
                norm_gate_silu=norm_gate_silu,
                reduce_axis=0,
                norm_before_gate=norm_before_gate,
            )
            tl.store(
                o_head_ptr + t * stride_ot + offs_full,
                of.to(o_head_ptr.dtype.element_ty),
                mask=f_mask,
            )


@triton.jit
def gdn_recurrent_kernel(  # noqa: C901 - unified recurrent GDN + conv1d + pending + split-V norm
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
    bar_ptr,
    o_tmp_ptr,
    o_ptr,
    seq_len,
    h_k,
    h_v,
    d_k,
    d_v,
    n_h,
    gqa_ratio,
    num_slots,
    num_conv_slots,
    ring_size,
    pend_cap,
    ab_bar_off,
    norm_bar_off,
    scale,
    decay_lower_bound,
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
    stride_kp,
    stride_kd,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_vp,
    stride_vd,
    stride_gb,
    stride_gt,
    stride_gh,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_bp,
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
    stride_pkp,
    stride_pkd,
    stride_pvb,
    stride_pvt,
    stride_pvh,
    stride_pvp,
    stride_pvd,
    stride_pgb,
    stride_pgt,
    stride_pgh,
    stride_pbb,
    stride_pbt,
    stride_pbh,
    stride_pbp,
    stride_pl,
    stride_otb,
    stride_ott,
    stride_oth,
    stride_ob,
    stride_ot,
    stride_oh,
    has_g: tl.constexpr,
    fuse_softplus: tl.constexpr,
    has_dt_bias: tl.constexpr,
    has_decay_lower_bound: tl.constexpr,
    allow_neg_eigval: tl.constexpr,
    use_qk_l2norm: tl.constexpr,
    fuse_norm: tl.constexpr,
    fuse_norm_split_v: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_gate: tl.constexpr,
    norm_gate_silu: tl.constexpr,
    norm_before_gate: tl.constexpr,
    has_state: tl.constexpr,
    has_state_indices: tl.constexpr,
    has_pending: tl.constexpr,
    update_pending: tl.constexpr,
    pk_multi_cta: tl.constexpr,
    ab_multi_cta: tl.constexpr,
    has_conv: tl.constexpr,
    has_conv_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    has_conv_state: tl.constexpr,
    pow2_ring: tl.constexpr,
    kernel_size: tl.constexpr,
    commit_x: tl.constexpr,
    commit_conv: tl.constexpr,
    accelerator_backend: tl.constexpr,
    block_k: tl.constexpr,
    block_v: tl.constexpr,
    full_v: tl.constexpr,
    grid_v: tl.constexpr,
):
    """Unified recurrent decode, speculative verify, pending replay/writeback, conv1d, & norm."""
    bh_i32 = tl.program_id(0)
    pid_v = tl.program_id(1)
    b = (bh_i32 // h_v).to(tl.int64)
    hv_i32 = bh_i32 % h_v
    hv = hv_i32.to(tl.int64)
    hk = (hv_i32 // gqa_ratio).to(tl.int64)
    bh = bh_i32.to(tl.int64)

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

    if has_state:
        state_base = state_ptr + s_slot * stride_sb + hv * stride_sh
        s_tile = tl.load(
            state_base + (offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv),
            mask=sv_mask & s_valid,
            other=0.0,
        ).to(tl.float32)
    else:
        s_tile = tl.zeros([block_k, block_v], dtype=tl.float32)

    keep_1d_k: tl.constexpr = has_conv or (block_v >= 128)
    if has_pending:
        pk_head_ptr = pk_ptr + b * stride_pkb + hk * stride_pkh
        pv_head_ptr = pv_ptr + b * stride_pvb + hv * stride_pvh
        pg_head_ptr = pg_ptr + b * stride_pgb + hv * stride_pgh if has_g else beta_ptr
        pb_head_ptr = pb_ptr + b * stride_pbb + hv * stride_pbh
        s_tile, p_len = _replay_pending_prefix(
            s_tile,
            pk_head_ptr,
            pv_head_ptr,
            pg_head_ptr,
            pb_head_ptr,
            plen_ptr,
            state_ptr,
            b,
            hv,
            s_slot,
            s_valid,
            offs_k,
            offs_v,
            k_mask,
            v_mask,
            sv_mask,
            pend_cap,
            n_h,
            neg_exp_alog,
            dt_val,
            decay_lower_bound,
            l2norm_eps,
            stride_pkt,
            stride_pkp,
            stride_pkd,
            stride_pvt,
            stride_pvp,
            stride_pvd,
            stride_pgt,
            stride_pbt,
            stride_pbp,
            stride_pl,
            stride_sb,
            stride_sh,
            stride_sk,
            stride_sv,
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            has_decay_lower_bound=has_decay_lower_bound,
            allow_neg_eigval=allow_neg_eigval,
            use_qk_l2norm=use_qk_l2norm,
            has_state=has_state,
            commit_x=commit_x,
            keep_1d_layout=keep_1d_k,
        )
        if update_pending:
            write_pk, write_ab = _claim_pending_writeback(
                bar_ptr,
                b,
                bh,
                hk,
                h_k,
                gqa_ratio,
                ab_bar_off,
                pk_multi_cta=pk_multi_cta,
                ab_multi_cta=ab_multi_cta,
                grid_v=grid_v,
                accelerator_backend=accelerator_backend,
            )
        else:
            write_pk = False
            write_ab = False
    else:
        pk_head_ptr = q_ptr
        pv_head_ptr = v_ptr
        pg_head_ptr = beta_ptr
        pb_head_ptr = beta_ptr
        p_len = tl.full((), 0, dtype=tl.int64)
        write_pk = False
        write_ab = False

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
            _ring_wrap(
                tl.load(cpos_ptr + b * stride_cp).to(tl.int64), ring_size, pow2_ring=pow2_ring
            ).to(tl.int32)
            if has_conv_state
            else tl.full((), 0, dtype=tl.int32)
        )
        cs_base = cs_ptr + c_slot * stride_csb if has_conv_state else q_ptr
        is_qk_owner = (hv_i32 % gqa_ratio == 0) & (pid_v == 0)
        qk_dim = h_k * d_k
        q_ch_base = (hk * d_k).to(tl.int32)
        k_ch_base = qk_dim + (hk * n_h * d_k).to(tl.int32)
        v_ch_base = (1 + n_h) * qk_dim + (hv * n_h * d_v).to(tl.int32)
        ring_pos_i64 = ring_pos.to(tl.int64)
        qw0, qw1, qw2, qwl, qb, qh0, qh1, qh2 = _load_conv_shift(
            cw_ptr,
            cb_ptr,
            cs_base,
            q_ch_base,
            offs_k,
            k_mask,
            c_valid,
            ring_pos_i64,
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
            ring_pos_i64,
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
            ring_pos_i64,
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
        ring_pos = tl.full((), 0, dtype=tl.int32)
        cs_base = q_ptr
        is_qk_owner = False
        q_ch_base = 0
        k_ch_base = 0
        v_ch_base = 0
        z_k = tl.zeros([block_k], dtype=tl.float32)
        z_v = tl.zeros([block_v], dtype=tl.float32)
        qw0, qw1, qw2, qwl, qb, qh0, qh1, qh2 = z_k, z_k, z_k, z_k, z_k, z_k, z_k, z_k
        kw0, kw1, kw2, kwl, kb, kh0, kh1, kh2 = z_k, z_k, z_k, z_k, z_k, z_k, z_k, z_k
        vw0, vw1, vw2, vwl, vb, vh0, vh1, vh2 = z_v, z_v, z_v, z_v, z_v, z_v, z_v, z_v

    q_head_ptr = q_ptr + b * stride_qb + hk * stride_qh
    k_head_ptr = k_ptr + b * stride_kb + hk * stride_kh
    v_head_ptr = v_ptr + b * stride_vb + hv * stride_vh
    g_head_ptr = g_ptr + b * stride_gb + hv * stride_gh if has_g else beta_ptr
    b_head_ptr = beta_ptr + b * stride_bb + hv * stride_bh
    z_head_ptr = z_ptr + b * stride_zb + hv * stride_zh if (fuse_norm and has_norm_gate) else o_ptr
    o_head_ptr = o_ptr + b * stride_ob + hv * stride_oh if not fuse_norm_split_v else o_ptr
    ot_head_ptr = o_tmp_ptr + b * stride_otb + hv * stride_oth if fuse_norm_split_v else o_ptr

    for t in range(seq_len):
        if has_conv:
            # Peel step 0 so Q, K_0, and V_0 always get register-shifted conv and fused
            # Q+K_0 L2-norm; for n_h == 1 Triton specializes n_h=1 and range(1, n_h) is empty.
            qx = tl.load(q_head_ptr + t * stride_qt + offs_k * stride_qd, mask=k_mask, other=0.0)
            kx = tl.load(k_head_ptr + t * stride_kt + offs_k * stride_kd, mask=k_mask, other=0.0)
            vx = tl.load(v_head_ptr + t * stride_vt + offs_v * stride_vd, mask=v_mask, other=0.0)
            raw_b0 = tl.load(b_head_ptr + t * stride_bt)
            raw_g = tl.load(g_head_ptr + t * stride_gt) if has_g else raw_b0
            b0 = _eval_beta_f32(
                raw_b0.to(tl.float32),
                fuse_softplus=fuse_softplus,
                allow_neg_eigval=allow_neg_eigval,
            )
            g_val = (
                _eval_decay_f32(
                    raw_g.to(tl.float32),
                    neg_exp_alog,
                    dt_val,
                    decay_lower_bound,
                    fuse_softplus=fuse_softplus,
                    has_dt_bias=has_dt_bias,
                    has_decay_lower_bound=has_decay_lower_bound,
                )
                if has_g
                else 0.0
            )
            if has_conv_state and commit_conv and kernel_size >= 2:  # noqa: SIM102
                # Inline fused commit only runs when ring_size >= state_len + seq_len, so writing
                # raw tokens into (ring_pos + t) % ring_size while already in registers is
                # cross-CTA race-free and avoids reloading Q/K/V in a separate epilogue loop.
                if c_valid:
                    r_dst0 = _ring_wrap(ring_pos + t, ring_size, pow2_ring=pow2_ring)
                    dst_row0 = cs_base + r_dst0.to(tl.int64) * stride_cst
                    if is_qk_owner:
                        tl.store(dst_row0 + q_ch_base + offs_k, qx, mask=k_mask)
                        tl.store(dst_row0 + k_ch_base + offs_k, kx, mask=k_mask)
                    tl.store(dst_row0 + v_ch_base + offs_v, vx, mask=v_mask)
            k0, kh0, kh1, kh2 = _eval_conv_shift(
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
            v0, vh0, vh1, vh2 = _eval_conv_shift(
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
            if use_qk_l2norm:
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
                q_val = tl.zeros([block_k], dtype=tl.float32)
            if update_pending:
                _store_pending_step(
                    pk_head_ptr + t * stride_pkt,
                    pv_head_ptr + t * stride_pvt,
                    pb_head_ptr + t * stride_pbt,
                    k0,
                    v0,
                    raw_b0,
                    offs_k,
                    offs_v,
                    k_mask,
                    v_mask,
                    stride_pkd,
                    stride_pvd,
                    write_pk,
                    write_ab,
                )
                if write_ab and has_g:
                    tl.store(pg_head_ptr + t * stride_pgt, raw_g.to(pg_head_ptr.dtype.element_ty))
            if use_qk_l2norm:
                q_val, k0 = _l2_normalize_pair(q_val, k0, l2norm_eps, keep_1d_layout=True)
            else:
                k0 = _keep_1d_layout(k0)
            if has_g:
                s_tile = s_tile * tl.exp(g_val)
            s_tile = _gdn_rank1_step(s_tile, k0, v0, b0)

            if n_h > 1:
                for step in range(1, n_h):
                    k_step_ptr = k_head_ptr + step * stride_kp
                    v_step_ptr = v_head_ptr + step * stride_vp
                    kxs = tl.load(
                        k_step_ptr + t * stride_kt + offs_k * stride_kd, mask=k_mask, other=0.0
                    )
                    vxs = tl.load(
                        v_step_ptr + t * stride_vt + offs_v * stride_vd, mask=v_mask, other=0.0
                    )
                    k_ch_p = k_ch_base + (step * d_k).to(tl.int32)
                    v_ch_p = v_ch_base + (step * d_v).to(tl.int32)
                    if has_conv_state and commit_conv and kernel_size >= 2:  # noqa: SIM102
                        if c_valid:
                            r_dst = _ring_wrap(ring_pos + t, ring_size, pow2_ring=pow2_ring)
                            dst_row = cs_base + r_dst.to(tl.int64) * stride_cst
                            if is_qk_owner:
                                tl.store(dst_row + k_ch_p + offs_k, kxs, mask=k_mask)
                            tl.store(dst_row + v_ch_p + offs_v, vxs, mask=v_mask)
                    ks = _eval_conv_rows(
                        kxs,
                        t,
                        k_step_ptr,
                        cw_ptr,
                        cb_ptr,
                        cs_base,
                        k_ch_p,
                        offs_k,
                        k_mask,
                        c_valid,
                        ring_pos,
                        ring_size,
                        stride_kt,
                        stride_kd,
                        stride_wc,
                        stride_wk,
                        stride_cb,
                        stride_cst,
                        has_bias=has_conv_bias,
                        apply_silu=apply_silu,
                        has_conv_state=has_conv_state,
                        pow2_ring=pow2_ring,
                        kernel_size=kernel_size,
                    )
                    vs = _eval_conv_rows(
                        vxs,
                        t,
                        v_step_ptr,
                        cw_ptr,
                        cb_ptr,
                        cs_base,
                        v_ch_p,
                        offs_v,
                        v_mask,
                        c_valid,
                        ring_pos,
                        ring_size,
                        stride_vt,
                        stride_vd,
                        stride_wc,
                        stride_wk,
                        stride_cb,
                        stride_cst,
                        has_bias=has_conv_bias,
                        apply_silu=apply_silu,
                        has_conv_state=has_conv_state,
                        pow2_ring=pow2_ring,
                        kernel_size=kernel_size,
                    )
                    raw_bs = tl.load(b_head_ptr + t * stride_bt + step * stride_bp)
                    if update_pending:
                        _store_pending_step(
                            pk_head_ptr + t * stride_pkt + step * stride_pkp,
                            pv_head_ptr + t * stride_pvt + step * stride_pvp,
                            pb_head_ptr + t * stride_pbt + step * stride_pbp,
                            ks,
                            vs,
                            raw_bs,
                            offs_k,
                            offs_v,
                            k_mask,
                            v_mask,
                            stride_pkd,
                            stride_pvd,
                            write_pk,
                            write_ab,
                        )
                    if use_qk_l2norm:
                        ks = _l2_normalize_1d(ks, l2norm_eps, keep_1d_layout=True)
                    else:
                        ks = _keep_1d_layout(ks)
                    bs = _eval_beta_f32(
                        raw_bs.to(tl.float32),
                        fuse_softplus=fuse_softplus,
                        allow_neg_eigval=allow_neg_eigval,
                    )
                    s_tile = _gdn_rank1_step(s_tile, ks, vs, bs)
            if not use_qk_l2norm:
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
                q_val = _keep_1d_layout(q_val)
        else:
            if has_g:
                raw_g = tl.load(g_head_ptr + t * stride_gt)
                g_val = _eval_decay_f32(
                    raw_g.to(tl.float32),
                    neg_exp_alog,
                    dt_val,
                    decay_lower_bound,
                    fuse_softplus=fuse_softplus,
                    has_dt_bias=has_dt_bias,
                    has_decay_lower_bound=has_decay_lower_bound,
                )
                s_tile = s_tile * tl.exp(g_val)
                if update_pending and write_ab:
                    tl.store(pg_head_ptr + t * stride_pgt, raw_g.to(pg_head_ptr.dtype.element_ty))
            for step in range(n_h):
                k_step_ptr = k_head_ptr + step * stride_kp
                v_step_ptr = v_head_ptr + step * stride_vp
                ks = tl.load(
                    k_step_ptr + t * stride_kt + offs_k * stride_kd, mask=k_mask, other=0.0
                ).to(tl.float32)
                vs = tl.load(
                    v_step_ptr + t * stride_vt + offs_v * stride_vd, mask=v_mask, other=0.0
                ).to(tl.float32)
                raw_bs = tl.load(b_head_ptr + t * stride_bt + step * stride_bp)
                bs = _eval_beta_f32(
                    raw_bs.to(tl.float32),
                    fuse_softplus=fuse_softplus,
                    allow_neg_eigval=allow_neg_eigval,
                )
                if update_pending:
                    _store_pending_step(
                        pk_head_ptr + t * stride_pkt + step * stride_pkp,
                        pv_head_ptr + t * stride_pvt + step * stride_pvp,
                        pb_head_ptr + t * stride_pbt + step * stride_pbp,
                        ks,
                        vs,
                        raw_bs,
                        offs_k,
                        offs_v,
                        k_mask,
                        v_mask,
                        stride_pkd,
                        stride_pvd,
                        write_pk,
                        write_ab,
                    )
                if use_qk_l2norm:
                    ks = _l2_normalize_1d(ks, l2norm_eps, keep_1d_layout=keep_1d_k)
                s_tile = _gdn_rank1_step(s_tile, ks, vs, bs)
            q_val = tl.load(
                q_head_ptr + t * stride_qt + offs_k * stride_qd, mask=k_mask, other=0.0
            ).to(tl.float32)
            if use_qk_l2norm:
                q_val = _l2_normalize_1d(q_val, l2norm_eps, keep_1d_layout=keep_1d_k)

        q_val = q_val * scale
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
                norm_before_gate=norm_before_gate,
            )
        if fuse_norm_split_v:
            tl.store(
                ot_head_ptr + t * stride_ott + offs_v,
                o_val.to(ot_head_ptr.dtype.element_ty),
                mask=v_mask,
                cache_modifier=".cg",
            )
        else:
            tl.store(
                o_head_ptr + t * stride_ot + offs_v,
                o_val.to(o_head_ptr.dtype.element_ty),
                mask=v_mask,
            )

    if has_state and commit_x:
        did_step = (seq_len > 0) | (p_len > 0) if has_pending else (seq_len > 0)
        if did_step:
            state_base = state_ptr + s_slot * stride_sb + hv * stride_sh
            # Wide-V tiles (block_v >= 64) span full waves along V so K offsets are wave-uniform;
            # parenthesizing the inner offset sum keeps RDNA4 M=1 decode at 0 SGPR spills, while
            # narrow-V tiles break CSE against the initial load to keep sm120 at 0 register spills.
            state_store_ptrs = (
                state_base + (offs_v[None, :] * stride_sv + offs_k[:, None] * stride_sk)
                if block_v >= 64
                else (state_base + offs_v[None, :] * stride_sv) + offs_k[:, None] * stride_sk
            )
            tl.store(
                state_store_ptrs,
                s_tile.to(state_ptr.dtype.element_ty),
                mask=(v_mask[None, :] & s_valid) & k_mask[:, None],
            )

    if fuse_norm_split_v:
        _split_v_epilogue_rms_norm(
            bar_ptr,
            ot_head_ptr,
            nw_ptr,
            z_ptr,
            o_ptr,
            b,
            bh,
            hv,
            seq_len,
            d_v,
            norm_bar_off,
            norm_eps,
            norm_weight_offset,
            stride_ott,
            stride_nwh,
            stride_nw,
            stride_zb,
            stride_zt,
            stride_zh,
            stride_zd,
            stride_ob,
            stride_ot,
            stride_oh,
            has_norm_weight=has_norm_weight,
            has_norm_gate=has_norm_gate,
            norm_gate_silu=norm_gate_silu,
            norm_before_gate=norm_before_gate,
            full_v=full_v,
            grid_v=grid_v,
            accelerator_backend=accelerator_backend,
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
    decay_lower_bound,
    is_2d_strided: tl.constexpr,
    has_dt_bias: tl.constexpr,
    has_decay_lower_bound: tl.constexpr,
    allow_neg_eigval: tl.constexpr,
    block_h: tl.constexpr,
):
    """Compute fused FP32 decay ``g`` and update gate ``beta`` (optionally ``2 * sigmoid(b)``)."""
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
    g_val = _eval_decay_f32(
        a_val,
        neg_exp_alog,
        dt_val,
        decay_lower_bound,
        fuse_softplus=True,
        has_dt_bias=has_dt_bias,
        has_decay_lower_bound=has_decay_lower_bound,
    )
    beta_val = _eval_beta_f32(b_val, fuse_softplus=True, allow_neg_eigval=allow_neg_eigval)

    tl.store(g_ptr + out_row_off + offs_h, g_val, mask=h_mask)
    tl.store(beta_ptr + out_row_off + offs_h, beta_val, mask=h_mask)
