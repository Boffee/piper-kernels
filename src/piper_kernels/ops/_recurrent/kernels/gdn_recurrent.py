"""Cross-vendor wave32 Gluon kernel for fused recurrent Gated DeltaNet / DeltaProduct."""

# Gluon JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import arrive_last_cta, gdc_wait

from .gates import _apply_rms_norm_gate, _eval_beta_f32, _eval_decay_f32


@gluon.jit
def _to_i64(val):
    """Promote either a specialized constexpr int or runtime integer scalar to ``int64``."""
    return gl.full((), 0, gl.int64) + val


@gluon.jit
def _gdn_rank1_step(s_tile, k_val, v_val, beta_val):
    """Advance ``s_tile [block_k, block_v]`` by one warp-local rank-1 DeltaNet update."""
    kv_mem = gl.sum(s_tile * k_val[:, None], axis=0)
    delta = (v_val - kv_mem) * beta_val
    return s_tile + k_val[:, None] * delta[None, :]


@gluon.jit
def _l2_normalize_1d(vec, eps):
    """Warp-local L2-normalize along K (``warps_per_cta[0] == 1`` => zero barriers)."""
    return vec * gl.rsqrt(gl.sum(vec * vec, axis=0) + eps)


@gluon.jit
def _load_state_tile(
    state_base,
    pid_v,
    d_k,
    d_v,
    s_valid,
    stride_sk,
    stride_sv,
    offs_k,
    offs_v,
    k_mask,
    v_mask,
    s_layout: gl.constexpr,
    coal_layout: gl.constexpr,
    use_coal_io: gl.constexpr,
    block_k: gl.constexpr,
    block_v: gl.constexpr,
):
    """Load ``[block_k, block_v]`` state tile in FP32, coalesced along V when SMEM allows."""
    if use_coal_io:
        ck = gl.arange(0, block_k, layout=gl.SliceLayout(dim=1, parent=coal_layout))
        cv = pid_v * block_v + gl.arange(
            0, block_v, layout=gl.SliceLayout(dim=0, parent=coal_layout)
        )
        cmask = (ck < d_k)[:, None] & (cv < d_v)[None, :]
        s_raw = gl.load(
            state_base + ck[:, None] * stride_sk + cv[None, :] * stride_sv,
            mask=cmask & s_valid,
            other=0.0,
        )
        return gl.convert_layout(s_raw, s_layout).to(gl.float32)
    return gl.load(
        state_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
        mask=(k_mask[:, None] & v_mask[None, :]) & s_valid,
        other=0.0,
    ).to(gl.float32)


@gluon.jit
def _store_state_tile(
    state_base,
    s_tile,
    pid_v,
    d_k,
    d_v,
    stride_sk,
    stride_sv,
    offs_k,
    offs_v,
    k_mask,
    v_mask,
    coal_layout: gl.constexpr,
    use_coal_io: gl.constexpr,
    block_k: gl.constexpr,
    block_v: gl.constexpr,
):
    """Store ``s_tile`` back to ``state_base`` in state dtype, coalesced along V when enabled."""
    s_cast = s_tile.to(state_base.dtype.element_ty)
    if use_coal_io:
        ck = gl.arange(0, block_k, layout=gl.SliceLayout(dim=1, parent=coal_layout))
        cv = pid_v * block_v + gl.arange(
            0, block_v, layout=gl.SliceLayout(dim=0, parent=coal_layout)
        )
        cmask = (ck < d_k)[:, None] & (cv < d_v)[None, :]
        gl.store(
            state_base + ck[:, None] * stride_sk + cv[None, :] * stride_sv,
            gl.convert_layout(s_cast, coal_layout),
            mask=cmask,
        )
    else:
        gl.store(
            state_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
            s_cast,
            mask=k_mask[:, None] & v_mask[None, :],
        )


@gluon.jit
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
        gl.store(
            pk_step_ptr + offs_k * stride_pkd, k_val.to(pk_step_ptr.dtype.element_ty), mask=k_mask
        )
    gl.store(pv_step_ptr + offs_v * stride_pvd, v_val.to(pv_step_ptr.dtype.element_ty), mask=v_mask)
    if write_ab:
        gl.store(pb_step_ptr, raw_b.to(pb_step_ptr.dtype.element_ty))


@gluon.jit
def _claim_pending_writeback(
    bar_ptr,
    b,
    bh,
    hk,
    h_k,
    gqa_ratio,
    ab_bar_off,
    pk_multi_cta: gl.constexpr,
    ab_multi_cta: gl.constexpr,
    grid_v: gl.constexpr,
    accelerator_backend: gl.constexpr,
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
        # Single-CTA path (gqa_ratio == 1 and grid_v == 1): order peer warps' pending_* reads
        # before overwriting pending_*[:, 0..seq_len-1].
        gl.barrier()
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


@gluon.jit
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
    pid_v,
    s_slot,
    s_valid,
    d_k,
    d_v,
    offs_k,
    offs_v,
    k_mask,
    v_mask,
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
    coal_layout: gl.constexpr,
    use_coal_io: gl.constexpr,
    block_k: gl.constexpr,
    block_v: gl.constexpr,
    has_g: gl.constexpr,
    fuse_softplus: gl.constexpr,
    has_dt_bias: gl.constexpr,
    has_decay_lower_bound: gl.constexpr,
    allow_neg_eigval: gl.constexpr,
    use_qk_l2norm: gl.constexpr,
    has_state: gl.constexpr,
    commit_x: gl.constexpr,
):
    """Replay ``pending_*[:p_len]`` into ``s_tile`` and commit to ``state`` if not ``commit_x``."""
    raw_p = gl.load(plen_ptr + b * stride_pl).to(gl.int64)
    p_len = gl.minimum(gl.maximum(raw_p, 0), pend_cap)
    for p in range(p_len):
        if has_g:
            pg_val = _eval_decay_f32(
                gl.load(pg_head_ptr + p * stride_pgt).to(gl.float32),
                neg_exp_alog,
                dt_val,
                decay_lower_bound,
                fuse_softplus=fuse_softplus,
                has_dt_bias=has_dt_bias,
                has_decay_lower_bound=has_decay_lower_bound,
            )
            s_tile = s_tile * gl.exp(pg_val)
        pk_p = pk_head_ptr + p * stride_pkt
        pv_p = pv_head_ptr + p * stride_pvt
        pb_p = pb_head_ptr + p * stride_pbt
        for _step in range(n_h):
            pk_val = gl.load(pk_p + offs_k * stride_pkd, mask=k_mask, other=0.0).to(gl.float32)
            pv_val = gl.load(pv_p + offs_v * stride_pvd, mask=v_mask, other=0.0).to(gl.float32)
            pb_val = _eval_beta_f32(
                gl.load(pb_p).to(gl.float32),
                fuse_softplus=fuse_softplus,
                allow_neg_eigval=allow_neg_eigval,
            )
            if use_qk_l2norm:
                pk_val = _l2_normalize_1d(pk_val, l2norm_eps)
            s_tile = _gdn_rank1_step(s_tile, pk_val, pv_val, pb_val)
            pk_p += stride_pkp
            pv_p += stride_pvp
            pb_p += stride_pbp

    if has_state and (not commit_x):  # noqa: SIM102 - keep constexpr guard outer
        if s_valid & (p_len > 0):
            _store_state_tile(
                state_ptr + s_slot * stride_sb + hv * stride_sh,
                s_tile,
                pid_v,
                d_k,
                d_v,
                stride_sk,
                stride_sv,
                offs_k,
                offs_v,
                k_mask,
                v_mask,
                coal_layout=coal_layout,
                use_coal_io=use_coal_io,
                block_k=block_k,
                block_v=block_v,
            )
    return s_tile, p_len


@gluon.jit
def gdn_recurrent_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    a_log_ptr,
    dt_bias_ptr,
    nw_ptr,
    z_ptr,
    state_ptr,
    state_idx_ptr,
    pk_ptr,
    pv_ptr,
    pg_ptr,
    pb_ptr,
    plen_ptr,
    bar_ptr,
    o_ptr,
    seq_len,
    h_k,
    h_v,
    d_k,
    d_v,
    n_h,
    gqa_ratio,
    num_slots,
    pend_cap,
    ab_bar_off,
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
    has_g: gl.constexpr,
    fuse_softplus: gl.constexpr,
    has_dt_bias: gl.constexpr,
    has_decay_lower_bound: gl.constexpr,
    allow_neg_eigval: gl.constexpr,
    use_qk_l2norm: gl.constexpr,
    fuse_norm: gl.constexpr,
    has_norm_weight: gl.constexpr,
    has_norm_gate: gl.constexpr,
    norm_gate_silu: gl.constexpr,
    norm_before_gate: gl.constexpr,
    has_state: gl.constexpr,
    has_state_indices: gl.constexpr,
    has_pending: gl.constexpr,
    update_pending: gl.constexpr,
    pk_multi_cta: gl.constexpr,
    ab_multi_cta: gl.constexpr,
    commit_x: gl.constexpr,
    accelerator_backend: gl.constexpr,
    block_k: gl.constexpr,
    block_v: gl.constexpr,
    grid_v: gl.constexpr,
    num_warps_c: gl.constexpr,
    pdl_wait: gl.constexpr = False,
):
    """Warp-local K-reduction recurrent GDN/GDP decode, speculative verify, and pending replay.

    Distributes warps across ``V`` (``warps_per_cta = [1, num_warps_c]``) so every warp holds
    the full ``K`` dimension and every per-token K-reduction (``kv_mem``, ``o_val``, Q/K L2
    normalization) runs as pure in-warp shuffles with zero inner-loop barriers.
    """
    bh_i32 = gl.program_id(0)
    pid_v = gl.program_id(1)
    b = (bh_i32 // h_v).to(gl.int64)
    hv_i32 = bh_i32 % h_v
    hv = hv_i32.to(gl.int64)
    hk = (hv_i32 // gqa_ratio).to(gl.int64)
    bh = bh_i32.to(gl.int64)

    # Analytically derived wave32 warp-local K-reduction layout: spt_v <= 4 balances shuffle
    # fan-in against coalesced K loads with zero extra tuning knobs.
    v_per_warp: gl.constexpr = block_v // num_warps_c
    spt_v: gl.constexpr = 4 if v_per_warp >= 4 else v_per_warp
    tpw_v: gl.constexpr = v_per_warp // spt_v
    tpw_k: gl.constexpr = 32 // tpw_v
    spt_k: gl.constexpr = block_k // tpw_k
    s_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[spt_k, spt_v],
        threads_per_warp=[tpw_k, tpw_v],
        warps_per_cta=[1, num_warps_c],
        order=[1, 0],
    )
    k_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=s_layout)
    v_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=s_layout)

    # Coalesced V-contiguous IO layout for one-time state load/store (capped at <=32 KiB SMEM).
    max_coal_spt: gl.constexpr = (block_k * block_v) // (32 * num_warps_c)
    coal_spt_cap: gl.constexpr = max_coal_spt if max_coal_spt >= 1 else 1
    coal_spt_v0: gl.constexpr = 8 if block_v >= 8 else block_v
    coal_spt_v: gl.constexpr = coal_spt_v0 if coal_spt_v0 <= coal_spt_cap else coal_spt_cap
    coal_tpw_v0: gl.constexpr = block_v // coal_spt_v
    coal_tpw_v: gl.constexpr = 32 if coal_tpw_v0 > 32 else coal_tpw_v0
    coal_tpw_k: gl.constexpr = 32 // coal_tpw_v
    coal_wk_cap: gl.constexpr = block_k // coal_tpw_k
    coal_warps_k: gl.constexpr = num_warps_c if num_warps_c <= coal_wk_cap else coal_wk_cap
    coal_warps_v: gl.constexpr = num_warps_c // coal_warps_k
    coal_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, coal_spt_v],
        threads_per_warp=[coal_tpw_k, coal_tpw_v],
        warps_per_cta=[coal_warps_k, coal_warps_v],
        order=[1, 0],
    )
    state_is_fp32: gl.constexpr = has_state and (state_ptr.dtype.element_ty == gl.float32)
    use_coal_io: gl.constexpr = (block_k * block_v <= 8192) or (not state_is_fp32)

    offs_k = gl.arange(0, block_k, layout=k_layout)
    offs_v = pid_v * block_v + gl.arange(0, block_v, layout=v_layout)
    k_mask = offs_k < d_k
    v_mask = offs_v < d_v

    if has_state_indices:
        raw_slot = gl.load(state_idx_ptr + b * stride_si).to(gl.int64)
        s_valid = (raw_slot >= 0) & (raw_slot < num_slots) if has_state else False
        s_slot = raw_slot
    else:
        s_slot = b
        s_valid = has_state

    if fuse_softplus:
        neg_exp_alog = -gl.exp(gl.load(a_log_ptr + hv * stride_alog).to(gl.float32))
        dt_val = gl.load(dt_bias_ptr + hv * stride_dt).to(gl.float32) if has_dt_bias else 0.0
    else:
        neg_exp_alog = 0.0
        dt_val = 0.0

    if has_state:
        s_tile = _load_state_tile(
            state_ptr + s_slot * stride_sb + hv * stride_sh,
            pid_v,
            d_k,
            d_v,
            s_valid,
            stride_sk,
            stride_sv,
            offs_k,
            offs_v,
            k_mask,
            v_mask,
            s_layout=s_layout,
            coal_layout=coal_layout,
            use_coal_io=use_coal_io,
            block_k=block_k,
            block_v=block_v,
        )
    else:
        s_tile = gl.zeros([block_k, block_v], dtype=gl.float32, layout=s_layout)

    if fuse_norm and has_norm_weight:
        nw_val = (
            gl.load(nw_ptr + hv * stride_nwh + offs_v * stride_nw, mask=v_mask, other=0.0).to(
                gl.float32
            )
            + norm_weight_offset
        )
    else:
        nw_val = gl.zeros([block_v], dtype=gl.float32, layout=v_layout)

    # Wait for primary conv1d grid AFTER preloading cold-DRAM state, gate params, and norm weights
    # (and BEFORE pending replay, arrive_last_cta barriers, or q/k/v reads).
    gdc_wait(pdl_wait)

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
            pid_v,
            s_slot,
            s_valid,
            d_k,
            d_v,
            offs_k,
            offs_v,
            k_mask,
            v_mask,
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
            coal_layout=coal_layout,
            use_coal_io=use_coal_io,
            block_k=block_k,
            block_v=block_v,
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            has_decay_lower_bound=has_decay_lower_bound,
            allow_neg_eigval=allow_neg_eigval,
            use_qk_l2norm=use_qk_l2norm,
            has_state=has_state,
            commit_x=commit_x,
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
        p_len = gl.full((), 0, dtype=gl.int64)
        write_pk = False
        write_ab = False

    q_head_ptr = q_ptr + b * stride_qb + hk * stride_qh
    k_head_ptr = k_ptr + b * stride_kb + hk * stride_kh
    v_head_ptr = v_ptr + b * stride_vb + hv * stride_vh
    g_head_ptr = g_ptr + b * stride_gb + hv * stride_gh if has_g else beta_ptr
    b_head_ptr = beta_ptr + b * stride_bb + hv * stride_bh
    z_head_ptr = z_ptr + b * stride_zb + hv * stride_zh if (fuse_norm and has_norm_gate) else o_ptr
    stride_oh = _to_i64(d_v)
    stride_ot = _to_i64(h_v) * stride_oh
    o_head_ptr = o_ptr + b * (_to_i64(seq_len) * stride_ot) + hv * stride_oh

    for t in range(seq_len):
        t_i64 = _to_i64(t)
        if has_g:
            raw_g = gl.load(g_head_ptr + t_i64 * stride_gt)
            g_val = _eval_decay_f32(
                raw_g.to(gl.float32),
                neg_exp_alog,
                dt_val,
                decay_lower_bound,
                fuse_softplus=fuse_softplus,
                has_dt_bias=has_dt_bias,
                has_decay_lower_bound=has_decay_lower_bound,
            )
            s_tile = s_tile * gl.exp(g_val)
            if update_pending and write_ab:
                gl.store(pg_head_ptr + t_i64 * stride_pgt, raw_g.to(pg_head_ptr.dtype.element_ty))

        k_step_ptr = k_head_ptr + t_i64 * stride_kt
        v_step_ptr = v_head_ptr + t_i64 * stride_vt
        b_step_ptr = b_head_ptr + t_i64 * stride_bt
        pk_step_ptr = pk_head_ptr + t_i64 * stride_pkt
        pv_step_ptr = pv_head_ptr + t_i64 * stride_pvt
        pb_step_ptr = pb_head_ptr + t_i64 * stride_pbt
        for _step in range(n_h):
            ks = gl.load(k_step_ptr + offs_k * stride_kd, mask=k_mask, other=0.0).to(gl.float32)
            vs = gl.load(v_step_ptr + offs_v * stride_vd, mask=v_mask, other=0.0).to(gl.float32)
            raw_bs = gl.load(b_step_ptr)
            bs = _eval_beta_f32(
                raw_bs.to(gl.float32),
                fuse_softplus=fuse_softplus,
                allow_neg_eigval=allow_neg_eigval,
            )
            if update_pending:
                _store_pending_step(
                    pk_step_ptr,
                    pv_step_ptr,
                    pb_step_ptr,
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
                ks = _l2_normalize_1d(ks, l2norm_eps)
            s_tile = _gdn_rank1_step(s_tile, ks, vs, bs)
            k_step_ptr += stride_kp
            v_step_ptr += stride_vp
            b_step_ptr += stride_bp
            pk_step_ptr += stride_pkp
            pv_step_ptr += stride_pvp
            pb_step_ptr += stride_pbp

        q_val = gl.load(
            q_head_ptr + t_i64 * stride_qt + offs_k * stride_qd, mask=k_mask, other=0.0
        ).to(gl.float32)
        if use_qk_l2norm:
            q_val = _l2_normalize_1d(q_val, l2norm_eps)
        o_val = gl.sum(s_tile * (q_val * scale)[:, None], axis=0)

        if fuse_norm:
            z_val = (
                gl.load(
                    z_head_ptr + t_i64 * stride_zt + offs_v * stride_zd, mask=v_mask, other=0.0
                ).to(gl.float32)
                if has_norm_gate
                else gl.zeros([block_v], dtype=gl.float32, layout=v_layout)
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
        gl.store(
            o_head_ptr + t_i64 * stride_ot + offs_v,
            o_val.to(o_head_ptr.dtype.element_ty),
            mask=v_mask,
        )

    if has_state and commit_x:
        did_step = (seq_len > 0) | (p_len > 0) if has_pending else (seq_len > 0)
        if did_step & s_valid:
            _store_state_tile(
                state_ptr + s_slot * stride_sb + hv * stride_sh,
                s_tile,
                pid_v,
                d_k,
                d_v,
                stride_sk,
                stride_sv,
                offs_k,
                offs_v,
                k_mask,
                v_mask,
                coal_layout=coal_layout,
                use_coal_io=use_coal_io,
                block_k=block_k,
                block_v=block_v,
            )
