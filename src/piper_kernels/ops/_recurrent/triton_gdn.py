"""Pure-Triton kernels for Gated DeltaNet and fused softplus decay gates.

Implements two regimes behind ``gated_delta_net_triton``:

1. **Fused recurrent decode / MTP verify & pending-token replay** (``T < 16``,
   standalone pending commits, or ``D_k > 128``): single HBM load/store of the
   ``[D_k, D_v]`` state tile in FP32 registers with zero-copy strided QKV reads.
2. **Chunked WY parallel prefill** (``T >= 16`` and ``D_k <= 128``,
   ``chunk_size = 64``): ``(I + A)^{-1}`` via 4x(16x16) block forward-substitution
   and in-place block merges, parallel tiled WY factors, sequential chunk state
   scan in FP32 registers (0 spills across SM80/SM89/SM120/CDNA3/RDNA4), and
   fully parallel tiled inter+intra chunk output.

Also provides ``softplus_decay_gates_triton`` for single-launch fused computation
of ``g = -exp(a_log) * softplus(a + dt_bias)`` and ``beta = sigmoid(b)``.
"""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

from .triton_norm import _collapse_outer_dims

_CHUNK_SIZE = 64
_CHUNK_MIN_SEQ_LEN = 16
_CHUNK_MAX_DK = 128
_RECURRENT_MAX_DK = 256
_WY_BLOCK_D = 64
_SCAN_BLOCK_V = 16
_OUT_BLOCK_K = 64
_OUT_BLOCK_V = 32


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
def gdn_recurrent_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    state_ptr,
    state_idx_ptr,
    pk_ptr,
    pv_ptr,
    pg_ptr,
    pb_ptr,
    plen_ptr,
    o_ptr,
    seq_len,
    h_v,
    d_k,
    d_v,
    gqa_ratio,
    num_slots,
    pend_cap,
    scale,
    l2norm_eps,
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
    stride_od,
    has_g: tl.constexpr,
    use_qk_l2norm: tl.constexpr,
    has_state: tl.constexpr,
    has_state_indices: tl.constexpr,
    has_pending: tl.constexpr,
    commit_x: tl.constexpr,
    block_k: tl.constexpr,
    block_v: tl.constexpr,
):
    """Fused recurrent decode, MTP verify, and pending-token replay kernel."""
    bh = tl.program_id(0).to(tl.int64)
    pid_v = tl.program_id(1).to(tl.int64)
    b = bh // h_v
    hv = bh % h_v
    hk = hv // gqa_ratio

    offs_k = tl.arange(0, block_k).to(tl.int64)
    offs_v = pid_v * block_v + tl.arange(0, block_v).to(tl.int64)
    k_mask = offs_k < d_k
    v_mask = offs_v < d_v
    sv_mask = k_mask[:, None] & v_mask[None, :]

    if has_state:
        if has_state_indices:
            slot = tl.load(state_idx_ptr + b * stride_si).to(tl.int64)
            valid_slot = (slot >= 0) & (slot < num_slots)
        else:
            slot = b
            valid_slot = True
        state_base = state_ptr + slot * stride_sb + hv * stride_sh
        s_tile = tl.load(
            state_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
            mask=sv_mask & valid_slot,
            other=0.0,
        ).to(tl.float32)
    else:
        slot = tl.full((), 0, dtype=tl.int64)
        valid_slot = False
        s_tile = tl.zeros([block_k, block_v], dtype=tl.float32)

    if has_pending:
        raw_p = tl.load(plen_ptr + b * stride_pl).to(tl.int64)
        p_len = tl.minimum(tl.maximum(raw_p, 0), pend_cap)
        for p in range(p_len):
            pk_val = tl.load(
                pk_ptr + b * stride_pkb + p * stride_pkt + hk * stride_pkh + offs_k * stride_pkd,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            if use_qk_l2norm:
                pk_val = _l2_normalize_1d(pk_val, l2norm_eps)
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
            s_tile = _gdn_recurrent_step(s_tile, pk_val, pv_val, pg_val, pb_val, has_g=has_g)

        # Keep constexpr has_state guard separate from runtime valid_slot predicate.
        if has_state and (not commit_x):  # noqa: SIM102
            if valid_slot & (p_len > 0):
                state_base = state_ptr + slot * stride_sb + hv * stride_sh
                tl.store(
                    state_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                    s_tile.to(state_ptr.dtype.element_ty),
                    mask=sv_mask,
                )
    else:
        p_len = tl.full((), 0, dtype=tl.int64)

    for t in range(seq_len):
        q_val = tl.load(
            q_ptr + b * stride_qb + t * stride_qt + hk * stride_qh + offs_k * stride_qd,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        k_val = tl.load(
            k_ptr + b * stride_kb + t * stride_kt + hk * stride_kh + offs_k * stride_kd,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        if use_qk_l2norm:
            q_val = _l2_normalize_1d(q_val, l2norm_eps)
            k_val = _l2_normalize_1d(k_val, l2norm_eps)
        q_val = q_val * scale
        v_val = tl.load(
            v_ptr + b * stride_vb + t * stride_vt + hv * stride_vh + offs_v * stride_vd,
            mask=v_mask,
            other=0.0,
        ).to(tl.float32)
        b_val = tl.load(beta_ptr + b * stride_bb + t * stride_bt + hv * stride_bh).to(tl.float32)
        g_val = (
            tl.load(g_ptr + b * stride_gb + t * stride_gt + hv * stride_gh).to(tl.float32)
            if has_g
            else 0.0
        )
        s_tile = _gdn_recurrent_step(s_tile, k_val, v_val, g_val, b_val, has_g=has_g)
        o_val = tl.sum(s_tile * q_val[:, None], axis=0)
        tl.store(
            o_ptr + b * stride_ob + t * stride_ot + hv * stride_oh + offs_v * stride_od,
            o_val.to(o_ptr.dtype.element_ty),
            mask=v_mask,
        )

    if has_state and commit_x:
        did_step = (seq_len > 0) | (p_len > 0) if has_pending else (seq_len > 0)
        if valid_slot & did_step:
            state_base = state_ptr + slot * stride_sb + hv * stride_sh
            tl.store(
                state_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                s_tile.to(state_ptr.dtype.element_ty),
                mask=sv_mask,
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
    l2norm_eps,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_ob,
    stride_ot,
    stride_oh,
    use_qk_l2norm: tl.constexpr,
    block_k: tl.constexpr,
):
    """Coalesce and optionally L2-normalize ``query`` and ``key`` once across ``H_k`` heads."""
    row = tl.program_id(0).to(tl.int64)
    hk = row % h_k
    rem = row // h_k
    t = rem % seq_len
    b = rem // seq_len

    offs_k = tl.arange(0, block_k).to(tl.int64)
    k_mask = offs_k < d_k
    q_val = tl.load(
        q_ptr + b * stride_qb + t * stride_qt + hk * stride_qh + offs_k * stride_qd,
        mask=k_mask,
        other=0.0,
    ).to(tl.float32)
    k_val = tl.load(
        k_ptr + b * stride_kb + t * stride_kt + hk * stride_kh + offs_k * stride_kd,
        mask=k_mask,
        other=0.0,
    ).to(tl.float32)
    if use_qk_l2norm:
        q_val = _l2_normalize_1d(q_val, l2norm_eps)
        k_val = _l2_normalize_1d(k_val, l2norm_eps)
    out_off = b * stride_ob + t * stride_ot + hk * stride_oh + offs_k
    tl.store(q_out_ptr + out_off, q_val.to(q_out_ptr.dtype.element_ty), mask=k_mask)
    tl.store(k_out_ptr + out_off, k_val.to(k_out_ptr.dtype.element_ty), mask=k_mask)


@triton.jit
def gdn_chunk_kkt_cumsum_kernel(
    k_ptr,
    g_ptr,
    beta_ptr,
    g_cum_ptr,
    a_ptr,
    seq_len,
    h_v,
    d_k,
    gqa_ratio,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_gb,
    stride_gt,
    stride_gh,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_gcb,
    stride_gct,
    stride_gch,
    stride_abh,
    stride_ac,
    stride_ar,
    has_g: tl.constexpr,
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

    beta_val = tl.load(
        beta_ptr + b * stride_bb + offs_t * stride_bt + hv * stride_bh,
        mask=t_mask,
        other=0.0,
    ).to(tl.float32)

    if has_g:
        g_val = tl.load(
            g_ptr + b * stride_gb + offs_t * stride_gt + hv * stride_gh,
            mask=t_mask,
            other=0.0,
        ).to(tl.float32)
        # Clamp at FP32 exp underflow (-104 -> exp=0) so hard resets keep local cumsum diffs intact.
        g_val = tl.maximum(g_val, -104.0)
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
    if is_fp32:
        kk = tl.dot(k_tile, tl.trans(k_tile), input_precision="ieee")
    else:
        kk = tl.dot(k_tile, tl.trans(k_tile))

    strict_mask = (offs_i[:, None] > offs_i[None, :]) & t_mask[:, None] & t_mask[None, :]
    if has_g:
        g_diff = tl.where(strict_mask, g_cum[:, None] - g_cum[None, :], 0.0)
        a_mat = tl.where(strict_mask, kk * beta_val[:, None] * tl.exp(g_diff), 0.0)
    else:
        a_mat = tl.where(strict_mask, kk * beta_val[:, None], 0.0)

    a_base = a_ptr + bh * stride_abh + c * stride_ac
    tl.store(a_base + offs_i[:, None] * stride_ar + offs_i[None, :], a_mat)


@triton.jit
def _invert_unit_tril_16(a16):
    """Invert 16x16 unit lower-triangular ``I + a16`` (``a16`` strictly lower)."""
    offs = tl.arange(0, 16)
    inv = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(tl.float32)
    for i in range(1, 16):
        row_a = tl.sum(tl.where(offs[:, None] == i, a16, 0.0), axis=0)
        new_row = -tl.sum(row_a[:, None] * inv, axis=0)
        new_row = tl.where(offs == i, 1.0, new_row)
        inv = tl.where(offs[:, None] == i, new_row[None, :], inv)
    return inv


@triton.jit
def gdn_chunk_solve_tril_kernel(
    a_ptr,
    stride_abh,
    stride_ac,
    stride_ar,
):
    """Invert 64x64 unit lower-triangular ``I + A`` in place via 4x(16x16) block merge."""
    bh = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    base = a_ptr + bh * stride_abh + c * stride_ac

    o0 = tl.arange(0, 16).to(tl.int64)
    o1 = o0 + 16
    o2 = o0 + 32
    o3 = o0 + 48

    a00 = tl.load(base + o0[:, None] * stride_ar + o0[None, :])
    a11 = tl.load(base + o1[:, None] * stride_ar + o1[None, :])
    a10 = tl.load(base + o1[:, None] * stride_ar + o0[None, :])
    t00 = _invert_unit_tril_16(a00)
    t11 = _invert_unit_tril_16(a11)
    t10 = -tl.dot(tl.dot(t11, a10, input_precision="ieee"), t00, input_precision="ieee")
    tl.store(base + o0[:, None] * stride_ar + o0[None, :], t00)
    tl.store(base + o1[:, None] * stride_ar + o1[None, :], t11)
    tl.store(base + o1[:, None] * stride_ar + o0[None, :], t10)

    a22 = tl.load(base + o2[:, None] * stride_ar + o2[None, :])
    a33 = tl.load(base + o3[:, None] * stride_ar + o3[None, :])
    a32 = tl.load(base + o3[:, None] * stride_ar + o2[None, :])
    t22 = _invert_unit_tril_16(a22)
    t33 = _invert_unit_tril_16(a33)
    t32 = -tl.dot(tl.dot(t33, a32, input_precision="ieee"), t22, input_precision="ieee")
    tl.store(base + o2[:, None] * stride_ar + o2[None, :], t22)
    tl.store(base + o3[:, None] * stride_ar + o3[None, :], t33)
    tl.store(base + o3[:, None] * stride_ar + o2[None, :], t32)

    a20 = tl.load(base + o2[:, None] * stride_ar + o0[None, :])
    a21 = tl.load(base + o2[:, None] * stride_ar + o1[None, :])
    a30 = tl.load(base + o3[:, None] * stride_ar + o0[None, :])
    a31 = tl.load(base + o3[:, None] * stride_ar + o1[None, :])

    b20 = tl.dot(t22, a20, input_precision="ieee")
    b21 = tl.dot(t22, a21, input_precision="ieee")
    b30 = tl.dot(t32, a20, input_precision="ieee") + tl.dot(t33, a30, input_precision="ieee")
    b31 = tl.dot(t32, a21, input_precision="ieee") + tl.dot(t33, a31, input_precision="ieee")

    t21 = -tl.dot(b21, t11, input_precision="ieee")
    t20 = -(tl.dot(b20, t00, input_precision="ieee") + tl.dot(b21, t10, input_precision="ieee"))
    t31 = -tl.dot(b31, t11, input_precision="ieee")
    t30 = -(tl.dot(b30, t00, input_precision="ieee") + tl.dot(b31, t10, input_precision="ieee"))

    tl.store(base + o2[:, None] * stride_ar + o0[None, :], t20)
    tl.store(base + o2[:, None] * stride_ar + o1[None, :], t21)
    tl.store(base + o3[:, None] * stride_ar + o0[None, :], t30)
    tl.store(base + o3[:, None] * stride_ar + o1[None, :], t31)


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
    gqa_ratio,
    num_v_tiles,
    stride_tbh,
    stride_tc,
    stride_tr,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_gcb,
    stride_gct,
    stride_gch,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_wb,
    stride_wt,
    stride_wh,
    stride_ub,
    stride_ut,
    stride_uh,
    has_g: tl.constexpr,
    is_fp32: tl.constexpr,
    chunk_size: tl.constexpr,
    block_d: tl.constexpr,
):
    """Compute tiled WY factors ``U = T @ (beta * V)`` and ``W = T @ (beta * exp(G) * K)``."""
    bh = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)
    b = bh // h_v
    hv = bh % h_v
    hk = hv // gqa_ratio

    offs_i = tl.arange(0, chunk_size).to(tl.int64)
    offs_t = c * chunk_size + offs_i
    t_mask = offs_t < seq_len
    dot_ty = k_ptr.dtype.element_ty

    t_mat = tl.load(
        t_ptr + bh * stride_tbh + c * stride_tc + offs_i[:, None] * stride_tr + offs_i[None, :]
    )
    if not is_fp32:
        t_mat = t_mat.to(dot_ty)
    beta_val = tl.load(
        beta_ptr + b * stride_bb + offs_t * stride_bt + hv * stride_bh,
        mask=t_mask,
        other=0.0,
    ).to(tl.float32)

    if pid_d < num_v_tiles:
        offs_v = pid_d * block_d + tl.arange(0, block_d).to(tl.int64)
        v_mask = offs_v < d_v
        v_tile = tl.load(
            v_ptr
            + b * stride_vb
            + offs_t[:, None] * stride_vt
            + hv * stride_vh
            + offs_v[None, :] * stride_vd,
            mask=t_mask[:, None] & v_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        v_scaled = v_tile * beta_val[:, None]
        if is_fp32:
            u_tile = tl.dot(t_mat, v_scaled, input_precision="ieee")
        else:
            u_tile = tl.dot(t_mat, v_scaled.to(dot_ty))
        tl.store(
            u_ptr + b * stride_ub + offs_t[:, None] * stride_ut + hv * stride_uh + offs_v[None, :],
            u_tile.to(u_ptr.dtype.element_ty),
            mask=t_mask[:, None] & v_mask[None, :],
        )
    else:
        offs_k = (pid_d - num_v_tiles) * block_d + tl.arange(0, block_d).to(tl.int64)
        k_mask = offs_k < d_k
        k_tile = tl.load(
            k_ptr + b * stride_kb + offs_t[:, None] * stride_kt + hk * stride_kh + offs_k[None, :],
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if has_g:
            g_cum = tl.load(
                g_cum_ptr + b * stride_gcb + offs_t * stride_gct + hv * stride_gch,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
            k_scale = beta_val * tl.exp(g_cum)
        else:
            k_scale = beta_val
        k_scaled = k_tile * k_scale[:, None]
        if is_fp32:
            w_tile = tl.dot(t_mat, k_scaled, input_precision="ieee")
        else:
            w_tile = tl.dot(t_mat, k_scaled.to(dot_ty))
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
    has_g: tl.constexpr,
    has_state: tl.constexpr,
    has_state_indices: tl.constexpr,
    commit_x: tl.constexpr,
    is_fp32: tl.constexpr,
    has_k2: tl.constexpr,
    chunk_size: tl.constexpr,
    block_v: tl.constexpr,
):
    """Sequential chunk state scan keeping ``S`` in FP32 registers as 64-wide ``K`` halves."""
    bh = tl.program_id(0).to(tl.int64)
    pid_v = tl.program_id(1).to(tl.int64)
    b = bh // h_v
    hv = bh % h_v
    hk = hv // gqa_ratio

    offs_i = tl.arange(0, chunk_size).to(tl.int64)
    offs_k0 = tl.arange(0, 64).to(tl.int64)
    offs_k1 = offs_k0 + 64
    offs_v = pid_v * block_v + tl.arange(0, block_v).to(tl.int64)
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
            else tl.zeros([64, block_v], dtype=tl.float32)
        )
    else:
        slot = tl.full((), 0, dtype=tl.int64)
        valid_slot = False
        s0 = tl.zeros([64, block_v], dtype=tl.float32)
        s1 = tl.zeros([64, block_v], dtype=tl.float32)

    dot_ty = k_ptr.dtype.element_ty
    for c in range(num_chunks):
        h_base = h_ptr + bh * stride_hbh + c * stride_hc
        tl.store(
            h_base + offs_k0[:, None] * stride_hk + offs_v[None, :],
            s0.to(h_ptr.dtype.element_ty),
            mask=s0_mask,
        )
        if has_k2:
            tl.store(
                h_base + offs_k1[:, None] * stride_hk + offs_v[None, :],
                s1.to(h_ptr.dtype.element_ty),
                mask=s1_mask,
            )

        offs_t = c * chunk_size + offs_i
        t_mask = offs_t < seq_len
        w0 = tl.load(
            w_ptr + b * stride_wb + offs_t[:, None] * stride_wt + hv * stride_wh + offs_k0[None, :],
            mask=t_mask[:, None] & k0_mask[None, :],
            other=0.0,
        )
        if is_fp32:
            ws = tl.dot(w0, s0, input_precision="ieee")
        else:
            ws = tl.dot(w0.to(dot_ty), s0.to(dot_ty))
        if has_k2:
            w1 = tl.load(
                w_ptr
                + b * stride_wb
                + offs_t[:, None] * stride_wt
                + hv * stride_wh
                + offs_k1[None, :],
                mask=t_mask[:, None] & k1_mask[None, :],
                other=0.0,
            )
            if is_fp32:
                ws = tl.dot(w1, s1, acc=ws, input_precision="ieee")
            else:
                ws = tl.dot(w1.to(dot_ty), s1.to(dot_ty), acc=ws)

        u_tile = tl.load(
            u_ptr + b * stride_ub + offs_t[:, None] * stride_ut + hv * stride_uh + offs_v[None, :],
            mask=t_mask[:, None] & v_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        v_new = tl.where(t_mask[:, None], u_tile - ws, 0.0)
        tl.store(
            v_new_ptr
            + b * stride_vnb
            + offs_t[:, None] * stride_vnt
            + hv * stride_vnh
            + offs_v[None, :],
            v_new.to(v_new_ptr.dtype.element_ty),
            mask=t_mask[:, None] & v_mask[None, :],
        )

        # Apply per-token chunk-end decay to v_new instead of k so k0/k1 stay in dot_ty.
        if has_g:
            last_t = tl.minimum((c + 1) * chunk_size, seq_len) - 1
            g_last = tl.load(g_cum_ptr + b * stride_gcb + last_t * stride_gct + hv * stride_gch).to(
                tl.float32
            )
            g_chunk = tl.load(
                g_cum_ptr + b * stride_gcb + offs_t * stride_gct + hv * stride_gch,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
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
            k_ptr + b * stride_kb + offs_t[:, None] * stride_kt + hk * stride_kh + offs_k0[None, :],
            mask=t_mask[:, None] & k0_mask[None, :],
            other=0.0,
        )
        if is_fp32:
            s0 = tl.dot(tl.trans(k0), v_dot, acc=s0, input_precision="ieee")
        else:
            s0 = tl.dot(tl.trans(k0), v_dot, acc=s0)
        if has_k2:
            k1 = tl.load(
                k_ptr
                + b * stride_kb
                + offs_t[:, None] * stride_kt
                + hk * stride_kh
                + offs_k1[None, :],
                mask=t_mask[:, None] & k1_mask[None, :],
                other=0.0,
            )
            if is_fp32:
                s1 = tl.dot(tl.trans(k1), v_dot, acc=s1, input_precision="ieee")
            else:
                s1 = tl.dot(tl.trans(k1), v_dot, acc=s1)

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
def gdn_chunk_output_kernel(
    q_ptr,
    k_ptr,
    h_ptr,
    v_new_ptr,
    g_cum_ptr,
    o_ptr,
    seq_len,
    h_v,
    d_k,
    d_v,
    gqa_ratio,
    scale,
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
    stride_ob,
    stride_ot,
    stride_oh,
    has_g: tl.constexpr,
    is_fp32: tl.constexpr,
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

    inter = tl.zeros([chunk_size, block_v], dtype=tl.float32)
    qk = tl.zeros([chunk_size, chunk_size], dtype=tl.float32)
    for k_start in range(0, d_k, block_k):
        offs_k = k_start + tl.arange(0, block_k).to(tl.int64)
        k_mask = offs_k < d_k
        q_k = tl.load(
            q_ptr + b * stride_qb + offs_t[:, None] * stride_qt + hk * stride_qh + offs_k[None, :],
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        h_k = tl.load(
            h_ptr + bh * stride_hbh + c * stride_hc + offs_k[:, None] * stride_hk + offs_v[None, :],
            mask=k_mask[:, None] & v_mask[None, :],
            other=0.0,
        )
        if is_fp32:
            inter = tl.dot(q_k, h_k, acc=inter, input_precision="ieee")
        else:
            inter = tl.dot(q_k, h_k, acc=inter)
        k_k = tl.load(
            k_ptr + b * stride_kb + offs_t[:, None] * stride_kt + hk * stride_kh + offs_k[None, :],
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        if is_fp32:
            qk = tl.dot(q_k, tl.trans(k_k), acc=qk, input_precision="ieee")
        else:
            qk = tl.dot(q_k, tl.trans(k_k), acc=qk)

    causal_mask = (offs_i[:, None] >= offs_i[None, :]) & t_mask[:, None] & t_mask[None, :]
    if has_g:
        g_chunk = tl.load(
            g_cum_ptr + b * stride_gcb + offs_t * stride_gct + hv * stride_gch,
            mask=t_mask,
            other=0.0,
        ).to(tl.float32)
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
    if is_fp32:
        out = tl.dot(attn, v_new, acc=inter, input_precision="ieee") * scale
    else:
        out = tl.dot(attn.to(dot_ty), v_new, acc=inter) * scale
    tl.store(
        o_ptr + b * stride_ob + offs_t[:, None] * stride_ot + hv * stride_oh + offs_v[None, :],
        out.to(o_ptr.dtype.element_ty),
        mask=t_mask[:, None] & v_mask[None, :],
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
    a_log_val = tl.load(a_log_ptr + offs_h * sa_log, mask=h_mask, other=0.0).to(tl.float32)
    if has_dt_bias:
        dt_val = tl.load(dt_bias_ptr + offs_h * sdt_bias, mask=h_mask, other=0.0).to(tl.float32)
        a_val = a_val + dt_val

    safe_a = tl.where(a_val > 20.0, 0.0, a_val)
    exp_a = tl.exp(safe_a)
    # Higham cancellation-free log1p(exp_a): exact across the entire FP32 negative tail.
    one_plus = 1.0 + exp_a
    log1p_exp = tl.where(one_plus == 1.0, exp_a, exp_a * (tl.log(one_plus) / (one_plus - 1.0)))
    softplus_a = tl.where(a_val > 20.0, a_val, log1p_exp)
    g_val = -tl.exp(a_log_val) * softplus_a
    beta_val = tl.sigmoid(b_val)

    tl.store(g_ptr + out_row_off + offs_h, g_val, mask=h_mask)
    tl.store(beta_ptr + out_row_off + offs_h, beta_val, mask=h_mask)


def can_launch_gdn_triton(d_k: int) -> bool:
    """Return whether ``gated_delta_net_triton`` supports ``d_k`` on GPU."""
    return 1 <= d_k <= _RECURRENT_MAX_DK


def _launch_gdn_recurrent(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    output: torch.Tensor,
    *,
    seq_len: int,
    scale: float,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
) -> None:
    batch, _, h_k, d_k = query.shape
    h_v = value.shape[2]
    d_v = value.shape[3]
    gqa_ratio = h_v // h_k

    has_g = g is not None
    has_state = state is not None and state.shape[0] > 0
    has_state_indices = has_state and state_indices is not None
    has_pending = pending_key is not None and pending_key.shape[1] > 0

    block_k = max(16, triton.next_power_of_2(d_k))
    block_v = 16 if block_k > 128 else 32
    num_warps = 4

    stride_qb, stride_qt, stride_qh, stride_qd = query.stride()
    stride_kb, stride_kt, stride_kh, stride_kd = key.stride()
    stride_vb, stride_vt, stride_vh, stride_vd = value.stride()
    stride_gb, stride_gt, stride_gh = g.stride() if g is not None else (0, 0, 0)
    stride_bb, stride_bt, stride_bh = beta.stride()
    if has_state:
        assert state is not None
        stride_sb, stride_sh, stride_sk, stride_sv = state.stride()
        num_slots = state.shape[0]
    else:
        stride_sb = stride_sh = stride_sk = stride_sv = 0
        num_slots = 0
    stride_si = state_indices.stride(0) if has_state_indices and state_indices is not None else 0
    if has_pending:
        assert pending_key is not None
        assert pending_value is not None
        assert pending_beta is not None
        assert pending_len is not None
        stride_pkb, stride_pkt, stride_pkh, stride_pkd = pending_key.stride()
        stride_pvb, stride_pvt, stride_pvh, stride_pvd = pending_value.stride()
        stride_pgb, stride_pgt, stride_pgh = (
            pending_g.stride() if pending_g is not None else (0, 0, 0)
        )
        stride_pbb, stride_pbt, stride_pbh = pending_beta.stride()
        stride_pl = pending_len.stride(0)
        pend_cap = pending_key.shape[1]
    else:
        stride_pkb = stride_pkt = stride_pkh = stride_pkd = 0
        stride_pvb = stride_pvt = stride_pvh = stride_pvd = 0
        stride_pgb = stride_pgt = stride_pgh = 0
        stride_pbb = stride_pbt = stride_pbh = stride_pl = 0
        pend_cap = 0
    stride_ob, stride_ot, stride_oh, stride_od = output.stride()

    grid = (batch * h_v, triton.cdiv(d_v, block_v))
    with device_context(query.device):
        gdn_recurrent_kernel[grid](
            query,
            key,
            value,
            g if has_g else None,
            beta,
            state if has_state else None,
            state_indices if has_state_indices else None,
            pending_key if has_pending else None,
            pending_value if has_pending else None,
            pending_g if (has_pending and has_g) else None,
            pending_beta if has_pending else None,
            pending_len if has_pending else None,
            output,
            seq_len,
            h_v,
            d_k,
            d_v,
            gqa_ratio,
            num_slots,
            pend_cap,
            scale,
            l2norm_eps,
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
            stride_od,
            has_g=has_g,
            use_qk_l2norm=use_qk_l2norm,
            has_state=has_state,
            has_state_indices=has_state_indices,
            has_pending=has_pending,
            commit_x=commit,
            block_k=block_k,
            block_v=block_v,
            num_warps=num_warps,
        )


def _launch_gdn_chunked(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    output: torch.Tensor,
    *,
    scale: float,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    commit: bool,
) -> None:
    batch, seq_len, h_k, d_k = query.shape
    h_v = value.shape[2]
    d_v = value.shape[3]
    gqa_ratio = h_v // h_k
    device = query.device
    dtype = query.dtype
    is_fp32 = dtype is torch.float32
    has_g = g is not None
    has_state = state is not None and state.shape[0] > 0
    has_state_indices = has_state and state_indices is not None

    num_chunks = triton.cdiv(seq_len, _CHUNK_SIZE)
    block_k = max(16, triton.next_power_of_2(d_k))
    has_k2 = d_k > 64

    q_prep = torch.empty((batch, seq_len, h_k, d_k), dtype=dtype, device=device)
    k_prep = torch.empty((batch, seq_len, h_k, d_k), dtype=dtype, device=device)
    g_cum = (
        torch.empty((batch, seq_len, h_v), dtype=torch.float32, device=device) if has_g else None
    )
    a_buf = torch.empty(
        (batch * h_v, num_chunks, _CHUNK_SIZE, _CHUNK_SIZE),
        dtype=torch.float32,
        device=device,
    )
    w_buf = torch.empty((batch, seq_len, h_v, d_k), dtype=dtype, device=device)
    u_buf = torch.empty((batch, seq_len, h_v, d_v), dtype=torch.float32, device=device)
    h_buf = torch.empty((batch * h_v, num_chunks, d_k, d_v), dtype=dtype, device=device)
    v_new_buf = torch.empty((batch, seq_len, h_v, d_v), dtype=dtype, device=device)

    stride_gb, stride_gt, stride_gh = g.stride() if g is not None else (0, 0, 0)
    stride_gcb, stride_gct, stride_gch = g_cum.stride() if g_cum is not None else (0, 0, 0)
    if has_state:
        assert state is not None
        stride_sb, stride_sh, stride_sk, stride_sv = state.stride()
        num_slots = state.shape[0]
    else:
        stride_sb = stride_sh = stride_sk = stride_sv = 0
        num_slots = 0
    stride_si = state_indices.stride(0) if has_state_indices and state_indices is not None else 0

    num_v_tiles = triton.cdiv(d_v, _WY_BLOCK_D)
    num_k_tiles = triton.cdiv(d_k, _WY_BLOCK_D)

    with device_context(device):
        # Stage 0: Coalesce and optionally L2-normalize Q and K once across H_k heads.
        gdn_prepare_qk_kernel[(batch * seq_len * h_k,)](
            query,
            key,
            q_prep,
            k_prep,
            seq_len,
            h_k,
            d_k,
            l2norm_eps,
            *query.stride(),
            *key.stride(),
            q_prep.stride(0),
            q_prep.stride(1),
            q_prep.stride(2),
            use_qk_l2norm=use_qk_l2norm,
            block_k=block_k,
            num_warps=2 if block_k <= 128 else 4,
        )

        # Stage 1A + 1B: Chunk cumsum G, strictly lower A, and in-place 64x64 T = (I + A)^{-1}.
        gdn_chunk_kkt_cumsum_kernel[(batch * h_v, num_chunks)](
            k_prep,
            g if has_g else None,
            beta,
            g_cum if has_g else None,
            a_buf,
            seq_len,
            h_v,
            d_k,
            gqa_ratio,
            k_prep.stride(0),
            k_prep.stride(1),
            k_prep.stride(2),
            stride_gb,
            stride_gt,
            stride_gh,
            *beta.stride(),
            stride_gcb,
            stride_gct,
            stride_gch,
            a_buf.stride(0),
            a_buf.stride(1),
            a_buf.stride(2),
            has_g=has_g,
            is_fp32=is_fp32,
            chunk_size=_CHUNK_SIZE,
            block_k=block_k,
            num_warps=4,
        )
        gdn_chunk_solve_tril_kernel[(batch * h_v, num_chunks)](
            a_buf,
            a_buf.stride(0),
            a_buf.stride(1),
            a_buf.stride(2),
            num_warps=4,
        )

        # Stage 2: Parallel tiled WY factors U [B, T, H_v, D_v] and W [B, T, H_v, D_k].
        gdn_chunk_wy_kernel[(batch * h_v, num_chunks, num_v_tiles + num_k_tiles)](
            a_buf,
            k_prep,
            value,
            g_cum if has_g else None,
            beta,
            w_buf,
            u_buf,
            seq_len,
            h_v,
            d_k,
            d_v,
            gqa_ratio,
            num_v_tiles,
            a_buf.stride(0),
            a_buf.stride(1),
            a_buf.stride(2),
            k_prep.stride(0),
            k_prep.stride(1),
            k_prep.stride(2),
            *value.stride(),
            stride_gcb,
            stride_gct,
            stride_gch,
            *beta.stride(),
            w_buf.stride(0),
            w_buf.stride(1),
            w_buf.stride(2),
            u_buf.stride(0),
            u_buf.stride(1),
            u_buf.stride(2),
            has_g=has_g,
            is_fp32=is_fp32,
            chunk_size=_CHUNK_SIZE,
            block_d=_WY_BLOCK_D,
            num_warps=4,
            num_stages=1,
        )

        # Stage 3: Sequential chunk state scan in FP32 registers -> chunk-initial H and V_new.
        gdn_chunk_state_scan_kernel[(batch * h_v, triton.cdiv(d_v, _SCAN_BLOCK_V))](
            k_prep,
            w_buf,
            u_buf,
            g_cum if has_g else None,
            state if has_state else None,
            state_indices if has_state_indices else None,
            h_buf,
            v_new_buf,
            seq_len,
            num_chunks,
            h_v,
            d_k,
            d_v,
            gqa_ratio,
            num_slots,
            k_prep.stride(0),
            k_prep.stride(1),
            k_prep.stride(2),
            w_buf.stride(0),
            w_buf.stride(1),
            w_buf.stride(2),
            u_buf.stride(0),
            u_buf.stride(1),
            u_buf.stride(2),
            stride_gcb,
            stride_gct,
            stride_gch,
            stride_sb,
            stride_sh,
            stride_sk,
            stride_sv,
            stride_si,
            h_buf.stride(0),
            h_buf.stride(1),
            h_buf.stride(2),
            v_new_buf.stride(0),
            v_new_buf.stride(1),
            v_new_buf.stride(2),
            has_g=has_g,
            has_state=has_state,
            has_state_indices=has_state_indices,
            commit_x=commit,
            is_fp32=is_fp32,
            has_k2=has_k2,
            chunk_size=_CHUNK_SIZE,
            block_v=_SCAN_BLOCK_V,
            num_warps=8,
            num_stages=1,
        )

        # Stage 4: Fully parallel tiled inter+intra chunk output.
        gdn_chunk_output_kernel[(batch * h_v, num_chunks, triton.cdiv(d_v, _OUT_BLOCK_V))](
            q_prep,
            k_prep,
            h_buf,
            v_new_buf,
            g_cum if has_g else None,
            output,
            seq_len,
            h_v,
            d_k,
            d_v,
            gqa_ratio,
            scale,
            q_prep.stride(0),
            q_prep.stride(1),
            q_prep.stride(2),
            k_prep.stride(0),
            k_prep.stride(1),
            k_prep.stride(2),
            h_buf.stride(0),
            h_buf.stride(1),
            h_buf.stride(2),
            v_new_buf.stride(0),
            v_new_buf.stride(1),
            v_new_buf.stride(2),
            stride_gcb,
            stride_gct,
            stride_gch,
            output.stride(0),
            output.stride(1),
            output.stride(2),
            has_g=has_g,
            is_fp32=is_fp32,
            chunk_size=_CHUNK_SIZE,
            block_k=_OUT_BLOCK_K,
            block_v=_OUT_BLOCK_V,
            num_warps=8,
            num_stages=1,
        )


def gated_delta_net_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    scale: float,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
) -> torch.Tensor:
    """Launch pure-Triton Gated DeltaNet kernels on ``query.device``."""
    batch, seq_len, _h_k, d_k = query.shape
    h_v = value.shape[2]
    d_v = value.shape[3]
    output = torch.empty((batch, seq_len, h_v, d_v), dtype=query.dtype, device=query.device)

    if batch == 0:
        return output
    has_state = state is not None and state.shape[0] > 0
    has_pending = pending_key is not None and pending_key.shape[1] > 0
    if seq_len == 0 and not (has_state and has_pending):
        return output

    # Keep indexed pending replay on the fused recurrent path so out-of-range guard
    # slots retain their replayed state in registers while skipping state writeback.
    if (
        seq_len < _CHUNK_MIN_SEQ_LEN
        or d_k > _CHUNK_MAX_DK
        or (has_pending and has_state and state_indices is not None)
    ):
        _launch_gdn_recurrent(
            query,
            key,
            value,
            g,
            beta,
            output,
            seq_len=seq_len,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            l2norm_eps=l2norm_eps,
            state=state,
            state_indices=state_indices,
            pending_key=pending_key,
            pending_value=pending_value,
            pending_g=pending_g,
            pending_beta=pending_beta,
            pending_len=pending_len,
            commit=commit,
        )
        return output

    chunk_state = state
    chunk_state_indices = state_indices
    chunk_commit = commit
    if has_pending:
        if has_state:
            _launch_gdn_recurrent(
                query,
                key,
                value,
                g,
                beta,
                output,
                seq_len=0,
                scale=scale,
                use_qk_l2norm=use_qk_l2norm,
                l2norm_eps=l2norm_eps,
                state=state,
                state_indices=state_indices,
                pending_key=pending_key,
                pending_value=pending_value,
                pending_g=pending_g,
                pending_beta=pending_beta,
                pending_len=pending_len,
                commit=True,
            )
        else:
            tmp_state = torch.zeros(
                (batch, h_v, d_k, d_v), dtype=torch.float32, device=query.device
            )
            _launch_gdn_recurrent(
                query,
                key,
                value,
                g,
                beta,
                output,
                seq_len=0,
                scale=scale,
                use_qk_l2norm=use_qk_l2norm,
                l2norm_eps=l2norm_eps,
                state=tmp_state,
                state_indices=None,
                pending_key=pending_key,
                pending_value=pending_value,
                pending_g=pending_g,
                pending_beta=pending_beta,
                pending_len=pending_len,
                commit=True,
            )
            chunk_state = tmp_state
            chunk_state_indices = None
            chunk_commit = False

    _launch_gdn_chunked(
        query,
        key,
        value,
        g,
        beta,
        output,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
        state=chunk_state,
        state_indices=chunk_state_indices,
        commit=chunk_commit,
    )
    return output


def can_launch_softplus_decay_gates(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return whether ``softplus_decay_gates_kernel`` can launch zero-copy for ``a`` and ``b``."""
    return a.shape[-1] > 0 and _collapse_outer_dims(a, b) is not None


def softplus_decay_gates_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused pure-Triton decay and update gate computation on ``a.device``."""
    collapsed = _collapse_outer_dims(a, b)
    assert collapsed is not None
    total_rows, is_2d_strided, n1, n2, sa0, sa1, sa2, sb0, sb1, sb2 = collapsed
    num_heads = int(a.shape[-1])
    g_out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    beta_out = torch.empty(b.shape, dtype=torch.float32, device=b.device)

    block_h = max(16, min(1024, triton.next_power_of_2(num_heads)))
    num_warps = 1 if block_h <= 64 else (2 if block_h <= 256 else 4)
    has_dt_bias = dt_bias is not None
    # Pass a_log as a non-None dummy pointer when dt_bias is None for Dynamo direct capture.
    dt_arg = dt_bias if dt_bias is not None else a_log
    sdt_bias = dt_bias.stride(0) if dt_bias is not None else 0

    with device_context(a.device):
        softplus_decay_gates_kernel[(total_rows, triton.cdiv(num_heads, block_h))](
            a,
            b,
            a_log,
            dt_arg,
            g_out,
            beta_out,
            num_heads,
            n1,
            n2,
            sa0,
            sa1,
            sa2,
            a.stride(-1),
            sb0,
            sb1,
            sb2,
            b.stride(-1),
            a_log.stride(0),
            sdt_bias,
            num_heads,
            is_2d_strided=is_2d_strided,
            has_dt_bias=has_dt_bias,
            block_h=block_h,
            num_warps=num_warps,
        )
    return g_out, beta_out


__all__ = [
    "can_launch_gdn_triton",
    "can_launch_softplus_decay_gates",
    "gated_delta_net_triton",
    "gdn_chunk_kkt_cumsum_kernel",
    "gdn_chunk_output_kernel",
    "gdn_chunk_solve_tril_kernel",
    "gdn_chunk_state_scan_kernel",
    "gdn_chunk_wy_kernel",
    "gdn_prepare_qk_kernel",
    "gdn_recurrent_kernel",
    "softplus_decay_gates_kernel",
    "softplus_decay_gates_triton",
]
