"""Pure-Triton kernels for Gated DeltaNet and fused softplus decay gates.

Implements two regimes behind ``gated_delta_net_triton``:

1. **Fused recurrent decode / MTP verify & pending-token replay** (``T < 16``,
   standalone pending commits, or ``D_k > 128``): single HBM load/store of the
   ``[D_k, D_v]`` state tile in FP32 registers with zero-copy strided QKV reads.
2. **Chunked WY parallel prefill** (``T >= 16`` and ``D_k <= 128``,
   ``chunk_size = 64``): blocked Q/K preparation into head-major contiguous
   scratch buffers, ``(I + A)^{-1}`` via batched 4x(16x16) forward substitution
   and exact FP32 16x16 block merges, single-CTA fused WY factors ``U``/``W``,
   sequential chunk state scan in FP32 registers, and fully parallel tiled
   inter+intra chunk output—all zero-spill across SM80/SM86/SM89/SM120/SM121,
   CDNA3, and RDNA4.

Also provides ``softplus_decay_gates_triton`` for single-launch fused computation
of ``g = -exp(a_log) * softplus(a + dt_bias)`` and ``beta = sigmoid(b)``.
"""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from .triton_norm import _collapse_outer_dims

_CHUNK_SIZE = 64
_CHUNK_MIN_SEQ_LEN = 16
_CHUNK_MAX_DK = 128
_RECURRENT_MAX_DK = 256


@dataclass(frozen=True, slots=True)
class _GdnChunkSchedule:
    """Target-aware launch schedule for chunked GDN prefill kernels."""

    prep_block_t: int
    prep_warps: int
    tril_warps: int
    wy_block_d: int
    wy_warps: int
    wy_stages: int
    scan_block_v: int
    scan_warps: int
    scan_stages: int
    out_pre_decay_q: bool
    out_block_k: int
    out_block_v: int
    out_warps: int
    out_stages: int


def _select_recurrent_schedule(target: AcceleratorTarget, block_k: int) -> tuple[int, int]:
    """Return ``(block_v, num_warps)`` for ``gdn_recurrent_kernel`` on ``target``."""
    if target.is_nvidia_cuda and target.cuda_capability_at_least(8, 0):
        if block_k <= 64:
            return 32, 2
        if block_k <= 128:
            # 16-wide FP32 V tiles (64B coalesced) double CTA parallelism across 82-170 SMs.
            return 16, 2
        return 16, 4
    return (16 if block_k > 128 else 32), 4


def _select_chunk_schedule(
    target: AcceleratorTarget,
    *,
    dtype: torch.dtype,
    block_k: int,
    d_v: int,
) -> _GdnChunkSchedule:
    """Resolve zero-spill chunked GDN prefill tiling, warps, and pipelining for ``target``."""
    is_fp32 = dtype is torch.float32
    is_bf16 = dtype is torch.bfloat16
    is_sm80_plus = target.is_nvidia_cuda and target.cuda_capability_at_least(8, 0)

    if is_sm80_plus:
        prep_block_t = 16
        prep_warps = 4
        tril_warps = 2
        wy_block_d = 64
        wy_warps = 4 if is_fp32 else 8
        wy_stages = 1
        if is_fp32:
            scan_block_v = 16
            scan_warps = 8
            scan_stages = 1
            out_pre_decay_q = False
            out_block_k = 64
            out_block_v = 32
            out_warps = 8
            out_stages = 1
        else:
            if block_k <= 64:
                scan_block_v = 32
                scan_warps = 4
                scan_stages = 2
            else:
                scan_block_v = 16
                scan_warps = 4
                # SM80 ptxas needs num_stages=2 to avoid register spills at block_k=128;
                # SM86/SM89/SM12x stay 0-spill and ~20% faster at num_stages=1 (higher occupancy).
                scan_stages = 2 if target.is_cuda_capability(8, 0) else 1
            if is_bf16:
                out_pre_decay_q = True
                out_block_k = 32
                out_block_v = 128 if d_v > 64 else 64
                out_warps = 8
                out_stages = 3
            else:
                out_pre_decay_q = False
                out_block_k = 32
                out_block_v = 64
                out_warps = 8
                out_stages = 2
    else:
        prep_block_t = 8
        prep_warps = 4
        tril_warps = 4
        wy_block_d = 64
        wy_warps = 4
        wy_stages = 1
        scan_block_v = 16
        scan_warps = 8
        scan_stages = 1
        out_pre_decay_q = is_bf16
        out_block_k = 64
        out_block_v = 64 if is_bf16 else 32
        out_warps = 8
        out_stages = 1

    return _GdnChunkSchedule(
        prep_block_t=prep_block_t,
        prep_warps=prep_warps,
        tril_warps=tril_warps,
        wy_block_d=wy_block_d,
        wy_warps=wy_warps,
        wy_stages=wy_stages,
        scan_block_v=scan_block_v,
        scan_warps=scan_warps,
        scan_stages=scan_stages,
        out_pre_decay_q=out_pre_decay_q,
        out_block_k=out_block_k,
        out_block_v=out_block_v,
        out_warps=out_warps,
        out_stages=out_stages,
    )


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
    k_val = tl.load(
        k_ptr
        + b * stride_kb
        + offs_t[:, None] * stride_kt
        + hk * stride_kh
        + offs_k[None, :] * stride_kd,
        mask=m2,
        other=0.0,
    ).to(tl.float32)
    if use_qk_l2norm:
        q_val = q_val * tl.rsqrt(tl.sum(q_val * q_val, axis=1) + l2norm_eps)[:, None]
        k_val = k_val * tl.rsqrt(tl.sum(k_val * k_val, axis=1) + l2norm_eps)[:, None]
    out_off = b * stride_ob + offs_t[:, None] * stride_ot + hk * stride_oh + offs_k[None, :]
    tl.store(q_out_ptr + out_off, q_val.to(q_out_ptr.dtype.element_ty), mask=m2)
    tl.store(k_out_ptr + out_off, k_val.to(k_out_ptr.dtype.element_ty), mask=m2)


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

    for v_start in range(0, d_v, block_d):
        offs_v = v_start + tl.arange(0, block_d).to(tl.int64)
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

    for c in range(num_chunks):
        tl.store(
            h_c + offs_k0[:, None] * stride_hk + offs_v[None, :],
            s0.to(h_ty),
            mask=s0_mask,
        )
        if has_k2:
            tl.store(
                h_c + offs_k1[:, None] * stride_hk + offs_v[None, :],
                s1.to(h_ty),
                mask=s1_mask,
            )

        rem_t = seq_len - c * chunk_size
        t_mask = offs_i < rem_t

        w0 = tl.load(
            w_c + offs_i[:, None] * stride_wt + offs_k0[None, :],
            mask=t_mask[:, None] & k0_mask[None, :],
            other=0.0,
        )
        ws = tl.dot(w0, s0, input_precision="ieee") if is_fp32 else tl.dot(w0, s0.to(dot_ty))
        if has_k2:
            w1 = tl.load(
                w_c + offs_i[:, None] * stride_wt + offs_k1[None, :],
                mask=t_mask[:, None] & k1_mask[None, :],
                other=0.0,
            )
            if is_fp32:
                ws = tl.dot(w1, s1, acc=ws, input_precision="ieee")
            else:
                ws = tl.dot(w1, s1.to(dot_ty), acc=ws)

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
        if is_fp32:
            s0 = tl.dot(tl.trans(k0), v_dot, acc=s0, input_precision="ieee")
        else:
            s0 = tl.dot(tl.trans(k0), v_dot, acc=s0)
        if has_k2:
            k1 = tl.load(
                k_c + offs_i[:, None] * stride_kt + offs_k1[None, :],
                mask=t_mask[:, None] & k1_mask[None, :],
                other=0.0,
            )
            if is_fp32:
                s1 = tl.dot(tl.trans(k1), v_dot, acc=s1, input_precision="ieee")
            else:
                s1 = tl.dot(tl.trans(k1), v_dot, acc=s1)

        w_c += w_step
        k_c += k_step
        u_c += u_step
        vn_c += vn_step
        h_c += stride_hc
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

    # With pre_decay_q=True (BF16), finish intra-chunk attn @ V_new before loading H so
    # qk/attn die first and block_v=128 fits zero-spill; with pre_decay_q=False (FP16/FP32),
    # multiply exp(G) in FP32 after Q @ H to avoid subnormal underflow on strong decay.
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
        if not pre_decay_q:
            h_k = tl.load(
                h_ptr
                + bh * stride_hbh
                + c * stride_hc
                + offs_k[:, None] * stride_hk
                + offs_v[None, :],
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
        g_exp = tl.exp(g_chunk)[:, None]
        if not pre_decay_q:
            inter = inter * g_exp
        g_diff = tl.where(causal_mask, g_chunk[:, None] - g_chunk[None, :], 0.0)
        attn = tl.where(causal_mask, qk * tl.exp(g_diff), 0.0)
    else:
        g_exp = tl.zeros([chunk_size, 1], dtype=tl.float32)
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
    if pre_decay_q:
        if is_fp32:
            out = tl.dot(attn, v_new, input_precision="ieee")
        else:
            out = tl.dot(attn.to(dot_ty), v_new)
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
            if has_g:
                q_k = (
                    (q_k.to(tl.float32) * g_exp)
                    if is_fp32
                    else (q_k.to(tl.float32) * g_exp).to(dot_ty)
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
            if is_fp32:
                out = tl.dot(q_k, h_k, acc=out, input_precision="ieee")
            else:
                out = tl.dot(q_k, h_k, acc=out)
    elif is_fp32:
        out = tl.dot(attn, v_new, acc=inter, input_precision="ieee")
    else:
        out = tl.dot(attn.to(dot_ty), v_new, acc=inter)
    out = out * scale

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
    block_v, num_warps = _select_recurrent_schedule(
        AcceleratorTarget.from_device(query.device), block_k
    )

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
    scan_has_k2 = is_fp32 and d_k > 64
    scan_slice_k = 64 if scan_has_k2 else block_k
    sched = _select_chunk_schedule(
        AcceleratorTarget.from_device(device),
        dtype=dtype,
        block_k=block_k,
        d_v=d_v,
    )

    # Head-major [B, H, T, D] / [B, H, T] scratch views keep every 64-token chunk contiguous.
    q_prep = torch.empty((batch, h_k, seq_len, d_k), dtype=dtype, device=device).transpose(1, 2)
    k_prep = torch.empty((batch, h_k, seq_len, d_k), dtype=dtype, device=device).transpose(1, 2)
    g_cum = (
        torch.empty((batch, h_v, seq_len), dtype=torch.float32, device=device).transpose(1, 2)
        if has_g
        else None
    )
    a_buf = torch.empty(
        (batch * h_v, num_chunks, _CHUNK_SIZE, _CHUNK_SIZE),
        dtype=torch.float32,
        device=device,
    )
    t_buf = torch.empty(
        (batch * h_v, num_chunks, _CHUNK_SIZE, _CHUNK_SIZE),
        dtype=dtype,
        device=device,
    )
    w_buf = torch.empty((batch, h_v, seq_len, d_k), dtype=dtype, device=device).transpose(1, 2)
    u_buf = torch.empty((batch, h_v, seq_len, d_v), dtype=dtype, device=device).transpose(1, 2)
    h_buf = torch.empty((batch * h_v, num_chunks, d_k, d_v), dtype=dtype, device=device)
    v_new_buf = torch.empty((batch, h_v, seq_len, d_v), dtype=dtype, device=device).transpose(1, 2)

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

    with device_context(device):
        # Stage 0: Coalesce and optionally L2-normalize Q and K once across H_k heads.
        gdn_prepare_qk_kernel[(batch * h_k, triton.cdiv(seq_len, sched.prep_block_t))](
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
            block_t=sched.prep_block_t,
            block_k=block_k,
            num_warps=sched.prep_warps,
        )

        # Stage 1A + 1B: Chunk cumsum G, strictly lower A, and 64x64 T = (I + A)^{-1}.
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
            t_buf,
            a_buf.stride(0),
            a_buf.stride(1),
            a_buf.stride(2),
            t_buf.stride(0),
            t_buf.stride(1),
            t_buf.stride(2),
            num_warps=sched.tril_warps,
        )

        # Stage 2: Single-CTA fused WY factors U and W (reads T and beta once per chunk).
        gdn_chunk_wy_kernel[(batch * h_v, num_chunks)](
            t_buf,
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
            t_buf.stride(0),
            t_buf.stride(1),
            t_buf.stride(2),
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
            block_d=sched.wy_block_d,
            num_warps=sched.wy_warps,
            num_stages=sched.wy_stages,
        )

        # Stage 3: Sequential chunk state scan in FP32 registers -> chunk-initial H and V_new.
        gdn_chunk_state_scan_kernel[(batch * h_v, triton.cdiv(d_v, sched.scan_block_v))](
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
            has_k2=scan_has_k2,
            chunk_size=_CHUNK_SIZE,
            slice_k=scan_slice_k,
            block_v=sched.scan_block_v,
            num_warps=sched.scan_warps,
            num_stages=sched.scan_stages,
        )

        # Stage 4: Fully parallel tiled inter+intra chunk output.
        gdn_chunk_output_kernel[(batch * h_v, num_chunks, triton.cdiv(d_v, sched.out_block_v))](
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
            pre_decay_q=sched.out_pre_decay_q,
            chunk_size=_CHUNK_SIZE,
            block_k=sched.out_block_k,
            block_v=sched.out_block_v,
            num_warps=sched.out_warps,
            num_stages=sched.out_stages,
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
