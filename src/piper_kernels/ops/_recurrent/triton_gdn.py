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

from piper_kernels._rms_norm import NormGateType, rms_norm_reference
from piper_kernels._rms_norm.triton import (
    _collapse_outer_dims,
    can_launch_rms_norm,
    rms_norm_triton,
)
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from ._amd import policy as _amd_policy
from ._nvidia import policy as _nvidia_policy
from ._schedule import GdnChunkSchedule, GdnRecurrentSchedule
from .reference import ConvActivation
from .triton_conv1d import _ring_wrap, causal_conv1d_triton

_CHUNK_SIZE = 64
_CHUNK_MIN_SEQ_LEN = 16
_CHUNK_MAX_DK = 128
_RECURRENT_MAX_DK = 256
_FUSED_CONV_SHIFTREG_MAX_K = 4
_FUSED_CONV_STATIC_MAX_K = 8


def _select_recurrent_schedule(
    target: AcceleratorTarget,
    block_k: int,
    *,
    d_v: int = 0,
    has_rms_norm: bool = False,
    conv_general: bool = False,
) -> GdnRecurrentSchedule:
    """Return the launch schedule for ``gdn_recurrent_kernel`` on ``target``."""
    if _nvidia_policy.supports_target(target):
        return _nvidia_policy.select_gdn_recurrent_schedule(
            target, block_k, d_v=d_v, has_rms_norm=has_rms_norm, conv_general=conv_general
        )
    if _amd_policy.supports_target(target):
        return _amd_policy.select_gdn_recurrent_schedule(
            target, block_k, d_v=d_v, has_rms_norm=has_rms_norm, conv_general=conv_general
        )
    if has_rms_norm and block_k <= 64 and 0 < d_v <= 64:
        full_v = max(16, triton.next_power_of_2(d_v))
        return GdnRecurrentSchedule(block_v=full_v, num_warps=8 if full_v > 32 else 4)
    return GdnRecurrentSchedule(block_v=16 if block_k > 128 else 32, num_warps=4)


def _select_chunk_schedule(
    target: AcceleratorTarget,
    *,
    dtype: torch.dtype,
    block_k: int,
    d_v: int,
) -> GdnChunkSchedule:
    """Resolve zero-spill chunked GDN prefill tiling, warps, and pipelining for ``target``."""
    if _nvidia_policy.supports_target(target):
        return _nvidia_policy.select_gdn_chunk_schedule(
            target, dtype=dtype, block_k=block_k, d_v=d_v
        )
    if _amd_policy.supports_target(target):
        return _amd_policy.select_gdn_chunk_schedule(target, dtype=dtype, block_k=block_k, d_v=d_v)
    is_bf16 = dtype is torch.bfloat16
    return GdnChunkSchedule(
        tril_warps=4,
        wy_warps=4,
        out_pre_decay_q=is_bf16,
        out_block_v=64 if is_bf16 else 32,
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
def _softplus_decay_f32(a_val, b_val, a_log_val, dt_val, has_dt_bias: tl.constexpr):
    """Compute exact FP32 ``g = -exp(a_log) * softplus(a + dt_bias)`` and ``beta = sigmoid(b)``."""
    if has_dt_bias:
        a_val = a_val + dt_val
    safe_a = tl.where(a_val > 20.0, 0.0, a_val)
    exp_a = tl.exp(safe_a)
    # Higham cancellation-free log1p(exp_a): exact across the entire FP32 negative tail.
    one_plus = 1.0 + exp_a
    log1p_exp = tl.where(one_plus == 1.0, exp_a, exp_a * (tl.log(one_plus) / (one_plus - 1.0)))
    softplus_a = tl.where(a_val > 20.0, a_val, log1p_exp)
    return -tl.exp(a_log_val) * softplus_a, tl.sigmoid(b_val)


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
def _gdn_norm_and_store_out(
    o_val,
    z_head_ptr,
    o_head_ptr,
    t,
    d_v,
    offs_v,
    v_mask,
    nw_val,
    norm_eps,
    stride_zt,
    stride_zd,
    stride_ot,
    stride_od,
    fuse_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_gate: tl.constexpr,
    norm_gate_silu: tl.constexpr,
    block_v: tl.constexpr,
):
    """Apply optional fused per-head RMSNorm + gate and store one output slice."""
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
        o_head_ptr + t * stride_ot + offs_v * stride_od,
        o_val.to(o_head_ptr.dtype.element_ty),
        mask=v_mask,
    )


@triton.jit
def _gdn_finish_step_and_store(
    s_tile,
    q_val,
    k_val,
    v_val,
    g_head_ptr,
    b_head_ptr,
    z_head_ptr,
    o_head_ptr,
    t,
    d_v,
    offs_v,
    v_mask,
    a_log_val,
    dt_val,
    nw_val,
    scale,
    l2norm_eps,
    norm_eps,
    stride_gt,
    stride_bt,
    stride_zt,
    stride_zd,
    stride_ot,
    stride_od,
    has_g: tl.constexpr,
    fuse_softplus: tl.constexpr,
    has_dt_bias: tl.constexpr,
    use_qk_l2norm: tl.constexpr,
    fuse_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_gate: tl.constexpr,
    norm_gate_silu: tl.constexpr,
    block_v: tl.constexpr,
):
    """Apply L2-norm, softplus gates, one GDN step, optional RMSNorm+gate, and store output."""
    if use_qk_l2norm:
        q_val = _l2_normalize_1d(q_val, l2norm_eps)
        k_val = _l2_normalize_1d(k_val, l2norm_eps)
    q_val = q_val * scale
    b_val = tl.load(b_head_ptr + t * stride_bt).to(tl.float32)
    g_val = tl.load(g_head_ptr + t * stride_gt).to(tl.float32) if has_g else 0.0
    if fuse_softplus:
        g_val, b_val = _softplus_decay_f32(g_val, b_val, a_log_val, dt_val, has_dt_bias=has_dt_bias)
    s_tile = _gdn_recurrent_step(s_tile, k_val, v_val, g_val, b_val, has_g=has_g)
    o_val = tl.sum(s_tile * q_val[:, None], axis=0)
    _gdn_norm_and_store_out(
        o_val,
        z_head_ptr,
        o_head_ptr,
        t,
        d_v,
        offs_v,
        v_mask,
        nw_val,
        norm_eps,
        stride_zt,
        stride_zd,
        stride_ot,
        stride_od,
        fuse_norm=fuse_norm,
        has_norm_weight=has_norm_weight,
        has_norm_gate=has_norm_gate,
        norm_gate_silu=norm_gate_silu,
        block_v=block_v,
    )
    return s_tile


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
        h0 = z
    if has_conv_state and kernel_size >= 3:
        r1 = _ring_wrap(ring_pos - 2, ring_size, pow2_ring=pow2_ring)
        h1 = tl.load(cs_base + r1 * stride_cst + offs_c, mask=c_mask & c_valid, other=0.0)
    else:
        h1 = z
    if has_conv_state and kernel_size >= 2:
        r2 = _ring_wrap(ring_pos - 1, ring_size, pow2_ring=pow2_ring)
        h2 = tl.load(cs_base + r2 * stride_cst + offs_c, mask=c_mask & c_valid, other=0.0)
    else:
        h2 = z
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
def _store_conv_shift(
    cs_base,
    ch_base,
    offs_d,
    c_mask,
    c_valid,
    write_mask,
    ring_pos,
    seq_len,
    ring_size,
    stride_cst,
    h0,
    h1,
    h2,
    pow2_ring: tl.constexpr,
    kernel_size: tl.constexpr,
):
    """Commit final ``min(seq_len, kernel_size - 1)`` tokens from shift registers to the ring."""
    offs_c = ch_base + offs_d
    m = c_mask & c_valid & write_mask
    if kernel_size >= 2:  # noqa: SIM102 - keep constexpr guard outer for Triton IR specialization
        if seq_len >= 1:
            idx = _ring_wrap(ring_pos + seq_len - 1, ring_size, pow2_ring=pow2_ring)
            tl.store(cs_base + idx * stride_cst + offs_c, h2, mask=m)
    if kernel_size >= 3:  # noqa: SIM102
        if seq_len >= 2:
            idx = _ring_wrap(ring_pos + seq_len - 2, ring_size, pow2_ring=pow2_ring)
            tl.store(cs_base + idx * stride_cst + offs_c, h1, mask=m)
    if kernel_size >= 4:  # noqa: SIM102
        if seq_len >= 3:
            idx = _ring_wrap(ring_pos + seq_len - 3, ring_size, pow2_ring=pow2_ring)
            tl.store(cs_base + idx * stride_cst + offs_c, h0, mask=m)


@triton.jit
def _conv1d_step_general(
    x_head_ptr,
    t,
    seq_len,
    offs_d,
    stride_xt,
    stride_xd,
    ch_base,
    c_mask,
    cw_ptr,
    cb_ptr,
    cs_base,
    c_valid,
    write_mask,
    ring_pos,
    ring_size,
    dilation,
    state_len,
    stride_wc,
    stride_wk,
    stride_cb,
    stride_cst,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    has_conv_state: tl.constexpr,
    commit_conv: tl.constexpr,
    pow2_ring: tl.constexpr,
    xd_contiguous: tl.constexpr,
    kernel_size: tl.constexpr,
):
    """Low-register ring conv1d step for general ``K <= 8``, ``dilation >= 1``, or wide-V tiles."""
    # Use a runtime tap range so MLIR LICM cannot hoist K separate 64-bit weight pointer vectors
    # across the outer seq_len recurrence loop.
    offs_c = ch_base + offs_d
    d_off = offs_d if xd_contiguous else offs_d * stride_xd
    x_raw = tl.load(x_head_ptr + t * stride_xt + d_off, mask=c_mask, other=0.0)
    x_f32 = x_raw.to(tl.float32)
    w_last = tl.load(
        (cw_ptr + (kernel_size - 1) * stride_wk) + offs_c * stride_wc, mask=c_mask, other=0.0
    ).to(tl.float32)
    acc = w_last * x_f32
    if has_bias:
        acc += tl.load(cb_ptr + offs_c * stride_cb, mask=c_mask, other=0.0).to(tl.float32)
    for tap in range(kernel_size - 1):
        src_t = t - (kernel_size - 1 - tap) * dilation
        if xd_contiguous and has_conv_state:
            in_x = src_t >= 0
            r_idx = _ring_wrap(ring_pos + src_t, ring_size, pow2_ring=pow2_ring)
            tap_base = (
                x_head_ptr + src_t * stride_xt if in_x else cs_base + r_idx * stride_cst + ch_base
            )
            tok = tl.load(tap_base + offs_d, mask=c_mask & (in_x | c_valid), other=0.0).to(
                tl.float32
            )
        elif src_t >= 0:
            tok = tl.load(x_head_ptr + src_t * stride_xt + d_off, mask=c_mask, other=0.0).to(
                tl.float32
            )
        elif has_conv_state:
            r_idx = _ring_wrap(ring_pos + src_t, ring_size, pow2_ring=pow2_ring)
            tok = tl.load(
                cs_base + r_idx * stride_cst + offs_c, mask=c_mask & c_valid, other=0.0
            ).to(tl.float32)
        else:
            tok = tl.zeros_like(x_f32)
        w_t = tl.load((cw_ptr + tap * stride_wk) + offs_c * stride_wc, mask=c_mask, other=0.0).to(
            tl.float32
        )
        acc += w_t * tok
    if apply_silu:
        acc = acc * tl.sigmoid(acc)
    if has_conv_state and commit_conv:
        should_write = (t >= seq_len - state_len) & c_valid & write_mask
        w_idx = _ring_wrap(ring_pos + t, ring_size, pow2_ring=pow2_ring)
        tl.store(cs_base + w_idx * stride_cst + offs_c, x_raw, mask=c_mask & should_write)
    return acc.to(x_raw.dtype).to(tl.float32)


@triton.jit(do_not_specialize=("seq_len",))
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
    dilation,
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
    stride_od,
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
    use_conv_shiftreg: tl.constexpr,
    has_conv_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    has_conv_state: tl.constexpr,
    pow2_ring: tl.constexpr,
    commit_conv: tl.constexpr,
    xd_contiguous: tl.constexpr,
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
        a_log_val = tl.load(a_log_ptr + hv * stride_alog).to(tl.float32)
        dt_val = tl.load(dt_bias_ptr + hv * stride_dt).to(tl.float32) if has_dt_bias else 0.0
    else:
        a_log_val = 0.0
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
        state_len = (kernel_size - 1) * dilation
    else:
        ring_pos = tl.full((), 0, dtype=tl.int64)
        cs_base = q_ptr
        is_qk_owner = False
        q_ch_base = 0
        k_ch_base = 0
        v_ch_base = 0
        state_len = 0

    if has_conv and use_conv_shiftreg:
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
            if fuse_softplus:
                pg_val, pb_val = _softplus_decay_f32(
                    pg_val, pb_val, a_log_val, dt_val, has_dt_bias=has_dt_bias
                )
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
        if has_conv and (not use_conv_shiftreg):
            # Evaluate K & V and update s_tile before materializing Q so Q's conv live range
            # never overlaps K/V under wide-V (fused-norm / RDNA4) or general K <= 8 taps.
            k_val = _conv1d_step_general(
                k_head_ptr,
                t,
                seq_len,
                offs_k,
                stride_kt,
                stride_kd,
                k_ch_base,
                k_mask,
                cw_ptr,
                cb_ptr,
                cs_base,
                c_valid,
                is_qk_owner,
                ring_pos,
                ring_size,
                dilation,
                state_len,
                stride_wc,
                stride_wk,
                stride_cb,
                stride_cst,
                has_bias=has_conv_bias,
                apply_silu=apply_silu,
                has_conv_state=has_conv_state,
                commit_conv=commit_conv,
                pow2_ring=pow2_ring,
                xd_contiguous=xd_contiguous,
                kernel_size=kernel_size,
            )
            v_val = _conv1d_step_general(
                v_head_ptr,
                t,
                seq_len,
                offs_v,
                stride_vt,
                stride_vd,
                v_ch_base,
                v_mask,
                cw_ptr,
                cb_ptr,
                cs_base,
                c_valid,
                True,
                ring_pos,
                ring_size,
                dilation,
                state_len,
                stride_wc,
                stride_wk,
                stride_cb,
                stride_cst,
                has_bias=has_conv_bias,
                apply_silu=apply_silu,
                has_conv_state=has_conv_state,
                commit_conv=commit_conv,
                pow2_ring=pow2_ring,
                xd_contiguous=xd_contiguous,
                kernel_size=kernel_size,
            )
            if use_qk_l2norm:
                k_val = _l2_normalize_1d(k_val, l2norm_eps)
            b_val = tl.load(b_head_ptr + t * stride_bt).to(tl.float32)
            g_val = tl.load(g_head_ptr + t * stride_gt).to(tl.float32) if has_g else 0.0
            if fuse_softplus:
                g_val, b_val = _softplus_decay_f32(
                    g_val, b_val, a_log_val, dt_val, has_dt_bias=has_dt_bias
                )
            s_tile = _gdn_recurrent_step(s_tile, k_val, v_val, g_val, b_val, has_g=has_g)
            q_val = _conv1d_step_general(
                q_head_ptr,
                t,
                seq_len,
                offs_k,
                stride_qt,
                stride_qd,
                q_ch_base,
                k_mask,
                cw_ptr,
                cb_ptr,
                cs_base,
                c_valid,
                is_qk_owner,
                ring_pos,
                ring_size,
                dilation,
                state_len,
                stride_wc,
                stride_wk,
                stride_cb,
                stride_cst,
                has_bias=has_conv_bias,
                apply_silu=apply_silu,
                has_conv_state=has_conv_state,
                commit_conv=commit_conv,
                pow2_ring=pow2_ring,
                xd_contiguous=xd_contiguous,
                kernel_size=kernel_size,
            )
            if use_qk_l2norm:
                q_val = _l2_normalize_1d(q_val, l2norm_eps)
            q_val = q_val * scale
            o_val = tl.sum(s_tile * q_val[:, None], axis=0)
            _gdn_norm_and_store_out(
                o_val,
                z_head_ptr,
                o_head_ptr,
                t,
                d_v,
                offs_v,
                v_mask,
                nw_val,
                norm_eps,
                stride_zt,
                stride_zd,
                stride_ot,
                stride_od,
                fuse_norm=fuse_norm,
                has_norm_weight=has_norm_weight,
                has_norm_gate=has_norm_gate,
                norm_gate_silu=norm_gate_silu,
                block_v=block_v,
            )
        else:
            if has_conv:
                qx = tl.load(
                    q_head_ptr + t * stride_qt + offs_k * stride_qd, mask=k_mask, other=0.0
                )
                kx = tl.load(
                    k_head_ptr + t * stride_kt + offs_k * stride_kd, mask=k_mask, other=0.0
                )
                vx = tl.load(
                    v_head_ptr + t * stride_vt + offs_v * stride_vd, mask=v_mask, other=0.0
                )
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
                q_val = tl.load(
                    q_head_ptr + t * stride_qt + offs_k * stride_qd, mask=k_mask, other=0.0
                ).to(tl.float32)
                k_val = tl.load(
                    k_head_ptr + t * stride_kt + offs_k * stride_kd, mask=k_mask, other=0.0
                ).to(tl.float32)
                v_val = tl.load(
                    v_head_ptr + t * stride_vt + offs_v * stride_vd, mask=v_mask, other=0.0
                ).to(tl.float32)
            s_tile = _gdn_finish_step_and_store(
                s_tile,
                q_val,
                k_val,
                v_val,
                g_head_ptr,
                b_head_ptr,
                z_head_ptr,
                o_head_ptr,
                t,
                d_v,
                offs_v,
                v_mask,
                a_log_val,
                dt_val,
                nw_val,
                scale,
                l2norm_eps,
                norm_eps,
                stride_gt,
                stride_bt,
                stride_zt,
                stride_zd,
                stride_ot,
                stride_od,
                has_g=has_g,
                fuse_softplus=fuse_softplus,
                has_dt_bias=has_dt_bias,
                use_qk_l2norm=use_qk_l2norm,
                fuse_norm=fuse_norm,
                has_norm_weight=has_norm_weight,
                has_norm_gate=has_norm_gate,
                norm_gate_silu=norm_gate_silu,
                block_v=block_v,
            )

    if has_conv and use_conv_shiftreg and has_conv_state and commit_conv:
        _store_conv_shift(
            cs_base,
            q_ch_base,
            offs_k,
            k_mask,
            c_valid,
            is_qk_owner,
            ring_pos,
            seq_len,
            ring_size,
            stride_cst,
            qh0,
            qh1,
            qh2,
            pow2_ring=pow2_ring,
            kernel_size=kernel_size,
        )
        _store_conv_shift(
            cs_base,
            k_ch_base,
            offs_k,
            k_mask,
            c_valid,
            is_qk_owner,
            ring_pos,
            seq_len,
            ring_size,
            stride_cst,
            kh0,
            kh1,
            kh2,
            pow2_ring=pow2_ring,
            kernel_size=kernel_size,
        )
        _store_conv_shift(
            cs_base,
            v_ch_base,
            offs_v,
            v_mask,
            c_valid,
            True,
            ring_pos,
            seq_len,
            ring_size,
            stride_cst,
            vh0,
            vh1,
            vh2,
            pow2_ring=pow2_ring,
            kernel_size=kernel_size,
        )

    if has_state and commit_x:
        did_step = (seq_len > 0) | (p_len > 0) if (has_pending and not has_conv) else (seq_len > 0)
        if s_valid & did_step:
            state_base = state_ptr + s_slot * stride_sb + hv * stride_sh
            tl.store(
                state_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                s_tile.to(state_ptr.dtype.element_ty),
                mask=sv_mask,
            )


@triton.jit
def _commit_head_ring_tokens(
    src_base,
    cs_base,
    ch_base,
    offs_d,
    mask,
    stride_xt,
    stride_xd,
    stride_cst,
    ring_pos,
    ring_size,
    start_t,
    k_write,
    pow2_ring: tl.constexpr,
):
    for s in range(k_write):
        t = start_t + s
        val = tl.load(src_base + t * stride_xt + offs_d * stride_xd, mask=mask, other=0.0)
        dst_idx = _ring_wrap(ring_pos + t, ring_size, pow2_ring=pow2_ring)
        tl.store(cs_base + dst_idx * stride_cst + ch_base + offs_d, val, mask=mask)


@triton.jit(do_not_specialize=("seq_len",))
def gdn_conv_ring_commit_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    cs_ptr,
    cpos_ptr,
    state_idx_ptr,
    seq_len,
    h_k,
    d_k,
    d_v,
    num_conv_slots,
    ring_size,
    state_len,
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
    stride_csb,
    stride_cst,
    stride_cp,
    stride_si,
    pow2_ring: tl.constexpr,
    has_state_indices: tl.constexpr,
    block_d: tl.constexpr,
):
    """Commit the final ``min(seq_len, state_len)`` Q/K/V tokens into a tight ring conv_state.

    Used only when ``commit=True``, ``seq_len > 1``, multiple GDN CTAs share a Q/K head, and
    ``ring_size < state_len + seq_len`` so write slots would otherwise overlap read slots.
    """
    b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)
    if has_state_indices:
        slot = tl.load(state_idx_ptr + b * stride_si).to(tl.int64)
        if slot < 0 or slot >= num_conv_slots:
            return
    else:
        slot = b

    ring_pos = tl.load(cpos_ptr + b * stride_cp).to(tl.int64)
    offs_d = pid_d * block_d + tl.arange(0, block_d)
    qk_dim = h_k.to(tl.int64) * d_k
    k_write = tl.minimum(seq_len, state_len)
    start_t = seq_len - k_write
    cs_base = cs_ptr + slot * stride_csb

    if pid_h < h_k:
        _commit_head_ring_tokens(
            q_ptr + b * stride_qb + pid_h * stride_qh,
            cs_base,
            pid_h * d_k,
            offs_d,
            offs_d < d_k,
            stride_qt,
            stride_qd,
            stride_cst,
            ring_pos,
            ring_size,
            start_t,
            k_write,
            pow2_ring=pow2_ring,
        )
    elif pid_h < 2 * h_k:
        h = pid_h - h_k
        _commit_head_ring_tokens(
            k_ptr + b * stride_kb + h * stride_kh,
            cs_base,
            qk_dim + h * d_k,
            offs_d,
            offs_d < d_k,
            stride_kt,
            stride_kd,
            stride_cst,
            ring_pos,
            ring_size,
            start_t,
            k_write,
            pow2_ring=pow2_ring,
        )
    else:
        h = pid_h - 2 * h_k
        _commit_head_ring_tokens(
            v_ptr + b * stride_vb + h * stride_vh,
            cs_base,
            2 * qk_dim + h * d_v,
            offs_d,
            offs_d < d_v,
            stride_vt,
            stride_vd,
            stride_cst,
            ring_pos,
            ring_size,
            start_t,
            k_write,
            pow2_ring=pow2_ring,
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
    a_log_ptr,
    dt_bias_ptr,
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
    stride_alog,
    stride_dt,
    stride_gcb,
    stride_gct,
    stride_gch,
    stride_abh,
    stride_ac,
    stride_ar,
    has_g: tl.constexpr,
    fuse_softplus: tl.constexpr,
    has_dt_bias: tl.constexpr,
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
        if fuse_softplus:
            a_log_val = tl.load(a_log_ptr + hv * stride_alog).to(tl.float32)
            dt_val = tl.load(dt_bias_ptr + hv * stride_dt).to(tl.float32) if has_dt_bias else 0.0
            g_val, beta_val = _softplus_decay_f32(
                g_val, beta_val, a_log_val, dt_val, has_dt_bias=has_dt_bias
            )
            g_val = tl.where(t_mask, g_val, 0.0)
            beta_val = tl.where(t_mask, beta_val, 0.0)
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
    if fuse_softplus:
        beta_val = tl.where(t_mask, tl.sigmoid(beta_val), 0.0)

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
    nw_ptr,
    z_ptr,
    o_ptr,
    seq_len,
    h_v,
    d_k,
    d_v,
    gqa_ratio,
    scale,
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
    stride_nwh,
    stride_nw,
    stride_zb,
    stride_zt,
    stride_zh,
    stride_zd,
    stride_ob,
    stride_ot,
    stride_oh,
    has_g: tl.constexpr,
    fuse_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_gate: tl.constexpr,
    norm_gate_silu: tl.constexpr,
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
        )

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
    dt_val = (
        tl.load(dt_bias_ptr + offs_h * sdt_bias, mask=h_mask, other=0.0).to(tl.float32)
        if has_dt_bias
        else 0.0
    )
    g_val, beta_val = _softplus_decay_f32(a_val, b_val, a_log_val, dt_val, has_dt_bias=has_dt_bias)

    tl.store(g_ptr + out_row_off + offs_h, g_val, mask=h_mask)
    tl.store(beta_ptr + out_row_off + offs_h, beta_val, mask=h_mask)


def can_launch_gdn_triton(d_k: int) -> bool:
    """Return whether ``gated_delta_net_triton`` supports ``d_k`` on GPU."""
    return 1 <= d_k <= _RECURRENT_MAX_DK


@dataclass(frozen=True, slots=True)
class _GdnOutNorm:
    """Bundled output per-head RMSNorm + optional gate parameters for GDN launchers."""

    weight: torch.Tensor | None
    eps: float
    weight_offset: float
    gate: torch.Tensor | None
    gate_type: NormGateType


def _norm_weight_strides(norm_weight: torch.Tensor | None) -> tuple[int, int]:
    if norm_weight is None:
        return 0, 0
    if norm_weight.ndim == 2:
        return norm_weight.stride(0), norm_weight.stride(1)
    return 0, norm_weight.stride(0)


type _UnpackedOutNorm = tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    float,
    float,
    bool,
    bool,
    bool,
    int,
    int,
    int,
    int,
    int,
    int,
]


def _unpack_out_norm(out_norm: _GdnOutNorm | None, *, fuse_norm: bool) -> _UnpackedOutNorm:
    if not fuse_norm or out_norm is None:
        return None, None, 1e-6, 0.0, False, False, True, 0, 0, 0, 0, 0, 0
    nw = out_norm.weight
    ng = out_norm.gate
    stride_nwh, stride_nw = _norm_weight_strides(nw)
    stride_zb, stride_zt, stride_zh, stride_zd = ng.stride() if ng is not None else (0, 0, 0, 0)
    return (
        nw,
        ng,
        out_norm.eps,
        out_norm.weight_offset,
        nw is not None,
        ng is not None,
        out_norm.gate_type == "silu",
        stride_nwh,
        stride_nw,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zd,
    )


def _apply_out_norm_fallback(
    raw_output: torch.Tensor,
    out_norm: _GdnOutNorm,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Apply FP32 output RMSNorm + optional gate before casting to ``output_dtype``."""
    gate = out_norm.gate
    if (gate is None or gate.stride(-1) == 1) and can_launch_rms_norm(raw_output, gate, None):
        output = torch.empty(raw_output.shape, dtype=output_dtype, device=raw_output.device)
        return rms_norm_triton(
            raw_output,
            out_norm.weight,
            gate=gate,
            gate_type=out_norm.gate_type,
            eps=out_norm.eps,
            weight_offset=out_norm.weight_offset,
            out=output,
        )
    return rms_norm_reference(
        raw_output,
        out_norm.weight,
        gate=gate,
        gate_type=out_norm.gate_type,
        eps=out_norm.eps,
        weight_offset=out_norm.weight_offset,
    ).to(output_dtype)


def _prepare_recurrent_launch(
    query: torch.Tensor,
    *,
    seq_len: int,
    h_v: int,
    d_v: int,
    out_norm: _GdnOutNorm | None,
    conv_general: bool,
) -> tuple[int, GdnRecurrentSchedule, bool, torch.Tensor, _UnpackedOutNorm]:
    """Resolve recurrent schedule, output tensor, and unpacked RMSNorm launch arguments."""
    batch, _, _h_k, d_k = query.shape
    want_norm = out_norm is not None and seq_len > 0
    block_k = max(16, triton.next_power_of_2(d_k))
    rec_sched = _select_recurrent_schedule(
        AcceleratorTarget.from_device(query.device),
        block_k,
        d_v=d_v,
        has_rms_norm=want_norm,
        conv_general=conv_general,
    )
    fuse_norm = want_norm and rec_sched.block_v >= d_v
    # Preserve FP32 activations until post-pass RMSNorm runs when V is split across CTAs.
    out_dtype = query.dtype if (not want_norm or fuse_norm) else torch.float32
    output = torch.empty((batch, seq_len, h_v, d_v), dtype=out_dtype, device=query.device)
    norm_args = _unpack_out_norm(out_norm, fuse_norm=fuse_norm)
    return block_k, rec_sched, fuse_norm, output, norm_args


def _launch_gdn_recurrent(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    seq_len: int,
    scale: float,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    out_norm: _GdnOutNorm | None,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: ConvActivation = "silu",
) -> tuple[torch.Tensor, bool]:
    batch, _, h_k, d_k = query.shape
    h_v = value.shape[2]
    d_v = value.shape[3]
    gqa_ratio = h_v // h_k

    has_g = g is not None
    fuse_softplus = a_log is not None
    has_dt_bias = fuse_softplus and dt_bias is not None
    has_state = state is not None and state.shape[0] > 0
    has_conv = conv_weight is not None
    kernel_size = conv_weight.shape[1] if conv_weight is not None else 1
    state_len = (kernel_size - 1) * conv_dilation if has_conv else 0
    has_conv_bias = has_conv and conv_bias is not None
    apply_silu = has_conv and conv_activation == "silu"
    has_conv_state = (
        has_conv and conv_state is not None and state_len > 0 and conv_state.shape[0] > 0
    )
    has_state_indices = (has_state or has_conv_state) and state_indices is not None
    has_pending = (not has_conv) and pending_key is not None and pending_key.shape[1] > 0
    conv_general = has_conv and (conv_dilation > 1 or kernel_size > _FUSED_CONV_SHIFTREG_MAX_K)

    block_k, rec_sched, fuse_norm, output, norm_args = _prepare_recurrent_launch(
        query, seq_len=seq_len, h_v=h_v, d_v=d_v, out_norm=out_norm, conv_general=conv_general
    )
    block_v = rec_sched.block_v
    num_warps = rec_sched.num_warps
    use_conv_shiftreg = has_conv and (not conv_general) and block_v <= 32
    (
        norm_weight,
        norm_gate,
        norm_eps,
        norm_weight_offset,
        has_norm_weight,
        has_norm_gate,
        norm_gate_silu,
        stride_nwh,
        stride_nw,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zd,
    ) = norm_args

    stride_qb, stride_qt, stride_qh, stride_qd = query.stride()
    stride_kb, stride_kt, stride_kh, stride_kd = key.stride()
    stride_vb, stride_vt, stride_vh, stride_vd = value.stride()
    stride_gb, stride_gt, stride_gh = g.stride() if g is not None else (0, 0, 0)
    stride_bb, stride_bt, stride_bh = beta.stride()
    stride_alog = a_log.stride(0) if a_log is not None else 0
    stride_dt = dt_bias.stride(0) if has_dt_bias and dt_bias is not None else 0
    if has_conv:
        assert conv_weight is not None
        stride_wc, stride_wk = conv_weight.stride()
        stride_cb = conv_bias.stride(0) if conv_bias is not None else 0
    else:
        stride_wc = stride_wk = stride_cb = 0
    if has_conv_state:
        assert conv_state is not None
        assert conv_state_pos is not None
        stride_csb, stride_cst, _ = conv_state.stride()
        num_conv_slots, ring_size = conv_state.shape[0], conv_state.shape[1]
        stride_cp = conv_state_pos.stride(0)
    else:
        stride_csb = stride_cst = stride_cp = num_conv_slots = ring_size = 0
    pow2_ring = ring_size > 0 and (ring_size & (ring_size - 1)) == 0
    # Inline conv_state writeback is cross-CTA race-free whenever write slots are disjoint from
    # read slots (ring_size >= state_len + seq_len) or only one CTA owns each Q/K head.
    can_commit_conv_inline = (
        (not has_conv_state)
        or (not commit)
        or (ring_size >= state_len + seq_len)
        or (gqa_ratio == 1 and block_v >= d_v)
    )
    commit_conv_inline = has_conv_state and commit and can_commit_conv_inline
    need_conv_ring_commit = (
        has_conv_state and commit and (not can_commit_conv_inline) and seq_len > 0
    )
    xd_contiguous = stride_qd == 1 and stride_kd == 1 and stride_vd == 1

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
            a_log if fuse_softplus else None,
            dt_bias if has_dt_bias else None,
            norm_weight if has_norm_weight else None,
            norm_gate if has_norm_gate else None,
            conv_weight if has_conv else None,
            conv_bias if has_conv_bias else None,
            conv_state if has_conv_state else None,
            conv_state_pos if has_conv_state else None,
            state if has_state else None,
            state_indices if has_state_indices else None,
            pending_key if has_pending else None,
            pending_value if has_pending else None,
            pending_g if (has_pending and has_g) else None,
            pending_beta if has_pending else None,
            pending_len if has_pending else None,
            output,
            seq_len,
            h_k,
            h_v,
            d_k,
            d_v,
            gqa_ratio,
            num_slots,
            num_conv_slots,
            ring_size,
            conv_dilation,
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
            stride_od,
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            use_qk_l2norm=use_qk_l2norm,
            fuse_norm=fuse_norm,
            has_norm_weight=has_norm_weight,
            has_norm_gate=has_norm_gate,
            norm_gate_silu=norm_gate_silu,
            has_state=has_state,
            has_state_indices=has_state_indices,
            has_pending=has_pending,
            has_conv=has_conv,
            use_conv_shiftreg=use_conv_shiftreg,
            has_conv_bias=has_conv_bias,
            apply_silu=apply_silu,
            has_conv_state=has_conv_state,
            pow2_ring=pow2_ring,
            commit_conv=commit_conv_inline,
            xd_contiguous=xd_contiguous,
            kernel_size=kernel_size,
            commit_x=commit,
            block_k=block_k,
            block_v=block_v,
            num_warps=num_warps,
            **lds_only_fence_options(rec_sched.lds_only_fences),
        )
        if need_conv_ring_commit:
            max_d = max(d_k, d_v)
            block_d = min(256, max(16, triton.next_power_of_2(max_d)))
            commit_grid = (batch, 2 * h_k + h_v, triton.cdiv(max_d, block_d))
            gdn_conv_ring_commit_kernel[commit_grid](
                query,
                key,
                value,
                conv_state,
                conv_state_pos,
                state_indices if has_state_indices else None,
                seq_len,
                h_k,
                d_k,
                d_v,
                num_conv_slots,
                ring_size,
                state_len,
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
                stride_csb,
                stride_cst,
                stride_cp,
                stride_si,
                pow2_ring=pow2_ring,
                has_state_indices=has_state_indices,
                block_d=block_d,
                num_warps=1 if block_d <= 128 else 2,
            )
    return output, fuse_norm


def _launch_gdn_chunked(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    scale: float,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    out_norm: _GdnOutNorm | None,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    commit: bool,
) -> tuple[torch.Tensor, bool]:
    batch, seq_len, h_k, d_k = query.shape
    h_v = value.shape[2]
    d_v = value.shape[3]
    gqa_ratio = h_v // h_k
    device = query.device
    dtype = query.dtype
    is_fp32 = dtype is torch.float32
    has_g = g is not None
    fuse_softplus = a_log is not None
    has_dt_bias = fuse_softplus and dt_bias is not None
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
    fuse_norm = out_norm is not None and sched.out_block_v >= d_v
    # Preserve FP32 activations until post-pass RMSNorm runs when out_block_v < d_v.
    out_dtype = dtype if (out_norm is None or fuse_norm) else torch.float32
    output = torch.empty((batch, seq_len, h_v, d_v), dtype=out_dtype, device=device)
    (
        norm_weight,
        norm_gate,
        norm_eps,
        norm_weight_offset,
        has_norm_weight,
        has_norm_gate,
        norm_gate_silu,
        stride_nwh,
        stride_nw,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zd,
    ) = _unpack_out_norm(out_norm, fuse_norm=fuse_norm)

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
    # Keep U in FP32 until after u_tile - ws subtraction so large canceling residuals do not
    # overflow FP16 or lose mantissa precision before subtracting the prior-state term.
    u_buf = torch.empty((batch, h_v, seq_len, d_v), dtype=torch.float32, device=device).transpose(
        1, 2
    )
    h_buf = torch.empty((batch * h_v, num_chunks, d_k, d_v), dtype=dtype, device=device)
    v_new_buf = torch.empty((batch, h_v, seq_len, d_v), dtype=dtype, device=device).transpose(1, 2)

    stride_gb, stride_gt, stride_gh = g.stride() if g is not None else (0, 0, 0)
    stride_alog = a_log.stride(0) if a_log is not None else 0
    stride_dt = dt_bias.stride(0) if has_dt_bias and dt_bias is not None else 0
    stride_gcb, stride_gct, stride_gch = g_cum.stride() if g_cum is not None else (0, 0, 0)
    if has_state:
        assert state is not None
        stride_sb, stride_sh, stride_sk, stride_sv = state.stride()
        num_slots = state.shape[0]
    else:
        stride_sb = stride_sh = stride_sk = stride_sv = 0
        num_slots = 0
    stride_si = state_indices.stride(0) if has_state_indices and state_indices is not None else 0

    fence_opts = lds_only_fence_options(sched.lds_only_fences)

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
            num_warps=4,
        )

        # Stage 1A + 1B: Chunk cumsum G, strictly lower A, and 64x64 T = (I + A)^{-1}.
        gdn_chunk_kkt_cumsum_kernel[(batch * h_v, num_chunks)](
            k_prep,
            g if has_g else None,
            beta,
            a_log if fuse_softplus else None,
            dt_bias if has_dt_bias else None,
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
            stride_alog,
            stride_dt,
            stride_gcb,
            stride_gct,
            stride_gch,
            a_buf.stride(0),
            a_buf.stride(1),
            a_buf.stride(2),
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            is_fp32=is_fp32,
            chunk_size=_CHUNK_SIZE,
            block_k=block_k,
            num_warps=4,
            **fence_opts,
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
            **fence_opts,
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
            fuse_softplus=fuse_softplus,
            is_fp32=is_fp32,
            chunk_size=_CHUNK_SIZE,
            block_d=sched.wy_block_d,
            num_warps=sched.wy_warps,
            num_stages=1,
            **fence_opts,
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
            **fence_opts,
        )

        # Stage 4: Fully parallel tiled inter+intra chunk output.
        gdn_chunk_output_kernel[(batch * h_v, num_chunks, triton.cdiv(d_v, sched.out_block_v))](
            q_prep,
            k_prep,
            h_buf,
            v_new_buf,
            g_cum if has_g else None,
            norm_weight if has_norm_weight else None,
            norm_gate if has_norm_gate else None,
            output,
            seq_len,
            h_v,
            d_k,
            d_v,
            gqa_ratio,
            scale,
            norm_eps,
            norm_weight_offset,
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
            stride_nwh,
            stride_nw,
            stride_zb,
            stride_zt,
            stride_zh,
            stride_zd,
            output.stride(0),
            output.stride(1),
            output.stride(2),
            has_g=has_g,
            fuse_norm=fuse_norm,
            has_norm_weight=has_norm_weight,
            has_norm_gate=has_norm_gate,
            norm_gate_silu=norm_gate_silu,
            is_fp32=is_fp32,
            pre_decay_q=sched.out_pre_decay_q,
            chunk_size=_CHUNK_SIZE,
            block_k=sched.out_block_k,
            block_v=sched.out_block_v,
            num_warps=sched.out_warps,
            num_stages=sched.out_stages,
            **fence_opts,
        )
    return output, fuse_norm


def _pack_qkv_for_conv(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Return ``[B, T, 2*H_k*D_k + H_v*D_v]``, zero-copy when Q/K/V already slice one QKV buffer."""
    batch, seq_len, h_k, d_k = query.shape
    h_v, d_v = value.shape[2], value.shape[3]
    qk_dim = h_k * d_k
    v_dim = h_v * d_v
    q_inner_ok = query.stride(3) == 1 and (h_k == 1 or query.stride(2) == d_k)
    k_inner_ok = key.stride(3) == 1 and (h_k == 1 or key.stride(2) == d_k)
    v_inner_ok = value.stride(3) == 1 and (h_v == 1 or value.stride(2) == d_v)
    if (
        q_inner_ok
        and k_inner_ok
        and v_inner_ok
        and (batch == 1 or (query.stride(0) == key.stride(0) == value.stride(0)))
        and (seq_len == 1 or (query.stride(1) == key.stride(1) == value.stride(1)))
        and (
            query.untyped_storage().data_ptr()
            == key.untyped_storage().data_ptr()
            == value.untyped_storage().data_ptr()
        )
        and key.storage_offset() == query.storage_offset() + qk_dim
        and value.storage_offset() == key.storage_offset() + qk_dim
    ):
        return torch.as_strided(
            query,
            (batch, seq_len, 2 * qk_dim + v_dim),
            (query.stride(0), query.stride(1), 1),
            storage_offset=query.storage_offset(),
        )
    return torch.cat(
        (
            query.flatten(2) if q_inner_ok else query.reshape(batch, seq_len, qk_dim),
            key.flatten(2) if k_inner_ok else key.reshape(batch, seq_len, qk_dim),
            value.flatten(2) if v_inner_ok else value.reshape(batch, seq_len, v_dim),
        ),
        dim=-1,
    )


def gated_delta_net_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float = 0.0,
    norm_gate: torch.Tensor | None = None,
    norm_gate_type: NormGateType = "silu",
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: ConvActivation = "silu",
) -> torch.Tensor:
    """Launch pure-Triton Gated DeltaNet kernels on ``query.device``."""
    batch, seq_len, h_k, d_k = query.shape
    h_v = value.shape[2]
    d_v = value.shape[3]

    if batch == 0:
        return torch.empty((0, seq_len, h_v, d_v), dtype=query.dtype, device=query.device)
    has_state = state is not None and state.shape[0] > 0
    has_pending = pending_key is not None and pending_key.shape[1] > 0
    if seq_len == 0 and not (has_state and has_pending):
        return torch.empty((batch, 0, h_v, d_v), dtype=query.dtype, device=query.device)

    out_norm = (
        _GdnOutNorm(norm_weight, norm_eps, norm_weight_offset, norm_gate, norm_gate_type)
        if norm_eps is not None
        else None
    )

    fuse_conv = (
        conv_weight is not None
        and 1 <= seq_len < _CHUNK_MIN_SEQ_LEN
        and conv_weight.shape[1] <= _FUSED_CONV_STATIC_MAX_K
        and not has_pending
    )
    if conv_weight is not None and not fuse_conv:
        qk_dim = h_k * d_k
        qkv = _pack_qkv_for_conv(query, key, value)
        qkv_conv = causal_conv1d_triton(
            qkv,
            conv_weight,
            conv_bias,
            dilation=conv_dilation,
            activation=conv_activation,
            conv_state=conv_state,
            conv_state_pos=conv_state_pos,
            state_indices=state_indices,
            pending_x=None,
            pending_len=None,
            commit=commit,
        )
        query = qkv_conv[:, :, :qk_dim].view(batch, seq_len, h_k, d_k)
        key = qkv_conv[:, :, qk_dim : 2 * qk_dim].view(batch, seq_len, h_k, d_k)
        value = qkv_conv[:, :, 2 * qk_dim :].view(batch, seq_len, h_v, d_v)

    # Keep indexed pending replay on the fused recurrent path so out-of-range guard
    # slots retain their replayed state in registers while skipping state writeback.
    if (
        seq_len < _CHUNK_MIN_SEQ_LEN
        or d_k > _CHUNK_MAX_DK
        or (has_pending and has_state and state_indices is not None)
    ):
        output, norm_fused = _launch_gdn_recurrent(
            query,
            key,
            value,
            g,
            beta,
            a_log=a_log,
            dt_bias=dt_bias,
            seq_len=seq_len,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            l2norm_eps=l2norm_eps,
            out_norm=out_norm,
            state=state,
            state_indices=state_indices,
            pending_key=pending_key,
            pending_value=pending_value,
            pending_g=pending_g,
            pending_beta=pending_beta,
            pending_len=pending_len,
            commit=commit,
            conv_weight=conv_weight if fuse_conv else None,
            conv_bias=conv_bias if fuse_conv else None,
            conv_state=conv_state if fuse_conv else None,
            conv_state_pos=conv_state_pos if fuse_conv else None,
            conv_dilation=conv_dilation,
            conv_activation=conv_activation,
        )
    else:
        chunk_state = state
        chunk_state_indices = state_indices
        chunk_commit = commit
        if has_pending:
            if not has_state:
                chunk_state = torch.zeros(
                    (batch, h_v, d_k, d_v), dtype=torch.float32, device=query.device
                )
                chunk_state_indices = None
                chunk_commit = False
            _launch_gdn_recurrent(
                query,
                key,
                value,
                g,
                beta,
                a_log=a_log,
                dt_bias=dt_bias,
                seq_len=0,
                scale=scale,
                use_qk_l2norm=use_qk_l2norm,
                l2norm_eps=l2norm_eps,
                out_norm=None,
                state=chunk_state,
                state_indices=chunk_state_indices,
                pending_key=pending_key,
                pending_value=pending_value,
                pending_g=pending_g,
                pending_beta=pending_beta,
                pending_len=pending_len,
                commit=True,
            )

        output, norm_fused = _launch_gdn_chunked(
            query,
            key,
            value,
            g,
            beta,
            a_log=a_log,
            dt_bias=dt_bias,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            l2norm_eps=l2norm_eps,
            out_norm=out_norm,
            state=chunk_state,
            state_indices=chunk_state_indices,
            commit=chunk_commit,
        )

    if out_norm is not None and not norm_fused and seq_len > 0:
        return _apply_out_norm_fallback(output, out_norm, output_dtype=query.dtype)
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
    "gdn_conv_ring_commit_kernel",
    "gdn_prepare_qk_kernel",
    "gdn_recurrent_kernel",
    "softplus_decay_gates_kernel",
    "softplus_decay_gates_triton",
]
