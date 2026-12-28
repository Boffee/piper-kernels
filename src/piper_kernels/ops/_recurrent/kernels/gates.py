"""Shared Triton FP32 gate/norm helpers and standalone ``softplus_decay_gates`` kernel."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._rms_norm.kernels import eval_norm_gate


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
