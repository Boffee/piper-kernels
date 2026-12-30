"""Host scratch allocation and multi-stage kernel launches for chunked WY Gated DeltaNet."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._rms_norm import Norm
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import cdiv, device_context
from piper_kernels._triton.targets import AcceleratorTarget

from . import kernels
from ._conv1d_dispatch import stride0, strides
from ._planning import next_pow2
from .contracts import (
    GDN_CHUNK_PREP_BLOCK_T,
    GDN_CHUNK_PREP_WARPS,
    GDN_CHUNK_SIZE,
    GDN_CHUNK_TRIL_WARPS,
    GdnChunkInputs,
    GdnDtypeKey,
    RecurrentBackend,
)


def _norm_weight_strides(norm_weight: torch.Tensor | None) -> tuple[int, int]:
    if norm_weight is None:
        return 0, 0
    if norm_weight.ndim == 2:
        return norm_weight.stride(0), norm_weight.stride(1)
    return 0, norm_weight.stride(0)


@dataclass(frozen=True, slots=True)
class OutNormArgs:
    """Unpacked optional RMSNorm weight/gate pointers, scalars, and strides for GDN kernels."""

    weight: torch.Tensor | None = None
    gate: torch.Tensor | None = None
    eps: float = 1e-6
    weight_offset: float = 0.0
    has_weight: bool = False
    has_gate: bool = False
    gate_silu: bool = True
    norm_before_gate: bool = True
    strides: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)


def unpack_out_norm(out_norm: Norm | None, *, fuse_norm: bool) -> OutNormArgs:
    """Unpack ``Norm`` metadata for fused GDN output RMSNorm when ``fuse_norm`` is True."""
    if not fuse_norm or out_norm is None:
        return OutNormArgs()
    nw = out_norm._weight
    ng = out_norm._gate
    s_nwh, s_nw = _norm_weight_strides(nw)
    s_zb, s_zt, s_zh, s_zd = strides(ng, 4)
    return OutNormArgs(
        weight=nw,
        gate=ng,
        eps=out_norm._eps_value,
        weight_offset=out_norm._weight_offset_value,
        has_weight=nw is not None,
        has_gate=ng is not None,
        gate_silu=out_norm._gate_type == "silu",
        norm_before_gate=out_norm._norm_before_gate,
        strides=(s_nwh, s_nw, s_zb, s_zt, s_zh, s_zd),
    )


def _dtype_key(dtype: torch.dtype) -> GdnDtypeKey:
    if dtype is torch.float32:
        return "float32"
    if dtype is torch.bfloat16:
        return "bfloat16"
    return "float16"


@dataclass(frozen=True, slots=True)
class GdnLaunchSpec:
    """Normalized 5-D launch bundle shared by recurrent and chunked GDN launchers."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    g: torch.Tensor | None
    beta: torch.Tensor
    target: AcceleratorTarget
    backend: RecurrentBackend
    a_log: torch.Tensor | None
    dt_bias: torch.Tensor | None
    decay_lower_bound: float | None
    allow_neg_eigval: bool
    seq_len: int
    scale: float
    use_qk_l2norm: bool
    l2norm_eps: float
    out_norm: Norm | None
    state: torch.Tensor | None
    state_indices: torch.Tensor | None
    pending_key: torch.Tensor | None
    pending_value: torch.Tensor | None
    pending_g: torch.Tensor | None
    pending_beta: torch.Tensor | None
    pending_len: torch.Tensor | None
    commit: bool
    update_pending: bool


def _alloc_gdn_chunk_buffers(
    batch: int,
    seq_len: int,
    n_h: int,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    *,
    has_g: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Allocate head-major scratch buffers for chunked WY Gated DeltaNet / DeltaProduct."""
    seq_len_dp = seq_len * n_h
    num_tok_chunks = cdiv(seq_len, GDN_CHUNK_SIZE)
    num_dp_chunks = cdiv(seq_len_dp, GDN_CHUNK_SIZE)
    q_prep = torch.empty((batch, h_k, seq_len, d_k), dtype=dtype, device=device).transpose(1, 2)
    k_prep = torch.empty((batch, h_k, seq_len_dp, d_k), dtype=dtype, device=device).transpose(1, 2)
    g_cum = (
        torch.empty((batch, h_v, seq_len_dp), dtype=torch.float32, device=device).transpose(1, 2)
        if has_g
        else None
    )
    a_buf = torch.empty(
        (batch * h_v, num_dp_chunks, GDN_CHUNK_SIZE, GDN_CHUNK_SIZE),
        dtype=torch.float32,
        device=device,
    )
    t_buf = torch.empty(
        (batch * h_v, num_dp_chunks, GDN_CHUNK_SIZE, GDN_CHUNK_SIZE),
        dtype=dtype,
        device=device,
    )
    w_buf = torch.empty((batch, h_v, seq_len_dp, d_k), dtype=dtype, device=device).transpose(1, 2)
    # Keep U in FP32 until after u_tile - ws subtraction so large canceling residuals do not
    # overflow FP16 or lose mantissa precision before subtracting the prior-state term.
    u_buf = torch.empty(
        (batch, h_v, seq_len_dp, d_v), dtype=torch.float32, device=device
    ).transpose(1, 2)
    h_buf = torch.empty((batch * h_v, num_tok_chunks, d_k, d_v), dtype=dtype, device=device)
    v_new_buf = torch.empty((batch, h_v, seq_len_dp, d_v), dtype=dtype, device=device).transpose(
        1, 2
    )
    return q_prep, k_prep, g_cum, a_buf, t_buf, w_buf, u_buf, h_buf, v_new_buf


def launch_gdn_chunked(spec: GdnLaunchSpec) -> tuple[torch.Tensor, bool]:
    """Launch the 5-stage chunked WY Gated DeltaNet / DeltaProduct prefill pipeline."""
    query, key, value, g, beta = spec.query, spec.key, spec.value, spec.g, spec.beta
    a_log, dt_bias = spec.a_log, spec.dt_bias
    state, state_indices = spec.state, spec.state_indices
    batch, seq_len, h_k, d_k = query.shape
    n_h = key.shape[3]
    h_v = value.shape[2]
    d_v = value.shape[4]
    gqa_ratio = h_v // h_k
    device = query.device
    dtype = query.dtype
    is_fp32 = dtype is torch.float32
    has_g = g is not None
    fuse_softplus = a_log is not None
    has_dt_bias = fuse_softplus and dt_bias is not None
    has_decay_lower_bound = has_g and spec.decay_lower_bound is not None
    decay_lower_bound_val = 0.0 if spec.decay_lower_bound is None else float(spec.decay_lower_bound)
    has_state = state is not None and state.shape[0] > 0
    has_state_indices = has_state and state_indices is not None

    seq_len_dp = seq_len * n_h
    num_tok_chunks = cdiv(seq_len, GDN_CHUNK_SIZE)
    num_dp_chunks = cdiv(seq_len_dp, GDN_CHUNK_SIZE)
    block_k = max(16, next_pow2(d_k))
    scan_has_k2 = is_fp32 and d_k > 64
    scan_slice_k = 64 if scan_has_k2 else block_k
    plan = spec.backend.plan_gdn_chunk(
        spec.target,
        GdnChunkInputs(dtype=_dtype_key(dtype), block_k=block_k, d_v=d_v),
    )
    fuse_norm = spec.out_norm is not None and plan.out_block_v >= d_v
    # Preserve FP32 activations until post-pass RMSNorm runs when out_block_v < d_v.
    out_dtype = dtype if (spec.out_norm is None or fuse_norm) else torch.float32
    output = torch.empty((batch, seq_len, h_v, d_v), dtype=out_dtype, device=device)
    na = unpack_out_norm(spec.out_norm, fuse_norm=fuse_norm)

    q_prep, k_prep, g_cum, a_buf, t_buf, w_buf, u_buf, h_buf, v_new_buf = _alloc_gdn_chunk_buffers(
        batch,
        seq_len,
        n_h,
        h_k,
        h_v,
        d_k,
        d_v,
        has_g=has_g,
        dtype=dtype,
        device=device,
    )
    g_strides = strides(g, 3)
    stride_alog = stride0(a_log)
    stride_dt = stride0(dt_bias) if has_dt_bias else 0
    gc_strides = strides(g_cum, 3)
    state_strides = strides(state if has_state else None, 4)
    num_slots = state.shape[0] if has_state and state is not None else 0
    stride_si = stride0(state_indices) if has_state_indices else 0

    fence_opts = lds_only_fence_options(plan.lds_only_fences)

    with device_context(device):
        # Stage 0: Coalesce and optionally L2-normalize Q and K once across H_k heads.
        kernels.gdn_prepare_qk_kernel[(batch * h_k, cdiv(seq_len, GDN_CHUNK_PREP_BLOCK_T))](
            query,
            key,
            q_prep,
            k_prep,
            seq_len,
            h_k,
            d_k,
            n_h,
            spec.l2norm_eps,
            *query.stride(),
            *key.stride(),
            *q_prep.stride()[:3],
            *k_prep.stride()[:3],
            use_qk_l2norm=spec.use_qk_l2norm,
            block_t=GDN_CHUNK_PREP_BLOCK_T,
            block_k=block_k,
            num_warps=GDN_CHUNK_PREP_WARPS,
        )

        # Stage 1A + 1B: Chunk cumsum G, strictly lower A, and 64x64 T = (I + A)^{-1}.
        kernels.gdn_chunk_kkt_cumsum_kernel[(batch * h_v, num_dp_chunks)](
            k_prep,
            g if has_g else None,
            beta,
            a_log if fuse_softplus else None,
            dt_bias if has_dt_bias else None,
            g_cum if has_g else None,
            a_buf,
            seq_len_dp,
            h_v,
            d_k,
            n_h,
            gqa_ratio,
            decay_lower_bound_val,
            *k_prep.stride()[:3],
            *g_strides,
            *beta.stride(),
            stride_alog,
            stride_dt,
            *gc_strides,
            *a_buf.stride()[:3],
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            has_decay_lower_bound=has_decay_lower_bound,
            allow_neg_eigval=spec.allow_neg_eigval,
            is_fp32=is_fp32,
            chunk_size=GDN_CHUNK_SIZE,
            block_k=block_k,
            num_warps=4,
            **fence_opts,
        )
        kernels.gdn_chunk_solve_tril_kernel[(batch * h_v, num_dp_chunks)](
            a_buf,
            t_buf,
            *a_buf.stride()[:3],
            *t_buf.stride()[:3],
            num_warps=GDN_CHUNK_TRIL_WARPS,
            **fence_opts,
        )

        # Stage 2: Single-CTA fused WY factors U and W (reads T and beta once per chunk).
        kernels.gdn_chunk_wy_kernel[(batch * h_v, num_dp_chunks)](
            t_buf,
            k_prep,
            value,
            g_cum if has_g else None,
            beta,
            w_buf,
            u_buf,
            seq_len_dp,
            h_v,
            d_k,
            d_v,
            n_h,
            gqa_ratio,
            *t_buf.stride()[:3],
            *k_prep.stride()[:3],
            *value.stride(),
            *gc_strides,
            *beta.stride(),
            *w_buf.stride()[:3],
            *u_buf.stride()[:3],
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            allow_neg_eigval=spec.allow_neg_eigval,
            is_fp32=is_fp32,
            chunk_size=GDN_CHUNK_SIZE,
            block_d=plan.wy_block_d,
            num_warps=plan.wy_warps,
            num_stages=plan.wy_stages,
            **fence_opts,
        )

        # Stage 3: Sequential chunk state scan in FP32 registers -> chunk-initial H and V_new.
        kernels.gdn_chunk_state_scan_kernel[(batch * h_v, cdiv(d_v, plan.scan_block_v))](
            k_prep,
            w_buf,
            u_buf,
            g_cum if has_g else None,
            state if has_state else None,
            state_indices if has_state_indices else None,
            h_buf,
            v_new_buf,
            seq_len_dp,
            num_dp_chunks,
            h_v,
            d_k,
            d_v,
            n_h,
            gqa_ratio,
            num_slots,
            *k_prep.stride()[:3],
            *w_buf.stride()[:3],
            *u_buf.stride()[:3],
            *gc_strides,
            *state_strides,
            stride_si,
            *h_buf.stride()[:3],
            *v_new_buf.stride()[:3],
            has_g=has_g,
            has_state=has_state,
            has_state_indices=has_state_indices,
            commit_x=spec.commit,
            is_fp32=is_fp32,
            has_k2=scan_has_k2,
            chunk_size=GDN_CHUNK_SIZE,
            slice_k=scan_slice_k,
            block_v=plan.scan_block_v,
            num_warps=plan.scan_warps,
            num_stages=plan.scan_stages,
            **fence_opts,
        )

        # Stage 4: Fully parallel tiled inter+intra chunk output.
        out_grid = (batch * h_v, num_tok_chunks, cdiv(d_v, plan.out_block_v))
        kernels.gdn_chunk_output_kernel[out_grid](
            q_prep,
            k_prep,
            h_buf,
            v_new_buf,
            g if has_g else None,
            a_log if fuse_softplus else None,
            dt_bias if has_dt_bias else None,
            na.weight,
            na.gate,
            output,
            seq_len,
            h_v,
            d_k,
            d_v,
            n_h,
            gqa_ratio,
            spec.scale,
            decay_lower_bound_val,
            na.eps,
            na.weight_offset,
            *q_prep.stride()[:3],
            *k_prep.stride()[:3],
            *h_buf.stride()[:3],
            *v_new_buf.stride()[:3],
            *g_strides,
            stride_alog,
            stride_dt,
            *na.strides,
            *output.stride()[:3],
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            has_decay_lower_bound=has_decay_lower_bound,
            fuse_norm=fuse_norm,
            has_norm_weight=na.has_weight,
            has_norm_gate=na.has_gate,
            norm_gate_silu=na.gate_silu,
            norm_before_gate=na.norm_before_gate,
            is_fp32=is_fp32,
            pre_decay_q=plan.out_pre_decay_q,
            chunk_size=GDN_CHUNK_SIZE,
            block_k=plan.out_block_k,
            block_v=plan.out_block_v,
            num_warps=plan.out_warps,
            num_stages=plan.out_stages,
            **fence_opts,
        )
    return output, fuse_norm


__all__ = [
    "GdnLaunchSpec",
    "OutNormArgs",
    "launch_gdn_chunked",
    "unpack_out_norm",
]
