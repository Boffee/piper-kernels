"""Shared host orchestration, scratch allocation, and kernel launches for recurrent ops."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from typing import Literal

import torch

from piper_kernels._rms_norm import (
    Norm,
    can_launch_rms_norm,
    collapse_outer_dims,
    rms_norm_reference,
    rms_norm_triton,
)
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import (
    acquire_last_cta_counters,
    device_context,
    supports_device,
)
from piper_kernels._triton.targets import AcceleratorTarget

from . import kernels
from ._amd.backend import BACKEND as _AMD_BACKEND
from ._nvidia.backend import BACKEND as _NVIDIA_BACKEND
from ._tuning import next_pow2
from .contracts import (
    CONV1D_STEP_MAX_SEQ_LEN,
    GDN_CHUNK_MAX_DK,
    GDN_CHUNK_MIN_SEQ_LEN,
    GDN_CHUNK_SIZE,
    GDN_FUSED_CONV_MAX_K,
    GDN_RECURRENT_MAX_DK,
    CausalConv1dInputs,
    GdnChunkInputs,
    GdnDtypeKey,
    GdnRecurrentInputs,
    RecurrentBackend,
)
from .reference import update_gdn_pending_buffers


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _dtype_key(dtype: torch.dtype) -> GdnDtypeKey:
    if dtype is torch.float32:
        return "float32"
    if dtype is torch.bfloat16:
        return "bfloat16"
    return "float16"


def _require_recurrent_target(device: torch.device, *, operator: str) -> AcceleratorTarget:
    target = AcceleratorTarget.from_device(device)
    if not (target.is_supported and supports_device(device)):
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")
    return target


def select_recurrent_backend(
    target: AcceleratorTarget,
    backend: RecurrentBackend | None = None,
) -> RecurrentBackend:
    """Resolve the vendor recurrent planner backend for ``target``."""
    if backend is not None:
        return backend
    if target.is_nvidia_cuda:
        return _NVIDIA_BACKEND
    if target.is_amd_hip:
        return _AMD_BACKEND
    raise ValueError(f"recurrent ops have no native backend for {target}")


def launch_causal_conv1d(
    x: torch.Tensor,
    weight_2d: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    dilation: int,
    activation: Literal["silu"] | None,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None = None,
    state_indices: torch.Tensor | None,
    commit: bool,
    backend: RecurrentBackend | None = None,
) -> torch.Tensor:
    """Launch pure-Triton causal depthwise conv1d kernels on ``x.device``."""
    target = _require_recurrent_target(x.device, operator="causal_conv1d")
    batch, seq_len, channels = x.shape
    kernel_size = weight_2d.shape[1]
    state_len = (kernel_size - 1) * dilation
    output = torch.empty((batch, seq_len, channels), dtype=x.dtype, device=x.device)

    if batch == 0 or seq_len == 0 or channels == 0:
        return output
    has_state = conv_state is not None and state_len > 0 and conv_state.shape[0] > 0

    has_bias = bias is not None
    apply_silu = activation == "silu"
    has_state_indices = has_state and state_indices is not None

    stride_xb, stride_xt, stride_xc = x.stride()
    stride_wc, stride_wk = weight_2d.stride()
    stride_bias = bias.stride(0) if bias is not None else 0
    if has_state:
        assert conv_state is not None
        assert conv_state_pos is not None
        stride_sb, stride_st, stride_sc = conv_state.stride()
        num_slots, ring_size = conv_state.shape[0], conv_state.shape[1]
        stride_cp = conv_state_pos.stride(0)
    else:
        stride_sb = stride_st = stride_sc = stride_cp = num_slots = ring_size = 0
    pow2_ring = ring_size > 0 and (ring_size & (ring_size - 1)) == 0
    stride_si = state_indices.stride(0) if has_state_indices and state_indices is not None else 0
    stride_yb, stride_yt, stride_yc = output.stride()

    state_arg = conv_state if has_state else None
    cpos_arg = conv_state_pos if has_state else None
    state_idx_arg = state_indices if has_state_indices else None

    be = select_recurrent_backend(target, backend)
    plan = be.plan_conv1d(target, CausalConv1dInputs(channels=channels, seq_len=seq_len))
    block_c = plan.block_c

    with device_context(x.device):
        if seq_len <= CONV1D_STEP_MAX_SEQ_LEN:
            grid = (batch, _cdiv(channels, block_c))
            kernels.causal_conv1d_step_kernel[grid](
                x,
                weight_2d,
                bias,
                state_arg,
                cpos_arg,
                state_idx_arg,
                output,
                seq_len,
                channels,
                kernel_size,
                dilation,
                state_len,
                ring_size,
                num_slots,
                stride_xb,
                stride_xt,
                stride_xc,
                stride_wc,
                stride_wk,
                stride_bias,
                stride_sb,
                stride_st,
                stride_sc,
                stride_cp,
                stride_si,
                stride_yb,
                stride_yt,
                stride_yc,
                has_bias=has_bias,
                apply_silu=apply_silu,
                has_state=has_state,
                pow2_ring=pow2_ring,
                has_state_indices=has_state_indices,
                commit_x=commit,
                block_c=block_c,
                num_warps=plan.step_warps,
            )
            return output

        grid_prefill = (
            _cdiv(channels, block_c) * batch,
            _cdiv(seq_len, plan.prefill_block_t),
        )
        kernels.causal_conv1d_prefill_kernel[grid_prefill](
            x,
            weight_2d,
            bias,
            state_arg,
            cpos_arg,
            state_idx_arg,
            output,
            seq_len,
            channels,
            kernel_size,
            dilation,
            state_len,
            ring_size,
            num_slots,
            stride_xb,
            stride_xt,
            stride_xc,
            stride_wc,
            stride_wk,
            stride_bias,
            stride_sb,
            stride_st,
            stride_sc,
            stride_cp,
            stride_si,
            stride_yb,
            stride_yt,
            stride_yc,
            has_bias=has_bias,
            apply_silu=apply_silu,
            has_state=has_state,
            pow2_ring=pow2_ring,
            has_state_indices=has_state_indices,
            block_t=plan.prefill_block_t,
            block_c=block_c,
            num_warps=plan.prefill_warps,
        )
        if has_state and commit:
            grid_commit = (batch, _cdiv(channels, block_c))
            kernels.causal_conv1d_commit_state_kernel[grid_commit](
                x,
                state_arg,
                cpos_arg,
                state_idx_arg,
                seq_len,
                channels,
                state_len,
                ring_size,
                num_slots,
                stride_xb,
                stride_xt,
                stride_xc,
                stride_sb,
                stride_st,
                stride_sc,
                stride_cp,
                stride_si,
                pow2_ring=pow2_ring,
                has_state_indices=has_state_indices,
                block_c=block_c,
                num_warps=plan.step_warps,
            )

    return output


def can_launch_gdn(d_k: int) -> bool:
    """Return whether ``launch_gated_delta_net`` supports ``d_k`` on GPU."""
    return 1 <= d_k <= GDN_RECURRENT_MAX_DK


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
    bool,
    int,
    int,
    int,
    int,
    int,
    int,
]


def _unpack_out_norm(out_norm: Norm | None, *, fuse_norm: bool) -> _UnpackedOutNorm:
    if not fuse_norm or out_norm is None:
        return None, None, 1e-6, 0.0, False, False, True, True, 0, 0, 0, 0, 0, 0
    nw = out_norm._weight
    ng = out_norm._gate
    stride_nwh, stride_nw = _norm_weight_strides(nw)
    stride_zb, stride_zt, stride_zh, stride_zd = ng.stride() if ng is not None else (0, 0, 0, 0)
    return (
        nw,
        ng,
        out_norm._eps_value,
        out_norm._weight_offset_value,
        nw is not None,
        ng is not None,
        out_norm._gate_type == "silu",
        out_norm._norm_before_gate,
        stride_nwh,
        stride_nw,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zd,
    )


def _apply_out_norm_fallback(
    raw_output: torch.Tensor,
    out_norm: Norm,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Apply FP32 output RMSNorm + optional gate before casting to ``output_dtype``."""
    gate = out_norm._gate
    if (gate is None or gate.stride(-1) == 1) and can_launch_rms_norm(raw_output, gate, None):
        output = torch.empty(raw_output.shape, dtype=output_dtype, device=raw_output.device)
        return rms_norm_triton(
            raw_output,
            out_norm._weight,
            gate=gate,
            gate_type=out_norm._gate_type,
            norm_before_gate=out_norm._norm_before_gate,
            eps=out_norm._eps_value,
            weight_offset=out_norm._weight_offset_value,
            out=output,
        )
    return rms_norm_reference(
        raw_output,
        out_norm._weight,
        gate=gate,
        gate_type=out_norm._gate_type,
        norm_before_gate=out_norm._norm_before_gate,
        eps=out_norm._eps_value,
        weight_offset=out_norm._weight_offset_value,
    ).to(output_dtype)


def _launch_gdn_recurrent(  # noqa: PLR0913, PLR0915 - maps validated operands to gdn_recurrent_kernel
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    target: AcceleratorTarget,
    backend: RecurrentBackend,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    decay_lower_bound: float | None,
    seq_len: int,
    scale: float,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    out_norm: Norm | None,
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
    conv_activation: Literal["silu"] | None = "silu",
    update_pending: bool = False,
) -> tuple[torch.Tensor, bool]:
    batch, _, h_k, d_k = query.shape
    is_multi_step = key.ndim == 5
    n_h = key.shape[3] if is_multi_step else 1
    h_v = value.shape[2]
    d_v = value.shape[-1]
    gqa_ratio = h_v // h_k

    has_g = g is not None
    fuse_softplus = a_log is not None
    has_dt_bias = fuse_softplus and dt_bias is not None
    has_decay_lower_bound = has_g and decay_lower_bound is not None
    decay_lower_bound_val = 0.0 if decay_lower_bound is None else float(decay_lower_bound)
    has_state = state is not None and state.shape[0] > 0
    has_conv = conv_weight is not None
    kernel_size = conv_weight.shape[1] if conv_weight is not None else 1
    has_conv_bias = has_conv and conv_bias is not None
    apply_silu = has_conv and conv_activation == "silu"
    has_conv_state = (
        has_conv and conv_state is not None and kernel_size > 1 and conv_state.shape[0] > 0
    )
    has_state_indices = (has_state or has_conv_state) and state_indices is not None
    has_pending = pending_key is not None and pending_key.shape[1] > 0
    commit_conv = commit or update_pending
    do_update_pending = update_pending and has_pending and seq_len > 0

    want_norm = out_norm is not None and seq_len > 0
    block_k = max(16, next_pow2(d_k))
    # Without _l2_normalize_pair, Triton propagates the 2-D state slice layout into conv
    # shift registers on wide V tiles (block_v > 32); cap to block_v <= 32 in that rare mode.
    can_wide_v = (not has_conv) or use_qk_l2norm
    state_contiguous = (not has_state) or (
        state is not None
        and state.stride(-1) == 1
        and state.stride(-2) % 16 == 0
        and state.stride(1) % 16 == 0
        and state.stride(0) % 16 == 0
        and state.data_ptr() % 16 == 0
        and d_v % 16 == 0
    )
    rec_plan = backend.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(
            block_k=block_k,
            d_v=d_v,
            has_rms_norm=want_norm and can_wide_v,
            seq_len=seq_len if can_wide_v else max(seq_len, 4),
            total_heads=batch * h_v,
            commit=commit,
            state_contiguous=state_contiguous,
            has_pending=has_pending,
        ),
    )
    block_v = rec_plan.block_v
    num_warps = rec_plan.num_warps
    fuse_norm = want_norm and block_v >= d_v
    grid_v = _cdiv(d_v, block_v)
    fuse_norm_split_v = (
        want_norm and (not fuse_norm) and rec_plan.fuse_norm_split_v and grid_v > 1 and d_v <= 256
    )
    norm_fused = fuse_norm or fuse_norm_split_v
    # Preserve FP32 activations until post-pass RMSNorm runs when V is split without coop norm.
    out_dtype = query.dtype if (not want_norm or norm_fused) else torch.float32
    output = torch.empty((batch, seq_len, h_v, d_v), dtype=out_dtype, device=query.device)
    (
        norm_weight,
        norm_gate,
        norm_eps,
        norm_weight_offset,
        has_norm_weight,
        has_norm_gate,
        norm_gate_silu,
        norm_before_gate,
        stride_nwh,
        stride_nw,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zd,
    ) = _unpack_out_norm(out_norm, fuse_norm=norm_fused)

    stride_qb, stride_qt, stride_qh, stride_qd = query.stride()
    (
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
        stride_bb,
        stride_bt,
        stride_bh,
        stride_bp,
    ) = _kvb_strides(key, value, beta, is_multi_step=is_multi_step)
    stride_gb, stride_gt, stride_gh = g.stride() if g is not None else (0, 0, 0)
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
        (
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
            stride_pbb,
            stride_pbt,
            stride_pbh,
            stride_pbp,
        ) = _kvb_strides(pending_key, pending_value, pending_beta, is_multi_step=is_multi_step)
        stride_pgb, stride_pgt, stride_pgh = (
            pending_g.stride() if pending_g is not None else (0, 0, 0)
        )
        stride_pl = pending_len.stride(0)
        pend_cap = pending_key.shape[1]
    else:
        stride_pkb = stride_pkt = stride_pkh = stride_pkp = stride_pkd = 0
        stride_pvb = stride_pvt = stride_pvh = stride_pvp = stride_pvd = 0
        stride_pgb = stride_pgt = stride_pgh = 0
        stride_pbb = stride_pbt = stride_pbh = stride_pbp = stride_pl = 0
        pend_cap = 0
    stride_ob, stride_ot, stride_oh, _ = output.stride()

    pk_multi_cta = do_update_pending and ((gqa_ratio > 1) or (grid_v > 1))
    ab_multi_cta = do_update_pending and (gqa_ratio > 1) and (grid_v > 1)
    pk_bar_count = (batch * h_k) if pk_multi_cta else 0
    ab_bar_off = pk_bar_count
    ab_bar_count = (batch * h_v) if ab_multi_cta else 0
    norm_bar_off = ab_bar_off + ab_bar_count
    norm_bar_count = (batch * h_v) if fuse_norm_split_v else 0
    total_bar_count = norm_bar_off + norm_bar_count
    bar_buf = (
        acquire_last_cta_counters(query.device, total_bar_count) if total_bar_count > 0 else None
    )
    # Keep split-V o_tmp in output.dtype for BF16/FP32 (halving BF16 intermediate traffic while
    # preserving FP32 exponent range), and keep FP32 for FP16 so large pre-norm activations do
    # not overflow FP16 before RMSNorm.
    o_tmp_dtype = torch.float32 if output.dtype is torch.float16 else output.dtype
    o_tmp = (
        torch.empty((batch, seq_len, h_v, d_v), dtype=o_tmp_dtype, device=query.device)
        if fuse_norm_split_v
        else None
    )
    stride_otb, stride_ott, stride_oth = (
        (o_tmp.stride(0), o_tmp.stride(1), o_tmp.stride(2)) if o_tmp is not None else (0, 0, 0)
    )
    full_v = max(16, next_pow2(d_v)) if fuse_norm_split_v else 1
    coop_grid_v = grid_v if (fuse_norm_split_v or do_update_pending) else 1

    grid = (batch * h_v, grid_v)
    with device_context(query.device):
        kernels.gdn_recurrent_kernel[grid](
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
            bar_buf,
            o_tmp,
            output,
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
            decay_lower_bound_val,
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
            is_multi_step=is_multi_step,
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            has_decay_lower_bound=has_decay_lower_bound,
            use_qk_l2norm=use_qk_l2norm,
            fuse_norm=fuse_norm,
            fuse_norm_split_v=fuse_norm_split_v,
            has_norm_weight=has_norm_weight,
            has_norm_gate=has_norm_gate,
            norm_gate_silu=norm_gate_silu,
            norm_before_gate=norm_before_gate,
            has_state=has_state,
            has_state_indices=has_state_indices,
            has_pending=has_pending,
            update_pending=do_update_pending,
            pk_multi_cta=pk_multi_cta,
            ab_multi_cta=ab_multi_cta,
            has_conv=has_conv,
            has_conv_bias=has_conv_bias,
            apply_silu=apply_silu,
            has_conv_state=has_conv_state,
            pow2_ring=pow2_ring,
            kernel_size=kernel_size,
            commit_x=commit,
            commit_conv=commit_conv,
            accelerator_backend=target.backend,
            block_k=block_k,
            block_v=block_v,
            full_v=full_v,
            grid_v=coop_grid_v,
            num_warps=num_warps,
            **lds_only_fence_options(rec_plan.lds_only_fences),
        )
    return output, norm_fused


def _kvb_strides(
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    *,
    is_multi_step: bool,
) -> tuple[int, int, int, int, int, int, int, int, int, int, int, int, int, int]:
    if is_multi_step:
        skb, skt, skh, skp, skd = key.stride()
        svb, svt, svh, svp, svd = value.stride()
        sbb, sbt, sbh, sbp = beta.stride()
    else:
        skb, skt, skh, skd = key.stride()
        skp = 0
        svb, svt, svh, svd = value.stride()
        svp = 0
        sbb, sbt, sbh = beta.stride()
        sbp = 0
    return skb, skt, skh, skp, skd, svb, svt, svh, svp, svd, sbb, sbt, sbh, sbp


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
    num_tok_chunks = _cdiv(seq_len, GDN_CHUNK_SIZE)
    num_dp_chunks = _cdiv(seq_len_dp, GDN_CHUNK_SIZE)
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


def _squeeze_unit_step(
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Route 5-D ``n_h == 1`` inputs to the specialized single-step fast path via zero-copy."""
    if key.ndim != 5 or key.shape[3] != 1:
        return key, value, beta, pending_key, pending_value, pending_beta
    return (
        key.squeeze(3),
        value.squeeze(3),
        beta.squeeze(3),
        pending_key.squeeze(3) if pending_key is not None else None,
        pending_value.squeeze(3) if pending_value is not None else None,
        pending_beta.squeeze(3) if pending_beta is not None else None,
    )


def _launch_gdn_chunked(  # noqa: PLR0913 - orchestrates 5 chunked prefill kernel stages
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    target: AcceleratorTarget,
    backend: RecurrentBackend,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    decay_lower_bound: float | None,
    scale: float,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    out_norm: Norm | None,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    commit: bool,
) -> tuple[torch.Tensor, bool]:
    batch, seq_len, h_k, d_k = query.shape
    is_multi_step = key.ndim == 5
    n_h = key.shape[3] if is_multi_step else 1
    h_v = value.shape[2]
    d_v = value.shape[-1]
    gqa_ratio = h_v // h_k
    device = query.device
    dtype = query.dtype
    is_fp32 = dtype is torch.float32
    has_g = g is not None
    fuse_softplus = a_log is not None
    has_dt_bias = fuse_softplus and dt_bias is not None
    has_decay_lower_bound = has_g and decay_lower_bound is not None
    decay_lower_bound_val = 0.0 if decay_lower_bound is None else float(decay_lower_bound)
    has_state = state is not None and state.shape[0] > 0
    has_state_indices = has_state and state_indices is not None

    seq_len_dp = seq_len * n_h
    num_tok_chunks = _cdiv(seq_len, GDN_CHUNK_SIZE)
    num_dp_chunks = _cdiv(seq_len_dp, GDN_CHUNK_SIZE)
    block_k = max(16, next_pow2(d_k))
    scan_has_k2 = is_fp32 and d_k > 64
    scan_slice_k = 64 if scan_has_k2 else block_k
    plan = backend.plan_gdn_chunk(
        target,
        GdnChunkInputs(
            dtype=_dtype_key(dtype),
            block_k=block_k,
            d_v=d_v,
            is_multi_step=is_multi_step,
        ),
    )
    fuse_norm = out_norm is not None and plan.out_block_v >= d_v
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
        norm_before_gate,
        stride_nwh,
        stride_nw,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zd,
    ) = _unpack_out_norm(out_norm, fuse_norm=fuse_norm)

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
    (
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
        stride_bb,
        stride_bt,
        stride_bh,
        stride_bp,
    ) = _kvb_strides(key, value, beta, is_multi_step=is_multi_step)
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

    fence_opts = lds_only_fence_options(plan.lds_only_fences)

    with device_context(device):
        # Stage 0: Coalesce and optionally L2-normalize Q and K once across H_k heads.
        kernels.gdn_prepare_qk_kernel[(batch * h_k, _cdiv(seq_len, plan.prep_block_t))](
            query,
            key,
            q_prep,
            k_prep,
            seq_len,
            h_k,
            d_k,
            n_h,
            l2norm_eps,
            *query.stride(),
            stride_kb,
            stride_kt,
            stride_kh,
            stride_kp,
            stride_kd,
            q_prep.stride(0),
            q_prep.stride(1),
            q_prep.stride(2),
            k_prep.stride(0),
            k_prep.stride(1),
            k_prep.stride(2),
            is_multi_step=is_multi_step,
            use_qk_l2norm=use_qk_l2norm,
            block_t=plan.prep_block_t,
            block_k=block_k,
            num_warps=4,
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
            k_prep.stride(0),
            k_prep.stride(1),
            k_prep.stride(2),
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
            a_buf.stride(0),
            a_buf.stride(1),
            a_buf.stride(2),
            is_multi_step=is_multi_step,
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            has_decay_lower_bound=has_decay_lower_bound,
            is_fp32=is_fp32,
            chunk_size=GDN_CHUNK_SIZE,
            block_k=block_k,
            num_warps=4,
            **fence_opts,
        )
        kernels.gdn_chunk_solve_tril_kernel[(batch * h_v, num_dp_chunks)](
            a_buf,
            t_buf,
            a_buf.stride(0),
            a_buf.stride(1),
            a_buf.stride(2),
            t_buf.stride(0),
            t_buf.stride(1),
            t_buf.stride(2),
            num_warps=plan.tril_warps,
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
            t_buf.stride(0),
            t_buf.stride(1),
            t_buf.stride(2),
            k_prep.stride(0),
            k_prep.stride(1),
            k_prep.stride(2),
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
            w_buf.stride(0),
            w_buf.stride(1),
            w_buf.stride(2),
            u_buf.stride(0),
            u_buf.stride(1),
            u_buf.stride(2),
            is_multi_step=is_multi_step,
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            is_fp32=is_fp32,
            chunk_size=GDN_CHUNK_SIZE,
            block_d=plan.wy_block_d,
            num_warps=plan.wy_warps,
            num_stages=1,
            **fence_opts,
        )

        # Stage 3: Sequential chunk state scan in FP32 registers -> chunk-initial H and V_new.
        kernels.gdn_chunk_state_scan_kernel[(batch * h_v, _cdiv(d_v, plan.scan_block_v))](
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
            is_multi_step=is_multi_step,
            has_g=has_g,
            has_state=has_state,
            has_state_indices=has_state_indices,
            commit_x=commit,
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
        out_grid = (batch * h_v, num_tok_chunks, _cdiv(d_v, plan.out_block_v))
        kernels.gdn_chunk_output_kernel[out_grid](
            q_prep,
            k_prep,
            h_buf,
            v_new_buf,
            g_cum if has_g else None,
            g if (is_multi_step and has_g) else None,
            a_log if (is_multi_step and fuse_softplus) else None,
            dt_bias if (is_multi_step and has_dt_bias) else None,
            norm_weight if has_norm_weight else None,
            norm_gate if has_norm_gate else None,
            output,
            seq_len,
            h_v,
            d_k,
            d_v,
            n_h,
            gqa_ratio,
            scale,
            decay_lower_bound_val,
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
            output.stride(0),
            output.stride(1),
            output.stride(2),
            is_multi_step=is_multi_step,
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            has_decay_lower_bound=has_decay_lower_bound,
            fuse_norm=fuse_norm,
            has_norm_weight=has_norm_weight,
            has_norm_gate=has_norm_gate,
            norm_gate_silu=norm_gate_silu,
            norm_before_gate=norm_before_gate,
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


def _tail_is_contiguous(tensor: torch.Tensor, *, start_dim: int = 2) -> bool:
    """Return whether ``tensor`` is row-major contiguous across dimensions ``start_dim..ndim-1``."""
    expected_stride = 1
    for dim in range(tensor.ndim - 1, start_dim - 1, -1):
        size = tensor.shape[dim]
        if size > 1 and tensor.stride(dim) != expected_stride:
            return False
        expected_stride *= size
    return True


def _pack_qkv_for_conv(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Return ``[B, T, (1 + n_h)*H_k*D_k + n_h*H_v*D_v]``, zero-copy when Q/K/V slice one buffer."""
    batch, seq_len, h_k, d_k = query.shape
    n_h = key.shape[3] if key.ndim == 5 else 1
    h_v = value.shape[2]
    d_v = value.shape[-1]
    q_dim = h_k * d_k
    k_dim = h_k * n_h * d_k
    v_dim = h_v * n_h * d_v
    q_inner_ok = _tail_is_contiguous(query)
    k_inner_ok = _tail_is_contiguous(key)
    v_inner_ok = _tail_is_contiguous(value)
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
        and key.storage_offset() == query.storage_offset() + q_dim
        and value.storage_offset() == key.storage_offset() + k_dim
    ):
        return torch.as_strided(
            query,
            (batch, seq_len, q_dim + k_dim + v_dim),
            (query.stride(0), query.stride(1), 1),
            storage_offset=query.storage_offset(),
        )
    return torch.cat(
        (
            query.flatten(2) if q_inner_ok else query.reshape(batch, seq_len, q_dim),
            key.flatten(2) if k_inner_ok else key.reshape(batch, seq_len, k_dim),
            value.flatten(2) if v_inner_ok else value.reshape(batch, seq_len, v_dim),
        ),
        dim=-1,
    )


def launch_gated_delta_net(  # noqa: PLR0913 - validated gated_delta_net operand surface
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    decay_lower_bound: float | None = None,
    scale: float,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    norm: Norm | None = None,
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
    conv_activation: Literal["silu"] | None = "silu",
    update_pending: bool = False,
    backend: RecurrentBackend | None = None,
) -> torch.Tensor:
    """Launch pure-Triton Gated DeltaNet / Gated DeltaProduct kernels on ``query.device``."""
    target = _require_recurrent_target(query.device, operator="gated_delta_net")
    batch, seq_len, h_k, d_k = query.shape
    key, value, beta, pending_key, pending_value, pending_beta = _squeeze_unit_step(
        key, value, beta, pending_key, pending_value, pending_beta
    )
    n_h = key.shape[3] if key.ndim == 5 else 1
    h_v = value.shape[2]
    d_v = value.shape[-1]
    if not can_launch_gdn(d_k):
        raise ValueError(
            f"gated_delta_net requires 1 <= d_k <= 256 for Triton execution, got d_k={d_k}"
        )

    if batch == 0:
        return torch.empty((0, seq_len, h_v, d_v), dtype=query.dtype, device=query.device)
    has_state = state is not None and state.shape[0] > 0
    has_pending = pending_key is not None and pending_key.shape[1] > 0
    if seq_len == 0 and not (has_state and has_pending):
        return torch.empty((batch, 0, h_v, d_v), dtype=query.dtype, device=query.device)

    be = select_recurrent_backend(target, backend)
    out_norm = norm

    commit_conv = commit or update_pending
    # Fuse conv1d inline into gdn_recurrent_kernel when K <= 4, dilation == 1, and any
    # conv_state writeback is cross-CTA race-free (read-only verify, stateless, or ring slots
    # written by this step do not overlap the (K - 1) history slots read by peer CTAs).
    fuse_conv = (
        conv_weight is not None
        and 1 <= seq_len < GDN_CHUNK_MIN_SEQ_LEN
        and conv_dilation == 1
        and conv_weight.shape[1] <= GDN_FUSED_CONV_MAX_K
        and (
            conv_state is None
            or not commit_conv
            or conv_weight.shape[1] <= 1
            or conv_state.shape[0] == 0
            or conv_state.shape[1] >= (conv_weight.shape[1] - 1) + seq_len
        )
    )
    if conv_weight is not None and seq_len > 0 and not fuse_conv:
        q_dim = h_k * d_k
        k_dim = h_k * n_h * d_k
        qkv = _pack_qkv_for_conv(query, key, value)
        qkv_conv = launch_causal_conv1d(
            qkv,
            conv_weight,
            conv_bias,
            dilation=conv_dilation,
            activation=conv_activation,
            conv_state=conv_state,
            conv_state_pos=conv_state_pos,
            state_indices=state_indices,
            commit=commit_conv,
            backend=be,
        )
        query = qkv_conv[:, :, :q_dim].view(query.shape)
        key = qkv_conv[:, :, q_dim : q_dim + k_dim].view(key.shape)
        value = qkv_conv[:, :, q_dim + k_dim :].view(value.shape)

    # Keep indexed pending replay on the fused recurrent path so out-of-range guard
    # slots retain their replayed state in registers while skipping state writeback.
    if (
        seq_len < GDN_CHUNK_MIN_SEQ_LEN
        or d_k > GDN_CHUNK_MAX_DK
        or (has_pending and has_state and state_indices is not None)
    ):
        output, norm_fused = _launch_gdn_recurrent(
            query,
            key,
            value,
            g,
            beta,
            target=target,
            backend=be,
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=decay_lower_bound,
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
            conv_activation=conv_activation,
            update_pending=update_pending,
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
                target=target,
                backend=be,
                a_log=a_log,
                dt_bias=dt_bias,
                decay_lower_bound=decay_lower_bound,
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
            target=target,
            backend=be,
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=decay_lower_bound,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            l2norm_eps=l2norm_eps,
            out_norm=out_norm,
            state=chunk_state,
            state_indices=chunk_state_indices,
            commit=chunk_commit,
        )
        if update_pending and has_pending:
            assert pending_key is not None
            assert pending_value is not None
            assert pending_beta is not None
            update_gdn_pending_buffers(
                pending_key,
                pending_value,
                pending_g,
                pending_beta,
                key,
                value,
                g,
                beta,
                seq_len,
            )

    if out_norm is not None and not norm_fused and seq_len > 0:
        return _apply_out_norm_fallback(output, out_norm, output_dtype=query.dtype)
    return output


def can_launch_softplus_decay_gates(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return whether ``softplus_decay_gates_kernel`` can launch zero-copy for ``a`` and ``b``."""
    return a.shape[-1] > 0 and collapse_outer_dims(a, b) is not None


def launch_softplus_decay_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    *,
    decay_lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused pure-Triton decay and update gate computation on ``a.device``."""
    if not torch.compiler.is_compiling():
        _require_recurrent_target(a.device, operator="softplus_decay_gates")
    collapsed = collapse_outer_dims(a, b)
    assert collapsed is not None
    total_rows, is_2d_strided, n1, n2, sa0, sa1, sa2, sb0, sb1, sb2 = collapsed
    num_heads = int(a.shape[-1])
    g_out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    beta_out = torch.empty(b.shape, dtype=torch.float32, device=b.device)

    block_h = max(16, min(1024, next_pow2(num_heads)))
    num_warps = 1 if block_h <= 64 else (2 if block_h <= 256 else 4)
    has_dt_bias = dt_bias is not None
    has_decay_lower_bound = decay_lower_bound is not None
    decay_lower_bound_val = 0.0 if decay_lower_bound is None else decay_lower_bound
    # Pass a_log as a non-None dummy pointer when dt_bias is None for Dynamo direct capture.
    dt_arg = dt_bias if dt_bias is not None else a_log
    sdt_bias = dt_bias.stride(0) if dt_bias is not None else 0

    with device_context(a.device):
        kernels.softplus_decay_gates_kernel[(total_rows, _cdiv(num_heads, block_h))](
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
            decay_lower_bound_val,
            is_2d_strided=is_2d_strided,
            has_dt_bias=has_dt_bias,
            has_decay_lower_bound=has_decay_lower_bound,
            block_h=block_h,
            num_warps=num_warps,
        )
    return g_out, beta_out


__all__ = [
    "can_launch_gdn",
    "can_launch_softplus_decay_gates",
    "launch_causal_conv1d",
    "launch_gated_delta_net",
    "launch_softplus_decay_gates",
    "select_recurrent_backend",
]
