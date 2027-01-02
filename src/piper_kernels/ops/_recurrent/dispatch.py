"""Shared host orchestration, vendor routing, and kernel launches for recurrent ops."""

# Gluon/Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import torch

from piper_kernels._norm import Norm
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import acquire_last_cta_counters, cdiv, device_context
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count

from . import kernels
from ._amd.backend import BACKEND as _AMD_BACKEND
from ._conv1d_dispatch import (
    can_launch_softplus_decay_gates,
    launch_causal_conv1d_commit_state,
    launch_causal_conv1d_impl,
    launch_softplus_decay_gates,
    pack_qkv_for_conv,
    require_recurrent_target,
    stride0,
    strides,
)
from ._gdn_chunk_dispatch import (
    GdnLaunchSpec,
    apply_out_norm_fallback,
    gdn_wy_bytes_per_block,
    launch_gdn_chunked,
    transfer_gdn_state_slots,
    unpack_out_norm,
)
from ._nvidia.backend import BACKEND as _NVIDIA_BACKEND
from ._planning import next_pow2
from .contracts import (
    CONV1D_STEP_MAX_SEQ_LEN,
    GDN_CHUNK_MAX_DK,
    GDN_CHUNK_MIN_SEQ_LEN,
    GDN_RECURRENT_MAX_DK,
    CausalConv1dInputs,
    GdnRecurrentInputs,
    GdnRecurrentPlan,
    RecurrentBackend,
)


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
    target = require_recurrent_target(x.device, operator="causal_conv1d")
    batch, seq_len, channels = x.shape
    plan = select_recurrent_backend(target, backend).plan_conv1d(
        target,
        CausalConv1dInputs(channels=channels, seq_len=seq_len, batch=batch),
        num_sms=device_multiprocessor_count(x.device),
    )
    return launch_causal_conv1d_impl(
        x,
        weight_2d,
        bias,
        dilation=dilation,
        activation=activation,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
        commit=commit,
        plan=plan,
    )


def commit_causal_conv1d_state(
    x: torch.Tensor,
    *,
    state_len: int,
    conv_state: torch.Tensor,
    conv_state_pos: torch.Tensor,
    state_indices: torch.Tensor | None,
    ring_offset: int = 0,
    backend: RecurrentBackend | None = None,
) -> None:
    """Commit tokens from ``x`` into ring ``conv_state`` at ``conv_state_pos + ring_offset``."""
    target = require_recurrent_target(x.device, operator="causal_conv1d")
    batch, seq_len, channels = x.shape
    plan = select_recurrent_backend(target, backend).plan_conv1d(
        target,
        CausalConv1dInputs(channels=channels, seq_len=seq_len, batch=batch),
        num_sms=device_multiprocessor_count(x.device),
    )
    launch_causal_conv1d_commit_state(
        x,
        state_len=state_len,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
        plan=plan,
        ring_offset=ring_offset,
    )


def _launch_gdn_recurrent(
    spec: GdnLaunchSpec,
    *,
    rec_plan: GdnRecurrentPlan | None = None,
    pdl_wait: bool = False,
) -> tuple[torch.Tensor, bool]:
    query, key, value, g, beta = spec.query, spec.key, spec.value, spec.g, spec.beta
    a_log, dt_bias = spec.a_log, spec.dt_bias
    seq_len = spec.seq_len
    state, state_indices = spec.state, spec.state_indices
    pending_key, pending_value = spec.pending_key, spec.pending_value
    pending_g, pending_beta, pending_len = spec.pending_g, spec.pending_beta, spec.pending_len
    batch, _, h_k, d_k = query.shape
    n_h = key.shape[3]
    h_v = value.shape[2]
    d_v = value.shape[4]
    gqa_ratio = h_v // h_k

    has_g = g is not None
    fuse_softplus = a_log is not None
    has_dt_bias = fuse_softplus and dt_bias is not None
    has_decay_lower_bound = has_g and spec.decay_lower_bound is not None
    decay_lower_bound_val = 0.0 if spec.decay_lower_bound is None else float(spec.decay_lower_bound)
    has_state = state is not None and state.shape[0] > 0
    has_state_indices = has_state and state_indices is not None
    has_pending = pending_key is not None and pending_key.shape[1] > 0
    do_update_pending = spec.update_pending and has_pending and seq_len > 0

    want_norm = spec.out_norm is not None and seq_len > 0
    # Keep block_k >= 32 so wave32 Gluon K-layouts always have block_k // tpw_k >= 1.
    block_k = max(32, next_pow2(d_k))
    if rec_plan is None:
        rec_plan = spec.backend.plan_gdn_recurrent(
            spec.target,
            GdnRecurrentInputs(block_k=block_k, d_v=d_v, parallel_heads=batch * h_v),
            num_sms=device_multiprocessor_count(query.device),
        )
    block_v = rec_plan.block_v
    num_warps = rec_plan.num_warps
    fuse_norm = want_norm and block_v >= d_v
    grid_v = cdiv(d_v, block_v)
    # Preserve FP32 activations until parallel post-pass RMSNorm runs when V is split.
    out_dtype = query.dtype if (not want_norm or fuse_norm) else torch.float32
    output = torch.empty((batch, seq_len, h_v, d_v), dtype=out_dtype, device=query.device)
    na = unpack_out_norm(spec.out_norm, fuse_norm=fuse_norm)

    state_strides = strides(state if has_state else None, 4)
    num_slots = state.shape[0] if has_state and state is not None else 0
    stride_si = stride0(state_indices) if has_state_indices else 0
    pend_cap = pending_key.shape[1] if has_pending and pending_key is not None else 0

    pk_multi_cta = do_update_pending and ((gqa_ratio > 1) or (grid_v > 1))
    ab_multi_cta = do_update_pending and (gqa_ratio > 1) and (grid_v > 1)
    ab_bar_off = (batch * h_k) if pk_multi_cta else 0
    total_bar_count = ab_bar_off + ((batch * h_v) if ab_multi_cta else 0)
    bar_buf = (
        acquire_last_cta_counters(query.device, total_bar_count) if total_bar_count > 0 else None
    )
    coop_grid_v = grid_v if do_update_pending else 1

    # Single-CTA pending_* writeback (pk_multi_cta=False) separates intra-CTA global reads
    # from writes with gl.barrier(); stripping global waits there causes a WAR race on RDNA4.
    extra_opts: dict[str, object] = {
        **lds_only_fence_options(spec.target, allow=pk_multi_cta or not do_update_pending)
    }
    if rec_plan.maxnreg is not None:
        extra_opts["maxnreg"] = rec_plan.maxnreg
    if pdl_wait:
        extra_opts["launch_pdl"] = True

    with device_context(query.device):
        kernels.gdn_recurrent_kernel[(batch * h_v, grid_v)](
            query,
            key,
            value,
            g if has_g else None,
            beta,
            a_log if fuse_softplus else None,
            dt_bias if has_dt_bias else None,
            na.weight,
            na.gate,
            state if has_state else None,
            state_indices if has_state_indices else None,
            pending_key if has_pending else None,
            pending_value if has_pending else None,
            pending_g if (has_pending and has_g) else None,
            pending_beta if has_pending else None,
            pending_len if has_pending else None,
            bar_buf,
            output,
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
            spec.scale,
            decay_lower_bound_val,
            spec.l2norm_eps,
            na.eps,
            na.weight_offset,
            *query.stride(),
            *key.stride(),
            *value.stride(),
            *strides(g if has_g else None, 3),
            *beta.stride(),
            stride0(a_log if fuse_softplus else None),
            stride0(dt_bias if has_dt_bias else None),
            *na.strides,
            *state_strides,
            stride_si,
            *strides(pending_key if has_pending else None, 5),
            *strides(pending_value if has_pending else None, 5),
            *strides(pending_g if has_pending else None, 3),
            *strides(pending_beta if has_pending else None, 4),
            stride0(pending_len if has_pending else None),
            has_g=has_g,
            fuse_softplus=fuse_softplus,
            has_dt_bias=has_dt_bias,
            has_decay_lower_bound=has_decay_lower_bound,
            allow_neg_eigval=spec.allow_neg_eigval,
            use_qk_l2norm=spec.use_qk_l2norm,
            fuse_norm=fuse_norm,
            has_norm_weight=na.has_weight,
            has_norm_gate=na.has_gate,
            norm_gate_silu=na.gate_silu,
            norm_before_gate=na.norm_before_gate,
            has_state=has_state,
            has_state_indices=has_state_indices,
            has_pending=has_pending,
            update_pending=do_update_pending,
            pk_multi_cta=pk_multi_cta,
            ab_multi_cta=ab_multi_cta,
            commit_x=spec.commit,
            accelerator_backend=spec.target.backend,
            block_k=block_k,
            block_v=block_v,
            grid_v=coop_grid_v,
            num_warps_c=num_warps,
            pdl_wait=pdl_wait,
            num_warps=num_warps,
            **extra_opts,
        )
    return output, fuse_norm


def _unsqueeze_unit_step(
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
    """Normalize 4-D single-step operands to 5-D (``n_h = 1``) via zero-copy views."""
    if key.ndim == 5:
        return key, value, beta, pending_key, pending_value, pending_beta
    return (
        key.unsqueeze(3),
        value.unsqueeze(3),
        beta.unsqueeze(3),
        pending_key.unsqueeze(3) if pending_key is not None else None,
        pending_value.unsqueeze(3) if pending_value is not None else None,
        pending_beta.unsqueeze(3) if pending_beta is not None else None,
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
    allow_neg_eigval: bool = False,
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
    workspace_bytes: int | None = None,
    backend: RecurrentBackend | None = None,
) -> torch.Tensor:
    """Launch Gated DeltaNet / Gated DeltaProduct GPU kernels on ``query.device``."""
    target = require_recurrent_target(query.device, operator="gated_delta_net")
    batch, seq_len, h_k, d_k = query.shape
    key, value, beta, pending_key, pending_value, pending_beta = _unsqueeze_unit_step(
        key, value, beta, pending_key, pending_value, pending_beta
    )
    n_h = key.shape[3]
    h_v = value.shape[2]
    d_v = value.shape[4]
    if not (1 <= d_k <= GDN_RECURRENT_MAX_DK):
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
    num_sms = device_multiprocessor_count(query.device)

    # Keep indexed pending replay on the recurrent path so out-of-range guard slots retain
    # their replayed state in registers while skipping state writeback.
    use_recurrent = (
        seq_len < GDN_CHUNK_MIN_SEQ_LEN
        or d_k > GDN_CHUNK_MAX_DK
        or (has_pending and has_state and state_indices is not None)
    )
    rec_plan = (
        be.plan_gdn_recurrent(
            target,
            GdnRecurrentInputs(
                block_k=max(32, next_pow2(d_k)), d_v=d_v, parallel_heads=batch * h_v
            ),
            num_sms=num_sms,
        )
        if use_recurrent
        else None
    )
    use_conv_pdl = (
        conv_weight is not None
        and 0 < seq_len <= CONV1D_STEP_MAX_SEQ_LEN
        and rec_plan is not None
        and rec_plan.use_pdl
    )

    spec = GdnLaunchSpec(
        query=query,
        key=key,
        value=value,
        g=g,
        beta=beta,
        target=target,
        backend=be,
        a_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=decay_lower_bound,
        allow_neg_eigval=allow_neg_eigval,
        seq_len=seq_len,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
        out_norm=norm,
        state=state,
        state_indices=state_indices,
        pending_key=pending_key,
        pending_value=pending_value,
        pending_g=pending_g,
        pending_beta=pending_beta,
        pending_len=pending_len,
        commit=commit,
        update_pending=update_pending,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        conv_dilation=conv_dilation,
        conv_activation=conv_activation,
        workspace_bytes=workspace_bytes,
    )

    if use_recurrent:
        if conv_weight is not None and seq_len > 0:
            q_dim = h_k * d_k
            k_dim = h_k * n_h * d_k
            qkv = pack_qkv_for_conv(query, key, value)
            conv_plan = be.plan_conv1d(
                target,
                CausalConv1dInputs(channels=qkv.shape[2], seq_len=seq_len, batch=batch),
                num_sms=num_sms,
            )
            qkv_conv = launch_causal_conv1d_impl(
                qkv,
                conv_weight,
                conv_bias,
                dilation=conv_dilation,
                activation=conv_activation,
                conv_state=conv_state,
                conv_state_pos=conv_state_pos,
                state_indices=state_indices,
                commit=commit or update_pending,
                plan=conv_plan,
                use_pdl=use_conv_pdl,
            )
            spec = replace(
                spec,
                query=qkv_conv[:, :, :q_dim].view(query.shape),
                key=qkv_conv[:, :, q_dim : q_dim + k_dim].view(key.shape),
                value=qkv_conv[:, :, q_dim + k_dim :].view(value.shape),
            )

        output, norm_fused = _launch_gdn_recurrent(spec, rec_plan=rec_plan, pdl_wait=use_conv_pdl)
        if norm is not None and not norm_fused and seq_len > 0:
            return apply_out_norm_fallback(output, norm, output_dtype=query.dtype)
        return output

    initial_state: torch.Tensor | None = None
    if has_pending:
        replay_spec = spec
        if not has_state:
            initial_state = torch.zeros(
                (batch, h_v, d_k, d_v), dtype=torch.float32, device=query.device
            )
            replay_spec = replace(spec, state=initial_state, state_indices=None)
        _launch_gdn_recurrent(
            replace(
                replay_spec,
                seq_len=0,
                out_norm=None,
                commit=True,
                update_pending=False,
            )
        )

    return launch_gdn_chunked(spec, initial_state=initial_state)


__all__ = [
    "can_launch_softplus_decay_gates",
    "commit_causal_conv1d_state",
    "gdn_wy_bytes_per_block",
    "launch_causal_conv1d",
    "launch_gated_delta_net",
    "launch_softplus_decay_gates",
    "select_recurrent_backend",
    "transfer_gdn_state_slots",
]
