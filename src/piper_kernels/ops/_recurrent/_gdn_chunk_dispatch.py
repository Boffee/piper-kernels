"""Host scratch allocation and windowed multi-stage launches for chunked WY Gated DeltaNet."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from piper_kernels._norm import Norm, can_launch_norm, norm_reference, norm_triton
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import cdiv, device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import DEFAULT_WORKSPACE_BYTES, balance_chunk_size

from . import kernels
from ._conv1d_dispatch import (
    QkvConvWindowState,
    commit_qkv_conv_windows,
    eval_qkv_conv_window,
    prepare_qkv_conv_window,
    stride0,
    strides,
    try_pack_qkv_zero_copy,
)
from ._planning import next_pow2
from .contracts import (
    GDN_CHUNK_PREP_BLOCK_T,
    GDN_CHUNK_PREP_WARPS,
    GDN_CHUNK_SIZE,
    GDN_CHUNK_TRIL_WARPS,
    GdnChunkInputs,
    GdnChunkPlan,
    GdnDtypeKey,
    RecurrentBackend,
)
from .reference import update_gdn_pending_buffers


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


def apply_out_norm_fallback(
    raw_output: torch.Tensor,
    out_norm: Norm,
    *,
    output_dtype: torch.dtype,
    out: torch.Tensor | None = None,
    contiguous_scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply FP32 output RMSNorm + optional gate before casting to ``output_dtype``."""
    gate = out_norm._gate
    use_triton = (gate is None or gate.stride(-1) == 1) and can_launch_norm(raw_output, gate, None)
    if use_triton:
        if out is not None and out.is_contiguous():
            dest = out
        elif contiguous_scratch is not None:
            dest = contiguous_scratch[: raw_output.numel()].view(raw_output.shape)
        else:
            dest = torch.empty(raw_output.shape, dtype=output_dtype, device=raw_output.device)
        result = norm_triton(raw_output, out_norm, out=dest)
    else:
        result = norm_reference(raw_output, out_norm).to(output_dtype)
    if out is not None and result is not out:
        out.copy_(result)
        return out
    return result


def _slice_out_norm(out_norm: Norm | None, start: int, stop: int) -> Norm | None:
    if out_norm is None or out_norm._gate is None:
        return out_norm
    if start == 0 and stop == out_norm._gate.shape[1]:
        return out_norm
    return out_norm._with_gate(out_norm._gate[:, start:stop])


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
    conv_weight: torch.Tensor | None = None
    conv_bias: torch.Tensor | None = None
    conv_state: torch.Tensor | None = None
    conv_state_pos: torch.Tensor | None = None
    conv_dilation: int = 1
    conv_activation: Literal["silu"] | None = "silu"
    workspace_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class _GdnChunkScratch:
    """Reusable capacity-sized scratch tensors shared across chunked GDN windows."""

    q_prep: torch.Tensor
    k_prep: torch.Tensor
    g_cum: torch.Tensor | None
    a_buf: torch.Tensor
    t_buf: torch.Tensor
    w_buf: torch.Tensor
    u_buf: torch.Tensor
    h_buf: torch.Tensor
    v_new_buf: torch.Tensor


def gdn_wy_bytes_per_block(
    *,
    batch: int,
    h_k: int,
    d_k: int,
    h_v: int,
    d_v: int,
    n_h: int,
    elem_bytes: int,
    has_g: bool,
) -> int:
    """Return exact WY chunk-scratch bytes allocated per aligned ``GDN_CHUNK_SIZE`` block."""
    block_tokens = GDN_CHUNK_SIZE
    dp_per_block = block_tokens * n_h
    return (
        batch * h_k * block_tokens * d_k * elem_bytes  # q_prep
        + batch * h_k * dp_per_block * d_k * elem_bytes  # k_prep
        + (batch * h_v * dp_per_block * 4 if has_g else 0)  # g_cum
        + batch * h_v * n_h * (block_tokens * block_tokens) * 4  # a_buf
        + batch * h_v * n_h * (block_tokens * block_tokens) * elem_bytes  # t_buf
        + batch * h_v * dp_per_block * d_k * elem_bytes  # w_buf
        + batch * h_v * dp_per_block * d_v * 4  # u_buf
        + batch * h_v * d_k * d_v * elem_bytes  # h_buf
        + batch * h_v * dp_per_block * d_v * elem_bytes  # v_new_buf
    )


def gdn_chunk_bytes_per_block(
    spec: GdnLaunchSpec,
    *,
    conv_zero_copy: bool,
    has_unfused_norm: bool,
) -> int:
    """Return exact scratch bytes allocated per aligned ``GDN_CHUNK_SIZE``-token block."""
    batch, _, h_k, d_k = spec.query.shape
    n_h = spec.key.shape[3]
    h_v = spec.value.shape[2]
    d_v = spec.value.shape[4]
    elem_bytes = spec.query.dtype.itemsize
    block_tokens = GDN_CHUNK_SIZE
    wy_bytes = gdn_wy_bytes_per_block(
        batch=batch,
        h_k=h_k,
        d_k=d_k,
        h_v=h_v,
        d_v=d_v,
        n_h=n_h,
        elem_bytes=elem_bytes,
        has_g=spec.g is not None,
    )
    conv_bytes = 0
    if spec.conv_weight is not None:
        conv_channels = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
        conv_buffers = 1 if conv_zero_copy else 2
        conv_bytes = conv_buffers * batch * block_tokens * conv_channels * elem_bytes
    norm_bytes = 0
    if has_unfused_norm:
        norm_bytes = batch * block_tokens * h_v * d_v * (4 + (0 if batch == 1 else elem_bytes))
    return wy_bytes + conv_bytes + norm_bytes


def select_gdn_chunk_window_tokens(
    seq_len: int,
    *,
    bytes_per_block: int,
    workspace_bytes: int | None = None,
) -> int:
    """Choose a balanced ``GDN_CHUNK_SIZE``-aligned sequence window fitting ``workspace_bytes``."""
    budget = DEFAULT_WORKSPACE_BYTES if workspace_bytes is None else workspace_bytes
    max_blocks = max(1, budget // max(1, bytes_per_block))
    return balance_chunk_size(seq_len, max_blocks * GDN_CHUNK_SIZE, alignment=GDN_CHUNK_SIZE)


def _alloc_gdn_chunk_buffers(
    batch: int,
    capacity: int,
    n_h: int,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    *,
    has_g: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> _GdnChunkScratch:
    """Allocate head-major scratch buffers sized to one ``capacity``-token window."""
    cap_dp = capacity * n_h
    num_tok_chunks = cdiv(capacity, GDN_CHUNK_SIZE)
    num_dp_chunks = cdiv(cap_dp, GDN_CHUNK_SIZE)
    q_prep = torch.empty((batch, h_k, capacity, d_k), dtype=dtype, device=device).transpose(1, 2)
    k_prep = torch.empty((batch, h_k, cap_dp, d_k), dtype=dtype, device=device).transpose(1, 2)
    g_cum = (
        torch.empty((batch, h_v, cap_dp), dtype=torch.float32, device=device).transpose(1, 2)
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
    w_buf = torch.empty((batch, h_v, cap_dp, d_k), dtype=dtype, device=device).transpose(1, 2)
    # Keep U in FP32 until after u_tile - ws subtraction so large canceling residuals do not
    # overflow FP16 or lose mantissa precision before subtracting the prior-state term.
    u_buf = torch.empty((batch, h_v, cap_dp, d_v), dtype=torch.float32, device=device).transpose(
        1, 2
    )
    h_buf = torch.empty((batch * h_v, num_tok_chunks, d_k, d_v), dtype=dtype, device=device)
    v_new_buf = torch.empty((batch, h_v, cap_dp, d_v), dtype=dtype, device=device).transpose(1, 2)
    return _GdnChunkScratch(
        q_prep=q_prep,
        k_prep=k_prep,
        g_cum=g_cum,
        a_buf=a_buf,
        t_buf=t_buf,
        w_buf=w_buf,
        u_buf=u_buf,
        h_buf=h_buf,
        v_new_buf=v_new_buf,
    )


def _launch_gdn_chunk_window(  # noqa: PLR0913 - launches stages 0-4 on one sequence window
    spec: GdnLaunchSpec,
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    out_norm: Norm | None,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    commit: bool,
    out_buf: torch.Tensor,
    scratch: _GdnChunkScratch,
    plan: GdnChunkPlan,
    block_k: int,
    scan_has_k2: bool,
    scan_slice_k: int,
    fuse_norm: bool,
    fence_opts: dict[str, object],
) -> None:
    """Launch Stages 0-4 of chunked WY GDN for one sequence window into ``out_buf``."""
    batch, win_len, h_k, d_k = query.shape
    n_h = key.shape[3]
    h_v = value.shape[2]
    d_v = value.shape[4]
    gqa_ratio = h_v // h_k
    is_fp32 = query.dtype is torch.float32
    has_g = g is not None
    fuse_softplus = spec.a_log is not None
    has_dt_bias = fuse_softplus and spec.dt_bias is not None
    has_decay_lower_bound = has_g and spec.decay_lower_bound is not None
    decay_lower_bound_val = 0.0 if spec.decay_lower_bound is None else float(spec.decay_lower_bound)

    has_state = state is not None and state.shape[0] > 0
    has_state_indices = has_state and state_indices is not None

    win_dp = win_len * n_h
    num_tok_chunks = cdiv(win_len, GDN_CHUNK_SIZE)
    num_dp_chunks = cdiv(win_dp, GDN_CHUNK_SIZE)

    q_prep = scratch.q_prep[:, :win_len]
    k_prep = scratch.k_prep[:, :win_dp]
    g_cum = None if scratch.g_cum is None else scratch.g_cum[:, :win_dp]
    a_buf = scratch.a_buf[:, :num_dp_chunks]
    t_buf = scratch.t_buf[:, :num_dp_chunks]
    w_buf = scratch.w_buf[:, :win_dp]
    u_buf = scratch.u_buf[:, :win_dp]
    h_buf = scratch.h_buf[:, :num_tok_chunks]
    v_new_buf = scratch.v_new_buf[:, :win_dp]

    na = unpack_out_norm(out_norm, fuse_norm=fuse_norm)
    g_strides = strides(g, 3)
    stride_alog = stride0(spec.a_log)
    stride_dt = stride0(spec.dt_bias) if has_dt_bias else 0
    gc_strides = strides(g_cum, 3)
    state_strides = strides(state if has_state else None, 4)
    num_slots = state.shape[0] if (has_state and state is not None) else 0
    stride_si = stride0(state_indices) if has_state_indices else 0

    with device_context(query.device):
        # Stage 0: Coalesce and optionally L2-normalize Q and K once across H_k heads.
        kernels.gdn_prepare_qk_kernel[(batch * h_k, cdiv(win_len, GDN_CHUNK_PREP_BLOCK_T))](
            query,
            key,
            q_prep,
            k_prep,
            win_len,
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
            **fence_opts,
        )

        # Stage 1A + 1B: Chunk cumsum G, strictly lower A, and 64x64 T = (I + A)^{-1}.
        kernels.gdn_chunk_kkt_cumsum_kernel[(batch * h_v, num_dp_chunks)](
            k_prep,
            g if has_g else None,
            beta,
            spec.a_log if fuse_softplus else None,
            spec.dt_bias if has_dt_bias else None,
            g_cum if has_g else None,
            a_buf,
            win_dp,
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
            win_dp,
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
            win_dp,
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
        out_grid = (batch * h_v, num_tok_chunks, cdiv(d_v, plan.out_block_v))
        kernels.gdn_chunk_output_kernel[out_grid](
            q_prep,
            k_prep,
            h_buf,
            v_new_buf,
            g if has_g else None,
            spec.a_log if fuse_softplus else None,
            spec.dt_bias if has_dt_bias else None,
            na.weight,
            na.gate,
            out_buf,
            win_len,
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
            *out_buf.stride()[:3],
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


_STATE_TRANSFER_BLOCK_N = 256


def transfer_gdn_state_slots(
    carry_state: torch.Tensor,
    user_state: torch.Tensor,
    state_indices: torch.Tensor | None,
    *,
    to_carry: bool,
) -> None:
    """Copy or indexed-gather/scatter between ``user_state`` and contiguous FP32 ``carry_state``."""
    if state_indices is None:
        if to_carry:
            carry_state.copy_(user_state)
        else:
            user_state.copy_(carry_state)
        return
    batch, h_v, d_k, d_v = carry_state.shape
    grid = (batch * h_v, cdiv(d_k * d_v, _STATE_TRANSFER_BLOCK_N))
    with device_context(carry_state.device):
        kernels.gdn_state_slot_transfer_kernel[grid](
            user_state,
            carry_state,
            state_indices,
            user_state.shape[0],
            h_v,
            d_k,
            d_v,
            *user_state.stride(),
            stride0(state_indices),
            to_carry=to_carry,
            block_n=_STATE_TRANSFER_BLOCK_N,
            num_warps=4,
        )


def _init_carry_state(spec: GdnLaunchSpec) -> torch.Tensor:
    """Allocate and initialize contiguous FP32 carry state for multi-window GDN prefill."""
    batch, _, _, d_k = spec.query.shape
    h_v, d_v = spec.value.shape[2], spec.value.shape[4]
    device = spec.query.device
    if spec.state is None or spec.state.shape[0] == 0:
        return torch.zeros((batch, h_v, d_k, d_v), dtype=torch.float32, device=device)
    carry_state = torch.empty((batch, h_v, d_k, d_v), dtype=torch.float32, device=device)
    transfer_gdn_state_slots(carry_state, spec.state, spec.state_indices, to_carry=True)
    return carry_state


@dataclass(frozen=True, slots=True)
class _GdnChunkWindowContext:
    """Preallocated workspace buffers and resolved plans shared across GDN sequence windows."""

    window_tokens: int
    scratch: _GdnChunkScratch
    carry_state: torch.Tensor | None
    raw_out_flat: torch.Tensor | None
    norm_out_flat: torch.Tensor | None
    conv: QkvConvWindowState | None


def _prepare_gdn_chunk_context(
    spec: GdnLaunchSpec,
    *,
    has_unfused_norm: bool,
    initial_state: torch.Tensor | None = None,
) -> _GdnChunkWindowContext:
    """Plan balanced window size and allocate reusable buffers for ``launch_gdn_chunked``."""
    query, key, value = spec.query, spec.key, spec.value
    batch, seq_len, h_k, d_k = query.shape
    n_h = key.shape[3]
    h_v, d_v = value.shape[2], value.shape[4]
    device, dtype = query.device, query.dtype

    qkv_full = try_pack_qkv_zero_copy(query, key, value) if spec.conv_weight is not None else None
    bytes_per_block = gdn_chunk_bytes_per_block(
        spec,
        conv_zero_copy=qkv_full is not None,
        has_unfused_norm=has_unfused_norm,
    )
    window_tokens = select_gdn_chunk_window_tokens(
        seq_len,
        bytes_per_block=bytes_per_block,
        workspace_bytes=spec.workspace_bytes,
    )
    multi_window = seq_len > window_tokens
    capacity = min(seq_len, window_tokens)
    scratch = _alloc_gdn_chunk_buffers(
        batch,
        capacity,
        n_h,
        h_k,
        h_v,
        d_k,
        d_v,
        has_g=spec.g is not None,
        dtype=dtype,
        device=device,
    )
    carry_state = (
        (initial_state if initial_state is not None else _init_carry_state(spec))
        if multi_window
        else None
    )
    raw_out_flat = (
        torch.empty((batch * capacity * h_v * d_v,), dtype=torch.float32, device=device)
        if has_unfused_norm
        else None
    )
    norm_out_flat = (
        torch.empty((batch * capacity * h_v * d_v,), dtype=dtype, device=device)
        if has_unfused_norm and multi_window and batch > 1
        else None
    )
    conv = (
        prepare_qkv_conv_window(
            query,
            key,
            value,
            qkv_full=qkv_full,
            weight_2d=spec.conv_weight,
            dilation=spec.conv_dilation,
            capacity=capacity,
            target=spec.target,
            backend=spec.backend,
        )
        if spec.conv_weight is not None
        else None
    )
    return _GdnChunkWindowContext(
        window_tokens=window_tokens,
        scratch=scratch,
        carry_state=carry_state,
        raw_out_flat=raw_out_flat,
        norm_out_flat=norm_out_flat,
        conv=conv,
    )


def launch_gdn_chunked(
    spec: GdnLaunchSpec,
    *,
    initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch bounded-workspace chunked WY Gated DeltaNet / DeltaProduct prefill."""
    query, key, value, g, beta = spec.query, spec.key, spec.value, spec.g, spec.beta
    batch, seq_len, _, d_k = query.shape
    h_v, d_v, dtype = value.shape[2], value.shape[4], query.dtype
    has_user_state = initial_state is None and spec.state is not None and spec.state.shape[0] > 0
    gdn_commit = has_user_state and spec.commit
    has_pending = spec.pending_key is not None and spec.pending_key.shape[1] > 0

    block_k = max(16, next_pow2(d_k))
    scan_has_k2 = dtype is torch.float32 and d_k > 64
    scan_slice_k = 64 if scan_has_k2 else block_k
    plan = spec.backend.plan_gdn_chunk(
        spec.target,
        GdnChunkInputs(dtype=_dtype_key(dtype), block_k=block_k, d_v=d_v),
    )
    fuse_norm = spec.out_norm is not None and plan.out_block_v >= d_v
    has_unfused_norm = spec.out_norm is not None and not fuse_norm
    fence_opts = lds_only_fence_options(spec.target)

    ctx = _prepare_gdn_chunk_context(
        spec, has_unfused_norm=has_unfused_norm, initial_state=initial_state
    )
    output = torch.empty((batch, seq_len, h_v, d_v), dtype=dtype, device=query.device)

    for start in range(0, seq_len, ctx.window_tokens):
        stop = min(start + ctx.window_tokens, seq_len)
        win_len, is_last = stop - start, stop == seq_len

        if ctx.conv is not None:
            assert spec.conv_weight is not None
            win_q, win_k, win_v = eval_qkv_conv_window(
                ctx.conv,
                query,
                key,
                value,
                weight_2d=spec.conv_weight,
                bias=spec.conv_bias,
                dilation=spec.conv_dilation,
                activation=spec.conv_activation,
                conv_state=spec.conv_state,
                conv_state_pos=spec.conv_state_pos,
                state_indices=spec.state_indices,
                start=start,
                stop=stop,
            )
        else:
            win_q, win_k, win_v = query[:, start:stop], key[:, start:stop], value[:, start:stop]

        win_g = None if g is None else g[:, start:stop]
        win_beta = beta[:, start:stop]
        win_norm = _slice_out_norm(spec.out_norm, start, stop)

        out_slice = output[:, start:stop]
        if has_unfused_norm:
            assert ctx.raw_out_flat is not None
            win_out = ctx.raw_out_flat[: batch * win_len * h_v * d_v].view(batch, win_len, h_v, d_v)
        else:
            win_out = out_slice

        using_carry = ctx.carry_state is not None
        win_state = (
            ctx.carry_state
            if using_carry
            else (initial_state if initial_state is not None else spec.state)
        )
        win_state_indices = (
            None if (using_carry or initial_state is not None) else spec.state_indices
        )
        win_commit = ((not is_last) or gdn_commit) if using_carry else gdn_commit
        _launch_gdn_chunk_window(
            spec,
            query=win_q,
            key=win_k,
            value=win_v,
            g=win_g,
            beta=win_beta,
            out_norm=win_norm,
            state=win_state,
            state_indices=win_state_indices,
            commit=win_commit,
            out_buf=win_out,
            scratch=ctx.scratch,
            plan=plan,
            block_k=block_k,
            scan_has_k2=scan_has_k2,
            scan_slice_k=scan_slice_k,
            fuse_norm=fuse_norm,
            fence_opts=fence_opts,
        )

        if has_unfused_norm:
            assert win_norm is not None
            apply_out_norm_fallback(
                win_out,
                win_norm,
                output_dtype=dtype,
                out=out_slice,
                contiguous_scratch=ctx.norm_out_flat,
            )

        if spec.update_pending and has_pending:
            assert spec.pending_key is not None
            assert spec.pending_value is not None
            assert spec.pending_beta is not None
            update_gdn_pending_buffers(
                spec.pending_key[:, start:stop],
                spec.pending_value[:, start:stop],
                None if spec.pending_g is None else spec.pending_g[:, start:stop],
                spec.pending_beta[:, start:stop],
                win_k,
                win_v,
                win_g,
                win_beta,
                win_len,
            )

    if ctx.carry_state is not None and gdn_commit:
        assert spec.state is not None
        transfer_gdn_state_slots(ctx.carry_state, spec.state, spec.state_indices, to_carry=False)

    if ctx.conv is not None and (spec.commit or spec.update_pending):
        commit_qkv_conv_windows(
            ctx.conv,
            query,
            key,
            value,
            conv_state=spec.conv_state,
            conv_state_pos=spec.conv_state_pos,
            state_indices=spec.state_indices,
        )

    return output


__all__ = [
    "GdnLaunchSpec",
    "OutNormArgs",
    "apply_out_norm_fallback",
    "gdn_chunk_bytes_per_block",
    "gdn_wy_bytes_per_block",
    "launch_gdn_chunked",
    "select_gdn_chunk_window_tokens",
    "transfer_gdn_state_slots",
    "unpack_out_norm",
]
