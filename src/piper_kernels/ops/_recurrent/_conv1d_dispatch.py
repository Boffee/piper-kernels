"""Host orchestration for ``causal_conv1d``, ``softplus_decay_gates``, and shared helpers."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from piper_kernels._norm import collapse_outer_dims_with_residual
from piper_kernels._triton.runtime import cdiv, device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count

from . import kernels
from ._planning import next_pow2
from .contracts import (
    CONV1D_STEP_MAX_SEQ_LEN,
    CausalConv1dInputs,
    CausalConv1dPlan,
    RecurrentBackend,
)


def strides(tensor: torch.Tensor | None, rank: int) -> tuple[int, ...]:
    """Return ``tensor.stride()`` or a zero tuple of length ``rank`` when ``None``."""
    return tensor.stride() if tensor is not None else (0,) * rank


def stride0(tensor: torch.Tensor | None) -> int:
    """Return ``tensor.stride(0)`` or ``0`` when ``None``."""
    return tensor.stride(0) if tensor is not None else 0


def require_recurrent_target(device: torch.device, *, operator: str) -> AcceleratorTarget:
    """Resolve and validate a supported CUDA or ROCm target for ``operator``."""
    target = AcceleratorTarget.from_device(device)
    if not (target.is_supported and supports_device(device)):
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")
    return target


def _tail_is_contiguous(tensor: torch.Tensor, *, start_dim: int = 2) -> bool:
    """Return whether ``tensor`` is row-major contiguous across dimensions ``start_dim..ndim-1``."""
    expected_stride = 1
    for dim in range(tensor.ndim - 1, start_dim - 1, -1):
        size = tensor.shape[dim]
        if size > 1 and tensor.stride(dim) != expected_stride:
            return False
        expected_stride *= size
    return True


def try_pack_qkv_zero_copy(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> torch.Tensor | None:
    """Return a zero-copy ``[B, T, C]`` QKV view when Q/K/V slice one contiguous buffer."""
    batch, seq_len, h_k, d_k = query.shape
    n_h = key.shape[3] if key.ndim == 5 else 1
    h_v = value.shape[2]
    d_v = value.shape[-1]
    q_dim = h_k * d_k
    k_dim = h_k * n_h * d_k
    v_dim = h_v * n_h * d_v
    if (
        _tail_is_contiguous(query)
        and _tail_is_contiguous(key)
        and _tail_is_contiguous(value)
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
    return None


def pack_qkv_for_conv(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Return ``[B, T, (1 + n_h)*H_k*D_k + n_h*H_v*D_v]``, zero-copy when Q/K/V slice one buffer."""
    packed = try_pack_qkv_zero_copy(query, key, value)
    if packed is not None:
        return packed
    batch, seq_len, h_k, d_k = query.shape
    n_h = key.shape[3] if key.ndim == 5 else 1
    h_v = value.shape[2]
    d_v = value.shape[-1]
    return torch.cat(
        (
            query.reshape(batch, seq_len, h_k * d_k),
            key.reshape(batch, seq_len, h_k * n_h * d_k),
            value.reshape(batch, seq_len, h_v * n_h * d_v),
        ),
        dim=-1,
    )


@dataclass(frozen=True, slots=True)
class _ConvRingMeta:
    has_state: bool
    has_state_indices: bool
    pow2_ring: bool
    num_slots: int
    ring_size: int
    stride_sb: int
    stride_st: int
    stride_sc: int
    stride_cp: int
    stride_si: int


def _unpack_conv_ring_meta(
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    *,
    state_len: int,
) -> _ConvRingMeta:
    has_state = conv_state is not None and state_len > 0 and conv_state.shape[0] > 0
    has_state_indices = has_state and state_indices is not None
    if has_state:
        assert conv_state is not None
        assert conv_state_pos is not None
        stride_sb, stride_st, stride_sc = conv_state.stride()
        num_slots, ring_size = conv_state.shape[0], conv_state.shape[1]
        stride_cp = conv_state_pos.stride(0)
    else:
        stride_sb = stride_st = stride_sc = stride_cp = num_slots = ring_size = 0
    return _ConvRingMeta(
        has_state=has_state,
        has_state_indices=has_state_indices,
        pow2_ring=ring_size > 0 and (ring_size & (ring_size - 1)) == 0,
        num_slots=num_slots,
        ring_size=ring_size,
        stride_sb=stride_sb,
        stride_st=stride_st,
        stride_sc=stride_sc,
        stride_cp=stride_cp,
        stride_si=stride0(state_indices) if has_state_indices else 0,
    )


def launch_causal_conv1d_prefill_window(  # noqa: PLR0913 - validated conv1d window launcher
    x: torch.Tensor,
    weight_2d: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    dilation: int,
    activation: Literal["silu"] | None,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    plan: CausalConv1dPlan,
    out: torch.Tensor,
    t_start: int = 0,
    window_len: int | None = None,
) -> torch.Tensor:
    """Launch multi-CTA causal conv1d prefill for ``[t_start:t_start + window_len]``."""
    batch, seq_len, channels = x.shape
    resolved_window = seq_len - t_start if window_len is None else window_len
    if batch == 0 or resolved_window == 0 or channels == 0:
        return out
    kernel_size = weight_2d.shape[1]
    state_len = (kernel_size - 1) * dilation
    ring = _unpack_conv_ring_meta(conv_state, conv_state_pos, state_indices, state_len=state_len)
    prefill_block_c = plan.prefill_block_c
    grid_prefill = (
        cdiv(channels, prefill_block_c) * batch,
        cdiv(resolved_window, plan.prefill_block_t),
    )
    with device_context(x.device):
        kernels.causal_conv1d_prefill_kernel[grid_prefill](
            x,
            weight_2d,
            bias,
            conv_state if ring.has_state else None,
            conv_state_pos if ring.has_state else None,
            state_indices if ring.has_state_indices else None,
            out,
            seq_len,
            channels,
            kernel_size,
            dilation,
            state_len,
            ring.ring_size,
            ring.num_slots,
            *x.stride(),
            *weight_2d.stride(),
            stride0(bias),
            ring.stride_sb,
            ring.stride_st,
            ring.stride_sc,
            ring.stride_cp,
            ring.stride_si,
            *out.stride(),
            t_start,
            resolved_window,
            has_bias=bias is not None,
            apply_silu=activation == "silu",
            has_state=ring.has_state,
            pow2_ring=ring.pow2_ring,
            has_state_indices=ring.has_state_indices,
            block_c=prefill_block_c,
            block_t=plan.prefill_block_t,
            num_warps=plan.prefill_warps,
        )
    return out


def launch_causal_conv1d_commit_state(
    x: torch.Tensor,
    *,
    state_len: int,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    plan: CausalConv1dPlan,
    ring_offset: int = 0,
) -> None:
    """Commit tokens from ``x`` into ring ``conv_state`` starting at ``conv_state_pos + offset``."""
    batch, seq_len, channels = x.shape
    if batch == 0 or seq_len == 0 or channels == 0:
        return
    ring = _unpack_conv_ring_meta(conv_state, conv_state_pos, state_indices, state_len=state_len)
    if not ring.has_state:
        return
    with device_context(x.device):
        kernels.causal_conv1d_commit_state_kernel[(batch, cdiv(channels, plan.block_c))](
            x,
            conv_state,
            conv_state_pos,
            state_indices if ring.has_state_indices else None,
            seq_len,
            channels,
            state_len,
            ring.ring_size,
            ring.num_slots,
            *x.stride(),
            ring.stride_sb,
            ring.stride_st,
            ring.stride_sc,
            ring.stride_cp,
            ring.stride_si,
            ring_offset,
            pow2_ring=ring.pow2_ring,
            has_state_indices=ring.has_state_indices,
            block_c=plan.block_c,
            num_warps=plan.step_warps,
        )


@dataclass(frozen=True, slots=True)
class QkvConvWindowState:
    """Reusable QKV conv1d window buffer, zero-copy packed view, and resolved plan."""

    qkv_full: torch.Tensor | None
    qkv_buf: torch.Tensor
    plan: CausalConv1dPlan
    state_len: int


def prepare_qkv_conv_window(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    qkv_full: torch.Tensor | None,
    weight_2d: torch.Tensor,
    dilation: int,
    capacity: int,
    target: AcceleratorTarget,
    backend: RecurrentBackend,
) -> QkvConvWindowState:
    """Allocate a capacity-sized ``[B, capacity, C]`` QKV conv buffer and resolve its plan."""
    batch, _, h_k, d_k = query.shape
    n_h = key.shape[3]
    h_v, d_v = value.shape[2], value.shape[4]
    channels = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    plan = backend.plan_conv1d(
        target,
        CausalConv1dInputs(channels=channels, seq_len=capacity, batch=batch),
        num_sms=device_multiprocessor_count(query.device),
    )
    return QkvConvWindowState(
        qkv_full=qkv_full,
        qkv_buf=torch.empty((batch, capacity, channels), dtype=query.dtype, device=query.device),
        plan=plan,
        state_len=(weight_2d.shape[1] - 1) * dilation,
    )


def eval_qkv_conv_window(  # noqa: PLR0913 - validated QKV conv1d window evaluator
    conv: QkvConvWindowState,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    weight_2d: torch.Tensor,
    bias: torch.Tensor | None,
    dilation: int,
    activation: Literal["silu"] | None,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    start: int,
    stop: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate causal conv1d for ``[start:stop]`` into ``conv.qkv_buf`` and split Q/K/V views."""
    batch, _, h_k, d_k = query.shape
    n_h = key.shape[3]
    h_v, d_v = value.shape[2], value.shape[4]
    win_len = stop - start
    qkv_win = conv.qkv_buf[:, :win_len]
    if conv.qkv_full is not None:
        x_src, t_offset = conv.qkv_full, start
    else:
        hist_len = min(start, conv.state_len)
        src_start = start - hist_len
        x_src = pack_qkv_for_conv(
            query[:, src_start:stop],
            key[:, src_start:stop],
            value[:, src_start:stop],
        )
        t_offset = hist_len
    launch_causal_conv1d_prefill_window(
        x_src,
        weight_2d,
        bias,
        dilation=dilation,
        activation=activation,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
        plan=conv.plan,
        out=qkv_win,
        t_start=t_offset,
        window_len=win_len,
    )
    q_dim = h_k * d_k
    k_dim = h_k * n_h * d_k
    return (
        qkv_win[:, :, :q_dim].view(batch, win_len, h_k, d_k),
        qkv_win[:, :, q_dim : q_dim + k_dim].view(batch, win_len, h_k, n_h, d_k),
        qkv_win[:, :, q_dim + k_dim :].view(batch, win_len, h_v, n_h, d_v),
    )


def commit_qkv_conv_windows(
    conv: QkvConvWindowState,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
) -> None:
    """Commit QKV conv history into ``conv_state`` without materializing a full unpacked copy."""
    if conv_state is None or conv.state_len <= 0 or conv_state.shape[0] <= 0:
        return
    if conv.qkv_full is not None:
        launch_causal_conv1d_commit_state(
            conv.qkv_full,
            state_len=conv.state_len,
            conv_state=conv_state,
            conv_state_pos=conv_state_pos,
            state_indices=state_indices,
            plan=conv.plan,
        )
        return
    seq_len = query.shape[1]
    capacity = conv.qkv_buf.shape[1]
    max_prefix = max(conv.state_len, conv_state.shape[1] - conv.state_len)
    k_write = seq_len if seq_len <= max_prefix else conv.state_len
    for pos in range(seq_len - k_write, seq_len, capacity):
        end = min(pos + capacity, seq_len)
        x_part = pack_qkv_for_conv(query[:, pos:end], key[:, pos:end], value[:, pos:end])
        launch_causal_conv1d_commit_state(
            x_part,
            state_len=conv.state_len,
            conv_state=conv_state,
            conv_state_pos=conv_state_pos,
            state_indices=state_indices,
            plan=conv.plan,
            ring_offset=pos,
        )


def launch_causal_conv1d_impl(  # noqa: PLR0913 - validated causal_conv1d operand surface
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
    plan: CausalConv1dPlan,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Launch pure-Triton causal depthwise conv1d kernels on ``x.device``."""
    batch, seq_len, channels = x.shape
    kernel_size = weight_2d.shape[1]
    state_len = (kernel_size - 1) * dilation
    output = torch.empty((batch, seq_len, channels), dtype=x.dtype, device=x.device)

    if batch == 0 or seq_len == 0 or channels == 0:
        return output

    if seq_len <= CONV1D_STEP_MAX_SEQ_LEN:
        ring = _unpack_conv_ring_meta(
            conv_state, conv_state_pos, state_indices, state_len=state_len
        )
        block_t = next_pow2(seq_len)
        with device_context(x.device):
            # Primary-only PDL producer: emit gdc_launch_dependents without launch_pdl=True so
            # this kernel never launches early ahead of an unrelated preceding PDL producer.
            kernels.causal_conv1d_step_kernel[(batch, cdiv(channels, plan.block_c))](
                x,
                weight_2d,
                bias,
                conv_state if ring.has_state else None,
                conv_state_pos if ring.has_state else None,
                state_indices if ring.has_state_indices else None,
                output,
                seq_len,
                channels,
                kernel_size,
                dilation,
                state_len,
                ring.ring_size,
                ring.num_slots,
                *x.stride(),
                *weight_2d.stride(),
                stride0(bias),
                ring.stride_sb,
                ring.stride_st,
                ring.stride_sc,
                ring.stride_cp,
                ring.stride_si,
                *output.stride(),
                has_bias=bias is not None,
                apply_silu=activation == "silu",
                has_state=ring.has_state,
                pow2_ring=ring.pow2_ring,
                has_state_indices=ring.has_state_indices,
                commit_x=commit,
                block_t=block_t,
                block_c=plan.block_c,
                use_pdl=use_pdl,
                num_warps=plan.step_warps,
            )
        return output

    launch_causal_conv1d_prefill_window(
        x,
        weight_2d,
        bias,
        dilation=dilation,
        activation=activation,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
        plan=plan,
        out=output,
    )
    if commit:
        launch_causal_conv1d_commit_state(
            x,
            state_len=state_len,
            conv_state=conv_state,
            conv_state_pos=conv_state_pos,
            state_indices=state_indices,
            plan=plan,
        )

    return output


def can_launch_softplus_decay_gates(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return whether ``softplus_decay_gates_kernel`` can launch zero-copy for ``a`` and ``b``."""
    return a.shape[-1] > 0 and collapse_outer_dims_with_residual(a, b) is not None


def launch_softplus_decay_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    *,
    decay_lower_bound: float | None = None,
    allow_neg_eigval: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused pure-Triton decay and update gate computation on ``a.device``."""
    if not torch.compiler.is_compiling():
        require_recurrent_target(a.device, operator="softplus_decay_gates")
    collapsed = collapse_outer_dims_with_residual(a, b)
    assert collapsed is not None
    total_rows, is_2d_strided, n1, n2, sa0, sa1, sa2, _sr0, _sr1, _sr2, sb0, sb1, sb2 = collapsed
    num_heads = int(a.shape[-1])
    g_out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    beta_out = torch.empty(b.shape, dtype=torch.float32, device=b.device)

    block_h = max(16, min(1024, next_pow2(num_heads)))
    gate_warps = 1 if block_h <= 64 else (2 if block_h <= 256 else 4)
    has_dt_bias = dt_bias is not None
    has_decay_lower_bound = decay_lower_bound is not None
    decay_lower_bound_val = 0.0 if decay_lower_bound is None else decay_lower_bound
    # Pass a_log as a non-None dummy pointer when dt_bias is None for Dynamo direct capture.
    dt_arg = dt_bias if dt_bias is not None else a_log
    sdt_bias = dt_bias.stride(0) if dt_bias is not None else 0

    with device_context(a.device):
        kernels.softplus_decay_gates_kernel[(total_rows, cdiv(num_heads, block_h))](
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
            allow_neg_eigval=allow_neg_eigval,
            block_h=block_h,
            num_warps=gate_warps,
        )
    return g_out, beta_out


__all__ = [
    "QkvConvWindowState",
    "can_launch_softplus_decay_gates",
    "commit_qkv_conv_windows",
    "eval_qkv_conv_window",
    "launch_causal_conv1d_commit_state",
    "launch_causal_conv1d_impl",
    "launch_causal_conv1d_prefill_window",
    "launch_softplus_decay_gates",
    "pack_qkv_for_conv",
    "prepare_qkv_conv_window",
    "require_recurrent_target",
    "stride0",
    "strides",
    "try_pack_qkv_zero_copy",
]
