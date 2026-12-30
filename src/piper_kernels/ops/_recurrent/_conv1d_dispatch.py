"""Host orchestration for ``causal_conv1d``, ``softplus_decay_gates``, and shared helpers."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from typing import Literal

import torch

from piper_kernels._norm import collapse_outer_dims_with_residual
from piper_kernels._triton.runtime import cdiv, device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget

from . import kernels
from ._planning import next_pow2
from .contracts import CONV1D_STEP_MAX_SEQ_LEN, CausalConv1dPlan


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


def pack_qkv_for_conv(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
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
            query.reshape(batch, seq_len, q_dim),
            key.reshape(batch, seq_len, k_dim),
            value.reshape(batch, seq_len, v_dim),
        ),
        dim=-1,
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
    has_state = conv_state is not None and state_len > 0 and conv_state.shape[0] > 0

    has_bias = bias is not None
    apply_silu = activation == "silu"
    has_state_indices = has_state and state_indices is not None

    stride_bias = stride0(bias)
    if has_state:
        assert conv_state is not None
        assert conv_state_pos is not None
        stride_sb, stride_st, stride_sc = conv_state.stride()
        num_slots, ring_size = conv_state.shape[0], conv_state.shape[1]
        stride_cp = conv_state_pos.stride(0)
    else:
        stride_sb = stride_st = stride_sc = stride_cp = num_slots = ring_size = 0
    pow2_ring = ring_size > 0 and (ring_size & (ring_size - 1)) == 0
    stride_si = stride0(state_indices) if has_state_indices else 0
    stride_yb, stride_yt, stride_yc = output.stride()

    state_arg = conv_state if has_state else None
    cpos_arg = conv_state_pos if has_state else None
    state_idx_arg = state_indices if has_state_indices else None

    block_c = plan.block_c

    conv_common_args = (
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
        *x.stride(),
        *weight_2d.stride(),
        stride_bias,
        stride_sb,
        stride_st,
        stride_sc,
        stride_cp,
        stride_si,
        stride_yb,
        stride_yt,
        stride_yc,
    )
    conv_common_kwargs = {
        "has_bias": has_bias,
        "apply_silu": apply_silu,
        "has_state": has_state,
        "pow2_ring": pow2_ring,
        "has_state_indices": has_state_indices,
    }

    with device_context(x.device):
        if seq_len <= CONV1D_STEP_MAX_SEQ_LEN:
            block_t = next_pow2(seq_len)
            # Primary-only PDL producer: emit gdc_launch_dependents without launch_pdl=True so
            # this kernel never launches early ahead of an unrelated preceding PDL producer.
            kernels.causal_conv1d_step_kernel[(batch, cdiv(channels, block_c))](
                *conv_common_args,
                commit_x=commit,
                block_t=block_t,
                block_c=block_c,
                use_pdl=use_pdl,
                num_warps=plan.step_warps,
                **conv_common_kwargs,
            )
            return output

        prefill_block_c = plan.prefill_block_c
        grid_prefill = (
            cdiv(channels, prefill_block_c) * batch,
            cdiv(seq_len, plan.prefill_block_t),
        )
        kernels.causal_conv1d_prefill_kernel[grid_prefill](
            *conv_common_args,
            block_c=prefill_block_c,
            block_t=plan.prefill_block_t,
            num_warps=plan.prefill_warps,
            **conv_common_kwargs,
        )
        if has_state and commit:
            kernels.causal_conv1d_commit_state_kernel[(batch, cdiv(channels, block_c))](
                x,
                state_arg,
                cpos_arg,
                state_idx_arg,
                seq_len,
                channels,
                state_len,
                ring_size,
                num_slots,
                *x.stride(),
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
    "can_launch_softplus_decay_gates",
    "launch_causal_conv1d_impl",
    "launch_softplus_decay_gates",
    "pack_qkv_for_conv",
    "require_recurrent_target",
    "stride0",
    "strides",
]
