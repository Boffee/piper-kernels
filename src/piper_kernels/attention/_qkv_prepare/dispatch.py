"""Shared host orchestration, device-context launches, and vendor routing for ``qkv_prepare``."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch
import triton

from piper_kernels._norm.validation import Norm
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import (
    device_context,
    device_multiprocessor_count,
    supports_device,
)
from piper_kernels._triton.targets import MAX_GRID_DIM_Y, AcceleratorTarget

from ._amd.backend import BACKEND as _AMD_VENDOR
from ._nvidia.backend import BACKEND as _NVIDIA_VENDOR
from .contracts import QKVPrepareOperands, QKVPreparePlan, next_power_of_2
from .kernels import qkv_prepare_kernel


def _batch_seq_strides(tensor: torch.Tensor) -> tuple[int, int]:
    if tensor.ndim == 1:
        return 0, tensor.stride(0)
    return (0 if tensor.shape[0] == 1 else tensor.stride(0)), tensor.stride(1)


def select_plan(
    target: AcceleratorTarget,
    *,
    total_tokens: int,
    total_heads: int,
    head_dim: int,
    num_multiprocessors: int = 0,
) -> QKVPreparePlan:
    """Select the accelerator-specific launch plan for ``target``."""
    if target.is_nvidia_cuda:
        return _NVIDIA_VENDOR.select_plan(
            target,
            total_tokens=total_tokens,
            total_heads=total_heads,
            head_dim=head_dim,
            num_multiprocessors=num_multiprocessors,
        )
    if target.is_amd_hip:
        return _AMD_VENDOR.select_plan(
            target,
            total_tokens=total_tokens,
            total_heads=total_heads,
            head_dim=head_dim,
            num_multiprocessors=num_multiprocessors,
        )
    raise ValueError(f"prepare_attention_qkv has no native backend for {target}")


def launch_prepare_attention_qkv(  # noqa: PLR0915 - flat stride unpacking for kernel ABI
    operands: QKVPrepareOperands,
    plan: QKVPreparePlan,
    *,
    target: AcceleratorTarget | None = None,
) -> None:
    """Launch ``qkv_prepare_kernel`` in ``device_context`` for validated operands."""
    query = operands.query
    key = operands.key
    value = operands.value
    cos = operands.cos
    sin = operands.sin
    positions = operands.positions
    k_cache = operands.k_cache
    v_cache = operands.v_cache
    slot_indices = operands.slot_indices
    paged = operands.paged
    return_k = operands.return_k

    primary = query if query is not None else key
    assert primary is not None
    batch, seq_len, _, head_dim = primary.shape
    total_tokens = batch * seq_len
    if total_tokens == 0:
        return

    device = primary.device
    has_key = key is not None
    q_heads = query.shape[2] if query is not None else 0
    kv_heads = key.shape[2] if key is not None else 0
    has_cache = k_cache is not None
    has_value_cache = value is not None and v_cache is not None
    has_rope = cos is not None and sin is not None
    total_heads = q_heads + (kv_heads if has_key else 0) + (kv_heads if has_value_cache else 0)

    if has_rope:
        assert cos is not None
        assert sin is not None
        rope_dim = cos.shape[-1]
        has_pass = rope_dim < head_dim
        use_positions = positions is not None
        if positions is not None:
            max_pos = cos.shape[0]
            stride_cb, stride_cs = 0, cos.stride(0)
            stride_sb, stride_ss = 0, sin.stride(0)
            stride_pb, stride_ps = _batch_seq_strides(positions)
        else:
            max_pos = 0
            stride_pb = stride_ps = 0
            if cos.ndim == 2:
                stride_cb, stride_cs = 0, cos.stride(0)
                stride_sb, stride_ss = 0, sin.stride(0)
            else:
                stride_cb = 0 if cos.shape[0] == 1 else cos.stride(0)
                stride_cs = cos.stride(1)
                stride_sb = 0 if sin.shape[0] == 1 else sin.stride(0)
                stride_ss = sin.stride(1)
        half_rope_pad = max(2, next_power_of_2(rope_dim // 2))
        pass_pad = next_power_of_2(head_dim - rope_dim) if has_pass else 1
    else:
        rope_dim = 0
        has_pass = False
        use_positions = False
        max_pos = 0
        stride_cb = stride_cs = stride_sb = stride_ss = stride_pb = stride_ps = 0
        half_rope_pad = 2
        pass_pad = 1

    if k_cache is not None and slot_indices is not None:
        page_tokens = k_cache.shape[1] if paged else 1
        total_cache_slots = k_cache.shape[0] * page_tokens if paged else k_cache.shape[1]
        stride_kc0 = 0 if (not paged and batch == 1) else k_cache.stride(0)
        stride_kc1, stride_kc2 = k_cache.stride(1), k_cache.stride(2)
        stride_slotb, stride_slots = _batch_seq_strides(slot_indices)
    else:
        page_tokens = 1
        total_cache_slots = 0
        stride_kc0 = stride_kc1 = stride_kc2 = stride_slotb = stride_slots = 0

    stride_qb, stride_qs, stride_qh = (
        (0 if batch == 1 else query.stride(0), query.stride(1), query.stride(2))
        if query is not None
        else (0, 0, 0)
    )
    stride_kb, stride_ks, stride_kh = (
        (0 if batch == 1 else key.stride(0), key.stride(1), key.stride(2))
        if key is not None
        else (0, 0, 0)
    )
    stride_vb, stride_vs, stride_vh = (
        (0 if batch == 1 else value.stride(0), value.stride(1), value.stride(2))
        if value is not None
        else (0, 0, 0)
    )
    stride_vc0, stride_vc1, stride_vc2 = (
        (
            0 if (not paged and batch == 1) else v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
        )
        if v_cache is not None
        else (0, 0, 0)
    )

    tokens_per_cta = max(plan.tokens_per_cta, triton.cdiv(total_tokens, MAX_GRID_DIM_Y))
    grid = (total_heads, triton.cdiv(total_tokens, tokens_per_cta))
    launch_opts: dict[str, object] = {
        "num_warps": plan.num_warps,
        **lds_only_fence_options(device if target is None else target),
    }
    if plan.use_pdl:
        launch_opts["launch_pdl"] = True

    q_norm = operands.q_norm
    k_norm = operands.k_norm
    q_norm_weight = None if q_norm is None else q_norm._weight
    k_norm_weight = None if k_norm is None else k_norm._weight

    with device_context(device):
        qkv_prepare_kernel[grid](
            query if query is not None else primary,
            key if key is not None else primary,
            value if value is not None else primary,
            q_norm_weight if q_norm_weight is not None else primary,
            k_norm_weight if k_norm_weight is not None else primary,
            cos if cos is not None else primary,
            sin if sin is not None else primary,
            positions if positions is not None else primary,
            operands.q_out if query is not None else primary,
            operands.k_out if return_k else primary,
            k_cache if k_cache is not None else primary,
            v_cache if v_cache is not None else primary,
            slot_indices if slot_indices is not None else primary,
            seq_len,
            total_tokens,
            q_heads,
            kv_heads,
            head_dim,
            rope_dim,
            max_pos,
            total_cache_slots,
            page_tokens,
            float(q_norm._eps_value) if q_norm is not None else 1e-6,
            float(q_norm._weight_offset_value) if q_norm is not None else 0.0,
            float(k_norm._eps_value) if k_norm is not None else 1e-6,
            float(k_norm._weight_offset_value) if k_norm is not None else 0.0,
            tokens_per_cta,
            stride_qb,
            stride_qs,
            stride_qh,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_vb,
            stride_vs,
            stride_vh,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_pb,
            stride_ps,
            stride_kc0,
            stride_kc1,
            stride_kc2,
            stride_vc0,
            stride_vc1,
            stride_vc2,
            stride_slotb,
            stride_slots,
            has_key=has_key,
            has_value_cache=has_value_cache,
            has_cache=has_cache,
            return_k=return_k,
            has_rope=has_rope,
            has_q_norm=q_norm is not None,
            has_q_norm_weight=q_norm_weight is not None,
            has_k_norm=k_norm is not None,
            has_k_norm_weight=k_norm_weight is not None,
            has_pass=has_pass,
            use_positions=use_positions,
            paged=paged,
            block_d=next_power_of_2(head_dim),
            half_rope_pad=half_rope_pad,
            pass_pad=pass_pad,
            single_token=(tokens_per_cta == 1),
            use_pdl=plan.use_pdl,
            **launch_opts,
        )


def require_qkv_prepare_target(device: torch.device) -> AcceleratorTarget:
    """Validate that ``device`` is a supported NVIDIA or AMD RDNA4 GPU for ``qkv_prepare``."""
    target = AcceleratorTarget.from_device(device)
    if not (target.is_supported and supports_device(device)):
        raise ValueError(
            f"prepare_attention_qkv requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )
    return target


def prepare_attention_qkv_dispatch(  # noqa: PLR0913 - mirrors validated custom_op tensor surface
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    *,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    value: torch.Tensor | None,
    q_norm: Norm | None,
    k_norm: Norm | None,
    positions: torch.Tensor | None,
    k_cache: torch.Tensor | None,
    v_cache: torch.Tensor | None,
    slot_indices: torch.Tensor | None,
    paged: bool,
    return_k: bool,
    target: AcceleratorTarget | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate outputs, resolve the vendor plan, and launch ``qkv_prepare_kernel``."""
    primary = query if query is not None else key
    assert primary is not None
    batch, seq_len, _, head_dim = primary.shape
    device = primary.device
    resolved_target = require_qkv_prepare_target(device) if target is None else target
    dtype = primary.dtype
    has_key = key is not None
    q_heads = query.shape[2] if query is not None else 0
    kv_heads = key.shape[2] if key is not None else 0

    if query is not None:
        q_out = torch.empty((batch, seq_len, q_heads, head_dim), dtype=dtype, device=device)
    else:
        q_out = torch.empty((0,), dtype=dtype, device=device)
    if return_k:
        assert key is not None
        k_out = torch.empty((batch, seq_len, kv_heads, head_dim), dtype=key.dtype, device=device)
    else:
        k_out = torch.empty((0,), dtype=dtype, device=device)

    total_tokens = batch * seq_len
    if total_tokens == 0:
        return q_out, k_out

    has_value_cache = value is not None and v_cache is not None
    total_heads = q_heads + (kv_heads if has_key else 0) + (kv_heads if has_value_cache else 0)
    plan = select_plan(
        resolved_target,
        total_tokens=total_tokens,
        total_heads=total_heads,
        head_dim=head_dim,
        num_multiprocessors=device_multiprocessor_count(device) if target is None else 0,
    )
    operands = QKVPrepareOperands(
        query=query,
        key=key,
        cos=cos,
        sin=sin,
        value=value,
        q_norm=q_norm,
        k_norm=k_norm,
        positions=positions,
        q_out=q_out,
        k_out=k_out,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_indices=slot_indices,
        paged=paged,
        return_k=return_k,
    )
    launch_prepare_attention_qkv(operands, plan, target=resolved_target)
    return q_out, k_out


__all__ = [
    "launch_prepare_attention_qkv",
    "prepare_attention_qkv_dispatch",
    "require_qkv_prepare_target",
    "select_plan",
]
