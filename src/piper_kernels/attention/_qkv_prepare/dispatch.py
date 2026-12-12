"""Shared host orchestration, device-context launches, and vendor routing for ``qkv_prepare``."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch
import triton

from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from ._amd.backend import BACKEND as _AMD_VENDOR
from ._nvidia.backend import BACKEND as _NVIDIA_VENDOR
from .contracts import QKVPrepareOperands, QKVPreparePlan, next_power_of_2
from .kernels import prepare_attention_qkv_kernel

_MAX_GRID_Y = 65535
_CACHED_TARGETS: dict[int, AcceleratorTarget] = {}


def _cached_target(device: torch.device) -> AcceleratorTarget:
    idx = int(device.index) if device.index is not None else torch.cuda.current_device()
    target = _CACHED_TARGETS.get(idx)
    if target is None:
        target = AcceleratorTarget.from_device(device)
        _CACHED_TARGETS[idx] = target
    return target


def _batch_seq_strides(tensor: torch.Tensor) -> tuple[int, int]:
    if tensor.ndim == 1:
        return 0, tensor.stride(0)
    return (0 if tensor.shape[0] == 1 else tensor.stride(0)), tensor.stride(1)


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native ``prepare_attention_qkv`` kernels."""
    return _NVIDIA_VENDOR.supports_target(target) or _AMD_VENDOR.supports_target(target)


def supports_device_target(device: torch.device) -> bool:
    """Return True when ``device``'s cached target supports ``prepare_attention_qkv``."""
    if device.type != "cuda":
        return False
    return supports_target(_cached_target(device))


def select_plan(
    target: AcceleratorTarget,
    *,
    total_tokens: int,
    total_heads: int,
    head_dim: int,
    num_sms: int = 0,
) -> QKVPreparePlan:
    """Select the accelerator-specific launch plan for ``target``."""
    if _NVIDIA_VENDOR.supports_target(target):
        return _NVIDIA_VENDOR.select_plan(
            target,
            total_tokens=total_tokens,
            total_heads=total_heads,
            head_dim=head_dim,
            num_sms=num_sms,
        )
    if _AMD_VENDOR.supports_target(target):
        return _AMD_VENDOR.select_plan(
            target,
            total_tokens=total_tokens,
            total_heads=total_heads,
            head_dim=head_dim,
            num_sms=num_sms,
        )
    raise ValueError(f"prepare_attention_qkv has no native backend for {target}")


def launch_prepare_attention_qkv(  # noqa: PLR0915 - flat stride unpacking for kernel ABI
    operands: QKVPrepareOperands, plan: QKVPreparePlan
) -> None:
    """Launch ``prepare_attention_qkv_kernel`` in ``device_context`` for validated operands."""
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
    rope_dim = cos.shape[-1]
    has_pass = rope_dim < head_dim
    use_positions = positions is not None
    total_heads = q_heads + (kv_heads if has_key else 0) + (kv_heads if has_value_cache else 0)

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

    tokens_per_cta = max(plan.tokens_per_cta, triton.cdiv(total_tokens, _MAX_GRID_Y))
    grid = (total_heads, triton.cdiv(total_tokens, tokens_per_cta))
    launch_opts: dict[str, int | bool] = {"num_warps": plan.num_warps}
    if plan.use_pdl:
        launch_opts["launch_pdl"] = True

    with device_context(device):
        prepare_attention_qkv_kernel[grid](
            query if query is not None else primary,
            key if key is not None else primary,
            value if value is not None else primary,
            operands.q_norm_weight if operands.q_norm_weight is not None else primary,
            operands.k_norm_weight if operands.k_norm_weight is not None else primary,
            cos,
            sin,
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
            float(operands.norm_eps),
            float(operands.norm_weight_offset),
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
            HAS_KEY=has_key,
            HAS_VALUE_CACHE=has_value_cache,
            HAS_CACHE=has_cache,
            RETURN_K=return_k,
            HAS_Q_NORM=operands.q_norm_weight is not None,
            HAS_K_NORM=operands.k_norm_weight is not None,
            HAS_PASS=has_pass,
            USE_POSITIONS=use_positions,
            PAGED=paged,
            BLOCK_D=next_power_of_2(head_dim),
            HALF_ROPE_PAD=max(2, next_power_of_2(rope_dim // 2)),
            PASS_PAD=next_power_of_2(head_dim - rope_dim) if has_pass else 1,
            SINGLE_TOKEN=(tokens_per_cta == 1),
            USE_PDL=plan.use_pdl,
            **launch_opts,
        )


def prepare_attention_qkv_dispatch(  # noqa: PLR0913 - mirrors validated custom_op tensor surface
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    value: torch.Tensor | None,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    norm_eps: float,
    norm_weight_offset: float,
    positions: torch.Tensor | None,
    k_cache: torch.Tensor | None,
    v_cache: torch.Tensor | None,
    slot_indices: torch.Tensor | None,
    paged: bool,
    return_k: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate outputs, resolve the vendor plan, and launch ``prepare_attention_qkv_kernel``."""
    primary = query if query is not None else key
    assert primary is not None
    batch, seq_len, _, head_dim = primary.shape
    device = primary.device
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
        _cached_target(device),
        total_tokens=total_tokens,
        total_heads=total_heads,
        head_dim=head_dim,
        num_sms=device_sm_count(device),
    )
    operands = QKVPrepareOperands(
        query=query,
        key=key,
        cos=cos,
        sin=sin,
        value=value,
        q_norm_weight=q_norm_weight,
        k_norm_weight=k_norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
        positions=positions,
        q_out=q_out,
        k_out=k_out,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_indices=slot_indices,
        paged=paged,
        return_k=return_k,
    )
    launch_prepare_attention_qkv(operands, plan)
    return q_out, k_out


__all__ = [
    "launch_prepare_attention_qkv",
    "prepare_attention_qkv_dispatch",
    "select_plan",
    "supports_device_target",
    "supports_target",
]
