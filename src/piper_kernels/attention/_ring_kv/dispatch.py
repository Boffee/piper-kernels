"""Shared host orchestration, vendor routing, and Triton launches for ``ring_kv_attention``."""

# Triton JIT launcher kwargs (num_warps, num_stages) are outside Python signatures.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.weights._convrot.int8._head_epilogue import ConvRotHeadEpilogue
from piper_kernels.weights._convrot.int8.dispatch import rotate_quantize_input

from ._amd.backend import BACKEND as _AMD_VENDOR
from ._nvidia.backend import BACKEND as _NVIDIA_VENDOR
from .contracts import CONVROT_LAST_CTA_MIN_WARPS, RingKVBackend, RingKVInputs, RingKVPlan
from .kernels import ring_kv_attention_kernel, ring_kv_split_reduce_kernel


def _strides3(tensor: torch.Tensor | None) -> tuple[int, int, int]:
    if tensor is None:
        return (0, 0, 0)
    return (
        int(tensor.stride(0)) if tensor.shape[0] > 1 else 0,
        int(tensor.stride(1)) if tensor.shape[1] > 1 else 0,
        int(tensor.stride(2)) if tensor.shape[2] > 1 else 0,
    )


def _require_ring_kv_target(device: torch.device) -> AcceleratorTarget:
    target = AcceleratorTarget.from_device(device)
    if not (target.is_supported and supports_device(device)):
        raise ValueError(
            "ring_kv_attention requires a supported NVIDIA (sm80/sm86/sm89/sm120/sm121) or "
            f"AMD RDNA4 (gfx1200/gfx1201) GPU, got {device}"
        )
    return target


def alloc_outputs(
    query: torch.Tensor,
    *,
    return_lse: bool,
    is_convrot: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate contiguous ``(output, lse, qscale)`` buffers matching ``query``."""
    batch, seq_q, q_heads, head_dim = query.shape
    if is_convrot:
        out = query.new_empty((batch, seq_q, q_heads * head_dim), dtype=torch.int8)
        qscale = query.new_empty((batch, seq_q), dtype=torch.float32)
    else:
        out = query.new_empty((batch, seq_q, q_heads, head_dim))
        qscale = query.new_empty((0,), dtype=torch.float32)
    lse = (
        query.new_empty((batch, seq_q, q_heads), dtype=torch.float32)
        if return_lse
        else query.new_empty((0,), dtype=torch.float32)
    )
    return out, lse, qscale


def select_plan(
    target: AcceleratorTarget,
    inputs: RingKVInputs,
    *,
    num_multiprocessors: int = 0,
    backend: RingKVBackend | None = None,
) -> RingKVPlan:
    """Resolve the vendor ``ring_kv_attention`` execution plan for ``target`` and ``inputs``."""
    if backend is not None:
        return backend.plan(target, inputs, num_multiprocessors=num_multiprocessors)
    if target.is_nvidia_cuda:
        return _NVIDIA_VENDOR.plan(target, inputs, num_multiprocessors=num_multiprocessors)
    if target.is_amd_hip:
        return _AMD_VENDOR.plan(target, inputs, num_multiprocessors=num_multiprocessors)
    raise ValueError(f"ring_kv_attention has no native backend for {target}")


def launch_ring_kv_attention(  # noqa: PLR0913 - flat validated dispatch arguments
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    *,
    k_extra: torch.Tensor | None,
    v_extra: torch.Tensor | None,
    sinks: torch.Tensor | None,
    attn_gate: torch.Tensor | None,
    scale: float,
    eff_left: int | None,
    eff_right: int | None,
    return_lse: bool,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
    plan_override: RingKVPlan | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch ``ring_kv_attention`` (direct when 1-split with no sinks/gate/prep, else reduce)."""
    dev = query.device
    target = _require_ring_kv_target(dev)
    is_convrot = convrot_group_size > 0
    out, lse, qscale = alloc_outputs(query, return_lse=return_lse, is_convrot=is_convrot)
    batch, seq_q, q_heads, head_dim = query.shape
    if batch == 0:
        return out, lse, qscale

    cache_cap = k_cache.shape[1]
    kv_heads = k_cache.shape[2]
    gqa = q_heads // kv_heads
    seq_extra = 0 if k_extra is None else k_extra.shape[1]
    has_extra = seq_extra > 0

    epilogue = (
        ConvRotHeadEpilogue.prepare(
            query,
            final_out=out,
            final_qscale=qscale,
            group_size=convrot_group_size,
            input_scale=convrot_input_scale,
            target=target,
        )
        if is_convrot
        else None
    )
    if plan_override is not None:
        plan = plan_override
    else:
        reduce_min_warps = (
            CONVROT_LAST_CTA_MIN_WARPS
            if (epilogue is not None and epilogue.plan.use_last_cta)
            else 1
        )
        plan = select_plan(
            target,
            RingKVInputs(
                batch=batch,
                seq_q=seq_q,
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                cache_cap=cache_cap,
                seq_extra=seq_extra,
                eff_left=eff_left,
                reduce_min_warps=reduce_min_warps,
            ),
            num_multiprocessors=device_multiprocessor_count(dev),
        )

    has_sinks = sinks is not None
    has_gate = attn_gate is not None
    # Sinks, attn_gate, and fused ConvRot prep run in ring_kv_split_reduce_kernel so
    # ring_kv_attention_kernel stays lean and 0-spill across all head dims, dtypes, and targets.
    # Wide-group non-fused ConvRot falls through directly to out/reduce_dst when 1-split.
    emit_partials = (
        (plan.split_k > 1)
        or has_sinks
        or has_gate
        or (epilogue is not None and epilogue.plan.use_fused)
    )
    gate_is_scalar = bool(attn_gate is not None and attn_gate.shape[-1] == 1)

    m_real = (seq_q * gqa) if plan.pack_gqa else seq_q
    if emit_partials:
        stage_out = torch.empty(
            (batch, plan.h_eff, plan.split_k, m_real, head_dim),
            dtype=torch.float32,
            device=dev,
        )
        stage_lse = torch.empty(
            (batch, plan.h_eff, plan.split_k, m_real),
            dtype=torch.float32,
            device=dev,
        )
    else:
        stage_out = epilogue.reduce_dst if epilogue is not None else out
        stage_lse = lse if return_lse else None

    ke_arg = k_extra if has_extra else None
    ve_arg = v_extra if has_extra else None
    cl_sb = int(cache_len.stride(0)) if batch > 1 else 0

    with device_context(dev):
        ring_kv_attention_kernel[(plan.m_blocks * batch * plan.h_eff, plan.split_k)](
            query,
            k_cache,
            v_cache,
            cache_len,
            ke_arg,
            ve_arg,
            stage_out,
            stage_lse,
            *_strides3(query),
            *_strides3(k_cache),
            *_strides3(v_cache),
            cl_sb,
            *_strides3(ke_arg),
            *_strides3(ve_arg),
            seq_q,
            cache_cap,
            seq_extra,
            q_heads,
            plan.h_eff,
            plan.m_blocks,
            m_real if emit_partials else 0,
            plan.split_k,
            scale,
            -1 if eff_left is None else int(eff_left),
            -1 if eff_right is None else int(eff_right),
            gqa=gqa,
            pack_gqa=plan.pack_gqa,
            has_extra=has_extra,
            has_left=eff_left is not None,
            has_right=eff_right is not None,
            emit_partials=emit_partials,
            store_lse=return_lse and (not emit_partials),
            block_m=plan.block_m,
            block_n=plan.block_n,
            head_dim=head_dim,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
            **lds_only_fence_options(target),
        )
        if emit_partials:
            sinks_sh = int(sinks.stride(0)) if (sinks is not None and q_heads > 1) else 0
            gate_sd = (
                int(attn_gate.stride(3)) if (attn_gate is not None and not gate_is_scalar) else 0
            )
            epilogue_kwargs = (
                epilogue.kernel_kwargs
                if (epilogue is not None and epilogue.kernel_kwargs)
                else {"accelerator_backend": target.backend}
            )
            ring_kv_split_reduce_kernel[(batch * seq_q * q_heads,)](
                stage_out,
                stage_lse,
                sinks,
                attn_gate,
                epilogue.reduce_dst if epilogue is not None else out,
                lse if return_lse else None,
                sinks_sh,
                *_strides3(attn_gate),
                gate_sd,
                seq_q,
                q_heads,
                kv_heads,
                plan.split_k,
                gqa=gqa if plan.pack_gqa else 1,
                pack_gqa=plan.pack_gqa,
                store_lse=return_lse,
                has_sinks=has_sinks,
                has_gate=has_gate,
                gate_is_scalar=gate_is_scalar,
                block_s=plan.reduce_block_s,
                head_dim=head_dim,
                num_warps=plan.reduce_num_warps,
                **lds_only_fence_options(target),
                **epilogue_kwargs,
            )
    if epilogue is not None and (unfused := epilogue.finalize()) is not None:
        total_tokens = batch * seq_q
        in_features = q_heads * head_dim
        rotate_quantize_input(
            unfused.reshape(total_tokens, in_features),
            out.reshape(total_tokens, in_features),
            qscale.reshape(total_tokens),
            convrot_group_size,
            input_scale=convrot_input_scale,
        )

    return out, lse, qscale


__all__ = [
    "alloc_outputs",
    "launch_ring_kv_attention",
    "select_plan",
]
