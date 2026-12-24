"""Host orchestration, schedule selection, Triton launch, and offline compilation for ring KV."""

# Triton JIT launcher kwargs (num_warps, num_stages) are outside Python signatures.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    build_kernel_source,
    default_triton_compile,
    opt_ptr,
)
from piper_kernels._triton.runtime import cdiv, device_context
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.weights._convrot.int8.dispatch import (
    ConvRotHeadEpilogue,
    plan_convrot_head_epilogue,
)

from .kernels import ring_kv_attention_kernel, ring_kv_split_reduce_kernel

_MAX_SPLITS = 32
_MIN_TOKENS_PER_SPLIT = 128
_SPLIT_K_WORKSPACE_BYTES = 64 * 1024 * 1024
_PACK_GQA_MAX_SEQ_Q = 64


@dataclass(frozen=True, slots=True)
class RingKVSchedule:
    """Resolved tile and Split-KV launch schedule for ``ring_kv_attention``."""

    pack_gqa: bool
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int
    m_blocks: int
    m_pad: int
    h_eff: int
    split_k: int
    reduce_block_s: int
    reduce_num_warps: int


def _strides3(tensor: torch.Tensor | None) -> tuple[int, int, int]:
    if tensor is None:
        return (0, 0, 0)
    return (
        int(tensor.stride(0)) if tensor.shape[0] > 1 else 0,
        int(tensor.stride(1)) if tensor.shape[1] > 1 else 0,
        int(tensor.stride(2)) if tensor.shape[2] > 1 else 0,
    )


def _reduce_launch_config(
    head_dim: int,
    *,
    split_k: int | None = None,
    block_s: int | None = None,
    use_last_cta: bool = False,
) -> tuple[int, int]:
    """Resolve ``(block_s, num_warps)`` for ``ring_kv_split_reduce_kernel``."""
    if block_s is not None:
        resolved = block_s
    elif split_k == 1:
        resolved = 1
    else:
        max_block_s = 8 if head_dim == 256 else 16
        resolved = (
            max_block_s
            if split_k is None
            else min(max_block_s, max(4, triton.next_power_of_2(split_k)))
        )
    return resolved, (4 if (head_dim == 256 or resolved >= 8 or use_last_cta) else 2)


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


def select_tile_config(
    head_dim: int,
    m_real: int,
    *,
    prefer_wide_m: bool = False,
) -> tuple[int, int, int, int]:
    """Select zero-spill ``(bm, bn, warps, stages)`` across SM80..SM121 and RDNA4."""
    if head_dim == 64:
        return (16, 16, 4, 1) if m_real <= 16 else (32, 16, 4, 1)
    if head_dim == 128:
        if m_real <= 16:
            return 16, 16, 8, 1
        if prefer_wide_m and m_real >= 64:
            return 64, 16, 8, 1
        return 32, 16, 4, 1
    return 16, 16, 4, 1


def select_schedule(
    *,
    batch: int,
    seq_q: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    cache_cap: int,
    seq_extra: int,
    eff_left: int | None,
    num_sms: int,
) -> RingKVSchedule:
    """Resolve vendor-neutral tile geometry and Split-KV degree from problem shape and SM count."""
    gqa = q_heads // kv_heads
    # Power-of-2 GQA keeps m_offs // gqa and m_offs % gqa to a shift/mask (0 NVIDIA spills).
    pack_gqa = gqa > 1 and (gqa & (gqa - 1)) == 0 and seq_q < _PACK_GQA_MAX_SEQ_Q
    h_eff = kv_heads if pack_gqa else q_heads
    m_real = (seq_q * gqa) if pack_gqa else seq_q
    eff_sms = max(1, num_sms)
    prefer_wide_m = (batch * h_eff * cdiv(m_real, 64)) >= eff_sms

    block_m, block_n, num_warps, num_stages = select_tile_config(
        head_dim, m_real, prefer_wide_m=prefer_wide_m
    )
    m_blocks = cdiv(m_real, block_m)
    m_pad = m_blocks * block_m

    max_kv = cache_cap + seq_extra
    est_kv = min(max_kv, eff_left + seq_q) if eff_left is not None else max_kv
    est_tiles = max(1, cdiv(est_kv, block_n))

    base_ctas = max(1, batch * h_eff * m_blocks)
    # 4 CTAs per SM/WGP saturates both NVIDIA SMs and AMD RDNA4 WGPs for 4-warp tiles.
    target_ctas = eff_sms * 4
    min_tiles_per_split = max(1, _MIN_TOKENS_PER_SPLIT // block_n)
    max_work_splits = max(1, est_tiles // min_tiles_per_split)
    bytes_per_split = max(1, batch * h_eff * m_pad * (head_dim + 1) * 4)
    max_mem_splits = max(1, _SPLIT_K_WORKSPACE_BYTES // bytes_per_split)
    split_k = min(
        _MAX_SPLITS,
        max_work_splits,
        max_mem_splits,
        max(1, cdiv(target_ctas, base_ctas)),
    )
    reduce_block_s, reduce_num_warps = _reduce_launch_config(head_dim, split_k=split_k)
    return RingKVSchedule(
        pack_gqa=pack_gqa,
        block_m=block_m,
        block_n=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
        m_blocks=m_blocks,
        m_pad=m_pad,
        h_eff=h_eff,
        split_k=split_k,
        reduce_block_s=reduce_block_s,
        reduce_num_warps=reduce_num_warps,
    )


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch ``ring_kv_attention`` (direct when 1-split with no sinks/gate/prep, else reduce)."""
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
    dev = query.device

    sched = select_schedule(
        batch=batch,
        seq_q=seq_q,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        cache_cap=cache_cap,
        seq_extra=seq_extra,
        eff_left=eff_left,
        num_sms=device_multiprocessor_count(dev),
    )

    has_sinks = sinks is not None
    has_gate = attn_gate is not None
    target = AcceleratorTarget.from_device(dev)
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
    # Sinks, attn_gate, and fused ConvRot prep run in ring_kv_split_reduce_kernel so
    # ring_kv_attention_kernel stays lean and 0-spill across all head dims, dtypes, and targets.
    # Wide-group non-fused ConvRot falls through directly to out/reduce_dst when 1-split.
    emit_partials = (
        (sched.split_k > 1)
        or has_sinks
        or has_gate
        or (epilogue is not None and epilogue.plan.use_fused)
    )
    gate_is_scalar = bool(attn_gate is not None and attn_gate.shape[-1] == 1)

    if emit_partials:
        stage_out = torch.empty(
            (batch, sched.h_eff, sched.split_k, sched.m_pad, head_dim),
            dtype=torch.float32,
            device=dev,
        )
        stage_lse = torch.empty(
            (batch, sched.h_eff, sched.split_k, sched.m_pad),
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
        ring_kv_attention_kernel[(sched.m_blocks * batch * sched.h_eff, sched.split_k)](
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
            sched.h_eff,
            sched.m_blocks,
            sched.m_pad,
            sched.split_k,
            scale,
            -1 if eff_left is None else int(eff_left),
            -1 if eff_right is None else int(eff_right),
            gqa=gqa,
            pack_gqa=sched.pack_gqa,
            has_extra=has_extra,
            has_left=eff_left is not None,
            has_right=eff_right is not None,
            emit_partials=emit_partials,
            store_lse=return_lse and (not emit_partials),
            block_m=sched.block_m,
            block_n=sched.block_n,
            head_dim=head_dim,
            num_warps=sched.num_warps,
            num_stages=sched.num_stages,
        )
        if emit_partials:
            reduce_num_warps = (
                max(4, sched.reduce_num_warps)
                if (epilogue is not None and epilogue.plan.use_last_cta)
                else sched.reduce_num_warps
            )
            sinks_sh = int(sinks.stride(0)) if (sinks is not None and q_heads > 1) else 0
            gate_sd = (
                int(attn_gate.stride(3)) if (attn_gate is not None and not gate_is_scalar) else 0
            )
            epilogue_kwargs = (
                epilogue.kernel_kwargs
                if (epilogue is not None and epilogue.kernel_kwargs)
                else {"accelerator_backend": "hip" if target.is_amd_hip else "cuda"}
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
                sched.m_pad,
                sched.split_k,
                gqa=gqa if sched.pack_gqa else 1,
                pack_gqa=sched.pack_gqa,
                store_lse=return_lse,
                has_sinks=has_sinks,
                has_gate=has_gate,
                gate_is_scalar=gate_is_scalar,
                block_s=sched.reduce_block_s,
                head_dim=head_dim,
                num_warps=reduce_num_warps,
                **lds_only_fence_options(target.is_amd_hip),
                **epilogue_kwargs,
            )
    if epilogue is not None:
        epilogue.finalize()

    return out, lse, qscale


def compile_ring_kv_attention_kernel(  # noqa: PLR0913 - offline compile probe parameters
    target: GPUTarget,
    *,
    head_dim: int,
    m_real: int = 16,
    gqa: int = 1,
    pack_gqa: bool = False,
    float_dtype: torch.dtype = torch.bfloat16,
    cache_len_dtype: torch.dtype = torch.int32,
    window_i64: bool = False,
    has_extra: bool = True,
    has_left: bool = True,
    has_right: bool = False,
    emit_partials: bool = False,
    store_lse: bool = False,
    prefer_wide_m: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile ``ring_kv_attention_kernel`` offline for ``target``."""
    fp_ptr = TRITON_FLOAT_POINTER_TYPES[float_dtype]
    cl_ptr = "*i64" if cache_len_dtype is torch.int64 else "*i32"
    block_m, block_n, num_warps, num_stages = select_tile_config(
        head_dim, m_real, prefer_wide_m=prefer_wide_m
    )
    overrides: dict[str, str | None] = {
        "q_ptr": fp_ptr,
        "kc_ptr": fp_ptr,
        "vc_ptr": fp_ptr,
        "cache_len_ptr": cl_ptr,
        "ke_ptr": opt_ptr(has_extra, fp_ptr),
        "ve_ptr": opt_ptr(has_extra, fp_ptr),
        "out_ptr": "*fp32" if emit_partials else fp_ptr,
        "lse_ptr": opt_ptr(emit_partials or store_lse, "*fp32"),
        "sm_scale": "fp32",
    }
    if window_i64:
        overrides["win_left"] = "i64"
        overrides["win_right"] = "i64"
    constexprs: dict[str, object] = {
        "gqa": gqa,
        "pack_gqa": pack_gqa,
        "has_extra": has_extra,
        "has_left": has_left,
        "has_right": has_right,
        "emit_partials": emit_partials,
        "store_lse": store_lse and not emit_partials,
        "block_m": block_m,
        "block_n": block_n,
        "head_dim": head_dim,
    }
    src = build_kernel_source(ring_kv_attention_kernel, constexprs=constexprs, overrides=overrides)
    return compile_fn(
        src,
        target,
        {"num_warps": num_warps, "num_stages": num_stages},
    )


def compile_ring_kv_split_reduce_kernel(  # noqa: PLR0913 - offline compile probe parameters
    target: GPUTarget,
    *,
    head_dim: int,
    gqa: int = 1,
    pack_gqa: bool = False,
    float_dtype: torch.dtype = torch.bfloat16,
    block_s: int | None = None,
    store_lse: bool = True,
    has_sinks: bool = True,
    sinks_dtype: torch.dtype = torch.float32,
    has_gate: bool = True,
    gate_is_scalar: bool = False,
    gate_dtype: torch.dtype | None = None,
    convrot_group_size: int = 0,
    has_static_scale: bool = False,
    use_last_cta_quant: bool = False,
    num_heads_pad: int = 1,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile ``ring_kv_split_reduce_kernel`` offline for ``target``."""
    fp_ptr = TRITON_FLOAT_POINTER_TYPES[float_dtype]
    sinks_ptr = TRITON_FLOAT_POINTER_TYPES[sinks_dtype]
    gate_ptr = TRITON_FLOAT_POINTER_TYPES[float_dtype if gate_dtype is None else gate_dtype]
    epilogue = plan_convrot_head_epilogue(
        batch=1,
        seq_q=1,
        q_heads=max(1, num_heads_pad),
        head_dim=head_dim,
        group_size=convrot_group_size,
        has_input_scale=has_static_scale,
        target=AcceleratorTarget.from_compiler_target(target),
        use_last_cta=use_last_cta_quant,
    )
    if convrot_group_size > 0 and not epilogue.use_fused:
        raise ValueError(
            "compile_ring_kv_split_reduce_kernel requested non-fused ConvRot epilogue "
            f"(head_dim={head_dim}, group_size={convrot_group_size}, num_heads_pad={num_heads_pad})"
        )
    resolved_block_s, num_warps = _reduce_launch_config(
        head_dim, block_s=block_s, use_last_cta=epilogue.use_last_cta
    )
    overrides: dict[str, str | None] = {
        "split_out_ptr": "*fp32",
        "split_lse_ptr": "*fp32",
        "sinks_ptr": opt_ptr(has_sinks, sinks_ptr),
        "gate_ptr": opt_ptr(has_gate, gate_ptr),
        "out_ptr": "*i8" if epilogue.use_fused else fp_ptr,
        "lse_ptr": opt_ptr(store_lse, "*fp32"),
        "rot_buf_ptr": opt_ptr(epilogue.use_fused, "*fp32"),
        "grp_amax_ptr": opt_ptr(epilogue.use_fused, "*fp32"),
        "done_cnt_ptr": opt_ptr(epilogue.use_last_cta, "*i32"),
        "static_scale_ptr": opt_ptr(epilogue.use_fused, "*fp32"),
        "scale_ptr": opt_ptr(epilogue.use_fused, "*fp32"),
    }
    constexprs: dict[str, object] = {
        "gqa": gqa if pack_gqa else 1,
        "pack_gqa": pack_gqa,
        "store_lse": store_lse,
        "has_sinks": has_sinks,
        "has_gate": has_gate,
        "gate_is_scalar": gate_is_scalar,
        "block_s": resolved_block_s,
        "head_dim": head_dim,
        **epilogue.reduce_constexprs(),
    }
    src = build_kernel_source(
        ring_kv_split_reduce_kernel, constexprs=constexprs, overrides=overrides
    )
    return compile_fn(
        src,
        target,
        {"num_warps": num_warps, **lds_only_fence_options(target.backend == "hip")},
    )


__all__ = [
    "RingKVSchedule",
    "alloc_outputs",
    "compile_ring_kv_attention_kernel",
    "compile_ring_kv_split_reduce_kernel",
    "launch_ring_kv_attention",
    "select_schedule",
    "select_tile_config",
]
