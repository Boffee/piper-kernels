"""Thin mechanical NVIDIA CUDA kernel launchers (with hardware occupancy clamping)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import (
    NVIDIA_CTA_RESERVED_SMEM_BYTES,
    NVIDIA_SM_REGFILE_WORDS,
    NVIDIA_WARP_REG_ALLOC_GRANULARITY,
    WARP_SIZE,
    AcceleratorTarget,
    resolve_max_blocks_per_cu,
    resolve_max_warps_per_cu,
    resolve_shared_mem_bytes_per_mp,
)

from ..contracts import (
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_STATE_BITS,
    EncoderOperands,
)
from ..kernels import trellis_kv_split_reduce_stage1_kernel
from .kernels import trellis_kv_viterbi_encode_paged_nvidia_kernel

_ENCODER_MAX_CTAS_PER_SM_CACHE: dict[tuple[object, ...], int] = {}


def _nvidia_max_active_ctas_per_sm(
    *,
    n_regs: int,
    shared_bytes: int,
    num_warps: int,
    regs_per_sm: int,
    max_threads_per_sm: int,
    smem_per_sm: int,
    max_blocks_per_sm: int,
) -> int:
    """Compute exact SM80-SM121 resident CTAs/SM from compiled register & SMEM footprint."""
    warps_cap = max(1, max_threads_per_sm // max(WARP_SIZE, num_warps * WARP_SIZE))
    if n_regs > 0 and regs_per_sm > 0:
        # SM80-SM121 allocate registers across 4 warp schedulers in 256-reg/warp (8/thread) units.
        granularity = NVIDIA_WARP_REG_ALLOC_GRANULARITY
        regs_per_warp = -(-(n_regs * WARP_SIZE) // granularity) * granularity
        sub_warps = (regs_per_sm // 4) // max(granularity, regs_per_warp)
        reg_cap = (4 * sub_warps) // max(1, num_warps)
    else:
        reg_cap = warps_cap
    # CUDA CC 8.0-12.x drivers reserve 1 KB SMEM per resident CTA (matches cuOccupancy).
    smem_cap = (
        smem_per_sm // (shared_bytes + NVIDIA_CTA_RESERVED_SMEM_BYTES)
        if (shared_bytes > 0 and smem_per_sm > 0)
        else warps_cap
    )
    return max(1, min(max_blocks_per_sm, warps_cap, reg_cap, smem_cap))


@dataclass(frozen=True, slots=True)
class NvidiaEncoderLaunch:
    """Resolved NVIDIA CUDA fused circular Viterbi encoder launch spec."""

    bpw: int
    cap: int
    grps: int
    thr: int
    st: int
    pairs: int
    smem_bp: bool
    dbuf: bool
    bp_step_u32: int
    num_grps_per_side: int
    grid_ctas: int
    grid_slots: int
    num_warps: int
    num_sms: int = 1


def _resolve_persistent_grid(
    dev: torch.device,
    operands: EncoderOperands,
    spec: NvidiaEncoderLaunch,
    *,
    w_arg: torch.Tensor,
    x_rot_arg: torch.Tensor,
    v_bs_arg: torch.Tensor,
    v_sc_arg: torch.Tensor,
    fuse_kv: bool,
    constexprs: dict[str, object],
) -> tuple[int, int]:
    """Clamp persistent encoder CTAs to exact compiled SM register+SMEM occupancy."""
    if spec.smem_bp or spec.grid_ctas <= spec.num_sms or dev.type != "cuda":
        return spec.grid_ctas, spec.grid_slots
    dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    cache_key = (
        dev_idx,
        spec.bpw,
        operands.head_dim,
        operands.page_tokens,
        spec.grps,
        spec.thr,
        spec.st,
        spec.pairs,
        spec.dbuf,
        fuse_kv,
        operands.is_value,
        operands.bs_s0 == 1,
        operands.sc_s0 == 1,
    )
    max_ctas_per_sm = _ENCODER_MAX_CTAS_PER_SM_CACHE.get(cache_key)
    if max_ctas_per_sm is None:
        compiled = trellis_kv_viterbi_encode_paged_nvidia_kernel.warmup(
            w_arg,
            operands.q0_h2,
            operands.bitstreams,
            x_rot_arg,
            operands.x_rms,
            operands.page_ids,
            operands.bitstreams,
            operands.scales,
            v_bs_arg,
            v_sc_arg,
            operands.bs_s0,
            operands.sc_s0,
            operands.v_bs_s0,
            operands.v_sc_s0,
            w_arg.stride(0) if fuse_kv else 0,
            x_rot_arg.stride(0) if fuse_kv else 0,
            operands.x_rms.stride(0) if fuse_kv else 0,
            spec.num_grps_per_side,
            operands.total_tokens,
            spec.grid_slots,
            operands.num_pool_pages,
            operands.kv_heads,
            grid=(1,),
            **constexprs,
        )
        if compiled is not None:
            _ = compiled.run
            props = torch.cuda.get_device_properties(dev_idx)
            target = AcceleratorTarget.from_device(dev)
            default_threads = resolve_max_warps_per_cu(target) * WARP_SIZE
            default_smem = resolve_shared_mem_bytes_per_mp(target)
            max_ctas_per_sm = _nvidia_max_active_ctas_per_sm(
                n_regs=int(getattr(compiled, "n_regs", 0) or 0),
                shared_bytes=int(getattr(getattr(compiled, "metadata", None), "shared", 0) or 0),
                num_warps=spec.num_warps,
                regs_per_sm=int(
                    getattr(props, "regs_per_multiprocessor", NVIDIA_SM_REGFILE_WORDS)
                    or NVIDIA_SM_REGFILE_WORDS
                ),
                max_threads_per_sm=int(
                    getattr(props, "max_threads_per_multi_processor", default_threads)
                    or default_threads
                ),
                smem_per_sm=int(
                    getattr(props, "shared_memory_per_multiprocessor", default_smem) or default_smem
                ),
                max_blocks_per_sm=resolve_max_blocks_per_cu(target),
            )
            _ENCODER_MAX_CTAS_PER_SM_CACHE[cache_key] = max_ctas_per_sm
    if max_ctas_per_sm is None:
        return spec.grid_ctas, spec.grid_slots
    eff_grid_ctas = min(spec.grid_ctas, spec.num_sms * max_ctas_per_sm)
    return eff_grid_ctas, eff_grid_ctas * spec.grps


def launch_viterbi_encode(
    operands: EncoderOperands,
    *,
    spec: NvidiaEncoderLaunch,
) -> None:
    """Allocate NVIDIA backpointer scratchpad/views and launch the fused Viterbi kernel."""
    fuse_kv = operands.v_bitstreams is not None
    v_bs_arg = operands.v_bitstreams if operands.v_bitstreams is not None else operands.bitstreams
    v_sc_arg = operands.v_scales if operands.v_scales is not None else operands.scales
    dev = operands.w_pairs_u64.device
    w_arg = operands.w_pairs_u64.view(torch.uint32) if spec.pairs == 1 else operands.w_pairs_u64
    x_rot_arg = operands.x_rot_t.view(torch.uint32) if spec.smem_bp else operands.x_rot_t
    constexprs: dict[str, object] = {
        "page_tok": operands.page_tokens,
        "t": operands.head_dim,
        "state_bits": TRELLIS_KV_STATE_BITS,
        "step_bits": spec.bpw,
        "cap": spec.cap,
        "na": 1 << spec.bpw,
        "span": TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[spec.bpw],
        "wpb": (spec.bpw * operands.head_dim) // 32,
        "inv_scale": TRELLIS_KV_INV_CODE_SCALE,
        "is_value": operands.is_value,
        "groups_per_cta": spec.grps,
        "grp_threads": spec.thr,
        "states_per_th": spec.st,
        "double_buf": spec.dbuf,
        "pairs_per_grp": spec.pairs,
        "use_smem_bp": spec.smem_bp,
        "fuse_kv": fuse_kv,
        "num_warps": spec.num_warps,
    }

    with device_context(dev):
        eff_grid_ctas, eff_grid_slots = _resolve_persistent_grid(
            dev,
            operands,
            spec,
            w_arg=w_arg,
            x_rot_arg=x_rot_arg,
            v_bs_arg=v_bs_arg,
            v_sc_arg=v_sc_arg,
            fuse_kv=fuse_kv,
            constexprs=constexprs,
        )
        if spec.smem_bp:
            bp_u32 = torch.empty((1,), dtype=torch.uint32, device=dev)
        else:
            bp_u32 = torch.empty(
                (eff_grid_slots, operands.head_dim, spec.bp_step_u32),
                dtype=torch.uint32,
                device=dev,
            )
        trellis_kv_viterbi_encode_paged_nvidia_kernel[(eff_grid_ctas,)](
            w_arg,
            operands.q0_h2,
            bp_u32,
            x_rot_arg,
            operands.x_rms,
            operands.page_ids,
            operands.bitstreams,
            operands.scales,
            v_bs_arg,
            v_sc_arg,
            operands.bs_s0,
            operands.sc_s0,
            operands.v_bs_s0,
            operands.v_sc_s0,
            w_arg.stride(0) if fuse_kv else 0,
            x_rot_arg.stride(0) if fuse_kv else 0,
            operands.x_rms.stride(0) if fuse_kv else 0,
            spec.num_grps_per_side,
            operands.total_tokens,
            eff_grid_slots,
            operands.num_pool_pages,
            operands.kv_heads,
            **constexprs,
        )


@dataclass(frozen=True, slots=True)
class NvidiaStage1ReduceLaunch:
    """Resolved NVIDIA CUDA two-stage Split-KV reduction stage-1 launch spec."""

    q_heads: int
    kv_heads: int
    seq_q: int
    m_out: int
    eff_split_k: int
    num_chunks: int
    total_rows: int
    head_dim: int
    gqa: int
    pack_gqa: bool
    frozen_per_query: bool
    m_pad_per_q: int
    frozen_group_q: int
    stage1_chunk_s: int
    stage1_warps: int
    pdl_launch_dependents: bool


def launch_split_kv_reduce_stage1(
    out_rot: torch.Tensor,
    lse: torch.Tensor,
    *,
    spec: NvidiaStage1ReduceLaunch,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Allocate chunk buffers and launch two-stage Split-KV reduction stage 1."""
    num_chunks = spec.num_chunks
    dev = out_rot.device
    mid_out = torch.empty(
        (spec.total_rows, num_chunks, spec.head_dim), dtype=torch.float32, device=dev
    )
    mid_lse = torch.empty((spec.total_rows, num_chunks), dtype=torch.float32, device=dev)
    with device_context(dev):
        trellis_kv_split_reduce_stage1_kernel[(spec.total_rows, num_chunks)](
            out_rot,
            lse,
            mid_out,
            mid_lse,
            spec.q_heads,
            spec.kv_heads,
            spec.seq_q,
            spec.m_out,
            spec.eff_split_k,
            num_chunks,
            gqa=spec.gqa,
            pack_gqa=spec.pack_gqa,
            head_dim=spec.head_dim,
            chunk_s=spec.stage1_chunk_s,
            frozen_per_query=spec.frozen_per_query,
            m_pad_per_q=spec.m_pad_per_q,
            frozen_group_q=spec.frozen_group_q,
            pdl_launch_dependents=spec.pdl_launch_dependents,
            num_warps=spec.stage1_warps,
        )
    return mid_out, mid_lse, num_chunks


__all__ = [
    "NvidiaEncoderLaunch",
    "NvidiaStage1ReduceLaunch",
    "launch_split_kv_reduce_stage1",
    "launch_viterbi_encode",
]
