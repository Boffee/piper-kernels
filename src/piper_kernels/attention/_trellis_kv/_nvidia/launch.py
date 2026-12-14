"""Thin mechanical NVIDIA CUDA kernel launchers (zero tuning or sizing heuristics)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.runtime import device_context

from ..contracts import (
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_STATE_BITS,
    EncoderOperands,
)
from ..kernels import trellis_kv_split_reduce_stage1_kernel
from .kernels import trellis_kv_viterbi_encode_paged_nvidia_kernel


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
    if spec.smem_bp:
        bp_u32 = torch.empty((1,), dtype=torch.uint32, device=dev)
        x_rot_arg = operands.x_rot_t.view(torch.uint32)
    else:
        bp_u32 = torch.empty(
            (spec.grid_slots, operands.head_dim, spec.bp_step_u32), dtype=torch.uint32, device=dev
        )
        x_rot_arg = operands.x_rot_t

    with device_context(dev):
        trellis_kv_viterbi_encode_paged_nvidia_kernel[(spec.grid_ctas,)](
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
            spec.grid_slots,
            operands.num_pool_pages,
            operands.kv_heads,
            page_tok=operands.page_tokens,
            t=operands.head_dim,
            state_bits=TRELLIS_KV_STATE_BITS,
            step_bits=spec.bpw,
            cap=spec.cap,
            na=1 << spec.bpw,
            span=TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[spec.bpw],
            wpb=(spec.bpw * operands.head_dim) // 32,
            inv_scale=TRELLIS_KV_INV_CODE_SCALE,
            is_value=operands.is_value,
            groups_per_cta=spec.grps,
            grp_threads=spec.thr,
            states_per_th=spec.st,
            double_buf=spec.dbuf,
            pairs_per_grp=spec.pairs,
            use_smem_bp=spec.smem_bp,
            fuse_kv=fuse_kv,
            num_warps=spec.num_warps,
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
