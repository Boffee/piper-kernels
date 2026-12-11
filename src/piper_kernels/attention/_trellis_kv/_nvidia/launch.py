"""Thin mechanical NVIDIA SM8x/SM12x kernel launchers (zero tuning or sizing heuristics)."""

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
from .kernels import _v1_viterbi_encode_paged_nvidia_kernel


@dataclass(frozen=True, slots=True)
class NvidiaEncoderLaunch:
    """Resolved NVIDIA SM8x/SM12x fused circular Viterbi encoder launch spec."""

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


def launch_viterbi_encode_nvidia(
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
        _v1_viterbi_encode_paged_nvidia_kernel[(spec.grid_ctas,)](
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
            PAGE_TOK=operands.page_tokens,
            T=operands.head_dim,
            L=TRELLIS_KV_STATE_BITS,
            K=spec.bpw,
            CAP=spec.cap,
            NA=1 << spec.bpw,
            SPAN=TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[spec.bpw],
            WPB=(spec.bpw * operands.head_dim) // 32,
            INV_SCALE=TRELLIS_KV_INV_CODE_SCALE,
            IS_VALUE=operands.is_value,
            GROUPS_PER_CTA=spec.grps,
            GRP_THREADS=spec.thr,
            STATES_PER_TH=spec.st,
            DOUBLE_BUF=spec.dbuf,
            PAIRS_PER_GRP=spec.pairs,
            USE_SMEM_BP=spec.smem_bp,
            FUSE_KV=fuse_kv,
            num_warps=spec.num_warps,
        )


__all__ = ["NvidiaEncoderLaunch", "launch_viterbi_encode_nvidia"]
