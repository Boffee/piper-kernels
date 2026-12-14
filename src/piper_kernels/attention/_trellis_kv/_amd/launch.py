"""Thin mechanical AMD gfx1200/gfx1201 kernel launchers (zero tuning or sizing heuristics)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context

from ..contracts import (
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_STATE_BITS,
    EncoderOperands,
)
from .kernels import trellis_kv_viterbi_encode_paged_amd_kernel


@dataclass(frozen=True, slots=True)
class AmdEncoderLaunch:
    """Resolved AMD gfx1200/gfx1201 fused circular Viterbi encoder launch spec."""

    bpw: int
    cap: int
    threads: int
    use_readlane: bool
    bp_step_stride: int
    grid_ctas: int
    num_warps: int


def launch_viterbi_encode(
    operands: EncoderOperands,
    *,
    spec: AmdEncoderLaunch,
) -> None:
    """Allocate AMD backpointer scratchpad and launch the fused circular Viterbi kernel."""
    fuse_kv = operands.v_bitstreams is not None
    v_bs_arg = operands.v_bitstreams if operands.v_bitstreams is not None else operands.bitstreams
    v_sc_arg = operands.v_scales if operands.v_scales is not None else operands.scales
    dev = operands.w_pairs_u64.device
    bp_dtype = torch.uint16 if spec.bpw == 2 else torch.uint32
    bp = torch.empty(
        (spec.grid_ctas, operands.head_dim, spec.bp_step_stride), dtype=bp_dtype, device=dev
    )
    with device_context(dev):
        trellis_kv_viterbi_encode_paged_amd_kernel[(spec.grid_ctas,)](
            operands.w_pairs_u64,
            operands.q0_h2,
            bp,
            operands.x_rot_t,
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
            operands.w_pairs_u64.stride(0) if fuse_kv else 0,
            operands.x_rot_t.stride(0) if fuse_kv else 0,
            operands.x_rms.stride(0) if fuse_kv else 0,
            operands.num_groups,
            operands.total_tokens,
            spec.grid_ctas,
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
            THREADS=spec.threads,
            STATES_PER_TH=spec.cap // spec.threads,
            USE_READLANE=spec.use_readlane,
            FUSE_KV=fuse_kv,
            num_warps=spec.num_warps,
            **lds_only_fence_options(True),
        )


__all__ = ["AmdEncoderLaunch", "launch_viterbi_encode"]
