"""Thin mechanical NVIDIA SM8x/SM12x kernel launchers (zero tuning or sizing heuristics)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch

from piper_kernels._triton.runtime import device_context

from ..contracts import (
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_STATE_BITS,
)
from .kernels import _v1_viterbi_encode_paged_nvidia_kernel


def launch_viterbi_encode_nvidia(  # noqa: PLR0913 - mirrors kernel ABI
    *,
    bpw: int,
    cap: int,
    grps: int,
    thr: int,
    st: int,
    pairs: int,
    smem_bp: bool,
    dbuf: bool,
    bp_step_u32: int,
    num_grps_per_side: int,
    grid_ctas: int,
    grid_slots: int,
    num_warps: int,
    w_pairs_u64: torch.Tensor,
    q0_h2: torch.Tensor,
    x_rot_t: torch.Tensor,
    x_rms: torch.Tensor,
    page_ids: torch.Tensor,
    bitstreams: torch.Tensor,
    scales: torch.Tensor,
    bs_s0: int,
    sc_s0: int,
    num_groups: int,
    total_tokens: int,
    num_pool_pages: int,
    kv_heads: int,
    page_tokens: int,
    head_dim: int,
    is_value: bool,
    v_bitstreams: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    v_bs_s0: int = 0,
    v_sc_s0: int = 0,
) -> None:
    """Allocate NVIDIA backpointer scratchpad/views and launch the fused Viterbi kernel."""
    del num_groups
    fuse_kv = v_bitstreams is not None
    v_bs_arg = v_bitstreams if v_bitstreams is not None else bitstreams
    v_sc_arg = v_scales if v_scales is not None else scales
    dev = w_pairs_u64.device
    w_arg = w_pairs_u64.view(torch.uint32) if pairs == 1 else w_pairs_u64
    if smem_bp:
        bp_u32 = torch.empty((1,), dtype=torch.uint32, device=dev)
        x_rot_arg = x_rot_t.view(torch.uint32)
    else:
        bp_u32 = torch.empty((grid_slots, head_dim, bp_step_u32), dtype=torch.uint32, device=dev)
        x_rot_arg = x_rot_t

    with device_context(dev):
        _v1_viterbi_encode_paged_nvidia_kernel[(grid_ctas,)](
            w_arg,
            q0_h2,
            bp_u32,
            x_rot_arg,
            x_rms,
            page_ids,
            bitstreams,
            scales,
            v_bs_arg,
            v_sc_arg,
            bs_s0,
            sc_s0,
            v_bs_s0,
            v_sc_s0,
            w_arg.stride(0) if fuse_kv else 0,
            x_rot_arg.stride(0) if fuse_kv else 0,
            x_rms.stride(0) if fuse_kv else 0,
            num_grps_per_side,
            total_tokens,
            grid_slots,
            num_pool_pages,
            kv_heads,
            PAGE_TOK=page_tokens,
            T=head_dim,
            L=TRELLIS_KV_STATE_BITS,
            K=bpw,
            CAP=cap,
            NA=1 << bpw,
            SPAN=TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[bpw],
            WPB=(bpw * head_dim) // 32,
            INV_SCALE=TRELLIS_KV_INV_CODE_SCALE,
            IS_VALUE=is_value,
            GROUPS_PER_CTA=grps,
            GRP_THREADS=thr,
            STATES_PER_TH=st,
            DOUBLE_BUF=dbuf,
            PAIRS_PER_GRP=pairs,
            USE_SMEM_BP=smem_bp,
            FUSE_KV=fuse_kv,
            num_warps=num_warps,
        )


__all__ = ["launch_viterbi_encode_nvidia"]
