"""Thin mechanical AMD gfx1200/gfx1201 kernel launchers (zero tuning or sizing heuristics)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context

from ..contracts import (
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_STATE_BITS,
)
from .kernels import _v1_viterbi_encode_paged_amd_kernel


def launch_viterbi_encode_amd(  # noqa: PLR0913 - mirrors kernel ABI
    *,
    bpw: int,
    cap: int,
    threads: int,
    use_readlane: bool,
    bp_step_stride: int,
    grid_ctas: int,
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
    """Allocate AMD backpointer scratchpad and launch the fused circular Viterbi kernel."""
    fuse_kv = v_bitstreams is not None
    v_bs_arg = v_bitstreams if v_bitstreams is not None else bitstreams
    v_sc_arg = v_scales if v_scales is not None else scales
    dev = w_pairs_u64.device
    bp_dtype = torch.uint16 if bpw == 2 else torch.uint32
    bp = torch.empty((grid_ctas, head_dim, bp_step_stride), dtype=bp_dtype, device=dev)
    with device_context(dev):
        _v1_viterbi_encode_paged_amd_kernel[(grid_ctas,)](
            w_pairs_u64,
            q0_h2,
            bp,
            x_rot_t,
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
            w_pairs_u64.stride(0) if fuse_kv else 0,
            x_rot_t.stride(0) if fuse_kv else 0,
            x_rms.stride(0) if fuse_kv else 0,
            num_groups,
            total_tokens,
            grid_ctas,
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
            THREADS=threads,
            STATES_PER_TH=cap // threads,
            USE_READLANE=use_readlane,
            FUSE_KV=fuse_kv,
            num_warps=num_warps,
            **lds_only_fence_options(True),
        )


__all__ = ["launch_viterbi_encode_amd"]
