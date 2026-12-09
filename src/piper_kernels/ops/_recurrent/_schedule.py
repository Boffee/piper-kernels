"""Shared Triton-free launch schedule dataclasses for Gated DeltaNet kernels."""

from __future__ import annotations

from dataclasses import dataclass


def next_pow2(n: int) -> int:
    """Return the smallest power of two ``>= n`` for positive integer ``n``."""
    return 1 << (n - 1).bit_length()


@dataclass(frozen=True, slots=True)
class GdnRecurrentWorkload:
    """Launch-shape and invariant summary for recurrent GDN schedule selection."""

    block_k: int
    d_v: int = 0
    has_rms_norm: bool = False
    seq_len: int = 1
    total_heads: int = 0
    commit: bool = True
    state_contiguous: bool = False


@dataclass(frozen=True, slots=True)
class GdnRecurrentSchedule:
    """Target-aware launch schedule for fused recurrent GDN decode."""

    block_v: int
    num_warps: int
    lds_only_fences: bool = False


@dataclass(frozen=True, slots=True)
class GdnChunkSchedule:
    """Target-aware launch schedule for chunked GDN prefill kernels."""

    prep_block_t: int = 8
    tril_warps: int = 2
    wy_block_d: int = 64
    wy_warps: int = 8
    scan_block_v: int = 16
    scan_warps: int = 8
    scan_stages: int = 1
    out_pre_decay_q: bool = False
    out_block_k: int = 64
    out_block_v: int = 64
    out_warps: int = 8
    out_stages: int = 1
    lds_only_fences: bool = False
