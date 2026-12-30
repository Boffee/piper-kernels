"""Shared Triton-free contracts, constants, and planner types for ``ring_kv_attention``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from piper_kernels._triton.targets import AcceleratorTarget, resolve_max_warps_per_cu

SHARED_STAGES: frozenset[str] = frozenset({"attn_d64", "attn_d128", "attn_d256", "reduce"})
HEAD_DIMS: tuple[int, ...] = (64, 128, 256)

# Workspace and ABI limits for Split-KV planning.
MAX_SPLITS = 32
SPLIT_K_WORKSPACE_BYTES = 64 * 1024 * 1024
# Pack GQA heads into the M-tile for short queries so tensor-core tiles stay full while
# long-query prefill (seq_q >= 64) reuses KV via L2 without per-row GQA head decoding.
PACK_GQA_MAX_SEQ_Q = 64
# Minimum warps for serial last-CTA ConvRot INT8 head quantization inside reduce.
CONVROT_LAST_CTA_MIN_WARPS = 4

# Shared V2 closed-vocabulary search-space axes.
# TileConfig maps (block_m, block_n, block_k) -> (query M-tile, head_dim, KV N-tile) so L0
# select_splitk_tile tiles rows by block_m, cols=head_dim in 1 tile, and KV length by block_k.
ATTN_BLOCK_M_VALUES: tuple[int, ...] = (16, 32, 64)
ATTN_KV_BLOCK_VALUES: tuple[int, ...] = (16, 32, 64)
ATTN_NUM_WARPS_VALUES: tuple[int, ...] = (4, 8)
REDUCE_BLOCK_S_VALUES: tuple[int, ...] = (4, 8, 16)
REDUCE_NUM_WARPS_VALUES: tuple[int, ...] = (2, 4, 8)

# Analytical latency-hiding warp ceiling for uncalibrated Split-KV fallback (16 warps/CU =
# 4x 4-warp CTAs/CU across SM80-SM121 and RDNA4, bounded by half of physical CU wave slots).
_RING_KV_MAX_TARGET_WARPS_PER_CU = 16


def ring_kv_target_warps_per_cu(target: AcceleratorTarget) -> int:
    """Return analytical Split-KV target warps/CU (16 on SM80-SM121/RDNA4, bounded by CU slots)."""
    return min(_RING_KV_MAX_TARGET_WARPS_PER_CU, resolve_max_warps_per_cu(target) // 2)


@dataclass(frozen=True, slots=True)
class RingKVInputs:
    """CPU shape and scheduling metadata needed to plan a ``ring_kv_attention`` launch."""

    batch: int
    seq_q: int
    q_heads: int
    kv_heads: int
    head_dim: int
    cache_cap: int
    seq_extra: int = 0
    eff_left: int | None = None
    reduce_min_warps: int = 1


@dataclass(frozen=True, slots=True)
class RingKVPlan:
    """Resolved tile, Split-KV, and reduction launch plan for ``ring_kv_attention``."""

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
    lds_only_fences: bool = False


class RingKVBackend(Protocol):
    """Vendor planner protocol resolving ``RingKVInputs`` into a ``RingKVPlan``."""

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: RingKVInputs,
        *,
        num_multiprocessors: int = 0,
    ) -> RingKVPlan: ...


__all__ = [
    "ATTN_BLOCK_M_VALUES",
    "ATTN_KV_BLOCK_VALUES",
    "ATTN_NUM_WARPS_VALUES",
    "CONVROT_LAST_CTA_MIN_WARPS",
    "HEAD_DIMS",
    "MAX_SPLITS",
    "PACK_GQA_MAX_SEQ_Q",
    "REDUCE_BLOCK_S_VALUES",
    "REDUCE_NUM_WARPS_VALUES",
    "SHARED_STAGES",
    "SPLIT_K_WORKSPACE_BYTES",
    "RingKVBackend",
    "RingKVInputs",
    "RingKVPlan",
    "ring_kv_target_warps_per_cu",
]
