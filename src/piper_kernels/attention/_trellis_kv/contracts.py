"""Leaf backend plan contracts and shared constants for Trellis V=1 L=11 KV ops."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

TRELLIS_KV_STATE_BITS = 11

# Rate-adaptive 2-sided QTIP Algorithm 4 wrap-overlap spans (even, <= D // 2) for circular L=11.
TRELLIS_KV_CIRCULAR_OVERLAP_SPANS: dict[int, int] = {2: 20, 3: 16, 4: 16, 5: 12, 6: 12}

# Trellis V=1 L=11 Fix8+Rnd codebook constants (shared across encode, decode, and reference).
TRELLIS_KV_CODE_HASH_MULTIPLIER = 0x009E3779
TRELLIS_KV_CODE_OFFSET = 510
TRELLIS_KV_CODE_DIVISOR = 147.800537109375
TRELLIS_KV_MB_FIXED = 63
TRELLIS_KV_INV_CODE_SCALE = 256.0 / (TRELLIS_KV_CODE_DIVISOR * TRELLIS_KV_MB_FIXED)


@dataclass(frozen=True, slots=True)
class EncoderPlan:
    """Backend-specific Viterbi tuning and fused encoder launcher."""

    rht_num_warps: int
    run_fused: Callable[..., None]


@dataclass(frozen=True, slots=True)
class SparseUnionHashConfig:
    """Optional backend-specific LDS/SMEM hash-table sparse block union kernel config."""

    kernel: Any
    max_ucap: int
    max_dups: int
    kwargs: dict[str, object] | Callable[[int], dict[str, object]]


@dataclass(frozen=True, slots=True)
class AttentionPlan:
    """Backend-specific decode/prefill schedule, Split-KV policy, and frozen kernel config."""

    block_m: int
    tile_tokens: int
    select_split_k: Callable[[int, int, int], int]
    tail_block_m: int
    tail_block_n: int
    tail_target_ctas: int
    tail_num_warps: int
    tail_num_stages: int
    frozen_kernel: Any
    frozen_kwargs: dict[str, object]
    sparse_union_hash: SparseUnionHashConfig | None = None
    reduce_block_s32_warps: int = 4
    reduce_stage1_max_rows: int = 0
    supports_decode_pdl: bool = False
    fused_tail_max_cap_m1: int = 16
    reduce_last_cta_max_tokens: int = 0


type EncoderPlanner = Callable[[torch.device, int], EncoderPlan]
type AttentionPlanner = Callable[[torch.device, int, int, int | None], AttentionPlan]


__all__ = [
    "TRELLIS_KV_CIRCULAR_OVERLAP_SPANS",
    "TRELLIS_KV_CODE_DIVISOR",
    "TRELLIS_KV_CODE_HASH_MULTIPLIER",
    "TRELLIS_KV_CODE_OFFSET",
    "TRELLIS_KV_INV_CODE_SCALE",
    "TRELLIS_KV_MB_FIXED",
    "TRELLIS_KV_STATE_BITS",
    "AttentionPlan",
    "AttentionPlanner",
    "EncoderPlan",
    "EncoderPlanner",
    "SparseUnionHashConfig",
]
