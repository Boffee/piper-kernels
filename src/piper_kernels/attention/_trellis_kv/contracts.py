"""Leaf backend plan contracts and shared constants for Trellis V=1 L=11 KV ops."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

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


class SparseUnionScheduler(Protocol):
    """Backend sparse-union schedule resolver."""

    def __call__(
        self,
        device: torch.device,
        *,
        head_dim: int,
        gqa: int,
        seq_q: int,
        max_blocks: int,
        per_query: bool,
    ) -> tuple[int, int, int] | None: ...


@dataclass(frozen=True, slots=True)
class PreReduceInputs:
    """Inputs passed to an optional backend pre-reduce stage (e.g. stage-1 Split-KV reduce)."""

    out_rot: torch.Tensor
    lse: torch.Tensor
    q_heads: int
    kv_heads: int
    seq_q: int
    m_out: int
    eff_split_k: int
    total_rows: int
    head_dim: int
    gqa: int
    pack_gqa: bool
    frozen_per_query: bool
    m_pad_per_q: int
    frozen_group_q: int


type PreReduceRunner = Callable[[PreReduceInputs], tuple[torch.Tensor, torch.Tensor, int]]


@dataclass(frozen=True, slots=True)
class AttentionStageInputs:
    """Runtime decode shape facts passed to a backend's stage configurator."""

    has_frozen: bool
    has_tail: bool
    seq_q: int
    tail_cap: int
    total_tokens: int
    total_rows: int
    q_heads: int
    eff_split_k: int
    use_sparse_union: bool
    needs_fallback: bool
    use_fused_convrot: bool
    needs_rot_buf: bool


@dataclass(frozen=True, slots=True)
class AttentionStageConfig:
    """Backend-resolved stage switches, launch kwargs, and optional pre-reduce pass."""

    use_fused_small_tail: bool
    use_last_cta_quant: bool
    sparse_union_max_warps: int
    prep_kwargs: dict[str, object]
    frozen_launch_kwargs: dict[str, object]
    tail_launch_kwargs: dict[str, object]
    reduce_kwargs: dict[str, object]
    quant_stride64_kwargs: dict[str, object]
    quant_groups_kwargs: dict[str, object]
    run_pre_reduce: PreReduceRunner | None = None


type AttentionStageConfigurer = Callable[[AttentionStageInputs], AttentionStageConfig]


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
    configure_stages: AttentionStageConfigurer
    sparse_union_hash: SparseUnionHashConfig | None = None


type EncoderPlanner = Callable[[torch.device, int], EncoderPlan]
type AttentionPlanner = Callable[[torch.device, int, int, int | None], AttentionPlan]


@dataclass(frozen=True, slots=True)
class TrellisKVBackend:
    """Single vendor front-door contract consumed by shared Trellis KV dispatch."""

    plan_encoder: EncoderPlanner
    plan_attention: AttentionPlanner
    select_sparse_union_schedule: SparseUnionScheduler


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
    "AttentionStageConfig",
    "AttentionStageConfigurer",
    "AttentionStageInputs",
    "EncoderPlan",
    "EncoderPlanner",
    "PreReduceInputs",
    "PreReduceRunner",
    "SparseUnionHashConfig",
    "SparseUnionScheduler",
    "TrellisKVBackend",
]
