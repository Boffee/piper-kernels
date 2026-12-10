"""AMD gfx1200/gfx1201 Trellis KV concrete kernel configs, stage tables, and WGP wave math.

All tuned configs and rule tables live in the per-GPU modules (``gfx1200.py``, ``gfx1201.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..._tuning import (
    ReduceRule,
    Rule,
    SparseUnionBitonicConfig,
    SparseUnionConfig,
    SparseUnionHashConfig,
    SparseUnionRule,
    SparseUnionSharedConfig,
    SparseUnionTuning,
    TailConfig,
    clamp_sparse_union,
    match_rule,
    match_sparse_union,
    match_split_k_rule,
)

# Maximum union capacity dispatched to the 4096-slot (32 KB LDS) hash table (~62.5% load factor).
AMD_SPARSE_UNION_HASH_CAP = 4096
AMD_SPARSE_UNION_HASH_MAX_UCAP = 2560
AMD_SPARSE_UNION_HASH_MAX_DUPS = 32
AMD_SPARSE_UNION_HASH_WARPS = 16


# ---------------------------------------------------------------------------
# AMD-specific concrete kernel config dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DecodeM0Config:
    """AMD gfx1200/gfx1201 MODE 0 (Split-N/Split-D low-M decode) frozen-KV kernel config."""

    bm: int
    warps: int
    tile: int
    ctas_per_wgp: int
    max_splits: int = 128


@dataclass(frozen=True, slots=True)
class PrefillM1Config:
    """AMD gfx1200/gfx1201 MODE 1 (cooperative multi-warp prefill/MTP) kernel config."""

    bm: int
    warps: int
    tile: int
    ctas_per_wgp: int
    max_splits: int = 64
    min_tiles_per_cu_split: int = 2
    min_tiles_per_full_split: int = 4


type FrozenConfig = DecodeM0Config | PrefillM1Config


@dataclass(frozen=True, slots=True)
class ReduceConfig:
    """AMD Split-KV unrotate reduction kernel ``(BLOCK_S, num_warps)`` config."""

    block_s: int
    warps: int
    last_cta_warps: int


# ---------------------------------------------------------------------------
# Per-stage tuning tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EncoderTuning:
    """AMD gfx1200/gfx1201 Viterbi encoder RHT warps and WGP/Infinity-Cache budgets."""

    rht_num_warps: int
    wgp_lds_bytes: int
    l2_budget_mb: int


@dataclass(frozen=True, slots=True)
class FrozenTuning:
    """Frozen attention workspace cap, CU/WGP ratio, and per-head_dim rule table."""

    split_k_workspace_bytes: int
    cus_per_wgp: int
    rules: tuple[Rule[FrozenConfig], ...]


@dataclass(frozen=True, slots=True)
class TailTuning:
    """Live-tail fused-cap thresholds, WGP residency, and separate-tail rule table."""

    fused_max_seq_q: int
    fused_max_cap_m1: int
    fused_max_cap: int
    ctas_per_wgp: int
    rules: tuple[Rule[TailConfig], ...]
    max_splits: int = 16


@dataclass(frozen=True, slots=True)
class ReduceTuning:
    """Split-KV reduction unrotate rule table."""

    rules: tuple[ReduceRule[ReduceConfig], ...]


@dataclass(frozen=True, slots=True)
class QuantTuning:
    """ConvRot quantization last-CTA vs parallel cutoff."""

    last_cta_max_tokens: int


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete, self-contained tuning profile for one AMD GPU architecture."""

    encoder: EncoderTuning
    sparse_union: SparseUnionTuning
    frozen: FrozenTuning
    tail: TailTuning
    reduce: ReduceTuning
    quant: QuantTuning


# ---------------------------------------------------------------------------
# AMD reduce selector and WGP-aligned Split-K wave math
# ---------------------------------------------------------------------------


def match_reduce_rule(
    tuning: ReduceTuning,
    *,
    has_frozen: bool,
    eff_split_k: int,
    use_last_cta_quant: bool,
) -> tuple[int, int]:
    """Return ``(BLOCK_S, num_warps)`` matching ``eff_split_k`` and ``use_last_cta_quant``."""
    cfg = match_split_k_rule(tuning.rules, has_frozen=has_frozen, split_k=eff_split_k)
    return cfg.block_s, cfg.last_cta_warps if use_last_cta_quant else cfg.warps


def select_split_k(
    frozen: FrozenConfig,
    *,
    workspace_bytes: int,
    cus_per_wgp: int,
    base_ctas: int,
    total_tiles: int,
    num_wgps: int,
    bytes_per_split: int,
) -> int:
    """Compute residency-aware Split-KV count bounded by tile work and ``workspace_bytes``."""
    target_ctas = max(1, num_wgps * frozen.ctas_per_wgp)
    mem_cap_splits = max(1, workspace_bytes // max(1, bytes_per_split))
    if base_ctas <= 0 or total_tiles <= 1 or base_ctas >= target_ctas:
        return 1
    max_splits = min(total_tiles, frozen.max_splits, mem_cap_splits)
    match frozen:
        case DecodeM0Config():
            # Unified MODE 0 (1w D=128 / 2w Split-D D=256) has zero epilogue barriers and
            # 32 tok/tile, so 1 tile/split up to full WGP residency cleanly saturates CUs.
            desired = min(max(1, max_splits), max(1, target_ctas // base_ctas))
        case PrefillM1Config() as prefill:
            # MODE 1 cooperative prefill amortizes LDS setup across >=min_tiles_per_cu_split
            # up to 1 CTA/CU (>=min_tiles_per_full_split for deeper residency).
            one_per_cu = max(1, num_wgps * cus_per_wgp)
            splits_for_cu = min(
                max(1, total_tiles // prefill.min_tiles_per_cu_split),
                max(1, one_per_cu // base_ctas),
            )
            splits_for_full = min(
                max(1, total_tiles // prefill.min_tiles_per_full_split),
                max(1, target_ctas // base_ctas),
            )
            desired = min(max(1, max_splits), max(splits_for_cu, splits_for_full))
    tiles_per_split = (total_tiles + desired - 1) // desired
    return max(1, (total_tiles + tiles_per_split - 1) // tiles_per_split)


__all__ = [
    "AMD_SPARSE_UNION_HASH_CAP",
    "AMD_SPARSE_UNION_HASH_MAX_DUPS",
    "AMD_SPARSE_UNION_HASH_MAX_UCAP",
    "AMD_SPARSE_UNION_HASH_WARPS",
    "AmdArchTuning",
    "DecodeM0Config",
    "EncoderTuning",
    "FrozenConfig",
    "FrozenTuning",
    "PrefillM1Config",
    "QuantTuning",
    "ReduceConfig",
    "ReduceRule",
    "ReduceTuning",
    "Rule",
    "SparseUnionBitonicConfig",
    "SparseUnionConfig",
    "SparseUnionHashConfig",
    "SparseUnionRule",
    "SparseUnionSharedConfig",
    "SparseUnionTuning",
    "TailConfig",
    "TailTuning",
    "clamp_sparse_union",
    "match_reduce_rule",
    "match_rule",
    "match_sparse_union",
    "select_split_k",
]
