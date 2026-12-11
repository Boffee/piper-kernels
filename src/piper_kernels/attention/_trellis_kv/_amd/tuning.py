"""AMD gfx1200/gfx1201 Trellis KV tuning schema, wave math, invariants, and JSON table loader.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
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
    is_power_of_2,
    match_rule,
    match_sparse_union,
    match_split_k_rule,
    validate_sparse_union_tuning,
    validate_tail_rules,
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
class AmdDecodeM0Config:
    """AMD gfx1200/gfx1201 MODE 0 (Split-N/Split-D low-M decode) frozen-KV kernel config."""

    bm: int
    warps: int
    tile: int
    ctas_per_wgp: int
    max_splits: int = 128


@dataclass(frozen=True, slots=True)
class AmdPrefillM1Config:
    """AMD gfx1200/gfx1201 MODE 1 (cooperative multi-warp prefill/MTP) kernel config."""

    bm: int
    warps: int
    tile: int
    ctas_per_wgp: int
    max_splits: int = 64
    min_tiles_per_cu_split: int = 2
    min_tiles_per_full_split: int = 4


type AmdFrozenConfig = AmdDecodeM0Config | AmdPrefillM1Config


@dataclass(frozen=True, slots=True)
class AmdReduceConfig:
    """AMD Split-KV unrotate reduction kernel ``(BLOCK_S, num_warps)`` config."""

    block_s: int
    warps: int
    last_cta_warps: int


# ---------------------------------------------------------------------------
# Per-stage tuning tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AmdEncoderTuning:
    """AMD gfx1200/gfx1201 Viterbi encoder RHT warps and WGP/Infinity-Cache budgets."""

    rht_num_warps: int
    wgp_lds_bytes: int
    l2_budget_mb: int
    wgp_max_threads: int = 1024


@dataclass(frozen=True, slots=True)
class AmdFrozenTuning:
    """Frozen attention workspace cap, CU/WGP ratio, and per-head_dim rule table."""

    split_k_workspace_bytes: int
    cus_per_wgp: int
    rules: tuple[Rule[AmdFrozenConfig], ...]


@dataclass(frozen=True, slots=True)
class AmdTailTuning:
    """Live-tail fused-cap thresholds, WGP residency, and separate-tail rule table."""

    fused_max_seq_q: int
    fused_max_cap_m1: int
    fused_max_cap: int
    ctas_per_wgp: int
    rules: tuple[Rule[TailConfig], ...]
    max_splits: int = 16


@dataclass(frozen=True, slots=True)
class AmdReduceTuning:
    """Split-KV reduction unrotate rule table."""

    rules: tuple[ReduceRule[AmdReduceConfig], ...]


@dataclass(frozen=True, slots=True)
class AmdQuantTuning:
    """ConvRot quantization last-CTA vs parallel cutoff."""

    last_cta_max_tokens: int


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete, self-contained tuning profile for one AMD GPU architecture."""

    encoder: AmdEncoderTuning
    sparse_union: SparseUnionTuning
    frozen: AmdFrozenTuning
    tail: AmdTailTuning
    reduce: AmdReduceTuning
    quant: AmdQuantTuning


# ---------------------------------------------------------------------------
# Declarative JSON table loading and target routing
# ---------------------------------------------------------------------------

TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"quant"})
TAG_TYPES: Mapping[str, type] = MappingProxyType(
    {
        "decode_m0": AmdDecodeM0Config,
        "prefill_m1": AmdPrefillM1Config,
        "hash": SparseUnionHashConfig,
        "bitonic": SparseUnionBitonicConfig,
        "shared": SparseUnionSharedConfig,
    }
)
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(
    TUNING_DATA_PATH, AmdArchTuning, tag_types=TAG_TYPES
)


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native AMD gfx1200/gfx1201 Trellis KV kernels."""
    return sys.platform in ("linux", "win32") and target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the self-contained tuning table for an AMD gfx1200/gfx1201 target, or ``None``."""
    if not supports_target(target):
        return None
    if target.is_hip_architecture("gfx1200"):
        return ARCH_TUNINGS["gfx1200"]
    return ARCH_TUNINGS["gfx1201"]


# ---------------------------------------------------------------------------
# AMD reduce selector and WGP-aligned Split-K wave math
# ---------------------------------------------------------------------------


def match_reduce_rule(
    tuning: AmdReduceTuning,
    *,
    has_frozen: bool,
    eff_split_k: int,
    use_last_cta_quant: bool,
) -> tuple[int, int]:
    """Return ``(BLOCK_S, num_warps)`` matching ``eff_split_k`` and ``use_last_cta_quant``."""
    cfg = match_split_k_rule(tuning.rules, has_frozen=has_frozen, split_k=eff_split_k)
    return cfg.block_s, cfg.last_cta_warps if use_last_cta_quant else cfg.warps


def select_split_k(
    frozen: AmdFrozenConfig,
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
        case AmdDecodeM0Config():
            desired = min(max(1, max_splits), max(1, target_ctas // base_ctas))
        case AmdPrefillM1Config() as prefill:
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


# ---------------------------------------------------------------------------
# Physical, ABI, and completeness invariant validation
# ---------------------------------------------------------------------------


def _validate_amd_frozen(tuning: AmdFrozenTuning) -> None:
    if tuning.split_k_workspace_bytes < 1 or tuning.cus_per_wgp < 1:
        raise ValueError("frozen workspace bytes and cus_per_wgp must be >= 1")
    for d in (128, 256):
        d_rules = [r for r in tuning.rules if r.d == d]
        if not any(r.max_m is None for r in d_rules):
            raise ValueError(f"frozen.rules missing catch-all (max_m=None) rule for d={d}")
        for r in d_rules:
            cfg = r.cfg
            if cfg.ctas_per_wgp < 1 or cfg.max_splits < 1:
                raise ValueError(f"Invalid residency/splits in AMD frozen rule {r}")
            if isinstance(cfg, AmdDecodeM0Config):
                if cfg.bm != 16 or cfg.tile != 32 or cfg.warps != d // 128:
                    raise ValueError(f"Invalid AMD AmdDecodeM0Config for d={d}: {cfg}")
            elif (
                cfg.bm not in (64, 128, 256)
                or cfg.tile != 64
                or cfg.warps != cfg.bm // 16
                or cfg.min_tiles_per_cu_split < 1
                or cfg.min_tiles_per_full_split < 1
            ):
                raise ValueError(f"Invalid AMD AmdPrefillM1Config for d={d}: {cfg}")


def _validate_amd_tail_and_reduce(tail: AmdTailTuning, reduce: AmdReduceTuning) -> None:
    if tail.fused_max_seq_q < 0 or tail.fused_max_cap < 0 or tail.fused_max_cap_m1 < 0:
        raise ValueError("tail fused caps must be >= 0")
    if tail.ctas_per_wgp < 1 or tail.max_splits < 1:
        raise ValueError("tail.ctas_per_wgp and tail.max_splits must be >= 1")
    validate_tail_rules(tail.rules, vendor="AMD")
    if not any(r.max_split_k is None for r in reduce.rules):
        raise ValueError("reduce.rules missing catch-all (max_split_k=None) rule")
    for r in reduce.rules:
        rc = r.cfg
        if (
            not is_power_of_2(rc.block_s)
            or not is_power_of_2(rc.warps)
            or not is_power_of_2(rc.last_cta_warps)
        ):
            raise ValueError(f"Invalid AMD AmdReduceConfig: {rc}")


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD Trellis KV table."""
    del arch
    enc = tuning.encoder
    if (
        not is_power_of_2(enc.rht_num_warps)
        or enc.wgp_lds_bytes < 65536
        or enc.l2_budget_mb < 1
        or enc.wgp_max_threads < 256
        or enc.wgp_max_threads % 32 != 0
    ):
        raise ValueError(f"Invalid AMD AmdEncoderTuning: {enc}")
    _validate_amd_frozen(tuning.frozen)
    _validate_amd_tail_and_reduce(tuning.tail, tuning.reduce)
    validate_sparse_union_tuning(
        tuning.sparse_union,
        allowed_bms=(64, 128, 256),
        max_hash_ucap=AMD_SPARSE_UNION_HASH_MAX_UCAP,
        vendor="AMD",
    )
    if tuning.quant.last_cta_max_tokens < 0:
        raise ValueError("quant.last_cta_max_tokens must be >= 0")


__all__ = [
    "AMD_SPARSE_UNION_HASH_CAP",
    "AMD_SPARSE_UNION_HASH_MAX_DUPS",
    "AMD_SPARSE_UNION_HASH_MAX_UCAP",
    "AMD_SPARSE_UNION_HASH_WARPS",
    "ARCH_TUNINGS",
    "TAG_TYPES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdDecodeM0Config",
    "AmdEncoderTuning",
    "AmdFrozenConfig",
    "AmdFrozenTuning",
    "AmdPrefillM1Config",
    "AmdQuantTuning",
    "AmdReduceConfig",
    "AmdReduceTuning",
    "AmdTailTuning",
    "ReduceRule",
    "Rule",
    "SparseUnionBitonicConfig",
    "SparseUnionConfig",
    "SparseUnionHashConfig",
    "SparseUnionRule",
    "SparseUnionSharedConfig",
    "SparseUnionTuning",
    "TailConfig",
    "clamp_sparse_union",
    "match_reduce_rule",
    "match_rule",
    "match_sparse_union",
    "resolve_arch_tuning",
    "select_split_k",
    "supports_target",
    "validate_tuning",
]
