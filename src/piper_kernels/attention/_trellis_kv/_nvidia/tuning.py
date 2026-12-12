"""NVIDIA SM8x/SM12x Trellis KV tuning schema, wave math, invariants, and JSON table loader.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from piper_kernels._triton.targets import AcceleratorTarget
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
from ..contracts import TRELLIS_KV_STATE_BITS

# NVIDIA SMEM lock-free hash-table sparse union hardware table constants (~62.5% max load):
# - 32 KB SMEM (4096 slots): u_cap <= 2560
# - 64 KB SMEM (8192 slots): 2560 < u_cap <= 5120
NVIDIA_SPARSE_UNION_HASH_CAP_32K = 4096
NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K = 2560
NVIDIA_SPARSE_UNION_HASH_CAP_64K = 8192
NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K = 5120
# 31 guarantees (blk << 5) | dup_idx can never collide with EMPTY=0xffffffff even at blk=2^27-1.
NVIDIA_SPARSE_UNION_HASH_MAX_DUPS = 31
NVIDIA_SPARSE_UNION_HASH_WARPS = 16


# ---------------------------------------------------------------------------
# NVIDIA-specific concrete kernel config dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NvidiaDecodeM0Config:
    """NVIDIA MODE 0 (low-M Split-N / Split-D) frozen-KV decode kernel config."""

    bm: int
    warps: int
    tile: int
    ctas: int
    maxnreg: int
    max_splits: int = 512
    pdl: bool = False


@dataclass(frozen=True, slots=True)
class NvidiaPrefillM1Config:
    """NVIDIA SM8x synchronous MODE 1 (cooperative prefill/MTP) kernel config."""

    bm: int
    warps: int
    tile: int
    ctas: int
    maxnreg: int | None = None
    max_splits: int = 256


@dataclass(frozen=True, slots=True)
class NvidiaPrefillM1WSConfig:
    """NVIDIA SM12x warp-specialized ping-pong MODE 1 prefill/MTP kernel config."""

    bm: int
    warps: int
    tile: int
    ctas: int
    maxnreg: int | None = None
    max_splits: int = 256


type NvidiaFrozenConfig = NvidiaDecodeM0Config | NvidiaPrefillM1Config | NvidiaPrefillM1WSConfig


@dataclass(frozen=True, slots=True)
class NvidiaReduceConfig:
    """NVIDIA Split-KV unrotate reduction kernel ``(BLOCK_S, num_warps)`` config."""

    block_s: int
    warps: int


@dataclass(frozen=True, slots=True)
class NvidiaEncoderConfig:
    """NVIDIA fused circular Viterbi + paged traceback encoder kernel config."""

    thr: int
    st: int
    ctas: int
    grps: int = 1
    pairs: int = 1
    smem_bp: bool = False
    dbuf: bool = False

    def __post_init__(self) -> None:
        if self.pairs not in (1, 4):
            raise ValueError(f"NvidiaEncoderConfig.pairs must be 1 or 4, got {self.pairs}")
        if self.smem_bp and (self.grps != 1 or self.pairs != 1):
            raise ValueError("NvidiaEncoderConfig with smem_bp=True requires grps=1 and pairs=1")


@dataclass(frozen=True, slots=True)
class NvidiaEncoderRule:
    """Flat first-match-wins Viterbi encoder rule over ``(bpw, d, total_pairs / num_sms)``."""

    bpw: int
    cfg: NvidiaEncoderConfig
    d: int | None = None
    max_pps: int | None = None


# ---------------------------------------------------------------------------
# Per-stage tuning tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NvidiaEncoderTuning:
    """Encoder RHT warps, L2 scratch budget, and first-match rule table."""

    rht_num_warps: int
    l2_budget_mb: int
    rules: tuple[NvidiaEncoderRule, ...]


@dataclass(frozen=True, slots=True)
class NvidiaFrozenTuning:
    """Frozen attention workspace cap and per-head_dim kernel rule table."""

    split_k_workspace_bytes: int
    rules: tuple[Rule[NvidiaFrozenConfig], ...]


@dataclass(frozen=True, slots=True)
class NvidiaTailTuning:
    """Live-tail fused-cap thresholds, SM residency, and separate-tail rule table."""

    fused_max_seq_q: int
    fused_max_cap: int
    ctas_per_sm: int
    rules: tuple[Rule[TailConfig], ...]
    max_splits: int = 16


@dataclass(frozen=True, slots=True)
class NvidiaReduceTuning:
    """Split-KV reduction two-stage cutoffs and unrotate rule table."""

    stage1_min_split_k: int
    stage1_chunk_s: int
    rules: tuple[ReduceRule[NvidiaReduceConfig], ...]
    stage1_warps: int = 4
    stage1_max_rows_div: int = 2


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete, self-contained tuning profile for one NVIDIA architecture."""

    pdl_epilogue: bool
    encoder: NvidiaEncoderTuning
    sparse_union: SparseUnionTuning
    frozen: NvidiaFrozenTuning
    tail: NvidiaTailTuning
    reduce: NvidiaReduceTuning
    pdl_max_prep_grid_x: int = 256
    pdl_max_epilogue_tokens: int = 8


# ---------------------------------------------------------------------------
# Declarative JSON table loading and target routing
# ---------------------------------------------------------------------------

TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset(
    {"pdl_epilogue", "pdl_max_prep_grid_x", "pdl_max_epilogue_tokens"}
)
TAG_TYPES: Mapping[str, type] = MappingProxyType(
    {
        "decode_m0": NvidiaDecodeM0Config,
        "prefill_m1": NvidiaPrefillM1Config,
        "prefill_m1_ws": NvidiaPrefillM1WSConfig,
        "hash": SparseUnionHashConfig,
        "bitonic": SparseUnionBitonicConfig,
        "shared": SparseUnionSharedConfig,
    }
)
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(
    TUNING_DATA_PATH, NvidiaArchTuning, tag_types=TAG_TYPES
)


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` is a supported NVIDIA GPU in ``ARCH_TUNINGS``."""
    return target.is_supported_nvidia_cuda and target.architecture in ARCH_TUNINGS


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the self-contained tuning table for a supported NVIDIA target, or ``None``."""
    if not supports_target(target) or target.architecture is None:
        return None
    return ARCH_TUNINGS[target.architecture]


# ---------------------------------------------------------------------------
# NVIDIA encoder matcher, hardware SMEM formula, and wave-aligned Split-K
# ---------------------------------------------------------------------------


def smem_bytes_for_1pair_bp(bpw: int, head_dim: int, double_buf: bool) -> int:
    """Return physical SMEM bytes/CTA for the 1-pair in-SMEM-BP + preloaded-x_rot_t kernel."""
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    q_bytes = (1 << TRELLIS_KV_STATE_BITS) * 4
    ws_words = max((2 if double_buf else 1) * cap, head_dim)
    bp_step_bytes = (cap // 2) if bpw == 2 else (cap if bpw <= 4 else cap * 2)
    return q_bytes + ws_words * 4 + head_dim * bp_step_bytes


def match_reduce_rule(
    tuning: NvidiaReduceTuning,
    *,
    has_frozen: bool,
    reduce_split_k: int,
) -> NvidiaReduceConfig:
    """Return the first Split-KV reduction rule matching ``reduce_split_k``."""
    return match_split_k_rule(tuning.rules, has_frozen=has_frozen, split_k=reduce_split_k)


def _validate_encoder_config(cfg: NvidiaEncoderConfig, bpw: int) -> NvidiaEncoderConfig:
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    if cfg.thr * cfg.st != cap:
        raise ValueError(f"Encoder geometry mismatch for bpw={bpw}: {cfg.thr} * {cfg.st} != {cap}")
    return cfg


def match_throughput_encoder(tuning: NvidiaEncoderTuning, *, bpw: int) -> NvidiaEncoderConfig:
    """Return the catch-all large-batch throughput encoder config for ``bpw``."""
    for rule in tuning.rules:
        if rule.bpw == bpw and rule.d is None and rule.max_pps is None:
            return _validate_encoder_config(rule.cfg, bpw)
    raise ValueError(f"No throughput encoder rule matched bpw={bpw}")


def match_encoder_rule(
    tuning: NvidiaEncoderTuning,
    *,
    bpw: int,
    head_dim: int,
    total_pairs: int,
    num_sms: int,
) -> NvidiaEncoderConfig:
    """Return the first Viterbi encoder config matching ``(bpw, head_dim, pairs / num_sms)``."""
    if total_pairs <= 0 or num_sms <= 0:
        return match_throughput_encoder(tuning, bpw=bpw)
    for rule in tuning.rules:
        if rule.bpw != bpw:
            continue
        if rule.d is not None and rule.d != head_dim:
            continue
        if rule.max_pps is None or total_pairs <= rule.max_pps * num_sms:
            return _validate_encoder_config(rule.cfg, bpw)
    raise ValueError(f"No encoder rule matched bpw={bpw}, head_dim={head_dim}")


def select_split_k(
    frozen: NvidiaFrozenConfig,
    *,
    workspace_bytes: int,
    base_ctas: int,
    total_tiles: int,
    num_sms: int,
    bytes_per_split: int,
) -> int:
    """Compute wave-aligned Split-KV count bounded by SM residency and ``workspace_bytes``."""
    target_ctas = max(1, num_sms * frozen.ctas)
    mem_cap_splits = max(1, workspace_bytes // max(1, bytes_per_split))
    if base_ctas <= 0 or total_tiles <= 1 or base_ctas >= target_ctas:
        return 1
    max_splits = min(total_tiles, frozen.max_splits, mem_cap_splits)
    desired = min(max(1, max_splits), max(1, target_ctas // base_ctas))
    tiles_per_split = (total_tiles + desired - 1) // desired
    return max(1, (total_tiles + tiles_per_split - 1) // tiles_per_split)


# ---------------------------------------------------------------------------
# Physical, ABI, and completeness invariant validation
# ---------------------------------------------------------------------------


def _validate_nvidia_encoder(enc: NvidiaEncoderTuning, *, arch: str | None) -> None:
    smem_cap = (
        AcceleratorTarget("cuda", arch).max_shared_mem_bytes if arch is not None else None
    ) or 98_304
    if not is_power_of_2(enc.rht_num_warps) or enc.l2_budget_mb < 1:
        raise ValueError(f"Invalid NVIDIA NvidiaEncoderTuning: {enc}")
    for bpw in (2, 3, 4, 5, 6):
        tp = match_throughput_encoder(enc, bpw=bpw)
        if tp.pairs != 4 or tp.smem_bp:
            raise ValueError(
                f"Throughput encoder rule for bpw={bpw} must use pairs=4, smem_bp=False"
            )
    for rule in enc.rules:
        if rule.bpw not in (2, 3, 4, 5, 6):
            raise ValueError(f"Unsupported encoder bpw={rule.bpw}")
        if rule.d is not None and rule.d not in (128, 256):
            raise ValueError(f"Unsupported encoder head_dim={rule.d}")
        cfg = _validate_encoder_config(rule.cfg, rule.bpw)
        threads = cfg.grps * cfg.thr
        valid_st = (
            ((4,) if rule.bpw <= 4 else (1, 2))
            if cfg.pairs == 4
            else ((1, 2, 4) if rule.bpw <= 4 else (1, 2))
        )
        if (
            cfg.thr % 32 != 0
            or threads % 32 != 0
            or not 32 <= threads <= 128
            or cfg.grps < 1
            or (cfg.grps > 1 and cfg.thr != 32)
            or cfg.st not in valid_st
            or cfg.ctas < 1
        ):
            raise ValueError(f"Invalid NVIDIA NvidiaEncoderConfig for bpw={rule.bpw}: {cfg}")
        if cfg.smem_bp and arch is not None:
            dims = (rule.d,) if rule.d is not None else (128, 256)
            for d in dims:
                smem_bytes = smem_bytes_for_1pair_bp(rule.bpw, d, cfg.dbuf)
                if smem_bytes * cfg.ctas > smem_cap:
                    raise ValueError(
                        f"SMEM overflow for {arch} bpw={rule.bpw} d={d}: "
                        f"{smem_bytes} * {cfg.ctas} > {smem_cap}"
                    )


def _validate_nvidia_frozen_cfg(
    d: int, cfg: NvidiaFrozenConfig, *, target: AcceleratorTarget | None, arch: str | None
) -> None:
    if cfg.ctas < 1 or cfg.max_splits < 1 or cfg.tile < 32 or cfg.tile % 32 != 0:
        raise ValueError(f"Invalid NVIDIA frozen config for d={d}: {cfg}")
    if cfg.maxnreg is not None and not 64 <= cfg.maxnreg <= 255:
        raise ValueError(f"Invalid maxnreg in NVIDIA frozen config {cfg}")
    if isinstance(cfg, NvidiaDecodeM0Config):
        expected_tile = 32 if d == 256 else cfg.warps * 32
        valid_warps = (2,) if d == 256 else (2, 4)
        if cfg.bm != 16 or cfg.warps not in valid_warps or cfg.tile != expected_tile:
            raise ValueError(f"Invalid NVIDIA NvidiaDecodeM0Config for d={d}: {cfg}")
        if target is not None and not target.supports_pdl and cfg.pdl:
            raise ValueError(f"NvidiaDecodeM0Config.pdl requires PDL support, invalid for {arch}")
    elif isinstance(cfg, NvidiaPrefillM1WSConfig):
        if target is not None and not target.supports_warp_specialization:
            raise ValueError(
                f"NvidiaPrefillM1WSConfig requires warp specialization, invalid for {arch}"
            )
        expected_warps = 4 if (d == 128 and cfg.bm == 64) else 8
        if cfg.bm not in (64, 128) or cfg.warps != expected_warps or cfg.tile != 64:
            raise ValueError(f"Invalid NVIDIA NvidiaPrefillM1WSConfig for d={d}: {cfg}")
    else:
        expected_warps = 4 if (d == 128 and cfg.bm == 64) else 8
        if cfg.bm not in (64, 128) or cfg.warps != expected_warps or cfg.tile != 64:
            raise ValueError(f"Invalid NVIDIA NvidiaPrefillM1Config for d={d}: {cfg}")


def _validate_nvidia_frozen(tuning: NvidiaFrozenTuning, *, arch: str | None) -> None:
    target = AcceleratorTarget("cuda", arch) if arch is not None else None
    if tuning.split_k_workspace_bytes < 1:
        raise ValueError("frozen.split_k_workspace_bytes must be >= 1")
    for d in (128, 256):
        d_rules = [r for r in tuning.rules if r.d == d]
        if not any(r.max_m is None for r in d_rules):
            raise ValueError(f"frozen.rules missing catch-all (max_m=None) rule for d={d}")
        for r in d_rules:
            _validate_nvidia_frozen_cfg(d, r.cfg, target=target, arch=arch)


def _validate_nvidia_tail_and_reduce(tail: NvidiaTailTuning, red: NvidiaReduceTuning) -> None:
    if tail.fused_max_seq_q < 0 or tail.fused_max_cap < 0:
        raise ValueError("tail fused caps must be >= 0")
    if tail.ctas_per_sm < 1 or tail.max_splits < 1:
        raise ValueError("tail.ctas_per_sm and tail.max_splits must be >= 1")
    validate_tail_rules(tail.rules, vendor="NVIDIA")
    if (
        red.stage1_min_split_k < 1
        or red.stage1_chunk_s < 1
        or red.stage1_warps < 1
        or red.stage1_max_rows_div < 1
    ):
        raise ValueError("Invalid NVIDIA NvidiaReduceTuning stage1 parameters")
    if not any(r.max_split_k is None for r in red.rules):
        raise ValueError("reduce.rules missing catch-all (max_split_k=None) rule")
    for r in red.rules:
        if not is_power_of_2(r.cfg.block_s) or not is_power_of_2(r.cfg.warps):
            raise ValueError(f"Invalid NVIDIA NvidiaReduceConfig: {r.cfg}")


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an NVIDIA Trellis KV table."""
    if (
        arch is not None
        and not AcceleratorTarget("cuda", arch).supports_pdl
        and tuning.pdl_epilogue
    ):
        raise ValueError(f"pdl_epilogue requires PDL support, invalid for arch={arch}")
    if tuning.pdl_max_prep_grid_x < 1 or tuning.pdl_max_epilogue_tokens < 1:
        raise ValueError("PDL grid/token caps must be >= 1")
    _validate_nvidia_encoder(tuning.encoder, arch=arch)
    _validate_nvidia_frozen(tuning.frozen, arch=arch)
    _validate_nvidia_tail_and_reduce(tuning.tail, tuning.reduce)
    validate_sparse_union_tuning(
        tuning.sparse_union,
        allowed_bms=(64, 128),
        max_hash_ucap=NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K,
        vendor="NVIDIA",
    )


__all__ = [
    "ARCH_TUNINGS",
    "NVIDIA_SPARSE_UNION_HASH_CAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_CAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_DUPS",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_WARPS",
    "TAG_TYPES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaDecodeM0Config",
    "NvidiaEncoderConfig",
    "NvidiaEncoderRule",
    "NvidiaEncoderTuning",
    "NvidiaFrozenConfig",
    "NvidiaFrozenTuning",
    "NvidiaPrefillM1Config",
    "NvidiaPrefillM1WSConfig",
    "NvidiaReduceConfig",
    "NvidiaReduceTuning",
    "NvidiaTailTuning",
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
    "match_encoder_rule",
    "match_reduce_rule",
    "match_rule",
    "match_sparse_union",
    "match_throughput_encoder",
    "resolve_arch_tuning",
    "select_split_k",
    "smem_bytes_for_1pair_bp",
    "supports_target",
    "validate_tuning",
]
