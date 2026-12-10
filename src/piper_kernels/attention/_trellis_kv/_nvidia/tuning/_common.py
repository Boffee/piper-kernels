"""NVIDIA SM8x/SM12x Trellis KV concrete kernel configs, stage tables, and wave math.

All tuned configs and rule tables live in the per-GPU modules (``sm80.py``..``sm121.py``).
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
from ...contracts import TRELLIS_KV_STATE_BITS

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
class DecodeM0Config:
    """NVIDIA MODE 0 (low-M Split-N / Split-D) frozen-KV decode kernel config."""

    bm: int
    warps: int
    tile: int
    ctas: int
    maxnreg: int
    max_splits: int = 512
    pdl: bool = False


@dataclass(frozen=True, slots=True)
class PrefillM1Config:
    """NVIDIA SM8x synchronous MODE 1 (cooperative prefill/MTP) kernel config."""

    bm: int
    warps: int
    tile: int
    ctas: int
    maxnreg: int | None = None
    max_splits: int = 256


@dataclass(frozen=True, slots=True)
class PrefillM1WSConfig:
    """NVIDIA SM12x warp-specialized ping-pong MODE 1 prefill/MTP kernel config."""

    bm: int
    warps: int
    tile: int
    ctas: int
    maxnreg: int | None = None
    max_splits: int = 256


type FrozenConfig = DecodeM0Config | PrefillM1Config | PrefillM1WSConfig


@dataclass(frozen=True, slots=True)
class ReduceConfig:
    """NVIDIA Split-KV unrotate reduction kernel ``(BLOCK_S, num_warps)`` config."""

    block_s: int
    warps: int


@dataclass(frozen=True, slots=True)
class EncoderConfig:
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
            raise ValueError(f"EncoderConfig.pairs must be 1 or 4, got {self.pairs}")
        if self.smem_bp and (self.grps != 1 or self.pairs != 1):
            raise ValueError("EncoderConfig with smem_bp=True requires grps=1 and pairs=1")


@dataclass(frozen=True, slots=True)
class EncoderRule:
    """Flat first-match-wins Viterbi encoder rule over ``(bpw, d, total_pairs / num_sms)``."""

    bpw: int
    cfg: EncoderConfig
    d: int | None = None
    max_pps: int | None = None


# ---------------------------------------------------------------------------
# Per-stage tuning tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EncoderTuning:
    """Encoder RHT warps, L2 scratch budget, and first-match rule table."""

    rht_num_warps: int
    l2_budget_mb: int
    rules: tuple[EncoderRule, ...]


@dataclass(frozen=True, slots=True)
class FrozenTuning:
    """Frozen attention workspace cap and per-head_dim kernel rule table."""

    split_k_workspace_bytes: int
    rules: tuple[Rule[FrozenConfig], ...]


@dataclass(frozen=True, slots=True)
class TailTuning:
    """Live-tail fused-cap thresholds, SM residency, and separate-tail rule table."""

    fused_max_seq_q: int
    fused_max_cap: int
    ctas_per_sm: int
    rules: tuple[Rule[TailConfig], ...]
    max_splits: int = 16


@dataclass(frozen=True, slots=True)
class ReduceTuning:
    """Split-KV reduction two-stage cutoffs and unrotate rule table."""

    stage1_min_split_k: int
    stage1_chunk_s: int
    rules: tuple[ReduceRule[ReduceConfig], ...]
    stage1_warps: int = 4
    stage1_max_rows_div: int = 2


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete, self-contained tuning profile for one NVIDIA architecture."""

    pdl_epilogue: bool
    encoder: EncoderTuning
    sparse_union: SparseUnionTuning
    frozen: FrozenTuning
    tail: TailTuning
    reduce: ReduceTuning
    pdl_max_prep_grid_x: int = 256
    pdl_max_epilogue_tokens: int = 8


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
    tuning: ReduceTuning,
    *,
    has_frozen: bool,
    reduce_split_k: int,
) -> ReduceConfig:
    """Return the first Split-KV reduction rule matching ``reduce_split_k``."""
    return match_split_k_rule(tuning.rules, has_frozen=has_frozen, split_k=reduce_split_k)


def _validate_encoder_config(cfg: EncoderConfig, bpw: int) -> EncoderConfig:
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    if cfg.thr * cfg.st != cap:
        raise AssertionError(
            f"Encoder geometry mismatch for bpw={bpw}: {cfg.thr} * {cfg.st} != {cap}"
        )
    return cfg


def match_throughput_encoder(tuning: EncoderTuning, *, bpw: int) -> EncoderConfig:
    """Return the catch-all large-batch throughput encoder config for ``bpw``."""
    for rule in tuning.rules:
        if rule.bpw == bpw and rule.d is None and rule.max_pps is None:
            return _validate_encoder_config(rule.cfg, bpw)
    raise ValueError(f"No throughput encoder rule matched bpw={bpw}")


def match_encoder_rule(
    tuning: EncoderTuning,
    *,
    bpw: int,
    head_dim: int,
    total_pairs: int,
    num_sms: int,
) -> EncoderConfig:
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
    frozen: FrozenConfig,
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
    # Floor division aligns total CTAs to one full resident wave (avoiding tail-wave cliffs).
    desired = min(max(1, max_splits), max(1, target_ctas // base_ctas))
    # Trim empty trailing splits that result from ceil(total_tiles / desired).
    tiles_per_split = (total_tiles + desired - 1) // desired
    return max(1, (total_tiles + tiles_per_split - 1) // tiles_per_split)


__all__ = [
    "NVIDIA_SPARSE_UNION_HASH_CAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_CAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_DUPS",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_WARPS",
    "DecodeM0Config",
    "EncoderConfig",
    "EncoderRule",
    "EncoderTuning",
    "FrozenConfig",
    "FrozenTuning",
    "NvidiaArchTuning",
    "PrefillM1Config",
    "PrefillM1WSConfig",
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
    "match_encoder_rule",
    "match_reduce_rule",
    "match_rule",
    "match_sparse_union",
    "match_throughput_encoder",
    "select_split_k",
    "smem_bytes_for_1pair_bp",
]
