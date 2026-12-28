"""NVIDIA CUDA Trellis KV V2 closed-vocabulary tuning schema and hardware helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import (
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
    resolve_last_level_cache_bytes,
    resolve_warp_size,
)
from piper_kernels._tuning import (
    BlockConfig,
    BlockSpec,
    DispatchThreshold,
    ThresholdSpec,
    TileConfig,
    TileSpec,
    TraitTable,
    TraitTableSpec,
    TraitValue,
    TuningSchema,
    WaveSchedule,
    WaveScheduleSpec,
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
NVIDIA_ENCODER_RHT_WARPS = 4
NVIDIA_DECODE_MAX_SPLITS = 512
NVIDIA_PREFILL_MAX_SPLITS = 256

_MIN_ENCODER_L2_BUDGET_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete, self-contained V2 tuning profile for one NVIDIA architecture."""

    encoder: TraitTable[BlockConfig]
    sparse_union: BlockConfig
    frozen_d128: WaveSchedule[TileConfig]
    frozen_d256: WaveSchedule[TileConfig]
    tail_d128: WaveSchedule[TileConfig]
    tail_d256: WaveSchedule[TileConfig]
    reduce: BlockConfig
    fused_tail_max_cap: DispatchThreshold


def _check_encoder_entry(key: tuple[TraitValue, ...], cfg: BlockConfig, arch: str | None) -> None:
    bpw = key[0]
    if not isinstance(bpw, int) or bpw not in (2, 3, 4, 5, 6):
        raise ValueError(f"Unsupported NVIDIA encoder bits_per_weight={bpw!r}")
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    thr = cfg.block_size
    threads = cfg.num_warps * resolve_warp_size(AcceleratorTarget("cuda", arch))
    if cap % thr != 0 or threads % thr != 0:
        raise ValueError(f"NVIDIA encoder geometry mismatch for bpw={bpw}: {cfg}")
    st = cap // thr
    grps = threads // thr
    valid_st = (4,) if bpw <= 4 else (1, 2)
    if not 32 <= threads <= 128 or grps < 1 or (grps > 1 and thr != 32) or st not in valid_st:
        raise ValueError(f"Invalid NVIDIA encoder BlockConfig for bpw={bpw}: {cfg}")


def _check_frozen_tile(head_dim: int, cfg: TileConfig, arch: str | None) -> None:
    if cfg.variant == "decode_m0":
        valid_warps = (2,) if head_dim == 256 else (2, 4)
        expected_bk = 32 if head_dim == 256 else cfg.num_warps * 32
        if (
            cfg.block_m != 16
            or cfg.num_warps not in valid_warps
            or cfg.block_k != expected_bk
            or cfg.maxnreg is None
        ):
            raise ValueError(f"Invalid NVIDIA decode_m0 tile for d={head_dim}: {cfg}")
        return
    if arch is not None:
        supports_tma = AcceleratorTarget("cuda", arch).supports_tma
        if cfg.variant == "prefill_m1_ws" and not supports_tma:
            raise ValueError(f"prefill_m1_ws requires TMA support, invalid for {arch}")
        if cfg.variant == "prefill_m1" and supports_tma:
            raise ValueError(f"TMA arch {arch} uses warp-specialized prefill_m1_ws, not prefill_m1")
    expected_warps = 4 if (head_dim == 128 and cfg.block_m == 64) else 8
    if cfg.block_m not in (64, 128) or cfg.block_k != 64 or cfg.num_warps != expected_warps:
        raise ValueError(f"Invalid NVIDIA {cfg.variant} tile for d={head_dim}: {cfg}")


def _check_tail_tile(head_dim: int, cfg: TileConfig, _arch: str | None) -> None:
    max_area = 4096 if head_dim == 128 else 1024
    if cfg.block_m * cfg.block_k > max_area:
        raise ValueError(f"NVIDIA tail tile exceeds SMEM area {max_area} for d={head_dim}: {cfg}")


def _check_reduce_cfg(cfg: BlockConfig, _arch: str | None) -> None:
    if cfg.num_warps > cfg.block_size // 4:
        raise ValueError(f"NVIDIA reduce requires num_warps <= block_size // 4, got {cfg}")


def _frozen_spec(head_dim: int) -> WaveScheduleSpec:
    return WaveScheduleSpec(
        tile=TileSpec(
            block_m_values=(16, 64, 128),
            block_n_values=(head_dim,),
            block_k_values=(64, 128) if head_dim == 128 else (32, 64),
            num_warps_values=(2, 4, 8) if head_dim == 128 else (2, 8),
            num_stages_values=(1,),
            maxnreg_values=(None, 128, 168, 255),
            variant_values=("decode_m0", "prefill_m1", "prefill_m1_ws"),
            extra_check=lambda cfg, arch, d=head_dim: _check_frozen_tile(d, cfg, arch),
        )
    )


def _tail_spec(head_dim: int) -> WaveScheduleSpec:
    return WaveScheduleSpec(
        tile=TileSpec(
            block_m_values=(16, 32, 64),
            block_n_values=(head_dim,),
            block_k_values=(32, 64) if head_dim == 128 else (16, 32),
            num_warps_values=(4, 8),
            num_stages_values=(2, 3),
            extra_check=lambda cfg, arch, d=head_dim: _check_tail_tile(d, cfg, arch),
        )
    )


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "encoder": TraitTableSpec(
            traits=("bits_per_weight",),
            keys=((2,), (3,), (4,), (5,), (6,)),
            leaf=BlockSpec(
                block_size_values=(32, 64, 128),
                num_warps_values=(1, 2, 4),
                num_stages_values=(1, 2),
            ),
            key_check=_check_encoder_entry,
        ),
        "sparse_union": BlockSpec(
            block_size_values=(4096, 8192),
            num_warps_values=(4, 8, 16),
        ),
        "frozen_d128": _frozen_spec(128),
        "frozen_d256": _frozen_spec(256),
        "tail_d128": _tail_spec(128),
        "tail_d256": _tail_spec(256),
        "reduce": BlockSpec(
            block_size_values=(16, 32),
            num_warps_values=(2, 4, 8),
            extra_check=_check_reduce_cfg,
        ),
        "fused_tail_max_cap": ThresholdSpec(
            min_limit=0,
            max_limit=256,
            candidate_limits=(4, 8, 16, 32, 64, 128),
        ),
    },
)

TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the self-contained V2 tuning table for a supported NVIDIA target, or ``None``."""
    return target.resolve_tuning(ARCH_TUNINGS)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an NVIDIA Trellis KV table."""
    SCHEMA.validate(tuning, arch=arch)


def target_encoder_l2_budget_bytes(target: AcceleratorTarget, llc_bytes: int = 0) -> int:
    """Derive persistent Viterbi backpointer scratch budget from hardware L2 size."""
    eff_llc = resolve_last_level_cache_bytes(target, llc_bytes)
    return max(_MIN_ENCODER_L2_BUDGET_BYTES, 4 * eff_llc)


def bp_step_u32_for_encoder(bpw: int, *, pairs: int) -> int:
    """Return per-step uint32 backpointer stride for one NVIDIA Viterbi token group."""
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    bp_mode = 0 if bpw == 2 else (1 if bpw <= 4 else 2)
    return (cap * pairs) >> (3 - bp_mode)


def encoder_maxnreg(*, pairs: int, states_per_th: int) -> int | None:
    """Return PTXAS register cap matching the Viterbi DP live set without spilling."""
    # Schedules with >=2 states/thread hold 8-32 live DP registers; capping at 96 (4-pair) or
    # 64 (1-pair) stops unconstrained ptxas from spilling while chasing SMEM-impossible residency.
    # Single-state schedules (states_per_th < 2) stay spill-free at higher occupancy without a cap.
    if states_per_th < 2:
        return None
    return 96 if pairs == 4 else 64


def smem_bytes_for_1pair_bp(bpw: int, head_dim: int, double_buf: bool) -> int:
    """Return physical SMEM bytes/CTA for the 1-pair in-SMEM-BP + preloaded-x_rot_t kernel."""
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    q_bytes = (1 << TRELLIS_KV_STATE_BITS) * 4
    ws_words = max((2 if double_buf else 1) * cap, head_dim)
    bp_step_bytes = bp_step_u32_for_encoder(bpw, pairs=1) * 4
    return q_bytes + ws_words * 4 + head_dim * bp_step_bytes


def smem_bytes_for_persistent_encoder(
    bpw: int,
    grps: int,
    double_buf: bool,
    *,
    pairs: int = 4,
) -> int:
    """Return physical SMEM bytes/CTA for non-SMEM-BP persistent Viterbi encoder kernels."""
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    q_bytes = (1 << TRELLIS_KV_STATE_BITS) * 4
    ws_bytes = grps * (2 if double_buf else 1) * cap * pairs * 4
    return q_bytes + ws_bytes


def smem_tier_encoder_geometry(
    bpw: int,
    head_dim: int,
    *,
    smem_cap: int,
) -> tuple[int, int, bool, int]:
    """Return ``(thr, st, dbuf, max_ctas_per_sm)`` for the Tier-1 in-SMEM-BP encoder."""
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    thr = min(128, max(32, cap // 2)) if bpw <= 4 else min(64, cap)
    st = cap // thr
    dbuf = bpw <= 5
    smem_bytes = smem_bytes_for_1pair_bp(bpw, head_dim, dbuf)
    if dbuf and smem_bytes > smem_cap:
        dbuf = False
        smem_bytes = smem_bytes_for_1pair_bp(bpw, head_dim, False)
    return thr, st, dbuf, max(1, smem_cap // smem_bytes)


__all__ = [
    "ARCH_TUNINGS",
    "NVIDIA_DECODE_MAX_SPLITS",
    "NVIDIA_ENCODER_RHT_WARPS",
    "NVIDIA_PREFILL_MAX_SPLITS",
    "NVIDIA_SPARSE_UNION_HASH_CAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_CAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_DUPS",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_WARPS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "bp_step_u32_for_encoder",
    "encoder_maxnreg",
    "resolve_arch_tuning",
    "smem_bytes_for_1pair_bp",
    "smem_bytes_for_persistent_encoder",
    "smem_tier_encoder_geometry",
    "target_encoder_l2_budget_bytes",
    "validate_tuning",
]
