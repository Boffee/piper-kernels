"""AMD gfx1200/gfx1201 Trellis KV V2 closed-vocabulary tuning schema and hardware helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    AcceleratorTarget,
    resolve_last_level_cache_bytes,
)
from piper_kernels._tuning import (
    BlockConfig,
    BlockSpec,
    DispatchThreshold,
    ThresholdSpec,
    TileConfig,
    TileSpec,
    TuningSchema,
    WaveSchedule,
    WaveScheduleSpec,
)

# Maximum union capacities dispatched to 4096-slot (32 KB) and 8192-slot (64 KB) LDS hash tables.
AMD_SPARSE_UNION_HASH_CAP_32K = 4096
AMD_SPARSE_UNION_HASH_MAX_UCAP_32K = 2560
AMD_SPARSE_UNION_HASH_CAP_64K = 8192
AMD_SPARSE_UNION_HASH_MAX_UCAP_64K = 5120
AMD_SPARSE_UNION_HASH_MAX_DUPS = 32
AMD_SPARSE_UNION_HASH_WARPS = 16
AMD_LAST_CTA_MIN_WARPS = 4
AMD_DECODE_MAX_SPLITS = 512
AMD_PREFILL_MAX_SPLITS = 64

_MIN_ENCODER_L2_BUDGET_BYTES = 16 * 1024 * 1024
_MAX_ENCODER_L2_BUDGET_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete, self-contained V2 tuning profile for one AMD RDNA4 architecture."""

    encoder: BlockConfig
    sparse_union: BlockConfig
    frozen_d128: WaveSchedule[TileConfig]
    frozen_d256: WaveSchedule[TileConfig]
    tail_d128: WaveSchedule[TileConfig]
    tail_d256: WaveSchedule[TileConfig]
    reduce: BlockConfig
    fused_tail_max_cap: DispatchThreshold
    last_cta_quant_max_tokens: DispatchThreshold


def _check_frozen_tile(head_dim: int, cfg: TileConfig, _arch: str | None) -> None:
    if cfg.variant == "decode_m0":
        if cfg.block_m != 16 or cfg.block_k != 32 or cfg.num_warps != head_dim // 128:
            raise ValueError(f"Invalid AMD decode_m0 tile for d={head_dim}: {cfg}")
        return
    if cfg.block_m not in (64, 128, 256) or cfg.block_k != 64 or cfg.num_warps != cfg.block_m // 16:
        raise ValueError(f"Invalid AMD prefill_m1 tile for d={head_dim}: {cfg}")


def _check_reduce_cfg(cfg: BlockConfig, _arch: str | None) -> None:
    if cfg.block_size != 4 * cfg.num_warps:
        raise ValueError(f"AMD reduce requires block_size == 4 * num_warps, got {cfg}")


def _frozen_spec(head_dim: int) -> WaveScheduleSpec:
    return WaveScheduleSpec(
        tile=TileSpec(
            block_m_values=(16, 64, 128, 256),
            block_n_values=(head_dim,),
            block_k_values=(32, 64),
            num_warps_values=(1, 4, 8, 16) if head_dim == 128 else (2, 4, 8, 16),
            num_stages_values=(1,),
            variant_values=("decode_m0", "prefill_m1"),
            extra_check=lambda cfg, arch, d=head_dim: _check_frozen_tile(d, cfg, arch),
        )
    )


def _tail_spec(head_dim: int) -> WaveScheduleSpec:
    # RDNA4 VGPR budget caps the live-tail FP32 accumulator at 16 KB (block_m * head_dim <= 4096):
    # bm=64 (d=128) and bm=32 (d=256) hit a 32 KB accumulator occupancy cliff and/or spill.
    return WaveScheduleSpec(
        tile=TileSpec(
            block_m_values=(16, 32) if head_dim == 128 else (16,),
            block_n_values=(head_dim,),
            block_k_values=(16, 32, 64) if head_dim == 128 else (16,),
            num_warps_values=(2, 4, 8),
            num_stages_values=(1,),
        )
    )


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
    stages={
        "encoder": BlockSpec(
            block_size_values=(512, 768, 1024),
            num_warps_values=(2, 4, 8),
        ),
        "sparse_union": BlockSpec(
            block_size_values=(4096, 8192),
            num_warps_values=(4, 8),
        ),
        "frozen_d128": _frozen_spec(128),
        "frozen_d256": _frozen_spec(256),
        "tail_d128": _tail_spec(128),
        "tail_d256": _tail_spec(256),
        "reduce": BlockSpec(
            block_size_values=(16, 32, 64),
            num_warps_values=(4, 8, 16),
            extra_check=_check_reduce_cfg,
        ),
        "fused_tail_max_cap": ThresholdSpec(
            min_limit=0,
            max_limit=256,
            candidate_limits=(16, 32, 64, 128, 192, 256),
        ),
        "last_cta_quant_max_tokens": ThresholdSpec(
            min_limit=0,
            max_limit=64,
            candidate_limits=(4, 8, 16, 32, 64),
        ),
    },
)

TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"last_cta_quant_max_tokens"})
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the self-contained V2 tuning table for a supported AMD target, or ``None``."""
    return target.resolve_tuning(ARCH_TUNINGS)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD Trellis KV table."""
    SCHEMA.validate(tuning, arch=arch)


def target_lds_bytes(target: AcceleratorTarget) -> int:
    """Return usable per-WGP LDS capacity in bytes for ``target``."""
    return target.max_shared_mem_bytes or 65_536


def target_encoder_l2_budget_bytes(target: AcceleratorTarget, llc_bytes: int = 0) -> int:
    """Derive AMD Viterbi backpointer scratch budget from Infinity Cache capacity."""
    eff_llc = resolve_last_level_cache_bytes(target, llc_bytes)
    return min(_MAX_ENCODER_L2_BUDGET_BYTES, max(_MIN_ENCODER_L2_BUDGET_BYTES, eff_llc // 2))


__all__ = [
    "AMD_DECODE_MAX_SPLITS",
    "AMD_LAST_CTA_MIN_WARPS",
    "AMD_PREFILL_MAX_SPLITS",
    "AMD_SPARSE_UNION_HASH_CAP_32K",
    "AMD_SPARSE_UNION_HASH_CAP_64K",
    "AMD_SPARSE_UNION_HASH_MAX_DUPS",
    "AMD_SPARSE_UNION_HASH_MAX_UCAP_32K",
    "AMD_SPARSE_UNION_HASH_MAX_UCAP_64K",
    "AMD_SPARSE_UNION_HASH_WARPS",
    "ARCH_TUNINGS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "resolve_arch_tuning",
    "target_encoder_l2_budget_bytes",
    "target_lds_bytes",
    "validate_tuning",
]
