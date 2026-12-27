"""AMD RDNA4 V2 closed-vocabulary tuning schema and loader for MoE FFN operators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    BlockSpec,
    DispatchThreshold,
    ThresholdSpec,
    TileConfig,
    TileSpec,
    TraitTable,
    TraitTableSpec,
    TuningSchema,
    WarpTileConfig,
    WarpTileSpec,
    WaveSchedule,
    WaveScheduleSpec,
)

VENDOR_STAGES: frozenset[str] = frozenset({"trellis_up_lds"})

M1_UP_LDS_MIN_BPR = 3
M1_UP_LDS_MAX_BPR = 16
FUSED_DOWN_COOP_MAX_BPR = 3

_RDNA4_MAX_ACC_VGPRS_PER_LANE = 64
_TRELLIS_GEMV_BLOCK_SIZES: tuple[int, ...] = (16, 32, 64, 128, 256)
_VALID_WMMA_WARP_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {(4, 1), (4, 2), (8, 1), (8, 2), (8, 4), (16, 4), (16, 8)}
)


def _lds_cap_bytes(arch: str | None) -> int:
    return (
        AcceleratorTarget("hip", arch).max_shared_mem_bytes if arch is not None else None
    ) or 65_536


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 V2 tuning table for MoE FFN operators."""

    int8_gemv: WarpTileConfig
    int8_down_fused: WarpTileConfig
    int8_gemm: WaveSchedule[TileConfig]
    int8_gemv_max_avg_m: DispatchThreshold
    trellis_gemv: TraitTable[WarpTileConfig]
    trellis_gemv_batched: WarpTileConfig
    trellis_up_lds: WarpTileConfig
    trellis_gemm: WaveSchedule[WarpTileConfig]
    trellis_gemv_max_avg_m: DispatchThreshold
    trellis_gemm_max_avg_m: DispatchThreshold
    weighted_reduce: BlockConfig


def clamp_batched_lds_warps(blocks_per_row: int, num_warps: int) -> int:
    """Clamp batched LDS ``num_warps`` to the padded ``smem_bpr`` row dimension."""
    smem_bpr = 4 if blocks_per_row <= 4 else (8 if blocks_per_row <= 8 else 16)
    return min(num_warps, smem_bpr)


def _check_block_n_eq_warps_n(cfg: WarpTileConfig, arch: str | None) -> None:
    if cfg.block_n != cfg.warps_n:
        raise ValueError(f"{arch or 'amd'}: requires block_n == warps_n: {cfg}")


def _check_int8_down_fused(cfg: WarpTileConfig, arch: str | None) -> None:
    if cfg.block_n % cfg.warps_n != 0 or (cfg.block_n // cfg.warps_n) not in (1, 2):
        raise ValueError(
            f"{arch or 'amd'}: int8_down_fused requires rows_per_warp in (1, 2): {cfg}"
        )


def _check_amd_int8_gemm_tile(cfg: TileConfig, arch: str | None) -> None:
    label = arch or "amd"
    acc_vgprs = (cfg.block_m * cfg.block_n) // (32 * cfg.num_warps)
    if acc_vgprs > _RDNA4_MAX_ACC_VGPRS_PER_LANE:
        raise ValueError(
            f"{label}: INT8 MoE GEMM accumulator footprint {acc_vgprs} VGPRs/lane exceeds "
            f"RDNA4 limit {_RDNA4_MAX_ACC_VGPRS_PER_LANE}: {cfg}"
        )
    lds_cap = _lds_cap_bytes(arch)
    lds_bytes = cfg.num_stages * (cfg.block_m + cfg.block_n) * cfg.block_k
    if lds_bytes > lds_cap:
        raise ValueError(
            f"{label}: INT8 MoE GEMM LDS footprint {lds_bytes} B exceeds {lds_cap} B cap: {cfg}"
        )


def _check_amd_trellis_gemm_tile(cfg: WarpTileConfig, arch: str | None) -> None:
    label = arch or "amd"
    num_warps = cfg.num_warps
    lds_bytes = cfg.num_stages * (cfg.block_m + cfg.block_n) * cfg.block_k
    if (
        (num_warps, cfg.warps_m) not in _VALID_WMMA_WARP_SHAPES
        or cfg.block_m < 16 * cfg.warps_m
        or cfg.block_n < max(16 * cfg.warps_n, 4 * num_warps)
        or lds_bytes > _lds_cap_bytes(arch)
    ):
        raise ValueError(f"{label}: invalid AMD Trellis MoE GEMM tile: {cfg}")


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
    stages={
        "int8_gemv": WarpTileSpec(
            block_m_values=(4, 8),
            block_n_values=(2, 4, 8),
            block_k_values=(128,),
            warps_m_values=(1,),
            warps_n_values=(2, 4, 8),
            warps_k_values=(1,),
            extra_check=_check_block_n_eq_warps_n,
        ),
        "int8_down_fused": WarpTileSpec(
            block_m_values=(1,),
            block_n_values=(2, 4, 8, 16),
            block_k_values=(128,),
            warps_m_values=(1,),
            warps_n_values=(2, 4, 8),
            warps_k_values=(1,),
            extra_check=_check_int8_down_fused,
        ),
        "int8_gemm": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=(16, 32, 64, 128),
                block_n_values=(64, 128),
                block_k_values=(128, 256),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2),
                extra_check=_check_amd_int8_gemm_tile,
            ),
        ),
        "int8_gemv_max_avg_m": ThresholdSpec(
            min_limit=0,
            max_limit=16,
            candidate_limits=(1, 2, 4, 6, 8),
        ),
        "trellis_gemv": TraitTableSpec(
            traits=("block_size",),
            keys=tuple((bs,) for bs in _TRELLIS_GEMV_BLOCK_SIZES),
            leaf=WarpTileSpec(
                block_m_values=(1,),
                block_n_values=(1,),
                block_k_values=(64,),
                warps_m_values=(1,),
                warps_n_values=(1,),
                warps_k_values=(1,),
                num_stages_values=(1, 2, 4),
            ),
        ),
        "trellis_gemv_batched": WarpTileSpec(
            block_m_values=(8,),
            block_n_values=(4, 8),
            block_k_values=(256,),
            warps_m_values=(1,),
            warps_n_values=(4, 8),
            warps_k_values=(1,),
            extra_check=_check_block_n_eq_warps_n,
        ),
        "trellis_up_lds": WarpTileSpec(
            block_m_values=(1,),
            block_n_values=(4, 8, 16),
            block_k_values=(256,),
            warps_m_values=(1,),
            warps_n_values=(4,),
            warps_k_values=(1,),
        ),
        "trellis_gemm": WaveScheduleSpec(
            tile=WarpTileSpec(
                block_m_values=(16, 32, 64, 128, 256),
                block_n_values=(32, 64, 128),
                block_k_values=(128,),
                warps_m_values=(1, 2, 4, 8),
                warps_n_values=(2, 4, 8),
                warps_k_values=(1,),
                num_stages_values=(1, 2),
                extra_check=_check_amd_trellis_gemm_tile,
            ),
        ),
        "trellis_gemv_max_avg_m": ThresholdSpec(
            min_limit=0,
            max_limit=16,
            candidate_limits=(2, 4, 8, 12),
        ),
        "trellis_gemm_max_avg_m": ThresholdSpec(
            min_limit=0,
            max_limit=1024,
            candidate_limits=(256, 384, 512, 768),
        ),
        "weighted_reduce": BlockSpec(
            block_size_values=(128,),
            num_warps_values=(2, 4),
        ),
    },
)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and cross-stage invariants for an AMD MoE tuning table."""
    SCHEMA.validate(tuning, arch=arch)
    label = arch or "amd"
    if (
        tuning.trellis_gemm_max_avg_m.limit != 0
        and tuning.trellis_gemm_max_avg_m.limit <= tuning.trellis_gemv_max_avg_m.limit
    ):
        raise ValueError(
            f"{label}: trellis_gemm_max_avg_m ({tuning.trellis_gemm_max_avg_m.limit}) must "
            f"exceed trellis_gemv_max_avg_m ({tuning.trellis_gemv_max_avg_m.limit})"
        )


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = SCHEMA.load(TUNING_DATA_PATH)
for _arch_name, _arch_tuning in ARCH_TUNINGS.items():
    validate_tuning(_arch_tuning, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "FUSED_DOWN_COOP_MAX_BPR",
    "M1_UP_LDS_MAX_BPR",
    "M1_UP_LDS_MIN_BPR",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "clamp_batched_lds_warps",
    "resolve_arch_tuning",
    "validate_tuning",
]
