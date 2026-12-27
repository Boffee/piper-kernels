"""NVIDIA SM80+ V2 closed-vocabulary tuning schema and loader for MoE FFN operators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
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

VENDOR_STAGES: frozenset[str] = frozenset({"trellis_up_swiglu", "trellis_down_fused"})

_TRELLIS_BLOCK_SIZES: tuple[int, ...] = (64, 128, 256)
_TRELLIS_BLOCK_KEYS: tuple[tuple[int], ...] = tuple((bs,) for bs in _TRELLIS_BLOCK_SIZES)
_TRELLIS_DOWN_FUSED_KEYS: tuple[tuple[int], ...] = ((128,), (256,))
_TRELLIS_BATCHED_EPILOGUES: tuple[str, ...] = ("scaled", "raw_int32")
_TRELLIS_BATCHED_KEYS: tuple[tuple[int, str], ...] = tuple(
    (bs, ep) for bs in _TRELLIS_BLOCK_SIZES for ep in _TRELLIS_BATCHED_EPILOGUES
)
_VALID_GEMM_WARP_GRID: frozenset[tuple[int, int]] = frozenset(
    {(1, 4), (2, 2), (2, 4), (4, 2), (4, 4)}
)
_MMA_ATOM_M = 16
_MMA_ATOM_N = 8


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA V2 tuning table for MoE FFN operators."""

    int8_gemv: WarpTileConfig
    int8_down_fused: WarpTileConfig
    int8_gemm: WaveSchedule[TileConfig]
    int8_gemv_max_avg_m: DispatchThreshold
    trellis_gemv: TraitTable[WarpTileConfig]
    trellis_gemv_batched: TraitTable[WarpTileConfig]
    trellis_up_swiglu: BlockConfig
    trellis_down_fused: TraitTable[BlockConfig]
    trellis_gemm: WaveSchedule[WarpTileConfig]
    trellis_gemv_max_avg_m: DispatchThreshold
    trellis_gemm_max_avg_m: DispatchThreshold
    weighted_reduce: BlockConfig


def _check_int8_gemv(cfg: WarpTileConfig, arch: str | None) -> None:
    if cfg.block_n != cfg.warps_n:
        raise ValueError(f"{arch or 'nvidia'}: int8_gemv requires block_n == warps_n: {cfg}")


def _check_int8_down_fused(cfg: WarpTileConfig, arch: str | None) -> None:
    if cfg.block_n % cfg.warps_n != 0 or (cfg.block_n // cfg.warps_n) not in (1, 2):
        raise ValueError(
            f"{arch or 'nvidia'}: int8_down_fused requires rows_per_warp in (1, 2): {cfg}"
        )


def _check_nv_trellis_gemv(cfg: WarpTileConfig, arch: str | None) -> None:
    if cfg.block_n % cfg.warps_n != 0 or (cfg.block_n // cfg.warps_n) not in (1, 2, 4):
        raise ValueError(
            f"{arch or 'nvidia'}: trellis_gemv requires rows_per_warp in (1, 2, 4): {cfg}"
        )


def _check_nv_trellis_gemm_tile(cfg: WarpTileConfig, arch: str | None) -> None:
    label = arch or "nvidia"
    if (
        (cfg.warps_m, cfg.warps_n) not in _VALID_GEMM_WARP_GRID
        or cfg.block_m < _MMA_ATOM_M * cfg.warps_m
        or cfg.block_n < _MMA_ATOM_N * cfg.warps_n
        or cfg.block_n < 2 * cfg.num_warps
    ):
        raise ValueError(f"{label}: invalid Trellis MoE GEMM warp grid: {cfg}")


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "int8_gemv": WarpTileSpec(
            block_m_values=(4, 8),
            block_n_values=(2, 4, 8),
            block_k_values=(128,),
            warps_m_values=(1,),
            warps_n_values=(2, 4, 8),
            warps_k_values=(1,),
            extra_check=_check_int8_gemv,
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
                block_k_values=(64, 128),
                num_warps_values=(4, 8),
                num_stages_values=(2, 3),
            ),
        ),
        "int8_gemv_max_avg_m": ThresholdSpec(
            min_limit=0,
            max_limit=16,
            candidate_limits=(1, 2, 4, 6, 8),
        ),
        "trellis_gemv": TraitTableSpec(
            traits=("block_size",),
            keys=_TRELLIS_BLOCK_KEYS,
            leaf=WarpTileSpec(
                block_m_values=(1,),
                block_n_values=(1, 2, 4, 8, 16),
                block_k_values=(128,),
                warps_m_values=(1,),
                warps_n_values=(1, 2, 4),
                warps_k_values=(1,),
                maxnreg_values=(None, 64, 128),
                extra_check=_check_nv_trellis_gemv,
            ),
        ),
        "trellis_gemv_batched": TraitTableSpec(
            traits=("block_size", "epilogue"),
            keys=_TRELLIS_BATCHED_KEYS,
            leaf=WarpTileSpec(
                block_m_values=(4,),
                block_n_values=(1, 2, 4, 8, 16),
                block_k_values=(128,),
                warps_m_values=(1,),
                warps_n_values=(1, 2, 4),
                warps_k_values=(1,),
                maxnreg_values=(None, 64, 128),
                extra_check=_check_nv_trellis_gemv,
            ),
        ),
        "trellis_up_swiglu": BlockSpec(
            block_size_values=(4,),
            num_warps_values=(4,),
            maxnreg_values=(None, 64, 128),
        ),
        "trellis_down_fused": TraitTableSpec(
            traits=("block_size",),
            keys=_TRELLIS_DOWN_FUSED_KEYS,
            leaf=BlockSpec(
                block_size_values=(2,),
                num_warps_values=(4,),
                maxnreg_values=(None, 64, 128),
            ),
        ),
        "trellis_gemm": WaveScheduleSpec(
            tile=WarpTileSpec(
                block_m_values=(16, 32, 64, 128),
                block_n_values=(32, 64),
                block_k_values=(128,),
                warps_m_values=(1, 2, 4),
                warps_n_values=(2, 4),
                warps_k_values=(1,),
                maxnreg_values=(None, 64, 80, 96, 128),
                extra_check=_check_nv_trellis_gemm_tile,
            ),
        ),
        "trellis_gemv_max_avg_m": ThresholdSpec(
            min_limit=0,
            max_limit=8,
            candidate_limits=(1, 2, 3),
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


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and cross-stage invariants for an NVIDIA MoE tuning table."""
    SCHEMA.validate(tuning, arch=arch)
    label = arch or "nvidia"
    if (
        tuning.trellis_gemm_max_avg_m.limit != 0
        and tuning.trellis_gemm_max_avg_m.limit <= tuning.trellis_gemv_max_avg_m.limit
    ):
        raise ValueError(
            f"{label}: trellis_gemm_max_avg_m ({tuning.trellis_gemm_max_avg_m.limit}) must "
            f"exceed trellis_gemv_max_avg_m ({tuning.trellis_gemv_max_avg_m.limit})"
        )


def target_supports_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports hardware PDL overlap for MoE decode kernels."""
    return target.supports_pdl


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)
for _arch_name, _arch_tuning in ARCH_TUNINGS.items():
    validate_tuning(_arch_tuning, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "resolve_arch_tuning",
    "target_supports_pdl",
    "validate_tuning",
]
