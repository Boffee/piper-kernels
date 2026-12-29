"""AMD RDNA4 V2 closed-vocabulary tuning schema and loader for Hyper-Connections."""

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
    WaveSchedule,
    WaveScheduleSpec,
)

from ..contracts import MHC_PROJ_KEYS


def _check_int8_m1_down_warps(cfg: TileConfig, arch: str | None) -> None:
    if cfg.num_warps != cfg.block_k // 256:
        raise ValueError(
            f"{arch or 'amd'}: int8_m1_down num_warps ({cfg.num_warps}) must equal "
            f"block_k // 256 ({cfg.block_k // 256}) for wave32 ConvRot rotation"
        )


def _check_tc_tile_area(cfg: TileConfig, arch: str | None) -> None:
    if cfg.block_m * cfg.block_n > 4096:
        raise ValueError(
            f"{arch or 'amd'}: TC tile block_m * block_n ({cfg.block_m * cfg.block_n}) "
            "must be <= 4096 to fit RDNA4 LDS/VGPR budget"
        )


def _check_int8_tc_down_tile(cfg: TileConfig, arch: str | None) -> None:
    _check_tc_tile_area(cfg, arch)
    if cfg.block_n >= 64 and cfg.block_k > 128:
        raise ValueError(
            f"{arch or 'amd'}: int8_tc_down block_n={cfg.block_n} requires block_k <= 128 "
            f"to fit RDNA4 LDS/VGPR budget, got {cfg.block_k}"
        )


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 V2 closed-vocabulary tuning table for Hyper-Connections."""

    m1_down: TileConfig
    m1_up: BlockConfig
    tc_down: WaveSchedule[TileConfig]
    tc_up: WaveSchedule[TileConfig]
    tc_max_rows: DispatchThreshold
    int8_m1_down: TileConfig
    int8_m1_up: BlockConfig
    int8_tc_down: WaveSchedule[TileConfig]
    int8_tc_up: WaveSchedule[TileConfig]
    int8_tc_max_rows: DispatchThreshold
    mhc_proj: TraitTable[TileConfig]


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
    stages={
        "m1_down": TileSpec(
            block_m_values=(1,),
            block_n_values=(1, 2),
            block_k_values=(512, 1024),
            num_warps_values=(2, 4),
            num_stages_values=(1, 2),
        ),
        "m1_up": BlockSpec(
            block_size_values=(4, 8),
            num_warps_values=(2, 4),
            num_stages_values=(1, 2),
        ),
        "tc_down": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=(16, 32, 64),
                block_n_values=(16, 32),
                block_k_values=(64, 128),
                num_warps_values=(2, 4, 8),
                num_stages_values=(1, 2),
            )
        ),
        "tc_up": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=(16, 32, 64),
                block_n_values=(32, 64, 128),
                block_k_values=(64, 128),
                num_warps_values=(2, 4, 8),
                num_stages_values=(1, 2),
                extra_check=_check_tc_tile_area,
            )
        ),
        "tc_max_rows": ThresholdSpec(min_limit=0),
        "int8_m1_down": TileSpec(
            block_m_values=(1,),
            block_n_values=(2, 4),
            block_k_values=(1024, 2048),
            num_warps_values=(4, 8),
            num_stages_values=(1, 2),
            extra_check=_check_int8_m1_down_warps,
        ),
        # block_size encodes target packed gh for rank <= 256; up_num_warps is derived from
        # up_block_r // 256 for single-pass wave32 ConvRot rotation, so num_warps is fixed to 1.
        "int8_m1_up": BlockSpec(
            block_size_values=(16, 32, 64),
            num_warps_values=(1,),
            num_stages_values=(1, 2),
        ),
        "int8_tc_down": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=(16, 32, 64, 128),
                block_n_values=(16, 32, 64),
                block_k_values=(64, 128, 256),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2),
                extra_check=_check_int8_tc_down_tile,
            )
        ),
        "int8_tc_up": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=(16, 32, 64, 128),
                block_n_values=(32, 64, 128),
                block_k_values=(64, 128, 256),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2),
            )
        ),
        "int8_tc_max_rows": ThresholdSpec(min_limit=0),
        "mhc_proj": TraitTableSpec(
            traits=("dtype", "block_size"),
            keys=MHC_PROJ_KEYS,
            leaf=TileSpec(
                block_m_values=(16, 32, 64),
                block_n_values=(1,),
                block_k_values=(32, 64),
                num_warps_values=(2, 4, 8),
                num_stages_values=(1, 2),
            ),
        ),
    },
)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an AMD RDNA4 Hyper-Connections tuning table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "resolve_arch_tuning",
    "validate_tuning",
]
