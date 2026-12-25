"""NVIDIA SM8x/SM12x V2 closed-vocabulary tuning schema and loader for Hyper-Connections."""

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
    WaveSchedule,
    WaveScheduleSpec,
)

from ..contracts import MHC_PROJ_KEYS


def _check_int8_m1_down_warps(cfg: TileConfig, arch: str | None) -> None:
    if cfg.num_warps != cfg.block_k // 256:
        raise ValueError(
            f"{arch or 'nvidia'}: int8_m1_down num_warps ({cfg.num_warps}) must equal "
            f"block_k // 256 ({cfg.block_k // 256}) for warp32 ConvRot rotation"
        )


def _check_tc_up_tile(cfg: TileConfig, arch: str | None) -> None:
    if cfg.block_m * cfg.block_n > 1024:
        raise ValueError(
            f"{arch or 'nvidia'}: tc_up block_m * block_n ({cfg.block_m * cfg.block_n}) "
            "must be <= 1024 to fit the SM8x/SM12x fused gate+stream register budget"
        )


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA V2 closed-vocabulary tuning table for Hyper-Connections."""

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


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "m1_down": TileSpec(
            block_m_values=(1,),
            block_n_values=(1, 2, 4),
            block_k_values=(256, 512),
            num_warps_values=(1, 2, 4),
            num_stages_values=(1, 2),
        ),
        "m1_up": BlockSpec(
            block_size_values=(2, 4, 8),
            num_warps_values=(2, 4),
            num_stages_values=(1, 2),
        ),
        # Minimum 4 warps fills all 4 SM8x/SM12x warp schedulers (SMSPs) on Tensor Core MMA;
        # block_k=128 (256 B = 2 cache lines) minimizes K-loop overhead across Split-K depths
        # (clamped to 64 automatically by _planning.py when flat_dim < 512).
        "tc_down": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=(16, 32),
                block_n_values=(16, 32),
                block_k_values=(128,),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2),
            )
        ),
        "tc_up": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=(16, 32),
                block_n_values=(32, 64),
                block_k_values=(128,),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2),
                extra_check=_check_tc_up_tile,
            )
        ),
        "tc_max_rows": ThresholdSpec(
            min_limit=0,
            max_limit=512,
            candidate_limits=(16, 32, 64, 128, 256, 512),
        ),
        "int8_m1_down": TileSpec(
            block_m_values=(1,),
            block_n_values=(2, 4, 8),
            block_k_values=(256, 512, 1024),
            num_warps_values=(1, 2, 4),
            num_stages_values=(1, 2),
            extra_check=_check_int8_m1_down_warps,
        ),
        # block_size encodes target packed gh = block_g * up_block_h (<= 16 for 0B spills).
        "int8_m1_up": BlockSpec(
            block_size_values=(8, 16),
            num_warps_values=(2, 4),
            num_stages_values=(1, 2),
        ),
        "int8_tc_down": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=(16, 32),
                block_n_values=(16, 32),
                block_k_values=(128, 256),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2),
            )
        ),
        "int8_tc_up": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=(16, 32),
                block_n_values=(32, 64),
                block_k_values=(128, 256),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2),
            )
        ),
        "int8_tc_max_rows": ThresholdSpec(
            min_limit=0,
            max_limit=512,
            candidate_limits=(32, 64, 128, 256, 512),
        ),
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


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an NVIDIA Hyper-Connections tuning table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


def target_supports_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` enables hardware PDL overlap across HC kernel stages."""
    return target.supports_pdl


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
