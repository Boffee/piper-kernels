"""NVIDIA SM8x and SM12x ConvRot INT8 Conv3D V2 closed-vocabulary tuning schema and loader."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    BlockSpec,
    TileConfig,
    TileSpec,
    TuningSchema,
    WaveSchedule,
    WaveScheduleSpec,
)

PREP_BLOCK_SIZE_VALUES = (8, 16, 32, 64)
PREP_NUM_WARPS_VALUES = (4, 8)
CONV_BLOCK_M_VALUES = (16, 32, 64, 128)
CONV_BLOCK_N_VALUES = (16, 32, 64, 128)
CONV_BLOCK_K_VALUES = (64, 128)
CONV_NUM_WARPS_VALUES = (4, 8)
CONV_NUM_STAGES_VALUES = (2, 3, 4)


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ConvRot INT8 Conv3D."""

    preparation: BlockConfig
    convolution: WaveSchedule[TileConfig]


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "preparation": BlockSpec(
            block_size_values=PREP_BLOCK_SIZE_VALUES,
            num_warps_values=PREP_NUM_WARPS_VALUES,
        ),
        "convolution": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=CONV_BLOCK_M_VALUES,
                block_n_values=CONV_BLOCK_N_VALUES,
                block_k_values=CONV_BLOCK_K_VALUES,
                num_warps_values=CONV_NUM_WARPS_VALUES,
                num_stages_values=CONV_NUM_STAGES_VALUES,
            ),
        ),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and wave-schedule invariants for an NVIDIA Conv3D table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "CONV_BLOCK_K_VALUES",
    "CONV_BLOCK_M_VALUES",
    "CONV_BLOCK_N_VALUES",
    "CONV_NUM_STAGES_VALUES",
    "CONV_NUM_WARPS_VALUES",
    "PREP_BLOCK_SIZE_VALUES",
    "PREP_NUM_WARPS_VALUES",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "resolve_arch_tuning",
    "validate_tuning",
]
