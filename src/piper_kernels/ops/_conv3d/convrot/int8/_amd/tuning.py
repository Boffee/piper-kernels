"""AMD RDNA4 ConvRot INT8 Conv3D V2 closed-vocabulary tuning schema and loader."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    BlockSpec,
    TileConfig,
    TileSpec,
    TuningSchema,
    WaveSchedule,
    WaveScheduleSpec,
)

PREP_BLOCK_SIZE_VALUES = (4, 8, 16)
PREP_NUM_WARPS_VALUES = (2, 4, 8)
PREP_MAX_ELEMENTS_PER_LANE = 32
_PREP_MAX_GROUP_SIZE = 256
CONV_BLOCK_M_VALUES = (16, 32, 64, 128)
CONV_BLOCK_N_VALUES = (32, 64, 128, 256)
CONV_BLOCK_K_VALUES = (32, 64, 128, 256)
CONV_NUM_WARPS_VALUES = (4, 8)
CONV_NUM_STAGES_VALUES = (1, 2, 3)
CONV_MAX_ACCUM_VGPRS_PER_LANE = 128


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for ConvRot INT8 Conv3D."""

    preparation: BlockConfig
    convolution: WaveSchedule[TileConfig]


def _amd_target(arch: str | None) -> AcceleratorTarget:
    return AcceleratorTarget("hip", arch or "gfx1201")


def _check_amd_preparation(cfg: BlockConfig, arch: str | None) -> None:
    target = _amd_target(arch)
    warp_size = target.warp_size or 32
    elems_per_lane = (cfg.block_size * _PREP_MAX_GROUP_SIZE) // (warp_size * cfg.num_warps)
    if elems_per_lane > PREP_MAX_ELEMENTS_PER_LANE:
        raise ValueError(
            f"{arch or 'amd'}: preparation tile {cfg.block_size}x{_PREP_MAX_GROUP_SIZE}/"
            f"{cfg.num_warps}w needs {elems_per_lane} elements/lane "
            f"(max {PREP_MAX_ELEMENTS_PER_LANE})"
        )


def _check_amd_convolution(cfg: TileConfig, arch: str | None) -> None:
    target = _amd_target(arch)
    warp_size = target.warp_size or 32
    max_lds = target.max_shared_mem_bytes or 65_536
    accum_vgprs = (cfg.block_m * cfg.block_n) // (warp_size * cfg.num_warps)
    if accum_vgprs > CONV_MAX_ACCUM_VGPRS_PER_LANE:
        raise ValueError(
            f"{arch or 'amd'}: convolution tile {cfg.block_m}x{cfg.block_n}/{cfg.num_warps}w "
            f"needs {accum_vgprs} accumulator VGPRs/lane (max {CONV_MAX_ACCUM_VGPRS_PER_LANE})"
        )
    lds_bytes = (
        max(cfg.block_m, cfg.block_n) * cfg.block_k
        if cfg.num_stages <= 1
        else (cfg.block_m + cfg.block_n) * cfg.block_k * (cfg.num_stages - 1)
    )
    if lds_bytes > max_lds:
        raise ValueError(
            f"{arch or 'amd'}: convolution LDS stage footprint {lds_bytes} bytes exceeds "
            f"RDNA4 LDS capacity ({max_lds}): {cfg}"
        )


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
    stages={
        "preparation": BlockSpec(
            block_size_values=PREP_BLOCK_SIZE_VALUES,
            num_warps_values=PREP_NUM_WARPS_VALUES,
            extra_check=_check_amd_preparation,
        ),
        "convolution": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=CONV_BLOCK_M_VALUES,
                block_n_values=CONV_BLOCK_N_VALUES,
                block_k_values=CONV_BLOCK_K_VALUES,
                num_warps_values=CONV_NUM_WARPS_VALUES,
                num_stages_values=CONV_NUM_STAGES_VALUES,
                extra_check=_check_amd_convolution,
            ),
        ),
    },
)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and wave-schedule invariants for an AMD RDNA4 Conv3D table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "CONV_BLOCK_K_VALUES",
    "CONV_BLOCK_M_VALUES",
    "CONV_BLOCK_N_VALUES",
    "CONV_MAX_ACCUM_VGPRS_PER_LANE",
    "CONV_NUM_STAGES_VALUES",
    "CONV_NUM_WARPS_VALUES",
    "PREP_BLOCK_SIZE_VALUES",
    "PREP_MAX_ELEMENTS_PER_LANE",
    "PREP_NUM_WARPS_VALUES",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "resolve_arch_tuning",
    "validate_tuning",
]
