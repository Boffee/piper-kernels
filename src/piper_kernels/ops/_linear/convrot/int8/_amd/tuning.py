"""AMD RDNA4 V2 closed-vocabulary tuning schema and loader for ConvRot INT8 linear."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels._tuning import (
    TileConfig,
    TileSpec,
    TuningSchema,
    WaveSchedule,
    WaveScheduleSpec,
)

_GEMM_BLOCK_M_VALUES: tuple[int, ...] = (16, 32, 64, 128)
_GEMM_BLOCK_N_VALUES: tuple[int, ...] = (32, 64, 128, 256)
_GEMM_BLOCK_K_VALUES: tuple[int, ...] = (64, 128, 256)
_GEMM_NUM_WARPS_VALUES: tuple[int, ...] = (4, 8)
_GEMM_NUM_STAGES_VALUES: tuple[int, ...] = (2, 3)
_GEMM_GROUP_M_VALUES: tuple[int, ...] = (0, 8)
_RDNA4_LDS_CAP_BYTES = 65_536
_RDNA4_MAX_ACC_VGPRS_PER_LANE = 128


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 V2 tuning table for ConvRot INT8 linear."""

    gemm: WaveSchedule[TileConfig]
    multi_gemm: TileConfig


def _gemm_acc_vgprs(block_m: int, block_n: int, num_warps: int) -> int:
    return (block_m * block_n) // (32 * num_warps)


def is_full_vgpr_gemm_tile(block_m: int, block_n: int, num_warps: int) -> bool:
    """Return whether a wave32 GEMM tile reaches the 128-VGPR/lane accumulator ceiling."""
    return _gemm_acc_vgprs(block_m, block_n, num_warps) >= _RDNA4_MAX_ACC_VGPRS_PER_LANE


def _gemm_lds_bytes(cfg: TileConfig) -> int:
    """Return the software-pipelined RDNA4 LDS tile footprint in bytes for ``cfg``."""
    return (cfg.block_m + cfg.block_n) * cfg.block_k * (cfg.num_stages - 1)


def _check_amd_tile_resources(
    cfg: TileConfig, arch: str | None, *, lds_cap: int = _RDNA4_LDS_CAP_BYTES
) -> None:
    label = arch or "amd"
    acc_vgprs = _gemm_acc_vgprs(cfg.block_m, cfg.block_n, cfg.num_warps)
    if acc_vgprs > _RDNA4_MAX_ACC_VGPRS_PER_LANE:
        raise ValueError(
            f"{label}: AMD GEMM accumulator footprint {acc_vgprs} VGPRs/lane exceeds "
            f"RDNA4 limit {_RDNA4_MAX_ACC_VGPRS_PER_LANE}: {cfg}"
        )
    lds_bytes = _gemm_lds_bytes(cfg)
    if lds_bytes > lds_cap:
        raise ValueError(
            f"{label}: AMD GEMM LDS stage footprint {lds_bytes} bytes exceeds "
            f"RDNA4 {lds_cap // 1024} KiB LDS limit ({lds_cap}): {cfg}"
        )


def _check_amd_gemm_tile(cfg: TileConfig, arch: str | None) -> None:
    label = arch or "amd"
    if (cfg.group_size_m > 0) != (cfg.block_m >= 128):
        raise ValueError(
            f"{label}: AMD GEMM requires group_size_m > 0 iff block_m >= 128 "
            f"(swizzled 128-row prefill vs. unswizzled Split-K-eligible small tiles): {cfg}"
        )
    if cfg.block_m < 128 and (cfg.block_k != 256 or cfg.num_stages != 3):
        raise ValueError(
            f"{label}: AMD RDNA4 small-M GEMM tiles (block_m < 128) require "
            f"block_k=256 and num_stages=3 for cold-GDDR6 streaming bandwidth: {cfg}"
        )
    # 128-row prefill tiles cap LDS at 32 KiB (2 CTAs/WGP = 1 CTA/CU) to occupy both CUs of
    # each RDNA4 WGP and match the 2-stage residual epilogue contract (which also pins
    # 128x256 to block_k=64, num_warps=8, num_stages=2 together with the 128-VGPR ceiling).
    lds_cap = _RDNA4_LDS_CAP_BYTES // 2 if cfg.block_m >= 128 else _RDNA4_LDS_CAP_BYTES
    _check_amd_tile_resources(cfg, arch, lds_cap=lds_cap)


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
    stages={
        "gemm": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=_GEMM_BLOCK_M_VALUES,
                block_n_values=_GEMM_BLOCK_N_VALUES,
                block_k_values=_GEMM_BLOCK_K_VALUES,
                num_warps_values=_GEMM_NUM_WARPS_VALUES,
                num_stages_values=_GEMM_NUM_STAGES_VALUES,
                group_size_m_values=_GEMM_GROUP_M_VALUES,
                extra_check=_check_amd_gemm_tile,
            ),
        ),
        "multi_gemm": TileSpec(
            block_m_values=(16, 32),
            block_n_values=(32, 64, 128),
            block_k_values=_GEMM_BLOCK_K_VALUES,
            num_warps_values=_GEMM_NUM_WARPS_VALUES,
            num_stages_values=_GEMM_NUM_STAGES_VALUES,
            extra_check=_check_amd_tile_resources,
        ),
    },
)


def _is_rdna4_residual_tile(cfg: TileConfig) -> bool:
    return (
        cfg.block_m == 128
        and (cfg.block_n, cfg.block_k) in ((128, 128), (256, 64))
        and cfg.num_warps == 8
        and cfg.num_stages == 2
    )


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD RDNA4 INT8 table."""
    SCHEMA.validate(tuning, arch=arch)
    if arch == "gfx1201" and not any(_is_rdna4_residual_tile(e.config) for e in tuning.gemm.tiles):
        raise ValueError(
            "gfx1201: gemm WaveSchedule must include at least one 128m RDNA4 residual tile "
            "(128x128x128 or 128x256x64, num_warps=8, num_stages=2)"
        )


def supports_128m_fast_path(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` enables the RDNA4 128m SRD paired/SwiGLU/residual fast paths."""
    return target.backend == "hip" and target.architecture == "gfx1201"


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = SCHEMA.load(TUNING_DATA_PATH)
for _arch_name, _arch_tuning in ARCH_TUNINGS.items():
    validate_tuning(_arch_tuning, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "is_full_vgpr_gemm_tile",
    "resolve_arch_tuning",
    "supports_128m_fast_path",
    "validate_tuning",
]
