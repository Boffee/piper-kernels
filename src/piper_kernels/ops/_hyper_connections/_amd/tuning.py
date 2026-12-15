"""AMD RDNA4 HIP tuning schemas, invariants, and JSON loader for Hyper-Connections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    MhcProjConfig,
    MhcProjRule,
    MhcProjTuning,
    clamp_pow2_split_k,
    default_up_block_h,
    floor_pow2,
    is_power_of_two,
    match_mhc_proj_config,
    next_pow2,
    validate_mhc_proj_tuning,
)

_WARP_COUNTS = (1, 2, 4, 8)


@dataclass(frozen=True, slots=True)
class AmdDenseM1Config:
    """AMD RDNA4 2-kernel dense ``M=1`` ``hc_prepare`` schedule knobs."""

    large_k_block_k: int
    large_k_down_warps: int
    small_n_split_k: int
    large_n_split_k: int
    down_num_stages: int
    large_h_up_block_h: int
    up_num_warps: int
    up_num_stages: int


@dataclass(frozen=True, slots=True)
class AmdDenseTcConfig:
    """AMD RDNA4 2-kernel BF16 / 3-kernel FP16 dense WMMA ``hc_prepare`` schedule knobs."""

    max_fused_rows: int
    max_split_k: int
    ctas_per_cu: int
    down_num_stages: int
    up_max_block_r: int
    up_target_gh: int
    up_num_stages: int


@dataclass(frozen=True, slots=True)
class AmdInt8M1Config:
    """AMD RDNA4 2-kernel ``M=1`` ConvRot INT8 ``v_dot4`` schedule knobs."""

    large_k_block_k: int
    large_down_block_n: int
    up_r256_target_gh: int
    up_wide_r_target_gh: int


@dataclass(frozen=True, slots=True)
class AmdInt8TcConfig:
    """AMD RDNA4 4-kernel small-batch ConvRot INT8 WMMA ``hc_prepare`` schedule knobs."""

    max_fused_rows: int
    m16_down_block_n: int
    m16_max_split_k: int
    m32_max_split_k: int
    ctas_per_cu: int
    down_num_warps: int
    down_num_stages: int
    up_m16_max_block_r: int
    up_m32_max_block_r: int
    up_num_warps: int
    up_num_stages: int


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for Hyper-Connections."""

    dense_m1: AmdDenseM1Config
    dense_tc: AmdDenseTcConfig
    int8_m1: AmdInt8M1Config
    int8_tc: AmdInt8TcConfig
    mhc_proj: MhcProjTuning


def _validate_dense_m1(cfg: AmdDenseM1Config, *, label: str) -> None:
    if type(cfg.large_k_block_k) is not int or cfg.large_k_block_k not in (256, 512, 1024, 2048):
        raise ValueError(
            f"{label}: large_k_block_k must be in (256, 512, 1024, 2048), "
            f"got {cfg.large_k_block_k!r}"
        )
    if type(cfg.large_k_down_warps) is not int or cfg.large_k_down_warps not in _WARP_COUNTS:
        raise ValueError(
            f"{label}: large_k_down_warps must be in {_WARP_COUNTS}, got {cfg.large_k_down_warps!r}"
        )
    if not is_power_of_two(cfg.small_n_split_k) or not (1 <= cfg.small_n_split_k <= 16):
        raise ValueError(
            f"{label}: small_n_split_k must be a power of two in [1, 16], "
            f"got {cfg.small_n_split_k!r}"
        )
    if not is_power_of_two(cfg.large_n_split_k) or not (1 <= cfg.large_n_split_k <= 16):
        raise ValueError(
            f"{label}: large_n_split_k must be a power of two in [1, 16], "
            f"got {cfg.large_n_split_k!r}"
        )
    if cfg.large_n_split_k > cfg.small_n_split_k:
        raise ValueError(
            f"{label}: large_n_split_k ({cfg.large_n_split_k}) must be <= "
            f"small_n_split_k ({cfg.small_n_split_k})"
        )
    if type(cfg.down_num_stages) is not int or not (1 <= cfg.down_num_stages <= 3):
        raise ValueError(f"{label}: down_num_stages must be in [1, 3], got {cfg.down_num_stages!r}")
    if type(cfg.large_h_up_block_h) is not int or cfg.large_h_up_block_h not in (2, 4, 8, 16):
        raise ValueError(
            f"{label}: large_h_up_block_h must be in (2, 4, 8, 16), got {cfg.large_h_up_block_h!r}"
        )
    if type(cfg.up_num_warps) is not int or cfg.up_num_warps not in (2, 4, 8):
        raise ValueError(f"{label}: up_num_warps must be in (2, 4, 8), got {cfg.up_num_warps!r}")
    if type(cfg.up_num_stages) is not int or not (1 <= cfg.up_num_stages <= 3):
        raise ValueError(f"{label}: up_num_stages must be in [1, 3], got {cfg.up_num_stages!r}")


def _validate_dense_tc(cfg: AmdDenseTcConfig, *, label: str) -> None:
    if type(cfg.max_fused_rows) is not int or not (16 <= cfg.max_fused_rows <= 256):
        raise ValueError(
            f"{label}: max_fused_rows must be in [16, 256], got {cfg.max_fused_rows!r}"
        )
    if not is_power_of_two(cfg.max_split_k) or not (1 <= cfg.max_split_k <= 32):
        raise ValueError(
            f"{label}: max_split_k must be a power of two in [1, 32], got {cfg.max_split_k!r}"
        )
    if type(cfg.ctas_per_cu) is not int or not (1 <= cfg.ctas_per_cu <= 16):
        raise ValueError(f"{label}: ctas_per_cu must be in [1, 16], got {cfg.ctas_per_cu!r}")
    if type(cfg.down_num_stages) is not int or not (1 <= cfg.down_num_stages <= 3):
        raise ValueError(f"{label}: down_num_stages must be in [1, 3], got {cfg.down_num_stages!r}")
    if type(cfg.up_max_block_r) is not int or cfg.up_max_block_r not in (32, 64, 128, 256):
        raise ValueError(
            f"{label}: up_max_block_r must be in (32, 64, 128, 256), got {cfg.up_max_block_r!r}"
        )
    if type(cfg.up_target_gh) is not int or cfg.up_target_gh not in (16, 32, 64):
        raise ValueError(f"{label}: up_target_gh must be in (16, 32, 64), got {cfg.up_target_gh!r}")
    if type(cfg.up_num_stages) is not int or not (1 <= cfg.up_num_stages <= 3):
        raise ValueError(f"{label}: up_num_stages must be in [1, 3], got {cfg.up_num_stages!r}")


def _validate_int8_m1(cfg: AmdInt8M1Config, *, label: str) -> None:
    if type(cfg.large_k_block_k) is not int or cfg.large_k_block_k not in (256, 512, 1024, 2048):
        raise ValueError(
            f"{label}: large_k_block_k must be in (256, 512, 1024, 2048), "
            f"got {cfg.large_k_block_k!r}"
        )
    if type(cfg.large_down_block_n) is not int or cfg.large_down_block_n not in (1, 2, 4, 8):
        raise ValueError(
            f"{label}: large_down_block_n must be in (1, 2, 4, 8), got {cfg.large_down_block_n!r}"
        )
    if type(cfg.up_r256_target_gh) is not int or cfg.up_r256_target_gh not in (8, 16, 32, 64):
        raise ValueError(
            f"{label}: up_r256_target_gh must be in (8, 16, 32, 64), got {cfg.up_r256_target_gh!r}"
        )
    if type(cfg.up_wide_r_target_gh) is not int or cfg.up_wide_r_target_gh not in (8, 16, 32, 64):
        raise ValueError(
            f"{label}: up_wide_r_target_gh must be in (8, 16, 32, 64), "
            f"got {cfg.up_wide_r_target_gh!r}"
        )


def _validate_int8_tc(cfg: AmdInt8TcConfig, *, label: str) -> None:
    if type(cfg.max_fused_rows) is not int or not (16 <= cfg.max_fused_rows <= 256):
        raise ValueError(
            f"{label}: max_fused_rows must be in [16, 256], got {cfg.max_fused_rows!r}"
        )
    if type(cfg.m16_down_block_n) is not int or cfg.m16_down_block_n not in (16, 32, 64):
        raise ValueError(
            f"{label}: m16_down_block_n must be in (16, 32, 64), got {cfg.m16_down_block_n!r}"
        )
    if not is_power_of_two(cfg.m16_max_split_k) or not (1 <= cfg.m16_max_split_k <= 32):
        raise ValueError(
            f"{label}: m16_max_split_k must be a power of two in [1, 32], "
            f"got {cfg.m16_max_split_k!r}"
        )
    if not is_power_of_two(cfg.m32_max_split_k) or not (1 <= cfg.m32_max_split_k <= 32):
        raise ValueError(
            f"{label}: m32_max_split_k must be a power of two in [1, 32], "
            f"got {cfg.m32_max_split_k!r}"
        )
    if type(cfg.ctas_per_cu) is not int or not (1 <= cfg.ctas_per_cu <= 16):
        raise ValueError(f"{label}: ctas_per_cu must be in [1, 16], got {cfg.ctas_per_cu!r}")
    if type(cfg.down_num_warps) is not int or cfg.down_num_warps not in (2, 4, 8):
        raise ValueError(
            f"{label}: down_num_warps must be in (2, 4, 8), got {cfg.down_num_warps!r}"
        )
    if type(cfg.down_num_stages) is not int or not (1 <= cfg.down_num_stages <= 3):
        raise ValueError(f"{label}: down_num_stages must be in [1, 3], got {cfg.down_num_stages!r}")
    if type(cfg.up_m16_max_block_r) is not int or cfg.up_m16_max_block_r not in (64, 128, 256):
        raise ValueError(
            f"{label}: up_m16_max_block_r must be in (64, 128, 256), got {cfg.up_m16_max_block_r!r}"
        )
    if type(cfg.up_m32_max_block_r) is not int or cfg.up_m32_max_block_r not in (64, 128, 256):
        raise ValueError(
            f"{label}: up_m32_max_block_r must be in (64, 128, 256), got {cfg.up_m32_max_block_r!r}"
        )
    if type(cfg.up_num_warps) is not int or cfg.up_num_warps not in (2, 4, 8):
        raise ValueError(f"{label}: up_num_warps must be in (2, 4, 8), got {cfg.up_num_warps!r}")
    if type(cfg.up_num_stages) is not int or not (1 <= cfg.up_num_stages <= 3):
        raise ValueError(f"{label}: up_num_stages must be in [1, 3], got {cfg.up_num_stages!r}")


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an AMD RDNA4 tuning table."""
    if arch is not None and arch not in SUPPORTED_AMD_ARCHITECTURES:
        raise ValueError(f"Unsupported AMD architecture {arch!r}")
    label = arch or "amd"
    _validate_dense_m1(tuning.dense_m1, label=f"{label}.dense_m1")
    _validate_dense_tc(tuning.dense_tc, label=f"{label}.dense_tc")
    _validate_int8_m1(tuning.int8_m1, label=f"{label}.int8_m1")
    _validate_int8_tc(tuning.int8_tc, label=f"{label}.int8_tc")
    validate_mhc_proj_tuning(tuning.mhc_proj, label=f"{label}.mhc_proj")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdDenseM1Config",
    "AmdDenseTcConfig",
    "AmdInt8M1Config",
    "AmdInt8TcConfig",
    "MhcProjConfig",
    "MhcProjRule",
    "MhcProjTuning",
    "clamp_pow2_split_k",
    "default_up_block_h",
    "floor_pow2",
    "match_mhc_proj_config",
    "next_pow2",
    "resolve_arch_tuning",
    "validate_tuning",
]
