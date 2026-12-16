"""NVIDIA CUDA tuning schemas, invariants, and JSON loader for Hyper-Connections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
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
class NvidiaM1Config:
    """NVIDIA 2-kernel ``M=1`` ``hc_prepare`` schedule knobs."""

    small_n_split_k: int
    large_n_split_k: int
    down_block_k: int
    down_num_warps: int
    down_num_stages: int
    up_block_h: int
    up_num_warps: int
    up_num_stages: int
    down_block_n: int = 1


@dataclass(frozen=True, slots=True)
class NvidiaTcConfig:
    """NVIDIA 2-kernel Tensor-Core ``hc_prepare`` schedule knobs."""

    max_fused_rows: int
    max_split_k: int
    ctas_per_sm: int
    default_target_ctas: int
    down_small_warps: int
    down_num_stages: int
    up_num_stages: int
    up_max_block_r: int = 256
    up_target_gh: int = 16


@dataclass(frozen=True, slots=True)
class NvidiaInt8M1Config:
    """NVIDIA 3-kernel ``M=1`` ConvRot INT8 ``dp4a`` schedule knobs."""

    down_block_n: int
    down_block_k: int
    max_split_k: int
    up_block_h: int
    up_num_warps: int


@dataclass(frozen=True, slots=True)
class NvidiaInt8M1Rule:
    """``flat_dim`` threshold rule selecting an ``NvidiaInt8M1Config``."""

    cfg: NvidiaInt8M1Config
    max_flat_dim: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaInt8M1Tuning:
    """Ordered ``flat_dim`` rule table for NVIDIA ``M=1`` ConvRot INT8 ``hc_prepare``."""

    rules: tuple[NvidiaInt8M1Rule, ...]


@dataclass(frozen=True, slots=True)
class NvidiaInt8TcConfig:
    """NVIDIA 4-kernel small-batch ConvRot INT8 Tensor-Core ``hc_prepare`` schedule knobs."""

    max_fused_rows: int
    max_split_k: int
    ctas_per_sm: int
    default_target_ctas: int
    m32_one_shot_k256: bool
    one_shot_wide_block_n: int
    down_small_warps: int
    down_num_stages: int
    up_num_stages: int
    m32_down_block_n: int = 16
    up_target_gh: int = 16
    up_m32_max_block_r: int = 256


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for Hyper-Connections."""

    use_pdl: bool
    m1: NvidiaM1Config
    tc: NvidiaTcConfig
    int8_m1: NvidiaInt8M1Tuning
    int8_tc: NvidiaInt8TcConfig
    mhc_proj: MhcProjTuning


def match_int8_m1_config(tuning: NvidiaInt8M1Tuning, *, flat_dim: int) -> NvidiaInt8M1Config:
    """Return the first ``NvidiaInt8M1Rule`` matching ``flat_dim``."""
    for rule in tuning.rules:
        if rule.max_flat_dim is None or flat_dim <= rule.max_flat_dim:
            return rule.cfg
    raise ValueError(f"No matching NVIDIA int8_m1 rule for flat_dim={flat_dim}")


def _validate_m1(cfg: NvidiaM1Config, *, label: str) -> None:
    if not is_power_of_two(cfg.small_n_split_k) or not (1 <= cfg.small_n_split_k <= 32):
        raise ValueError(
            f"{label}: small_n_split_k must be a power of two in [1, 32], "
            f"got {cfg.small_n_split_k!r}"
        )
    if not is_power_of_two(cfg.large_n_split_k) or not (1 <= cfg.large_n_split_k <= 32):
        raise ValueError(
            f"{label}: large_n_split_k must be a power of two in [1, 32], "
            f"got {cfg.large_n_split_k!r}"
        )
    if cfg.large_n_split_k > cfg.small_n_split_k:
        raise ValueError(
            f"{label}: large_n_split_k ({cfg.large_n_split_k}) must be <= "
            f"small_n_split_k ({cfg.small_n_split_k})"
        )
    if type(cfg.down_block_n) is not int or cfg.down_block_n not in (1, 2, 4):
        raise ValueError(f"{label}: down_block_n must be in (1, 2, 4), got {cfg.down_block_n!r}")
    if type(cfg.down_block_k) is not int or cfg.down_block_k not in (128, 256, 512, 1024):
        raise ValueError(
            f"{label}: down_block_k must be in (128, 256, 512, 1024), got {cfg.down_block_k!r}"
        )
    if type(cfg.down_num_warps) is not int or cfg.down_num_warps not in _WARP_COUNTS:
        raise ValueError(
            f"{label}: down_num_warps must be in {_WARP_COUNTS}, got {cfg.down_num_warps!r}"
        )
    if type(cfg.down_num_stages) is not int or not (1 <= cfg.down_num_stages <= 4):
        raise ValueError(f"{label}: down_num_stages must be in [1, 4], got {cfg.down_num_stages!r}")
    if type(cfg.up_block_h) is not int or cfg.up_block_h not in (2, 4, 8):
        raise ValueError(f"{label}: up_block_h must be in (2, 4, 8), got {cfg.up_block_h!r}")
    if type(cfg.up_num_warps) is not int or cfg.up_num_warps not in (2, 4, 8):
        raise ValueError(f"{label}: up_num_warps must be in (2, 4, 8), got {cfg.up_num_warps!r}")
    if type(cfg.up_num_stages) is not int or not (1 <= cfg.up_num_stages <= 4):
        raise ValueError(f"{label}: up_num_stages must be in [1, 4], got {cfg.up_num_stages!r}")


def _validate_tc(cfg: NvidiaTcConfig, *, label: str) -> None:
    if type(cfg.max_fused_rows) is not int or not (16 <= cfg.max_fused_rows <= 256):
        raise ValueError(
            f"{label}: max_fused_rows must be in [16, 256], got {cfg.max_fused_rows!r}"
        )
    if not is_power_of_two(cfg.max_split_k) or not (1 <= cfg.max_split_k <= 64):
        raise ValueError(
            f"{label}: max_split_k must be a power of two in [1, 64], got {cfg.max_split_k!r}"
        )
    if type(cfg.ctas_per_sm) is not int or not (1 <= cfg.ctas_per_sm <= 16):
        raise ValueError(f"{label}: ctas_per_sm must be in [1, 16], got {cfg.ctas_per_sm!r}")
    if type(cfg.default_target_ctas) is not int or not (32 <= cfg.default_target_ctas <= 2048):
        raise ValueError(
            f"{label}: default_target_ctas must be in [32, 2048], got {cfg.default_target_ctas!r}"
        )
    if type(cfg.down_small_warps) is not int or cfg.down_small_warps not in (2, 4, 8):
        raise ValueError(
            f"{label}: down_small_warps must be in (2, 4, 8), got {cfg.down_small_warps!r}"
        )
    if type(cfg.down_num_stages) is not int or not (1 <= cfg.down_num_stages <= 4):
        raise ValueError(f"{label}: down_num_stages must be in [1, 4], got {cfg.down_num_stages!r}")
    if type(cfg.up_num_stages) is not int or not (1 <= cfg.up_num_stages <= 4):
        raise ValueError(f"{label}: up_num_stages must be in [1, 4], got {cfg.up_num_stages!r}")
    if type(cfg.up_max_block_r) is not int or cfg.up_max_block_r not in (64, 128, 256):
        raise ValueError(
            f"{label}: up_max_block_r must be in (64, 128, 256), got {cfg.up_max_block_r!r}"
        )
    if type(cfg.up_target_gh) is not int or cfg.up_target_gh not in (16, 32, 64):
        raise ValueError(f"{label}: up_target_gh must be in (16, 32, 64), got {cfg.up_target_gh!r}")


def _validate_int8_m1_config(cfg: NvidiaInt8M1Config, *, label: str) -> None:
    if type(cfg.down_block_n) is not int or cfg.down_block_n not in (1, 2, 4, 8):
        raise ValueError(f"{label}: down_block_n must be in (1, 2, 4, 8), got {cfg.down_block_n!r}")
    if type(cfg.down_block_k) is not int or cfg.down_block_k not in (256, 512, 1024):
        raise ValueError(
            f"{label}: down_block_k must be in (256, 512, 1024), got {cfg.down_block_k!r}"
        )
    if not is_power_of_two(cfg.max_split_k) or not (1 <= cfg.max_split_k <= 32):
        raise ValueError(
            f"{label}: max_split_k must be a power of two in [1, 32], got {cfg.max_split_k!r}"
        )
    if type(cfg.up_block_h) is not int or cfg.up_block_h not in (1, 2, 4):
        raise ValueError(f"{label}: up_block_h must be in (1, 2, 4), got {cfg.up_block_h!r}")
    if type(cfg.up_num_warps) is not int or cfg.up_num_warps not in (2, 4, 8):
        raise ValueError(f"{label}: up_num_warps must be in (2, 4, 8), got {cfg.up_num_warps!r}")


def _validate_int8_m1_tuning(tuning: NvidiaInt8M1Tuning, *, label: str) -> None:
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    for idx, rule in enumerate(tuning.rules):
        rule_label = f"{label}.rules[{idx}]"
        if rule.max_flat_dim is not None and (
            type(rule.max_flat_dim) is not int or rule.max_flat_dim <= 0
        ):
            raise ValueError(
                f"{rule_label}: max_flat_dim must be None or a positive int, "
                f"got {rule.max_flat_dim!r}"
            )
        _validate_int8_m1_config(rule.cfg, label=f"{rule_label}.cfg")
    if tuning.rules[-1].max_flat_dim is not None:
        raise ValueError(f"{label}: final rule must be a catch-all with max_flat_dim=None")


def _validate_int8_tc(cfg: NvidiaInt8TcConfig, *, label: str) -> None:
    if type(cfg.max_fused_rows) is not int or not (16 <= cfg.max_fused_rows <= 256):
        raise ValueError(
            f"{label}: max_fused_rows must be in [16, 256], got {cfg.max_fused_rows!r}"
        )
    if not is_power_of_two(cfg.max_split_k) or not (1 <= cfg.max_split_k <= 64):
        raise ValueError(
            f"{label}: max_split_k must be a power of two in [1, 64], got {cfg.max_split_k!r}"
        )
    if type(cfg.ctas_per_sm) is not int or not (1 <= cfg.ctas_per_sm <= 16):
        raise ValueError(f"{label}: ctas_per_sm must be in [1, 16], got {cfg.ctas_per_sm!r}")
    if type(cfg.default_target_ctas) is not int or not (32 <= cfg.default_target_ctas <= 2048):
        raise ValueError(
            f"{label}: default_target_ctas must be in [32, 2048], got {cfg.default_target_ctas!r}"
        )
    if type(cfg.m32_one_shot_k256) is not bool:
        raise ValueError(
            f"{label}: m32_one_shot_k256 must be a bool, got {cfg.m32_one_shot_k256!r}"
        )
    if type(cfg.one_shot_wide_block_n) is not int or cfg.one_shot_wide_block_n not in (16, 32):
        raise ValueError(
            f"{label}: one_shot_wide_block_n must be in (16, 32), got {cfg.one_shot_wide_block_n!r}"
        )
    if type(cfg.down_small_warps) is not int or cfg.down_small_warps not in (2, 4, 8):
        raise ValueError(
            f"{label}: down_small_warps must be in (2, 4, 8), got {cfg.down_small_warps!r}"
        )
    if type(cfg.down_num_stages) is not int or not (1 <= cfg.down_num_stages <= 4):
        raise ValueError(f"{label}: down_num_stages must be in [1, 4], got {cfg.down_num_stages!r}")
    if type(cfg.up_num_stages) is not int or not (1 <= cfg.up_num_stages <= 4):
        raise ValueError(f"{label}: up_num_stages must be in [1, 4], got {cfg.up_num_stages!r}")
    if type(cfg.m32_down_block_n) is not int or cfg.m32_down_block_n not in (16, 32):
        raise ValueError(
            f"{label}: m32_down_block_n must be in (16, 32), got {cfg.m32_down_block_n!r}"
        )
    if type(cfg.up_target_gh) is not int or cfg.up_target_gh not in (16, 32, 64):
        raise ValueError(f"{label}: up_target_gh must be in (16, 32, 64), got {cfg.up_target_gh!r}")
    if type(cfg.up_m32_max_block_r) is not int or cfg.up_m32_max_block_r not in (64, 128, 256):
        raise ValueError(
            f"{label}: up_m32_max_block_r must be in (64, 128, 256), got {cfg.up_m32_max_block_r!r}"
        )


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and hardware-capability invariants for an NVIDIA tuning table."""
    if arch is not None and arch not in SUPPORTED_NVIDIA_ARCHITECTURES:
        raise ValueError(f"Unsupported NVIDIA architecture {arch!r}")
    label = arch or "nvidia"
    if type(tuning.use_pdl) is not bool:
        raise ValueError(f"{label}: use_pdl must be a bool, got {tuning.use_pdl!r}")
    if arch is not None and tuning.use_pdl and not AcceleratorTarget("cuda", arch).supports_pdl:
        raise ValueError(f"{label}: use_pdl=True requires hardware PDL support")
    _validate_m1(tuning.m1, label=f"{label}.m1")
    _validate_tc(tuning.tc, label=f"{label}.tc")
    _validate_int8_m1_tuning(tuning.int8_m1, label=f"{label}.int8_m1")
    _validate_int8_tc(tuning.int8_tc, label=f"{label}.int8_tc")
    validate_mhc_proj_tuning(tuning.mhc_proj, label=f"{label}.mhc_proj")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"use_pdl"})
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "MhcProjConfig",
    "MhcProjRule",
    "MhcProjTuning",
    "NvidiaArchTuning",
    "NvidiaInt8M1Config",
    "NvidiaInt8M1Rule",
    "NvidiaInt8M1Tuning",
    "NvidiaInt8TcConfig",
    "NvidiaM1Config",
    "NvidiaTcConfig",
    "clamp_pow2_split_k",
    "default_up_block_h",
    "floor_pow2",
    "match_int8_m1_config",
    "match_mhc_proj_config",
    "next_pow2",
    "resolve_arch_tuning",
    "validate_tuning",
]
