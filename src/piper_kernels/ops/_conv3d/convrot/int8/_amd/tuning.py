"""AMD RDNA4 ConvRot INT8 Conv3D tuning schema, invariants, and JSON loader.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import (
    GFX120X_ARCHITECTURES,
    RDNA4_INT8_ACCUMULATOR_SEED,
    RDNA4_INT8_ACCUMULATOR_SEED_MIN_REDUCTION,
    AcceleratorTarget,
)
from piper_kernels._tuning_io import load_arch_tunings

from ..contracts import tile_count

PREP_BLOCK_M_VALUES = (1, 2, 4, 8, 16, 32)
PREP_NUM_WARPS_VALUES = (2, 4, 8)
PREP_MAX_TILE_ELEMENTS = 4096
PREP_MAX_ELEMENTS_PER_LANE = 32
CONV_BLOCK_M_VALUES = (16, 32, 64, 128)
CONV_BLOCK_N_VALUES = (32, 64, 128, 256)
CONV_BLOCK_K_VALUES = (32, 64, 128, 256)
CONV_NUM_WARPS_VALUES = (4, 8)
CONV_NUM_STAGES_VALUES = (1, 2, 3)
CONV_MAX_ACCUM_VGPRS_PER_LANE = 128
CONV_MAX_LDS_BYTES = 65_536


@dataclass(frozen=True, slots=True)
class AmdPreparationConfig:
    """Static leaf tile and warp knobs for AMD RDNA4 ConvRot INT8 Conv3D preparation."""

    block_m: int
    num_warps: int


@dataclass(frozen=True, slots=True)
class AmdPreparationRule:
    """First-match workload rule for AMD RDNA4 ConvRot INT8 Conv3D preparation."""

    cfg: AmdPreparationConfig
    max_channels: int | None = None


@dataclass(frozen=True, slots=True)
class AmdPreparationTuning:
    """Per-GPU AMD RDNA4 preparation rule table."""

    rules: tuple[AmdPreparationRule, ...]


@dataclass(frozen=True, slots=True)
class AmdConvolutionConfig:
    """Static leaf tile and pipeline knobs for AMD RDNA4 ConvRot INT8 Conv3D convolution."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True, slots=True)
class AmdConvolutionRule:
    """First-match workload rule for AMD RDNA4 ConvRot INT8 Conv3D convolution."""

    cfg: AmdConvolutionConfig
    max_rows: int | None = None
    max_outputs: int | None = None
    min_rows: int | None = None
    min_outputs: int | None = None
    min_tiles: int | None = None
    require_aligned_n: bool = False


@dataclass(frozen=True, slots=True)
class AmdConvolutionTuning:
    """Per-GPU AMD RDNA4 convolution rule table and compiler/hardware flags."""

    rules: tuple[AmdConvolutionRule, ...]
    lds_only_fences: bool = True
    use_int8_accumulator_seed: bool = False
    min_full_grid_tiles: int = 64


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for ConvRot INT8 Conv3D."""

    preparation: AmdPreparationTuning
    convolution: AmdConvolutionTuning


def validate_preparation_config(
    cfg: AmdPreparationConfig,
    *,
    max_channels: int | None = None,
    arch: str | None = None,
) -> None:
    """Validate physical tile, warp, and VGPR element-budget invariants for preparation."""
    label = arch or "amd"
    if type(cfg.block_m) is not int or cfg.block_m not in PREP_BLOCK_M_VALUES:
        raise ValueError(f"{label}: invalid preparation block_m {cfg.block_m!r}")
    if type(cfg.num_warps) is not int or cfg.num_warps not in PREP_NUM_WARPS_VALUES:
        raise ValueError(f"{label}: invalid preparation num_warps {cfg.num_warps!r}")
    effective_channels = 4096 if max_channels is None else max_channels
    if cfg.block_m * effective_channels > PREP_MAX_TILE_ELEMENTS:
        raise ValueError(
            f"{label}: preparation tile {cfg.block_m}x{effective_channels} exceeds "
            f"{PREP_MAX_TILE_ELEMENTS} elements"
        )
    elems_per_lane = (cfg.block_m * effective_channels) // (32 * cfg.num_warps)
    if elems_per_lane > PREP_MAX_ELEMENTS_PER_LANE:
        raise ValueError(
            f"{label}: preparation tile {cfg.block_m}x{effective_channels}/{cfg.num_warps}w "
            f"needs {elems_per_lane} elements/lane (max {PREP_MAX_ELEMENTS_PER_LANE})"
        )


def _conv_lds_bytes(cfg: AmdConvolutionConfig) -> int:
    """Return the software-pipelined RDNA4 LDS tile footprint in bytes for ``cfg``."""
    if cfg.num_stages <= 1:
        return max(cfg.block_m, cfg.block_n) * cfg.block_k
    return (cfg.block_m + cfg.block_n) * cfg.block_k * (cfg.num_stages - 1)


def validate_convolution_config(cfg: AmdConvolutionConfig, *, arch: str | None = None) -> None:
    """Validate physical tile, warp, pipeline, VGPR, and LDS bounds for AMD Conv3D."""
    label = arch or "amd"
    for name, allowed in (
        ("block_m", CONV_BLOCK_M_VALUES),
        ("block_n", CONV_BLOCK_N_VALUES),
        ("block_k", CONV_BLOCK_K_VALUES),
        ("num_warps", CONV_NUM_WARPS_VALUES),
        ("num_stages", CONV_NUM_STAGES_VALUES),
    ):
        value = getattr(cfg, name)
        if type(value) is not int or value not in allowed:
            raise ValueError(f"{label}: invalid convolution {name} {value!r}")
    accum_vgprs = (cfg.block_m * cfg.block_n) // (32 * cfg.num_warps)
    if accum_vgprs > CONV_MAX_ACCUM_VGPRS_PER_LANE:
        raise ValueError(
            f"{label}: convolution tile {cfg.block_m}x{cfg.block_n}/{cfg.num_warps}w needs "
            f"{accum_vgprs} accumulator VGPRs/lane (max {CONV_MAX_ACCUM_VGPRS_PER_LANE})"
        )
    lds_bytes = _conv_lds_bytes(cfg)
    if lds_bytes > CONV_MAX_LDS_BYTES:
        raise ValueError(
            f"{label}: convolution LDS stage footprint {lds_bytes} bytes exceeds "
            f"RDNA4 64 KiB LDS capacity ({CONV_MAX_LDS_BYTES}): {cfg}"
        )


def _validate_preparation_tuning(prep: AmdPreparationTuning, *, arch: str | None = None) -> None:
    label = arch or "amd"
    if not prep.rules:
        raise ValueError(f"{label}: preparation.rules must be non-empty")
    for rule in prep.rules:
        if rule.max_channels is not None and (
            type(rule.max_channels) is not int or rule.max_channels <= 0
        ):
            raise ValueError(f"{label}: invalid AmdPreparationRule max_channels {rule}")
        validate_preparation_config(rule.cfg, max_channels=rule.max_channels, arch=arch)
    if prep.rules[-1].max_channels is not None:
        raise ValueError(
            f"{label}: preparation.rules must end with an unconditional catch-all rule"
        )


def _validate_convolution_tuning(conv: AmdConvolutionTuning, *, arch: str | None = None) -> None:
    label = arch or "amd"
    if not conv.rules:
        raise ValueError(f"{label}: convolution.rules must be non-empty")
    if not isinstance(conv.lds_only_fences, bool):
        raise ValueError(f"{label}: lds_only_fences must be boolean")
    if not isinstance(conv.use_int8_accumulator_seed, bool):
        raise ValueError(f"{label}: use_int8_accumulator_seed must be boolean")
    if type(conv.min_full_grid_tiles) is not int or conv.min_full_grid_tiles <= 0:
        raise ValueError(f"{label}: min_full_grid_tiles must be a positive integer")
    for rule in conv.rules:
        for bound_name in ("max_rows", "max_outputs", "min_rows", "min_outputs", "min_tiles"):
            bound = getattr(rule, bound_name)
            if bound is not None and (type(bound) is not int or bound <= 0):
                raise ValueError(f"{label}: invalid AmdConvolutionRule {bound_name} {rule}")
        if not isinstance(rule.require_aligned_n, bool):
            raise ValueError(f"{label}: invalid AmdConvolutionRule require_aligned_n {rule}")
        validate_convolution_config(rule.cfg, arch=arch)
        if rule.cfg.block_n == 256 and not rule.require_aligned_n:
            raise ValueError(
                f"{label}: AMD block_n=256 rules must set require_aligned_n=True: {rule}"
            )
    last_conv = conv.rules[-1]
    if (
        last_conv.max_rows is not None
        or last_conv.max_outputs is not None
        or last_conv.min_rows is not None
        or last_conv.min_outputs is not None
        or last_conv.min_tiles is not None
        or last_conv.require_aligned_n
    ):
        raise ValueError(
            f"{label}: convolution.rules must end with an unconditional catch-all rule"
        )


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD RDNA4 Conv3D table."""
    _validate_preparation_tuning(tuning.preparation, arch=arch)
    _validate_convolution_tuning(tuning.convolution, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)


def supports_target(target: AcceleratorTarget) -> bool:
    """gfx1201 has runtime coverage; gfx1200 also has offline compilation coverage."""
    return sys.platform in ("linux", "win32") and target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    if not supports_target(target):
        return None
    if target.is_hip_architecture("gfx1201"):
        return ARCH_TUNINGS["gfx1201"]
    if target.is_hip_architecture("gfx1200"):
        return ARCH_TUNINGS["gfx1200"]
    return None


def match_preparation_config(arch: AmdArchTuning, *, channels: int) -> AmdPreparationConfig:
    """Match the first AMD RDNA4 ConvRot INT8 Conv3D preparation config for ``channels``."""
    for rule in arch.preparation.rules:
        if rule.max_channels is None or channels <= rule.max_channels:
            return rule.cfg
    return arch.preparation.rules[-1].cfg


def match_convolution_config(
    arch: AmdArchTuning,
    *,
    rows: int,
    outputs: int,
) -> AmdConvolutionConfig:
    """Match the first AMD RDNA4 ConvRot INT8 Conv3D convolution config for ``(rows, outputs)``."""
    if rows <= 0 or outputs <= 0:
        return arch.convolution.rules[-1].cfg
    for rule in arch.convolution.rules:
        if (
            (rule.max_rows is None or rows <= rule.max_rows)
            and (rule.max_outputs is None or outputs <= rule.max_outputs)
            and (rule.min_rows is None or rows >= rule.min_rows)
            and (rule.min_outputs is None or outputs >= rule.min_outputs)
            and (not rule.require_aligned_n or outputs % rule.cfg.block_n == 0)
            and (
                rule.min_tiles is None
                or tile_count(rows, outputs, rule.cfg.block_m, rule.cfg.block_n) >= rule.min_tiles
            )
        ):
            return rule.cfg
    return arch.convolution.rules[-1].cfg


def accumulator_seed(arch: AmdArchTuning, reduction_width: int, output_tiles: int) -> int:
    """Return the ``0x155555`` zero-crossing seed for long INT8 reductions when enabled."""
    seed = RDNA4_INT8_ACCUMULATOR_SEED
    if (
        arch.convolution.use_int8_accumulator_seed
        and output_tiles >= arch.convolution.min_full_grid_tiles
        and RDNA4_INT8_ACCUMULATOR_SEED_MIN_REDUCTION
        <= reduction_width
        <= (2**31 - 1 - seed) // (128 * 128)
    ):
        return seed
    return 0


__all__ = [
    "ARCH_TUNINGS",
    "CONV_BLOCK_K_VALUES",
    "CONV_BLOCK_M_VALUES",
    "CONV_BLOCK_N_VALUES",
    "CONV_MAX_ACCUM_VGPRS_PER_LANE",
    "CONV_MAX_LDS_BYTES",
    "CONV_NUM_STAGES_VALUES",
    "CONV_NUM_WARPS_VALUES",
    "PREP_BLOCK_M_VALUES",
    "PREP_MAX_ELEMENTS_PER_LANE",
    "PREP_MAX_TILE_ELEMENTS",
    "PREP_NUM_WARPS_VALUES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdConvolutionConfig",
    "AmdConvolutionRule",
    "AmdConvolutionTuning",
    "AmdPreparationConfig",
    "AmdPreparationRule",
    "AmdPreparationTuning",
    "accumulator_seed",
    "match_convolution_config",
    "match_preparation_config",
    "resolve_arch_tuning",
    "supports_target",
    "validate_convolution_config",
    "validate_preparation_config",
    "validate_tuning",
]
