"""NVIDIA SM8x and SM12x ConvRot INT8 Conv3D tuning schema, invariants, and JSON loader.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ..contracts import tile_count

CONV3D_CHANNELS_VALUES = (64, 128, 256, 512, 1024, 2048, 4096)
PREP_BLOCK_M_VALUES = (1, 2, 4, 8, 16, 32, 64)
PREP_NUM_WARPS_VALUES = (2, 4, 8)
PREP_MAX_TILE_ELEMENTS = 32768
CONV_BLOCK_M_VALUES = (16, 32, 64, 128)
CONV_BLOCK_N_VALUES = (16, 32, 64, 128, 256)
CONV_BLOCK_K_VALUES = (32, 64, 128)
CONV_NUM_WARPS_VALUES = (2, 4, 8)
CONV_NUM_STAGES_VALUES = (2, 3, 4)


@dataclass(frozen=True, slots=True)
class NvidiaPreparationConfig:
    """Static leaf tile and warp knobs for NVIDIA ConvRot INT8 Conv3D preparation."""

    block_m: int
    num_warps: int


@dataclass(frozen=True, slots=True)
class NvidiaPreparationRule:
    """First-match workload rule for NVIDIA ConvRot INT8 Conv3D preparation."""

    cfg: NvidiaPreparationConfig
    max_channels: int | None = None
    max_rows: int | None = None
    group_norm: bool | None = None


@dataclass(frozen=True, slots=True)
class NvidiaPreparationTuning:
    """Per-GPU NVIDIA preparation rule table."""

    rules: tuple[NvidiaPreparationRule, ...]


@dataclass(frozen=True, slots=True)
class NvidiaConvolutionConfig:
    """Static leaf tile and pipeline knobs for NVIDIA ConvRot INT8 Conv3D convolution."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True, slots=True)
class NvidiaConvolutionRule:
    """First-match workload rule for NVIDIA ConvRot INT8 Conv3D convolution."""

    cfg: NvidiaConvolutionConfig
    max_rows: int | None = None
    max_outputs: int | None = None
    min_rows: int | None = None
    min_tiles: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaConvolutionTuning:
    """Per-GPU NVIDIA convolution rule table and weight TMA descriptor thresholds."""

    rules: tuple[NvidiaConvolutionRule, ...]
    descriptor_channels: tuple[int, ...] = ()
    descriptor_min_height: int = 256
    descriptor_min_outputs: int = 129


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ConvRot INT8 Conv3D."""

    preparation: NvidiaPreparationTuning
    convolution: NvidiaConvolutionTuning


def validate_preparation_config(
    cfg: NvidiaPreparationConfig,
    *,
    max_channels: int | None = None,
    arch: str | None = None,
) -> None:
    """Validate physical tile, warp, and element-budget invariants for preparation."""
    label = arch or "nvidia"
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


def validate_convolution_config(cfg: NvidiaConvolutionConfig, *, arch: str | None = None) -> None:
    """Validate physical tile, warp, and pipeline bounds for NVIDIA Conv3D convolution."""
    label = arch or "nvidia"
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


def _validate_preparation_tuning(prep: NvidiaPreparationTuning, *, arch: str | None = None) -> None:
    label = arch or "nvidia"
    if not prep.rules:
        raise ValueError(f"{label}: preparation.rules must be non-empty")
    for rule in prep.rules:
        if rule.max_channels is not None and (
            type(rule.max_channels) is not int or rule.max_channels <= 0
        ):
            raise ValueError(f"{label}: invalid NvidiaPreparationRule max_channels {rule}")
        if rule.max_rows is not None and (type(rule.max_rows) is not int or rule.max_rows <= 0):
            raise ValueError(f"{label}: invalid NvidiaPreparationRule max_rows {rule}")
        if rule.group_norm is not None and not isinstance(rule.group_norm, bool):
            raise ValueError(f"{label}: invalid NvidiaPreparationRule group_norm {rule}")
        validate_preparation_config(rule.cfg, max_channels=rule.max_channels, arch=arch)
    last_prep = prep.rules[-1]
    if (
        last_prep.max_channels is not None
        or last_prep.max_rows is not None
        or last_prep.group_norm is not None
    ):
        raise ValueError(
            f"{label}: preparation.rules must end with an unconditional catch-all rule"
        )


def _validate_convolution_tuning(conv: NvidiaConvolutionTuning, *, arch: str | None = None) -> None:
    label = arch or "nvidia"
    if not conv.rules:
        raise ValueError(f"{label}: convolution.rules must be non-empty")
    for ch in conv.descriptor_channels:
        if type(ch) is not int or ch not in CONV3D_CHANNELS_VALUES:
            raise ValueError(f"{label}: invalid descriptor channel {ch!r}")
    if arch is not None and not arch.startswith("sm12") and conv.descriptor_channels:
        raise ValueError(f"{label}: weight TMA descriptors require SM12x hardware")
    if type(conv.descriptor_min_height) is not int or conv.descriptor_min_height <= 0:
        raise ValueError(f"{label}: descriptor_min_height must be a positive integer")
    if type(conv.descriptor_min_outputs) is not int or conv.descriptor_min_outputs <= 0:
        raise ValueError(f"{label}: descriptor_min_outputs must be a positive integer")
    for rule in conv.rules:
        for bound_name in ("max_rows", "max_outputs", "min_rows", "min_tiles"):
            bound = getattr(rule, bound_name)
            if bound is not None and (type(bound) is not int or bound <= 0):
                raise ValueError(f"{label}: invalid NvidiaConvolutionRule {bound_name} {rule}")
        validate_convolution_config(rule.cfg, arch=arch)
    last_conv = conv.rules[-1]
    if (
        last_conv.max_rows is not None
        or last_conv.max_outputs is not None
        or last_conv.min_rows is not None
        or last_conv.min_tiles is not None
    ):
        raise ValueError(
            f"{label}: convolution.rules must end with an unconditional catch-all rule"
        )


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an NVIDIA Conv3D table."""
    _validate_preparation_tuning(tuning.preparation, arch=arch)
    _validate_convolution_tuning(tuning.convolution, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def supports_target(target: AcceleratorTarget) -> bool:
    """Enable NVIDIA SM12x and SM8x (SM80, SM86, SM87, SM89, SM120, SM121)."""
    return target.is_sm12x or target.is_cuda_capability(8)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    if not supports_target(target):
        return None
    if target.is_cuda_capability(12, 1):
        return ARCH_TUNINGS["sm121"]
    if target.is_sm12x:
        return ARCH_TUNINGS["sm120"]
    if target.is_cuda_capability(8, 9):
        return ARCH_TUNINGS["sm89"]
    if target.is_cuda_capability(8, 6):
        return ARCH_TUNINGS["sm86"]
    return ARCH_TUNINGS["sm80"]


def match_preparation_config(
    arch: NvidiaArchTuning,
    *,
    channels: int,
    rows: int,
    group_norm: bool,
) -> NvidiaPreparationConfig:
    """Match the first NVIDIA ConvRot INT8 Conv3D preparation config."""
    for rule in arch.preparation.rules:
        if (
            (rule.max_channels is None or channels <= rule.max_channels)
            and (rule.max_rows is None or rows <= rule.max_rows)
            and (rule.group_norm is None or rule.group_norm is group_norm)
        ):
            return rule.cfg
    return arch.preparation.rules[-1].cfg


def match_convolution_config(
    arch: NvidiaArchTuning,
    *,
    rows: int,
    outputs: int,
) -> NvidiaConvolutionConfig:
    """Match the first NVIDIA ConvRot INT8 Conv3D convolution config."""
    for rule in arch.convolution.rules:
        if (
            (rule.max_rows is None or rows <= rule.max_rows)
            and (rule.max_outputs is None or outputs <= rule.max_outputs)
            and (rule.min_rows is None or rows >= rule.min_rows)
            and (
                rule.min_tiles is None
                or tile_count(rows, outputs, rule.cfg.block_m, rule.cfg.block_n) >= rule.min_tiles
            )
        ):
            return rule.cfg
    return arch.convolution.rules[-1].cfg


def use_weight_descriptor(
    arch: NvidiaArchTuning,
    *,
    channels: int,
    outputs: int,
    height: int,
    block_n: int,
    aligned: bool,
) -> bool:
    """Return whether ``arch`` enables 16-byte-aligned weight TMA descriptors for this shape."""
    conv = arch.convolution
    return (
        aligned
        and channels in conv.descriptor_channels
        and outputs % block_n == 0
        and (height >= conv.descriptor_min_height or outputs >= conv.descriptor_min_outputs)
    )


__all__ = [
    "ARCH_TUNINGS",
    "CONV3D_CHANNELS_VALUES",
    "CONV_BLOCK_K_VALUES",
    "CONV_BLOCK_M_VALUES",
    "CONV_BLOCK_N_VALUES",
    "CONV_NUM_STAGES_VALUES",
    "CONV_NUM_WARPS_VALUES",
    "PREP_BLOCK_M_VALUES",
    "PREP_MAX_TILE_ELEMENTS",
    "PREP_NUM_WARPS_VALUES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaConvolutionConfig",
    "NvidiaConvolutionRule",
    "NvidiaConvolutionTuning",
    "NvidiaPreparationConfig",
    "NvidiaPreparationRule",
    "NvidiaPreparationTuning",
    "match_convolution_config",
    "match_preparation_config",
    "resolve_arch_tuning",
    "supports_target",
    "use_weight_descriptor",
    "validate_convolution_config",
    "validate_preparation_config",
    "validate_tuning",
]
