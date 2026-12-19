"""AMD RDNA4 tuning schemas, invariants, and JSON loader for recurrent operators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    Conv1dConfig,
    Conv1dRule,
    Conv1dTuning,
    GdnChunkConfig,
    GdnChunkRule,
    GdnChunkTuning,
    GdnRecurrentConfig,
    GdnRecurrentRule,
    GdnRecurrentTuning,
    match_conv1d_config,
    match_gdn_chunk_config,
    match_gdn_recurrent_config,
    next_pow2,
    validate_conv1d_tuning,
    validate_gdn_chunk_tuning,
    validate_gdn_recurrent_tuning,
)


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for recurrent operators."""

    conv1d: Conv1dTuning
    gdn_recurrent: GdnRecurrentTuning
    gdn_chunk: GdnChunkTuning


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD recurrent tuning table."""
    if arch is not None and arch not in SUPPORTED_AMD_ARCHITECTURES:
        raise ValueError(f"Unsupported AMD architecture {arch!r}")
    label = arch or "amd"
    validate_conv1d_tuning(tuning.conv1d, label=f"{label}.conv1d")
    validate_gdn_recurrent_tuning(tuning.gdn_recurrent, label=f"{label}.gdn_recurrent")
    validate_gdn_chunk_tuning(tuning.gdn_chunk, label=f"{label}.gdn_chunk")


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
    "Conv1dConfig",
    "Conv1dRule",
    "Conv1dTuning",
    "GdnChunkConfig",
    "GdnChunkRule",
    "GdnChunkTuning",
    "GdnRecurrentConfig",
    "GdnRecurrentRule",
    "GdnRecurrentTuning",
    "match_conv1d_config",
    "match_gdn_chunk_config",
    "match_gdn_recurrent_config",
    "next_pow2",
    "resolve_arch_tuning",
    "validate_tuning",
]
