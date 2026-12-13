"""AMD RDNA4 tuning schema, invariants, and JSON loader for vocabulary sampling and verify."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    FallbackConfig,
    PipelineConfig,
    compute_num_chunks,
    validate_fallback_config,
    validate_pipeline_config,
)


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for vocabulary sampling and verification."""

    pipeline: PipelineConfig
    fallback: FallbackConfig


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an AMD sampling tuning table."""
    if arch is not None and arch not in SUPPORTED_AMD_ARCHITECTURES:
        raise ValueError(f"Unsupported AMD architecture {arch!r}")
    label = arch or "amd"
    validate_pipeline_config(tuning.pipeline, label=f"{label}.pipeline")
    validate_fallback_config(tuning.fallback, label=f"{label}.fallback")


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
    "FallbackConfig",
    "PipelineConfig",
    "compute_num_chunks",
    "resolve_arch_tuning",
    "validate_tuning",
]
