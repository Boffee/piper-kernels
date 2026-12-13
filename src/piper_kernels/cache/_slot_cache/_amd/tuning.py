"""AMD RDNA4 tuning schema, invariants, and JSON loader for ``SlotCache``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    EwmaConfig,
    S3FifoConfig,
    TransferConfig,
    WavesConfig,
    resolve_query_tile_dims,
    select_transfer_geometry,
    validate_ewma_config,
    validate_s3_fifo_config,
    validate_transfer_config,
    validate_waves_config,
)


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for ``SlotCache``."""

    ewma: EwmaConfig
    s3_fifo: S3FifoConfig
    transfer: TransferConfig
    waves: WavesConfig


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an AMD RDNA4 ``SlotCache`` table."""
    if arch is not None and arch not in SUPPORTED_AMD_ARCHITECTURES:
        raise ValueError(f"Unsupported AMD architecture {arch!r}")
    label = arch or "amd"
    validate_ewma_config(tuning.ewma, label=f"{label}.ewma")
    validate_s3_fifo_config(tuning.s3_fifo, label=f"{label}.s3_fifo")
    validate_transfer_config(tuning.transfer, label=f"{label}.transfer")
    validate_waves_config(tuning.waves, label=f"{label}.waves")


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
    "EwmaConfig",
    "S3FifoConfig",
    "TransferConfig",
    "WavesConfig",
    "resolve_arch_tuning",
    "resolve_query_tile_dims",
    "select_transfer_geometry",
    "validate_tuning",
]
