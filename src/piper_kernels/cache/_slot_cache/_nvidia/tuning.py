"""NVIDIA tuning schema, invariants, and JSON loader for ``SlotCache``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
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
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ``SlotCache``."""

    use_pdl: bool
    ewma: EwmaConfig
    s3_fifo: S3FifoConfig
    transfer: TransferConfig
    waves: WavesConfig


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and hardware-capability invariants for an NVIDIA cache table."""
    if arch is not None and arch not in SUPPORTED_NVIDIA_ARCHITECTURES:
        raise ValueError(f"Unsupported NVIDIA architecture {arch!r}")
    label = arch or "nvidia"
    if type(tuning.use_pdl) is not bool:
        raise ValueError(f"{label}: use_pdl must be a bool, got {tuning.use_pdl!r}")
    if arch is not None and tuning.use_pdl and not AcceleratorTarget("cuda", arch).supports_pdl:
        raise ValueError(f"{label}: use_pdl=True requires hardware PDL support")
    validate_ewma_config(tuning.ewma, label=f"{label}.ewma")
    validate_s3_fifo_config(tuning.s3_fifo, label=f"{label}.s3_fifo")
    validate_transfer_config(tuning.transfer, label=f"{label}.transfer")
    validate_waves_config(tuning.waves, label=f"{label}.waves")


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
    "EwmaConfig",
    "NvidiaArchTuning",
    "S3FifoConfig",
    "TransferConfig",
    "WavesConfig",
    "resolve_arch_tuning",
    "resolve_query_tile_dims",
    "select_transfer_geometry",
    "validate_tuning",
]
