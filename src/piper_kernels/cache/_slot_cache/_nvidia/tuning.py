"""NVIDIA SM8x/SM12x V2 closed-vocabulary tuning schema and loader for ``cache``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import BlockConfig, BlockSpec, TuningSchema


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ``SlotCache`` and ``SlotDirectory``."""

    ewma: BlockConfig
    s3_fifo: BlockConfig
    transfer: BlockConfig


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "ewma": BlockSpec(block_size_values=(64, 128, 256, 512), num_warps_values=(1, 2, 4, 8)),
        "s3_fifo": BlockSpec(block_size_values=(256, 512), num_warps_values=(4, 8)),
        "transfer": BlockSpec(block_size_values=(1024, 2048, 4096), num_warps_values=(4, 8)),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an NVIDIA cache table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


def target_supports_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` enables hardware PDL chains for ``SlotCache``."""
    return target.supports_pdl


__all__ = [
    "ARCH_TUNINGS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "resolve_arch_tuning",
    "target_supports_pdl",
    "validate_tuning",
]
