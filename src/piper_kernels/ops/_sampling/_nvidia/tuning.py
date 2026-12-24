"""NVIDIA SM8x/SM12x V2 closed-vocabulary tuning schema and loader for vocabulary sampling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import BlockConfig, BlockSpec, TuningSchema

from ..contracts import COMPACT_CAP

_BLOCK_V_VALUES: tuple[int, ...] = (1024, 2048, 4096)
_NUM_WARPS_VALUES: tuple[int, ...] = (4, 8)


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for vocabulary sampling and verification."""

    stats: BlockConfig
    compact: BlockConfig
    reduce: BlockConfig
    fallback: BlockConfig


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "stats": BlockSpec(block_size_values=_BLOCK_V_VALUES, num_warps_values=_NUM_WARPS_VALUES),
        "compact": BlockSpec(block_size_values=_BLOCK_V_VALUES, num_warps_values=_NUM_WARPS_VALUES),
        "reduce": BlockSpec(block_size_values=(COMPACT_CAP,), num_warps_values=_NUM_WARPS_VALUES),
        "fallback": BlockSpec(
            block_size_values=_BLOCK_V_VALUES, num_warps_values=_NUM_WARPS_VALUES
        ),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an NVIDIA sampling tuning table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "resolve_arch_tuning",
    "validate_tuning",
]
