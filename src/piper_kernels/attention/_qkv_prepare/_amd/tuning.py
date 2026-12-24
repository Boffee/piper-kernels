"""AMD RDNA4 V2 closed-vocabulary tuning schema and loader for ``prepare_attention_qkv``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    BlockSpec,
    TraitTable,
    TraitTableSpec,
    TuningSchema,
)

from ..contracts import HEAD_DIM_BUCKETS

NUM_WARPS_VALUES: tuple[int, ...] = (1, 2, 4, 8)
TOKENS_PER_CTA_VALUES: tuple[int, ...] = (1, 2, 4, 8)


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for ``prepare_attention_qkv``."""

    prepare: TraitTable[BlockConfig]


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
    stages={
        "prepare": TraitTableSpec(
            traits=("head_dim",),
            keys=tuple((d,) for d in HEAD_DIM_BUCKETS),
            leaf=BlockSpec(
                block_size_values=TOKENS_PER_CTA_VALUES,
                num_warps_values=NUM_WARPS_VALUES,
            ),
        ),
    },
)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD ``qkv_prepare`` table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "NUM_WARPS_VALUES",
    "SCHEMA",
    "TOKENS_PER_CTA_VALUES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "resolve_arch_tuning",
    "validate_tuning",
]
