"""NVIDIA SM8x/SM12x V2 closed-vocabulary tuning schema and loader for ``prepare_attention_qkv``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    BlockSpec,
    DispatchThreshold,
    ThresholdSpec,
    TraitTable,
    TraitTableSpec,
    TuningSchema,
)

from ..contracts import HEAD_DIM_BUCKETS

NUM_WARPS_VALUES: tuple[int, ...] = (1, 2, 4, 8)
TOKENS_PER_CTA_VALUES: tuple[int, ...] = (1, 2, 4, 8)
PDL_CANDIDATE_TOKENS: tuple[int, ...] = (1, 16, 64, 256, 1024, 4096)


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ``prepare_attention_qkv``."""

    prepare: TraitTable[BlockConfig]
    pdl_max_tokens: DispatchThreshold


def _check_pdl_target(cfg: DispatchThreshold, arch: str | None) -> None:
    if arch is not None and cfg.limit > 0 and not AcceleratorTarget("cuda", arch).supports_pdl:
        raise ValueError(f"{arch}: pdl_max_tokens > 0 requires PDL hardware, got {cfg.limit}")


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "prepare": TraitTableSpec(
            traits=("head_dim",),
            keys=tuple((d,) for d in HEAD_DIM_BUCKETS),
            leaf=BlockSpec(
                block_size_values=TOKENS_PER_CTA_VALUES,
                num_warps_values=NUM_WARPS_VALUES,
            ),
        ),
        "pdl_max_tokens": ThresholdSpec(
            min_limit=0,
            candidate_limits=PDL_CANDIDATE_TOKENS,
            extra_check=_check_pdl_target,
        ),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and hardware-capability invariants for an NVIDIA table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"pdl_max_tokens"})
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "NUM_WARPS_VALUES",
    "PDL_CANDIDATE_TOKENS",
    "SCHEMA",
    "TOKENS_PER_CTA_VALUES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "resolve_arch_tuning",
    "validate_tuning",
]
