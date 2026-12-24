"""NVIDIA SM8x/SM12x V2 closed-vocabulary tuning schema and loader for ``moe_router``."""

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
    TileConfig,
    TileSpec,
    TuningSchema,
    WaveSchedule,
    WaveScheduleSpec,
)

# Minimum 4 warps (= 1024 elems/chunk) keeps single-pass 8-chunk warp32 ConvRot row prep
# active across all supported hidden sizes up to 8192 without a separate prep launch.
_ROUTER_WARPS: tuple[int, ...] = (4, 8)


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA V2 tuning table for ``moe_router``."""

    tc: WaveSchedule[TileConfig]
    simt: BlockConfig
    topk: BlockConfig
    tc_max_rows: DispatchThreshold
    simt_max_rows: DispatchThreshold
    fused_simt_max_rows: DispatchThreshold


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "tc": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=(16, 32, 64),
                block_n_values=(16, 32),
                block_k_values=(64, 128),
                num_warps_values=_ROUTER_WARPS,
                num_stages_values=(1, 2),
            )
        ),
        "simt": BlockSpec(block_size_values=(256, 512), num_warps_values=_ROUTER_WARPS),
        "topk": BlockSpec(block_size_values=(512, 1024), num_warps_values=_ROUTER_WARPS),
        "tc_max_rows": ThresholdSpec(
            min_limit=0, max_limit=256, candidate_limits=(32, 64, 128, 256)
        ),
        "simt_max_rows": ThresholdSpec(
            min_limit=0, max_limit=256, candidate_limits=(8, 16, 32, 64)
        ),
        "fused_simt_max_rows": ThresholdSpec(min_limit=1, max_limit=16, candidate_limits=(2, 4, 8)),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an NVIDIA ``moe_router`` table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


def target_supports_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` enables hardware PDL Stage-1 -> Stage-2 overlap.

    Lives in ``tuning.py`` (not ``backend.py``) to satisfy the role-purity boundary that keeps
    hardware capability predicates out of backend planners.
    """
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
