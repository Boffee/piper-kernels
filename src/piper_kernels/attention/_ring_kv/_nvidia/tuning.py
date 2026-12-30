"""NVIDIA SM8x/SM12x V2 closed-vocabulary tuning schema and loader for ``ring_kv_attention``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    BlockSpec,
    TileConfig,
    TileSpec,
    TraitTable,
    TraitTableSpec,
    TraitValue,
    TuningSchema,
    WaveSchedule,
    WaveScheduleSpec,
)

from ..contracts import (
    ATTN_BLOCK_M_VALUES,
    ATTN_KV_BLOCK_VALUES,
    ATTN_NUM_WARPS_VALUES,
    HEAD_DIMS,
    REDUCE_BLOCK_S_VALUES,
    REDUCE_NUM_WARPS_VALUES,
)

_NVIDIA_NUM_STAGES_VALUES: tuple[int, ...] = (1, 2, 3)


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA V2 tuning table for ``ring_kv_attention``."""

    attn_d64: WaveSchedule[TileConfig]
    attn_d128: WaveSchedule[TileConfig]
    attn_d256: WaveSchedule[TileConfig]
    reduce: TraitTable[BlockConfig]


def _attn_spec(head_dim: int) -> WaveScheduleSpec:
    return WaveScheduleSpec(
        tile=TileSpec(
            block_m_values=ATTN_BLOCK_M_VALUES,
            block_n_values=(head_dim,),
            block_k_values=ATTN_KV_BLOCK_VALUES,
            num_warps_values=ATTN_NUM_WARPS_VALUES,
            num_stages_values=_NVIDIA_NUM_STAGES_VALUES,
        )
    )


def _check_reduce_entry(key: tuple[TraitValue, ...], cfg: BlockConfig, _arch: str | None) -> None:
    if cfg.num_warps > cfg.block_size:
        raise ValueError(
            f"NVIDIA ring_kv reduce requires num_warps <= block_size (unreachable duplicate): {cfg}"
        )
    if key == (256,) and cfg.block_size > 8:
        raise ValueError(f"NVIDIA ring_kv reduce for head_dim=256 requires block_size <= 8: {cfg}")


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "attn_d64": _attn_spec(64),
        "attn_d128": _attn_spec(128),
        "attn_d256": _attn_spec(256),
        "reduce": TraitTableSpec(
            traits=("head_dim",),
            keys=tuple((d,) for d in HEAD_DIMS),
            leaf=BlockSpec(
                block_size_values=REDUCE_BLOCK_S_VALUES,
                num_warps_values=REDUCE_NUM_WARPS_VALUES,
            ),
            key_check=_check_reduce_entry,
        ),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an NVIDIA ``ring_kv_attention`` table."""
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
