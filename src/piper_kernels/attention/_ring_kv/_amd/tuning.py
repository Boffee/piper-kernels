"""AMD RDNA4 V2 closed-vocabulary tuning schema and loader for ``ring_kv_attention``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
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

_AMD_NUM_STAGES_VALUES: tuple[int, ...] = (1,)


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 V2 tuning table for ``ring_kv_attention``."""

    attn_d64: WaveSchedule[TileConfig]
    attn_d128: WaveSchedule[TileConfig]
    attn_d256: WaveSchedule[TileConfig]
    reduce: TraitTable[BlockConfig]


def _attn_spec(head_dim: int) -> WaveScheduleSpec:
    # RDNA4 VGPR budget caps zero-spill head_dim=256 tiles at block_m <= 32 (all block_m=64
    # candidates spill on pack-partials or unpack-partials).
    block_m_values = (16, 32) if head_dim == 256 else ATTN_BLOCK_M_VALUES
    return WaveScheduleSpec(
        tile=TileSpec(
            block_m_values=block_m_values,
            block_n_values=(head_dim,),
            block_k_values=ATTN_KV_BLOCK_VALUES,
            num_warps_values=ATTN_NUM_WARPS_VALUES,
            num_stages_values=_AMD_NUM_STAGES_VALUES,
        )
    )


def _check_reduce_entry(key: tuple[TraitValue, ...], cfg: BlockConfig, _arch: str | None) -> None:
    if cfg.num_warps > cfg.block_size:
        raise ValueError(
            f"AMD ring_kv reduce requires num_warps <= block_size (unreachable duplicate): {cfg}"
        )
    if key == (256,) and cfg.block_size > 8:
        raise ValueError(f"AMD ring_kv reduce for head_dim=256 requires block_size <= 8: {cfg}")


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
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


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an AMD RDNA4 ``ring_kv_attention`` table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "resolve_arch_tuning",
    "validate_tuning",
]
