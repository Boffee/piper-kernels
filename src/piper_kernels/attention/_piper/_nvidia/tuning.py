"""NVIDIA SM8x and SM12x V2 closed-vocabulary tuning schema and loader for Sparse Piper."""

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
    WarpTileConfig,
    WarpTileSpec,
    WaveSchedule,
    WaveScheduleSpec,
)

from ..contracts import SUPPORTED_HEAD_DIMS, TILE_ROWS

MINMAX_BLOCK_M_VALUES: tuple[int, ...] = (32, 64, 128)
MINMAX_BLOCK_N_VALUES: tuple[int, ...] = (32, 64)
MINMAX_BLOCK_K_VALUES: tuple[int, ...] = (16, 32)
MINMAX_NUM_WARPS_VALUES: tuple[int, ...] = (4, 8)
MINMAX_NUM_STAGES_VALUES: tuple[int, ...] = (1, 2)
PREP_BLOCK_SIZE_VALUES: tuple[int, ...] = (16, 32, 64)
PREP_NUM_WARPS_VALUES: tuple[int, ...] = (2, 4, 8)
_ATTENTION_MAXNREG_BY_DIM: Mapping[int, tuple[int | None, ...]] = {
    64: (None, 128, 168),
    128: (None, 192, 248),
    256: (None,),
}


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning profile for Sparse Piper Attention."""

    minmax_score: WaveSchedule[TileConfig]
    attention: TraitTable[WarpTileConfig]
    prep: TraitTable[BlockConfig]


def _check_nv_attention_key(
    key: tuple[TraitValue, ...], cfg: WarpTileConfig, arch: str | None
) -> None:
    head_dim = int(key[0])
    label = f"{arch or 'nvidia'}.attention[head_dim={head_dim}]"
    if head_dim == 256 and cfg.block_n != TILE_ROWS:
        raise ValueError(f"{label}: paired K128 (block_n=128) is unsupported for head_dim=256")
    allowed_regs = _ATTENTION_MAXNREG_BY_DIM[head_dim]
    if cfg.maxnreg not in allowed_regs:
        raise ValueError(
            f"{label}: maxnreg={cfg.maxnreg!r} must be in {allowed_regs!r} for head_dim={head_dim}"
        )


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "minmax_score": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=MINMAX_BLOCK_M_VALUES,
                block_n_values=MINMAX_BLOCK_N_VALUES,
                block_k_values=MINMAX_BLOCK_K_VALUES,
                num_warps_values=MINMAX_NUM_WARPS_VALUES,
                num_stages_values=MINMAX_NUM_STAGES_VALUES,
            ),
        ),
        "attention": TraitTableSpec(
            traits=("head_dim",),
            keys=tuple((d,) for d in SUPPORTED_HEAD_DIMS),
            leaf=WarpTileSpec(
                block_m_values=(TILE_ROWS,),
                block_n_values=(TILE_ROWS, 2 * TILE_ROWS),
                block_k_values=(TILE_ROWS,),
                warps_m_values=(4,),
                warps_n_values=(1,),
                num_stages_values=(1,),
                maxnreg_values=(None, 128, 168, 192, 248),
            ),
            key_check=_check_nv_attention_key,
        ),
        "prep": TraitTableSpec(
            traits=("head_dim",),
            keys=tuple((d,) for d in SUPPORTED_HEAD_DIMS),
            leaf=BlockSpec(
                block_size_values=PREP_BLOCK_SIZE_VALUES,
                num_warps_values=PREP_NUM_WARPS_VALUES,
            ),
        ),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and hardware-capability invariants for an NVIDIA tuning table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"prep"})
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "MINMAX_BLOCK_K_VALUES",
    "MINMAX_BLOCK_M_VALUES",
    "MINMAX_BLOCK_N_VALUES",
    "MINMAX_NUM_STAGES_VALUES",
    "MINMAX_NUM_WARPS_VALUES",
    "PREP_BLOCK_SIZE_VALUES",
    "PREP_NUM_WARPS_VALUES",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "resolve_arch_tuning",
    "validate_tuning",
]
