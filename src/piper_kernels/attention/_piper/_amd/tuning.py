"""AMD RDNA4 V2 closed-vocabulary tuning schema and loader for Sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    AcceleratorTarget,
    resolve_warp_size,
)
from piper_kernels._tuning import (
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
# sparse_piper_minmax_scores_kernel accumulates paired primary/auxiliary keys into
# (block_m, 2 * block_n) FP32 tiles.
MINMAX_MAX_ACCUM_VGPRS_PER_LANE = 32


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning profile for Sparse Piper Attention."""

    minmax_score: WaveSchedule[TileConfig]
    attention: TraitTable[WarpTileConfig]


def _check_amd_minmax_score(cfg: TileConfig, arch: str | None) -> None:
    warp_size = resolve_warp_size(AcceleratorTarget("hip", arch))
    accum_vgprs = (cfg.block_m * 2 * cfg.block_n) // (warp_size * cfg.num_warps)
    if accum_vgprs > MINMAX_MAX_ACCUM_VGPRS_PER_LANE:
        raise ValueError(
            f"{arch or 'amd'}.minmax_score tile {cfg.block_m}x{cfg.block_n}/{cfg.num_warps}w "
            f"needs {accum_vgprs} FP32 accumulator VGPRs/lane "
            f"(max {MINMAX_MAX_ACCUM_VGPRS_PER_LANE})"
        )


def _check_amd_attention_key(
    key: tuple[TraitValue, ...], cfg: WarpTileConfig, arch: str | None
) -> None:
    head_dim = int(key[0])
    if head_dim == 256 and cfg.block_n != TILE_ROWS:
        raise ValueError(
            f"{arch or 'amd'}.attention[head_dim=256]: paired K128 (block_n=128) is unsupported"
        )


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
    stages={
        "minmax_score": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=MINMAX_BLOCK_M_VALUES,
                block_n_values=MINMAX_BLOCK_N_VALUES,
                block_k_values=MINMAX_BLOCK_K_VALUES,
                num_warps_values=MINMAX_NUM_WARPS_VALUES,
                num_stages_values=MINMAX_NUM_STAGES_VALUES,
                extra_check=_check_amd_minmax_score,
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
                variant_values=("wgp", "cu"),
            ),
            key_check=_check_amd_attention_key,
        ),
    },
)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and hardware invariants for an AMD RDNA4 tuning table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "MINMAX_BLOCK_K_VALUES",
    "MINMAX_BLOCK_M_VALUES",
    "MINMAX_BLOCK_N_VALUES",
    "MINMAX_MAX_ACCUM_VGPRS_PER_LANE",
    "MINMAX_NUM_STAGES_VALUES",
    "MINMAX_NUM_WARPS_VALUES",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "resolve_arch_tuning",
    "validate_tuning",
]
