"""AMD RDNA4 V2 closed-vocabulary tuning schema and loader for ``sparse_indexer``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    BlockSpec,
    LeafConfig,
    TileConfig,
    TileSpec,
    TraitTable,
    TraitTableSpec,
    TraitValue,
    TuningSchema,
)

from ..contracts import RADIX_FINALIZE_REG_CAPS, SCORE_DTYPES, SCORE_HIST_HEAD_DIMS


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 V2 tuning table for ``sparse_indexer``."""

    score: TraitTable[TileConfig]
    score_hist: TraitTable[BlockConfig]
    radix_scan: BlockConfig
    radix_finalize: TraitTable[BlockConfig]


def _check_score_entry(key: tuple[TraitValue, ...], cfg: LeafConfig, _arch: str | None) -> None:
    assert isinstance(cfg, TileConfig)
    (dtype_key,) = key
    if dtype_key == "float32":
        if cfg.block_k != 32:
            raise ValueError(f"score[float32] requires block_k=32 on RDNA4, got {cfg.block_k}")
    elif cfg.block_k != 64:
        raise ValueError(f"score[{dtype_key}] requires block_k=64 on RDNA4, got {cfg.block_k}")


def _check_score_hist_entry(
    key: tuple[TraitValue, ...], cfg: LeafConfig, _arch: str | None
) -> None:
    assert isinstance(cfg, BlockConfig)
    (head_dim,) = key
    if head_dim == 256 and cfg.num_stages > 1:
        raise ValueError(
            f"score_hist[head_dim=256] (4-chunk Q) requires num_stages=1, got {cfg.num_stages}"
        )


def _check_finalize_entry(key: tuple[TraitValue, ...], cfg: LeafConfig, _arch: str | None) -> None:
    assert isinstance(cfg, BlockConfig)
    (reg_cap,) = key
    if reg_cap == 4096 and (cfg.block_size != 1024 or cfg.num_warps != 16):
        raise ValueError(
            "radix_finalize[block_size=4096] requires block_size=1024, num_warps=16 "
            f"for 0 VGPR/SGPR spills on RDNA4, got {(cfg.block_size, cfg.num_warps)}"
        )
    if reg_cap == 2048 and cfg.num_warps not in (4, 8):
        raise ValueError(
            f"radix_finalize[block_size=2048] requires num_warps in (4, 8), got {cfg.num_warps}"
        )


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
    stages={
        "score": TraitTableSpec(
            traits=("dtype",),
            keys=tuple((dt,) for dt in SCORE_DTYPES),
            leaf=TileSpec(
                block_m_values=(64,),
                block_n_values=(64, 128),
                block_k_values=(32, 64),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2),
            ),
            key_check=_check_score_entry,
        ),
        "score_hist": TraitTableSpec(
            traits=("head_dim",),
            keys=tuple((hd,) for hd in SCORE_HIST_HEAD_DIMS),
            leaf=BlockSpec(
                block_size_values=(64, 128),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2),
            ),
            key_check=_check_score_hist_entry,
        ),
        "radix_scan": BlockSpec(
            block_size_values=(1024, 2048),
            num_warps_values=(4, 8),
        ),
        "radix_finalize": TraitTableSpec(
            traits=("block_size",),
            keys=tuple((rc,) for rc in RADIX_FINALIZE_REG_CAPS),
            leaf=BlockSpec(
                block_size_values=(1024,),
                num_warps_values=(4, 8, 16),
            ),
            key_check=_check_finalize_entry,
        ),
    },
)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an AMD RDNA4 ``sparse_indexer`` table."""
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
