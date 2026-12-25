"""NVIDIA SM8x/SM12x V2 closed-vocabulary tuning schema and loader for ``sparse_indexer``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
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
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA V2 tuning table for ``sparse_indexer``."""

    score: TraitTable[TileConfig]
    score_hist: TraitTable[BlockConfig]
    radix_scan: BlockConfig
    radix_finalize: TraitTable[BlockConfig]


def _check_score_entry(key: tuple[TraitValue, ...], cfg: LeafConfig, _arch: str | None) -> None:
    assert isinstance(cfg, TileConfig)
    (dtype_key,) = key
    if dtype_key == "int8":
        if cfg.block_k != 64:
            raise ValueError(f"score[int8] requires block_k=64 for INT8 MMA, got {cfg.block_k}")
    elif dtype_key == "float32":
        if cfg.block_n != 64 or cfg.block_k != 32 or cfg.num_stages > 2:
            raise ValueError(
                "score[float32] requires block_n=64, block_k=32, num_stages<=2, "
                f"got {(cfg.block_n, cfg.block_k, cfg.num_stages)}"
            )
    elif cfg.block_k != 32:
        raise ValueError(f"score[{dtype_key}] requires block_k=32 on NVIDIA, got {cfg.block_k}")


def _check_score_hist_entry(
    key: tuple[TraitValue, ...], cfg: LeafConfig, _arch: str | None
) -> None:
    assert isinstance(cfg, BlockConfig)
    (head_dim,) = key
    if head_dim == 256 and cfg.num_stages > 1:
        raise ValueError(
            f"score_hist[head_dim=256] (4-chunk Q) requires num_stages=1, got {cfg.num_stages}"
        )


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "score": TraitTableSpec(
            traits=("dtype",),
            keys=tuple((dt,) for dt in SCORE_DTYPES),
            leaf=TileSpec(
                block_m_values=(64,),
                block_n_values=(64, 128),
                block_k_values=(32, 64),
                num_warps_values=(4, 8),
                num_stages_values=(2, 3),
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
                block_size_values=(1024, 2048),
                num_warps_values=(4, 8),
            ),
        ),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an NVIDIA ``sparse_indexer`` tuning table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


def target_supports_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` enables hardware PDL overlap across indexer stages.

    Lives in ``tuning.py`` (not ``backend.py``) to satisfy the role-purity boundary keeping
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
