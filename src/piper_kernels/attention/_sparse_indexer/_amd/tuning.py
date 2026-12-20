"""AMD RDNA4 tuning schema, invariants, and JSON loader for ``sparse_indexer``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    RADIX_BLOCK_N_VALUES,
    SCORE_BLOCK_K_VALUES,
    SCORE_STAGE_VALUES,
    WARP_COUNTS,
    next_power_of_2,
    resolve_parallel_cand_cap,
    resolve_qh_tiling,
    resolve_score_block_d,
    resolve_single_cta_block_n,
    resolve_single_cta_cand_cap,
    validate_int_bounds,
    validate_int_choice,
)


@dataclass(frozen=True, slots=True)
class AmdScoreConfig:
    """AMD RDNA4 score kernel tiling, warp, pipelining, and L2 grid-order knobs."""

    block_k: int
    num_warps: int
    fp32_num_warps: int
    num_stages: int
    swap_grid_key_bytes_threshold: int


@dataclass(frozen=True, slots=True)
class AmdRadixConfig:
    """AMD RDNA4 radix top-k and CU-scaled fused decode score+hist schedule knobs.

    ``finalize_warps`` applies for ``top_k <= 512`` (``finalize_reg_cap=2048``); larger
    ``top_k > 512`` uses the fixed 16-warp ``finalize_reg_cap=4096`` zero-spill schedule.
    """

    parallel_max_rows: int
    block_n: int
    row1_max_splits: int
    fused_med_max_splits: int
    fused_max_cu_splits: int
    fused_long_block_k: int
    hist_warps: int
    filter_warps: int
    finalize_warps: int
    single_cta_warps: int


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for ``sparse_indexer``."""

    score: AmdScoreConfig
    radix: AmdRadixConfig


def _validate_score_config(cfg: AmdScoreConfig, *, label: str) -> None:
    validate_int_choice(cfg.block_k, SCORE_BLOCK_K_VALUES, label=label, field_name="block_k")
    for field_name, val in (("num_warps", cfg.num_warps), ("fp32_num_warps", cfg.fp32_num_warps)):
        validate_int_choice(val, WARP_COUNTS, label=label, field_name=field_name)
    validate_int_choice(cfg.num_stages, SCORE_STAGE_VALUES, label=label, field_name="num_stages")
    validate_int_bounds(
        cfg.swap_grid_key_bytes_threshold,
        minimum=0,
        label=label,
        field_name="swap_grid_key_bytes_threshold",
    )


def _validate_radix_config(cfg: AmdRadixConfig, *, label: str) -> None:
    validate_int_bounds(
        cfg.parallel_max_rows, minimum=1, maximum=64, label=label, field_name="parallel_max_rows"
    )
    validate_int_choice(cfg.block_n, RADIX_BLOCK_N_VALUES, label=label, field_name="block_n")
    validate_int_bounds(
        cfg.row1_max_splits, minimum=2, maximum=128, label=label, field_name="row1_max_splits"
    )
    validate_int_bounds(
        cfg.fused_max_cu_splits,
        minimum=1,
        maximum=128,
        label=label,
        field_name="fused_max_cu_splits",
    )
    validate_int_bounds(
        cfg.fused_med_max_splits,
        minimum=1,
        maximum=cfg.fused_max_cu_splits,
        label=label,
        field_name="fused_med_max_splits",
    )
    validate_int_choice(
        cfg.fused_long_block_k, SCORE_BLOCK_K_VALUES, label=label, field_name="fused_long_block_k"
    )
    for field_name, val in (
        ("hist_warps", cfg.hist_warps),
        ("filter_warps", cfg.filter_warps),
        ("finalize_warps", cfg.finalize_warps),
        ("single_cta_warps", cfg.single_cta_warps),
    ):
        validate_int_choice(val, WARP_COUNTS, label=label, field_name=field_name)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an AMD RDNA4 ``sparse_indexer`` tuning table."""
    if arch is not None and arch not in SUPPORTED_AMD_ARCHITECTURES:
        raise ValueError(f"Unsupported AMD architecture {arch!r}")
    label = arch or "amd"
    _validate_score_config(tuning.score, label=f"{label}.score")
    _validate_radix_config(tuning.radix, label=f"{label}.radix")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdRadixConfig",
    "AmdScoreConfig",
    "next_power_of_2",
    "resolve_arch_tuning",
    "resolve_parallel_cand_cap",
    "resolve_qh_tiling",
    "resolve_score_block_d",
    "resolve_single_cta_block_n",
    "resolve_single_cta_cand_cap",
    "validate_tuning",
]
