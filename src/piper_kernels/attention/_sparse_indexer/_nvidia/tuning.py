"""NVIDIA tuning schema, invariants, and JSON loader for ``sparse_indexer``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    RADIX_BLOCK_N_VALUES,
    SCORE_BLOCK_K_VALUES,
    SCORE_STAGE_VALUES,
    WARP_COUNTS,
    floor_power_of_2,
    next_power_of_2,
    resolve_parallel_cand_cap,
    resolve_qh_tiling,
    resolve_score_block_d,
    resolve_single_cta_block_n,
    resolve_single_cta_cand_cap,
    resolve_single_cta_warps,
    validate_int_bounds,
    validate_int_choice,
)

_H64_Q_SUBS_VALUES: tuple[int, ...] = (1, 2, 4, 8, 16)
_H4_Q_SUBS_VALUES: tuple[int, ...] = (1, 2, 4)
_H16_BLOCK_Q_VALUES: tuple[int, ...] = (4, 8)
_SINGLE_TILE_MAX_K_VALUES: tuple[int, ...] = (4096, 8192)
_HIST_BITS_VALUES: tuple[int, ...] = (10, 11)


@dataclass(frozen=True, slots=True)
class NvidiaScoreConfig:
    """NVIDIA score kernel tiling, K-reuse, warp, and pipelining knobs."""

    single_h_block_k: int
    single_h_num_stages: int
    h32_prefill_warps: int
    int8_h64_max_q_subs: int
    int8_h4_q_subs: int
    int8_h16_prefill_block_q: int


@dataclass(frozen=True, slots=True)
class NvidiaRadixConfig:
    """NVIDIA radix top-k and fused decode score+hist schedule knobs."""

    small_rows_single_tile_max_k: int
    small_rows_block_n: int
    split_ctas_per_sm: int
    fused_wave_mult: int
    fused_score_hist_block_k: int
    hist_warps: int
    small_rows_filter_warps: int
    finalize_warps_large: int
    hist_bits_large_topk: int


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ``sparse_indexer``."""

    use_pdl: bool
    score: NvidiaScoreConfig
    radix: NvidiaRadixConfig


def _validate_score_config(cfg: NvidiaScoreConfig, *, label: str) -> None:
    validate_int_choice(
        cfg.single_h_block_k, SCORE_BLOCK_K_VALUES, label=label, field_name="single_h_block_k"
    )
    validate_int_choice(
        cfg.single_h_num_stages, SCORE_STAGE_VALUES, label=label, field_name="single_h_num_stages"
    )
    validate_int_choice(
        cfg.h32_prefill_warps, WARP_COUNTS, label=label, field_name="h32_prefill_warps"
    )
    validate_int_choice(
        cfg.int8_h64_max_q_subs, _H64_Q_SUBS_VALUES, label=label, field_name="int8_h64_max_q_subs"
    )
    validate_int_choice(
        cfg.int8_h4_q_subs, _H4_Q_SUBS_VALUES, label=label, field_name="int8_h4_q_subs"
    )
    validate_int_choice(
        cfg.int8_h16_prefill_block_q,
        _H16_BLOCK_Q_VALUES,
        label=label,
        field_name="int8_h16_prefill_block_q",
    )


def _validate_radix_config(cfg: NvidiaRadixConfig, *, label: str) -> None:
    validate_int_choice(
        cfg.small_rows_single_tile_max_k,
        _SINGLE_TILE_MAX_K_VALUES,
        label=label,
        field_name="small_rows_single_tile_max_k",
    )
    validate_int_choice(
        cfg.small_rows_block_n, RADIX_BLOCK_N_VALUES, label=label, field_name="small_rows_block_n"
    )
    validate_int_bounds(
        cfg.split_ctas_per_sm, minimum=1, maximum=32, label=label, field_name="split_ctas_per_sm"
    )
    validate_int_bounds(
        cfg.fused_wave_mult, minimum=1, maximum=16, label=label, field_name="fused_wave_mult"
    )
    validate_int_choice(
        cfg.fused_score_hist_block_k,
        SCORE_BLOCK_K_VALUES,
        label=label,
        field_name="fused_score_hist_block_k",
    )
    for field_name, val in (
        ("hist_warps", cfg.hist_warps),
        ("small_rows_filter_warps", cfg.small_rows_filter_warps),
        ("finalize_warps_large", cfg.finalize_warps_large),
    ):
        validate_int_choice(val, WARP_COUNTS, label=label, field_name=field_name)
    validate_int_choice(
        cfg.hist_bits_large_topk,
        _HIST_BITS_VALUES,
        label=label,
        field_name="hist_bits_large_topk",
    )


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and hardware-capability invariants for an NVIDIA tuning table."""
    if arch is not None and arch not in SUPPORTED_NVIDIA_ARCHITECTURES:
        raise ValueError(f"Unsupported NVIDIA architecture {arch!r}")
    label = arch or "nvidia"
    if not isinstance(tuning.use_pdl, bool):
        raise ValueError(f"{label}: use_pdl must be a bool, got {tuning.use_pdl!r}")
    if arch is not None and tuning.use_pdl and not AcceleratorTarget("cuda", arch).supports_pdl:
        raise ValueError(f"{label}: use_pdl=True requires hardware PDL support")
    _validate_score_config(tuning.score, label=f"{label}.score")
    _validate_radix_config(tuning.radix, label=f"{label}.radix")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"use_pdl"})
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaRadixConfig",
    "NvidiaScoreConfig",
    "floor_power_of_2",
    "next_power_of_2",
    "resolve_arch_tuning",
    "resolve_parallel_cand_cap",
    "resolve_qh_tiling",
    "resolve_score_block_d",
    "resolve_single_cta_block_n",
    "resolve_single_cta_cand_cap",
    "resolve_single_cta_warps",
    "validate_tuning",
]
