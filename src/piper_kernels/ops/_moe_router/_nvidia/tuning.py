"""NVIDIA tuning schema, invariants, and JSON loader for ``moe_router``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    ROUTER_WARP_COUNTS,
    TopKConfig,
    compute_split_k,
    fits_triton_topk,
    next_pow2,
    resolve_simt_dims,
    resolve_topk_dims,
    validate_topk_config,
)


@dataclass(frozen=True, slots=True)
class NvidiaTcConfig:
    """NVIDIA Stage-1 Split-K Tensor Core routing schedule knobs."""

    min_rows_routed: int
    min_rows_shared_gate: int
    max_rows: int
    block_m: int
    ctas_per_sm: int
    num_warps: int
    max_stages: int
    large_block_m: int = 16


@dataclass(frozen=True, slots=True)
class NvidiaSimtConfig:
    """NVIDIA Stage-1 Split-K SIMT routing schedule knobs."""

    max_rows: int
    ctas_per_sm: int
    num_warps: int
    multi_row_512_max_bm: int
    fused_max_rows: int = 1


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ``moe_router``."""

    use_pdl: bool
    tc: NvidiaTcConfig
    simt: NvidiaSimtConfig
    topk: TopKConfig


def _validate_tc_config(cfg: NvidiaTcConfig, *, label: str) -> None:
    if type(cfg.min_rows_routed) is not int or cfg.min_rows_routed < 2:
        raise ValueError(f"{label}: min_rows_routed must be an int >= 2, got {cfg.min_rows_routed}")
    if type(cfg.min_rows_shared_gate) is not int or cfg.min_rows_shared_gate < cfg.min_rows_routed:
        raise ValueError(
            f"{label}: min_rows_shared_gate must be >= min_rows_routed "
            f"({cfg.min_rows_routed}), got {cfg.min_rows_shared_gate}"
        )
    if type(cfg.max_rows) is not int or not (cfg.min_rows_shared_gate <= cfg.max_rows <= 256):
        raise ValueError(
            f"{label}: max_rows must be in [{cfg.min_rows_shared_gate}, 256], got {cfg.max_rows}"
        )
    if type(cfg.block_m) is not int or cfg.block_m not in (16, 32, 64):
        raise ValueError(f"{label}: block_m must be in (16, 32, 64), got {cfg.block_m!r}")
    if type(cfg.large_block_m) is not int or cfg.large_block_m not in (16, 32, 64):
        raise ValueError(
            f"{label}: large_block_m must be in (16, 32, 64), got {cfg.large_block_m!r}"
        )
    if cfg.large_block_m < cfg.block_m:
        raise ValueError(
            f"{label}: large_block_m ({cfg.large_block_m}) must be >= block_m ({cfg.block_m})"
        )
    if type(cfg.ctas_per_sm) is not int or not (1 <= cfg.ctas_per_sm <= 32):
        raise ValueError(f"{label}: ctas_per_sm must be in [1, 32], got {cfg.ctas_per_sm!r}")
    if type(cfg.num_warps) is not int or cfg.num_warps not in ROUTER_WARP_COUNTS:
        raise ValueError(
            f"{label}: num_warps must be in {ROUTER_WARP_COUNTS}, got {cfg.num_warps!r}"
        )
    if type(cfg.max_stages) is not int or not (1 <= cfg.max_stages <= 4):
        raise ValueError(f"{label}: max_stages must be in [1, 4], got {cfg.max_stages!r}")


def _validate_simt_config(cfg: NvidiaSimtConfig, *, label: str) -> None:
    if type(cfg.max_rows) is not int or not (1 <= cfg.max_rows <= 256):
        raise ValueError(f"{label}: max_rows must be in [1, 256], got {cfg.max_rows!r}")
    if type(cfg.ctas_per_sm) is not int or not (1 <= cfg.ctas_per_sm <= 32):
        raise ValueError(f"{label}: ctas_per_sm must be in [1, 32], got {cfg.ctas_per_sm!r}")
    if type(cfg.num_warps) is not int or cfg.num_warps not in ROUTER_WARP_COUNTS:
        raise ValueError(
            f"{label}: num_warps must be in {ROUTER_WARP_COUNTS}, got {cfg.num_warps!r}"
        )
    if type(cfg.multi_row_512_max_bm) is not int or cfg.multi_row_512_max_bm not in (
        0,
        2,
        4,
        8,
        16,
    ):
        raise ValueError(
            f"{label}: multi_row_512_max_bm must be in (0, 2, 4, 8, 16), "
            f"got {cfg.multi_row_512_max_bm!r}"
        )
    if type(cfg.fused_max_rows) is not int or cfg.fused_max_rows not in (1, 2, 4, 8):
        raise ValueError(
            f"{label}: fused_max_rows must be in (1, 2, 4, 8), got {cfg.fused_max_rows!r}"
        )


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and hardware-capability invariants for an NVIDIA router table."""
    if arch is not None and arch not in SUPPORTED_NVIDIA_ARCHITECTURES:
        raise ValueError(f"Unsupported NVIDIA architecture {arch!r}")
    label = arch or "nvidia"
    if not isinstance(tuning.use_pdl, bool):
        raise ValueError(f"{label}: use_pdl must be a bool, got {tuning.use_pdl!r}")
    if arch is not None and tuning.use_pdl and not AcceleratorTarget("cuda", arch).supports_pdl:
        raise ValueError(f"{label}: use_pdl=True requires hardware PDL support")
    _validate_tc_config(tuning.tc, label=f"{label}.tc")
    _validate_simt_config(tuning.simt, label=f"{label}.simt")
    validate_topk_config(tuning.topk, label=f"{label}.topk")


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
    "NvidiaSimtConfig",
    "NvidiaTcConfig",
    "TopKConfig",
    "compute_split_k",
    "fits_triton_topk",
    "next_pow2",
    "resolve_arch_tuning",
    "resolve_simt_dims",
    "resolve_topk_dims",
    "validate_tuning",
]
