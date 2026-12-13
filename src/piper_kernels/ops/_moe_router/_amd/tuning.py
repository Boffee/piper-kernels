"""AMD RDNA4 tuning schema, invariants, and JSON loader for ``moe_router``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    ROUTER_WARP_COUNTS,
    TopKConfig,
    compute_split_k,
    fits_triton_topk,
    resolve_simt_dims,
    resolve_topk_dims,
    validate_topk_config,
)


@dataclass(frozen=True, slots=True)
class AmdTcConfig:
    """AMD RDNA4 Stage-1 Split-K WMMA routing schedule knobs."""

    max_rows: int
    block_m: int
    block_n: int
    block_k: int
    ctas_per_wgp: int
    num_warps: int
    max_stages: int


@dataclass(frozen=True, slots=True)
class AmdSimtConfig:
    """AMD RDNA4 Stage-1 Split-K SIMT routing schedule knobs."""

    max_rows: int
    ctas_per_wgp: int
    num_warps: int
    multi_row_max_block_k: int


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for ``moe_router``."""

    tc: AmdTcConfig
    simt: AmdSimtConfig
    topk: TopKConfig


def _validate_tc_config(cfg: AmdTcConfig, *, label: str) -> None:
    if type(cfg.max_rows) is not int or not (2 <= cfg.max_rows <= 256):
        raise ValueError(f"{label}: max_rows must be in [2, 256], got {cfg.max_rows!r}")
    if type(cfg.block_m) is not int or cfg.block_m not in (16, 32, 64):
        raise ValueError(f"{label}: block_m must be in (16, 32, 64), got {cfg.block_m!r}")
    if type(cfg.block_n) is not int or cfg.block_n not in (16, 32, 64):
        raise ValueError(f"{label}: block_n must be in (16, 32, 64), got {cfg.block_n!r}")
    if type(cfg.block_k) is not int or cfg.block_k not in (32, 64, 128):
        raise ValueError(f"{label}: block_k must be in (32, 64, 128), got {cfg.block_k!r}")
    if type(cfg.ctas_per_wgp) is not int or not (1 <= cfg.ctas_per_wgp <= 32):
        raise ValueError(f"{label}: ctas_per_wgp must be in [1, 32], got {cfg.ctas_per_wgp!r}")
    if type(cfg.num_warps) is not int or cfg.num_warps not in ROUTER_WARP_COUNTS:
        raise ValueError(
            f"{label}: num_warps must be in {ROUTER_WARP_COUNTS}, got {cfg.num_warps!r}"
        )
    if type(cfg.max_stages) is not int or not (1 <= cfg.max_stages <= 4):
        raise ValueError(f"{label}: max_stages must be in [1, 4], got {cfg.max_stages!r}")


def _validate_simt_config(cfg: AmdSimtConfig, *, label: str) -> None:
    if type(cfg.max_rows) is not int or not (1 <= cfg.max_rows <= 256):
        raise ValueError(f"{label}: max_rows must be in [1, 256], got {cfg.max_rows!r}")
    if type(cfg.ctas_per_wgp) is not int or not (1 <= cfg.ctas_per_wgp <= 32):
        raise ValueError(f"{label}: ctas_per_wgp must be in [1, 32], got {cfg.ctas_per_wgp!r}")
    if type(cfg.num_warps) is not int or cfg.num_warps not in ROUTER_WARP_COUNTS:
        raise ValueError(
            f"{label}: num_warps must be in {ROUTER_WARP_COUNTS}, got {cfg.num_warps!r}"
        )
    if type(cfg.multi_row_max_block_k) is not int or cfg.multi_row_max_block_k not in (
        128,
        256,
        512,
        1024,
    ):
        raise ValueError(
            f"{label}: multi_row_max_block_k must be in (128, 256, 512, 1024), "
            f"got {cfg.multi_row_max_block_k!r}"
        )


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical and ABI invariants for an AMD RDNA4 ``moe_router`` table."""
    if arch is not None and arch not in SUPPORTED_AMD_ARCHITECTURES:
        raise ValueError(f"Unsupported AMD architecture {arch!r}")
    label = arch or "amd"
    _validate_tc_config(tuning.tc, label=f"{label}.tc")
    _validate_simt_config(tuning.simt, label=f"{label}.simt")
    validate_topk_config(tuning.topk, label=f"{label}.topk")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdSimtConfig",
    "AmdTcConfig",
    "TopKConfig",
    "compute_split_k",
    "fits_triton_topk",
    "resolve_arch_tuning",
    "resolve_simt_dims",
    "resolve_topk_dims",
    "validate_tuning",
]
