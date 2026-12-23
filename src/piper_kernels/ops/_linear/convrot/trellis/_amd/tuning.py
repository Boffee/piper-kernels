"""AMD gfx1200/gfx1201 ConvRot Trellis linear tuning schema, invariants, and JSON loader.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

VENDOR_STAGES: frozenset[str] = frozenset()

_VALID_BLOCK_SIZES = (16, 32, 64, 128, 256)
_RDNA4_LDS_CAP_BYTES = 65_536
_VALID_WMMA_WARP_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {(4, 1), (4, 2), (8, 1), (8, 2), (8, 4), (16, 4), (16, 8), (32, 8), (32, 16)}
)
_MULTIWARP_LDS_MIN_BPR = 3
_MULTIWARP_SPLITK_WARPS: tuple[int, ...] = (2, 4, 8, 16)
_MULTIWARP_SPLITK_BPW: tuple[int, ...] = (2, 3, 4)

# Shared RDNA4 GEMV/GEMM kernel ABI limits imported by planner and autotuner.
GEMV_MULTIWARP_MAX_ROWS = 8
# Split-K partial-buffer overhead outweighs gains at block_m >= 64 on 32-WGP RDNA4;
# narrow-N M=48..128 still uses Split-K via the 32x32 palette tile.
GEMM_SPLITK_MAX_BLOCK_M = 32


@dataclass(frozen=True, slots=True)
class AmdGemvMaxRowsRule:
    """First-match rule narrowing the AMD W8A8 GEMV vs WMMA GEMM batch crossover."""

    block_size: int
    max_rows: int
    max_in_features: int | None = None
    min_out_features: int = 0


@dataclass(frozen=True, slots=True)
class AmdGemvSplitkConfig:
    """Intra-CTA Split-K multi-warp GEMV leaf (``bs=256, M<=8``, single-projection)."""

    warps_k: int


@dataclass(frozen=True, slots=True)
class AmdGemvLdsConfig:
    """LDS-cached ``x_q`` multi-warp GEMV leaf (``bs=256, M<=8``, single & multi-proj)."""

    num_warps: int
    rows_per_warp: int = 1


@dataclass(frozen=True, slots=True)
class AmdGemvWaveConfig:
    """Single-warp wave32 ``v_dot4`` GEMV leaf (universal fallback, ``bs!=256``, ``bpr<3``)."""

    unroll_k: int = 2
    max_split_k: int = 8


type AmdGemvConfig = AmdGemvSplitkConfig | AmdGemvLdsConfig | AmdGemvWaveConfig

TAG_TYPES: Mapping[str, type] = MappingProxyType(
    {
        "splitk": AmdGemvSplitkConfig,
        "lds": AmdGemvLdsConfig,
        "wave": AmdGemvWaveConfig,
    }
)


@dataclass(frozen=True, slots=True)
class AmdGemvRule:
    """First-match workload rule selecting the prepared AMD W8A8 GEMV kernel & knobs."""

    cfg: AmdGemvConfig
    block_size: int | None = None
    max_rows: int | None = None
    max_n_per_sm: int | None = None
    max_in_features: int | None = None


@dataclass(frozen=True, slots=True)
class AmdGemvTuning:
    """Static parameters, crossover boundaries, and kernel rule table for AMD W8A8 GEMV."""

    rules: tuple[AmdGemvRule, ...]
    boundaries: tuple[AmdGemvMaxRowsRule, ...] = ()
    max_rows: int = 8
    wave_grid_pad_offset: int = 256
    wide_m_max_pad_n: int = 4352


@dataclass(frozen=True, slots=True)
class AmdGemmTileConfig:
    """Static tile leaf in the AMD LDS W8A8 WMMA GEMM palette."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int
    num_stages: int = 1
    cta_cost: float = 1.0


@dataclass(frozen=True, slots=True)
class AmdGemmTuning:
    """Per-GPU parameters and tile palette for AMD LDS W8A8 WMMA GEMM."""

    tiles: tuple[AmdGemmTileConfig, ...]
    use_int8_accumulator_seed: bool = False
    max_rows: int = 512


@dataclass(frozen=True, slots=True)
class AmdScratchTuning:
    """Static scratch-decode cache budget for AMD Infinity Cache sizing."""

    default_bytes: int
    large_bytes: int
    large_min_rows: int | None = None
    large_min_in_features: int = 0


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD tuning table for ConvRot Trellis linear."""

    gemv: AmdGemvTuning
    gemm: AmdGemmTuning
    scratch: AmdScratchTuning


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def resolve_splitk_warps(blocks_per_row: int, target_warps_k: int) -> int:
    """Return closest legal ``warps_k`` (preferring static exact divisors, ``<= target``)."""
    legal = [
        wk
        for wk in _MULTIWARP_SPLITK_WARPS
        if blocks_per_row % wk == 0 and (blocks_per_row // wk) in _MULTIWARP_SPLITK_BPW
    ]
    if not legal:
        legal = [wk for wk in _MULTIWARP_SPLITK_WARPS if blocks_per_row >= 2 * wk]
    if not legal:
        return 0
    le = [wk for wk in legal if wk <= target_warps_k]
    return le[-1] if le else legal[0]


def resolve_splitk_bpw(blocks_per_row: int, warps_k: int) -> int:
    """Return static ``bpw_k`` in ``(2, 3, 4)`` when exact, else ``0`` for the general K-loop."""
    if warps_k > 0 and blocks_per_row % warps_k == 0:
        bpw = blocks_per_row // warps_k
        if bpw in _MULTIWARP_SPLITK_BPW:
            return bpw
    return 0


def resolve_lds_tile_b(blocks_per_row: int, rows: int) -> int:
    """Return K-tile width: ``0`` for whole-``x_q`` LDS (``<= 32 KiB``), else ``16`` or ``32``."""
    if blocks_per_row <= 16 or (blocks_per_row <= 32 and rows <= 4):
        return 0
    return 32 if rows == 1 else 16


def clamp_lds_warps(blocks_per_row: int, num_warps: int) -> int:
    """Clamp LDS GEMV ``num_warps`` to the padded ``smem_bpr`` row dimension."""
    smem_bpr = (
        4
        if blocks_per_row <= 4
        else (8 if blocks_per_row <= 8 else (16 if blocks_per_row <= 16 else 32))
    )
    return min(num_warps, smem_bpr)


def _validate_gemv(gv: AmdGemvTuning, label: str) -> None:
    if (
        not 1 <= gv.max_rows <= 8
        or gv.wave_grid_pad_offset < 0
        or gv.wide_m_max_pad_n < 0
        or not gv.rules
    ):
        raise ValueError(f"{label}: invalid gemv bounds or empty rules: {gv}")
    for b_rule in gv.boundaries:
        if (
            b_rule.block_size not in _VALID_BLOCK_SIZES
            or not 1 <= b_rule.max_rows <= gv.max_rows
            or b_rule.min_out_features < 0
            or (b_rule.max_in_features is not None and b_rule.max_in_features <= 0)
        ):
            raise ValueError(f"{label}: gemv.boundaries entry out of bounds: {b_rule}")

    for rule in gv.rules:
        if (
            (rule.block_size is not None and rule.block_size not in _VALID_BLOCK_SIZES)
            or (rule.max_rows is not None and not 1 <= rule.max_rows <= gv.max_rows)
            or (rule.max_n_per_sm is not None and rule.max_n_per_sm <= 0)
            or (rule.max_in_features is not None and rule.max_in_features <= 0)
        ):
            raise ValueError(f"{label}: invalid AmdGemvRule bounds: {rule}")
        cfg = rule.cfg
        if isinstance(cfg, AmdGemvSplitkConfig):
            if (
                cfg.warps_k not in _MULTIWARP_SPLITK_WARPS
                or rule.block_size != 256
                or rule.max_rows is None
                or rule.max_rows > GEMV_MULTIWARP_MAX_ROWS
            ):
                raise ValueError(f"{label}: invalid AmdGemvSplitkConfig rule: {rule}")
        elif isinstance(cfg, AmdGemvLdsConfig):
            if (
                cfg.num_warps not in (4, 8, 16)
                or cfg.rows_per_warp not in (1, 2, 4)
                or rule.block_size != 256
                or rule.max_rows is None
                or rule.max_rows > GEMV_MULTIWARP_MAX_ROWS
                or (
                    rule.max_rows > 4
                    and (rule.max_in_features is None or rule.max_in_features > 4096)
                )
            ):
                raise ValueError(f"{label}: invalid AmdGemvLdsConfig rule: {rule}")
        elif cfg.unroll_k not in (1, 2, 4) or cfg.max_split_k not in (1, 2, 4, 8):
            raise ValueError(f"{label}: invalid AmdGemvWaveConfig rule: {rule}")
    last_gv = gv.rules[-1]
    if (
        not isinstance(last_gv.cfg, AmdGemvWaveConfig)
        or last_gv.block_size is not None
        or last_gv.max_rows is not None
        or last_gv.max_n_per_sm is not None
        or last_gv.max_in_features is not None
    ):
        raise ValueError(f"{label}: gemv.rules must end with an unconditional wave catch-all rule")


def gemm_tile_block_k(tile: AmdGemmTileConfig, block_size: int) -> int:
    """Derive ``block_k`` mechanically from ``block_size`` and the 64 KiB RDNA4 LDS cap."""
    if (
        block_size in (128, 256)
        and tile.num_stages * (tile.block_m + tile.block_n) * 128 <= _RDNA4_LDS_CAP_BYTES
    ):
        return 128
    return 64


def _validate_gemm(gm: AmdGemmTuning, *, gemv_max_rows: int, label: str) -> None:
    if gm.max_rows <= gemv_max_rows or not gm.tiles:
        raise ValueError(f"{label}: invalid gemm bounds or empty tiles: {gm}")
    seen_shapes: set[tuple[int, int]] = set()
    for tile in gm.tiles:
        shape = (tile.block_m, tile.block_n)
        lds_bytes_64 = tile.num_stages * (tile.block_m + tile.block_n) * 64
        if (
            shape in seen_shapes
            or not _is_power_of_2(tile.block_m)
            or not _is_power_of_2(tile.block_n)
            or (tile.num_warps, tile.warps_m) not in _VALID_WMMA_WARP_SHAPES
            or tile.block_m < 16 * tile.warps_m
            or tile.block_n < max(16 * (tile.num_warps // tile.warps_m), 4 * tile.num_warps)
            or tile.num_stages not in (1, 2)
            or lds_bytes_64 > _RDNA4_LDS_CAP_BYTES
            or (gemm_tile_block_k(tile, 256) == 64 and tile.num_stages > 1)
            or isinstance(tile.cta_cost, bool)
            or not (0.0 < tile.cta_cost < float("inf"))
        ):
            raise ValueError(f"{label}: invalid AmdGemmTileConfig {tile}")
        seen_shapes.add(shape)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and table-completeness invariants for an AMD tuning table."""
    label = arch or "amd"
    _validate_gemv(tuning.gemv, label)
    _validate_gemm(tuning.gemm, gemv_max_rows=tuning.gemv.max_rows, label=label)
    sc = tuning.scratch
    if (
        sc.default_bytes <= 0
        or sc.large_bytes < sc.default_bytes
        or sc.large_min_in_features < 0
        or (sc.large_min_rows is not None and sc.large_min_rows <= 0)
    ):
        raise ValueError(f"{label}: invalid scratch budget {sc}")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(
    TUNING_DATA_PATH, AmdArchTuning, tag_types=TAG_TYPES
)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


def match_gemv_max_rows(
    tuning: AmdArchTuning,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
) -> int:
    """Resolve the AMD W8A8 GEMV vs WMMA GEMM batch-size boundary."""
    for rule in tuning.gemv.boundaries:
        if (
            rule.block_size == block_size
            and out_features >= rule.min_out_features
            and (rule.max_in_features is None or in_features <= rule.max_in_features)
        ):
            return rule.max_rows
    return tuning.gemv.max_rows


def _gemv_cfg_eligible(
    cfg: AmdGemvConfig,
    *,
    block_size: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    allow_splitk: bool,
    allow_lds: bool,
) -> bool:
    if isinstance(cfg, AmdGemvSplitkConfig):
        return (
            allow_splitk
            and block_size == 256
            and 1 <= rows <= GEMV_MULTIWARP_MAX_ROWS
            and out_features >= 1
            and resolve_splitk_warps(blocks_per_row, cfg.warps_k) > 0
        )
    if isinstance(cfg, AmdGemvLdsConfig):
        return (
            allow_lds
            and block_size == 256
            and 1 <= rows <= GEMV_MULTIWARP_MAX_ROWS
            and out_features >= 1
            and blocks_per_row >= _MULTIWARP_LDS_MIN_BPR
            and (rows <= 4 or blocks_per_row <= 16)
        )
    return True


def match_gemv_config(
    tuning: AmdArchTuning,
    *,
    block_size: int,
    rows: int,
    out_features: int,
    in_features: int,
    num_sms: int,
    allow_splitk: bool = True,
    allow_lds: bool = True,
) -> AmdGemvConfig:
    """Match the first ABI-eligible AMD prepared W8A8 GEMV config for a workload."""
    sms = max(1, num_sms)
    blocks_per_row = in_features // block_size if block_size > 0 else 0
    for rule in tuning.gemv.rules:
        if (
            (rule.block_size is None or rule.block_size == block_size)
            and (rule.max_rows is None or rows <= rule.max_rows)
            and (rule.max_n_per_sm is None or out_features <= rule.max_n_per_sm * sms)
            and (rule.max_in_features is None or in_features <= rule.max_in_features)
            and _gemv_cfg_eligible(
                rule.cfg,
                block_size=block_size,
                rows=rows,
                out_features=out_features,
                blocks_per_row=blocks_per_row,
                allow_splitk=allow_splitk,
                allow_lds=allow_lds,
            )
        ):
            return rule.cfg
    return tuning.gemv.rules[-1].cfg


__all__ = [
    "ARCH_TUNINGS",
    "GEMM_SPLITK_MAX_BLOCK_M",
    "GEMV_MULTIWARP_MAX_ROWS",
    "TAG_TYPES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdGemmTileConfig",
    "AmdGemmTuning",
    "AmdGemvConfig",
    "AmdGemvLdsConfig",
    "AmdGemvMaxRowsRule",
    "AmdGemvRule",
    "AmdGemvSplitkConfig",
    "AmdGemvTuning",
    "AmdGemvWaveConfig",
    "AmdScratchTuning",
    "clamp_lds_warps",
    "gemm_tile_block_k",
    "match_gemv_config",
    "match_gemv_max_rows",
    "resolve_arch_tuning",
    "resolve_lds_tile_b",
    "resolve_splitk_bpw",
    "resolve_splitk_warps",
    "validate_tuning",
]
