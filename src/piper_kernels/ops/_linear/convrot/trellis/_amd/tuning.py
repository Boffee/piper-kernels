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

VENDOR_STAGES: frozenset[str] = frozenset({"gemv_fused"})

_VALID_BLOCK_SIZES = (16, 32, 64, 128, 256)
_RDNA4_LDS_CAP_BYTES = 65_536
_VALID_WMMA_WARP_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {(4, 1), (4, 2), (8, 1), (8, 2), (8, 4), (16, 4), (16, 8), (32, 8), (32, 16)}
)
_MULTIWARP_LDS_MIN_BPR = 3
_MULTIWARP_SPLITK_WARPS: tuple[int, ...] = (2, 4, 8, 16)
_MULTIWARP_SPLITK_BPW: tuple[int, ...] = (2, 3, 4)

# Shared RDNA4 GEMV kernel ABI limits imported by planner and autotuner.
GEMV_MULTIWARP_MAX_ROWS = 8
GEMV_FUSED_MAX_ROWS = 8
GEMV_FUSED_IN_FEATURES: tuple[int, ...] = (1024, 2048, 4096)
GEMV_FUSED_MAX_OUT_FEATURES = 16384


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
class AmdGemvFusedConfig:
    """Static leaf knobs for AMD single-launch fused ConvRot H4(256) + INT8 quant + GEMV."""

    num_warps: int
    rows_per_warp: int


@dataclass(frozen=True, slots=True)
class AmdGemvFusedRule:
    """First-match workload rule for AMD fused rotate+quant+Trellis GEMV."""

    in_features: int
    cfg: AmdGemvFusedConfig
    max_rows: int | None = None
    max_n_per_sm: int | None = None


@dataclass(frozen=True, slots=True)
class AmdGemvFusedTuning:
    """Rule table for AMD single-launch fused ConvRot + INT8 quant + Trellis GEMV."""

    rules: tuple[AmdGemvFusedRule, ...]


@dataclass(frozen=True, slots=True)
class AmdGemmTileConfig:
    """Static tile leaf knobs for AMD LDS W8A8 WMMA GEMM."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int
    block_k: int
    num_stages: int
    evict_b: bool
    group_m: int


@dataclass(frozen=True, slots=True)
class AmdGemmTileRule:
    """First-match tile rule for AMD LDS W8A8 WMMA GEMM."""

    cfg: AmdGemmTileConfig
    max_rows: int | None = None
    div128: bool | None = None
    max_out_features_lt: int | None = None


@dataclass(frozen=True, slots=True)
class AmdGemmTuning:
    """Static parameters and tile rule table for AMD LDS W8A8 WMMA GEMM."""

    rules: tuple[AmdGemmTileRule, ...]
    use_int8_accumulator_seed: bool = False
    max_rows: int = 512
    splitk_max_rows: int = 32
    splitk_min_in_features: int = 8192
    splitk_min_blocks_per_row: int = 8
    splitk_target_warps_per_sm: int = 16
    splitk_max: int = 4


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
    gemv_fused: AmdGemvFusedTuning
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


def _validate_gemv_fused(gf: AmdGemvFusedTuning, label: str) -> None:
    if not gf.rules:
        raise ValueError(f"{label}: gemv_fused.rules must not be empty")
    fused_catchalls: set[int] = set()
    for f_rule in gf.rules:
        f_cfg = f_rule.cfg
        if (
            f_rule.in_features not in GEMV_FUSED_IN_FEATURES
            or (f_rule.max_rows is not None and not 1 <= f_rule.max_rows <= GEMV_FUSED_MAX_ROWS)
            or (f_rule.max_n_per_sm is not None and f_rule.max_n_per_sm <= 0)
            or f_cfg.num_warps not in (16, 32)
            or f_cfg.rows_per_warp <= 0
        ):
            raise ValueError(f"{label}: invalid AmdGemvFusedRule {f_rule}")
        num_groups = f_rule.in_features // 256
        if f_cfg.num_warps % num_groups != 0:
            raise ValueError(f"{label}: gemv_fused num_warps not divisible by groups: {f_rule}")
        rows_parallel = f_cfg.num_warps // num_groups
        effective_m = GEMV_FUSED_MAX_ROWS if f_rule.max_rows is None else f_rule.max_rows
        max_passes = 2 if rows_parallel == 1 else 4
        if rows_parallel not in (1, 2, 4) or effective_m > max_passes * rows_parallel:
            raise ValueError(f"{label}: gemv_fused exceeds {max_passes}-pass ABI limit: {f_rule}")
        if f_rule.max_rows is None and f_rule.max_n_per_sm is None:
            fused_catchalls.add(f_rule.in_features)
    missing_fused = set(GEMV_FUSED_IN_FEATURES) - fused_catchalls
    if missing_fused:
        raise ValueError(
            f"{label}: gemv_fused.rules missing catch-all for in_features={sorted(missing_fused)}"
        )


def _validate_gemm(gm: AmdGemmTuning, *, gemv_max_rows: int, label: str) -> None:
    if (
        gm.max_rows <= gemv_max_rows
        or gm.splitk_max < 1
        or gm.splitk_max_rows < 0
        or gm.splitk_min_in_features < 0
        or gm.splitk_min_blocks_per_row <= 0
        or gm.splitk_target_warps_per_sm <= 0
        or not gm.rules
    ):
        raise ValueError(f"{label}: invalid gemm bounds or empty rules: {gm}")
    for rule in gm.rules:
        cfg = rule.cfg
        lds_bytes = cfg.num_stages * (cfg.block_m + cfg.block_n) * cfg.block_k
        if (
            (rule.max_rows is not None and rule.max_rows <= 0)
            or (rule.max_out_features_lt is not None and rule.max_out_features_lt <= 0)
            or not _is_power_of_2(cfg.block_m)
            or not _is_power_of_2(cfg.block_n)
            or cfg.block_k not in (64, 128)
            or (cfg.num_warps, cfg.warps_m) not in _VALID_WMMA_WARP_SHAPES
            or cfg.block_m < 16 * cfg.warps_m
            or cfg.block_n < max(16, 4 * cfg.num_warps)
            or cfg.num_stages not in (1, 2)
            or (rule.div128 is not False and cfg.block_k == 64 and cfg.num_stages > 1)
            or lds_bytes > _RDNA4_LDS_CAP_BYTES
            or cfg.group_m < 0
        ):
            raise ValueError(f"{label}: invalid AmdGemmTileRule {rule}")
    last = gm.rules[-1]
    if last.max_rows is not None or last.div128 is not None or last.max_out_features_lt is not None:
        raise ValueError(f"{label}: gemm.rules must end with an unconditional catch-all rule")


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and table-completeness invariants for an AMD tuning table."""
    label = arch or "amd"
    _validate_gemv(tuning.gemv, label)
    _validate_gemv_fused(tuning.gemv_fused, label)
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


def match_gemv_fused_config(
    tuning: AmdArchTuning,
    *,
    in_features: int,
    rows: int,
    out_features: int,
    num_sms: int,
) -> AmdGemvFusedConfig:
    """Match the first AMD fused ConvRot+quant+GEMV config for ``(K, rows, N, SMs)``."""
    sms = max(1, num_sms)
    for rule in tuning.gemv_fused.rules:
        if (
            rule.in_features == in_features
            and (rule.max_rows is None or rows <= rule.max_rows)
            and (rule.max_n_per_sm is None or out_features <= rule.max_n_per_sm * sms)
        ):
            return rule.cfg
    return tuning.gemv_fused.rules[-1].cfg


def match_gemm_tile(
    tuning: AmdArchTuning,
    *,
    rows: int,
    block_size: int,
    out_features: int,
) -> AmdGemmTileConfig:
    """Match the first AMD LDS W8A8 WMMA tile config for ``(rows, block_size, out_features)``."""
    div128 = block_size % 128 == 0
    for rule in tuning.gemm.rules:
        if (
            (rule.max_rows is None or rows <= rule.max_rows)
            and (rule.div128 is None or rule.div128 == div128)
            and (rule.max_out_features_lt is None or out_features < rule.max_out_features_lt)
        ):
            return rule.cfg
    return tuning.gemm.rules[-1].cfg


__all__ = [
    "ARCH_TUNINGS",
    "GEMV_FUSED_IN_FEATURES",
    "GEMV_FUSED_MAX_OUT_FEATURES",
    "GEMV_FUSED_MAX_ROWS",
    "GEMV_MULTIWARP_MAX_ROWS",
    "TAG_TYPES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdGemmTileConfig",
    "AmdGemmTileRule",
    "AmdGemmTuning",
    "AmdGemvConfig",
    "AmdGemvFusedConfig",
    "AmdGemvFusedRule",
    "AmdGemvFusedTuning",
    "AmdGemvLdsConfig",
    "AmdGemvMaxRowsRule",
    "AmdGemvRule",
    "AmdGemvSplitkConfig",
    "AmdGemvTuning",
    "AmdGemvWaveConfig",
    "AmdScratchTuning",
    "clamp_lds_warps",
    "match_gemm_tile",
    "match_gemv_config",
    "match_gemv_fused_config",
    "match_gemv_max_rows",
    "resolve_arch_tuning",
    "resolve_lds_tile_b",
    "resolve_splitk_bpw",
    "resolve_splitk_warps",
    "validate_tuning",
]
