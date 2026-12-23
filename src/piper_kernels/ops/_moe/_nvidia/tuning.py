"""NVIDIA sm80/sm86/sm89/sm120/sm121 MoE tuning schema, invariants, and JSON loader."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    EpilogueConfig,
    Int8PrefillConfig,
    Int8PrefillRule,
    Int8PrefillTuning,
    match_int8_prefill_config,
    validate_epilogue_config,
    validate_int8_gemv_common,
    validate_int8_prefill_tuning,
    validate_trellis_scratch_bytes,
)

VENDOR_STAGES: frozenset[str] = frozenset({"use_pdl"})

_VALID_TRELLIS_BLOCK_SIZES = (64, 128, 256)
_VALID_TRELLIS_GEMV_WARPS = (1, 2, 4)
_VALID_TRELLIS_GEMV_RPW = (1, 2, 4)
_VALID_MAXNREG = (64, 80, 96, 128, 168)
_VALID_GLUON_BLOCK_M = (16, 32, 64, 128)
_VALID_GLUON_BLOCK_N = (32, 64, 128)
_VALID_GLUON_WARP_GRID = frozenset({(1, 4), (2, 2), (2, 4), (4, 2), (4, 4)})
# NVIDIA mma.sync.aligned.m16n8k32 per-warp tile atom bounds.
_MMA_ATOM_M = 16
_MMA_ATOM_N = 8


def _is_exact_int(value: object) -> bool:
    return type(value) is int


def _is_exact_bool(value: object) -> bool:
    return type(value) is bool


@dataclass(frozen=True, slots=True)
class NvidiaInt8GemvConfig:
    """NVIDIA zero-SMEM Gluon ``dp4a`` ConvRot INT8 MoE GEMV knobs."""

    m1_warps_n: int
    batched_max_avg_m: int
    batched_block_m: int
    batched_warps_n: int
    unbatched_max_rows: int = 1
    fused_down_max_pair_ratio_denom: int = 0
    fused_down_rows_per_warp: int = 1


@dataclass(frozen=True, slots=True)
class NvidiaTrellisGemvConfig:
    """NVIDIA zero-SMEM Gluon ``dp4a`` W8A8 Trellis MoE GEMV leaf config."""

    num_warps: int
    rows_per_warp: int
    maxnreg: int | None = None
    fused_maxnreg: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaTrellisGemvRule:
    """First-match rule selecting NVIDIA Trellis W8A8 MoE GEMV knobs."""

    cfg: NvidiaTrellisGemvConfig
    batched: bool | None = None
    is_down: bool | None = None
    block_size: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaTrellisGemvTuning:
    """Rule table for NVIDIA zero-SMEM Gluon ``dp4a`` W8A8 Trellis MoE GEMV."""

    rules: tuple[NvidiaTrellisGemvRule, ...]


@dataclass(frozen=True, slots=True)
class NvidiaTrellisGluonTileConfig:
    """Static tile leaf in the NVIDIA Gluon SMEM W8A8 ``mma_v2`` MoE prefill palette."""

    block_m: int
    block_n: int
    warps_m: int
    warps_n: int
    cta_cost: float = 1.0


@dataclass(frozen=True, slots=True)
class NvidiaTrellisGluonTuning:
    """Tile palette for NVIDIA Gluon SMEM W8A8 ``mma_v2`` grouped MoE prefill."""

    tiles: tuple[NvidiaTrellisGluonTileConfig, ...]
    bs256_maxnreg: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for MoE FFN operators."""

    use_pdl: bool
    int8_prefill: Int8PrefillTuning
    int8_gemv: NvidiaInt8GemvConfig
    trellis_gemv: NvidiaTrellisGemvTuning
    trellis_gluon: NvidiaTrellisGluonTuning
    epilogue: EpilogueConfig
    trellis_scratch_bytes: int


def _validate_int8_gemv(cfg: NvidiaInt8GemvConfig, *, label: str) -> None:
    if not _is_exact_int(cfg.batched_max_avg_m) or cfg.batched_max_avg_m <= 0:
        raise ValueError(f"{label}: invalid NvidiaInt8GemvConfig: {cfg}")
    validate_int8_gemv_common(
        warps=(cfg.m1_warps_n, cfg.batched_warps_n),
        batched_block_m=cfg.batched_block_m,
        unbatched_max_rows=cfg.unbatched_max_rows,
        max_unbatched_rows=16,
        fused_down_max_pair_ratio_denom=cfg.fused_down_max_pair_ratio_denom,
        allow_zero_ratio_denom=True,
        fused_down_rows_per_warp=cfg.fused_down_rows_per_warp,
        label=label,
        cfg=cfg,
    )


def _validate_trellis_gemv(tg: NvidiaTrellisGemvTuning, *, label: str) -> None:
    if not isinstance(tg.rules, tuple) or not tg.rules:
        raise ValueError(f"{label}: trellis_gemv.rules must be a non-empty tuple")
    for rule in tg.rules:
        if (
            (rule.batched is not None and not _is_exact_bool(rule.batched))
            or (rule.is_down is not None and not _is_exact_bool(rule.is_down))
            or (
                rule.block_size is not None
                and (
                    not _is_exact_int(rule.block_size)
                    or rule.block_size not in _VALID_TRELLIS_BLOCK_SIZES
                )
            )
        ):
            raise ValueError(f"{label}: invalid NvidiaTrellisGemvRule: {rule}")
        cfg = rule.cfg
        if (
            not _is_exact_int(cfg.num_warps)
            or cfg.num_warps not in _VALID_TRELLIS_GEMV_WARPS
            or not _is_exact_int(cfg.rows_per_warp)
            or cfg.rows_per_warp not in _VALID_TRELLIS_GEMV_RPW
            or (
                cfg.maxnreg is not None
                and (not _is_exact_int(cfg.maxnreg) or cfg.maxnreg not in _VALID_MAXNREG)
            )
            or (
                cfg.fused_maxnreg is not None
                and (
                    not _is_exact_int(cfg.fused_maxnreg) or cfg.fused_maxnreg not in _VALID_MAXNREG
                )
            )
        ):
            raise ValueError(f"{label}: invalid NvidiaTrellisGemvConfig: {cfg}")
    last = tg.rules[-1]
    if last.batched is not None or last.is_down is not None or last.block_size is not None:
        raise ValueError(
            f"{label}: trellis_gemv.rules must end with an unconditional catch-all rule"
        )


def _validate_trellis_gluon(gl: NvidiaTrellisGluonTuning, *, label: str) -> None:
    if not isinstance(gl.tiles, tuple) or not gl.tiles:
        raise ValueError(f"{label}: trellis_gluon.tiles must be a non-empty tuple")
    if gl.bs256_maxnreg is not None and (
        not _is_exact_int(gl.bs256_maxnreg) or gl.bs256_maxnreg not in _VALID_MAXNREG
    ):
        raise ValueError(f"{label}: invalid trellis_gluon.bs256_maxnreg={gl.bs256_maxnreg!r}")
    seen_shapes: set[tuple[int, int]] = set()
    for tile in gl.tiles:
        shape = (tile.block_m, tile.block_n)
        if (
            shape in seen_shapes
            or not _is_exact_int(tile.block_m)
            or tile.block_m not in _VALID_GLUON_BLOCK_M
            or not _is_exact_int(tile.block_n)
            or tile.block_n not in _VALID_GLUON_BLOCK_N
            or not _is_exact_int(tile.warps_m)
            or not _is_exact_int(tile.warps_n)
            or (tile.warps_m, tile.warps_n) not in _VALID_GLUON_WARP_GRID
            or tile.block_m < _MMA_ATOM_M * tile.warps_m
            or tile.block_n < _MMA_ATOM_N * tile.warps_n
            or not isinstance(tile.cta_cost, (int, float))
            or isinstance(tile.cta_cost, bool)
            or not (0.0 < tile.cta_cost < float("inf"))
        ):
            raise ValueError(f"{label}: invalid NvidiaTrellisGluonTileConfig: {tile}")
        seen_shapes.add(shape)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and table-completeness invariants for an NVIDIA MoE tuning table."""
    if arch is not None and arch not in SUPPORTED_NVIDIA_ARCHITECTURES:
        raise ValueError(f"Unsupported NVIDIA architecture {arch!r}")
    label = arch or "nvidia"
    if not _is_exact_bool(tuning.use_pdl):
        raise ValueError(f"{label}: use_pdl must be a bool, got {tuning.use_pdl!r}")
    if arch is not None and tuning.use_pdl and not AcceleratorTarget("cuda", arch).supports_pdl:
        raise ValueError(f"{label}: use_pdl=True is unsupported on {arch}")
    validate_int8_prefill_tuning(tuning.int8_prefill, label=label)
    _validate_int8_gemv(tuning.int8_gemv, label=label)
    _validate_trellis_gemv(tuning.trellis_gemv, label=label)
    _validate_trellis_gluon(tuning.trellis_gluon, label=label)
    validate_epilogue_config(tuning.epilogue, label=label)
    validate_trellis_scratch_bytes(tuning.trellis_scratch_bytes, label=label)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


def match_trellis_gemv_config(
    tuning: NvidiaTrellisGemvTuning,
    *,
    batched: bool,
    is_down: bool,
    block_size: int,
) -> NvidiaTrellisGemvConfig:
    """Match the first NVIDIA Trellis W8A8 MoE GEMV config for ``(batched, is_down, bs)``."""
    for rule in tuning.rules:
        if (
            (rule.batched is None or rule.batched is batched)
            and (rule.is_down is None or rule.is_down is is_down)
            and (rule.block_size is None or rule.block_size == block_size)
        ):
            return rule.cfg
    return tuning.rules[-1].cfg


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "EpilogueConfig",
    "Int8PrefillConfig",
    "Int8PrefillRule",
    "Int8PrefillTuning",
    "NvidiaArchTuning",
    "NvidiaInt8GemvConfig",
    "NvidiaTrellisGemvConfig",
    "NvidiaTrellisGemvRule",
    "NvidiaTrellisGemvTuning",
    "NvidiaTrellisGluonTileConfig",
    "NvidiaTrellisGluonTuning",
    "match_int8_prefill_config",
    "match_trellis_gemv_config",
    "resolve_arch_tuning",
    "validate_tuning",
]
