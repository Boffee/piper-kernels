"""AMD gfx1200/gfx1201 MoE tuning schema, invariants, and JSON loader."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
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

VENDOR_STAGES: frozenset[str] = frozenset({"use_int8_accumulator_seed", "coop_decode"})

_VALID_BLOCK_SIZES = (16, 32, 64, 128, 256)
_VALID_TRELLIS_GEMV_KINDS = ("1w", "batched_short", "batched_lds", "batched_general")
_VALID_SHORT_BPR = frozenset({1, 2, 3})
_VALID_LDS_BPR = frozenset(range(4, 17))
_RDNA4_LDS_CAP_BYTES = 65_536
_VALID_WMMA_WARP_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {(4, 1), (4, 2), (8, 1), (8, 2), (8, 4), (16, 4), (16, 8)}
)


def _is_exact_int(value: object) -> bool:
    return type(value) is int


def _is_exact_bool(value: object) -> bool:
    return type(value) is bool


def _is_power_of_2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


@dataclass(frozen=True, slots=True)
class AmdCoopDecodeConfig:
    """AMD RDNA4 cooperative and batched Trellis decode thresholds and cliff padding."""

    max_avg_m: int
    coop_grid_pad_ctas: int
    fused_down_coop_min_top_k: int
    fused_down_coop_max_bpr: int
    m1_up_lds_rpw2_min_rows: int
    m1_up_lds_rpw4_min_rows: int


@dataclass(frozen=True, slots=True)
class AmdInt8GemvConfig:
    """AMD RDNA4 wave32 ``v_dot4_i32_i8`` ConvRot INT8 MoE GEMV knobs."""

    max_batched_rows: int
    unbatched_max_rows: int
    fused_down_max_pair_ratio_denom: int
    warps_n: int
    fused_down_rows_per_warp: int
    batched_block_m: int


@dataclass(frozen=True, slots=True)
class AmdTrellisGemvConfig:
    """AMD RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 Trellis MoE GEMV leaf config."""

    kind: str
    num_warps: int
    rows_per_warp: int = 1
    unroll_k: int = 1


@dataclass(frozen=True, slots=True)
class AmdTrellisGemvRule:
    """First-match rule selecting AMD Trellis W8A8 MoE GEMV kernel and knobs."""

    cfg: AmdTrellisGemvConfig
    batched: bool | None = None
    block_size: int | None = None
    bpr_values: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class AmdTrellisGemvTuning:
    """Rule table for AMD RDNA4 Trellis W8A8 MoE GEMV."""

    rules: tuple[AmdTrellisGemvRule, ...]


@dataclass(frozen=True, slots=True)
class AmdTrellisGluonConfig:
    """AMD RDNA4 Gluon LDS W8A8 WMMA grouped MoE prefill leaf config."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int
    block_k: int = 64
    num_stages: int = 1


@dataclass(frozen=True, slots=True)
class AmdTrellisGluonRule:
    """First-match ``(div128, max_avg_m)`` rule for AMD Gluon LDS W8A8 MoE prefill."""

    cfg: AmdTrellisGluonConfig
    div128: bool | None = None
    max_avg_m: int | None = None


@dataclass(frozen=True, slots=True)
class AmdTrellisGluonTuning:
    """Rule table for AMD RDNA4 Gluon LDS W8A8 WMMA grouped MoE prefill."""

    rules: tuple[AmdTrellisGluonRule, ...]


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for MoE FFN operators."""

    use_int8_accumulator_seed: bool
    coop_decode: AmdCoopDecodeConfig
    int8_prefill: Int8PrefillTuning
    int8_gemv: AmdInt8GemvConfig
    trellis_gemv: AmdTrellisGemvTuning
    trellis_gluon: AmdTrellisGluonTuning
    epilogue: EpilogueConfig
    trellis_scratch_bytes: int


def _validate_coop_decode(cfg: AmdCoopDecodeConfig, *, label: str) -> None:
    if (
        not _is_exact_int(cfg.max_avg_m)
        or not 1 <= cfg.max_avg_m <= 32
        or not _is_exact_int(cfg.coop_grid_pad_ctas)
        or not 1 <= cfg.coop_grid_pad_ctas <= 16
        or not _is_exact_int(cfg.fused_down_coop_min_top_k)
        or cfg.fused_down_coop_min_top_k < 2
        or not _is_exact_int(cfg.fused_down_coop_max_bpr)
        or not 1 <= cfg.fused_down_coop_max_bpr <= 3
        or not _is_exact_int(cfg.m1_up_lds_rpw2_min_rows)
        or cfg.m1_up_lds_rpw2_min_rows <= 0
        or not _is_exact_int(cfg.m1_up_lds_rpw4_min_rows)
        or cfg.m1_up_lds_rpw4_min_rows < cfg.m1_up_lds_rpw2_min_rows
    ):
        raise ValueError(f"{label}: invalid AmdCoopDecodeConfig: {cfg}")


def _validate_int8_gemv(cfg: AmdInt8GemvConfig, *, label: str) -> None:
    if not _is_exact_int(cfg.max_batched_rows) or not 1 <= cfg.max_batched_rows <= 16:
        raise ValueError(f"{label}: invalid AmdInt8GemvConfig: {cfg}")
    validate_int8_gemv_common(
        warps=(cfg.warps_n,),
        batched_block_m=cfg.batched_block_m,
        unbatched_max_rows=cfg.unbatched_max_rows,
        max_unbatched_rows=cfg.max_batched_rows,
        fused_down_max_pair_ratio_denom=cfg.fused_down_max_pair_ratio_denom,
        allow_zero_ratio_denom=False,
        fused_down_rows_per_warp=cfg.fused_down_rows_per_warp,
        label=label,
        cfg=cfg,
    )


def _validate_trellis_gemv(tg: AmdTrellisGemvTuning, *, label: str) -> None:
    if not isinstance(tg.rules, tuple) or not tg.rules:
        raise ValueError(f"{label}: trellis_gemv.rules must be a non-empty tuple")
    for rule in tg.rules:
        if (
            (rule.batched is not None and not _is_exact_bool(rule.batched))
            or (
                rule.block_size is not None
                and (
                    not _is_exact_int(rule.block_size) or rule.block_size not in _VALID_BLOCK_SIZES
                )
            )
            or (
                rule.bpr_values is not None
                and (
                    not isinstance(rule.bpr_values, tuple)
                    or not rule.bpr_values
                    or not all(_is_exact_int(b) and b > 0 for b in rule.bpr_values)
                )
            )
        ):
            raise ValueError(f"{label}: invalid AmdTrellisGemvRule: {rule}")
        cfg = rule.cfg
        if (
            cfg.kind not in _VALID_TRELLIS_GEMV_KINDS
            or not _is_exact_int(cfg.num_warps)
            or not _is_exact_int(cfg.rows_per_warp)
            or not _is_exact_int(cfg.unroll_k)
            or cfg.unroll_k not in (1, 2, 4)
        ):
            raise ValueError(f"{label}: invalid AmdTrellisGemvConfig: {cfg}")
        if cfg.kind == "1w" and (cfg.num_warps != 1 or cfg.rows_per_warp != 1):
            raise ValueError(f"{label}: 1w trellis_gemv requires num_warps=1, rpw=1: {cfg}")
        if cfg.kind == "batched_short" and (
            cfg.num_warps != 4
            or cfg.rows_per_warp != 4
            or cfg.unroll_k != 1
            or rule.block_size != 256
            or rule.bpr_values is None
            or not set(rule.bpr_values) <= _VALID_SHORT_BPR
        ):
            raise ValueError(f"{label}: invalid batched_short rule: {rule}")
        if cfg.kind == "batched_lds" and (
            cfg.num_warps not in (4, 8)
            or cfg.rows_per_warp != 1
            or cfg.unroll_k != 1
            or rule.block_size != 256
            or rule.bpr_values is None
            or not set(rule.bpr_values) <= _VALID_LDS_BPR
            or (4 in rule.bpr_values and cfg.num_warps > 4)
        ):
            raise ValueError(f"{label}: invalid batched_lds rule: {rule}")
        if cfg.kind == "batched_general" and (
            cfg.num_warps != 4
            or cfg.rows_per_warp != 1
            or cfg.unroll_k != 1
            or rule.block_size not in (64, 128, 256)
        ):
            raise ValueError(f"{label}: invalid batched_general rule: {rule}")
    last = tg.rules[-1]
    if (
        last.batched is not None
        or last.block_size is not None
        or last.bpr_values is not None
        or last.cfg.kind != "1w"
    ):
        raise ValueError(
            f"{label}: trellis_gemv.rules must end with an unconditional 1w catch-all rule"
        )


def _validate_trellis_gluon(gl: AmdTrellisGluonTuning, *, label: str) -> None:
    if not isinstance(gl.rules, tuple) or not gl.rules:
        raise ValueError(f"{label}: trellis_gluon.rules must be a non-empty tuple")
    for rule in gl.rules:
        if (rule.div128 is not None and not _is_exact_bool(rule.div128)) or (
            rule.max_avg_m is not None and (not _is_exact_int(rule.max_avg_m) or rule.max_avg_m < 0)
        ):
            raise ValueError(f"{label}: invalid AmdTrellisGluonRule: {rule}")
        cfg = rule.cfg
        lds_bytes = cfg.num_stages * (cfg.block_m + cfg.block_n) * cfg.block_k
        if (
            not _is_exact_int(cfg.block_m)
            or not _is_power_of_2(cfg.block_m)
            or cfg.block_m not in (16, 32, 64, 128, 256)
            or not _is_exact_int(cfg.block_n)
            or not _is_power_of_2(cfg.block_n)
            or cfg.block_n not in (32, 64, 128)
            or not _is_exact_int(cfg.warps_m)
            or not _is_exact_int(cfg.num_warps)
            or (cfg.num_warps, cfg.warps_m) not in _VALID_WMMA_WARP_SHAPES
            or cfg.block_m < 16 * cfg.warps_m
            or cfg.block_n < max(16, 4 * cfg.num_warps)
            or not _is_exact_int(cfg.block_k)
            or cfg.block_k not in (64, 128)
            or not _is_exact_int(cfg.num_stages)
            or cfg.num_stages not in (1, 2)
            or lds_bytes > _RDNA4_LDS_CAP_BYTES
        ):
            raise ValueError(f"{label}: invalid AmdTrellisGluonConfig: {cfg}")
    if gl.rules[-1].max_avg_m is not None:
        raise ValueError(
            f"{label}: trellis_gluon.rules must end with an unconditional avg_m catch-all"
        )
    for div128 in (False, True):
        if not any(
            (r.div128 is None or r.div128 is div128) and r.max_avg_m is None for r in gl.rules
        ):
            raise ValueError(f"{label}: trellis_gluon.rules missing catch-all for div128={div128}")


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and table-completeness invariants for an AMD MoE tuning table."""
    label = arch or "amd"
    if not _is_exact_bool(tuning.use_int8_accumulator_seed):
        raise ValueError(
            f"{label}: use_int8_accumulator_seed must be a bool, "
            f"got {tuning.use_int8_accumulator_seed!r}"
        )
    _validate_coop_decode(tuning.coop_decode, label=label)
    validate_int8_prefill_tuning(tuning.int8_prefill, label=label)
    _validate_int8_gemv(tuning.int8_gemv, label=label)
    _validate_trellis_gemv(tuning.trellis_gemv, label=label)
    _validate_trellis_gluon(tuning.trellis_gluon, label=label)
    validate_epilogue_config(tuning.epilogue, label=label)
    validate_trellis_scratch_bytes(tuning.trellis_scratch_bytes, label=label)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


def match_trellis_gemv_config(
    tuning: AmdTrellisGemvTuning,
    *,
    batched: bool,
    block_size: int,
    blocks_per_row: int,
) -> AmdTrellisGemvConfig:
    """Match the first AMD RDNA4 Trellis W8A8 MoE GEMV config for ``(batched, bs, bpr)``."""
    for rule in tuning.rules:
        if (
            (rule.batched is None or rule.batched is batched)
            and (rule.block_size is None or rule.block_size == block_size)
            and (rule.bpr_values is None or blocks_per_row in rule.bpr_values)
        ):
            return rule.cfg
    return tuning.rules[-1].cfg


def match_trellis_gluon_config(
    tuning: AmdTrellisGluonTuning,
    *,
    avg_m: int,
    block_size: int,
    bucket_block_m: int | None = None,
) -> AmdTrellisGluonConfig | None:
    """Match the AMD RDNA4 Gluon LDS W8A8 MoE prefill config for ``(avg_m, block_size)``."""
    div128 = block_size % 128 == 0
    if bucket_block_m is not None:
        for rule in tuning.rules:
            if (rule.div128 is None or rule.div128 is div128) and (
                rule.cfg.block_m == bucket_block_m
            ):
                return rule.cfg
        return None
    for rule in tuning.rules:
        if (rule.div128 is None or rule.div128 is div128) and (
            rule.max_avg_m is None or avg_m <= rule.max_avg_m
        ):
            return rule.cfg
    return tuning.rules[-1].cfg


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdCoopDecodeConfig",
    "AmdInt8GemvConfig",
    "AmdTrellisGemvConfig",
    "AmdTrellisGemvRule",
    "AmdTrellisGemvTuning",
    "AmdTrellisGluonConfig",
    "AmdTrellisGluonRule",
    "AmdTrellisGluonTuning",
    "EpilogueConfig",
    "Int8PrefillConfig",
    "Int8PrefillRule",
    "Int8PrefillTuning",
    "match_int8_prefill_config",
    "match_trellis_gemv_config",
    "match_trellis_gluon_config",
    "resolve_arch_tuning",
    "validate_tuning",
]
