"""Shared Triton-free, torch-free MoE tuning config dataclasses and strict validators."""

from __future__ import annotations

from dataclasses import dataclass

_VALID_PREFILL_BLOCK_M = (16, 32, 64, 128)
_VALID_PREFILL_BLOCK_N = (32, 64, 128, 256)
_VALID_PREFILL_BLOCK_K = (64, 128, 256)
_VALID_PREFILL_WARPS = (2, 4, 8, 16)
_VALID_PREFILL_STAGES = (1, 2, 3, 4)
_VALID_EPILOGUE_WARPS = (2, 4)
_VALID_INT8_GEMV_WARPS = (2, 4, 8)
_VALID_INT8_GEMV_BLOCK_M = (4, 8)
_MIN_SCRATCH_BYTES = 1024 * 1024


def _is_exact_int(value: object) -> bool:
    return type(value) is int


def _is_exact_bool(value: object) -> bool:
    return type(value) is bool


@dataclass(frozen=True, slots=True)
class Int8PrefillConfig:
    """ConvRot INT8 MoE grouped prefill GEMM tile configuration."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    lds_only_fences: bool = False
    use_iterative_ilp: bool = False


@dataclass(frozen=True, slots=True)
class Int8PrefillRule:
    """First-match ``avg_m`` rule for ConvRot INT8 MoE grouped prefill GEMM."""

    cfg: Int8PrefillConfig
    max_avg_m: int | None = None


@dataclass(frozen=True, slots=True)
class Int8PrefillTuning:
    """Ordered ``avg_m`` rule table for ConvRot INT8 MoE grouped prefill GEMM."""

    rules: tuple[Int8PrefillRule, ...]


@dataclass(frozen=True, slots=True)
class EpilogueConfig:
    """Shared MoE prefill epilogue warp counts."""

    weighted_reduce_prefill_warps: int
    activate_prefill_narrow_warps: int


def match_int8_prefill_config(tuning: Int8PrefillTuning, *, avg_m: int) -> Int8PrefillConfig:
    """Return the first matching ConvRot INT8 grouped prefill config for ``avg_m``."""
    for rule in tuning.rules:
        if rule.max_avg_m is None or avg_m <= rule.max_avg_m:
            return rule.cfg
    return tuning.rules[-1].cfg


def validate_int8_prefill_tuning(tuning: Int8PrefillTuning, *, label: str) -> None:
    """Validate structural and ABI invariants for an ``Int8PrefillTuning`` table."""
    if not isinstance(tuning.rules, tuple) or not tuning.rules:
        raise ValueError(f"{label}: int8_prefill.rules must be a non-empty tuple")
    for rule in tuning.rules:
        if rule.max_avg_m is not None and (
            not _is_exact_int(rule.max_avg_m) or rule.max_avg_m <= 0
        ):
            raise ValueError(f"{label}: invalid int8_prefill max_avg_m: {rule}")
        cfg = rule.cfg
        if (
            not _is_exact_int(cfg.block_m)
            or cfg.block_m not in _VALID_PREFILL_BLOCK_M
            or not _is_exact_int(cfg.block_n)
            or cfg.block_n not in _VALID_PREFILL_BLOCK_N
            or not _is_exact_int(cfg.block_k)
            or cfg.block_k not in _VALID_PREFILL_BLOCK_K
            or not _is_exact_int(cfg.num_warps)
            or cfg.num_warps not in _VALID_PREFILL_WARPS
            or not _is_exact_int(cfg.num_stages)
            or cfg.num_stages not in _VALID_PREFILL_STAGES
            or not _is_exact_bool(cfg.lds_only_fences)
            or not _is_exact_bool(cfg.use_iterative_ilp)
        ):
            raise ValueError(f"{label}: invalid Int8PrefillConfig: {cfg}")
    if tuning.rules[-1].max_avg_m is not None:
        raise ValueError(
            f"{label}: int8_prefill.rules must end with an unconditional catch-all rule"
        )


def validate_epilogue_config(cfg: EpilogueConfig, *, label: str) -> None:
    """Validate shared MoE prefill epilogue warp counts."""
    if (
        not _is_exact_int(cfg.weighted_reduce_prefill_warps)
        or cfg.weighted_reduce_prefill_warps not in _VALID_EPILOGUE_WARPS
        or not _is_exact_int(cfg.activate_prefill_narrow_warps)
        or cfg.activate_prefill_narrow_warps not in _VALID_EPILOGUE_WARPS
    ):
        raise ValueError(f"{label}: invalid EpilogueConfig: {cfg}")


def validate_int8_gemv_common(
    *,
    warps: tuple[int, ...],
    batched_block_m: int,
    unbatched_max_rows: int,
    max_unbatched_rows: int,
    fused_down_max_pair_ratio_denom: int,
    allow_zero_ratio_denom: bool,
    fused_down_rows_per_warp: int,
    label: str,
    cfg: object,
) -> None:
    """Validate shared ConvRot INT8 MoE GEMV tile/routing invariants across NVIDIA and AMD."""
    min_denom = 0 if allow_zero_ratio_denom else 1
    if (
        any(not _is_exact_int(w) or w not in _VALID_INT8_GEMV_WARPS for w in warps)
        or not _is_exact_int(batched_block_m)
        or batched_block_m not in _VALID_INT8_GEMV_BLOCK_M
        or not _is_exact_int(unbatched_max_rows)
        or not (1 <= unbatched_max_rows <= max_unbatched_rows)
        or not _is_exact_int(fused_down_max_pair_ratio_denom)
        or fused_down_max_pair_ratio_denom < min_denom
        or not _is_exact_int(fused_down_rows_per_warp)
        or fused_down_rows_per_warp not in (1, 2)
    ):
        raise ValueError(f"{label}: invalid {type(cfg).__name__}: {cfg}")


def validate_trellis_scratch_bytes(value: int, *, label: str) -> None:
    """Validate MoE Trellis prefill INT8 scratch decode budget (at least 1 MiB)."""
    if not _is_exact_int(value) or value < _MIN_SCRATCH_BYTES:
        raise ValueError(
            f"{label}: trellis_scratch_bytes must be an int >= {_MIN_SCRATCH_BYTES}, got {value!r}"
        )


__all__ = [
    "EpilogueConfig",
    "Int8PrefillConfig",
    "Int8PrefillRule",
    "Int8PrefillTuning",
    "match_int8_prefill_config",
    "validate_epilogue_config",
    "validate_int8_gemv_common",
    "validate_int8_prefill_tuning",
    "validate_trellis_scratch_bytes",
]
