"""Shared Triton-free tuning schemas, rule matchers, and invariant validators for recurrent ops."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

CONV1D_BLOCK_C_VALUES: tuple[int, ...] = (32, 64, 128, 256)
CONV1D_PREFILL_BLOCK_T_VALUES: tuple[int, ...] = (16, 32, 64)
CONV1D_WARP_COUNTS: tuple[int, ...] = (1, 2, 4, 8)

GDN_BLOCK_V_VALUES: tuple[int, ...] = (16, 32, 64, 128)
GDN_WARP_COUNTS: tuple[int, ...] = (2, 4, 8, 16)
GDN_CHUNK_DTYPE_KEYS: tuple[str, ...] = ("float16", "bfloat16", "float32")
GDN_CHUNK_BLOCK_K_VALUES: tuple[int, ...] = (16, 32, 64, 128)
GDN_CHUNK_PREP_BLOCK_T_VALUES: tuple[int, ...] = (8, 16, 32)
GDN_CHUNK_WY_BLOCK_D_VALUES: tuple[int, ...] = (32, 64, 128)
GDN_CHUNK_STAGE_COUNTS: tuple[int, ...] = (1, 2, 3, 4)


def next_pow2(n: int) -> int:
    """Return the smallest power of two ``>= n`` for positive integer ``n``."""
    return 1 << (n - 1).bit_length() if n > 1 else 1


@dataclass(frozen=True, slots=True)
class Conv1dConfig:
    """Static leaf launch knobs for ``causal_conv1d`` step, prefill, and commit kernels."""

    block_c: int
    step_warps: int
    prefill_block_t: int
    prefill_warps: int


@dataclass(frozen=True, slots=True)
class Conv1dRule:
    """First-match ``channels <= max_channels`` rule selecting a ``Conv1dConfig``."""

    cfg: Conv1dConfig
    max_channels: int | None = None


@dataclass(frozen=True, slots=True)
class Conv1dTuning:
    """Ordered rule table for ``causal_conv1d``."""

    rules: tuple[Conv1dRule, ...]


@dataclass(frozen=True, slots=True)
class GdnChunkConfig:
    """Static leaf launch knobs for chunked GDN prefill kernels."""

    prep_block_t: int = 8
    tril_warps: int = 2
    wy_block_d: int = 64
    wy_warps: int = 8
    scan_block_v: int = 16
    scan_warps: int = 8
    scan_stages: int = 1
    out_pre_decay_q: bool = False
    out_block_k: int = 64
    out_block_v: int = 64
    out_warps: int = 8
    out_stages: int = 1


@dataclass(frozen=True, slots=True)
class GdnChunkRule:
    """First-match ``(dtype, block_k, d_v)`` rule selecting a ``GdnChunkConfig``."""

    cfg: GdnChunkConfig
    dtype: str | None = None
    max_block_k: int | None = None
    max_d_v: int | None = None


@dataclass(frozen=True, slots=True)
class GdnChunkTuning:
    """Ordered rule table for chunked GDN prefill."""

    rules: tuple[GdnChunkRule, ...]


def validate_conv1d_config(cfg: Conv1dConfig, *, label: str = "conv1d") -> None:
    """Validate physical and ABI invariants for one ``Conv1dConfig``."""
    if type(cfg.block_c) is not int or cfg.block_c not in CONV1D_BLOCK_C_VALUES:
        raise ValueError(
            f"{label}: block_c must be in {CONV1D_BLOCK_C_VALUES}, got {cfg.block_c!r}"
        )
    if type(cfg.step_warps) is not int or cfg.step_warps not in CONV1D_WARP_COUNTS:
        raise ValueError(
            f"{label}: step_warps must be in {CONV1D_WARP_COUNTS}, got {cfg.step_warps!r}"
        )
    if (
        type(cfg.prefill_block_t) is not int
        or cfg.prefill_block_t not in CONV1D_PREFILL_BLOCK_T_VALUES
    ):
        raise ValueError(
            f"{label}: prefill_block_t must be in {CONV1D_PREFILL_BLOCK_T_VALUES}, "
            f"got {cfg.prefill_block_t!r}"
        )
    if type(cfg.prefill_warps) is not int or cfg.prefill_warps not in CONV1D_WARP_COUNTS:
        raise ValueError(
            f"{label}: prefill_warps must be in {CONV1D_WARP_COUNTS}, got {cfg.prefill_warps!r}"
        )


def validate_conv1d_tuning(tuning: Conv1dTuning, *, label: str = "conv1d") -> None:
    """Validate completeness and bounds for a ``Conv1dTuning`` rule table."""
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    for rule in tuning.rules:
        if rule.max_channels is not None and (
            type(rule.max_channels) is not int or rule.max_channels < 1
        ):
            raise ValueError(
                f"{label}: max_channels must be a positive int or None, got {rule.max_channels!r}"
            )
        validate_conv1d_config(rule.cfg, label=label)
    if tuning.rules[-1].max_channels is not None:
        raise ValueError(f"{label}: rules must end with an unconditional catch-all rule")


def match_conv1d_config(rules: Sequence[Conv1dRule], *, channels: int) -> Conv1dConfig:
    """Match the first ``Conv1dRule`` covering ``channels``."""
    for rule in rules:
        if rule.max_channels is None or channels <= rule.max_channels:
            return rule.cfg
    return rules[-1].cfg


def validate_gdn_chunk_config(cfg: GdnChunkConfig, *, label: str = "gdn_chunk") -> None:
    """Validate physical and ABI invariants for one ``GdnChunkConfig``."""
    checks: tuple[tuple[str, object, tuple[int, ...]], ...] = (
        ("prep_block_t", cfg.prep_block_t, GDN_CHUNK_PREP_BLOCK_T_VALUES),
        ("tril_warps", cfg.tril_warps, (2, 4, 8)),
        ("wy_block_d", cfg.wy_block_d, GDN_CHUNK_WY_BLOCK_D_VALUES),
        ("wy_warps", cfg.wy_warps, (2, 4, 8)),
        ("scan_block_v", cfg.scan_block_v, GDN_BLOCK_V_VALUES),
        ("scan_warps", cfg.scan_warps, GDN_WARP_COUNTS),
        ("scan_stages", cfg.scan_stages, GDN_CHUNK_STAGE_COUNTS),
        ("out_block_k", cfg.out_block_k, GDN_CHUNK_BLOCK_K_VALUES),
        ("out_block_v", cfg.out_block_v, GDN_BLOCK_V_VALUES),
        ("out_warps", cfg.out_warps, GDN_WARP_COUNTS),
        ("out_stages", cfg.out_stages, GDN_CHUNK_STAGE_COUNTS),
    )
    for field_name, val, allowed in checks:
        if type(val) is not int or val not in allowed:
            raise ValueError(f"{label}: {field_name} must be in {allowed}, got {val!r}")
    if not isinstance(cfg.out_pre_decay_q, bool):
        raise ValueError(f"{label}: out_pre_decay_q must be a bool, got {cfg.out_pre_decay_q!r}")


def validate_gdn_chunk_tuning(tuning: GdnChunkTuning, *, label: str = "gdn_chunk") -> None:
    """Validate completeness and bounds for a ``GdnChunkTuning`` rule table."""
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    for rule in tuning.rules:
        if rule.dtype is not None and rule.dtype not in GDN_CHUNK_DTYPE_KEYS:
            raise ValueError(
                f"{label}: dtype must be in {GDN_CHUNK_DTYPE_KEYS} or None, got {rule.dtype!r}"
            )
        if rule.max_block_k is not None and (
            type(rule.max_block_k) is not int or rule.max_block_k not in GDN_CHUNK_BLOCK_K_VALUES
        ):
            raise ValueError(
                f"{label}: max_block_k must be in {GDN_CHUNK_BLOCK_K_VALUES} or None, "
                f"got {rule.max_block_k!r}"
            )
        if rule.max_d_v is not None and (type(rule.max_d_v) is not int or rule.max_d_v < 1):
            raise ValueError(
                f"{label}: max_d_v must be a positive int or None, got {rule.max_d_v!r}"
            )
        validate_gdn_chunk_config(rule.cfg, label=label)
    last = tuning.rules[-1]
    if last.dtype is not None or last.max_block_k is not None or last.max_d_v is not None:
        raise ValueError(f"{label}: rules must end with an unconditional catch-all rule")


def match_gdn_chunk_config(
    rules: Sequence[GdnChunkRule],
    *,
    dtype: str,
    block_k: int,
    d_v: int,
) -> GdnChunkConfig:
    """Match the first ``GdnChunkRule`` covering ``(dtype, block_k, d_v)``."""
    for rule in rules:
        if (
            (rule.dtype is None or rule.dtype == dtype)
            and (rule.max_block_k is None or block_k <= rule.max_block_k)
            and (rule.max_d_v is None or d_v <= rule.max_d_v)
        ):
            return rule.cfg
    return rules[-1].cfg


__all__ = [
    "CONV1D_BLOCK_C_VALUES",
    "CONV1D_PREFILL_BLOCK_T_VALUES",
    "CONV1D_WARP_COUNTS",
    "GDN_BLOCK_V_VALUES",
    "GDN_CHUNK_BLOCK_K_VALUES",
    "GDN_CHUNK_DTYPE_KEYS",
    "GDN_CHUNK_PREP_BLOCK_T_VALUES",
    "GDN_CHUNK_STAGE_COUNTS",
    "GDN_CHUNK_WY_BLOCK_D_VALUES",
    "GDN_WARP_COUNTS",
    "Conv1dConfig",
    "Conv1dRule",
    "Conv1dTuning",
    "GdnChunkConfig",
    "GdnChunkRule",
    "GdnChunkTuning",
    "match_conv1d_config",
    "match_gdn_chunk_config",
    "next_pow2",
    "validate_conv1d_config",
    "validate_conv1d_tuning",
    "validate_gdn_chunk_config",
    "validate_gdn_chunk_tuning",
]
