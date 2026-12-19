"""Shared Triton-free tuning schemas, rule matchers, and invariant validators for recurrent ops."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

CONV1D_BLOCK_C_VALUES: tuple[int, ...] = (32, 64, 128, 256)
CONV1D_PREFILL_BLOCK_T_VALUES: tuple[int, ...] = (16, 32, 64)
CONV1D_WARP_COUNTS: tuple[int, ...] = (1, 2, 4, 8)

GDN_BLOCK_V_VALUES: tuple[int, ...] = (16, 32, 64, 128)
GDN_WARP_COUNTS: tuple[int, ...] = (2, 4, 8, 16)
GDN_RECURRENT_BLOCK_K_VALUES: tuple[int, ...] = (16, 32, 64, 128, 256)
GDN_CHUNK_DTYPE_KEYS: tuple[str, ...] = ("float16", "bfloat16", "float32")
GDN_CHUNK_BLOCK_K_VALUES: tuple[int, ...] = (16, 32, 64, 128)
GDN_CHUNK_PREP_BLOCK_T_VALUES: tuple[int, ...] = (8, 16, 32)
GDN_CHUNK_WY_BLOCK_D_VALUES: tuple[int, ...] = (32, 64, 128)
GDN_CHUNK_STAGE_COUNTS: tuple[int, ...] = (1, 2, 3, 4)


def next_pow2(n: int) -> int:
    """Return the smallest power of two ``>= n`` for positive integer ``n``."""
    return 1 << (n - 1).bit_length() if n > 1 else 1


def _check_int_choice(label: str, field: str, val: object, allowed: tuple[int, ...]) -> None:
    if type(val) is not int or val not in allowed:
        raise ValueError(f"{label}: {field} must be in {allowed}, got {val!r}")


def _check_opt_int_choice(label: str, field: str, val: object, allowed: tuple[int, ...]) -> None:
    if val is not None and (type(val) is not int or val not in allowed):
        raise ValueError(f"{label}: {field} must be in {allowed} or None, got {val!r}")


def _check_opt_pos_int(label: str, field: str, val: object) -> None:
    if val is not None and (type(val) is not int or val < 1):
        raise ValueError(f"{label}: {field} must be a positive int or None, got {val!r}")


def _check_bool(label: str, field: str, val: object, *, optional: bool = False) -> None:
    if (not optional or val is not None) and not isinstance(val, bool):
        suffix = " or None" if optional else ""
        raise ValueError(f"{label}: {field} must be a bool{suffix}, got {val!r}")


def _check_catch_all(label: str, rule: object, fields: tuple[str, ...]) -> None:
    if any(getattr(rule, name) is not None for name in fields):
        raise ValueError(f"{label}: rules must end with an unconditional catch-all rule")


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
class GdnRecurrentConfig:
    """Static leaf launch knobs for ``gdn_recurrent_kernel``."""

    block_v: int
    num_warps: int
    fuse_norm_split_v: bool = False


@dataclass(frozen=True, slots=True)
class GdnRecurrentRule:
    """First-match ``(block_k, d_v, has_rms_norm, seq_len, n_h)`` rule for recurrent GDN."""

    cfg: GdnRecurrentConfig
    max_block_k: int | None = None
    max_d_v: int | None = None
    has_rms_norm: bool | None = None
    max_seq_len: int | None = None
    max_n_h: int | None = None


@dataclass(frozen=True, slots=True)
class GdnRecurrentTuning:
    """Ordered rule table for recurrent GDN decode."""

    rules: tuple[GdnRecurrentRule, ...]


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
    """First-match ``(dtype, block_k, d_v, n_h)`` rule selecting a ``GdnChunkConfig``."""

    cfg: GdnChunkConfig
    dtype: str | None = None
    max_block_k: int | None = None
    max_d_v: int | None = None
    max_n_h: int | None = None


@dataclass(frozen=True, slots=True)
class GdnChunkTuning:
    """Ordered rule table for chunked GDN prefill."""

    rules: tuple[GdnChunkRule, ...]


def validate_conv1d_config(cfg: Conv1dConfig, *, label: str = "conv1d") -> None:
    """Validate physical and ABI invariants for one ``Conv1dConfig``."""
    _check_int_choice(label, "block_c", cfg.block_c, CONV1D_BLOCK_C_VALUES)
    _check_int_choice(label, "step_warps", cfg.step_warps, CONV1D_WARP_COUNTS)
    _check_int_choice(label, "prefill_block_t", cfg.prefill_block_t, CONV1D_PREFILL_BLOCK_T_VALUES)
    _check_int_choice(label, "prefill_warps", cfg.prefill_warps, CONV1D_WARP_COUNTS)


def validate_conv1d_tuning(tuning: Conv1dTuning, *, label: str = "conv1d") -> None:
    """Validate completeness and bounds for a ``Conv1dTuning`` rule table."""
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    for rule in tuning.rules:
        _check_opt_pos_int(label, "max_channels", rule.max_channels)
        validate_conv1d_config(rule.cfg, label=label)
    _check_catch_all(label, tuning.rules[-1], ("max_channels",))


def match_conv1d_config(rules: Sequence[Conv1dRule], *, channels: int) -> Conv1dConfig:
    """Match the first ``Conv1dRule`` covering ``channels``."""
    for rule in rules:
        if rule.max_channels is None or channels <= rule.max_channels:
            return rule.cfg
    return rules[-1].cfg


def validate_gdn_recurrent_config(cfg: GdnRecurrentConfig, *, label: str = "gdn_recurrent") -> None:
    """Validate physical and ABI invariants for one ``GdnRecurrentConfig``."""
    _check_int_choice(label, "block_v", cfg.block_v, GDN_BLOCK_V_VALUES)
    _check_int_choice(label, "num_warps", cfg.num_warps, GDN_WARP_COUNTS)
    _check_bool(label, "fuse_norm_split_v", cfg.fuse_norm_split_v)


def validate_gdn_recurrent_tuning(
    tuning: GdnRecurrentTuning, *, label: str = "gdn_recurrent"
) -> None:
    """Validate completeness and bounds for a ``GdnRecurrentTuning`` rule table."""
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    for rule in tuning.rules:
        _check_opt_int_choice(label, "max_block_k", rule.max_block_k, GDN_RECURRENT_BLOCK_K_VALUES)
        _check_opt_pos_int(label, "max_d_v", rule.max_d_v)
        _check_bool(label, "has_rms_norm", rule.has_rms_norm, optional=True)
        _check_opt_pos_int(label, "max_seq_len", rule.max_seq_len)
        _check_opt_pos_int(label, "max_n_h", rule.max_n_h)
        validate_gdn_recurrent_config(rule.cfg, label=label)
        if rule.cfg.fuse_norm_split_v and rule.has_rms_norm is False:
            raise ValueError(
                f"{label}: fuse_norm_split_v=True is unreachable with has_rms_norm=False"
            )
        if (
            rule.cfg.fuse_norm_split_v
            and rule.max_d_v is not None
            and rule.cfg.block_v >= rule.max_d_v
        ):
            raise ValueError(
                f"{label}: fuse_norm_split_v=True requires block_v < max_d_v, "
                f"got block_v={rule.cfg.block_v}, max_d_v={rule.max_d_v}"
            )
    _check_catch_all(
        label,
        tuning.rules[-1],
        ("max_block_k", "max_d_v", "has_rms_norm", "max_seq_len", "max_n_h"),
    )


def match_gdn_recurrent_config(
    rules: Sequence[GdnRecurrentRule],
    *,
    block_k: int,
    d_v: int,
    has_rms_norm: bool = False,
    seq_len: int = 1,
    n_h: int = 1,
) -> GdnRecurrentConfig:
    """Match the first ``GdnRecurrentRule`` covering the recurrent shape inputs."""
    for rule in rules:
        if (
            (rule.max_block_k is None or block_k <= rule.max_block_k)
            and (rule.max_d_v is None or d_v <= rule.max_d_v)
            and (rule.has_rms_norm is None or rule.has_rms_norm == has_rms_norm)
            and (rule.max_seq_len is None or seq_len <= rule.max_seq_len)
            and (rule.max_n_h is None or n_h <= rule.max_n_h)
        ):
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
        _check_int_choice(label, field_name, val, allowed)
    _check_bool(label, "out_pre_decay_q", cfg.out_pre_decay_q)


def validate_gdn_chunk_tuning(tuning: GdnChunkTuning, *, label: str = "gdn_chunk") -> None:
    """Validate completeness and bounds for a ``GdnChunkTuning`` rule table."""
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    for rule in tuning.rules:
        if rule.dtype is not None and rule.dtype not in GDN_CHUNK_DTYPE_KEYS:
            raise ValueError(
                f"{label}: dtype must be in {GDN_CHUNK_DTYPE_KEYS} or None, got {rule.dtype!r}"
            )
        _check_opt_int_choice(label, "max_block_k", rule.max_block_k, GDN_CHUNK_BLOCK_K_VALUES)
        _check_opt_pos_int(label, "max_d_v", rule.max_d_v)
        _check_opt_pos_int(label, "max_n_h", rule.max_n_h)
        validate_gdn_chunk_config(rule.cfg, label=label)
    _check_catch_all(label, tuning.rules[-1], ("dtype", "max_block_k", "max_d_v", "max_n_h"))


def match_gdn_chunk_config(
    rules: Sequence[GdnChunkRule],
    *,
    dtype: str,
    block_k: int,
    d_v: int,
    n_h: int = 1,
) -> GdnChunkConfig:
    """Match the first ``GdnChunkRule`` covering ``(dtype, block_k, d_v, n_h)``."""
    for rule in rules:
        if (
            (rule.dtype is None or rule.dtype == dtype)
            and (rule.max_block_k is None or block_k <= rule.max_block_k)
            and (rule.max_d_v is None or d_v <= rule.max_d_v)
            and (rule.max_n_h is None or n_h <= rule.max_n_h)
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
    "GDN_RECURRENT_BLOCK_K_VALUES",
    "GDN_WARP_COUNTS",
    "Conv1dConfig",
    "Conv1dRule",
    "Conv1dTuning",
    "GdnChunkConfig",
    "GdnChunkRule",
    "GdnChunkTuning",
    "GdnRecurrentConfig",
    "GdnRecurrentRule",
    "GdnRecurrentTuning",
    "match_conv1d_config",
    "match_gdn_chunk_config",
    "match_gdn_recurrent_config",
    "next_pow2",
    "validate_conv1d_config",
    "validate_conv1d_tuning",
    "validate_gdn_chunk_config",
    "validate_gdn_chunk_tuning",
    "validate_gdn_recurrent_config",
    "validate_gdn_recurrent_tuning",
]
