"""NVIDIA SM8x and SM12x tuning schema, matchers, and JSON loader for sparse projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ..contracts import HEAD_DIM_VALUES

_GLUON_BLOCK_M = 128
_GLUON_BLOCK_K = 64
_GLUON_HEADS_PER_PROGRAM = 1
_GLUON_NUM_WARPS = 4
_GLUON_NUM_STAGES = 3
_GLUON_GROUP_M = 0

_VALID_KERNELS = ("gluon_async_copy", "gluon_tma", "triton")
_VALID_TRITON_BLOCK_K = (32, 64, 128)
_VALID_TRITON_HEADS_PER_PROGRAM = (1, 2)
_VALID_TRITON_WARPS = (2, 4, 8)
_COMPLETENESS_CASES: tuple[tuple[int, bool], ...] = ((64, False), (128, True), (128, False))


@dataclass(frozen=True, slots=True)
class NvidiaProjectionConfig:
    """NVIDIA kernel choice and tile geometry for one sparse Q/K/V projection rule."""

    kernel: str
    block_m: int
    block_k: int
    heads_per_program: int
    num_warps: int
    num_stages: int
    group_m: int = 0
    round_rsqrt_to_nearest: bool = True


@dataclass(frozen=True, slots=True)
class NvidiaProjectionRule:
    """First-match NVIDIA sparse projection rule over ``(d, gluon_eligible)``."""

    d: int
    cfg: NvidiaProjectionConfig
    gluon_eligible: bool | None = None


@dataclass(frozen=True, slots=True)
class NvidiaProjectionTuning:
    """Ordered first-match NVIDIA rule table for one projection stage."""

    rules: tuple[NvidiaProjectionRule, ...]


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning profile for sparse ConvRot INT8 Q/K/V projections."""

    query: NvidiaProjectionTuning
    key: NvidiaProjectionTuning
    value: NvidiaProjectionTuning


def match_projection_rule(
    tuning: NvidiaProjectionTuning,
    *,
    head_dim: int,
    gluon_eligible: bool,
) -> NvidiaProjectionConfig:
    """Return the first ``NvidiaProjectionConfig`` matching ``(head_dim, gluon_eligible)``."""
    for rule in tuning.rules:
        if rule.d != head_dim:
            continue
        if rule.gluon_eligible is not None and rule.gluon_eligible != gluon_eligible:
            continue
        return rule.cfg
    raise ValueError(
        f"No NVIDIA sparse projection rule matched head_dim={head_dim}, "
        f"gluon_eligible={gluon_eligible}"
    )


def _validate_int(value: object, *, name: str, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label}: {name} must be an int, got {value!r}")
    return value


def _validate_gluon_cfg(
    cfg: NvidiaProjectionConfig,
    *,
    d: int,
    gluon_eligible: bool | None,
    supports_tma: bool | None,
    label: str,
) -> None:
    if cfg.kernel == "gluon_tma" and supports_tma is False:
        raise ValueError(f"{label}: gluon_tma requires TMA support")
    if d != 128:
        raise ValueError(f"{label}: NVIDIA Gluon requires d=128, got d={d}")
    if gluon_eligible is not True:
        raise ValueError(f"{label}: NVIDIA Gluon requires gluon_eligible=True")
    if (
        cfg.block_m != _GLUON_BLOCK_M
        or cfg.block_k != _GLUON_BLOCK_K
        or cfg.heads_per_program != _GLUON_HEADS_PER_PROGRAM
        or cfg.num_warps != _GLUON_NUM_WARPS
        or cfg.num_stages != _GLUON_NUM_STAGES
        or cfg.group_m != _GLUON_GROUP_M
    ):
        raise ValueError(
            f"{label}: NVIDIA Gluon requires 128x64, hpp=1, warps=4, stages=3, group_m=0, "
            f"got {cfg!r}"
        )


def _validate_triton_cfg(
    cfg: NvidiaProjectionConfig,
    *,
    operation: str,
    label: str,
) -> None:
    allowed_block_m = (64,) if operation == "query" else (64, 128)
    if cfg.block_m not in allowed_block_m:
        raise ValueError(
            f"{label}: Triton {operation} block_m must be in {allowed_block_m}, got {cfg.block_m}"
        )
    if cfg.block_k not in _VALID_TRITON_BLOCK_K:
        raise ValueError(
            f"{label}: Triton block_k must be in {_VALID_TRITON_BLOCK_K}, got {cfg.block_k}"
        )
    if cfg.heads_per_program not in _VALID_TRITON_HEADS_PER_PROGRAM:
        raise ValueError(
            f"{label}: Triton heads_per_program must be in {_VALID_TRITON_HEADS_PER_PROGRAM}, "
            f"got {cfg.heads_per_program}"
        )
    if cfg.num_warps not in _VALID_TRITON_WARPS:
        raise ValueError(
            f"{label}: Triton num_warps must be in {_VALID_TRITON_WARPS}, got {cfg.num_warps}"
        )
    if not 1 <= cfg.num_stages <= 4:
        raise ValueError(f"{label}: Triton num_stages must be in [1, 4], got {cfg.num_stages}")
    if cfg.group_m < 0:
        raise ValueError(f"{label}: Triton group_m must be >= 0, got {cfg.group_m}")


def _validate_rule(
    rule: NvidiaProjectionRule,
    *,
    operation: str,
    supports_tma: bool | None,
    label: str,
) -> None:
    d = _validate_int(rule.d, name="d", label=label)
    if d not in HEAD_DIM_VALUES:
        raise ValueError(f"{label}: d must be one of {HEAD_DIM_VALUES}, got {d!r}")
    if rule.gluon_eligible is not None and not isinstance(rule.gluon_eligible, bool):
        raise ValueError(
            f"{label}: gluon_eligible must be bool or None, got {rule.gluon_eligible!r}"
        )
    cfg = rule.cfg
    if cfg.kernel not in _VALID_KERNELS:
        raise ValueError(f"{label}: kernel must be one of {_VALID_KERNELS}, got {cfg.kernel!r}")
    if not isinstance(cfg.round_rsqrt_to_nearest, bool):
        raise ValueError(f"{label}: round_rsqrt_to_nearest must be a bool")
    for field_name in (
        "block_m",
        "block_k",
        "heads_per_program",
        "num_warps",
        "num_stages",
        "group_m",
    ):
        _validate_int(getattr(cfg, field_name), name=field_name, label=label)

    if cfg.kernel != "triton":
        _validate_gluon_cfg(
            cfg,
            d=d,
            gluon_eligible=rule.gluon_eligible,
            supports_tma=supports_tma,
            label=label,
        )
    else:
        _validate_triton_cfg(cfg, operation=operation, label=label)


def _validate_stage_tuning(
    tuning: NvidiaProjectionTuning,
    *,
    operation: str,
    supports_tma: bool | None,
    label: str,
) -> None:
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    for idx, rule in enumerate(tuning.rules):
        _validate_rule(
            rule,
            operation=operation,
            supports_tma=supports_tma,
            label=f"{label}.rules[{idx}]",
        )
    for head_dim, gluon_eligible in _COMPLETENESS_CASES:
        matched = match_projection_rule(
            tuning,
            head_dim=head_dim,
            gluon_eligible=gluon_eligible,
        )
        if not gluon_eligible and matched.kernel != "triton":
            raise ValueError(
                f"{label}: ({head_dim}, gluon_eligible=False) must resolve to 'triton', "
                f"got {matched.kernel!r}"
            )


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an NVIDIA sparse tuning table."""
    if arch is not None and arch not in SUPPORTED_NVIDIA_ARCHITECTURES:
        raise ValueError(f"Unsupported NVIDIA architecture {arch!r}")
    label = arch or "nvidia"
    supports_tma = AcceleratorTarget("cuda", arch).supports_tma if arch is not None else None
    for operation, stage in (
        ("query", tuning.query),
        ("key", tuning.key),
        ("value", tuning.value),
    ):
        _validate_stage_tuning(
            stage,
            operation=operation,
            supports_tma=supports_tma,
            label=f"{label}.{operation}",
        )


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaProjectionConfig",
    "NvidiaProjectionRule",
    "NvidiaProjectionTuning",
    "match_projection_rule",
    "resolve_arch_tuning",
    "validate_tuning",
]
