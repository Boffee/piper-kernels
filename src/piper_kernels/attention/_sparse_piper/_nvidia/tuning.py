"""NVIDIA SM8x and SM12x tuning schema, matchers, and JSON loader for Sparse Piper."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    SUPPORTED_TUNING_HEAD_DIMS,
    MinmaxScoreConfig,
    MinmaxScoreRule,
    MinmaxScoreTuning,
    match_minmax_score_config,
    validate_minmax_score_tuning,
)

_MIN_MAX_REGISTERS = 64
_MAX_MAX_REGISTERS = 255


@dataclass(frozen=True, slots=True)
class NvidiaAttentionConfig:
    """NVIDIA Unified K64/K128 direct-MMA Gluon attention schedule and register-cap config."""

    paired_k128: bool = False
    max_registers: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaAttentionRule:
    """First-match NVIDIA attention schedule rule keyed by ``d``."""

    d: int
    cfg: NvidiaAttentionConfig


@dataclass(frozen=True, slots=True)
class NvidiaAttentionTuning:
    """NVIDIA direct-MMA ``cp.async`` attention rule table."""

    rules: tuple[NvidiaAttentionRule, ...]


@dataclass(frozen=True, slots=True)
class NvidiaPrepConfig:
    """NVIDIA fused Q/K summary preparation sequence-length crossovers."""

    fused_prep_min_seq_d64: int
    fused_prep_min_seq_d128: int
    fused_prep_min_seq_d256: int


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning profile for Sparse Piper Attention."""

    minmax_score: MinmaxScoreTuning
    attention: NvidiaAttentionTuning
    prep: NvidiaPrepConfig


def match_attention_rule(
    tuning: NvidiaAttentionTuning,
    *,
    head_dim: int,
) -> NvidiaAttentionConfig:
    """Return the first ``NvidiaAttentionConfig`` matching ``head_dim``."""
    for rule in tuning.rules:
        if rule.d == head_dim:
            return rule.cfg
    raise ValueError(f"No NVIDIA attention rule matched head_dim={head_dim}")


def match_use_fused_prep(prep: NvidiaPrepConfig, *, head_dim: int, sequence_length: int) -> bool:
    """Return whether Q/K quantization fuses min/max routing summaries."""
    if head_dim == 64:
        threshold = prep.fused_prep_min_seq_d64
    elif head_dim == 128:
        threshold = prep.fused_prep_min_seq_d128
    else:
        threshold = prep.fused_prep_min_seq_d256
    return sequence_length >= threshold


def _validate_attention_rule(rule: NvidiaAttentionRule, *, label: str) -> None:
    if rule.d not in SUPPORTED_TUNING_HEAD_DIMS:
        raise ValueError(f"{label}: d must be one of {SUPPORTED_TUNING_HEAD_DIMS}, got {rule.d}")
    cfg = rule.cfg
    if type(cfg.paired_k128) is not bool:
        raise ValueError(f"{label}: paired_k128 must be a bool, got {cfg.paired_k128!r}")
    if cfg.paired_k128 and rule.d == 256:
        raise ValueError(f"{label}: paired_k128=True is unsupported for d=256")
    if cfg.max_registers is not None and (
        isinstance(cfg.max_registers, bool)
        or not _MIN_MAX_REGISTERS <= cfg.max_registers <= _MAX_MAX_REGISTERS
    ):
        raise ValueError(
            f"{label}: max_registers must be None or in "
            f"[{_MIN_MAX_REGISTERS}, {_MAX_MAX_REGISTERS}], got {cfg.max_registers!r}"
        )


def _validate_attention_tuning(tuning: NvidiaAttentionTuning, *, label: str) -> None:
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    seen_dims: set[int] = set()
    for idx, rule in enumerate(tuning.rules):
        _validate_attention_rule(rule, label=f"{label}.rules[{idx}]")
        seen_dims.add(rule.d)
    missing = set(SUPPORTED_TUNING_HEAD_DIMS) - seen_dims
    if missing:
        raise ValueError(f"{label}: missing attention rules for head_dims {sorted(missing)}")


def _validate_prep_config(cfg: NvidiaPrepConfig, *, label: str) -> None:
    for name, value in (
        ("fused_prep_min_seq_d64", cfg.fused_prep_min_seq_d64),
        ("fused_prep_min_seq_d128", cfg.fused_prep_min_seq_d128),
        ("fused_prep_min_seq_d256", cfg.fused_prep_min_seq_d256),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{label}: {name} must be a non-negative int, got {value!r}")


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and hardware-capability invariants for an NVIDIA tuning table."""
    if arch is not None and arch not in SUPPORTED_NVIDIA_ARCHITECTURES:
        raise ValueError(f"Unsupported NVIDIA architecture {arch!r}")
    label = arch or "nvidia"
    validate_minmax_score_tuning(
        tuning.minmax_score,
        label=f"{label}.minmax_score",
        allow_disabled=True,
        allow_enabled=True,
        require_lds_only_fences=False,
    )
    _validate_attention_tuning(tuning.attention, label=f"{label}.attention")
    _validate_prep_config(tuning.prep, label=f"{label}.prep")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"prep"})
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "MinmaxScoreConfig",
    "MinmaxScoreRule",
    "MinmaxScoreTuning",
    "NvidiaArchTuning",
    "NvidiaAttentionConfig",
    "NvidiaAttentionRule",
    "NvidiaAttentionTuning",
    "NvidiaPrepConfig",
    "match_attention_rule",
    "match_minmax_score_config",
    "match_use_fused_prep",
    "resolve_arch_tuning",
    "validate_tuning",
]
