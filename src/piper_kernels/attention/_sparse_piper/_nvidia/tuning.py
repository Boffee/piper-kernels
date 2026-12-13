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
    """NVIDIA paired-K128 Gluon attention tile, warp, and register-cap config."""

    block_m: int
    num_warps: int
    max_registers: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaAttentionRule:
    """First-match attention schedule rule over ``(d, skip_dense_routing, coarse, seq, budget)``."""

    d: int
    cfg: NvidiaAttentionConfig
    skip_dense_routing: bool | None = None
    has_coarse_residual: bool | None = None
    min_seq: int | None = None
    min_selected_key_rows: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaAttentionTuning:
    """NVIDIA transport choice (TMA vs ``cp.async``) and attention rule table."""

    use_tma: bool
    rules: tuple[NvidiaAttentionRule, ...]


@dataclass(frozen=True, slots=True)
class NvidiaPrepConfig:
    """NVIDIA full-keep routing bypass and fused Q/K summary preparation crossovers."""

    skip_dense_routing_d64: bool
    fused_prep_min_seq_d64: int
    fused_prep_min_seq_d128: int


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
    query_rows: int,
    key_rows: int,
    skip_dense_routing: bool,
    has_coarse_residual: bool,
    selected_key_rows: int,
) -> NvidiaAttentionConfig:
    """Return the first ``NvidiaAttentionConfig`` matching the launch regime."""
    min_rows = min(query_rows, key_rows)
    for rule in tuning.rules:
        if rule.d != head_dim:
            continue
        if rule.skip_dense_routing is not None and rule.skip_dense_routing != skip_dense_routing:
            continue
        if rule.has_coarse_residual is not None and rule.has_coarse_residual != has_coarse_residual:
            continue
        if rule.min_seq is not None and min_rows < rule.min_seq:
            continue
        if (
            rule.min_selected_key_rows is not None
            and selected_key_rows < rule.min_selected_key_rows
        ):
            continue
        return rule.cfg
    raise ValueError(
        f"No NVIDIA attention rule matched head_dim={head_dim}, query_rows={query_rows}, "
        f"key_rows={key_rows}, skip_dense_routing={skip_dense_routing}, "
        f"has_coarse_residual={has_coarse_residual}, selected_key_rows={selected_key_rows}"
    )


def match_skip_dense_routing(prep: NvidiaPrepConfig, *, head_dim: int) -> bool:
    """Return whether full-keep traversal skips the route list for ``head_dim``."""
    return prep.skip_dense_routing_d64 if head_dim == 64 else False


def match_use_fused_prep(prep: NvidiaPrepConfig, *, head_dim: int, sequence_length: int) -> bool:
    """Return whether Q/K quantization fuses min/max routing summaries."""
    threshold = prep.fused_prep_min_seq_d64 if head_dim == 64 else prep.fused_prep_min_seq_d128
    return sequence_length >= threshold


def _validate_attention_rule(
    rule: NvidiaAttentionRule,
    *,
    use_tma: bool,
    label: str,
) -> None:
    if rule.d not in SUPPORTED_TUNING_HEAD_DIMS:
        raise ValueError(f"{label}: d must be one of {SUPPORTED_TUNING_HEAD_DIMS}, got {rule.d}")
    if rule.skip_dense_routing is not None and not isinstance(rule.skip_dense_routing, bool):
        raise ValueError(f"{label}: skip_dense_routing must be bool or None")
    if rule.has_coarse_residual is not None and not isinstance(rule.has_coarse_residual, bool):
        raise ValueError(f"{label}: has_coarse_residual must be bool or None")
    if rule.d == 128 and rule.skip_dense_routing is True:
        raise ValueError(f"{label}: skip_dense_routing=True is unsupported for D128")
    if rule.min_seq is not None and (isinstance(rule.min_seq, bool) or rule.min_seq < 0):
        raise ValueError(f"{label}: min_seq must be >= 0, got {rule.min_seq!r}")
    if rule.min_selected_key_rows is not None and (
        isinstance(rule.min_selected_key_rows, bool) or rule.min_selected_key_rows < 0
    ):
        raise ValueError(
            f"{label}: min_selected_key_rows must be >= 0, got {rule.min_selected_key_rows!r}"
        )
    cfg = rule.cfg
    block_m_ok = cfg.block_m == 64 or (
        use_tma
        and cfg.block_m == 128
        and rule.d == 64
        and rule.skip_dense_routing is True
        and rule.has_coarse_residual is False
    )
    if not block_m_ok:
        raise ValueError(
            f"{label}: invalid block_m={cfg.block_m} for use_tma={use_tma}, d={rule.d}, "
            f"skip_dense_routing={rule.skip_dense_routing}, "
            f"has_coarse_residual={rule.has_coarse_residual}"
        )
    warps_ok = cfg.num_warps == 4 or (
        use_tma and cfg.num_warps == 2 and rule.d == 64 and cfg.block_m == 64
    )
    if not warps_ok:
        raise ValueError(
            f"{label}: invalid num_warps={cfg.num_warps} for use_tma={use_tma}, "
            f"d={rule.d}, block_m={cfg.block_m}"
        )
    if cfg.max_registers is not None and (
        isinstance(cfg.max_registers, bool)
        or not _MIN_MAX_REGISTERS <= cfg.max_registers <= _MAX_MAX_REGISTERS
    ):
        raise ValueError(
            f"{label}: max_registers must be None or in "
            f"[{_MIN_MAX_REGISTERS}, {_MAX_MAX_REGISTERS}], got {cfg.max_registers!r}"
        )


def _validate_attention_tuning(
    tuning: NvidiaAttentionTuning,
    *,
    arch: str | None,
    label: str,
) -> None:
    if not isinstance(tuning.use_tma, bool):
        raise ValueError(f"{label}: use_tma must be a bool, got {tuning.use_tma!r}")
    if arch is not None:
        supports_tma = AcceleratorTarget("cuda", arch).supports_tma
        if tuning.use_tma and not supports_tma:
            raise ValueError(f"{label}: use_tma=True requires TMA support, invalid for {arch}")
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    catchall_dims: set[int] = set()
    for idx, rule in enumerate(tuning.rules):
        _validate_attention_rule(rule, use_tma=tuning.use_tma, label=f"{label}.rules[{idx}]")
        if (
            rule.skip_dense_routing is None
            and rule.has_coarse_residual is None
            and rule.min_seq is None
            and rule.min_selected_key_rows is None
        ):
            catchall_dims.add(rule.d)
    missing = set(SUPPORTED_TUNING_HEAD_DIMS) - catchall_dims
    if missing:
        raise ValueError(
            f"{label}: missing catch-all attention rules for head_dims {sorted(missing)}"
        )


def _validate_prep_config(cfg: NvidiaPrepConfig, *, label: str) -> None:
    if not isinstance(cfg.skip_dense_routing_d64, bool):
        raise ValueError(f"{label}: skip_dense_routing_d64 must be a bool")
    for name, value in (
        ("fused_prep_min_seq_d64", cfg.fused_prep_min_seq_d64),
        ("fused_prep_min_seq_d128", cfg.fused_prep_min_seq_d128),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{label}: {name} must be a non-negative int, got {value!r}")


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and hardware-capability invariants for an NVIDIA tuning table."""
    if arch is not None and arch not in SUPPORTED_NVIDIA_ARCHITECTURES:
        raise ValueError(f"Unsupported NVIDIA architecture {arch!r}")
    label = arch or "nvidia"
    supports_tma = AcceleratorTarget("cuda", arch).supports_tma if arch is not None else None
    validate_minmax_score_tuning(
        tuning.minmax_score,
        label=f"{label}.minmax_score",
        allow_disabled=(supports_tma is None or not supports_tma),
        allow_enabled=(supports_tma is None or supports_tma),
        require_lds_only_fences=False,
    )
    _validate_attention_tuning(tuning.attention, arch=arch, label=f"{label}.attention")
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
    "match_skip_dense_routing",
    "match_use_fused_prep",
    "resolve_arch_tuning",
    "validate_tuning",
]
