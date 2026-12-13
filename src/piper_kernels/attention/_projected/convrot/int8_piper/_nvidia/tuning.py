"""Triton-free NVIDIA SM89/SM12x tuning schemas and tables for dense ConvRot INT8 projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ..._nvidia import _isa as nvidia_isa
from ..contracts import HEAD_DIM_VALUES

TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()

NVIDIA_KERNEL_VALUES: tuple[str, ...] = ("triton", "gluon_async_copy", "gluon_tma")
TRITON_BLOCK_K_VALUES: tuple[int, ...] = (64, 128)
TRITON_HEADS_PER_PROGRAM_VALUES: tuple[int, ...] = (1, 2)
TRITON_NUM_WARPS_VALUES: tuple[int, ...] = (4, 8)
TRITON_NUM_STAGES_VALUES: tuple[int, ...] = (2, 3, 4)
TRITON_GROUP_M_VALUES: tuple[int, ...] = (0, 4, 8)
VALUE_MEAN_BLOCK_N_VALUES: tuple[int, ...] = (32, 64, 128, 256)
COMPLETENESS_CASES: tuple[tuple[int, bool], ...] = ((64, False), (128, True), (128, False))


@dataclass(frozen=True, slots=True)
class NvidiaProjectionConfig:
    """Leaf NVIDIA dense ConvRot INT8 projection kernel and tiling knobs."""

    kernel: str
    block_m: int
    block_k: int
    heads_per_program: int
    num_warps: int
    num_stages: int
    group_m: int = 0
    round_rsqrt_to_nearest: bool = True
    value_mean_block_n: int | None = 32


@dataclass(frozen=True, slots=True)
class NvidiaProjectionRule:
    """First-match rule over ``(head_dim, gluon_eligible)`` for NVIDIA dense projections."""

    cfg: NvidiaProjectionConfig
    head_dim: int | None = None
    gluon_eligible: bool | None = None


@dataclass(frozen=True, slots=True)
class NvidiaProjectionTuning:
    """Per-operation rule table for one NVIDIA dense projection stage."""

    rules: tuple[NvidiaProjectionRule, ...]


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete NVIDIA per-architecture tuning bundle for dense ConvRot INT8 projections."""

    query: NvidiaProjectionTuning
    key: NvidiaProjectionTuning
    value: NvidiaProjectionTuning


def _rule_matches(
    rule: NvidiaProjectionRule,
    *,
    head_dim: int,
    gluon_eligible: bool,
) -> bool:
    return (rule.head_dim is None or rule.head_dim == head_dim) and (
        rule.gluon_eligible is None or rule.gluon_eligible is gluon_eligible
    )


def match_projection_rule(
    tuning: NvidiaProjectionTuning,
    *,
    head_dim: int,
    gluon_eligible: bool,
) -> NvidiaProjectionConfig:
    """Return the first matching ``NvidiaProjectionConfig`` for ``(head_dim, gluon_eligible)``."""
    for rule in tuning.rules:
        if _rule_matches(rule, head_dim=head_dim, gluon_eligible=gluon_eligible):
            return rule.cfg
    raise ValueError(
        "No matching NVIDIA dense ConvRot INT8 projection rule for "
        f"(head_dim={head_dim}, gluon_eligible={gluon_eligible})"
    )


def _validate_triton_config(cfg: NvidiaProjectionConfig, *, label: str) -> None:
    if type(cfg.block_m) is not int or cfg.block_m != 64:
        raise ValueError(f"{label}: Triton projection requires block_m=64, got {cfg.block_m!r}")
    if type(cfg.block_k) is not int or cfg.block_k not in TRITON_BLOCK_K_VALUES:
        raise ValueError(
            f"{label}: Triton block_k must be in {TRITON_BLOCK_K_VALUES}, got {cfg.block_k!r}"
        )
    if (
        type(cfg.heads_per_program) is not int
        or cfg.heads_per_program not in TRITON_HEADS_PER_PROGRAM_VALUES
    ):
        raise ValueError(
            f"{label}: Triton heads_per_program must be in {TRITON_HEADS_PER_PROGRAM_VALUES}, "
            f"got {cfg.heads_per_program!r}"
        )
    if type(cfg.num_warps) is not int or cfg.num_warps not in TRITON_NUM_WARPS_VALUES:
        raise ValueError(
            f"{label}: Triton num_warps must be in {TRITON_NUM_WARPS_VALUES}, got {cfg.num_warps!r}"
        )
    if type(cfg.num_stages) is not int or cfg.num_stages not in TRITON_NUM_STAGES_VALUES:
        raise ValueError(
            f"{label}: Triton num_stages must be in {TRITON_NUM_STAGES_VALUES}, "
            f"got {cfg.num_stages!r}"
        )
    if type(cfg.group_m) is not int or cfg.group_m not in TRITON_GROUP_M_VALUES:
        raise ValueError(
            f"{label}: Triton group_m must be in {TRITON_GROUP_M_VALUES}, got {cfg.group_m!r}"
        )


def validate_projection_config(
    cfg: NvidiaProjectionConfig,
    *,
    arch: str | None = None,
    head_dim: int | None = None,
    gluon_eligible: bool | None = None,
    label: str = "nvidia",
) -> None:
    """Validate physical hardware, tile geometry, and ABI invariants for one NVIDIA config."""
    if cfg.kernel not in NVIDIA_KERNEL_VALUES:
        raise ValueError(f"{label}: kernel must be in {NVIDIA_KERNEL_VALUES}, got {cfg.kernel!r}")
    if (
        cfg.kernel == "gluon_tma"
        and arch is not None
        and not AcceleratorTarget("cuda", arch).supports_tma
    ):
        raise ValueError(f"{label}: gluon_tma requires TMA hardware (unsupported on {arch!r})")
    if type(cfg.round_rsqrt_to_nearest) is not bool:
        raise ValueError(
            f"{label}: round_rsqrt_to_nearest must be bool, got {cfg.round_rsqrt_to_nearest!r}"
        )
    if cfg.value_mean_block_n is not None and (
        type(cfg.value_mean_block_n) is not int
        or cfg.value_mean_block_n not in VALUE_MEAN_BLOCK_N_VALUES
    ):
        raise ValueError(
            f"{label}: value_mean_block_n must be None or in {VALUE_MEAN_BLOCK_N_VALUES}, "
            f"got {cfg.value_mean_block_n!r}"
        )
    if cfg.kernel == "triton":
        _validate_triton_config(cfg, label=label)
        return
    if head_dim != nvidia_isa.HEAD_DIM:
        raise ValueError(
            f"{label}: NVIDIA Gluon projection requires head_dim={nvidia_isa.HEAD_DIM}, "
            f"got {head_dim!r}"
        )
    if gluon_eligible is not True:
        raise ValueError(
            f"{label}: NVIDIA Gluon projection requires gluon_eligible=True, got {gluon_eligible!r}"
        )
    expected_gluon = (
        nvidia_isa.GLUON_BLOCK_M,
        nvidia_isa.GLUON_BLOCK_K,
        1,
        nvidia_isa.GLUON_NUM_WARPS,
        nvidia_isa.GLUON_NUM_STAGES,
        0,
    )
    actual = (
        cfg.block_m,
        cfg.block_k,
        cfg.heads_per_program,
        cfg.num_warps,
        cfg.num_stages,
        cfg.group_m,
    )
    if actual != expected_gluon or any(type(v) is not int for v in actual):
        raise ValueError(
            f"{label}: NVIDIA Gluon projection requires "
            f"(bm, bk, hpp, warps, stages, gm)={expected_gluon}, got {actual!r}"
        )


def _validate_stage_tuning(
    stage_tuning: NvidiaProjectionTuning,
    *,
    arch: str | None,
    label: str,
) -> None:
    if not stage_tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    for idx, rule in enumerate(stage_tuning.rules):
        rule_label = f"{label}.rules[{idx}]"
        if rule.head_dim is not None and (
            type(rule.head_dim) is not int or rule.head_dim not in HEAD_DIM_VALUES
        ):
            raise ValueError(
                f"{rule_label}: head_dim must be None or in {HEAD_DIM_VALUES}, "
                f"got {rule.head_dim!r}"
            )
        if rule.gluon_eligible is not None and type(rule.gluon_eligible) is not bool:
            raise ValueError(
                f"{rule_label}: gluon_eligible must be None or bool, got {rule.gluon_eligible!r}"
            )
        validate_projection_config(
            rule.cfg,
            arch=arch,
            head_dim=rule.head_dim,
            gluon_eligible=rule.gluon_eligible,
            label=rule_label,
        )
    for head_dim, gluon_eligible in COMPLETENESS_CASES:
        matched = match_projection_rule(
            stage_tuning,
            head_dim=head_dim,
            gluon_eligible=gluon_eligible,
        )
        if not gluon_eligible and matched.kernel != "triton":
            raise ValueError(
                f"{label}: (head_dim={head_dim}, gluon_eligible=False) must resolve to 'triton', "
                f"got {matched.kernel!r}"
            )
        if head_dim != nvidia_isa.HEAD_DIM and matched.kernel != "triton":
            raise ValueError(
                f"{label}: head_dim={head_dim} must resolve to 'triton', got {matched.kernel!r}"
            )


def validate_tuning(arch_tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate all NVIDIA dense ConvRot INT8 projection invariants for one GPU table."""
    base_label = f"convrot_int8_piper._nvidia[{arch or '?'}]"
    for stage_name, stage_tuning in (
        ("query", arch_tuning.query),
        ("key", arch_tuning.key),
        ("value", arch_tuning.value),
    ):
        _validate_stage_tuning(stage_tuning, arch=arch, label=f"{base_label}.{stage_name}")


ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)
for _arch_name, _arch_table in ARCH_TUNINGS.items():
    validate_tuning(_arch_table, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the NVIDIA dense projection tuning table for ``target``, or ``None``."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "COMPLETENESS_CASES",
    "NVIDIA_KERNEL_VALUES",
    "TRITON_BLOCK_K_VALUES",
    "TRITON_GROUP_M_VALUES",
    "TRITON_HEADS_PER_PROGRAM_VALUES",
    "TRITON_NUM_STAGES_VALUES",
    "TRITON_NUM_WARPS_VALUES",
    "TUNING_DATA_PATH",
    "VALUE_MEAN_BLOCK_N_VALUES",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaProjectionConfig",
    "NvidiaProjectionRule",
    "NvidiaProjectionTuning",
    "match_projection_rule",
    "resolve_arch_tuning",
    "validate_projection_config",
    "validate_tuning",
]
