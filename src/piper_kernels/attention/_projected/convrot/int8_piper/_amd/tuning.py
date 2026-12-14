"""Triton-free AMD RDNA4 tuning schemas and tables for dense ConvRot INT8 projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ..._amd import _isa as amd_isa
from ..contracts import HEAD_DIM_VALUES

TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()

AMD_KERNEL_VALUES: tuple[str, ...] = ("triton", "gluon")
WAVES_PER_EU_VALUES: tuple[str | None, ...] = (None, "4,8", "6,8", "8,8")
TRITON_BLOCK_K_VALUES: tuple[int, ...] = (64, 128)
TRITON_HEADS_PER_PROGRAM_VALUES: tuple[int, ...] = (1, 2)
TRITON_NUM_WARPS_VALUES: tuple[int, ...] = (4, 8)
TRITON_NUM_STAGES_VALUES: tuple[int, ...] = (1, 2, 3)
TRITON_GROUP_M_VALUES: tuple[int, ...] = (0, 4, 8)
COMPLETENESS_CASES: tuple[tuple[int, bool], ...] = (
    (64, True),
    (64, False),
    (128, True),
    (128, False),
)


@dataclass(frozen=True, slots=True)
class AmdProjectionConfig:
    """Leaf AMD RDNA4 dense ConvRot INT8 projection kernel and tiling knobs."""

    kernel: str
    block_m: int
    block_k: int
    heads_per_program: int
    num_warps: int
    num_stages: int
    group_m: int = 8
    lds_only_fences: bool = True
    waves_per_eu: str | None = None


@dataclass(frozen=True, slots=True)
class AmdProjectionRule:
    """First-match rule over ``(head_dim, gluon_eligible)`` for AMD dense projections."""

    cfg: AmdProjectionConfig
    head_dim: int | None = None
    gluon_eligible: bool | None = None


@dataclass(frozen=True, slots=True)
class AmdProjectionTuning:
    """Per-operation rule table for one AMD dense projection stage."""

    rules: tuple[AmdProjectionRule, ...]


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete AMD per-architecture tuning bundle for dense ConvRot INT8 projections."""

    query: AmdProjectionTuning
    key: AmdProjectionTuning
    value: AmdProjectionTuning


def _rule_matches(
    rule: AmdProjectionRule,
    *,
    head_dim: int,
    gluon_eligible: bool,
) -> bool:
    return (rule.head_dim is None or rule.head_dim == head_dim) and (
        rule.gluon_eligible is None or rule.gluon_eligible is gluon_eligible
    )


def match_projection_rule(
    tuning: AmdProjectionTuning,
    *,
    head_dim: int,
    gluon_eligible: bool,
) -> AmdProjectionConfig:
    """Return the first matching ``AmdProjectionConfig`` for ``(head_dim, gluon_eligible)``."""
    for rule in tuning.rules:
        if _rule_matches(rule, head_dim=head_dim, gluon_eligible=gluon_eligible):
            return rule.cfg
    raise ValueError(
        "No matching AMD dense ConvRot INT8 projection rule for "
        f"(head_dim={head_dim}, gluon_eligible={gluon_eligible})"
    )


def _validate_triton_config(cfg: AmdProjectionConfig, *, label: str) -> None:
    if cfg.waves_per_eu is not None:
        raise ValueError(
            f"{label}: Triton projection does not support waves_per_eu={cfg.waves_per_eu!r}"
        )
    if type(cfg.block_m) is not int or cfg.block_m != amd_isa.TILE_ROWS:
        raise ValueError(
            f"{label}: Triton projection requires block_m={amd_isa.TILE_ROWS}, got {cfg.block_m!r}"
        )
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
    cfg: AmdProjectionConfig,
    *,
    head_dim: int | None = None,
    gluon_eligible: bool | None = None,
    label: str = "amd",
) -> None:
    """Validate physical hardware, tile geometry, and ABI invariants for one AMD config."""
    if cfg.kernel not in AMD_KERNEL_VALUES:
        raise ValueError(f"{label}: kernel must be in {AMD_KERNEL_VALUES}, got {cfg.kernel!r}")
    if type(cfg.lds_only_fences) is not bool:
        raise ValueError(f"{label}: lds_only_fences must be bool, got {cfg.lds_only_fences!r}")
    if cfg.waves_per_eu not in WAVES_PER_EU_VALUES:
        raise ValueError(
            f"{label}: waves_per_eu must be in {WAVES_PER_EU_VALUES}, got {cfg.waves_per_eu!r}"
        )
    if cfg.kernel == "triton":
        _validate_triton_config(cfg, label=label)
        return
    if head_dim not in HEAD_DIM_VALUES:
        raise ValueError(
            f"{label}: AMD Gluon projection requires head_dim in {HEAD_DIM_VALUES}, "
            f"got {head_dim!r}"
        )
    if gluon_eligible is not True:
        raise ValueError(
            f"{label}: AMD Gluon projection requires gluon_eligible=True, got {gluon_eligible!r}"
        )
    expected_gluon = (
        amd_isa.GLUON_BLOCK_M,
        amd_isa.GLUON_BLOCK_K,
        128 // head_dim,
        amd_isa.GLUON_NUM_WARPS,
        2,
        amd_isa.GLUON_GROUP_M,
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
            f"{label}: AMD Gluon projection requires "
            f"(bm, bk, hpp, warps, stages, gm)={expected_gluon}, got {actual!r}"
        )


def _validate_stage_tuning(
    stage_tuning: AmdProjectionTuning,
    *,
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
        if matched.kernel == "gluon" and matched.heads_per_program != 128 // head_dim:
            raise ValueError(
                f"{label}: head_dim={head_dim} Gluon requires heads_per_program="
                f"{128 // head_dim}, got {matched.heads_per_program!r}"
            )


def validate_tuning(arch_tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate all AMD RDNA4 dense ConvRot INT8 projection invariants for one GPU table."""
    base_label = f"convrot_int8_piper._amd[{arch or '?'}]"
    for stage_name, stage_tuning in (
        ("query", arch_tuning.query),
        ("key", arch_tuning.key),
        ("value", arch_tuning.value),
    ):
        _validate_stage_tuning(stage_tuning, label=f"{base_label}.{stage_name}")


ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)
for _arch_name, _arch_table in ARCH_TUNINGS.items():
    validate_tuning(_arch_table, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the AMD RDNA4 dense projection tuning table for ``target``, or ``None``."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "AMD_KERNEL_VALUES",
    "ARCH_TUNINGS",
    "COMPLETENESS_CASES",
    "TRITON_BLOCK_K_VALUES",
    "TRITON_GROUP_M_VALUES",
    "TRITON_HEADS_PER_PROGRAM_VALUES",
    "TRITON_NUM_STAGES_VALUES",
    "TRITON_NUM_WARPS_VALUES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "WAVES_PER_EU_VALUES",
    "AmdArchTuning",
    "AmdProjectionConfig",
    "AmdProjectionRule",
    "AmdProjectionTuning",
    "match_projection_rule",
    "resolve_arch_tuning",
    "validate_projection_config",
    "validate_tuning",
]
