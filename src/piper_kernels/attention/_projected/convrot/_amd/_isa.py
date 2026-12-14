"""Fixed RDNA4 Gluon projection fragment constants, eligibility, and tuning validators."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from piper_kernels._triton.targets import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION,
)

from .._launch import ProjectionOperation

TILE_ROWS = 64
QUERY_SCALE_ROWS = 32
GLUON_BLOCK_M = 2 * TILE_ROWS
GLUON_BLOCK_K = 64
GLUON_NUM_WARPS = 8
GLUON_NUM_STAGES = 2
GLUON_GROUP_M = 8
GLUON_ACCUMULATOR_SEED = GFX1201_INT8_ACCUMULATOR_SEED
GLUON_ACCUMULATOR_SEED_MIN_K = GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION
GLUON_ROTARY_DIMS: dict[int, tuple[int, ...]] = {
    64: (0, 32, 48, 64),
    128: (0, 32, 64, 96, 128),
}

AMD_KERNEL_VALUES: tuple[str, ...] = ("triton", "gluon")
COMPLETENESS_CASES: tuple[tuple[int, bool], ...] = (
    (64, True),
    (64, False),
    (128, True),
    (128, False),
)


class AmdProjectionConfigLike(Protocol):
    """Structural contract for pure-data AMD RDNA4 ConvRot projection config records."""

    @property
    def kernel(self) -> str: ...
    @property
    def block_m(self) -> int: ...
    @property
    def block_k(self) -> int: ...
    @property
    def heads_per_program(self) -> int: ...
    @property
    def num_warps(self) -> int: ...
    @property
    def num_stages(self) -> int: ...
    @property
    def group_m(self) -> int: ...
    @property
    def lds_only_fences(self) -> bool: ...
    @property
    def waves_per_eu(self) -> str | None: ...


class ProjectionRuleLike[ConfigT](Protocol):
    """Structural contract for first-match ``(head_dim, gluon_eligible)`` rules."""

    @property
    def cfg(self) -> ConfigT: ...
    @property
    def head_dim(self) -> int | None: ...
    @property
    def gluon_eligible(self) -> bool | None: ...


def supports_head_dim(head_dim: int) -> bool:
    """Head widths handled by the RDNA4 projection schedules."""
    return head_dim in (64, 128)


def supports_gluon(
    operation: ProjectionOperation,
    *,
    head_dim: int,
    input_features: int,
    heads: int,
    rotary_dim: int = 0,
    operands_aligned: bool = True,
) -> bool:
    """Return whether RDNA4's 128x128 4x2 Gluon kernels cover these operands."""
    if not operands_aligned or head_dim not in (64, 128):
        return False
    if input_features < GLUON_BLOCK_K or input_features % GLUON_BLOCK_K != 0:
        return False
    heads_per_program = 128 // head_dim
    if heads <= 0 or heads % heads_per_program != 0:
        return False
    if operation == "value":
        return True
    return rotary_dim in GLUON_ROTARY_DIMS[head_dim]


def match_projection_rule[ConfigT](
    rules: Sequence[ProjectionRuleLike[ConfigT]],
    *,
    head_dim: int,
    gluon_eligible: bool,
    label: str,
) -> ConfigT:
    """Return the first matching config for ``(head_dim, gluon_eligible)``."""
    for rule in rules:
        if (rule.head_dim is None or rule.head_dim == head_dim) and (
            rule.gluon_eligible is None or rule.gluon_eligible is gluon_eligible
        ):
            return rule.cfg
    raise ValueError(
        f"No matching {label} rule for (head_dim={head_dim}, gluon_eligible={gluon_eligible})"
    )


def validate_projection_config(  # noqa: PLR0913 - parameterized over leaf Triton domains
    cfg: AmdProjectionConfigLike,
    *,
    head_dim: int | None = None,
    gluon_eligible: bool | None = None,
    head_dim_values: tuple[int, ...],
    waves_per_eu_values: tuple[str | None, ...],
    block_m_values: tuple[int, ...],
    block_k_values: tuple[int, ...],
    heads_per_program_values: tuple[int, ...],
    num_warps_values: tuple[int, ...],
    num_stages_values: tuple[int, ...],
    group_m_values: tuple[int, ...] | None,
    label: str = "amd",
) -> None:
    """Validate physical hardware, tile geometry, and ABI invariants for one AMD config."""
    if cfg.kernel not in AMD_KERNEL_VALUES:
        raise ValueError(f"{label}: kernel must be in {AMD_KERNEL_VALUES}, got {cfg.kernel!r}")
    if type(cfg.lds_only_fences) is not bool:
        raise ValueError(f"{label}: lds_only_fences must be bool, got {cfg.lds_only_fences!r}")
    if cfg.waves_per_eu not in waves_per_eu_values:
        raise ValueError(
            f"{label}: waves_per_eu must be in {waves_per_eu_values}, got {cfg.waves_per_eu!r}"
        )
    if cfg.kernel == "triton":
        if cfg.waves_per_eu is not None:
            raise ValueError(
                f"{label}: Triton projection does not support waves_per_eu={cfg.waves_per_eu!r}"
            )
        for name, value, allowed in (
            ("block_m", cfg.block_m, block_m_values),
            ("block_k", cfg.block_k, block_k_values),
            ("heads_per_program", cfg.heads_per_program, heads_per_program_values),
            ("num_warps", cfg.num_warps, num_warps_values),
            ("num_stages", cfg.num_stages, num_stages_values),
        ):
            if type(value) is not int or value not in allowed:
                raise ValueError(f"{label}: Triton {name} must be in {allowed}, got {value!r}")
        if type(cfg.group_m) is not int or (
            cfg.group_m not in group_m_values if group_m_values is not None else cfg.group_m < 0
        ):
            expected = f"in {group_m_values}" if group_m_values is not None else ">= 0"
            raise ValueError(f"{label}: Triton group_m must be {expected}, got {cfg.group_m!r}")
        return
    if head_dim not in head_dim_values:
        raise ValueError(
            f"{label}: AMD Gluon projection requires head_dim in {head_dim_values}, "
            f"got {head_dim!r}"
        )
    if gluon_eligible is not True:
        raise ValueError(
            f"{label}: AMD Gluon projection requires gluon_eligible=True, got {gluon_eligible!r}"
        )
    expected_gluon = (
        GLUON_BLOCK_M,
        GLUON_BLOCK_K,
        128 // head_dim,
        GLUON_NUM_WARPS,
        GLUON_NUM_STAGES,
        GLUON_GROUP_M,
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


def validate_projection_stage[ConfigT: AmdProjectionConfigLike](
    rules: Sequence[ProjectionRuleLike[ConfigT]],
    *,
    head_dim_values: tuple[int, ...],
    validate_cfg: Callable[..., None],
    match_label: str,
    label: str,
) -> None:
    """Validate rule schema, config invariants, and fallback completeness for one AMD stage."""
    if not rules:
        raise ValueError(f"{label}: rules must be non-empty")
    for idx, rule in enumerate(rules):
        rule_label = f"{label}.rules[{idx}]"
        if rule.head_dim is not None and (
            type(rule.head_dim) is not int or rule.head_dim not in head_dim_values
        ):
            raise ValueError(
                f"{rule_label}: head_dim must be None or in {head_dim_values}, "
                f"got {rule.head_dim!r}"
            )
        if rule.gluon_eligible is not None and type(rule.gluon_eligible) is not bool:
            raise ValueError(
                f"{rule_label}: gluon_eligible must be None or bool, got {rule.gluon_eligible!r}"
            )
        validate_cfg(
            rule.cfg,
            head_dim=rule.head_dim,
            gluon_eligible=rule.gluon_eligible,
            label=rule_label,
        )
    for head_dim, gluon_eligible in COMPLETENESS_CASES:
        matched = match_projection_rule(
            rules,
            head_dim=head_dim,
            gluon_eligible=gluon_eligible,
            label=match_label,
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


__all__ = [
    "AMD_KERNEL_VALUES",
    "COMPLETENESS_CASES",
    "GLUON_ACCUMULATOR_SEED",
    "GLUON_ACCUMULATOR_SEED_MIN_K",
    "GLUON_BLOCK_K",
    "GLUON_BLOCK_M",
    "GLUON_GROUP_M",
    "GLUON_NUM_STAGES",
    "GLUON_NUM_WARPS",
    "GLUON_ROTARY_DIMS",
    "QUERY_SCALE_ROWS",
    "TILE_ROWS",
    "AmdProjectionConfigLike",
    "ProjectionRuleLike",
    "match_projection_rule",
    "supports_gluon",
    "supports_head_dim",
    "validate_projection_config",
    "validate_projection_stage",
]
