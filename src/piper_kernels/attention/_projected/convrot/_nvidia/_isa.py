"""Fixed NVIDIA Gluon projection fragment constants, eligibility, and tuning validators."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from piper_kernels._triton.targets import AcceleratorTarget

from .._launch import ProjectionOperation

# The Gluon feature layout and register epilogues compile against this fixed tile.
HEAD_DIM = 128
GLUON_BLOCK_M = 128
GLUON_BLOCK_K = 64
GLUON_NUM_WARPS = 4
GLUON_NUM_STAGES = 3

NVIDIA_KERNEL_VALUES: tuple[str, ...] = ("triton", "gluon_async_copy", "gluon_tma")
COMPLETENESS_CASES: tuple[tuple[int, bool], ...] = ((64, False), (128, True), (128, False))


class NvidiaProjectionConfigLike(Protocol):
    """Structural contract for pure-data NVIDIA ConvRot projection config records."""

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
    def round_rsqrt_to_nearest(self) -> bool: ...


class ProjectionRuleLike[ConfigT](Protocol):
    """Structural contract for first-match ``(head_dim, gluon_eligible)`` rules."""

    @property
    def cfg(self) -> ConfigT: ...
    @property
    def head_dim(self) -> int | None: ...
    @property
    def gluon_eligible(self) -> bool | None: ...


def supports_gluon(
    operation: ProjectionOperation,
    *,
    input_features: int,
    head_dim: int,
    rotary_dim: int,
    operands_aligned: bool,
) -> bool:
    """Return whether NVIDIA's D128 Gluon projection fragments cover these operands.

    Gluon's Q/K epilogue pairs RoPE features within registers, so Q/K need rotary widths
    in multiples of 32; V has no RoPE. Whole K64 slices and 16-byte-aligned contiguous
    operands keep ``cp.async`` and TMA loads valid.
    """
    return (
        head_dim == HEAD_DIM
        and input_features % GLUON_BLOCK_K == 0
        and (operation == "value" or rotary_dim % 32 == 0)
        and operands_aligned
    )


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
    cfg: NvidiaProjectionConfigLike,
    *,
    arch: str | None = None,
    head_dim: int | None = None,
    gluon_eligible: bool | None = None,
    block_m_values: tuple[int, ...],
    block_k_values: tuple[int, ...],
    heads_per_program_values: tuple[int, ...],
    num_warps_values: tuple[int, ...],
    num_stages_values: tuple[int, ...],
    group_m_values: tuple[int, ...] | None,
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
    if cfg.kernel == "triton":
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
    if head_dim != HEAD_DIM:
        raise ValueError(
            f"{label}: NVIDIA Gluon projection requires head_dim={HEAD_DIM}, got {head_dim!r}"
        )
    if gluon_eligible is not True:
        raise ValueError(
            f"{label}: NVIDIA Gluon projection requires gluon_eligible=True, got {gluon_eligible!r}"
        )
    expected_gluon = (GLUON_BLOCK_M, GLUON_BLOCK_K, 1, GLUON_NUM_WARPS, GLUON_NUM_STAGES, 0)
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


def validate_projection_stage[ConfigT: NvidiaProjectionConfigLike](
    rules: Sequence[ProjectionRuleLike[ConfigT]],
    *,
    head_dim_values: tuple[int, ...],
    validate_cfg: Callable[..., None],
    match_label: str,
    label: str,
) -> None:
    """Validate rule schema, config invariants, and fallback completeness for one NVIDIA stage."""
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
        if head_dim != HEAD_DIM and matched.kernel != "triton":
            raise ValueError(
                f"{label}: head_dim={head_dim} must resolve to 'triton', got {matched.kernel!r}"
            )


__all__ = [
    "COMPLETENESS_CASES",
    "GLUON_BLOCK_K",
    "GLUON_BLOCK_M",
    "GLUON_NUM_STAGES",
    "GLUON_NUM_WARPS",
    "HEAD_DIM",
    "NVIDIA_KERNEL_VALUES",
    "NvidiaProjectionConfigLike",
    "ProjectionRuleLike",
    "match_projection_rule",
    "supports_gluon",
    "validate_projection_config",
    "validate_projection_stage",
]
