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

AMD_KERNEL_VALUES: tuple[str, ...] = amd_isa.AMD_KERNEL_VALUES
COMPLETENESS_CASES: tuple[tuple[int, bool], ...] = amd_isa.COMPLETENESS_CASES
WAVES_PER_EU_VALUES: tuple[str | None, ...] = (None, "4,8", "6,8", "8,8")
TRITON_BLOCK_K_VALUES: tuple[int, ...] = (64, 128)
TRITON_HEADS_PER_PROGRAM_VALUES: tuple[int, ...] = (1, 2)
TRITON_NUM_WARPS_VALUES: tuple[int, ...] = (4, 8)
TRITON_NUM_STAGES_VALUES: tuple[int, ...] = (1, 2, 3)
TRITON_GROUP_M_VALUES: tuple[int, ...] = (0, 4, 8)
_MATCH_LABEL = "AMD dense ConvRot INT8 projection"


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


def match_projection_rule(
    tuning: AmdProjectionTuning,
    *,
    head_dim: int,
    gluon_eligible: bool,
) -> AmdProjectionConfig:
    """Return the first matching ``AmdProjectionConfig`` for ``(head_dim, gluon_eligible)``."""
    return amd_isa.match_projection_rule(
        tuning.rules,
        head_dim=head_dim,
        gluon_eligible=gluon_eligible,
        label=_MATCH_LABEL,
    )


def validate_projection_config(
    cfg: AmdProjectionConfig,
    *,
    head_dim: int | None = None,
    gluon_eligible: bool | None = None,
    label: str = "amd",
) -> None:
    """Validate physical hardware, tile geometry, and ABI invariants for one AMD config."""
    amd_isa.validate_projection_config(
        cfg,
        head_dim=head_dim,
        gluon_eligible=gluon_eligible,
        head_dim_values=HEAD_DIM_VALUES,
        waves_per_eu_values=WAVES_PER_EU_VALUES,
        block_m_values=(amd_isa.TILE_ROWS,),
        block_k_values=TRITON_BLOCK_K_VALUES,
        heads_per_program_values=TRITON_HEADS_PER_PROGRAM_VALUES,
        num_warps_values=TRITON_NUM_WARPS_VALUES,
        num_stages_values=TRITON_NUM_STAGES_VALUES,
        group_m_values=TRITON_GROUP_M_VALUES,
        label=label,
    )


def validate_tuning(arch_tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate all AMD RDNA4 dense ConvRot INT8 projection invariants for one GPU table."""
    base_label = f"convrot_int8_piper._amd[{arch or '?'}]"
    for stage_name, stage_tuning in (
        ("query", arch_tuning.query),
        ("key", arch_tuning.key),
        ("value", arch_tuning.value),
    ):
        amd_isa.validate_projection_stage(
            stage_tuning.rules,
            head_dim_values=HEAD_DIM_VALUES,
            validate_cfg=validate_projection_config,
            match_label=_MATCH_LABEL,
            label=f"{base_label}.{stage_name}",
        )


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
