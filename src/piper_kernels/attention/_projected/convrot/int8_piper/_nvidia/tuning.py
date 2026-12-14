"""Triton-free NVIDIA SM89/SM12x tuning schemas and tables for dense ConvRot INT8 projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ..._nvidia import _isa as nvidia_isa
from ..contracts import HEAD_DIM_VALUES

TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()

NVIDIA_KERNEL_VALUES: tuple[str, ...] = nvidia_isa.NVIDIA_KERNEL_VALUES
COMPLETENESS_CASES: tuple[tuple[int, bool], ...] = nvidia_isa.COMPLETENESS_CASES
TRITON_BLOCK_K_VALUES: tuple[int, ...] = (64, 128)
TRITON_HEADS_PER_PROGRAM_VALUES: tuple[int, ...] = (1, 2)
TRITON_NUM_WARPS_VALUES: tuple[int, ...] = (4, 8)
TRITON_NUM_STAGES_VALUES: tuple[int, ...] = (2, 3, 4)
TRITON_GROUP_M_VALUES: tuple[int, ...] = (0, 4, 8)
VALUE_MEAN_BLOCK_N_VALUES: tuple[int, ...] = (32, 64, 128, 256)
_MATCH_LABEL = "NVIDIA dense ConvRot INT8 projection"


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


def match_projection_rule(
    tuning: NvidiaProjectionTuning,
    *,
    head_dim: int,
    gluon_eligible: bool,
) -> NvidiaProjectionConfig:
    """Return the first matching ``NvidiaProjectionConfig`` for ``(head_dim, gluon_eligible)``."""
    return nvidia_isa.match_projection_rule(
        tuning.rules,
        head_dim=head_dim,
        gluon_eligible=gluon_eligible,
        label=_MATCH_LABEL,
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
    if cfg.value_mean_block_n is not None and (
        type(cfg.value_mean_block_n) is not int
        or cfg.value_mean_block_n not in VALUE_MEAN_BLOCK_N_VALUES
    ):
        raise ValueError(
            f"{label}: value_mean_block_n must be None or in {VALUE_MEAN_BLOCK_N_VALUES}, "
            f"got {cfg.value_mean_block_n!r}"
        )
    nvidia_isa.validate_projection_config(
        cfg,
        arch=arch,
        head_dim=head_dim,
        gluon_eligible=gluon_eligible,
        block_m_values=(64,),
        block_k_values=TRITON_BLOCK_K_VALUES,
        heads_per_program_values=TRITON_HEADS_PER_PROGRAM_VALUES,
        num_warps_values=TRITON_NUM_WARPS_VALUES,
        num_stages_values=TRITON_NUM_STAGES_VALUES,
        group_m_values=TRITON_GROUP_M_VALUES,
        label=label,
    )


def validate_tuning(arch_tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate all NVIDIA dense ConvRot INT8 projection invariants for one GPU table."""
    base_label = f"convrot_int8_piper._nvidia[{arch or '?'}]"
    validate_cfg = partial(validate_projection_config, arch=arch)
    for stage_name, stage_tuning in (
        ("query", arch_tuning.query),
        ("key", arch_tuning.key),
        ("value", arch_tuning.value),
    ):
        nvidia_isa.validate_projection_stage(
            stage_tuning.rules,
            head_dim_values=HEAD_DIM_VALUES,
            validate_cfg=validate_cfg,
            match_label=_MATCH_LABEL,
            label=f"{base_label}.{stage_name}",
        )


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
