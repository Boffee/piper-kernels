"""NVIDIA SM89/SM12x tuning schema, matchers, and JSON loader for sparse projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ..._nvidia import _isa as nvidia_isa
from ..contracts import HEAD_DIM_VALUES

_TRITON_BLOCK_K_VALUES: tuple[int, ...] = (32, 64, 128)
_TRITON_HEADS_PER_PROGRAM_VALUES: tuple[int, ...] = (1, 2)
_TRITON_NUM_WARPS_VALUES: tuple[int, ...] = (2, 4, 8)
_TRITON_NUM_STAGES_VALUES: tuple[int, ...] = (1, 2, 3, 4)
_MATCH_LABEL = "NVIDIA sparse projection"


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
    """First-match NVIDIA sparse projection rule over ``(head_dim, gluon_eligible)``."""

    cfg: NvidiaProjectionConfig
    head_dim: int | None = None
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
    return nvidia_isa.match_projection_rule(
        tuning.rules,
        head_dim=head_dim,
        gluon_eligible=gluon_eligible,
        label=_MATCH_LABEL,
    )


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an NVIDIA sparse tuning table."""
    if arch is not None and arch not in SUPPORTED_NVIDIA_ARCHITECTURES:
        raise ValueError(f"Unsupported NVIDIA architecture {arch!r}")
    label = arch or "nvidia"
    for operation, stage in (
        ("query", tuning.query),
        ("key", tuning.key),
        ("value", tuning.value),
    ):
        validate_cfg = partial(
            nvidia_isa.validate_projection_config,
            arch=arch,
            block_m_values=(64,) if operation == "query" else (64, 128),
            block_k_values=_TRITON_BLOCK_K_VALUES,
            heads_per_program_values=_TRITON_HEADS_PER_PROGRAM_VALUES,
            num_warps_values=_TRITON_NUM_WARPS_VALUES,
            num_stages_values=_TRITON_NUM_STAGES_VALUES,
            group_m_values=None,
        )
        nvidia_isa.validate_projection_stage(
            stage.rules,
            head_dim_values=HEAD_DIM_VALUES,
            validate_cfg=validate_cfg,
            match_label=_MATCH_LABEL,
            label=f"{label}.{operation}",
        )


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)
for _arch_name, _arch_table in ARCH_TUNINGS.items():
    validate_tuning(_arch_table, arch=_arch_name)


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
