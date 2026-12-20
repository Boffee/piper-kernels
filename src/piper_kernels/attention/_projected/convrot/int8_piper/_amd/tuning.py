"""AMD RDNA4 tuning schema, matchers, and JSON loader for sparse ConvRot INT8 projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ..._amd import _isa as amd_isa
from ..contracts import HEAD_DIM_VALUES, ProjectionOperation

_WAVES_PER_EU_VALUES: tuple[str | None, ...] = (None, "4,8", "6,8")
_TRITON_BLOCK_K_VALUES: tuple[int, ...] = (32, 64, 128)
_TRITON_HEADS_PER_PROGRAM_VALUES: tuple[int, ...] = (1, 2)
_TRITON_NUM_WARPS_VALUES: tuple[int, ...] = (2, 4, 8)
_TRITON_NUM_STAGES_VALUES: tuple[int, ...] = (1, 2, 3, 4)
_MATCH_LABEL = "AMD sparse projection"


@dataclass(frozen=True, slots=True)
class AmdProjectionConfig:
    """AMD RDNA4 kernel choice and tile geometry for one sparse Q/K/V projection rule."""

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
    """First-match AMD RDNA4 sparse projection rule over ``(head_dim, gluon_eligible)``."""

    cfg: AmdProjectionConfig
    head_dim: int | None = None
    gluon_eligible: bool | None = None


@dataclass(frozen=True, slots=True)
class AmdProjectionTuning:
    """Ordered first-match AMD RDNA4 rule table for one projection stage."""

    rules: tuple[AmdProjectionRule, ...]


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning profile for sparse ConvRot INT8 Q/K/V projections."""

    query: AmdProjectionTuning
    key: AmdProjectionTuning
    value: AmdProjectionTuning


def match_projection_rule(
    tuning: AmdProjectionTuning,
    *,
    head_dim: int,
    gluon_eligible: bool,
) -> AmdProjectionConfig:
    """Return the first ``AmdProjectionConfig`` matching ``(head_dim, gluon_eligible)``."""
    return amd_isa.match_projection_rule(
        tuning.rules,
        head_dim=head_dim,
        gluon_eligible=gluon_eligible,
        label=_MATCH_LABEL,
    )


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD RDNA4 tuning table."""
    if arch is not None and arch not in SUPPORTED_AMD_ARCHITECTURES:
        raise ValueError(f"Unsupported AMD RDNA4 architecture {arch!r}")
    label = arch or "amd"
    for operation, stage in (
        ("query", tuning.query),
        ("key", tuning.key),
        ("value", tuning.value),
    ):
        validate_cfg = partial(
            amd_isa.validate_projection_config,
            head_dim_values=HEAD_DIM_VALUES,
            waves_per_eu_values=_WAVES_PER_EU_VALUES,
            block_m_values=(64,) if operation == "query" else (64, 128),
            block_k_values=_TRITON_BLOCK_K_VALUES,
            heads_per_program_values=_TRITON_HEADS_PER_PROGRAM_VALUES,
            num_warps_values=_TRITON_NUM_WARPS_VALUES,
            num_stages_values=_TRITON_NUM_STAGES_VALUES,
            group_m_values=None,
        )
        amd_isa.validate_projection_stage(
            stage.rules,
            head_dim_values=HEAD_DIM_VALUES,
            validate_cfg=validate_cfg,
            match_label=_MATCH_LABEL,
            label=f"{label}.{operation}",
        )


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)
for _arch_name, _arch_table in ARCH_TUNINGS.items():
    validate_tuning(_arch_table, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


def resolve_gluon_compile_options(
    operation: ProjectionOperation,
    *,
    head_dim: int = 128,
    rotary_dim: int = 0,
    mask_rows: bool = False,
    mask_block_lengths: bool = False,
    mean_pool_summary: bool = False,
    emit_summaries: bool = True,
    waves_per_eu: str | None = None,
    lds_only_fence_attrs: tuple[tuple[str, str], ...] = (),
) -> dict[str, object]:
    """Build RDNA4 Gluon compiler options (occupancy hints, LDS fences, FP fusion)."""
    use_occupancy_hint = operation != "key" or (
        head_dim == 64
        or (
            rotary_dim < 128
            and (not mask_rows or mask_block_lengths or mean_pool_summary or not emit_summaries)
        )
    )
    attrs = lds_only_fence_attrs
    if use_occupancy_hint and waves_per_eu is not None:
        attrs = (("amdgpu-waves-per-eu", waves_per_eu), *attrs)
    options: dict[str, object] = {"llvm_fn_attrs": attrs} if attrs else {}
    if operation == "key":
        options["enable_fp_fusion"] = False
    return options


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdProjectionConfig",
    "AmdProjectionRule",
    "AmdProjectionTuning",
    "match_projection_rule",
    "resolve_arch_tuning",
    "resolve_gluon_compile_options",
    "validate_tuning",
]
