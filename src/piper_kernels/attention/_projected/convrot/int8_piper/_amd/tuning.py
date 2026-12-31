"""AMD RDNA4 V2 closed-vocabulary tuning schema and loader for sparse projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    TileConfig,
    TileSpec,
    TraitTable,
    TraitTableSpec,
    TraitValue,
    TuningSchema,
)

from ..contracts import HEAD_DIM_VALUES, ProjectionOperation

_AMD_KEY_GLUON_WAVES_PER_EU = "6,8"
_RDNA4_TRITON_MAX_BLOCK_N = 128


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 Triton projection schedules for sparse ConvRot INT8 Q/K/V."""

    query: TraitTable[TileConfig]
    key: TraitTable[TileConfig]
    value: TraitTable[TileConfig]


def _check_amd_head_dim_block_n(
    key: tuple[TraitValue, ...], cfg: TileConfig, arch: str | None
) -> None:
    head_dim = int(key[0])
    allowed_n = tuple(n for n in (head_dim, 2 * head_dim) if n <= _RDNA4_TRITON_MAX_BLOCK_N)
    if cfg.block_n not in allowed_n:
        raise ValueError(
            f"{arch or 'amd'}[head_dim={head_dim}]: block_n={cfg.block_n} must be in "
            f"{allowed_n} (RDNA4 wave32 Triton caps block_n at {_RDNA4_TRITON_MAX_BLOCK_N})"
        )


def _stage_spec(*, block_m_values: tuple[int, ...]) -> TraitTableSpec:
    return TraitTableSpec(
        traits=("head_dim",),
        keys=tuple((d,) for d in HEAD_DIM_VALUES),
        leaf=TileSpec(
            block_m_values=block_m_values,
            block_n_values=(64, 128),
            block_k_values=(64, 128),
            num_warps_values=(4, 8),
            num_stages_values=(2, 3),
            group_size_m_values=(0, 8),
        ),
        key_check=_check_amd_head_dim_block_n,
    )


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
    stages={
        "query": _stage_spec(block_m_values=(64,)),
        "key": _stage_spec(block_m_values=(64, 128)),
        "value": _stage_spec(block_m_values=(64, 128)),
    },
)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD RDNA4 tuning table."""
    SCHEMA.validate(tuning, arch=arch)


def gluon_waves_per_eu(operation: ProjectionOperation) -> str | None:
    """Return the static RDNA4 LLVM occupancy hint for Gluon projection ``operation``."""
    return _AMD_KEY_GLUON_WAVES_PER_EU if operation == "key" else None


def resolve_gluon_compile_options(
    operation: ProjectionOperation,
    *,
    head_dim: int = 128,
    rotary_dim: int = 0,
    mask_rows: bool = False,
    mask_block_lengths: bool = False,
    mean_pool_summary: bool = False,
    emit_summaries: bool = True,
    has_norm: bool = True,
    waves_per_eu: str | None = None,
    lds_only_fence_attrs: tuple[tuple[str, str], ...] = (),
) -> dict[str, object]:
    """Build RDNA4 Gluon compiler options (occupancy hints, LDS fences, FP fusion)."""
    # Without RMSNorm's barrier/reduction between dequantization and register-only
    # rotary_dim=64 RoPE, LLVM keeps more values live across the two K64 halves and
    # spills under the 6-8 waves/EU VGPR cap on key projections.
    use_occupancy_hint = operation != "key" or (
        (has_norm or rotary_dim != 64)
        and (
            head_dim == 64
            or (
                rotary_dim < 128
                and (not mask_rows or mask_block_lengths or mean_pool_summary or not emit_summaries)
            )
        )
    )
    attrs = lds_only_fence_attrs
    if use_occupancy_hint and waves_per_eu is not None:
        attrs = (("amdgpu-waves-per-eu", waves_per_eu), *attrs)
    options: dict[str, object] = {"llvm_fn_attrs": attrs} if attrs else {}
    if operation == "key":
        options["enable_fp_fusion"] = False
    return options


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "gluon_waves_per_eu",
    "resolve_arch_tuning",
    "resolve_gluon_compile_options",
    "validate_tuning",
]
