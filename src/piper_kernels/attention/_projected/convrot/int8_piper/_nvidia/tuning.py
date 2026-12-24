"""NVIDIA SM8x/SM12x V2 closed-vocabulary tuning schema and loader for sparse projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    TileConfig,
    TileSpec,
    TraitTable,
    TraitTableSpec,
    TraitValue,
    TuningSchema,
)

from ..contracts import HEAD_DIM_VALUES

_DEFAULT_SMEM_CAP_BYTES = 98_304


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA Triton projection schedules for sparse ConvRot INT8 Q/K/V."""

    query: TraitTable[TileConfig]
    key: TraitTable[TileConfig]
    value: TraitTable[TileConfig]


def _check_nv_tile_smem(cfg: TileConfig, arch: str | None) -> None:
    smem_cap = (
        AcceleratorTarget("cuda", arch).max_shared_mem_bytes if arch is not None else None
    ) or _DEFAULT_SMEM_CAP_BYTES
    smem_bytes = (cfg.block_m + cfg.block_n) * cfg.block_k * max(1, cfg.num_stages - 1)
    if smem_bytes > smem_cap:
        raise ValueError(
            f"{arch or 'nvidia'}: Triton projection {cfg.block_m}x{cfg.block_n}x{cfg.block_k} "
            f"stages={cfg.num_stages} requires {smem_bytes} B SMEM > {smem_cap} B cap"
        )


def _check_head_dim_block_n(key: tuple[TraitValue, ...], cfg: TileConfig, arch: str | None) -> None:
    head_dim = int(key[0])
    allowed_n = (head_dim, 2 * head_dim)
    if cfg.block_n not in allowed_n:
        raise ValueError(
            f"{arch or 'nvidia'}[head_dim={head_dim}]: block_n={cfg.block_n} must be in "
            f"{allowed_n} (1 or 2 heads per program)"
        )


def _stage_spec(*, block_m_values: tuple[int, ...]) -> TraitTableSpec:
    return TraitTableSpec(
        traits=("head_dim",),
        keys=tuple((d,) for d in HEAD_DIM_VALUES),
        leaf=TileSpec(
            block_m_values=block_m_values,
            block_n_values=(64, 128, 256),
            block_k_values=(64, 128),
            num_warps_values=(4, 8),
            num_stages_values=(2, 3, 4),
            group_size_m_values=(0, 8),
            extra_check=_check_nv_tile_smem,
        ),
        key_check=_check_head_dim_block_n,
    )


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "query": _stage_spec(block_m_values=(64,)),
        "key": _stage_spec(block_m_values=(64, 128)),
        "value": _stage_spec(block_m_values=(64, 128)),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an NVIDIA sparse tuning table."""
    SCHEMA.validate(tuning, arch=arch)


def gluon_kernel_variant(target: AcceleratorTarget) -> Literal["gluon_tma", "gluon_async_copy"]:
    """Select TMA vs cp.async for NVIDIA's fixed D128 Gluon sparse projection kernels."""
    return "gluon_tma" if target.supports_tma else "gluon_async_copy"


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "gluon_kernel_variant",
    "resolve_arch_tuning",
    "validate_tuning",
]
