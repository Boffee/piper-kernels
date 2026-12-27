"""NVIDIA SM80+ V2 closed-vocabulary tuning schema and loader for ConvRot Trellis linear."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    DispatchThreshold,
    ThresholdSpec,
    TraitTable,
    TraitTableSpec,
    TuningSchema,
    WarpTileConfig,
    WarpTileSpec,
    WaveSchedule,
    WaveScheduleSpec,
)

_GEMV_BLOCK_SIZES: tuple[int, ...] = (64, 128, 256)
_GEMV_MAX_ROWS_LIMIT = 8
_GEMV_BLOCK_K = 128
_GEMM_BLOCK_M_VALUES: tuple[int, ...] = (16, 32, 64, 128, 256)
_GEMM_BLOCK_N_VALUES: tuple[int, ...] = (32, 64)
_GEMM_MAX_BLOCK_K = 128
_DEFAULT_OPTIN_SMEM_BYTES = 98_304
# block_m=256 spills 4 B on bs=128 uniform Split-K and already has (128, 64) to split M for free.
GEMM_SPLITK_MAX_BLOCK_M = 128


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA V2 tuning table for ConvRot Trellis linear."""

    gemv: TraitTable[WarpTileConfig]
    gemm: WaveSchedule[WarpTileConfig]
    gemv_max_rows: DispatchThreshold
    gemm_max_rows: DispatchThreshold


def _check_nv_gemm_tile(cfg: WarpTileConfig, arch: str | None) -> None:
    label = arch or "nvidia"
    if cfg.num_warps > 32:
        raise ValueError(f"{label}: GEMM num_warps={cfg.num_warps} exceeds 32")
    if (
        cfg.block_m < 16 * cfg.warps_m
        or cfg.block_n < max(16, 8 * cfg.warps_n)
        or cfg.block_n < 2 * cfg.num_warps
    ):
        raise ValueError(f"{label}: GEMM warp grid ({cfg.warps_m}x{cfg.warps_n}) exceeds tile")
    smem_cap = (
        AcceleratorTarget("cuda", arch).max_shared_mem_bytes if arch is not None else None
    ) or _DEFAULT_OPTIN_SMEM_BYTES
    smem_bytes = 2 * (cfg.block_m + cfg.block_n) * _GEMM_MAX_BLOCK_K
    if smem_bytes > smem_cap:
        raise ValueError(
            f"{label}: GEMM {cfg.block_m}x{cfg.block_n} requires {smem_bytes} B SMEM > "
            f"{smem_cap} B cap"
        )


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "gemv": TraitTableSpec(
            traits=("block_size",),
            keys=tuple((bs,) for bs in _GEMV_BLOCK_SIZES),
            leaf=WarpTileSpec(
                block_m_values=(_GEMV_MAX_ROWS_LIMIT,),
                block_n_values=(1, 2, 4),
                block_k_values=(_GEMV_BLOCK_K,),
                warps_m_values=(1,),
                warps_n_values=(1,),
                warps_k_values=(1,),
                maxnreg_values=(None, 80, 96),
            ),
        ),
        "gemm": WaveScheduleSpec(
            tile=WarpTileSpec(
                block_m_values=_GEMM_BLOCK_M_VALUES,
                block_n_values=_GEMM_BLOCK_N_VALUES,
                block_k_values=(_GEMM_MAX_BLOCK_K,),
                warps_m_values=(1, 2, 4),
                warps_n_values=(2, 4),
                warps_k_values=(1,),
                maxnreg_values=(None, 64, 80, 96, 128),
                extra_check=_check_nv_gemm_tile,
            ),
        ),
        "gemv_max_rows": ThresholdSpec(
            min_limit=0,
            max_limit=_GEMV_MAX_ROWS_LIMIT,
            candidate_limits=(1, 2, 4, 6, 8),
        ),
        "gemm_max_rows": ThresholdSpec(
            min_limit=0,
            max_limit=768,
            candidate_limits=(128, 256, 384, 512, 768),
        ),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and cross-stage invariants for an NVIDIA Trellis linear table."""
    SCHEMA.validate(tuning, arch=arch)
    label = arch or "nvidia"
    if tuning.gemm_max_rows.limit != 0 and tuning.gemm_max_rows.limit <= tuning.gemv_max_rows.limit:
        raise ValueError(
            f"{label}: gemm_max_rows ({tuning.gemm_max_rows.limit}) must exceed "
            f"gemv_max_rows ({tuning.gemv_max_rows.limit})"
        )
    if not any(entry.config.block_m <= GEMM_SPLITK_MAX_BLOCK_M for entry in tuning.gemm.tiles):
        raise ValueError(
            f"{label}: gemm WaveSchedule must include at least one Split-K-eligible tile "
            f"(block_m <= {GEMM_SPLITK_MAX_BLOCK_M})"
        )


def target_supports_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports hardware PDL overlap for decode ``dp4a`` GEMV."""
    return target.supports_pdl


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)
for _arch_name, _arch_tuning in ARCH_TUNINGS.items():
    validate_tuning(_arch_tuning, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "GEMM_SPLITK_MAX_BLOCK_M",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "resolve_arch_tuning",
    "target_supports_pdl",
    "validate_tuning",
]
