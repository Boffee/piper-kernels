"""NVIDIA SM80+ V2 closed-vocabulary tuning schema and loader for ConvRot INT8 linear."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    DispatchThreshold,
    ThresholdSpec,
    TileConfig,
    TileSpec,
    TuningSchema,
    WaveSchedule,
    WaveScheduleSpec,
)

_GEMM_BLOCK_M_VALUES: tuple[int, ...] = (16, 32, 64, 128)
_GEMM_BLOCK_N_VALUES: tuple[int, ...] = (32, 64, 128, 256)
_GEMM_BLOCK_K_VALUES: tuple[int, ...] = (64, 128)
_GEMM_NUM_WARPS_VALUES: tuple[int, ...] = (4, 8)
_GEMM_NUM_STAGES_VALUES: tuple[int, ...] = (3, 4)
_GEMM_GROUP_M_VALUES: tuple[int, ...] = (0, 8, 16)
_GEMM_KERNEL_VALUES: tuple[str, ...] = ("triton", "gluon_async_copy", "gluon_tma")
_ASYNC_COPY_VALID_TILES: tuple[tuple[int, int], ...] = ((128, 128), (128, 256))
_TMA_TILE_SPEC = (128, 256, 64, 8, 3)  # (block_m, block_n, block_k, num_warps, num_stages)
_ASYNC_COPY_BLOCK_K = 64
_ASYNC_COPY_WARP_TILE = 64
_ASYNC_COPY_STAGES = (3, 4)
_DEFAULT_OPTIN_SMEM_BYTES = 98_304
_DP4A_GEMV_MAX_ROWS_LIMIT = 4
# Register-pressure ceilings (INT32 accumulators/thread) keeping Triton fallback / residual
# epilogues 0-spill on SM120+ (unaligned loads expand scalar address regs; residual epilogue
# holds base/gate/index/reusable pointers live across the store).
TRITON_UNALIGNED_MAX_ACCS_PER_THREAD = 32
TRITON_RESIDUAL_MAX_ACCS_PER_THREAD = 64


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA V2 tuning table for ConvRot INT8 linear."""

    gemm: WaveSchedule[TileConfig]
    multi_gemm: TileConfig
    dp4a_gemv_max_rows: DispatchThreshold


def _check_nv_gemm_tile(cfg: TileConfig, arch: str | None) -> None:
    label = arch or "nvidia"
    variant = cfg.variant
    if variant == "gluon_tma":
        if arch is not None and not AcceleratorTarget("cuda", arch).supports_tma:
            raise ValueError(f"{label}: gluon_tma requires TMA hardware")
        if (cfg.block_m, cfg.block_n, cfg.block_k, cfg.num_warps, cfg.num_stages) != _TMA_TILE_SPEC:
            raise ValueError("ConvRot TMA GEMM requires 128x256x64/8-warps with 3 stages")
        return
    if variant == "gluon_async_copy":
        expected_warps = (cfg.block_m // _ASYNC_COPY_WARP_TILE) * (
            cfg.block_n // _ASYNC_COPY_WARP_TILE
        )
        if (
            (cfg.block_m, cfg.block_n) not in _ASYNC_COPY_VALID_TILES
            or cfg.block_k != _ASYNC_COPY_BLOCK_K
            or cfg.num_warps != expected_warps
            or cfg.num_stages not in _ASYNC_COPY_STAGES
        ):
            raise ValueError(
                "ConvRot async-copy GEMM requires 128x128x64/4-warps or "
                "128x256x64/8-warps, with 3 or 4 stages"
            )
        return
    if cfg.group_size_m > 0 and cfg.block_m < 128:
        raise ValueError(
            f"{label}: Triton GEMM group_size_m={cfg.group_size_m} requires block_m >= 128"
        )
    smem_cap = (
        AcceleratorTarget("cuda", arch).max_shared_mem_bytes if arch is not None else None
    ) or _DEFAULT_OPTIN_SMEM_BYTES
    smem_bytes = (cfg.block_m + cfg.block_n) * cfg.block_k * max(1, cfg.num_stages - 1)
    if smem_bytes > smem_cap:
        raise ValueError(
            f"{label}: Triton GEMM {cfg.block_m}x{cfg.block_n}x{cfg.block_k} "
            f"stages={cfg.num_stages} requires {smem_bytes} B SMEM > {smem_cap} B cap"
        )


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "gemm": WaveScheduleSpec(
            tile=TileSpec(
                block_m_values=_GEMM_BLOCK_M_VALUES,
                block_n_values=_GEMM_BLOCK_N_VALUES,
                block_k_values=_GEMM_BLOCK_K_VALUES,
                num_warps_values=_GEMM_NUM_WARPS_VALUES,
                num_stages_values=_GEMM_NUM_STAGES_VALUES,
                group_size_m_values=_GEMM_GROUP_M_VALUES,
                variant_values=_GEMM_KERNEL_VALUES,
                extra_check=_check_nv_gemm_tile,
            ),
        ),
        "multi_gemm": TileSpec(
            block_m_values=(16, 32),
            block_n_values=(32, 64, 128),
            block_k_values=(64, 128),
            num_warps_values=(2, 4, 8),
            num_stages_values=(2, 3, 4),
        ),
        "dp4a_gemv_max_rows": ThresholdSpec(
            min_limit=0,
            max_limit=_DP4A_GEMV_MAX_ROWS_LIMIT,
            candidate_limits=(1, 2, 3, 4),
        ),
    },
)


def triton_tile_within_acc_budget(cfg: TileConfig, max_accs_per_thread: int) -> bool:
    """Return whether a Triton tile stays within ``max_accs_per_thread`` INT32 accs/thread."""
    return (
        cfg.variant == "triton"
        and cfg.block_m * cfg.block_n <= max_accs_per_thread * 32 * cfg.num_warps
    )


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an NVIDIA INT8 linear table."""
    SCHEMA.validate(tuning, arch=arch)
    if not any(
        triton_tile_within_acc_budget(entry.config, TRITON_UNALIGNED_MAX_ACCS_PER_THREAD)
        for entry in tuning.gemm.tiles
    ):
        raise ValueError(
            f"{arch or 'nvidia'}: gemm WaveSchedule must include at least one triton fallback "
            f"tile with <= {TRITON_UNALIGNED_MAX_ACCS_PER_THREAD} accumulators/thread"
        )


def target_supports_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports hardware PDL overlap for decode ``dp4a`` GEMV."""
    return target.supports_pdl


def triton_tile_options(target: AcceleratorTarget, group_size_m: int) -> tuple[bool, bool]:
    """Return deterministic ``(specialize_m, explicit_bias_fma)`` for NVIDIA Triton GEMM."""
    specialize_m = target.supports_tma
    explicit_bias_fma = (group_size_m > 0) or (not specialize_m)
    return specialize_m, explicit_bias_fma


def multi_gemm_explicit_bias_fma(target: AcceleratorTarget) -> bool:
    """Return deterministic ``explicit_bias_fma`` for NVIDIA multi-projection GEMM."""
    return not target.supports_tma


def supports_swiglu_variant(target: AcceleratorTarget, variant: str) -> bool:
    """Return whether ``variant`` supports fused 16-bit Gluon SwiGLU on ``target``."""
    return variant == "gluon_async_copy" or (target.supports_tma and variant == "gluon_tma")


def supports_residual_variant(target: AcceleratorTarget, variant: str) -> bool:
    """Return whether ``variant`` supports fused 16-bit residual epilogue on ``target``."""
    if target.supports_tma:
        return variant in ("triton", "gluon_tma")
    return variant == "gluon_async_copy"


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"dp4a_gemv_max_rows"})
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)
for _arch_name, _arch_tuning in ARCH_TUNINGS.items():
    validate_tuning(_arch_tuning, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "SCHEMA",
    "TRITON_RESIDUAL_MAX_ACCS_PER_THREAD",
    "TRITON_UNALIGNED_MAX_ACCS_PER_THREAD",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "multi_gemm_explicit_bias_fma",
    "resolve_arch_tuning",
    "supports_residual_variant",
    "supports_swiglu_variant",
    "target_supports_pdl",
    "triton_tile_options",
    "triton_tile_within_acc_budget",
    "validate_tuning",
]
