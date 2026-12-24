"""AMD RDNA4 V2 closed-vocabulary tuning schema and loader for ConvRot Trellis linear."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    DispatchThreshold,
    ThresholdSpec,
    TuningSchema,
    WarpTileConfig,
    WarpTileSpec,
    WaveSchedule,
    WaveScheduleSpec,
)

_RDNA4_LDS_CAP_BYTES = 65_536
_VALID_WMMA_WARP_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {(4, 1), (4, 2), (8, 1), (8, 2), (8, 4), (16, 4), (16, 8), (32, 8), (32, 16)}
)
_MULTIWARP_SPLITK_WARPS: tuple[int, ...] = (2, 4, 8, 16)
_MULTIWARP_SPLITK_BPW: tuple[int, ...] = (2, 3, 4)

# Shared RDNA4 GEMV/GEMM kernel ABI limits imported by planner and autotuner.
GEMV_MULTIWARP_MAX_ROWS = 8
GEMV_MULTIWARP_LDS_MIN_BPR = 3
# Split-K partial-buffer overhead outweighs gains at block_m >= 64 on 32-WGP RDNA4;
# narrow-N M=48..128 still uses Split-K via the 32x32 palette tile.
GEMM_SPLITK_MAX_BLOCK_M = 32


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 V2 tuning table for ConvRot Trellis linear."""

    gemv: WaveSchedule[WarpTileConfig]
    gemm: WaveSchedule[WarpTileConfig]
    gemv_max_rows: DispatchThreshold
    gemm_max_rows: DispatchThreshold


def resolve_splitk_warps(blocks_per_row: int, target_warps_k: int) -> int:
    """Return closest legal ``warps_k`` (preferring static exact divisors, ``<= target``)."""
    legal = [
        wk
        for wk in _MULTIWARP_SPLITK_WARPS
        if blocks_per_row % wk == 0 and (blocks_per_row // wk) in _MULTIWARP_SPLITK_BPW
    ]
    if not legal:
        legal = [wk for wk in _MULTIWARP_SPLITK_WARPS if blocks_per_row >= 2 * wk]
    if not legal:
        return 0
    le = [wk for wk in legal if wk <= target_warps_k]
    return le[-1] if le else legal[0]


def resolve_splitk_bpw(blocks_per_row: int, warps_k: int) -> int:
    """Return static ``bpw_k`` in ``(2, 3, 4)`` when exact, else ``0`` for the general K-loop."""
    if warps_k > 0 and blocks_per_row % warps_k == 0:
        bpw = blocks_per_row // warps_k
        if bpw in _MULTIWARP_SPLITK_BPW:
            return bpw
    return 0


def lds_gemv_supported(blocks_per_row: int, rows: int) -> bool:
    """Return whether ``(blocks_per_row, rows)`` fits the RDNA4 multi-warp LDS GEMV ABI."""
    return (
        1 <= rows <= GEMV_MULTIWARP_MAX_ROWS
        and blocks_per_row >= GEMV_MULTIWARP_LDS_MIN_BPR
        and (rows <= 4 or blocks_per_row <= 16)
    )


def resolve_lds_tile_b(blocks_per_row: int, rows: int) -> int:
    """Return K-tile width: ``0`` for whole-``x_q`` LDS (``<= 32 KiB``), else ``16`` or ``32``."""
    if blocks_per_row <= 16 or (blocks_per_row <= 32 and rows <= 4):
        return 0
    return 32 if rows == 1 else 16


def clamp_lds_warps(blocks_per_row: int, num_warps: int) -> int:
    """Clamp LDS GEMV ``num_warps`` to the padded ``smem_bpr`` row dimension."""
    smem_bpr = (
        4
        if blocks_per_row <= 4
        else (8 if blocks_per_row <= 8 else (16 if blocks_per_row <= 16 else 32))
    )
    return min(num_warps, smem_bpr)


def gemm_tile_block_k(cfg: WarpTileConfig, block_size: int) -> int:
    """Derive ``block_k`` mechanically from ``block_size`` and the 64 KiB RDNA4 LDS cap."""
    if (
        block_size in (128, 256)
        and cfg.num_stages * (cfg.block_m + cfg.block_n) * 128 <= _RDNA4_LDS_CAP_BYTES
    ):
        return 128
    return 64


def _check_amd_gemv_tile(cfg: WarpTileConfig, arch: str | None) -> None:
    label = arch or "amd"
    if cfg.variant == "splitk":
        if (
            cfg.block_m != GEMV_MULTIWARP_MAX_ROWS
            or cfg.block_n != 1
            or cfg.block_k != 256
            or cfg.warps_m != 1
            or cfg.warps_n != 1
            or cfg.warps_k not in _MULTIWARP_SPLITK_WARPS
            or cfg.num_stages != 1
        ):
            raise ValueError(f"{label}: invalid AMD splitk GEMV tile {cfg}")
        return
    if cfg.variant == "lds":
        if (
            cfg.block_m != GEMV_MULTIWARP_MAX_ROWS
            or cfg.block_k != 256
            or cfg.warps_m != 1
            or cfg.warps_n not in (4, 8, 16)
            or cfg.warps_k != 1
            or cfg.block_n % cfg.warps_n != 0
            or (cfg.block_n // cfg.warps_n) not in (1, 2, 4)
            or cfg.num_stages != 1
        ):
            raise ValueError(f"{label}: invalid AMD lds GEMV tile {cfg}")
        return
    if cfg.variant == "wave":
        if (
            cfg.block_m != GEMV_MULTIWARP_MAX_ROWS
            or cfg.block_n != 1
            or cfg.block_k != 64
            or cfg.warps_m != 1
            or cfg.warps_n != 1
            or cfg.warps_k != 1
            or cfg.num_stages not in (1, 2, 4)
        ):
            raise ValueError(f"{label}: invalid AMD wave GEMV tile {cfg}")
        return
    raise ValueError(f"{label}: unknown AMD GEMV variant {cfg.variant!r}")


def _check_amd_gemm_tile(cfg: WarpTileConfig, arch: str | None) -> None:
    label = arch or "amd"
    num_warps = cfg.num_warps
    lds_bytes_64 = cfg.num_stages * (cfg.block_m + cfg.block_n) * 64
    expected_bk = gemm_tile_block_k(cfg, 256)
    if (
        (num_warps, cfg.warps_m) not in _VALID_WMMA_WARP_SHAPES
        or cfg.block_m < 16 * cfg.warps_m
        or cfg.block_n < max(16 * cfg.warps_n, 4 * num_warps)
        or cfg.block_k != expected_bk
        or lds_bytes_64 > _RDNA4_LDS_CAP_BYTES
        or (expected_bk == 64 and cfg.num_stages > 1)
    ):
        raise ValueError(f"{label}: invalid AMD GEMM tile {cfg}")


SCHEMA: TuningSchema[AmdArchTuning] = TuningSchema(
    arch_type=AmdArchTuning,
    supported_archs=SUPPORTED_AMD_ARCHITECTURES,
    stages={
        "gemv": WaveScheduleSpec(
            tile=WarpTileSpec(
                block_m_values=(GEMV_MULTIWARP_MAX_ROWS,),
                block_n_values=(1, 4, 8, 16, 32, 64),
                block_k_values=(64, 256),
                warps_m_values=(1,),
                warps_n_values=(1, 4, 8, 16),
                warps_k_values=(1, 2, 4, 8, 16),
                num_stages_values=(1, 2, 4),
                variant_values=("splitk", "lds", "wave"),
                extra_check=_check_amd_gemv_tile,
            ),
        ),
        "gemm": WaveScheduleSpec(
            tile=WarpTileSpec(
                block_m_values=(16, 32, 64, 128, 256, 512),
                block_n_values=(32, 64, 128),
                block_k_values=(64, 128),
                warps_m_values=(1, 2, 4, 8, 16),
                warps_n_values=(2, 4),
                warps_k_values=(1,),
                num_stages_values=(1, 2),
                extra_check=_check_amd_gemm_tile,
            ),
        ),
        "gemv_max_rows": ThresholdSpec(
            min_limit=0,
            max_limit=GEMV_MULTIWARP_MAX_ROWS,
            candidate_limits=(1, 2, 4, 6, 8),
        ),
        "gemm_max_rows": ThresholdSpec(
            min_limit=0,
            max_limit=768,
            candidate_limits=(128, 256, 384, 512, 768),
        ),
    },
)


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and cross-stage invariants for an AMD Trellis linear table."""
    SCHEMA.validate(tuning, arch=arch)
    label = arch or "amd"
    if not any(entry.config.variant == "wave" for entry in tuning.gemv.tiles):
        raise ValueError(f"{label}: gemv WaveSchedule must include a 'wave' fallback tile")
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


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = SCHEMA.load(TUNING_DATA_PATH)
for _arch_name, _arch_tuning in ARCH_TUNINGS.items():
    validate_tuning(_arch_tuning, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "GEMM_SPLITK_MAX_BLOCK_M",
    "GEMV_MULTIWARP_LDS_MIN_BPR",
    "GEMV_MULTIWARP_MAX_ROWS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "clamp_lds_warps",
    "gemm_tile_block_k",
    "lds_gemv_supported",
    "resolve_arch_tuning",
    "resolve_lds_tile_b",
    "resolve_splitk_bpw",
    "resolve_splitk_warps",
    "validate_tuning",
]
