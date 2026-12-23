"""NVIDIA SM80+ ConvRot Trellis linear tuning schema, invariants, and JSON loader.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings


@dataclass(frozen=True, slots=True)
class NvidiaGemmTileConfig:
    """Static tile leaf in the NVIDIA SMEM W8A8 ``mma_v2`` GEMM palette."""

    block_m: int
    block_n: int
    warps_m: int
    warps_n: int
    cta_cost: float = 1.0

    @property
    def num_warps(self) -> int:
        """Total warps per CTA."""
        return self.warps_m * self.warps_n


@dataclass(frozen=True, slots=True)
class NvidiaGemvConfig:
    """Static leaf knobs for one NVIDIA ``dp4a`` W8A8 GEMV regime."""

    warps_n: int
    rows_per_warp: int
    warps_k: int = 1
    max_split_k: int = 1
    maxnreg: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaGemvRule:
    """First-match workload rule for NVIDIA ``dp4a`` W8A8 GEMV."""

    cfg: NvidiaGemvConfig
    block_size: int | None = None
    max_rows: int | None = None
    max_n_per_sm: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaGemvTuning:
    """Per-GPU parameters and regime rule table for NVIDIA ``dp4a`` W8A8 GEMV."""

    rules: tuple[NvidiaGemvRule, ...]
    max_rows: int = 8


@dataclass(frozen=True, slots=True)
class NvidiaGemmTuning:
    """Per-GPU parameters and tile palette for NVIDIA SMEM W8A8 ``mma_v2`` GEMM."""

    tiles: tuple[NvidiaGemmTileConfig, ...]
    max_rows: int = 256
    l2_small_weight_max_rows: int | None = None
    l2_small_weight_bytes: int = 32 * 1024 * 1024
    bs256_maxnreg: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaScratchTuning:
    """Per-GPU scratch-decode budget overrides for NVIDIA TMA/W8A8 chunking."""

    tma_large_weight_decoded_bytes: int | None = None
    tma_large_weight_max_small_batch: int | None = None
    tma_min_row_tile_product: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ConvRot Trellis linear."""

    use_pdl: bool
    gemm: NvidiaGemmTuning
    gemv: NvidiaGemvTuning
    scratch: NvidiaScratchTuning = NvidiaScratchTuning()


_VALID_GEMV_BLOCK_SIZES = (64, 128, 256)
_MAX_GEMM_BLOCK_K = 128
_DEFAULT_OPTIN_SMEM_BYTES = 98_304
# block_m=256 spills 4 B on bs=128 uniform Split-K and already has (128, 64) to split M for free.
GEMM_SPLITK_MAX_BLOCK_M = 128


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _check_maxnreg(val: int | None, *, label: str, field_name: str) -> None:
    if val is not None and not 32 <= val <= 255:
        raise ValueError(f"{label}: {field_name}={val} must be in 32..255 or None")


def _validate_scratch(sc: NvidiaScratchTuning, *, label: str, arch: str | None) -> None:
    scratch_vals = (
        sc.tma_large_weight_decoded_bytes,
        sc.tma_large_weight_max_small_batch,
        sc.tma_min_row_tile_product,
    )
    if all(v is None for v in scratch_vals):
        return
    if not all(type(v) is int and v > 0 for v in scratch_vals):
        raise ValueError(f"{label}: invalid scratch TMA tuning {sc}")
    if arch is not None and not AcceleratorTarget("cuda", arch).supports_tma:
        raise ValueError(f"{label}: scratch TMA overrides require TMA hardware")


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and table-completeness invariants for an NVIDIA tuning table."""
    label = arch or "nvidia"
    if arch is not None and not AcceleratorTarget("cuda", arch).supports_pdl and tuning.use_pdl:
        raise ValueError(f"{label}: use_pdl=True requires PDL hardware")
    _validate_scratch(tuning.scratch, label=label, arch=arch)

    gv = tuning.gemv
    if not 1 <= gv.max_rows <= 8 or not gv.rules:
        raise ValueError(f"{label}: invalid gemv bounds or empty rules: {gv}")
    for rule in gv.rules:
        cfg = rule.cfg
        if (
            (rule.block_size is not None and rule.block_size not in _VALID_GEMV_BLOCK_SIZES)
            or (rule.max_rows is not None and not 1 <= rule.max_rows <= gv.max_rows)
            or (rule.max_n_per_sm is not None and rule.max_n_per_sm <= 0)
            or cfg.warps_n not in (1, 2, 4)
            or cfg.rows_per_warp not in (1, 2, 4)
            or cfg.warps_k not in (1, 2, 4, 8, 16)
            or (cfg.warps_k > 1 and cfg.warps_n != 1)
            or cfg.max_split_k not in (1, 2, 4, 8)
        ):
            raise ValueError(f"{label}: invalid NvidiaGemvRule {rule}")
        _check_maxnreg(cfg.maxnreg, label=label, field_name="gemv.rule.cfg.maxnreg")
    last_gemv = gv.rules[-1]
    if (
        last_gemv.block_size is not None
        or last_gemv.max_rows is not None
        or last_gemv.max_n_per_sm is not None
    ):
        raise ValueError(f"{label}: gemv.rules must end with an unconditional catch-all rule")

    gm = tuning.gemm
    if (
        gm.max_rows <= gv.max_rows
        or gm.l2_small_weight_bytes < 0
        or (
            gm.l2_small_weight_max_rows is not None
            and not gv.max_rows < gm.l2_small_weight_max_rows <= gm.max_rows
        )
        or not gm.tiles
    ):
        raise ValueError(f"{label}: invalid gemm bounds or empty tiles: {gm}")
    _check_maxnreg(gm.bs256_maxnreg, label=label, field_name="gemm.bs256_maxnreg")
    smem_cap = (
        AcceleratorTarget("cuda", arch).max_shared_mem_bytes if arch is not None else None
    ) or _DEFAULT_OPTIN_SMEM_BYTES
    seen_shapes: set[tuple[int, int]] = set()
    for tile in gm.tiles:
        smem_bytes = 2 * (tile.block_m + tile.block_n) * _MAX_GEMM_BLOCK_K
        shape = (tile.block_m, tile.block_n)
        if (
            shape in seen_shapes
            or not _is_power_of_2(tile.block_m)
            or not _is_power_of_2(tile.block_n)
            or not _is_power_of_2(tile.warps_m)
            or not _is_power_of_2(tile.warps_n)
            or tile.num_warps > 32
            or tile.block_m < 16 * tile.warps_m
            or tile.block_n < max(16, 8 * tile.warps_n)
            or smem_bytes > smem_cap
            or isinstance(tile.cta_cost, bool)
            or not (0.0 < tile.cta_cost < float("inf"))
        ):
            raise ValueError(f"{label}: invalid NvidiaGemmTileConfig {tile}")
        seen_shapes.add(shape)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"use_pdl"})
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


def match_gemv_config(
    arch: NvidiaArchTuning,
    *,
    block_size: int,
    rows: int,
    out_features: int,
    num_sms: int,
) -> NvidiaGemvConfig:
    """Match the first NVIDIA ``dp4a`` W8A8 GEMV config for ``(block_size, rows, N, SMs)``."""
    sms = max(1, num_sms)
    for rule in arch.gemv.rules:
        if (
            (rule.block_size is None or rule.block_size == block_size)
            and (rule.max_rows is None or rows <= rule.max_rows)
            and (rule.max_n_per_sm is None or out_features <= rule.max_n_per_sm * sms)
        ):
            return rule.cfg
    return arch.gemv.rules[-1].cfg


def gemm_max_rows(
    arch: NvidiaArchTuning,
    *,
    out_features: int | None = None,
    in_features: int | None = None,
) -> int:
    """Return the maximum batch rows routed to fused SMEM W8A8 ``mma_v2`` GEMM on ``arch``."""
    gm = arch.gemm
    if gm.l2_small_weight_max_rows is not None and (
        out_features is None
        or in_features is None
        or out_features * in_features <= gm.l2_small_weight_bytes
    ):
        return gm.l2_small_weight_max_rows
    return gm.max_rows


__all__ = [
    "ARCH_TUNINGS",
    "GEMM_SPLITK_MAX_BLOCK_M",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaGemmTileConfig",
    "NvidiaGemmTuning",
    "NvidiaGemvConfig",
    "NvidiaGemvRule",
    "NvidiaGemvTuning",
    "NvidiaScratchTuning",
    "gemm_max_rows",
    "match_gemv_config",
    "resolve_arch_tuning",
    "validate_tuning",
]
