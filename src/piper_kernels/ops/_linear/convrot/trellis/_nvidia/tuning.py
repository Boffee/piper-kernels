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
class NvidiaGemmRegimeConfig:
    """Static leaf knobs for one NVIDIA SMEM W8A8 ``mma_v2`` GEMM batch regime."""

    block_m: int
    block_n: int
    warps_m: int
    warps_n: int
    cta_mult: int
    max_split_k: int
    max_part_bytes: int


@dataclass(frozen=True, slots=True)
class NvidiaGemmRule:
    """First-match batch-size regime rule for NVIDIA SMEM W8A8 ``mma_v2`` GEMM."""

    max_rows: int
    cfg: NvidiaGemmRegimeConfig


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
    """Per-GPU parameters and regime rule table for NVIDIA SMEM W8A8 ``mma_v2`` GEMM."""

    rules: tuple[NvidiaGemmRule, ...]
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
_SM80_OPTIN_SMEM_BYTES = 163_840
_DEFAULT_OPTIN_SMEM_BYTES = 98_304


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _check_maxnreg(val: int | None, *, label: str, field_name: str) -> None:
    if val is not None and not 32 <= val <= 255:
        raise ValueError(f"{label}: {field_name}={val} must be in 32..255 or None")


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and table-completeness invariants for an NVIDIA tuning table."""
    label = arch or "nvidia"
    if arch is not None and not arch.startswith("sm12") and tuning.use_pdl:
        raise ValueError(f"{label}: use_pdl=True requires SM12x hardware")
    sc = tuning.scratch
    if sc.tma_large_weight_decoded_bytes is not None:
        if (
            sc.tma_large_weight_decoded_bytes <= 0
            or sc.tma_large_weight_max_small_batch is None
            or sc.tma_large_weight_max_small_batch <= 0
            or sc.tma_min_row_tile_product is None
            or sc.tma_min_row_tile_product <= 0
        ):
            raise ValueError(f"{label}: invalid scratch TMA tuning {sc}")
    elif (
        sc.tma_large_weight_max_small_batch is not None and sc.tma_large_weight_max_small_batch <= 0
    ) or (sc.tma_min_row_tile_product is not None and sc.tma_min_row_tile_product <= 0):
        raise ValueError(f"{label}: invalid scratch thresholds {sc}")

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
        or not gm.rules
    ):
        raise ValueError(f"{label}: invalid gemm bounds or empty rules: {gm}")
    _check_maxnreg(gm.bs256_maxnreg, label=label, field_name="gemm.bs256_maxnreg")
    smem_cap = _SM80_OPTIN_SMEM_BYTES if arch == "sm80" else _DEFAULT_OPTIN_SMEM_BYTES
    prev_max_rows = 0
    for rule in gm.rules:
        cfg = rule.cfg
        smem_bytes = 2 * (cfg.block_m + cfg.block_n) * _MAX_GEMM_BLOCK_K
        if (
            rule.max_rows <= prev_max_rows
            or not _is_power_of_2(cfg.block_m)
            or not _is_power_of_2(cfg.block_n)
            or not _is_power_of_2(cfg.warps_m)
            or not _is_power_of_2(cfg.warps_n)
            or cfg.warps_m * cfg.warps_n > 32
            or cfg.block_m < 16 * cfg.warps_m
            or cfg.block_n < max(16, 8 * cfg.warps_n)
            or smem_bytes > smem_cap
            or cfg.cta_mult <= 0
            or cfg.max_split_k <= 0
            or cfg.max_part_bytes <= 0
        ):
            raise ValueError(f"{label}: invalid NvidiaGemmRule {rule}")
        prev_max_rows = rule.max_rows
    if gm.rules[-1].max_rows < gm.max_rows:
        raise ValueError(f"{label}: gemm.rules must cover up to gemm.max_rows={gm.max_rows}")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"use_pdl"})
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether the NVIDIA ConvRot Trellis linear implementation supports ``target``."""
    return target.is_nvidia_cuda and target.cuda_capability_at_least(8, 0)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    if not supports_target(target):
        return None
    if target.is_cuda_capability(12, 1):
        return ARCH_TUNINGS["sm121"]
    if target.is_sm12x:
        return ARCH_TUNINGS["sm120"]
    if target.is_cuda_capability(8, 9):
        return ARCH_TUNINGS["sm89"]
    if target.is_cuda_capability(8, 6):
        return ARCH_TUNINGS["sm86"]
    return ARCH_TUNINGS["sm80"]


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
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaGemmRegimeConfig",
    "NvidiaGemmRule",
    "NvidiaGemmTuning",
    "NvidiaGemvConfig",
    "NvidiaGemvRule",
    "NvidiaGemvTuning",
    "NvidiaScratchTuning",
    "gemm_max_rows",
    "match_gemv_config",
    "resolve_arch_tuning",
    "supports_target",
    "validate_tuning",
]
