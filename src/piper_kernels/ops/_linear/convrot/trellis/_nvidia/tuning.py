"""NVIDIA SM80+ ConvRot Trellis linear tuning schema, invariants, and JSON loader.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings


@dataclass(frozen=True, slots=True)
class NvidiaGluonRegimeConfig:
    """Static leaf knobs for one NVIDIA Gluon SMEM W8A8 ``mma_v2`` batch regime."""

    block_m: int
    block_n: int
    warps_m: int
    warps_n: int
    cta_mult: int
    max_split_k: int
    max_part_bytes: int


@dataclass(frozen=True, slots=True)
class NvidiaGluonRule:
    """First-match batch-size regime rule for NVIDIA Gluon SMEM W8A8 ``mma_v2``."""

    max_rows: int
    cfg: NvidiaGluonRegimeConfig


@dataclass(frozen=True, slots=True)
class NvidiaGemvTuning:
    """Per-GPU NVIDIA Gluon ``dp4a`` W8A8 GEMV tuning overrides."""

    max_rows: int = 8
    warps_k_cap_large_m: int = 4
    enable_warps_n2_bs256: bool = False
    max_rpw_bs128: int = 4
    max_rpw_bs256_small_m: int = 4
    max_rpw_bs256_large_m: int = 2
    warps_n2_maxnreg_m12: int | None = None
    warps_n2_maxnreg_m34: int | None = None
    maxnreg_bs256_wk_m1: int | None = None
    maxnreg_bs256_wk_m2p: int | None = None
    maxnreg_bs128_small_m: int | None = None
    maxnreg_bs128_large_m: int | None = None
    uncap_multi_bs128_m1: bool = False


@dataclass(frozen=True, slots=True)
class NvidiaGluonTuning:
    """Per-GPU parameters and regime rule table for NVIDIA Gluon SMEM W8A8 ``mma_v2``."""

    rules: tuple[NvidiaGluonRule, ...]
    max_rows: int = 256
    l2_small_weight_max_rows: int | None = None
    l2_small_weight_bytes: int = 32 * 1024 * 1024
    bs256_maxnreg: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ConvRot Trellis linear."""

    use_pdl: bool
    gluon: NvidiaGluonTuning
    gemv: NvidiaGemvTuning = field(default_factory=NvidiaGemvTuning)
    tma_large_weight_decoded_bytes: int | None = None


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
    if (
        tuning.tma_large_weight_decoded_bytes is not None
        and tuning.tma_large_weight_decoded_bytes <= 0
    ):
        raise ValueError(
            f"{label}: invalid tma_large_weight_decoded_bytes="
            f"{tuning.tma_large_weight_decoded_bytes}"
        )

    gv = tuning.gemv
    if not 1 <= gv.max_rows <= 8 or not _is_power_of_2(gv.warps_k_cap_large_m):
        raise ValueError(f"{label}: invalid gemv bounds {gv}")
    for rpw in (gv.max_rpw_bs128, gv.max_rpw_bs256_small_m, gv.max_rpw_bs256_large_m):
        if rpw not in (1, 2, 4):
            raise ValueError(f"{label}: gemv max_rpw must be in (1, 2, 4), got {rpw}")
    for name, val in (
        ("warps_n2_maxnreg_m12", gv.warps_n2_maxnreg_m12),
        ("warps_n2_maxnreg_m34", gv.warps_n2_maxnreg_m34),
        ("maxnreg_bs256_wk_m1", gv.maxnreg_bs256_wk_m1),
        ("maxnreg_bs256_wk_m2p", gv.maxnreg_bs256_wk_m2p),
        ("maxnreg_bs128_small_m", gv.maxnreg_bs128_small_m),
        ("maxnreg_bs128_large_m", gv.maxnreg_bs128_large_m),
    ):
        _check_maxnreg(val, label=label, field_name=name)

    g = tuning.gluon
    if (
        g.max_rows <= gv.max_rows
        or g.l2_small_weight_bytes < 0
        or (
            g.l2_small_weight_max_rows is not None
            and not gv.max_rows < g.l2_small_weight_max_rows <= g.max_rows
        )
        or not g.rules
    ):
        raise ValueError(f"{label}: invalid gluon bounds or empty rules: {g}")
    _check_maxnreg(g.bs256_maxnreg, label=label, field_name="gluon.bs256_maxnreg")
    prev_max_rows = 0
    for rule in g.rules:
        cfg = rule.cfg
        if (
            rule.max_rows <= prev_max_rows
            or not _is_power_of_2(cfg.block_m)
            or not _is_power_of_2(cfg.block_n)
            or not _is_power_of_2(cfg.warps_m)
            or not _is_power_of_2(cfg.warps_n)
            or cfg.warps_m * cfg.warps_n > 32
            or cfg.cta_mult <= 0
            or cfg.max_split_k <= 0
            or cfg.max_part_bytes <= 0
        ):
            raise ValueError(f"{label}: invalid NvidiaGluonRule {rule}")
        prev_max_rows = rule.max_rows
    if g.rules[-1].max_rows < g.max_rows:
        raise ValueError(f"{label}: gluon.rules must cover up to gluon.max_rows={g.max_rows}")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    if not target.is_nvidia_cuda or not target.cuda_capability_at_least(8, 0):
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


def gluon_w8a8_max_rows(
    arch: NvidiaArchTuning,
    *,
    out_features: int | None = None,
    in_features: int | None = None,
) -> int:
    """Return the maximum batch rows routed to fused Gluon SMEM W8A8 on ``arch``."""
    g = arch.gluon
    if g.l2_small_weight_max_rows is not None and (
        out_features is None
        or in_features is None
        or out_features * in_features <= g.l2_small_weight_bytes
    ):
        return g.l2_small_weight_max_rows
    return g.max_rows


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "NvidiaArchTuning",
    "NvidiaGemvTuning",
    "NvidiaGluonRegimeConfig",
    "NvidiaGluonRule",
    "NvidiaGluonTuning",
    "gluon_w8a8_max_rows",
    "resolve_arch_tuning",
    "validate_tuning",
]
