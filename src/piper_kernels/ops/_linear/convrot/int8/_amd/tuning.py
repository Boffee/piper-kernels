"""AMD RDNA4 ConvRot INT8 linear tuning schema, invariants, and JSON loader.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import (
    GFX120X_ARCHITECTURES,
    RDNA4_INT8_ACCUMULATOR_SEED,
    RDNA4_INT8_ACCUMULATOR_SEED_MIN_REDUCTION,
    AcceleratorTarget,
)
from piper_kernels._tuning_io import load_arch_tunings

PREP_NUM_WARPS_VALUES = (1, 2, 4, 8, 16, 32)
GEMM_BLOCK_VALUES = (16, 32, 64, 128, 256)
GEMM_NUM_WARPS_VALUES = (4, 8)
GEMM_NUM_STAGES_VALUES = (1, 2, 3, 4)
GEMM_GROUP_M_VALUES = (0, 8)
_RDNA4_LDS_CAP_BYTES = 65_536
_RDNA4_MAX_ACC_VGPRS_PER_LANE = 128


@dataclass(frozen=True, slots=True)
class AmdGemmConfig:
    """Static leaf knobs for one AMD RDNA4 ConvRot INT8 GEMM regime."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    group_m: int = 0


@dataclass(frozen=True, slots=True)
class AmdGemmRule:
    """First-match workload rule for AMD RDNA4 ConvRot INT8 GEMM."""

    cfg: AmdGemmConfig
    max_rows: int | None = None
    wide_k_8192: bool | None = None


@dataclass(frozen=True, slots=True)
class AmdGemmTuning:
    """Per-GPU AMD RDNA4 GEMM rule table and hardware fast-path capabilities."""

    rules: tuple[AmdGemmRule, ...]
    enable_128m_fast_path: bool = False
    use_int8_accumulator_seed: bool = False
    wide_k_min_tiles: int = 64


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for ConvRot INT8 linear."""

    gemm: AmdGemmTuning


def _gemm_acc_vgprs(block_m: int, block_n: int, num_warps: int) -> int:
    return (block_m * block_n) // (32 * num_warps)


def is_full_vgpr_gemm_tile(block_m: int, block_n: int, num_warps: int) -> bool:
    """Return whether a wave32 GEMM tile reaches the 128-VGPR/lane accumulator ceiling."""
    return _gemm_acc_vgprs(block_m, block_n, num_warps) >= _RDNA4_MAX_ACC_VGPRS_PER_LANE


def _gemm_lds_bytes(cfg: AmdGemmConfig) -> int:
    """Return the software-pipelined RDNA4 LDS tile footprint in bytes for ``cfg``."""
    if cfg.num_stages <= 1:
        return max(cfg.block_m, cfg.block_n) * cfg.block_k
    return (cfg.block_m + cfg.block_n) * cfg.block_k * (cfg.num_stages - 1)


def validate_gemm_config(cfg: AmdGemmConfig, *, arch: str | None = None) -> None:
    """Validate physical tile, warp, stage, and grouping bounds for an AMD GEMM config."""
    label = arch or "amd"
    for name in ("block_m", "block_n", "block_k"):
        if getattr(cfg, name) not in GEMM_BLOCK_VALUES:
            raise ValueError(f"{label}: AMD gemm_{name} must be a power of two from 16 through 256")
    if cfg.num_warps not in GEMM_NUM_WARPS_VALUES:
        raise ValueError(f"{label}: AMD gemm_num_warps must be 4 or 8")
    if cfg.num_stages not in GEMM_NUM_STAGES_VALUES:
        raise ValueError(f"{label}: AMD gemm_num_stages must be 1, 2, 3, or 4")
    if type(cfg.group_m) is not int or cfg.group_m not in GEMM_GROUP_M_VALUES:
        raise ValueError(f"{label}: AMD gemm_group_m must be 0 or 8")
    if cfg.group_m > 0 and cfg.block_m < 128:
        raise ValueError(
            f"{label}: AMD GEMM L2 tile swizzling (group_m > 0) requires block_m >= 128: {cfg}"
        )
    acc_vgprs = _gemm_acc_vgprs(cfg.block_m, cfg.block_n, cfg.num_warps)
    if acc_vgprs > _RDNA4_MAX_ACC_VGPRS_PER_LANE:
        raise ValueError(
            f"{label}: AMD GEMM accumulator footprint {acc_vgprs} VGPRs/lane exceeds "
            f"RDNA4 limit {_RDNA4_MAX_ACC_VGPRS_PER_LANE}: {cfg}"
        )
    lds_bytes = _gemm_lds_bytes(cfg)
    if lds_bytes > _RDNA4_LDS_CAP_BYTES:
        raise ValueError(
            f"{label}: AMD GEMM LDS stage footprint {lds_bytes} bytes exceeds "
            f"RDNA4 64 KiB LDS capacity ({_RDNA4_LDS_CAP_BYTES}): {cfg}"
        )


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD RDNA4 INT8 table."""
    label = arch or "amd"
    gm = tuning.gemm
    if not gm.rules:
        raise ValueError(f"{label}: gemm.rules must be non-empty")
    if gm.wide_k_min_tiles <= 0:
        raise ValueError(f"{label}: gemm.wide_k_min_tiles must be positive")
    for rule in gm.rules:
        if rule.max_rows is not None and rule.max_rows <= 0:
            raise ValueError(f"{label}: invalid AmdGemmRule max_rows {rule}")
        if rule.wide_k_8192 is not None and not isinstance(rule.wide_k_8192, bool):
            raise ValueError(f"{label}: invalid AmdGemmRule wide_k_8192 {rule}")
        validate_gemm_config(rule.cfg, arch=arch)
        if gm.enable_128m_fast_path:
            if rule.max_rows is not None and rule.max_rows <= 64:
                if (
                    rule.wide_k_8192 is not None
                    or rule.cfg.group_m != 0
                    or not (rule.max_rows <= rule.cfg.block_m <= 64)
                ):
                    raise ValueError(
                        f"{label}: short-batch AmdGemmRule (max_rows <= 64) requires "
                        f"wide_k_8192=None, group_m=0, and max_rows <= block_m <= 64: {rule}"
                    )
            else:
                allowed_nk = ((128, 128), (256, 64)) if rule.wide_k_8192 is True else ((256, 64),)
                if (
                    rule.cfg.block_m != 128
                    or rule.cfg.num_warps != 8
                    or rule.cfg.num_stages != 2
                    or rule.cfg.group_m != 8
                    or (rule.cfg.block_n, rule.cfg.block_k) not in allowed_nk
                ):
                    raise ValueError(
                        f"{label}: enable_128m_fast_path=True requires rows > 64 rules to preserve "
                        f"the 128m SRD paired/SwiGLU/residual tile contract: {rule}"
                    )
    last = gm.rules[-1]
    if last.max_rows is not None or last.wide_k_8192 is not None:
        raise ValueError(f"{label}: gemm.rules must end with an unconditional catch-all rule")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)


def supports_target(target: AcceleratorTarget) -> bool:
    """Select supported RDNA4 HIP architectures on Linux and Windows."""
    return sys.platform in ("linux", "win32") and target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    if not supports_target(target):
        return None
    if target.is_hip_architecture("gfx1201"):
        return ARCH_TUNINGS["gfx1201"]
    if target.is_hip_architecture("gfx1200"):
        return ARCH_TUNINGS["gfx1200"]
    return None


def match_gemm_config(
    arch: AmdArchTuning,
    *,
    in_features: int,
    rows: int | None = None,
    out_features: int | None = None,
) -> AmdGemmConfig:
    """Match the first AMD RDNA4 ConvRot INT8 GEMM config for ``(in_features, rows, n)``."""
    if rows is None or out_features is None or rows <= 0 or out_features <= 0:
        return arch.gemm.rules[-1].cfg
    tiles = ((rows + 127) // 128) * ((out_features + 255) // 256)
    wide_k_8192 = in_features % 8192 == 0 and tiles >= arch.gemm.wide_k_min_tiles
    for rule in arch.gemm.rules:
        if (rule.max_rows is None or rows <= rule.max_rows) and (
            rule.wide_k_8192 is None or rule.wide_k_8192 is wide_k_8192
        ):
            return rule.cfg
    return arch.gemm.rules[-1].cfg


def accumulator_seed(arch: AmdArchTuning, in_features: int, output_tiles: int) -> int:
    """Return the ``0x155555`` zero-crossing seed for long INT8 reductions when enabled."""
    seed = RDNA4_INT8_ACCUMULATOR_SEED
    if (
        arch.gemm.use_int8_accumulator_seed
        and output_tiles >= arch.gemm.wide_k_min_tiles
        and RDNA4_INT8_ACCUMULATOR_SEED_MIN_REDUCTION
        <= in_features
        <= (2**31 - 1 - seed) // (128 * 128)
    ):
        return seed
    return 0


def select_multi_gemm_config(
    target: AcceleratorTarget,
) -> tuple[int, int, int, int, int, bool] | None:
    """Return AMD RDNA4 multi-GEMM ``(bm, bn, bk, warps, stages, bias_fma)``, or ``None``."""
    if target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return (16, 64, 256, 4, 2, False)
    return None


__all__ = [
    "ARCH_TUNINGS",
    "GEMM_BLOCK_VALUES",
    "GEMM_GROUP_M_VALUES",
    "GEMM_NUM_STAGES_VALUES",
    "GEMM_NUM_WARPS_VALUES",
    "PREP_NUM_WARPS_VALUES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdGemmConfig",
    "AmdGemmRule",
    "AmdGemmTuning",
    "accumulator_seed",
    "is_full_vgpr_gemm_tile",
    "match_gemm_config",
    "resolve_arch_tuning",
    "select_multi_gemm_config",
    "supports_target",
    "validate_gemm_config",
    "validate_tuning",
]
