"""NVIDIA SM80+ ConvRot INT8 linear tuning schema, invariants, and JSON loader.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

FUSED_NUM_WARPS_VALUES = (1, 2, 4, 8, 16)
ROTATION_NUM_WARPS_VALUES = (1, 2, 4, 8)
QUANTIZATION_NUM_WARPS_VALUES = (1, 2, 4, 8)
GEMM_BLOCK_M_VALUES = (16, 32, 64, 128)
GEMM_BLOCK_N_VALUES = (16, 32, 64, 128, 256)
GEMM_BLOCK_K_VALUES = (32, 64, 128)
GEMM_NUM_WARPS_VALUES = (2, 4, 8)
GEMM_NUM_STAGES_VALUES = (1, 2, 3, 4)
GEMM_GROUP_M_VALUES = (0, 8, 16)
GEMM_KERNEL_VALUES: tuple[str, ...] = ("triton", "gluon_async_copy", "gluon_tma")
ASYNC_COPY_VALID_TILES = ((128, 128), (256, 128), (128, 256))


def _choices(values: tuple[int, ...]) -> str:
    *leading, last = values
    return f"{', '.join(map(str, leading))}, or {last}"


@dataclass(frozen=True, slots=True)
class NvidiaGemmConfig:
    """Static leaf knobs for one NVIDIA ConvRot INT8 GEMM regime."""

    kernel: str
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    group_m: int = 0
    specialize_m: bool = True
    explicit_bias_fma: bool = False


@dataclass(frozen=True, slots=True)
class NvidiaGemmRule:
    """First-match workload rule for NVIDIA ConvRot INT8 GEMM."""

    cfg: NvidiaGemmConfig
    max_rows: int | None = None
    max_out_features: int | None = None


@dataclass(frozen=True, slots=True)
class NvidiaGemmTuning:
    """Per-GPU GEMM rule table, alignment fallback, and native-epilogue capabilities."""

    rules: tuple[NvidiaGemmRule, ...]
    fallback: NvidiaGemmConfig
    residual_kernels: tuple[str, ...] = ()
    swiglu_kernels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NvidiaGemvTuning:
    """Per-GPU zero-SMEM Gluon ``dp4a`` decode GEMV activation thresholds."""

    max_rows: int = 0
    min_out_features: int = 2048
    min_weight_bytes: int = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class NvidiaMultiGemmTuning:
    """Static tile knobs for NVIDIA 2..4-projection INT8 small-batch multi-GEMM (M = 3..16)."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    explicit_bias_fma: bool = False


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ConvRot INT8 linear."""

    gemm: NvidiaGemmTuning
    gemv: NvidiaGemvTuning
    multi_gemm: NvidiaMultiGemmTuning
    use_pdl: bool = False


BASELINE_GEMM_CONFIG = NvidiaGemmConfig(
    kernel="triton",
    block_m=128,
    block_n=256,
    block_k=128,
    num_warps=8,
    num_stages=3,
    group_m=16,
    specialize_m=True,
    explicit_bias_fma=False,
)

GROUPED_TRITON_FALLBACK = NvidiaGemmConfig(
    kernel="triton",
    block_m=128,
    block_n=64,
    block_k=128,
    num_warps=4,
    num_stages=3,
    group_m=16,
    specialize_m=False,
    explicit_bias_fma=True,
)


def _validate_triton_gemm_config(cfg: NvidiaGemmConfig) -> None:
    if cfg.block_m not in GEMM_BLOCK_M_VALUES:
        raise ValueError(f"ConvRot Triton GEMM block_m must be {_choices(GEMM_BLOCK_M_VALUES)}")
    if cfg.block_n not in GEMM_BLOCK_N_VALUES:
        raise ValueError(f"ConvRot GEMM block_n must be {_choices(GEMM_BLOCK_N_VALUES)}")
    if cfg.block_k not in GEMM_BLOCK_K_VALUES:
        raise ValueError(f"ConvRot GEMM block_k must be {_choices(GEMM_BLOCK_K_VALUES)}")
    if cfg.num_warps not in GEMM_NUM_WARPS_VALUES:
        raise ValueError(f"ConvRot GEMM num_warps must be {_choices(GEMM_NUM_WARPS_VALUES)}")
    if cfg.num_stages not in GEMM_NUM_STAGES_VALUES:
        raise ValueError(f"ConvRot GEMM num_stages must be {_choices(GEMM_NUM_STAGES_VALUES)}")


def validate_gemm_config(cfg: NvidiaGemmConfig, *, arch: str | None = None) -> None:
    """Validate physical kernel capabilities for one NVIDIA ConvRot INT8 GEMM config."""
    label = arch or "nvidia"
    if cfg.kernel not in GEMM_KERNEL_VALUES:
        raise ValueError("ConvRot GEMM kernel must be triton, gluon_async_copy, or gluon_tma")
    if (
        cfg.kernel == "gluon_tma"
        and arch is not None
        and not AcceleratorTarget("cuda", arch).supports_tma
    ):
        raise ValueError(f"{label}: gluon_tma requires TMA hardware")
    if type(cfg.group_m) is not int or cfg.group_m not in GEMM_GROUP_M_VALUES:
        raise ValueError(f"ConvRot GEMM group_m must be {_choices(GEMM_GROUP_M_VALUES)}")
    for name in ("specialize_m", "explicit_bias_fma"):
        if not isinstance(getattr(cfg, name), bool):
            raise ValueError(f"ConvRot {name} must be boolean")
    if cfg.kernel == "gluon_tma":
        if (cfg.block_m, cfg.block_n, cfg.block_k, cfg.num_warps, cfg.num_stages) != (
            128,
            256,
            64,
            8,
            3,
        ):
            raise ValueError("ConvRot TMA GEMM requires 128x256x64/8-warps with 3 stages")
        return
    if cfg.kernel == "gluon_async_copy":
        expected_warps = (cfg.block_m // 64) * (cfg.block_n // 64)
        if (
            (cfg.block_m, cfg.block_n) not in ASYNC_COPY_VALID_TILES
            or cfg.block_k != 64
            or cfg.num_warps != expected_warps
            or cfg.num_stages not in (3, 4)
        ):
            raise ValueError(
                "ConvRot async-copy GEMM requires 128x128x64/4-warps, "
                "256x128x64/8-warps, or 128x256x64/8-warps, with 3 or 4 stages"
            )
        return
    _validate_triton_gemm_config(cfg)


def _validate_multi_gemm(mg: NvidiaMultiGemmTuning, *, label: str) -> None:
    if (
        mg.block_m not in (16, 32)
        or mg.block_n not in GEMM_BLOCK_N_VALUES
        or mg.block_k not in GEMM_BLOCK_K_VALUES
        or mg.num_warps not in GEMM_NUM_WARPS_VALUES
        or mg.num_stages not in GEMM_NUM_STAGES_VALUES
        or not isinstance(mg.explicit_bias_fma, bool)
    ):
        raise ValueError(f"{label}: invalid NvidiaMultiGemmTuning {mg}")


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an NVIDIA INT8 linear table."""
    label = arch or "nvidia"
    gv = tuning.gemv
    if not isinstance(tuning.use_pdl, bool):
        raise ValueError(f"{label}: use_pdl must be a bool, got {tuning.use_pdl!r}")
    if arch is not None and tuning.use_pdl and not AcceleratorTarget("cuda", arch).supports_pdl:
        raise ValueError(f"{label}: use_pdl=True requires hardware PDL support")
    if not 0 <= gv.max_rows <= 4 or gv.min_out_features <= 0 or gv.min_weight_bytes < 0:
        raise ValueError(f"{label}: invalid NvidiaGemvTuning {gv}")
    _validate_multi_gemm(tuning.multi_gemm, label=label)

    gm = tuning.gemm
    if not gm.rules:
        raise ValueError(f"{label}: gemm.rules must be non-empty")
    if gm.fallback.kernel != "triton":
        raise ValueError(f"{label}: gemm.fallback must be a triton config, got {gm.fallback}")
    validate_gemm_config(gm.fallback, arch=arch)
    for kname in (*gm.residual_kernels, *gm.swiglu_kernels):
        if kname not in GEMM_KERNEL_VALUES:
            raise ValueError(f"{label}: unknown epilogue kernel {kname!r}")
        if (
            kname == "gluon_tma"
            and arch is not None
            and not AcceleratorTarget("cuda", arch).supports_tma
        ):
            raise ValueError(f"{label}: gluon_tma epilogue requires TMA hardware")
    for rule in gm.rules:
        if (rule.max_rows is not None and rule.max_rows <= 0) or (
            rule.max_out_features is not None and rule.max_out_features <= 0
        ):
            raise ValueError(f"{label}: invalid NvidiaGemmRule bounds {rule}")
        validate_gemm_config(rule.cfg, arch=arch)
        if (
            rule.cfg.kernel == "triton"
            and (rule.cfg.group_m > 0 or not rule.cfg.specialize_m)
            and not rule.cfg.explicit_bias_fma
        ):
            raise ValueError(
                f"{label}: Triton per-tile-tail rules (group_m > 0 or specialize_m=False) "
                f"require explicit_bias_fma=True for single-rounding bias parity: {rule.cfg}"
            )
    last = gm.rules[-1]
    if last.max_rows is not None or last.max_out_features is not None:
        raise ValueError(f"{label}: gemm.rules must end with an unconditional catch-all rule")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"gemv", "use_pdl"})
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


def match_gemm_config(
    arch: NvidiaArchTuning,
    *,
    rows: int | None = None,
    out_features: int | None = None,
) -> NvidiaGemmConfig:
    """Match the first NVIDIA ConvRot INT8 GEMM config for ``(rows, out_features)``."""
    if not rows or not out_features:
        return arch.gemm.rules[-1].cfg
    for rule in arch.gemm.rules:
        if (rule.max_rows is None or rows <= rule.max_rows) and (
            rule.max_out_features is None or out_features <= rule.max_out_features
        ):
            return rule.cfg
    return arch.gemm.rules[-1].cfg


__all__ = [
    "ARCH_TUNINGS",
    "ASYNC_COPY_VALID_TILES",
    "BASELINE_GEMM_CONFIG",
    "FUSED_NUM_WARPS_VALUES",
    "GEMM_BLOCK_K_VALUES",
    "GEMM_BLOCK_M_VALUES",
    "GEMM_BLOCK_N_VALUES",
    "GEMM_GROUP_M_VALUES",
    "GEMM_KERNEL_VALUES",
    "GEMM_NUM_STAGES_VALUES",
    "GEMM_NUM_WARPS_VALUES",
    "GROUPED_TRITON_FALLBACK",
    "QUANTIZATION_NUM_WARPS_VALUES",
    "ROTATION_NUM_WARPS_VALUES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaGemmConfig",
    "NvidiaGemmRule",
    "NvidiaGemmTuning",
    "NvidiaGemvTuning",
    "NvidiaMultiGemmTuning",
    "match_gemm_config",
    "resolve_arch_tuning",
    "validate_gemm_config",
    "validate_tuning",
]
