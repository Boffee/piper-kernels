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

GEMM_BLOCK_M_VALUES = (16, 32, 64, 128)
GEMM_BLOCK_N_VALUES = (16, 32, 64, 128, 256)
GEMM_BLOCK_K_VALUES = (32, 64, 128)
GEMM_NUM_WARPS_VALUES = (2, 4, 8)
GEMM_NUM_STAGES_VALUES = (1, 2, 3, 4)
GEMM_GROUP_M_VALUES = (0, 8, 16)
GEMM_KERNEL_VALUES: tuple[str, ...] = ("triton", "gluon_async_copy", "gluon_tma")
ASYNC_COPY_VALID_TILES = ((128, 128), (256, 128), (128, 256))
_TMA_TILE_SPEC = (128, 256, 64, 8, 3)  # (block_m, block_n, block_k, num_warps, num_stages)
_ASYNC_COPY_BLOCK_K = 64
_ASYNC_COPY_WARP_TILE = 64
_ASYNC_COPY_STAGES = (3, 4)
_DEFAULT_OPTIN_SMEM_BYTES = 98_304
_MULTI_GEMM_BLOCK_M_VALUES = (16, 32)
_GEMV_MAX_ROWS_LIMIT = 4


def _choices(values: tuple[int, ...]) -> str:
    *leading, last = values
    return f"{', '.join(map(str, leading))}, or {last}"


@dataclass(frozen=True, slots=True)
class NvidiaGemmConfig:
    """Static tile leaf in the NVIDIA ConvRot INT8 GEMM palette."""

    kernel: str
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    group_m: int = 0
    specialize_m: bool = True
    explicit_bias_fma: bool = False
    cta_cost: float = 1.0


@dataclass(frozen=True, slots=True)
class NvidiaGemmTuning:
    """Per-GPU GEMM tile palette, alignment fallback, and native-epilogue capabilities."""

    tiles: tuple[NvidiaGemmConfig, ...]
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
    if (
        not isinstance(cfg.cta_cost, (int, float))
        or isinstance(cfg.cta_cost, bool)
        or not (0.0 < cfg.cta_cost < float("inf"))
    ):
        raise ValueError(f"ConvRot GEMM cta_cost must be finite and positive, got {cfg.cta_cost!r}")
    if cfg.kernel == "gluon_tma":
        if (cfg.block_m, cfg.block_n, cfg.block_k, cfg.num_warps, cfg.num_stages) != _TMA_TILE_SPEC:
            raise ValueError("ConvRot TMA GEMM requires 128x256x64/8-warps with 3 stages")
        return
    if cfg.kernel == "gluon_async_copy":
        expected_warps = (cfg.block_m // _ASYNC_COPY_WARP_TILE) * (
            cfg.block_n // _ASYNC_COPY_WARP_TILE
        )
        if (
            (cfg.block_m, cfg.block_n) not in ASYNC_COPY_VALID_TILES
            or cfg.block_k != _ASYNC_COPY_BLOCK_K
            or cfg.num_warps != expected_warps
            or cfg.num_stages not in _ASYNC_COPY_STAGES
        ):
            raise ValueError(
                "ConvRot async-copy GEMM requires 128x128x64/4-warps, "
                "256x128x64/8-warps, or 128x256x64/8-warps, with 3 or 4 stages"
            )
        return
    _validate_triton_gemm_config(cfg)
    smem_cap = (
        AcceleratorTarget("cuda", arch).max_shared_mem_bytes if arch is not None else None
    ) or _DEFAULT_OPTIN_SMEM_BYTES
    smem_bytes = (cfg.block_m + cfg.block_n) * cfg.block_k * max(1, cfg.num_stages - 1)
    if smem_bytes > smem_cap:
        raise ValueError(
            f"{label}: Triton GEMM {cfg.block_m}x{cfg.block_n}x{cfg.block_k} "
            f"stages={cfg.num_stages} requires {smem_bytes} B SMEM > {smem_cap} B cap"
        )


def _validate_multi_gemm(mg: NvidiaMultiGemmTuning, *, label: str) -> None:
    if (
        mg.block_m not in _MULTI_GEMM_BLOCK_M_VALUES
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
    if (
        not 0 <= gv.max_rows <= _GEMV_MAX_ROWS_LIMIT
        or gv.min_out_features <= 0
        or gv.min_weight_bytes < 0
    ):
        raise ValueError(f"{label}: invalid NvidiaGemvTuning {gv}")
    _validate_multi_gemm(tuning.multi_gemm, label=label)

    gm = tuning.gemm
    if not gm.tiles:
        raise ValueError(f"{label}: gemm.tiles must be non-empty")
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
    seen_shapes: set[tuple[str, int, int]] = set()
    for tile in gm.tiles:
        validate_gemm_config(tile, arch=arch)
        shape = (tile.kernel, tile.block_m, tile.block_n)
        if shape in seen_shapes:
            raise ValueError(f"{label}: duplicate gemm.tiles shape {shape}: {tile}")
        seen_shapes.add(shape)
        if (
            tile.kernel == "triton"
            and (tile.group_m > 0 or not tile.specialize_m)
            and not tile.explicit_bias_fma
        ):
            raise ValueError(
                f"{label}: Triton per-tile-tail tiles (group_m > 0 or specialize_m=False) "
                f"require explicit_bias_fma=True for single-rounding bias parity: {tile}"
            )


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset({"gemv", "use_pdl"})
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "ASYNC_COPY_VALID_TILES",
    "GEMM_BLOCK_K_VALUES",
    "GEMM_BLOCK_M_VALUES",
    "GEMM_BLOCK_N_VALUES",
    "GEMM_GROUP_M_VALUES",
    "GEMM_KERNEL_VALUES",
    "GEMM_NUM_STAGES_VALUES",
    "GEMM_NUM_WARPS_VALUES",
    "GROUPED_TRITON_FALLBACK",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaGemmConfig",
    "NvidiaGemmTuning",
    "NvidiaGemvTuning",
    "NvidiaMultiGemmTuning",
    "resolve_arch_tuning",
    "validate_gemm_config",
    "validate_tuning",
]
