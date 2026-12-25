"""NVIDIA SM80+ V2 autotuning stage definitions for ConvRot INT8 W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import DispatchThreshold, TileConfig, WaveSchedule, WaveTile
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nv_backend
from piper_kernels.ops._linear.convrot.int8._nvidia import launch as nv_launch
from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nv_tuning

from .._v2 import register_fixed_stage, register_threshold_stage, register_wave_schedule_stage
from ..engine import (
    ColdWeightRing,
    StageHarness,
    all_launched_spills,
    resolve_prod_tuning,
    run_cold_weight_ring,
)
from ._harness import (
    PreparedLinearFixture,
    build_multi_gemm_harness,
    build_wave_gemm_harness,
    make_prepared_fixture,
)

# Canonical INT8 GEMM tile geometries; the wave-cost selector picks among them at runtime.
_NVIDIA_TRITON_TILE_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("triton", 16, 32),
    ("triton", 16, 64),
    ("triton", 32, 64),
    ("triton", 64, 64),
    ("triton", 64, 128),
    ("triton", 128, 128),
)
_GEMM_WIDE_TILE_SHAPE: tuple[int, int] = (128, 256)
_SPILL_GLUON_M = 256
_SPILL_MIN_TRITON_M = 32
_SPILL_ALIGNED_NK = (512, 256)
_SPILL_TAIL_NK = (513, 272)
_SPILL_SEED_BASE = 700


def _nvidia_gemm_tile_shapes(target: AcceleratorTarget) -> tuple[tuple[str, int, int], ...]:
    wide_kernel = "gluon_tma" if target.supports_tma else "gluon_async_copy"
    return (*_NVIDIA_TRITON_TILE_SHAPES, (wide_kernel, *_GEMM_WIDE_TILE_SHAPE))


def _resolve_no_gemv(target: AcceleratorTarget) -> nv_tuning.NvidiaArchTuning:
    # Disable dp4a GEMV interception so GEMM and multi-GEMM sweeps measure pure GEMM kernels.
    prod = resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)
    return replace(prod, dp4a_gemv_max_rows=DispatchThreshold(limit=0))


def _nvidia_spill_shapes(
    target: AcceleratorTarget,
) -> Callable[[TileConfig], tuple[Sequence[tuple[int, int, int]], bool]]:
    def _shapes(cfg: TileConfig) -> tuple[Sequence[tuple[int, int, int]], bool]:
        if cfg.variant == "gluon_tma":
            return ((_SPILL_GLUON_M, *_SPILL_ALIGNED_NK),), False
        if cfg.variant == "gluon_async_copy":
            return (
                (_SPILL_GLUON_M, *_SPILL_ALIGNED_NK),
                (_SPILL_GLUON_M, _SPILL_ALIGNED_NK[0], _SPILL_TAIL_NK[1]),
            ), False
        specialize_m, _ = nv_tuning.triton_tile_options(target, cfg.group_size_m)
        m_vals = (
            (cfg.block_m, cfg.block_m + 1)
            if specialize_m
            else (max(_SPILL_MIN_TRITON_M, cfg.block_m),)
        )
        shapes = tuple((m, n, k) for m in m_vals for n, k in (_SPILL_ALIGNED_NK, _SPILL_TAIL_NK))
        return shapes, True

    return _shapes


def _prepare_nv_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[str, int, int], TileConfig]:
    prod = _resolve_no_gemv(target)
    tile_shapes = _nvidia_gemm_tile_shapes(target)

    @cache
    def make_be(cfg: TileConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(replace(prod, gemm=WaveSchedule(tiles=(WaveTile(cfg),))))

    return build_wave_gemm_harness(
        dev,
        target,
        tile_shapes=tile_shapes,
        make_backend_for_cfg=make_be,
        spill_probe_shapes=_nvidia_spill_shapes(target),
        num_sms=max(1, device_multiprocessor_count(dev)),
        spill_seed_base=_SPILL_SEED_BASE,
    )


GEMM = register_wave_schedule_stage(
    stage_id="convrot_int8_linear.gemm",
    backends=("cuda",),
    description=(
        "Tune NVIDIA ConvRot INT8 gemm WaveSchedule[TileConfig] with 2-term hardware "
        "occupancy calibration under cold-DRAM CUDA Graphs."
    ),
    tuning=nv_tuning,
    stage_field="gemm",
    tile_shapes=_nvidia_gemm_tile_shapes,
    prepare=_prepare_nv_gemm,
    use_cuda_graph=True,
    cold_l2=False,
)


# ---------------------------------------------------------------------------
# NVIDIA Zero-SMEM dp4a Decode GEMV Row Crossover (writable -> dp4a_gemv_max_rows)
# ---------------------------------------------------------------------------

_DP4A_WORKLOAD_NKS: tuple[tuple[int, int], ...] = (
    (1024, 4096),
    (2048, 4096),
    (4096, 4096),
    (4096, 14336),
    (14336, 4096),
)


def _prepare_nv_dp4a_max_rows(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[int, bool]:
    prod = resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)

    @cache
    def make_be(rows_limit: int) -> int8_dispatch.LinearBackend:
        return int8_dispatch.LinearBackend(
            nv_backend.make_backend(
                replace(prod, dp4a_gemv_max_rows=DispatchThreshold(limit=rows_limit))
            )
        )

    spill_fix = make_prepared_fixture(dev, rows=1, out_features=4096, in_features=4096, seed=760)
    use_pdl = nv_tuning.target_supports_pdl(target)

    def spills(_rows: int, enabled: bool) -> int:
        if not enabled:
            return 0
        probes: list[Callable[[], object]] = [
            lambda ops=o: nv_launch.launch_dp4a_gemv(ops, use_pdl=use_pdl)
            for o in (spill_fix.operands, spill_fix.bias_operands)
        ]
        return all_launched_spills(target, probes)

    live_sms = device_multiprocessor_count(dev) or None
    ring = ColdWeightRing(dev, dtype=torch.int8, seed=699)

    def runners(rows: int) -> list[Callable[[bool], torch.Tensor]]:
        out: list[Callable[[bool], torch.Tensor]] = []
        for idx, (n, k) in enumerate(_DP4A_WORKLOAD_NKS):
            fix = make_prepared_fixture(
                dev, rows=rows, out_features=n, in_features=k, seed=640 + rows * 16 + idx
            )
            w_views = ring.views(fix.operands.weight_qdata, max_slots=64)

            def _run(
                enabled: bool,
                f: PreparedLinearFixture = fix,
                weights: tuple[torch.Tensor, ...] = w_views,
                m: int = rows,
                out_f: int = n,
                in_f: int = k,
            ) -> torch.Tensor:
                be = make_be(m if enabled else 0)
                plan = be.vendor.select_execution_plan(
                    target, in_features=in_f, rows=m, out_features=out_f, num_sms=live_sms
                )
                return run_cold_weight_ring(
                    weights,
                    lambda w: be.execute_prepared_linear(
                        f.operands.input_qdata,
                        f.operands.input_scale,
                        w,
                        f.operands.weight_scale,
                        None,
                        f.dtype,
                        plan,
                        target=target,
                    ),
                )

            out.append(_run)
        return out

    return StageHarness(runners=runners, spills=spills)


DP4A_GEMV_MAX_ROWS = register_threshold_stage(
    stage_id="convrot_int8_linear.dp4a_gemv_max_rows",
    backends=("cuda",),
    description=(
        "Tune NVIDIA zero-SMEM Gluon dp4a decode GEMV vs Tensor Core GEMM row crossover "
        "under cold-L2 CUDA Graphs."
    ),
    tuning=nv_tuning,
    stage_field="dp4a_gemv_max_rows",
    enable_reason="use zero-SMEM Gluon dp4a GEMV",
    disable_reason="use Tensor Core Triton GEMM",
    prepare=_prepare_nv_dp4a_max_rows,
    use_cuda_graph=True,
    cold_l2=False,
)


# ---------------------------------------------------------------------------
# NVIDIA Multi-Projection Small-Batch GEMM (writable -> multi_gemm)
# ---------------------------------------------------------------------------


def _prepare_nv_multi_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, TileConfig]:
    prod = _resolve_no_gemv(target)

    @cache
    def make_be(cfg: TileConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(replace(prod, multi_gemm=cfg))

    return build_multi_gemm_harness(dev, target, make_backend_for_cfg=make_be, seed_base=800)


MULTI_GEMM = register_fixed_stage(
    stage_id="convrot_int8_linear.multi_gemm",
    backends=("cuda",),
    description="Tune NVIDIA 2..4-projection INT8 small-batch multi_gemm TileConfig.",
    tuning=nv_tuning,
    stage_field="multi_gemm",
    prepare=_prepare_nv_multi_gemm,
    use_cuda_graph=False,
)

__all__ = [
    "DP4A_GEMV_MAX_ROWS",
    "GEMM",
    "MULTI_GEMM",
]
