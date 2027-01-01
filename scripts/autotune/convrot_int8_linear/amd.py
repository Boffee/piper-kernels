"""AMD gfx1200/gfx1201 V2 autotuning stage definitions for ConvRot INT8 W8A8 linear."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton._amd.accumulator_seed import gfx1201_int8_accumulator_seed
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    device_multiprocessor_count,
)
from piper_kernels._tuning import TileConfig, WaveSchedule, WaveTile
from piper_kernels.ops import Activation
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.int8._amd import kernels as amd_kernels
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.int8.contracts import GemmOperands, SwigluOperands

from .._v2 import prepare_fixed_field, register_fixed_stage, register_wave_schedule_stage
from ..engine import StageHarness, all_launched_spills, resolve_prod_tuning
from ._harness import build_multi_gemm_harness, build_wave_gemm_harness, make_prepared_fixture

# Canonical RDNA4 INT8 GEMM tile geometries calibrated on exact-wave workloads.
_AMD_GEMM_TILE_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 64),
    (32, 32),
    (32, 64),
    (64, 32),
    (64, 64),
    (64, 128),
    (128, 128),
    (128, 256),
)


def _prepare_amd_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], TileConfig]:
    prod = resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)

    @cache
    def make_be(cfg: TileConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(replace(prod, gemm=WaveSchedule(tiles=(WaveTile(cfg),))))

    def spill_shapes(cfg: TileConfig) -> tuple[Sequence[tuple[int, int, int]], bool]:
        m_aligned = max(64, cfg.block_m)
        probe_shapes = [
            (m_aligned, 512, 256),
            (m_aligned + 1, 512, 256),
            (m_aligned + 1, 513, 272),
        ]
        if gfx1201_int8_accumulator_seed(target, 4096, 64) > 0:
            seeded_m = max(128, cfg.block_m) * 4
            seeded_n = max(256, cfg.block_n) * 16
            probe_shapes.extend(((seeded_m, seeded_n, 4096), (seeded_m + 1, seeded_n, 4096)))
        return probe_shapes, True

    harness = build_wave_gemm_harness(
        dev,
        target,
        tile_shapes=_AMD_GEMM_TILE_SHAPES,
        make_backend_for_cfg=make_be,
        spill_probe_shapes=spill_shapes,
        num_sms=device_multiprocessor_count(dev),
        spill_seed_base=720,
    )
    base_spills = harness.spills
    assert base_spills is not None
    clamped_swiglu = Activation.swiglu(gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0)

    @cache
    def paired_fixture(
        m: int, n: int, k: int, dtype: torch.dtype
    ) -> tuple[GemmOperands, SwigluOperands, SwigluOperands]:
        fix = make_prepared_fixture(
            dev,
            rows=m,
            out_features=n,
            in_features=k,
            dtype=dtype,
            seed=910 + m + n + (1 if dtype is torch.float16 else 0),
        )
        ops = fix.bias_operands
        assert ops.bias is not None
        paired_ops = replace(
            ops,
            output=torch.empty((m, 2 * n), device=dev, dtype=fix.dtype),
            second_bias=ops.bias,
            paired=True,
        )
        swiglu_ops = SwigluOperands(
            input_qdata=ops.input_qdata,
            input_scale=ops.input_scale,
            weight_qdata=ops.weight_qdata,
            weight_scale=ops.weight_scale,
            bias=ops.bias,
            output=ops.output,
            second_weight=ops.weight_qdata,
            second_scale=ops.weight_scale,
            second_bias=ops.bias,
            activation=clamped_swiglu,
        )
        return paired_ops, swiglu_ops, replace(swiglu_ops, activation=Activation.swiglu())

    def spills(shape: tuple[int, int], cfg: TileConfig) -> int | None:
        total = base_spills(shape, cfg)
        if total is None or total > 0:
            return total
        be = make_be(cfg)
        m, n, k = max(64, cfg.block_m) + 1, max(256, cfg.block_n) * 8, 4096
        plan = be.select_execution_plan(target, in_features=k, rows=m, out_features=2 * n)
        if not be.supports_swiglu_epilogue(
            target, plan, torch.bfloat16, in_features=k, out_features=n, rows=m
        ):
            return 0
        probes = []
        for dtype in (torch.bfloat16, torch.float16):
            paired_ops, clamped_ops, plain_ops = paired_fixture(m, n, k, dtype)
            probes.extend(
                (
                    lambda po=paired_ops, dt=dtype: be.launch_prepared_linear(
                        po, logical_dtype=dt, execution_plan=plan, target=target
                    ),
                    lambda co=clamped_ops: be.try_launch_prepared_swiglu(
                        co, execution_plan=plan, target=target
                    ),
                    lambda so=plain_ops: be.try_launch_prepared_swiglu(
                        so, execution_plan=plan, target=target
                    ),
                )
            )
        return all_launched_spills(
            target,
            probes,
            require_kernels=(amd_kernels.int8_paired_gemm_amd_kernel,),
        )

    return replace(harness, spills=spills)


GEMM = register_wave_schedule_stage(
    stage_id="convrot_int8_linear.gemm",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 ConvRot INT8 gemm WaveSchedule[TileConfig] with 2-term hardware "
        "occupancy calibration and AMDGPU spill verification."
    ),
    tuning=amd_tuning,
    stage_field="gemm",
    tile_shapes=_AMD_GEMM_TILE_SHAPES,
    prepare=_prepare_amd_gemm,
    use_cuda_graph=True,
    cold_l2=False,
)


MULTI_GEMM = register_fixed_stage(
    stage_id="convrot_int8_linear.multi_gemm",
    backends=("hip",),
    description="Tune AMD RDNA4 2..4-projection INT8 small-batch multi_gemm TileConfig.",
    tuning=amd_tuning,
    stage_field="multi_gemm",
    prepare=prepare_fixed_field(
        tuning=amd_tuning,
        make_backend=amd_backend.make_backend,
        stage_field="multi_gemm",
        build_harness=lambda dev, target, make_be: build_multi_gemm_harness(
            dev, target, make_backend_for_cfg=make_be, seed_base=840
        ),
    ),
    use_cuda_graph=False,
)

__all__ = [
    "GEMM",
    "MULTI_GEMM",
]
