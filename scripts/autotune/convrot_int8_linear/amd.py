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
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning

from .._v2 import prepare_fixed_field, register_fixed_stage, register_wave_schedule_stage
from ..engine import StageHarness, resolve_prod_tuning
from ._harness import build_multi_gemm_harness, build_wave_gemm_harness

# Canonical RDNA4 INT8 GEMM tile geometries calibrated on exact-wave workloads.
_AMD_GEMM_TILE_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 64),
    (32, 32),
    (32, 64),
    (64, 32),
    (64, 64),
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
        probe_shapes = [(max(64, cfg.block_m), 512, 256), (max(64, cfg.block_m) + 1, 513, 272)]
        if gfx1201_int8_accumulator_seed(target, 4096, 64) > 0:
            probe_shapes.append((max(128, cfg.block_m) * 4, max(256, cfg.block_n) * 16, 4096))
        return probe_shapes, True

    return build_wave_gemm_harness(
        dev,
        target,
        tile_shapes=_AMD_GEMM_TILE_SHAPES,
        make_backend_for_cfg=make_be,
        spill_probe_shapes=spill_shapes,
        num_sms=device_multiprocessor_count(dev),
        spill_seed_base=720,
    )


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
