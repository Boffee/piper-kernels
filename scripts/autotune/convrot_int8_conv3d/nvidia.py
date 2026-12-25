"""NVIDIA SM8x/SM12x V2 autotune stages for ConvRot INT8 Conv3D."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, TileConfig
from piper_kernels.ops._conv3d.convrot.int8._nvidia import backend as nv_backend
from piper_kernels.ops._conv3d.convrot.int8._nvidia import tuning as nv_tuning

from .._v2 import register_fixed_stage, register_wave_schedule_stage
from ..engine import StageHarness
from ._harness import TileShape, build_convolution_wave_harness, build_preparation_harness

_NV_CONV_TILE_SHAPES: tuple[TileShape, ...] = (
    (32, 32),
    (64, 32),
    (64, 64),
    (64, 128),
    (128, 64),
    (128, 128),
)


def _prepare_nv_prep(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, BlockConfig]:
    return build_preparation_harness(dev, target, seed_base=110)


def _prepare_nv_conv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[TileShape, TileConfig]:
    return build_convolution_wave_harness(
        dev,
        target,
        backend=nv_backend.BACKEND,
        tile_shapes=_NV_CONV_TILE_SHAPES,
        spill_probe_specs=lambda _cfg: ((512, 256, 3, 17, 19),),
        seed_base=210,
    )


PREPARATION = register_fixed_stage(
    stage_id="convrot_int8_conv3d.preparation",
    backends=("cuda",),
    description="Tune NVIDIA SM8x/SM12x fixed 2-D channel-tiled Conv3D preparation BlockConfig.",
    tuning=nv_tuning,
    stage_field="preparation",
    prepare=_prepare_nv_prep,
)

CONVOLUTION = register_wave_schedule_stage(
    stage_id="convrot_int8_conv3d.convolution",
    backends=("cuda",),
    description=(
        "Tune NVIDIA SM8x/SM12x Conv3D WaveSchedule across zero-spill 2-D tiles with "
        "2-term hardware occupancy calibration under cold-DRAM CUDA Graphs."
    ),
    tuning=nv_tuning,
    stage_field="convolution",
    tile_shapes=_NV_CONV_TILE_SHAPES,
    prepare=_prepare_nv_conv,
    cold_l2=False,
)

__all__ = ["CONVOLUTION", "PREPARATION"]
