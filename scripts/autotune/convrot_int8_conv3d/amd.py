"""AMD RDNA4 V2 autotune stages for ConvRot INT8 Conv3D."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, TileConfig
from piper_kernels.ops._conv3d.convrot.int8._amd import backend as amd_backend
from piper_kernels.ops._conv3d.convrot.int8._amd import tuning as amd_tuning

from .._v2 import register_fixed_stage, register_wave_schedule_stage
from ..engine import StageHarness
from ._harness import TileShape, build_convolution_wave_harness, build_preparation_harness

_AMD_CONV_TILE_SHAPES: tuple[TileShape, ...] = (
    (32, 64),
    (64, 64),
    (64, 128),
    (128, 64),
    (128, 128),
    (128, 256),
)


def _prepare_amd_prep(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, BlockConfig]:
    return build_preparation_harness(dev, target, seed_base=130)


def _prepare_amd_conv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[TileShape, TileConfig]:
    return build_convolution_wave_harness(
        dev,
        target,
        backend=amd_backend.BACKEND,
        tile_shapes=_AMD_CONV_TILE_SHAPES,
        spill_probe_specs=lambda _cfg: (
            (256, 256, 5, 68, 120),
            (256, 256, 7, 29, 44),
        ),
        seed_base=230,
    )


PREPARATION = register_fixed_stage(
    stage_id="convrot_int8_conv3d.preparation",
    backends=("hip",),
    description="Tune AMD RDNA4 fixed 2-D channel-tiled Conv3D preparation BlockConfig.",
    tuning=amd_tuning,
    stage_field="preparation",
    prepare=_prepare_amd_prep,
)

CONVOLUTION = register_wave_schedule_stage(
    stage_id="convrot_int8_conv3d.convolution",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 Conv3D WaveSchedule across zero-spill WMMA tiles with "
        "exact-wave cold-L2 wave_cost calibration."
    ),
    tuning=amd_tuning,
    stage_field="convolution",
    tile_shapes=_AMD_CONV_TILE_SHAPES,
    prepare=_prepare_amd_conv,
    cold_l2=False,
)

__all__ = ["CONVOLUTION", "PREPARATION"]
