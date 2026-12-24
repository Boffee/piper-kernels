"""Pure-CPU V2 closed-vocabulary tuning invariants for ConvRot INT8 Conv3D."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, TileConfig, WaveSchedule, WaveTile
from piper_kernels.ops._conv3d.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._conv3d.convrot.int8._nvidia import tuning as nv_tuning


def test_nvidia_tuning_invariants_and_rejection() -> None:
    """Validate every NVIDIA Conv3D table and reject out-of-bounds or malformed schedules."""
    for arch, table in nv_tuning.ARCH_TUNINGS.items():
        nv_tuning.validate_tuning(table, arch=arch)
        assert nv_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", arch)) is table
        assert isinstance(table.preparation, BlockConfig)
        assert isinstance(table.convolution, WaveSchedule)
        assert 1 <= len(table.convolution.tiles) <= 8

    base = nv_tuning.ARCH_TUNINGS["sm120"]
    with pytest.raises(ValueError, match="block_size"):
        nv_tuning.validate_tuning(
            replace(base, preparation=BlockConfig(block_size=128, num_warps=4)),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="non-empty"):
        nv_tuning.validate_tuning(
            replace(base, convolution=WaveSchedule(tiles=())),
            arch="sm120",
        )
    tile = base.convolution.tiles[0].config
    with pytest.raises(ValueError, match="duplicate"):
        nv_tuning.validate_tuning(
            replace(base, convolution=WaveSchedule(tiles=(WaveTile(tile), WaveTile(tile)))),
            arch="sm120",
        )
    with pytest.raises(ValueError, match=r"1\.0"):
        nv_tuning.validate_tuning(
            replace(base, convolution=WaveSchedule(tiles=(WaveTile(tile, wave_cost=1.5),))),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="group_size_m"):
        nv_tuning.validate_tuning(
            replace(
                base,
                convolution=WaveSchedule(tiles=(WaveTile(replace(tile, group_size_m=8)),)),
            ),
            arch="sm120",
        )


def test_amd_tuning_invariants_and_rejection() -> None:
    """Validate every AMD RDNA4 Conv3D table and reject VGPR/LDS budget violations."""
    for arch, table in amd_tuning.ARCH_TUNINGS.items():
        amd_tuning.validate_tuning(table, arch=arch)
        assert isinstance(table.preparation, BlockConfig)
        assert isinstance(table.convolution, WaveSchedule)

    base = amd_tuning.ARCH_TUNINGS["gfx1201"]
    with pytest.raises(ValueError, match="elements/lane"):
        amd_tuning.validate_tuning(
            replace(base, preparation=BlockConfig(block_size=16, num_warps=2)),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="VGPRs/lane"):
        amd_tuning.validate_tuning(
            replace(
                base,
                convolution=WaveSchedule(
                    tiles=(WaveTile(TileConfig(128, 256, 64, num_warps=4, num_stages=2)),)
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="LDS"):
        amd_tuning.validate_tuning(
            replace(
                base,
                convolution=WaveSchedule(
                    tiles=(WaveTile(TileConfig(128, 256, 256, num_warps=8, num_stages=2)),)
                ),
            ),
            arch="gfx1201",
        )
