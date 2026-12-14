"""CPU unit tests for ConvRot INT8 Conv3D NVIDIA & AMD tuning schemas and planners."""

from dataclasses import replace

import pytest

from piper_kernels.ops._conv3d.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._conv3d.convrot.int8._nvidia import tuning as nv_tuning


def test_nvidia_validate_tuning_rejects_invalid_tables() -> None:
    sm80 = nv_tuning.ARCH_TUNINGS["sm80"]
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]

    with pytest.raises(ValueError, match="catch-all"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                preparation=replace(sm120.preparation, rules=sm120.preparation.rules[:-1]),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="catch-all"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                convolution=replace(sm120.convolution, rules=sm120.convolution.rules[:-1]),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="require TMA"):
        nv_tuning.validate_tuning(
            replace(
                sm80,
                convolution=replace(sm80.convolution, descriptor_channels=(128, 256)),
            ),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="exceeds"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                preparation=replace(
                    sm120.preparation,
                    rules=(
                        nv_tuning.NvidiaPreparationRule(
                            cfg=nv_tuning.NvidiaPreparationConfig(block_m=16, num_warps=4)
                        ),
                    ),
                ),
            ),
            arch="sm120",
        )


def test_amd_validate_tuning_rejects_invalid_tables() -> None:
    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]

    with pytest.raises(ValueError, match="catch-all"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                preparation=replace(gfx1201.preparation, rules=gfx1201.preparation.rules[:-1]),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="exceeds"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                preparation=replace(
                    gfx1201.preparation,
                    rules=(
                        amd_tuning.AmdPreparationRule(
                            cfg=amd_tuning.AmdPreparationConfig(block_m=2, num_warps=4)
                        ),
                    ),
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="require_aligned_n=True"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                convolution=replace(
                    gfx1201.convolution,
                    rules=(
                        amd_tuning.AmdConvolutionRule(
                            cfg=amd_tuning.AmdConvolutionConfig(128, 256, 64, 8, 2),
                            require_aligned_n=False,
                        ),
                        gfx1201.convolution.rules[-1],
                    ),
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="accumulator VGPRs/lane"):
        amd_tuning.validate_convolution_config(
            amd_tuning.AmdConvolutionConfig(128, 256, 64, 4, 2),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="64 KiB LDS"):
        amd_tuning.validate_convolution_config(
            amd_tuning.AmdConvolutionConfig(128, 256, 128, 8, 3),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="elements/lane"):
        amd_tuning.validate_preparation_config(
            amd_tuning.AmdPreparationConfig(block_m=2, num_warps=2),
            max_channels=2048,
            arch="gfx1201",
        )
