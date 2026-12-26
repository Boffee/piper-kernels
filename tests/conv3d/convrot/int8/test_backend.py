"""Convolution dispatch and unified target execution-plan contracts."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from _accelerators import mock_cuda_target
from torch._subclasses.fake_tensor import FakeTensorMode

import piper_kernels.ops  # noqa: F401
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, TileConfig, WaveSchedule, WaveTile
from piper_kernels.ops._conv3d.convrot.int8 import contracts, dispatch
from piper_kernels.ops._conv3d.convrot.int8._amd import backend as amd_backend
from piper_kernels.ops._conv3d.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._conv3d.convrot.int8._nvidia import backend as nv_backend
from piper_kernels.ops._conv3d.convrot.int8._nvidia import tuning as nv_tuning


def _supports_target(target: AcceleratorTarget) -> bool:
    return (
        nv_tuning.resolve_arch_tuning(target) or amd_tuning.resolve_arch_tuning(target)
    ) is not None


def _select_plan(
    target: AcceleratorTarget,
    inputs: contracts.Conv3dPlanInputs,
    *,
    convolution_plan: contracts.ConvolutionPlan | None = None,
) -> contracts.ConvolutionExecutionPlan:
    if target.is_nvidia_cuda:
        return nv_backend.BACKEND.select_execution_plan(
            target, inputs, convolution_plan=convolution_plan
        )
    if target.is_amd_hip:
        return amd_backend.BACKEND.select_execution_plan(
            target, inputs, convolution_plan=convolution_plan
        )
    raise ValueError(f"ConvRot INT8 Conv3D execution has no optimized tuning for {target}")


def _plan(
    target: AcceleratorTarget,
    *,
    channels: int = 128,
    outputs: int = 128,
    output_rows: int = 1024,
    num_multiprocessors: int = 0,
    convolution_plan: contracts.ConvolutionPlan | None = None,
) -> contracts.ConvolutionExecutionPlan:
    return _select_plan(
        target,
        contracts.Conv3dPlanInputs(
            channels=channels,
            outputs=outputs,
            output_rows=output_rows,
            num_multiprocessors=num_multiprocessors,
        ),
        convolution_plan=convolution_plan,
    )


SM120 = partial(_plan, AcceleratorTarget("cuda", "sm120"))
SM8X = partial(_plan, AcceleratorTarget("cuda", "sm89"))
RDNA4 = partial(_plan, AcceleratorTarget("hip", "gfx1201"))


@pytest.mark.parametrize("fused", [False, True])
def test_custom_op_rejects_cpu_and_unsupported_gpu(monkeypatch, fused):
    activation = torch.zeros(1, 64, 1, 3, 3, dtype=torch.float16)
    base = (
        activation,
        torch.zeros(4, 3, 3, 3, 64, dtype=torch.int8),
        torch.ones(4, 1),
        None,
        64,
        torch.tensor(0.02),
        [1, 1, 1],
        [1, 1, 1, 1, 2, 0],
        True,
        None,
    )
    args = (*base, torch.ones(64), torch.zeros(64), 8, 1e-6) if fused else base
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        torch.ops.piper_kernels.convrot_int8_conv3d.default(*args)

    # Direct custom_op calls must validate metadata before target/dispatch checks.
    bad_stride = (*base[:6], [0, 1, 1], *base[7:])
    with pytest.raises(ValueError, match="stride must contain three positive integers"):
        torch.ops.piper_kernels.convrot_int8_conv3d.default(*bad_stride)

    mock_cuda_target(monkeypatch, (7, 5))
    with FakeTensorMode():
        operand = torch.empty(0, device="cuda:0")
        fake_args = tuple(
            torch.empty(t.shape, dtype=t.dtype, device="cuda:0")
            if isinstance(t, torch.Tensor)
            else t
            for t in args
        )
        fake_out = torch.ops.piper_kernels.convrot_int8_conv3d.default(*fake_args)
    assert fake_out.shape == (1, 4, 1, 3, 3)
    assert fake_out.dtype is torch.float16
    assert fake_out.device == torch.device("cuda:0")

    unsupported = AcceleratorTarget.from_device(operand.device)
    assert not _supports_target(unsupported)
    with pytest.raises(ValueError, match="no optimized tuning"):
        nv_backend.BACKEND.select_execution_plan(
            unsupported,
            contracts.Conv3dPlanInputs.from_shapes(
                activation.shape,
                4,
                (1, 1, 1),
                (1, 1, 1, 1, 2, 0),
            ),
        )


def test_sm120_convolution_plan_contracts():
    for channels in (64, 128, 256, 512, 1024, 2048):
        for outputs in (32, 64, 128, 256, 384, 512, 1024):
            for rows in (16, 128, 1280, 5040, 20160, 293760):
                plan = SM120(channels=channels, outputs=outputs, output_rows=rows)
                conv = plan.convolution
                assert conv == SM120(channels=128, outputs=outputs, output_rows=rows).convolution
                assert not plan.lds_only_fences
                assert plan.accumulator_seed == 0
                for size in (conv.block_m, conv.block_n, conv.block_k):
                    assert size > 0
                    assert size & (size - 1) == 0
                assert conv.block_m >= 32
                assert conv.block_n >= 32
                assert 64 <= conv.block_k <= 27 * channels
                assert conv.num_warps in (4, 8)
                assert conv.num_stages >= 2

    # Wave-cost palette scales smoothly from small 32x32 tiles up to peak 128x128 tiles.
    small = SM120(outputs=64, output_rows=96).convolution
    large = SM120(outputs=512, output_rows=40800).convolution
    assert (small.block_m, small.block_n) == (32, 32)
    assert (large.block_m, large.block_n) == (128, 128)


def test_nvidia_preparation_plan_contracts():
    sm121 = partial(_plan, AcceleratorTarget("cuda", "sm121"))
    for select in (SM120, sm121, SM8X):
        prep = select(channels=256, output_rows=1024).preparation
        assert prep.block_m in nv_tuning.PREP_BLOCK_SIZE_VALUES
        assert prep.num_warps in nv_tuning.PREP_NUM_WARPS_VALUES
        # 2D channel-tiled preparation uses one fixed config across all shapes.
        assert prep == select(channels=4096, output_rows=200_000).preparation
    assert sm121().preparation == SM120().preparation


def test_default_execution_plan_uses_live_device_multiprocessor_count_when_target_is_implicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify implicit-target planning uses live device SM count, not arch defaults."""
    mock_cuda_target(monkeypatch, (12, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(multi_processor_count=32),
    )
    # Use an uncached FakeTensorMode device index so live SM probing hits the mocked property.
    with FakeTensorMode():
        x = torch.empty(1, 128, 1, 64, 64, device="cuda:99", dtype=torch.float16)
        w = torch.empty(128, 3, 3, 3, 128, device="cuda:99", dtype=torch.int8)
    pads = (1, 1, 1, 1, 2, 0)
    live_plan = dispatch.default_execution_plan(x, w, (1, 1, 1), padding=pads)
    default_plan = dispatch.default_execution_plan(
        x, w, (1, 1, 1), padding=pads, target=AcceleratorTarget("cuda", "sm120")
    )
    # 4096 rows x 128 outputs saturates a 32-SM GPU (larger tile) vs 170-SM arch default.
    live_area = live_plan.convolution.block_m * live_plan.convolution.block_n
    default_area = default_plan.convolution.block_m * default_plan.convolution.block_n
    assert live_area > default_area


@pytest.mark.parametrize("architecture", ["sm80", "sm86", "sm89"])
def test_nvidia_selects_sm8x_tuning_for_the_family(architecture):
    target = AcceleratorTarget("cuda", architecture)
    assert _plan(target, num_multiprocessors=128) == SM8X(num_multiprocessors=128)


@pytest.mark.parametrize(
    "target",
    [
        AcceleratorTarget("cuda", "sm87"),
        AcceleratorTarget("cuda", "sm90"),
        AcceleratorTarget("cuda", "sm100"),
        AcceleratorTarget("cpu"),
    ],
)
def test_dispatch_rejects_unsupported_targets(target):
    inputs = contracts.Conv3dPlanInputs(channels=128, outputs=128, output_rows=1024)
    with pytest.raises(ValueError, match="no optimized tuning"):
        nv_backend.BACKEND.select_execution_plan(target, inputs)
    with pytest.raises(ValueError, match="no optimized tuning"):
        amd_backend.BACKEND.select_execution_plan(target, inputs)


def test_amd_preparation_and_convolution_plan_contracts():
    for channels in (64, 128, 256, 512, 1024, 2048, 4096):
        prep = RDNA4(channels=channels, output_rows=32768).preparation
        assert prep.block_m in amd_tuning.PREP_BLOCK_SIZE_VALUES
        assert prep == RDNA4(channels=channels, output_rows=16).preparation

    for channels in (64, 128, 256, 512, 1024):
        for outputs in (32, 64, 128, 256, 384, 512, 1024, 16384):
            for rows in (18, 64, 192, 1024, 3072, 8192, 40960):
                plan = RDNA4(channels=channels, outputs=outputs, output_rows=rows)
                conv = plan.convolution
                assert plan.lds_only_fences
                assert conv.num_stages in amd_tuning.CONV_NUM_STAGES_VALUES
                assert conv.num_warps in amd_tuning.CONV_NUM_WARPS_VALUES

    # Analytical wave-cost selects compact tiles on small grids and wide tiles on large volumes.
    assert RDNA4(outputs=32, output_rows=3072).convolution.block_n == 64
    assert RDNA4(outputs=384, output_rows=18).convolution.block_n == 64
    assert RDNA4(outputs=256, output_rows=16384).convolution.block_n == 256


def test_convolution_accumulator_seed_contracts():
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    tile_64 = contracts.ConvolutionPlan(64, 64, 64, 4, 2)
    wide_tile = contracts.ConvolutionPlan(128, 256, 64, 8, 2)
    # 64-tile minimum and 4096-element reduction minimum checked with explicit plans.
    assert (
        _plan(
            gfx1201, channels=256, outputs=64, output_rows=4032, convolution_plan=tile_64
        ).accumulator_seed
        == 0
    )
    assert (
        _plan(
            gfx1201, channels=256, outputs=64, output_rows=4096, convolution_plan=tile_64
        ).accumulator_seed
        == 0x155555
    )
    assert (
        _plan(
            gfx1201, channels=256, outputs=256, output_rows=4096, convolution_plan=wide_tile
        ).accumulator_seed
        == 0
    )
    assert (
        _plan(
            gfx1201, channels=256, outputs=256, output_rows=8192, convolution_plan=wide_tile
        ).accumulator_seed
        == 0x155555
    )
    assert (
        _plan(
            gfx1201, channels=128, outputs=256, output_rows=8192, convolution_plan=wide_tile
        ).accumulator_seed
        == 0
    )
    assert (
        _plan(
            gfx1201, channels=152, outputs=256, output_rows=8192, convolution_plan=wide_tile
        ).accumulator_seed
        == 0x155555
    )
    # Only gfx1201 uses the zero-crossing seed.
    assert _plan(gfx1200, channels=256, outputs=256, output_rows=8192).accumulator_seed == 0
    assert (
        _plan(
            gfx1200, channels=256, outputs=256, output_rows=8192, convolution_plan=wide_tile
        ).accumulator_seed
        == 0
    )
    assert (
        SM120(
            channels=256, outputs=256, output_rows=8192, convolution_plan=wide_tile
        ).accumulator_seed
        == 0
    )
    assert (
        SM8X(
            channels=256, outputs=256, output_rows=8192, convolution_plan=wide_tile
        ).accumulator_seed
        == 0
    )


def test_make_backend_execution_plan_overrides():
    sm120 = AcceleratorTarget("cuda", "sm120")
    custom_nv = replace(
        nv_tuning.ARCH_TUNINGS["sm120"],
        preparation=BlockConfig(block_size=8, num_warps=4),
        convolution=WaveSchedule(tiles=(WaveTile(TileConfig(64, 64, 64, 4, 2)),)),
    )
    nv_plan = nv_backend.make_backend(custom_nv).select_execution_plan(
        sm120,
        contracts.Conv3dPlanInputs(channels=128, outputs=256, output_rows=1024),
    )
    assert nv_plan.preparation == contracts.PreparationPlan(8, 4)
    assert nv_plan.convolution == contracts.ConvolutionPlan(64, 64, 64, 4, 2)

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    custom_amd = replace(
        amd_tuning.ARCH_TUNINGS["gfx1201"],
        preparation=BlockConfig(block_size=4, num_warps=8),
        convolution=WaveSchedule(tiles=(WaveTile(TileConfig(64, 64, 64, 4, 2)),)),
    )
    amd_plan = amd_backend.make_backend(custom_amd).select_execution_plan(
        gfx1201,
        contracts.Conv3dPlanInputs(channels=256, outputs=256, output_rows=8192),
    )
    assert amd_plan.preparation == contracts.PreparationPlan(4, 8)
    assert amd_plan.convolution == contracts.ConvolutionPlan(64, 64, 64, 4, 2)
    assert amd_plan.accumulator_seed == 0x155555
