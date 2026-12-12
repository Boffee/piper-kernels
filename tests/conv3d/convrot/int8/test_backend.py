"""Convolution dispatch and unified target execution-plan contracts."""

import math
import sys
from dataclasses import replace
from functools import partial

import pytest
import torch
from _accelerators import mock_cuda_target
from torch._subclasses.fake_tensor import FakeTensorMode

import piper_kernels.ops  # noqa: F401
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._conv3d.convrot.int8 import contracts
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
    input_rows: int = 1024,
    output_rows: int = 1024,
    output_height: int = 16,
    weight_aligned: bool = True,
    group_norm: bool = False,
    convolution_plan: contracts.ConvolutionPlan | None = None,
) -> contracts.ConvolutionExecutionPlan:
    return _select_plan(
        target,
        contracts.Conv3dPlanInputs(
            channels=channels,
            outputs=outputs,
            input_rows=input_rows,
            output_rows=output_rows,
            output_height=output_height,
            weight_aligned=weight_aligned,
            group_norm=group_norm,
        ),
        convolution_plan=convolution_plan,
    )


SM120 = partial(_plan, AcceleratorTarget("cuda", "sm120"))
SM8X = partial(_plan, AcceleratorTarget("cuda", "sm89"))
RDNA4 = partial(_plan, AcceleratorTarget("hip", "gfx1201"))


@pytest.mark.parametrize(
    ("target", "supported"),
    [
        (AcceleratorTarget("cuda", "sm120"), True),
        (AcceleratorTarget("cuda", "sm121"), True),
        (AcceleratorTarget("cuda", "sm89"), True),
        (AcceleratorTarget("cuda", "sm86"), True),
        (AcceleratorTarget("cuda", "sm80"), True),
        (AcceleratorTarget("cuda", "sm87"), False),
        (AcceleratorTarget("cuda", "sm90"), False),
        (AcceleratorTarget("cuda", "sm100"), False),
        (AcceleratorTarget("cuda", "sm75"), False),
        (AcceleratorTarget("hip", "gfx1200"), True),
        (AcceleratorTarget("hip", "gfx1201"), True),
        (AcceleratorTarget("hip", "gfx1100"), False),
        (AcceleratorTarget("hip", "gfx942"), False),
        (AcceleratorTarget("hip", "gfx9999"), False),
        (AcceleratorTarget("cpu", "cpu"), False),
    ],
)
@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_target_support_selection(monkeypatch, target, supported, platform):
    monkeypatch.setattr(sys, "platform", platform)
    expected = supported and not (target.is_amd_hip and platform not in ("linux", "win32"))
    assert _supports_target(target) is expected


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
                weight_aligned=True,
                group_norm=fused,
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
                assert conv.block_m >= 16
                assert conv.block_n >= 16
                assert 32 <= conv.block_k <= 27 * channels
                assert conv.num_warps in (2, 4, 8)
                assert conv.num_stages >= 2
                if outputs <= 64:
                    assert conv.block_n <= 64
                if rows < 128:
                    assert conv.block_m <= 64
                if plan.use_weight_descriptor:
                    assert outputs % conv.block_n == 0
                    assert (27 * channels) % 16 == 0


def test_nvidia_preparation_plan_contracts():
    sm121 = partial(_plan, AcceleratorTarget("cuda", "sm121"))
    for channels in (64, 128, 256, 512, 1024, 2048, 4096):
        for rows in (64, 1024, 5000, 200_000):
            for group_norm in (False, True):
                assert (
                    sm121(channels=channels, input_rows=rows, group_norm=group_norm).preparation
                    == SM120(channels=channels, input_rows=rows, group_norm=group_norm).preparation
                )
                for select in (SM120, SM8X):
                    prep = select(
                        channels=channels, input_rows=rows, group_norm=group_norm
                    ).preparation
                    assert prep.block_m > 0
                    assert prep.block_m & (prep.block_m - 1) == 0
                    assert prep.block_m * channels <= 32768
                    assert prep.num_warps in (4, 8)
                    if channels <= 128:
                        mid = select(
                            channels=1024, input_rows=rows, group_norm=group_norm
                        ).preparation
                        wide = select(
                            channels=4096, input_rows=rows, group_norm=group_norm
                        ).preparation
                        assert prep.block_m >= mid.block_m
                        assert prep.block_m > wide.block_m


@pytest.mark.parametrize(
    ("channels", "outputs", "height", "aligned", "expected"),
    [
        (128, 128, 256, True, True),
        (128, 256, 16, True, True),
        (128, 256, 16, False, False),
        (128, 65, 256, True, False),
        (128, 128, 16, True, False),
        (256, 256, 256, True, True),
        (256, 512, 68, True, True),
        (512, 512, 256, True, False),
        (64, 64, 256, True, False),
    ],
)
def test_nvidia_descriptor_tuning(channels, outputs, height, aligned, expected):
    assert (
        SM120(
            channels=channels, outputs=outputs, output_height=height, weight_aligned=aligned
        ).use_weight_descriptor
        is expected
    )
    assert not SM8X(
        channels=channels, outputs=outputs, output_height=height, weight_aligned=aligned
    ).use_weight_descriptor


@pytest.mark.parametrize("architecture", ["sm80", "sm86", "sm89"])
def test_nvidia_selects_sm8x_tuning_for_the_family(architecture):
    assert _plan(AcceleratorTarget("cuda", architecture)) == SM8X()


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
    inputs = contracts.Conv3dPlanInputs(
        channels=128,
        outputs=128,
        input_rows=1024,
        output_rows=1024,
        output_height=16,
        weight_aligned=True,
        group_norm=False,
    )
    with pytest.raises(ValueError, match="no optimized tuning"):
        nv_backend.BACKEND.select_execution_plan(target, inputs)
    with pytest.raises(ValueError, match="no optimized tuning"):
        amd_backend.BACKEND.select_execution_plan(target, inputs)


@pytest.mark.parametrize(
    ("channels", "outputs", "rows", "expected"),
    [
        (128, 128, 1_114_112, (64, 128, 128, 4, 3)),
        (256, 512, 5120, (64, 128, 128, 4, 3)),
        (1024, 1024, 2048, (64, 128, 128, 4, 3)),
        (512, 512, 2047, (64, 64, 128, 4, 3)),
        (1024, 1024, 1280, (64, 64, 128, 4, 3)),
        (1024, 65, 1280, (64, 64, 128, 4, 3)),
        (1024, 64, 1280, (32, 32, 128, 2, 3)),
        (64, 7, 1_000_000, (32, 32, 128, 2, 3)),
    ],
)
def test_sm8x_convolution_tuning_uses_measured_tiles(channels, outputs, rows, expected):
    assert SM8X(channels=channels, outputs=outputs, output_rows=rows).convolution == (
        contracts.ConvolutionPlan(*expected)
    )


@pytest.mark.parametrize("fused", [False, True])
def test_strided_execution_selects_preparation_from_input_rows(fused):
    # 200,000 input rows cross the large-input preparation regime; 3,150 output rows do not.
    inputs = contracts.Conv3dPlanInputs.from_shapes(
        (1, 256, 1, 400, 500),
        256,
        (1, 8, 8),
        (1, 1, 1, 1, 2, 0),
        weight_aligned=True,
        group_norm=fused,
    )
    plan = nv_backend.BACKEND.select_execution_plan(AcceleratorTarget("cuda", "sm120"), inputs)
    expected_input = SM120(
        channels=256, outputs=256, input_rows=200_000, output_rows=200_000, group_norm=fused
    )
    expected_output = SM120(
        channels=256, outputs=256, input_rows=3_150, output_rows=3_150, group_norm=fused
    )
    assert plan.preparation == expected_input.preparation
    assert plan.preparation != expected_output.preparation
    assert plan.convolution == expected_output.convolution
    assert plan.convolution != expected_input.convolution


@pytest.mark.parametrize("architecture", ["sm120", "sm89"])
@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("block_n", [64, 128, 256])
def test_tuning_tile_recomputes_descriptor_eligibility(architecture, aligned, block_n):
    target = AcceleratorTarget("cuda", architecture)
    inputs = contracts.Conv3dPlanInputs.from_shapes(
        (1, 128, 1, 4, 4),
        192,
        (1, 1, 1),
        (1, 1, 1, 1, 2, 0),
        weight_aligned=aligned,
        group_norm=False,
    )
    production = nv_backend.BACKEND.select_execution_plan(target, inputs)
    tile = contracts.ConvolutionPlan(64, block_n, 128, 4, 3)
    candidate = nv_backend.BACKEND.select_execution_plan(target, inputs, convolution_plan=tile)
    assert candidate.convolution == tile
    assert candidate.preparation == production.preparation
    assert production.use_weight_descriptor is (
        architecture == "sm120" and aligned and 192 % production.convolution.block_n == 0
    )
    assert candidate.use_weight_descriptor is (
        architecture == "sm120" and aligned and block_n == 64
    )


def test_amd_tuning_rejects_unsupported_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1201")) is None


@pytest.mark.parametrize("channels", [64, 128, 256, 512, 1024, 2048, 4096])
def test_amd_preparation_bounds_rotation_tile_and_never_uses_descriptors(channels):
    for fused in (False, True):
        prep = RDNA4(channels=channels, input_rows=32768, group_norm=fused).preparation
        assert prep.block_m * channels <= 4096
        assert prep.block_m > 0
        assert prep == RDNA4(channels=channels, input_rows=16, group_norm=fused).preparation
    assert not RDNA4(channels=channels, outputs=256, output_height=256).use_weight_descriptor


def test_amd_convolution_plan_contracts():
    for channels in (64, 128, 256, 512, 1024):
        for outputs in (32, 64, 128, 256, 384, 512, 1024, 16384):
            for rows in (18, 64, 192, 1024, 3072, 8192, 40960):
                plan = RDNA4(channels=channels, outputs=outputs, output_rows=rows)
                conv = plan.convolution
                assert plan.lds_only_fences
                assert not plan.use_weight_descriptor
                assert conv.num_stages >= 2
                assert conv.num_stages in amd_tuning.CONV_NUM_STAGES_VALUES
                assert conv.num_warps in (4, 8)
                if conv.block_n == 256:
                    assert outputs % 256 == 0
                if conv.block_m == 128:
                    assert math.ceil(rows / conv.block_m) * math.ceil(outputs / conv.block_n) >= 64
                if rows < 128:
                    assert conv.block_m <= 64
                if outputs < 64 or rows < 64:
                    assert conv.block_n == 64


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
        preparation=nv_tuning.NvidiaPreparationTuning(
            rules=(
                nv_tuning.NvidiaPreparationRule(
                    cfg=nv_tuning.NvidiaPreparationConfig(block_m=8, num_warps=4)
                ),
            )
        ),
        convolution=replace(
            nv_tuning.ARCH_TUNINGS["sm120"].convolution,
            rules=(
                nv_tuning.NvidiaConvolutionRule(
                    cfg=nv_tuning.NvidiaConvolutionConfig(64, 64, 64, 4, 2)
                ),
            ),
        ),
    )
    nv_plan = nv_backend.make_backend(custom_nv).select_execution_plan(
        sm120,
        contracts.Conv3dPlanInputs(
            channels=128,
            outputs=256,
            input_rows=1024,
            output_rows=1024,
            output_height=16,
            weight_aligned=True,
            group_norm=False,
        ),
    )
    assert nv_plan.preparation == contracts.PreparationPlan(8, 4)
    assert nv_plan.convolution == contracts.ConvolutionPlan(64, 64, 64, 4, 2)
    assert nv_plan.use_weight_descriptor is True

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    custom_amd = replace(
        amd_tuning.ARCH_TUNINGS["gfx1201"],
        convolution=replace(
            amd_tuning.ARCH_TUNINGS["gfx1201"].convolution,
            use_int8_accumulator_seed=False,
            rules=(
                amd_tuning.AmdConvolutionRule(
                    cfg=amd_tuning.AmdConvolutionConfig(64, 64, 64, 4, 2)
                ),
            ),
        ),
    )
    amd_plan = amd_backend.make_backend(custom_amd).select_execution_plan(
        gfx1201,
        contracts.Conv3dPlanInputs(
            channels=256,
            outputs=256,
            input_rows=8192,
            output_rows=8192,
            output_height=32,
            weight_aligned=True,
            group_norm=False,
        ),
    )
    assert amd_plan.accumulator_seed == 0
    assert amd_plan.convolution == contracts.ConvolutionPlan(64, 64, 64, 4, 2)
