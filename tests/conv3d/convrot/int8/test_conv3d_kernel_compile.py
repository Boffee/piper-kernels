"""Offline matrix-instruction and preparation coverage for ConvRot INT8 Conv3D."""

import re
import sys

import pytest
import triton
from _accelerators import rocm_fences_only_lds
from _nvidia_resources import compile_with_spill_stores
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._conv3d.convrot.int8 import contracts, kernels
from piper_kernels.ops._conv3d.convrot.int8._amd import backend as amd_backend
from piper_kernels.ops._conv3d.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._conv3d.convrot.int8._nvidia import backend as nv_backend
from piper_kernels.ops._conv3d.convrot.int8._nvidia import tuning as nv_tuning


def _select_plan(
    target: AcceleratorTarget,
    inputs: contracts.Conv3dPlanInputs,
    *,
    convolution_plan: contracts.ConvolutionPlan | None = None,
) -> contracts.ConvolutionExecutionPlan:
    vendor = amd_backend.BACKEND if target.is_amd_hip else nv_backend.BACKEND
    return vendor.select_execution_plan(target, inputs, convolution_plan=convolution_plan)


def _conv3d_source(
    *,
    channels,
    spatial,
    causal,
    schedule,
    has_bias,
    has_residual,
    residual_contiguous,
    accumulator_seed=0,
    runtime_specialized=False,
):
    frames, height, width = spatial
    residual_axes = (
        ("batch", "channel", "frame", "height")
        if runtime_specialized
        else ("batch", "channel", "frame", "height", "width")
    )
    signature = {
        "input_ptr": "*i8",
        "weight_ptr": "*i8",
        "weight_scale_ptr": "*fp32",
        "bias_ptr": "*fp16",
        "residual_ptr": "*fp16",
        "output_ptr": "*fp16",
        "output_rows": "i32",
        "output_channels": "i32",
        "input_scale": "*fp32",
        **{f"residual_stride_{axis}": "i64" for axis in residual_axes},
    }
    constexprs: dict[str, object] = {
        "input_channels": channels,
        "input_frames": frames,
        "input_height": height,
        "input_width": width,
        "output_frames": frames if causal else 1,
        "output_height": height if causal else height - 2,
        "output_width": width if causal else width - 2,
        "stride_frames": 1,
        "stride_height": 1,
        "stride_width": 1,
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "block_k": schedule.block_k,
        "bias_stride": 1 if runtime_specialized else 2,
        "has_bias": has_bias,
        "has_residual": has_residual,
        "residual_contiguous": residual_contiguous,
        "padding_front": 2 if causal else 0,
        "padding_top": 1 if causal else 0,
        "padding_left": 1 if causal else 0,
        "spatial_reflection": causal,
        "use_weight_descriptor": False,
        "loop_num_stages": schedule.num_stages,
        "accumulator_seed": accumulator_seed,
    }
    if runtime_specialized:
        constexprs["residual_stride_width"] = 1
        out_rows = frames * height * width if causal else (height - 2) * (width - 2)
        div16_indices = (0, 1, 2, 3, 4, 5, 6, 7) if out_rows % 16 == 0 else (0, 1, 2, 3, 4, 5, 7)
        return ASTSource(
            kernels.conv3d_kernel,
            signature,
            constexprs=constexprs,
            attrs={(i,): [["tt.divisibility", 16]] for i in div16_indices},
        )
    return ASTSource(kernels.conv3d_kernel, signature, constexprs=constexprs)


def _prepare_source(
    *,
    channels: int,
    group_size: int,
    block_m: int,
    fused: bool,
    accelerator_backend: str,
    dtype: str = "fp16",
    runtime_specialized: bool = False,
) -> ASTSource:
    stride_axes = (
        ("batch", "channel", "frame", "height")
        if runtime_specialized
        else ("batch", "channel", "frame", "height", "width")
    )
    signature = {
        "input_ptr": f"*{dtype}",
        "output_ptr": "*i8",
        "token_count": "i32",
        "input_scale": "*fp32",
        **{f"stride_{axis}": "i64" for axis in stride_axes},
    }
    constants: dict[str, object] = {
        "token_volume": 3 * 17 * 19,
        "input_height": 17,
        "input_width": 19,
        "channels": channels,
        "group_size": group_size,
        "accelerator_backend": accelerator_backend,
        "block_m": block_m,
        "has_group_norm_silu": fused,
    }
    if runtime_specialized:
        constants["stride_width"] = 1
    attrs: dict[tuple[int, ...], list[list[object]]] = {
        (0,): [["tt.divisibility", 16]],
        (1,): [["tt.divisibility", 16]],
    }
    if fused:
        for idx, name in (
            (17, "affine_weight_ptr"),
            (18, "affine_bias_ptr"),
            (19, "mean_ptr"),
            (20, "rstd_ptr"),
        ):
            signature[name] = "*fp32"
            attrs[(idx,)] = [["tt.divisibility", 16]]
        affine_stride = 1 if runtime_specialized else 2
        constants.update(
            {
                "affine_weight_stride": affine_stride,
                "affine_bias_stride": affine_stride,
                "frames": 3,
                "groups": 32,
                "channels_per_group": channels // 32,
            }
        )
    else:
        constants.update(
            {
                "affine_weight_ptr": None,
                "affine_bias_ptr": None,
                "mean_ptr": None,
                "rstd_ptr": None,
                "affine_weight_stride": 1,
                "affine_bias_stride": 1,
                "frames": 1,
                "groups": 1,
                "channels_per_group": 1,
            }
        )
    if runtime_specialized:
        return ASTSource(
            kernels.prepare_channelwise_kernel, signature, constexprs=constants, attrs=attrs
        )
    return ASTSource(kernels.prepare_channelwise_kernel, signature, constexprs=constants)


def _compile_conv3d(
    target,
    *,
    channels,
    outputs,
    rows,
    has_bias,
    has_residual,
    convolution_plan=None,
):
    plan = _select_plan(
        AcceleratorTarget.from_compiler_target(target),
        contracts.Conv3dPlanInputs(
            channels=channels,
            outputs=outputs,
            input_rows=rows,
            output_rows=rows,
            output_height=17,
            weight_aligned=True,
            group_norm=False,
        ),
        convolution_plan=convolution_plan,
    )
    schedule = plan.convolution
    # Cover ordinary valid convolution as well as causal spatial reflection
    # on every accepted compiler target without multiplying the tile matrix.
    causal = rows == 16384
    source = _conv3d_source(
        channels=channels,
        spatial=(3, 17, 19),
        causal=causal,
        schedule=schedule,
        has_bias=has_bias,
        has_residual=has_residual,
        residual_contiguous=has_residual and causal,
        accumulator_seed=plan.accumulator_seed,
    )
    compiled = triton.compile(
        source,
        target=target,
        options={
            "num_warps": schedule.num_warps,
            "num_stages": schedule.num_stages,
            **lds_only_fence_options(plan.lds_only_fences),
        },
    )
    return plan, compiled


@pytest.mark.parametrize("channels", [64, 128, 256, 512, 1024, 4096])
@pytest.mark.parametrize("rows", [64, 16384])
@pytest.mark.parametrize(
    "target",
    [
        GPUTarget("cuda", 120, 32),
        GPUTarget("cuda", 89, 32),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            marks=pytest.mark.skipif(sys.platform != "linux", reason="ROCm requires Linux"),
        ),
    ],
)
def test_convolution_compiles_to_integer_matrix_instructions(channels, rows, target):
    _, compiled = _compile_conv3d(
        target,
        channels=channels,
        outputs=128,
        rows=rows,
        has_bias=True,
        has_residual=True,
    )
    if target.backend == "hip":
        assert "v_wmma_i32" in compiled.asm["amdgcn"]
        if rocm_fences_only_lds():
            assert "global_inv" not in compiled.asm["amdgcn"]
    else:
        assert "mma.sync" in compiled.asm["ptx"]


def test_sm120_contiguous_residual_avoids_uncoalesced_spills():
    target = GPUTarget("cuda", 120, 32)
    rows = 5 * 68 * 120
    plan = _select_plan(
        AcceleratorTarget.from_compiler_target(target),
        contracts.Conv3dPlanInputs(
            channels=512,
            outputs=512,
            input_rows=rows,
            output_rows=rows,
            output_height=68,
            weight_aligned=True,
            group_norm=False,
        ),
    )
    schedule = plan.convolution
    assert schedule.block_m == 128
    assert not plan.use_weight_descriptor
    source = _conv3d_source(
        channels=512,
        spatial=(5, 68, 120),
        causal=True,
        schedule=schedule,
        has_bias=True,
        has_residual=True,
        residual_contiguous=True,
        accumulator_seed=plan.accumulator_seed,
    )
    _, spill_stores = compile_with_spill_stores(
        source,
        target,
        {"num_warps": schedule.num_warps, "num_stages": schedule.num_stages},
    )
    assert spill_stores <= 4096


def test_sm120_production_preparation_rules_compile_without_spills() -> None:
    """Verify every reachable SM120 preparation config compiles with zero register spills."""
    target = GPUTarget("cuda", 120, 32)
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]
    seen = {
        (
            channels,
            fused,
            nv_tuning.match_preparation_config(
                sm120, channels=channels, rows=rows, group_norm=fused
            ),
        )
        for channels in nv_tuning.CONV3D_CHANNELS_VALUES
        for rows in (512, 5000, 100_000)
        for fused in (False, True)
    }
    for channels, fused, cfg in sorted(seen, key=lambda item: (item[0], item[1], item[2].block_m)):
        source = _prepare_source(
            channels=channels,
            group_size=64 if channels <= 128 else 256,
            block_m=cfg.block_m,
            fused=fused,
            accelerator_backend="cuda",
            runtime_specialized=True,
        )
        _, spill_stores = compile_with_spill_stores(source, target, {"num_warps": cfg.num_warps})
        assert spill_stores == 0, (channels, fused, cfg)


def test_sm120_production_convolution_rules_compile_invariants() -> None:
    """Verify every SM120 production convolution rule emits INT8 MMA with bounded spills."""
    target = GPUTarget("cuda", 120, 32)
    unique_cfgs = dict.fromkeys(
        rule.cfg for rule in nv_tuning.ARCH_TUNINGS["sm120"].convolution.rules
    )
    for cfg in unique_cfgs:
        source = _conv3d_source(
            channels=512,
            spatial=(3, 17, 19),
            causal=True,
            schedule=cfg,
            has_bias=True,
            has_residual=True,
            residual_contiguous=True,
            runtime_specialized=True,
        )
        compiled, spill_stores = compile_with_spill_stores(
            source,
            target,
            {"num_warps": cfg.num_warps, "num_stages": cfg.num_stages},
        )
        assert "mma.sync" in compiled.asm["ptx"]
        if cfg.block_m < 128 or cfg.block_n < 128:
            assert spill_stores == 0, cfg
        else:
            # 128x128 4-warp tiles trade <=4096B spills for 2-CTA/SM occupancy.
            assert spill_stores <= 4096, cfg


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm requires Linux")
def test_amd_seeded_convolution_compile_invariants():
    target = GPUTarget("hip", "gfx1201", 32)
    wide_plan, wide_compiled = _compile_conv3d(
        target,
        channels=256,
        outputs=256,
        rows=16384,
        has_bias=False,
        has_residual=False,
        convolution_plan=contracts.ConvolutionPlan(128, 256, 64, 8, 2),
    )
    assert wide_plan.accumulator_seed == 0x155555
    assert "v_wmma_i32" in wide_compiled.asm["amdgcn"]
    assert "0x155555" in wide_compiled.asm["amdgcn"]
    scratch_match = re.search(
        r"amdhsa_private_segment_fixed_size\s+(\d+)\b", wide_compiled.asm["amdgcn"]
    )
    assert scratch_match is not None
    assert int(scratch_match.group(1)) <= 768
    if rocm_fences_only_lds():
        assert "global_inv" not in wide_compiled.asm["amdgcn"]

    medium_plan, medium_compiled = _compile_conv3d(
        target,
        channels=256,
        outputs=128,
        rows=16384,
        has_bias=False,
        has_residual=False,
        convolution_plan=contracts.ConvolutionPlan(128, 128, 64, 8, 2),
    )
    assert medium_plan.accumulator_seed == 0x155555
    assert "v_wmma_i32" in medium_compiled.asm["amdgcn"]
    assert "0x155555" in medium_compiled.asm["amdgcn"]
    assert re.search(r"amdhsa_private_segment_fixed_size\s+0\b", medium_compiled.asm["amdgcn"])
    if rocm_fences_only_lds():
        assert "global_inv" not in medium_compiled.asm["amdgcn"]

    _, default_compiled = _compile_conv3d(
        target,
        channels=256,
        outputs=256,
        rows=16384,
        has_bias=False,
        has_residual=False,
    )
    assert "v_wmma_i32" in default_compiled.asm["amdgcn"]
    default_scratch = re.search(
        r"amdhsa_private_segment_fixed_size\s+(\d+)\b", default_compiled.asm["amdgcn"]
    )
    assert default_scratch is not None
    assert int(default_scratch.group(1)) <= 768
    if rocm_fences_only_lds():
        assert "global_inv" not in default_compiled.asm["amdgcn"]

    _, wide_epilogue_compiled = _compile_conv3d(
        target,
        channels=256,
        outputs=256,
        rows=16384,
        has_bias=True,
        has_residual=True,
        convolution_plan=contracts.ConvolutionPlan(128, 256, 64, 8, 2),
    )
    assert "v_wmma_i32" in wide_epilogue_compiled.asm["amdgcn"]
    assert "0x155555" in wide_epilogue_compiled.asm["amdgcn"]
    epilogue_scratch = re.search(
        r"amdhsa_private_segment_fixed_size\s+(\d+)\b", wide_epilogue_compiled.asm["amdgcn"]
    )
    assert epilogue_scratch is not None
    assert int(epilogue_scratch.group(1)) <= 768
    if rocm_fences_only_lds():
        assert "global_inv" not in wide_epilogue_compiled.asm["amdgcn"]


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm requires Linux")
@pytest.mark.parametrize("channels", [64, 256, 4096])
@pytest.mark.parametrize("dtype", ["fp16", "fp32"])
@pytest.mark.parametrize("fused", [False, True])
def test_amd_preparation_compiles_without_intermediate_rounding(channels, dtype, fused):
    schedule = amd_backend.BACKEND.select_preparation_plan(
        AcceleratorTarget("hip", "gfx1201"), channels=channels
    )
    source = _prepare_source(
        channels=channels,
        group_size=64,
        block_m=schedule.block_m,
        fused=fused,
        accelerator_backend="hip",
        dtype=dtype,
    )
    compiled = triton.compile(
        source, target=GPUTarget("hip", "gfx1201", 32), options={"num_warps": schedule.num_warps}
    )
    assert compiled.asm["hsaco"]
    assert "arith.truncf" not in compiled.asm["ttir"]
    assert ".vgpr_spill_count: 0" in compiled.asm["amdgcn"]


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm requires Linux")
def test_amd_production_preparation_rules_compile_without_spills() -> None:
    """Verify every RDNA4 production preparation config compiles with zero VGPR/SGPR spills."""
    target = GPUTarget("hip", "gfx1201", 32)
    seen = {
        (
            channels,
            fused,
            amd_tuning.match_preparation_config(arch_tbl, channels=channels),
        )
        for arch_name in ("gfx1200", "gfx1201")
        for arch_tbl in (amd_tuning.ARCH_TUNINGS[arch_name],)
        for channels in (64, 128, 256, 512, 1024, 2048, 4096)
        for fused in (False, True)
    }
    for channels, fused, cfg in sorted(seen, key=lambda item: (item[0], item[1], item[2].block_m)):
        source = _prepare_source(
            channels=channels,
            group_size=64 if channels <= 128 else 256,
            block_m=cfg.block_m,
            fused=fused,
            accelerator_backend="hip",
            runtime_specialized=True,
        )
        compiled = triton.compile(source, target=target, options={"num_warps": cfg.num_warps})
        assert ".vgpr_spill_count: 0" in compiled.asm["amdgcn"], (channels, fused, cfg)
        assert ".sgpr_spill_count: 0" in compiled.asm["amdgcn"], (channels, fused, cfg)


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm requires Linux")
def test_amd_production_convolution_rules_compile_without_spills() -> None:
    """Verify every RDNA4 production convolution rule compiles zero-spill on non-pow2 video dims."""
    target = GPUTarget("hip", "gfx1201", 32)
    unique_cfgs = {
        (arch_tbl.convolution.use_int8_accumulator_seed, rule.cfg)
        for arch_name in ("gfx1200", "gfx1201")
        for arch_tbl in (amd_tuning.ARCH_TUNINGS[arch_name],)
        for rule in arch_tbl.convolution.rules
    }
    for use_seed, cfg in sorted(
        unique_cfgs,
        key=lambda item: (
            item[0],
            item[1].block_m,
            item[1].block_n,
            item[1].block_k,
            item[1].num_warps,
            item[1].num_stages,
        ),
    ):
        seed = 0x155555 if use_seed else 0
        for spatial in ((5, 68, 120), (7, 29, 44)):
            source = _conv3d_source(
                channels=256,
                spatial=spatial,
                causal=True,
                schedule=cfg,
                has_bias=True,
                has_residual=True,
                residual_contiguous=True,
                accumulator_seed=seed,
                runtime_specialized=True,
            )
            compiled = triton.compile(
                source,
                target=target,
                options={
                    "num_warps": cfg.num_warps,
                    "num_stages": cfg.num_stages,
                    **lds_only_fence_options(True),
                },
            )
            asm = compiled.asm["amdgcn"]
            assert "v_wmma_i32" in asm, (spatial, use_seed, cfg)
            assert ".vgpr_spill_count: 0" in asm, (spatial, use_seed, cfg)
            assert ".sgpr_spill_count: 0" in asm, (spatial, use_seed, cfg)
            assert re.search(r"amdhsa_private_segment_fixed_size\s+0\b", asm), (
                spatial,
                use_seed,
                cfg,
            )
            if rocm_fences_only_lds():
                assert "global_inv" not in asm, (spatial, use_seed, cfg)
