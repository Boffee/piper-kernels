"""Offline matrix-instruction and preparation coverage for ConvRot INT8 Conv3D."""

import pytest
import triton
from _compile_matrix import dedupe_by_key, select_covering_cases
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    assert_amdgcn_clean,
    assert_lds_only_fences,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, TileConfig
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
        "loop_num_stages": schedule.num_stages,
        "accumulator_seed": accumulator_seed,
    }
    if runtime_specialized:
        constexprs["residual_stride_width"] = 1
        out_rows = frames * height * width if causal else (height - 2) * (width - 2)
        div16_indices = (0, 1, 2, 3, 4, 5, 6, 7) if out_rows % 16 == 0 else (0, 1, 2, 3, 4, 5, 7)
        return ASTSource(
            kernels.conv3d_int8_kernel,
            signature,
            constexprs=constexprs,
            attrs={(i,): [["tt.divisibility", 16]] for i in div16_indices},
        )
    return ASTSource(kernels.conv3d_int8_kernel, signature, constexprs=constexprs)


def _prepare_source(
    *,
    channels: int,
    group_size: int,
    block_m: int,
    fused: bool,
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
        "block_m": block_m,
        "block_c": contracts.prepare_block_c(group_size),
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
            (16, "affine_weight_ptr"),
            (17, "affine_bias_ptr"),
            (18, "mean_ptr"),
            (19, "rstd_ptr"),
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
            kernels.conv3d_int8_prepare_channelwise_kernel,
            signature,
            constexprs=constants,
            attrs=attrs,
        )
    return ASTSource(
        kernels.conv3d_int8_prepare_channelwise_kernel, signature, constexprs=constants
    )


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
            output_rows=rows,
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
            **lds_only_fence_options(target.backend == "hip"),
        },
    )
    return plan, compiled


_CONV3D_CHANNELS = (64, 128, 256, 512, 1024, 4096)
_CONV3D_TARGETS = (
    cuda_target(120),
    cuda_target(89),
    hip_target(),
)


def _conv3d_matrix_key(item: tuple[int, int, GPUTarget]) -> tuple[object, ...]:
    channels, rows, target = item
    plan = _select_plan(
        AcceleratorTarget.from_compiler_target(target),
        contracts.Conv3dPlanInputs(channels, 128, rows),
    )
    return (
        target.backend,
        str(target.arch),
        rows,
        plan.convolution,
        plan.accumulator_seed != 0,
        channels < plan.convolution.block_k,
    )


# Covering matrix across all distinct (target, rows, schedule, seeded, ch < block_k)
# combinations in the 36-case grid, rotating across all 6 channel widths via prefer_new.
_CONV3D_MATRIX_RAW = select_covering_cases(
    [
        (ch, rows, target)
        for target in _CONV3D_TARGETS
        for rows in (64, 16384)
        for ch in _CONV3D_CHANNELS
    ],
    _conv3d_matrix_key,
    prefer_new=lambda item: item[0],
)
_CONV3D_MATRIX_CASES = [
    pytest.param(
        ch,
        rows,
        target,
        marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
        id=(
            f"{target.arch if target.backend == 'hip' else f'sm{target.arch}'}"
            f"-c{ch}-{'causal' if rows == 16384 else 'valid'}"
        ),
    )
    for ch, rows, target in _CONV3D_MATRIX_RAW
]


def test_convolution_compile_matrix_covers_all_channels() -> None:
    """Guard that the covering schedule matrix exercises every channel width."""
    assert {ch for ch, _, _ in _CONV3D_MATRIX_RAW} == set(_CONV3D_CHANNELS)


@pytest.mark.parametrize(("channels", "rows", "target"), _CONV3D_MATRIX_CASES)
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
        assert_lds_only_fences(compiled.asm["amdgcn"])
    else:
        assert "mma.sync" in compiled.asm["ptx"]


def test_sm120_contiguous_residual_avoids_uncoalesced_spills():
    target = cuda_target(120)
    rows = 5 * 68 * 120
    plan = _select_plan(
        AcceleratorTarget.from_compiler_target(target),
        contracts.Conv3dPlanInputs(
            channels=512,
            outputs=512,
            output_rows=rows,
        ),
    )
    schedule = plan.convolution
    assert schedule.block_m == 128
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
    # Unspecialized (no divisibility=16 attrs) stays tightly bounded (<=512B);
    # normal 16B-aligned contiguous tensors compile with 0B spills.
    compile_and_assert_zero_spills(
        source,
        target,
        {"num_warps": schedule.num_warps, "num_stages": schedule.num_stages},
        max_cuda_spill_bytes=512,
    )
    aligned_source = _conv3d_source(
        channels=512,
        spatial=(5, 68, 120),
        causal=True,
        schedule=schedule,
        has_bias=True,
        has_residual=True,
        residual_contiguous=True,
        accumulator_seed=plan.accumulator_seed,
        runtime_specialized=True,
    )
    compile_and_assert_zero_spills(
        aligned_source,
        target,
        {"num_warps": schedule.num_warps, "num_stages": schedule.num_stages},
    )


def _prep_rule_params(items):
    return [
        pytest.param(
            ch,
            gs,
            fused,
            cfg,
            id=f"c{ch}-g{gs}-{'fused' if fused else 'plain'}-m{cfg.block_size}-w{cfg.num_warps}",
        )
        for ch, gs, fused, cfg in dedupe_by_key(items, lambda item: item)
    ]


_NVIDIA_PRODUCTION_PREP_CASES = [
    pytest.param(
        arch,
        ch,
        gs,
        fused,
        cfg,
        id=(
            f"sm{arch}-c{ch}-g{gs}-{'fused' if fused else 'plain'}"
            f"-m{cfg.block_size}-w{cfg.num_warps}"
        ),
    )
    for arch, arch_key in ((86, "sm86"), (89, "sm89"), (120, "sm120"))
    for ch, gs in ((64, 16), (64, 64), (256, 256), (4096, 256))
    for fused in (False, True)
    for cfg in (nv_tuning.ARCH_TUNINGS[arch_key].preparation,)
    if arch == 120 or (ch in (256, 4096) and fused)
]


@pytest.mark.parametrize(
    ("arch", "channels", "group_size", "fused", "cfg"), _NVIDIA_PRODUCTION_PREP_CASES
)
def test_nvidia_production_preparation_compiles_without_spills(
    arch: int,
    channels: int,
    group_size: int,
    fused: bool,
    cfg: BlockConfig,
) -> None:
    """Verify NVIDIA 2D-tiled preparation compiles with zero register spills across SM8x/SM12x."""
    target = cuda_target(arch)
    source = _prepare_source(
        channels=channels,
        group_size=group_size,
        block_m=cfg.block_size,
        fused=fused,
        runtime_specialized=True,
    )
    compile_and_assert_zero_spills(
        source, target, {"num_warps": cfg.num_warps}, context=(arch, channels, group_size, fused)
    )


_NVIDIA_PRODUCTION_CONV_CASES = [
    pytest.param(
        arch,
        cfg,
        id=(
            f"sm{arch}-{cfg.block_m}x{cfg.block_n}x{cfg.block_k}-w{cfg.num_warps}-s{cfg.num_stages}"
        ),
    )
    for arch, cfg in dedupe_by_key(
        (
            (arch, entry.config)
            for arch, arch_key in ((80, "sm80"), (86, "sm86"), (89, "sm89"), (120, "sm120"))
            for entry in nv_tuning.ARCH_TUNINGS[arch_key].convolution.tiles
        ),
        lambda item: item,
    )
]


@pytest.mark.parametrize(("arch", "cfg"), _NVIDIA_PRODUCTION_CONV_CASES)
def test_nvidia_production_convolution_rules_compile_invariants(
    arch: int,
    cfg: TileConfig,
) -> None:
    """Verify every NVIDIA SM8x/SM12x production convolution tile emits INT8 MMA with 0B spills."""
    target = cuda_target(arch)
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
    compiled = compile_and_assert_zero_spills(
        source,
        target,
        {"num_warps": cfg.num_warps, "num_stages": cfg.num_stages},
        context=(arch, cfg),
    )
    assert "mma.sync" in compiled.asm["ptx"]


_AMD_WIDE_SEEDED_PLAN = contracts.ConvolutionPlan(128, 256, 64, 8, 2)
_AMD_DEFAULT_MATCHES_WIDE = (
    _select_plan(
        AcceleratorTarget("hip", "gfx1201"),
        contracts.Conv3dPlanInputs(256, 256, 16384),
    ).convolution
    == _AMD_WIDE_SEEDED_PLAN
)

_AMD_SEEDED_CONV_CASES = [
    pytest.param(256, False, False, _AMD_WIDE_SEEDED_PLAN, 768, True, id="wide"),
    pytest.param(
        128, False, False, contracts.ConvolutionPlan(128, 128, 64, 8, 2), 0, True, id="medium"
    ),
    pytest.param(256, True, True, _AMD_WIDE_SEEDED_PLAN, 768, True, id="wide-epilogue"),
    *(
        []
        if _AMD_DEFAULT_MATCHES_WIDE
        else [pytest.param(256, False, False, None, 768, False, id="default")]
    ),
]


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("outputs", "has_bias", "has_residual", "convolution_plan", "max_scratch", "require_seed"),
    _AMD_SEEDED_CONV_CASES,
)
def test_amd_seeded_convolution_compile_invariants(
    outputs: int,
    has_bias: bool,
    has_residual: bool,
    convolution_plan: contracts.ConvolutionPlan | None,
    max_scratch: int,
    require_seed: bool,
) -> None:
    target = hip_target()
    plan, compiled = _compile_conv3d(
        target,
        channels=256,
        outputs=outputs,
        rows=16384,
        has_bias=has_bias,
        has_residual=has_residual,
        convolution_plan=convolution_plan,
    )
    if (
        _AMD_DEFAULT_MATCHES_WIDE
        and convolution_plan == _AMD_WIDE_SEEDED_PLAN
        and not has_bias
        and not has_residual
    ):
        default_plan = _select_plan(
            AcceleratorTarget.from_compiler_target(target),
            contracts.Conv3dPlanInputs(256, outputs, 16384),
        )
        assert default_plan == plan
    asm = assert_amdgcn_clean(
        compiled,
        max_vgpr_spills=None,
        max_private_scratch_bytes=max_scratch,
        check_lds_only_fences=True,
    )
    if require_seed:
        assert plan.accumulator_seed == 0x155555
        assert "0x155555" in asm
    assert "v_wmma_i32" in asm


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("channels", "dtype", "fused"),
    [
        (64, "fp16", False),
        (64, "fp32", True),
        (256, "fp32", False),
        (256, "fp16", True),
        (4096, "fp32", False),
        (4096, "fp16", True),
    ],
)
def test_amd_preparation_compiles_without_intermediate_rounding(channels, dtype, fused):
    schedule = amd_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("hip", "gfx1201"),
        contracts.Conv3dPlanInputs(channels, 128, 1024),
    ).preparation
    source = _prepare_source(
        channels=channels,
        group_size=64,
        block_m=schedule.block_m,
        fused=fused,
        dtype=dtype,
    )
    compiled = compile_and_assert_zero_spills(
        source,
        hip_target(),
        {"num_warps": schedule.num_warps},
        max_private_scratch_bytes=None,
    )
    assert "arith.truncf" not in compiled.asm["ttir"]


_AMD_PRODUCTION_PREP_CASES = _prep_rule_params(
    (ch, gs, fused, amd_tuning.ARCH_TUNINGS[arch].preparation)
    for ch, gs in ((64, 16), (64, 64), (256, 256), (4096, 256))
    for fused in (False, True)
    for arch in ("gfx1200", "gfx1201")
)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(("channels", "group_size", "fused", "cfg"), _AMD_PRODUCTION_PREP_CASES)
def test_amd_production_preparation_rules_compile_without_spills(
    channels: int,
    group_size: int,
    fused: bool,
    cfg: BlockConfig,
) -> None:
    """Verify RDNA4 2D-tiled preparation compiles with zero VGPR/SGPR spills across all widths."""
    target = hip_target()
    source = _prepare_source(
        channels=channels,
        group_size=group_size,
        block_m=cfg.block_size,
        fused=fused,
        runtime_specialized=True,
    )
    compile_and_assert_zero_spills(
        source,
        target,
        {"num_warps": cfg.num_warps},
        max_sgpr_spills=0,
        max_private_scratch_bytes=None,
        context=(channels, group_size, fused, cfg),
    )


_AMD_PRODUCTION_CONV_CASES = [
    pytest.param(
        use_seed,
        cfg,
        spatial,
        id=(
            f"{'seeded' if use_seed else 'unseeded'}-"
            f"{cfg.block_m}x{cfg.block_n}x{cfg.block_k}-w{cfg.num_warps}-s{cfg.num_stages}-"
            f"{spatial[0]}x{spatial[1]}x{spatial[2]}"
        ),
    )
    for use_seed, cfg in dedupe_by_key(
        (
            (arch == "gfx1201", entry.config)
            for arch in ("gfx1200", "gfx1201")
            for entry in amd_tuning.ARCH_TUNINGS[arch].convolution.tiles
        ),
        lambda item: item,
    )
    for spatial in ((5, 68, 120), (7, 29, 44))
]


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(("use_seed", "cfg", "spatial"), _AMD_PRODUCTION_CONV_CASES)
def test_amd_production_convolution_rules_compile_without_spills(
    use_seed: bool,
    cfg: TileConfig,
    spatial: tuple[int, int, int],
) -> None:
    """Verify every RDNA4 production convolution palette tile compiles zero-spill on video dims."""
    target = hip_target()
    seed = 0x155555 if use_seed else 0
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
    compiled = compile_and_assert_zero_spills(
        source,
        target,
        {
            "num_warps": cfg.num_warps,
            "num_stages": cfg.num_stages,
            **lds_only_fence_options(True),
        },
        max_sgpr_spills=0,
        check_lds_only_fences=True,
        context=(spatial, use_seed, cfg),
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"], (spatial, use_seed, cfg)
