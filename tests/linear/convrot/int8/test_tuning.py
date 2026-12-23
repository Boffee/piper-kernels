"""Host-side execution-plan tuning tests for INT8 ConvRot."""

from dataclasses import asdict, fields, replace

import pytest
import torch
from _accelerators import forbid_triton_driver

from piper_kernels import _residual
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nvidia_tuning
from piper_kernels.ops._linear.convrot.int8.contracts import LinearExecutionPlan, ResidualOperands

_SM120 = AcceleratorTarget("cuda", "sm120")
_NON_TMA_CUDA_ARCHITECTURES = ["sm80", "sm86", "sm89"]
_PREPARATION_FIELDS = (
    "fuse_rotation_quantization",
    "fused_num_warps",
    "rotation_num_warps",
    "quantization_num_warps",
)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _plan_gemm_config(plan: LinearExecutionPlan) -> nvidia_tuning.NvidiaGemmConfig:
    return nvidia_tuning.NvidiaGemmConfig(
        kernel=plan.gemm_kernel,
        block_m=plan.gemm_block_m,
        block_n=plan.gemm_block_n,
        block_k=plan.gemm_block_k,
        num_warps=plan.gemm_num_warps,
        num_stages=plan.gemm_num_stages,
        group_m=plan.gemm_group_m,
        specialize_m=plan.triton_specialize_m,
        explicit_bias_fma=plan.triton_explicit_bias_fma,
    )


def _triton_plan(in_features: int) -> LinearExecutionPlan:
    return replace(
        nvidia_backend.BACKEND.select_execution_plan(_SM120, in_features=in_features),
        gemm_kernel="triton",
        gemm_block_m=128,
        gemm_block_n=256,
        gemm_block_k=128,
        gemm_num_warps=8,
        gemm_num_stages=3,
        gemm_group_m=16,
        triton_specialize_m=True,
        triton_explicit_bias_fma=False,
        allow_dp4a_gemv=False,
    )


def _assert_valid_nvidia_schedule(plan: LinearExecutionPlan) -> None:
    nvidia_tuning.validate_gemm_config(_plan_gemm_config(plan))
    assert _is_power_of_two(plan.gemm_block_m)
    assert _is_power_of_two(plan.gemm_block_n)
    assert _is_power_of_two(plan.gemm_block_k)
    assert plan.gemm_num_warps in (2, 4, 8)
    assert 1 <= plan.gemm_num_stages <= 4
    assert plan.fused_num_warps in (1, 2, 4, 8, 16)
    assert plan.rotation_num_warps in (1, 2, 4, 8)
    assert plan.quantization_num_warps in (1, 2, 4, 8)


def test_shared_plan_does_not_impose_nvidia_warp_limits():
    shared = LinearExecutionPlan(
        fuse_rotation_quantization=True,
        fused_num_warps=32,
        rotation_num_warps=4,
        quantization_num_warps=4,
        gemm_block_m=64,
        gemm_block_n=64,
        gemm_block_k=64,
    )
    assert shared.fused_num_warps == 32


@pytest.mark.parametrize("value", [0, -1, True, 1.5, 4.0])
def test_shared_plan_rejects_invalid_launch_dimensions(value):
    with pytest.raises(ValueError, match="positive integer"):
        LinearExecutionPlan(
            fuse_rotation_quantization=True,
            fused_num_warps=value,
            rotation_num_warps=4,
            quantization_num_warps=4,
            gemm_block_m=64,
            gemm_block_n=64,
            gemm_block_k=64,
        )


@pytest.mark.parametrize(
    "target",
    [
        AcceleratorTarget("cpu"),
        AcceleratorTarget("meta"),
        AcceleratorTarget("hip", "gfx1201"),
        AcceleratorTarget("hip", "gfx942"),
        AcceleratorTarget("cuda", "sm70"),
        AcceleratorTarget("cuda", "sm75"),
        AcceleratorTarget("cuda", "sm87"),
        AcceleratorTarget("cuda", "sm90"),
        AcceleratorTarget("cuda", "sm100"),
        AcceleratorTarget("cuda"),
    ],
)
def test_execution_planning_rejects_unsupported_targets(target):
    with pytest.raises(ValueError, match="no optimized tuning"):
        nvidia_backend.BACKEND.select_execution_plan(target, in_features=512)


@pytest.mark.parametrize(
    "in_features",
    [
        16,
        128,
        512,
        4_096,
        4_097,
        5_376,
        6_144,
        7_168,
        8_192,
        14_336,
        16_640,
        28_672,
        32_768,
        32_769,
    ],
)
def test_fused_preparation_chunking_and_fusion_extent_contracts(in_features: int) -> None:
    plan = nvidia_backend.BACKEND.select_execution_plan(_SM120, in_features=in_features)
    _assert_valid_nvidia_schedule(plan)

    if in_features > 32_768:
        assert not plan.fuse_rotation_quantization
        return

    assert plan.fuse_rotation_quantization is True
    chunk_size = plan.fused_num_warps * 256
    chunk_count = (in_features + chunk_size - 1) // chunk_size
    assert 1 <= chunk_count <= 8
    assert _is_power_of_two(chunk_size)
    assert 256 <= chunk_size <= 4_096
    if in_features <= 4_096:
        assert chunk_count == 1
        assert chunk_size == max(256, 1 << (in_features - 1).bit_length())
    elif in_features <= 6_144:
        assert (chunk_count, chunk_size) == (3, 2_048)
    else:
        assert chunk_size == 4_096
    assert chunk_count * chunk_size >= in_features
    assert (chunk_count - 1) * chunk_size < in_features


def test_shape_free_defaults_select_expected_kernel_families() -> None:
    sm120 = nvidia_backend.BACKEND.select_execution_plan(_SM120, in_features=512)
    sm89 = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", "sm89"), in_features=512
    )
    small = nvidia_backend.BACKEND.select_execution_plan(
        _SM120, in_features=512, rows=16, out_features=1024
    )
    _assert_valid_nvidia_schedule(sm120)
    _assert_valid_nvidia_schedule(sm89)
    _assert_valid_nvidia_schedule(small)

    assert sm120.gemm_kernel == "gluon_tma"
    assert sm120.gemm_specialize_m is False
    assert sm120.gemm_explicit_bias_fma is True
    assert sm89.gemm_kernel == "gluon_async_copy"
    assert small.gemm_kernel == "triton"


def test_sm120_shape_aware_regimes_preserve_preparation() -> None:
    for k in (512, 5_376, 14_336):
        default = nvidia_backend.BACKEND.select_execution_plan(_SM120, in_features=k)
        small = nvidia_backend.BACKEND.select_execution_plan(
            _SM120, in_features=k, rows=16, out_features=1024
        )
        narrow = nvidia_backend.BACKEND.select_execution_plan(
            _SM120, in_features=k, rows=100_000, out_features=64
        )
        large = nvidia_backend.BACKEND.select_execution_plan(
            _SM120, in_features=k, rows=8_192, out_features=4_096
        )

        for plan in (small, narrow, large):
            _assert_valid_nvidia_schedule(plan)
            for field_name in _PREPARATION_FIELDS:
                assert getattr(plan, field_name) == getattr(default, field_name)

        assert small.gemm_kernel == "triton"
        assert narrow.gemm_kernel == "triton"
        assert large.gemm_kernel == "gluon_tma"
        assert small.gemm_block_m < large.gemm_block_m
        assert narrow.gemm_block_n < large.gemm_block_n


@pytest.mark.parametrize("out_features", [16, 64, 65, 257, 1024, 3072, 5376, 14336])
def test_shape_aware_schedule_uses_compact_palette_and_scales_with_sms(out_features: int) -> None:
    sm120_tiles = nvidia_tuning.ARCH_TUNINGS["sm120"].gemm.tiles
    tile_shapes = {(t.kernel, t.block_m, t.block_n) for t in sm120_tiles}
    plans = [
        nvidia_backend.BACKEND.select_execution_plan(
            _SM120,
            in_features=2048,
            out_features=out_features,
            rows=rows,
        )
        for rows in (1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 100000)
    ]
    assert all((p.gemm_kernel, p.gemm_block_m, p.gemm_block_n) in tile_shapes for p in plans)
    assert len({(p.gemm_kernel, p.gemm_block_m, p.gemm_block_n) for p in plans}) <= len(sm120_tiles)
    assert plans[0].gemm_block_m <= plans[-1].gemm_block_m


def test_wave_cost_selector_adapts_to_gpu_sm_count() -> None:
    p_small = nvidia_backend.BACKEND.select_execution_plan(
        _SM120, in_features=4096, rows=256, out_features=4096, num_sms=30
    )
    p_large = nvidia_backend.BACKEND.select_execution_plan(
        _SM120, in_features=4096, rows=256, out_features=4096, num_sms=170
    )
    assert p_small.gemm_block_m * p_small.gemm_block_n > p_large.gemm_block_m * p_large.gemm_block_n


@pytest.mark.parametrize("architecture", ["sm120", "sm86"])
@pytest.mark.parametrize(("rows", "out_features"), [(None, None), (128, 2048), (8192, 4096)])
def test_gemm_selection_is_independent_of_preparation_width(architecture, rows, out_features):
    target = AcceleratorTarget("cuda", architecture)
    plans = [
        nvidia_backend.BACKEND.select_execution_plan(
            target, in_features=k, rows=rows, out_features=out_features
        )
        for k in (512, 5376, 14336, 28672, 49408)
    ]
    gemm_choices = [
        (
            {name: value for name, value in asdict(plan).items() if name.startswith("gemm_")},
            plan.gemm_specialize_m,
            plan.gemm_explicit_bias_fma,
        )
        for plan in plans
    ]
    assert all(choices == gemm_choices[0] for choices in gemm_choices)
    assert len({plan.fused_num_warps for plan in plans}) > 1
    assert {plan.fuse_rotation_quantization for plan in plans} == {True, False}


@pytest.mark.parametrize("architecture", _NON_TMA_CUDA_ARCHITECTURES)
def test_non_tma_cuda_regimes_never_use_tma_and_preserve_preparation(architecture):
    target = AcceleratorTarget("cuda", architecture)
    sm120_prep = nvidia_backend.BACKEND.select_execution_plan(_SM120, in_features=5376)

    small = nvidia_backend.BACKEND.select_execution_plan(
        target, in_features=5376, rows=16, out_features=1024
    )
    narrow = nvidia_backend.BACKEND.select_execution_plan(
        target, in_features=5376, rows=100_000, out_features=128
    )
    medium_wide = nvidia_backend.BACKEND.select_execution_plan(
        target, in_features=5376, rows=4096, out_features=1024
    )
    large_wide = nvidia_backend.BACKEND.select_execution_plan(
        target, in_features=5376, rows=4096, out_features=16384
    )
    shape_free = nvidia_backend.BACKEND.select_execution_plan(target, in_features=5376)

    for plan in (small, narrow, medium_wide, large_wide, shape_free):
        assert isinstance(plan, LinearExecutionPlan)
        _assert_valid_nvidia_schedule(plan)
        assert plan.gemm_kernel != "gluon_tma"
        assert plan.gemm_specialize_m is False
        assert plan.gemm_explicit_bias_fma is True
        for field_name in _PREPARATION_FIELDS:
            assert getattr(plan, field_name) == getattr(sm120_prep, field_name)

    assert small.gemm_kernel == "triton"
    assert narrow.gemm_kernel == "triton"
    assert medium_wide.gemm_kernel == "gluon_async_copy"
    assert large_wide.gemm_kernel == "gluon_async_copy"
    assert shape_free.gemm_kernel == "gluon_async_copy"
    assert shape_free.gemm_group_m > 0
    assert small.gemm_block_m < medium_wide.gemm_block_m <= large_wide.gemm_block_m


def test_sm8x_architectures_share_the_same_baseline_palette() -> None:
    shapes = [(None, None), (16, 1024), (256, 2048), (4096, 128), (32768, 16384)]
    for rows, out_features in shapes:
        plans = [
            nvidia_backend.BACKEND.select_execution_plan(
                AcceleratorTarget("cuda", arch),
                in_features=5376,
                rows=rows,
                out_features=out_features,
            )
            for arch in ("sm80", "sm86", "sm89")
        ]
        assert all(plan == plans[0] for plan in plans)


@pytest.mark.parametrize(
    "out_features", [16, 64, 65, 96, 128, 129, 256, 1024, 1025, 3072, 5376, 16384, 65536]
)
def test_non_tma_cuda_layer_stays_within_palette_as_rows_grow(out_features: int) -> None:
    # Each distinct tile is one compiled GEMM because non-TMA CUDA launches do not specialize M.
    target = AcceleratorTarget("cuda", "sm89")
    sm89_tiles = nvidia_tuning.ARCH_TUNINGS["sm89"].gemm.tiles
    rows = [1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536]
    schedules = [
        nvidia_backend.BACKEND.select_execution_plan(
            target, in_features=2048, rows=row, out_features=out_features
        )
        for row in rows
    ]
    unique_tiles = {(p.gemm_kernel, p.gemm_block_m, p.gemm_block_n) for p in schedules}
    assert len(unique_tiles) <= len(sm89_tiles)
    assert schedules[0].gemm_block_m <= schedules[-1].gemm_block_m


@pytest.mark.parametrize("architecture", _NON_TMA_CUDA_ARCHITECTURES)
@pytest.mark.parametrize("in_features", [16, 512, 1_024, 2_048, 5_376, 14_336, 28_672, 49_408])
def test_non_tma_cuda_preparation_depends_only_on_in_features(architecture, in_features):
    target = AcceleratorTarget("cuda", architecture)
    sm120 = nvidia_backend.BACKEND.select_execution_plan(_SM120, in_features=in_features)
    plans = [
        nvidia_backend.BACKEND.select_execution_plan(
            target, in_features=in_features, rows=rows, out_features=n
        )
        for rows, n in ((None, None), (1, 64), (256, 1024), (8192, 4096))
    ]
    for plan in plans:
        _assert_valid_nvidia_schedule(plan)
        assert plan.fused_num_warps == plans[0].fused_num_warps
        assert plan.fuse_rotation_quantization is sm120.fuse_rotation_quantization
        assert plan.rotation_num_warps == sm120.rotation_num_warps
        assert plan.quantization_num_warps == sm120.quantization_num_warps
    assert plans[0].fused_num_warps == sm120.fused_num_warps
    if in_features <= 256:
        assert plans[0].fused_num_warps == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"gemm_block_k": 128},
        {"gemm_block_n": 64},
        {"gemm_num_warps": 4},
        {"gemm_num_stages": 2},
    ],
)
def test_non_tma_cuda_plan_rejects_unsupported_kernel_tiles(changes):
    # The shape-free non-TMA CUDA plan uses the Gluon async-copy kernel with fixed tile contracts.
    plan = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", "sm89"), in_features=512
    )

    with pytest.raises(ValueError, match="ConvRot async-copy"):
        nvidia_tuning.validate_gemm_config(_plan_gemm_config(replace(plan, **changes)))


@pytest.mark.parametrize("group_m", [-1, 1, 4, 32, True, False, 8.0, 16.0])
def test_non_tma_cuda_plan_rejects_invalid_group_m(group_m):
    plan = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", "sm89"), in_features=512
    )

    with pytest.raises(ValueError, match="group_m"):
        nvidia_tuning.validate_gemm_config(_plan_gemm_config(replace(plan, gemm_group_m=group_m)))


def test_execution_plan_serializes_flat_tuning_fields() -> None:
    plan = nvidia_backend.BACKEND.select_execution_plan(_SM120, in_features=512)
    triton = nvidia_backend.BACKEND.select_execution_plan(
        _SM120, in_features=512, rows=16, out_features=1024
    )

    for candidate in (plan, triton):
        serialized = asdict(candidate)
        assert "preparation" not in serialized
        assert all(not isinstance(value, dict) for value in serialized.values())
        for field_info in fields(LinearExecutionPlan):
            assert serialized[field_info.name] == getattr(candidate, field_info.name)
    assert asdict(plan)["gemm_kernel"] == "gluon_tma"
    assert asdict(triton)["gemm_kernel"] == "triton"


@pytest.mark.parametrize(
    "changes",
    [
        {"gemm_block_m": 8},
        {"gemm_block_m": 256},
        {"gemm_block_n": 512},
        {"gemm_block_n": 128.0},
        {"gemm_block_k": 16},
        {"gemm_num_warps": 16},
        {"gemm_num_warps": True},
        {"gemm_num_stages": 5},
    ],
)
def test_execution_plan_rejects_invalid_gemm_launch_choices(
    changes: dict[str, int],
) -> None:
    plan = LinearExecutionPlan(
        fuse_rotation_quantization=True,
        fused_num_warps=4,
        rotation_num_warps=4,
        quantization_num_warps=8,
        gemm_block_m=64,
        gemm_block_n=128,
        gemm_block_k=32,
    )

    with pytest.raises(ValueError, match="ConvRot"):
        nvidia_tuning.validate_gemm_config(_plan_gemm_config(replace(plan, **changes)))


def test_kernel_selection_is_independent_of_tile_replacement() -> None:
    triton = replace(
        _triton_plan(512),
        gemm_block_m=128,
        gemm_block_n=128,
        gemm_block_k=64,
        gemm_num_warps=4,
        gemm_num_stages=3,
    )
    assert triton.gemm_kernel == "triton"
    gluon = replace(triton, gemm_kernel="gluon_async_copy")
    nvidia_tuning.validate_gemm_config(_plan_gemm_config(gluon))
    nvidia_tuning.validate_gemm_config(_plan_gemm_config(replace(gluon, gemm_num_stages=4)))
    with pytest.raises(ValueError, match="async-copy GEMM requires"):
        nvidia_tuning.validate_gemm_config(_plan_gemm_config(replace(gluon, gemm_block_n=64)))

    tma = nvidia_backend.BACKEND.select_execution_plan(_SM120, in_features=512)
    nvidia_tuning.validate_gemm_config(_plan_gemm_config(replace(tma, gemm_group_m=8)))
    for invalid in (
        {"gemm_block_m": 256},
        {"gemm_block_n": 128},
        {"gemm_block_k": 128},
        {"gemm_num_warps": 4},
        {"gemm_num_stages": 4},
    ):
        with pytest.raises(ValueError, match="TMA GEMM requires"):
            nvidia_tuning.validate_gemm_config(_plan_gemm_config(replace(tma, **invalid)))


@pytest.mark.parametrize("kernel", ["gluon_async_copy", "gluon_tma"])
@pytest.mark.parametrize("specialize_m", [False, True])
@pytest.mark.parametrize("explicit_bias_fma", [False, True])
def test_gluon_reports_effective_behavior_and_preserves_triton_options(
    kernel, specialize_m, explicit_bias_fma
) -> None:
    tile = (
        {"gemm_block_n": 128, "gemm_block_k": 64, "gemm_num_warps": 4}
        if kernel == "gluon_async_copy"
        else {"gemm_block_k": 64}
    )
    triton = replace(
        _triton_plan(512),
        **tile,
        triton_specialize_m=specialize_m,
        triton_explicit_bias_fma=explicit_bias_fma,
    )
    gluon = replace(triton, gemm_kernel=kernel)

    assert gluon.gemm_specialize_m is False
    assert gluon.gemm_explicit_bias_fma is True
    assert asdict(gluon) == asdict(triton) | {"gemm_kernel": kernel}
    assert replace(gluon, gemm_kernel="triton") == triton
    fallback = nvidia_backend.BACKEND.grouped_triton_plan(gluon)
    assert fallback.gemm_kernel == "triton"
    assert fallback.gemm_specialize_m is False
    assert fallback.gemm_explicit_bias_fma is True


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "architecture", [*_NON_TMA_CUDA_ARCHITECTURES, "sm87", "sm90", "sm120", "sm121"]
)
@pytest.mark.parametrize("kernel", ["triton", "gluon_async_copy", "gluon_tma"])
def test_supports_nvidia_epilogues_cover_16bit_schedules(dtype, architecture, kernel) -> None:
    base = _triton_plan(512)
    if kernel == "gluon_async_copy":
        plan = replace(
            base,
            gemm_kernel=kernel,
            gemm_block_n=128,
            gemm_block_k=64,
            gemm_num_warps=4,
        )
    elif kernel == "gluon_tma":
        plan = nvidia_backend.BACKEND.select_execution_plan(_SM120, in_features=512)
    else:
        plan = base
    is_16bit = dtype in (torch.float16, torch.bfloat16)
    has_tma = architecture in ("sm120", "sm121")
    is_non_tma_cuda = architecture in ("sm80", "sm86", "sm89")
    target = AcceleratorTarget("cuda", architecture)
    expected_residual = is_16bit and (
        (has_tma and kernel in ("triton", "gluon_tma"))
        or (is_non_tma_cuda and kernel == "gluon_async_copy")
    )
    operands = ResidualOperands(
        input_qdata=torch.empty((128, 512), device="meta", dtype=torch.int8),
        input_scale=torch.empty((128,), device="meta", dtype=torch.float32),
        weight_qdata=torch.empty((256, 512), device="meta", dtype=torch.int8),
        weight_scale=torch.empty((256, 1), device="meta", dtype=torch.float32),
        bias=None,
        output=torch.empty((128, 256), device="meta", dtype=dtype),
        residual_add=_residual.ResidualAdd(
            torch.empty((128, 256), device="meta", dtype=dtype),
            torch.empty((1, 256), device="meta", dtype=dtype),
            torch.empty((128,), device="meta", dtype=torch.int64),
            False,
        ),
        row_offset=0,
    )
    if expected_residual:
        with (
            forbid_triton_driver("accepted residual"),
            pytest.raises(AssertionError, match="accepted residual"),
        ):
            nvidia_backend.BACKEND.try_launch_prepared_residual(
                operands, execution_plan=plan, target=target
            )
    else:
        with forbid_triton_driver("rejected residual launched"):
            assert (
                nvidia_backend.BACKEND.try_launch_prepared_residual(
                    operands, execution_plan=plan, target=target
                )
                is False
            )
    assert nvidia_backend.BACKEND.supports_swiglu_epilogue(target, plan, dtype) is (
        is_16bit
        and (
            (has_tma and kernel in ("triton", "gluon_tma", "gluon_async_copy"))
            or (is_non_tma_cuda and kernel in ("triton", "gluon_async_copy"))
        )
    )


@pytest.mark.parametrize(
    "changes",
    [{"gemm_kernel": "unknown"}, {"triton_specialize_m": 1}, {"triton_explicit_bias_fma": 0}],
)
def test_execution_plan_rejects_invalid_implementation_options(changes) -> None:
    plan = nvidia_backend.BACKEND.select_execution_plan(_SM120, in_features=512)
    with pytest.raises(ValueError, match="ConvRot"):
        replace(plan, **changes)


def test_validate_gemm_config_rejects_bad_cta_cost_and_smem_overflow() -> None:
    base = nvidia_tuning.ARCH_TUNINGS["sm120"].gemm.tiles[0]
    for bad_cost in (0.0, -1.0, float("inf"), float("nan"), True, None, "1.0"):
        with pytest.raises(ValueError, match="cta_cost"):
            nvidia_tuning.validate_gemm_config(replace(base, cta_cost=bad_cost), arch="sm120")  # type: ignore[arg-type]

    overflow = nvidia_tuning.NvidiaGemmConfig("triton", 128, 256, 128, 8, 4)
    with pytest.raises(ValueError, match="SMEM"):
        nvidia_tuning.validate_gemm_config(overflow, arch="sm120")
    # 3-stage 128x256x128 uses 96 KiB <= 98,304 B consumer cap and remains valid.
    nvidia_tuning.validate_gemm_config(replace(overflow, num_stages=3), arch="sm120")


@pytest.mark.parametrize(
    ("group_m", "specialize_m"),
    [(8, True), (0, False)],
)
def test_validate_tuning_requires_explicit_bias_fma_for_per_tile_tail_triton(
    group_m: int, specialize_m: bool
) -> None:
    sm120 = nvidia_tuning.ARCH_TUNINGS["sm120"]
    bad_cfg = nvidia_tuning.NvidiaGemmConfig(
        kernel="triton",
        block_m=128,
        block_n=64,
        block_k=128,
        num_warps=4,
        num_stages=4,
        group_m=group_m,
        specialize_m=specialize_m,
        explicit_bias_fma=False,
    )
    bad_table = replace(
        sm120,
        gemm=replace(sm120.gemm, tiles=(bad_cfg, sm120.gemm.tiles[-1])),
    )
    with pytest.raises(ValueError, match="explicit_bias_fma=True"):
        nvidia_tuning.validate_tuning(bad_table, arch="sm120")


def test_validate_tuning_rejects_empty_duplicate_or_non_positive_cta_cost_tiles() -> None:
    sm120 = nvidia_tuning.ARCH_TUNINGS["sm120"]
    t0 = sm120.gemm.tiles[0]
    with pytest.raises(ValueError, match="non-empty"):
        nvidia_tuning.validate_tuning(
            replace(sm120, gemm=replace(sm120.gemm, tiles=())), arch="sm120"
        )
    with pytest.raises(ValueError, match="duplicate"):
        nvidia_tuning.validate_tuning(
            replace(sm120, gemm=replace(sm120.gemm, tiles=(t0, t0))), arch="sm120"
        )
    for bad_cost in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="cta_cost"):
            nvidia_tuning.validate_gemm_config(replace(t0, cta_cost=bad_cost), arch="sm120")


@pytest.mark.parametrize(
    ("bad_cfg", "match"),
    [
        (amd_tuning.AmdGemmConfig(128, 256, 64, 4, 2, 8), "VGPRs/lane"),
        (amd_tuning.AmdGemmConfig(128, 256, 256, 8, 2, 8), "64 KiB LDS"),
        (amd_tuning.AmdGemmConfig(16, 64, 256, 4, 2, 8), "block_m >= 128"),
    ],
)
def test_amd_validate_gemm_config_rejects_physical_overflows(
    bad_cfg: amd_tuning.AmdGemmConfig, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        amd_tuning.validate_gemm_config(bad_cfg, arch="gfx1201")


@pytest.mark.parametrize(
    ("bad_rule", "match"),
    [
        (
            amd_tuning.AmdGemmRule(
                max_rows=16, cfg=amd_tuning.AmdGemmConfig(128, 256, 64, 8, 2, 8)
            ),
            "short-batch",
        ),
        (
            amd_tuning.AmdGemmRule(max_rows=64, cfg=amd_tuning.AmdGemmConfig(32, 32, 256, 8, 3, 0)),
            "short-batch",
        ),
        (
            amd_tuning.AmdGemmRule(
                max_rows=32, cfg=amd_tuning.AmdGemmConfig(128, 64, 128, 4, 2, 0)
            ),
            "short-batch",
        ),
        (
            amd_tuning.AmdGemmRule(
                max_rows=16,
                wide_k_8192=True,
                cfg=amd_tuning.AmdGemmConfig(16, 64, 256, 4, 2, 0),
            ),
            "short-batch",
        ),
        (
            amd_tuning.AmdGemmRule(
                max_rows=256, cfg=amd_tuning.AmdGemmConfig(128, 64, 128, 4, 2, 8)
            ),
            "enable_128m_fast_path",
        ),
        (
            amd_tuning.AmdGemmRule(
                wide_k_8192=True, cfg=amd_tuning.AmdGemmConfig(128, 64, 128, 8, 2, 8)
            ),
            "enable_128m_fast_path",
        ),
    ],
)
def test_amd_validate_tuning_rejects_short_batch_and_fast_path_violations(
    bad_rule: amd_tuning.AmdGemmRule, match: str
) -> None:
    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]
    bad_table = replace(
        gfx1201,
        gemm=replace(gfx1201.gemm, rules=(bad_rule, gfx1201.gemm.rules[-1])),
    )
    with pytest.raises(ValueError, match=match):
        amd_tuning.validate_tuning(bad_table, arch="gfx1201")


def test_allow_dp4a_gemv_decoupled_from_entry_gemm_tile() -> None:
    """Verify dp4a GEMV eligibility tracks entry-regime plans regardless of GEMM tile shape."""
    sm89 = AcceleratorTarget("cuda", "sm89")
    sm89_arch = nvidia_tuning.ARCH_TUNINGS["sm89"]
    custom_entry = nvidia_tuning.NvidiaGemmConfig(
        kernel="triton",
        block_m=32,
        block_n=64,
        block_k=128,
        num_warps=4,
        num_stages=4,
        group_m=0,
        specialize_m=False,
        explicit_bias_fma=True,
    )
    custom_arch = replace(
        sm89_arch,
        gemm=replace(sm89_arch.gemm, tiles=(custom_entry, sm89_arch.gemm.tiles[-1])),
    )
    be = nvidia_backend.make_backend(custom_arch)

    entry_plan = be.select_execution_plan(sm89, in_features=4096, rows=4, out_features=4096)
    assert entry_plan.gemm_block_m == 32
    assert entry_plan.allow_dp4a_gemv is True

    large_plan = be.select_execution_plan(sm89, in_features=4096, rows=2048, out_features=4096)
    assert large_plan.allow_dp4a_gemv is False

    shape_free = be.select_execution_plan(sm89, in_features=4096)
    assert shape_free.allow_dp4a_gemv is False

    sm120_plan = nvidia_backend.BACKEND.select_execution_plan(
        _SM120, in_features=4096, rows=4, out_features=4096
    )
    assert sm120_plan.allow_dp4a_gemv is True
    assert LinearExecutionPlan(True, 16, 4, 8, 128, 256, 128).allow_dp4a_gemv is False
    assert nvidia_backend.BACKEND.grouped_triton_plan(entry_plan).allow_dp4a_gemv is False
    with pytest.raises(ValueError, match="allow_dp4a_gemv must be boolean"):
        replace(entry_plan, allow_dp4a_gemv=1)  # type: ignore[arg-type]


def test_multi_gemm_tuning_loaded_from_json_and_validated() -> None:
    sm80_plan = nvidia_backend.BACKEND.multi_gemm_plan(AcceleratorTarget("cuda", "sm80"))
    sm89_plan = nvidia_backend.BACKEND.multi_gemm_plan(AcceleratorTarget("cuda", "sm89"))
    sm120_plan = nvidia_backend.BACKEND.multi_gemm_plan(AcceleratorTarget("cuda", "sm120"))
    sm121_plan = nvidia_backend.BACKEND.multi_gemm_plan(AcceleratorTarget("cuda", "sm121"))
    assert sm80_plan == sm89_plan
    assert sm80_plan is not None
    assert (
        sm80_plan.block_m,
        sm80_plan.block_n,
        sm80_plan.block_k,
        sm80_plan.num_warps,
        sm80_plan.num_stages,
        sm80_plan.explicit_bias_fma,
    ) == (16, 64, 128, 4, 4, True)
    assert sm120_plan == sm121_plan
    assert sm120_plan is not None
    assert (
        sm120_plan.block_m,
        sm120_plan.block_n,
        sm120_plan.block_k,
        sm120_plan.num_warps,
        sm120_plan.num_stages,
        sm120_plan.explicit_bias_fma,
    ) == (32, 64, 128, 8, 4, False)
    assert nvidia_backend.BACKEND.multi_gemm_plan(AcceleratorTarget("cuda", "sm75")) is None

    assert amd_tuning.ARCH_TUNINGS["gfx1200"].multi_gemm == amd_tuning.AmdMultiGemmTuning(
        16, 64, 256, 4, 2, False
    )
    assert amd_tuning.ARCH_TUNINGS["gfx1201"].multi_gemm == amd_tuning.AmdMultiGemmTuning(
        32, 32, 256, 8, 3, False
    )

    sm120_arch = nvidia_tuning.ARCH_TUNINGS["sm120"]
    with pytest.raises(ValueError, match="invalid NvidiaMultiGemmTuning"):
        nvidia_tuning.validate_tuning(
            replace(sm120_arch, multi_gemm=replace(sm120_arch.multi_gemm, block_m=64)),
            arch="sm120",
        )
    gfx1201_arch = amd_tuning.ARCH_TUNINGS["gfx1201"]
    with pytest.raises(ValueError, match="invalid AmdMultiGemmTuning"):
        amd_tuning.validate_tuning(
            replace(gfx1201_arch, multi_gemm=replace(gfx1201_arch.multi_gemm, block_m=64)),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="64 KiB LDS"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201_arch,
                multi_gemm=amd_tuning.AmdMultiGemmTuning(32, 256, 256, 8, 2, False),
            ),
            arch="gfx1201",
        )
