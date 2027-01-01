"""Offline compilation checks for sparse ConvRot INT8 Piper projection kernels."""

import sys

import pytest
import triton
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    assert_amdgcn_clean,
    assert_lds_only_fences,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from _nvidia_resources import PROJECTION_SPILL_STORE_BUDGET_BYTES
from triton.compiler import ASTSource
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton._amd.accumulator_seed import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    GFX1201_MIN_FULL_GRID_TILES,
    gfx1201_int8_accumulator_seed,
)
from piper_kernels._triton.amd_compiler_workarounds import (
    LDS_ONLY_FENCE_ATTRS,
    lds_only_fence_options,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_piper import contracts, kernels
from piper_kernels.attention._projected.convrot.int8_piper._amd import (
    backend as amd_backend,
)
from piper_kernels.attention._projected.convrot.int8_piper._amd import (
    kernels as amd_kernels,
)
from piper_kernels.attention._projected.convrot.int8_piper._amd import (
    tuning as amd_tuning,
)
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import (
    backend as nv_backend,
)
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import (
    kernels as nv_kernels,
)

# Register allocation depends on the specialized input width, and small widths can
# hide spills that production widths show, so kernels compile at H3's 5376 features.
_INPUT_FEATURES = 5376

_GLUON_POINTER_TYPES = {
    "input_ptr": "*i8",
    "weight_ptr": "*i8",
    "query_ptr": "*i8",
    "key_ptr": "*i8",
    "key_center_ptr": "*i8",
    "value_ptr": "*i8",
    "value_mean_ptr": "*bf16",
    "block_lengths_ptr": "*i32",
    "norm_weight_ptr": "*bf16",
    "bias_ptr": "*bf16",
}

# Covering compile matrix instead of the 5x2x3x2 (60-case) Cartesian product:
# - Every target family (SM120, SM89, RDNA4) compiles all three operands (Q, K, V) and
#   checks its target-specific codegen/shared-memory/precision contracts (including both
#   full-tile and ragged-tail Q/K launches via sequence=193 and linear vs AMD-packed 5-D V).
# - SM120 covers both head_dims (64, 128), affine/weightless RMSNorm, and bias/no-bias
#   across Q, K, and V; SM89 compiles worst-case D128 shared memory (<= 99 KiB) with both
#   affine and bias variants; RDNA4 compiles worst-case D128 across Q/K/V plus D64 V
#   (its unique two-head-per-program Triton schedule).
_PRODUCTION_COMPILE_CASES = [
    (cuda_target(120), "query", 128, True, False),
    (cuda_target(120), "query", 64, False, True),
    (cuda_target(120), "key", 128, True, True),
    (cuda_target(120), "key", 64, False, False),
    (cuda_target(120), "value", 128, True, False),
    (cuda_target(120), "value", 64, True, True),
    (cuda_target(89), "query", 128, True, True),
    (cuda_target(89), "key", 128, False, False),
    (cuda_target(89), "value", 128, True, False),
    (hip_target("gfx1201"), "query", 128, False, False),
    (hip_target("gfx1201"), "key", 128, True, True),
    (hip_target("gfx1201"), "value", 128, True, False),
    (hip_target("gfx1201"), "value", 64, True, True),
]

_AMD_QK_COMPILE_VARIANTS = [
    ("full_tiles_mean_routing", True, False, True, False, False, False, True, True),
    ("ragged_tail", True, False, False, True, False, False, True, True),
    ("block_lengths", True, False, True, True, True, False, True, True),
    ("bias_without_norm", False, True, False, True, False, False, True, True),
    ("full_rotary", True, True, False, False, False, True, True, True),
    ("dense_full_tiles", True, False, False, False, False, False, False, True),
    ("dense_ragged_tail", True, True, False, True, False, False, False, True),
    ("dense_full_rotary", True, True, False, True, False, True, False, True),
    ("no_norm_no_rope", False, True, False, True, False, False, True, False),
    ("dense_no_norm_no_rope", False, False, False, False, False, False, False, False),
    ("norm_no_rope", True, False, False, True, False, False, True, True),
    ("no_norm_r64_bias", False, True, False, True, False, False, True, False),
    ("dense_no_norm_r64_tail", False, False, False, True, False, False, False, False),
]
_AMD_V_COMPILE_VARIANTS = [
    ("ragged_tail", False, True, False),
    ("bias_block_lengths", True, True, True),
]

_QK_COMPILE_VARIANTS = (
    "full_tiles",
    "full_tiles_mean_routing",
    "masked_tail",
    "mean_routing",
    "block_lengths",
    "bias_without_norm",
    "no_norm_no_rope",
    "no_norm_with_rope",
    "norm_no_rope",
    "dense_full_tiles",
    "dense_masked_tail",
    "dense_no_norm_no_rope",
)
# _value_kernel has no mean_pool_summary or norm_weight_ptr, so routing-summary variants
# would compile identical ASTSources to full_tiles / masked_tail.
_VALUE_COMPILE_VARIANTS = (
    "full_tiles",
    "masked_tail",
    "block_lengths",
    "bias_without_norm",
)
_OPERATION_VARIANTS = [
    *(("query", variant) for variant in _QK_COMPILE_VARIANTS),
    *(("key", variant) for variant in _QK_COMPILE_VARIANTS),
    *(("value", variant) for variant in _VALUE_COMPILE_VARIANTS),
]
_SM120_TMA_COMPILE_CASES = [
    *(
        pytest.param(
            _INPUT_FEATURES, operation, variant, id=f"k{_INPUT_FEATURES}-{operation}-{variant}"
        )
        for operation, variant in _OPERATION_VARIANTS
    ),
    # Non-multiple-of-3-stage K-loop smoke coverage at 4096 without doubling all 16 variants.
    pytest.param(4096, "query", "block_lengths", id="k4096-query-block_lengths-smoke"),
    pytest.param(4096, "key", "mean_routing", id="k4096-key-mean_routing-smoke"),
    pytest.param(4096, "value", "bias_without_norm", id="k4096-value-bias_without_norm-smoke"),
]
_TMA_DESCRIPTOR_SIGNATURE = (
    f"tensordesc<i8[128,64],{gl.NVMMASharedLayout.get_default_for([128, 64], gl.int8)!r}>"
)


_TRITON_POINTER_TYPES = {
    **_GLUON_POINTER_TYPES,
    "block_lengths_ptr": "*fp32",
    "bias_ptr": "*fp32",
}


def _compile_triton_projection(
    inputs: contracts.SparseProjectionInputs,
    plan: contracts.SparseProjectionPlan,
    target,
    *,
    aligned_projection: bool,
    mask_ragged_tail: bool = False,
    affine: bool = True,
    with_bias: bool = False,
    emit_summaries: bool = True,
    has_norm: bool = True,
):
    function = getattr(kernels, f"int8_piper_project_{inputs.operation}_kernel")
    constants = {
        "input_features": inputs.input_features,
        "heads": inputs.heads,
        "heads_per_program": plan.heads_per_program,
        "head_dim": inputs.head_dim,
        "rotary_dim": inputs.rotary_dim,
        "norm_epsilon": 1e-6 if has_norm else None,
        "softmax_scale": inputs.head_dim**-0.5,
        "mean_pool_summary": False,
        "mask_block_lengths": False,
        "mask_ragged_tail": mask_ragged_tail,
        "aligned_projection": aligned_projection,
        "packed_amd": target.backend == "hip",
        "block_m": plan.block_m,
        "block_n": inputs.head_dim * plan.heads_per_program,
        "block_k": plan.block_k,
        "round_rsqrt_to_nearest": plan.round_rsqrt_to_nearest,
        "group_m": plan.group_m,
        "emit_summaries": emit_summaries,
    }
    resolved_constants, signature = {}, {}
    for parameter in function.params:
        name = parameter.name
        if parameter.is_constexpr:
            resolved_constants[name] = constants[name]
        elif (
            (name == "bias_ptr" and not with_bias)
            or (name == "norm_weight_ptr" and (not affine or not has_norm))
            or (name in ("cos_ptr", "sin_ptr") and inputs.rotary_dim == 0)
        ):
            resolved_constants[name] = None
            signature[name] = "constexpr"
        elif name.endswith("_ptr"):
            signature[name] = _TRITON_POINTER_TYPES.get(name, "*fp32")
        else:
            signature[name] = "i32"
    return triton.compile(
        ASTSource(function, signature, constexprs=resolved_constants),
        target=target,
        options={
            "num_warps": plan.num_warps,
            "num_stages": plan.num_stages,
            **lds_only_fence_options(plan.lds_only_fences),
        },
    )


@pytest.mark.parametrize(
    ("target", "operation", "head_dim", "affine", "with_bias"),
    _PRODUCTION_COMPILE_CASES,
)
def test_production_launches_compile_with_expected_storage_precision(
    operation, target, head_dim, affine, with_bias
):
    if sys.platform != "linux":
        pytest.skip("offline compiler coverage on Linux")
    input_features, heads = 272, 3
    is_hip = target.backend == "hip"
    accel_target = (
        AcceleratorTarget("hip", str(target.arch))
        if is_hip
        else AcceleratorTarget("cuda", f"sm{target.arch}")
    )
    backend = amd_backend.BACKEND if is_hip else nv_backend.BACKEND
    inputs = contracts.SparseProjectionInputs(
        operation=operation,
        head_dim=head_dim,
        input_features=input_features,
        heads=heads,
        rotary_dim=0 if operation == "value" else head_dim * 3 // 4,
        operands_aligned=False,
    )
    plan = backend.plan_projection(accel_target, inputs)
    assert plan.kernel == "triton"
    rows = 129 if operation == "query" else 193
    launches = plan.iter_row_block_launches(2, rows, input_features, heads)
    assert len(launches) == 2
    variants = (
        dict.fromkeys(
            (aligned_projection, not aligned_rows)
            for _, _, aligned_rows, aligned_projection in launches
        )
        if operation != "value"
        else dict.fromkeys((aligned_projection, False) for _, _, _, aligned_projection in launches)
    )
    for aligned_projection, mask_ragged_tail in variants:
        compiled = _compile_triton_projection(
            inputs,
            plan,
            target,
            aligned_projection=aligned_projection,
            mask_ragged_tail=mask_ragged_tail,
            affine=affine,
            with_bias=with_bias,
        )
        if target.backend == "cuda":
            assert compiled.asm["cubin"]
            if target.arch == 89:
                # SM89 caps one block's dynamic shared memory at 99 KiB.
                assert compiled.metadata.shared <= 99 * 1024
        else:
            assert "v_wmma_i32_16x16x16_iu8" in compiled.asm["amdgcn"]
            assert compiled.metadata.shared <= 65536
            if plan.lds_only_fences:
                assert_lds_only_fences(compiled.asm["amdgcn"])
        truncations = [
            line for line in compiled.asm["ttgir"].splitlines() if "arith.truncf" in line
        ]
        assert bool(truncations) is (operation == "value")
        assert all("f32" in line and "bf16" in line for line in truncations)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("head_dim", [64, 128])
def test_amd_aligned_value_projection_compiles_without_vgpr_spills(head_dim):
    rdna4 = AcceleratorTarget("hip", "gfx1201")
    inputs = contracts.SparseProjectionInputs(
        operation="value",
        head_dim=head_dim,
        input_features=256,
        heads=4,
        operands_aligned=False,
    )
    plan = amd_backend.BACKEND.plan_projection(rdna4, inputs)
    assert plan.kernel == "triton"
    launches = plan.iter_row_block_launches(2, 256, 256, 4)
    assert len(launches) == 1
    assert launches[0][3] is True
    compiled = _compile_triton_projection(
        inputs,
        plan,
        hip_target("gfx1201"),
        aligned_projection=True,
    )
    assert_amdgcn_clean(compiled)


@pytest.mark.parametrize("target", [cuda_target(120), cuda_target(89), hip_target("gfx1201")])
@pytest.mark.parametrize("operation", ["query", "key"])
@pytest.mark.parametrize(
    ("head_dim", "has_norm", "rotary_dim", "emit_summaries"),
    [
        (128, False, 0, True),
        (64, False, 64, False),
        (128, True, 0, False),
    ],
)
def test_triton_optional_norm_and_rope_compile_offline(
    target, operation, head_dim, has_norm, rotary_dim, emit_summaries
):
    if sys.platform != "linux":
        pytest.skip("offline compiler coverage on Linux")
    is_hip = target.backend == "hip"
    accel_target = (
        AcceleratorTarget("hip", str(target.arch))
        if is_hip
        else AcceleratorTarget("cuda", f"sm{target.arch}")
    )
    backend = amd_backend.BACKEND if is_hip else nv_backend.BACKEND
    inputs = contracts.SparseProjectionInputs(
        operation=operation,
        head_dim=head_dim,
        input_features=272,
        heads=3,
        rotary_dim=rotary_dim,
        operands_aligned=False,
    )
    plan = backend.plan_projection(accel_target, inputs)
    assert plan.kernel == "triton"
    compiled = _compile_triton_projection(
        inputs,
        plan,
        target,
        aligned_projection=False,
        mask_ragged_tail=True,
        affine=has_norm,
        with_bias=True,
        emit_summaries=emit_summaries,
        has_norm=has_norm,
    )
    if target.backend == "cuda":
        assert compiled.asm["cubin"]
    else:
        assert "v_wmma_i32_16x16x16_iu8" in compiled.asm["amdgcn"]


def _compile_amd_gluon_kernel(  # noqa: PLR0913
    architecture: str,
    operation: contracts.ProjectionOperation,
    *,
    head_dim: int,
    rotary_dim: int,
    affine: bool,
    with_bias: bool,
    mean_pool_summary: bool,
    mask_rows: bool,
    mask_block_lengths: bool,
    emit_summaries: bool = True,
    has_norm: bool = True,
    input_features: int = 5376,
    norm_weight_ptr_type: str = "*bf16",
):
    function = getattr(amd_kernels, f"int8_piper_project_{operation}_amd_kernel")
    heads = 56 if head_dim == 128 else 32
    gluon_plan = amd_backend.BACKEND.plan_projection(
        AcceleratorTarget("hip", architecture),
        contracts.SparseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=input_features,
            heads=heads,
            rotary_dim=rotary_dim,
            operands_aligned=True,
        ),
    )
    assert gluon_plan.kernel == "gluon"
    constants = {
        "input_features": input_features,
        "heads": heads,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "norm_epsilon": 1e-5 if has_norm else None,
        "softmax_scale": head_dim**-0.5,
        "mean_pool_summary": mean_pool_summary,
        "mask_block_lengths": mask_block_lengths,
        "mask_rows": mask_rows,
        "group_m": gluon_plan.group_m,
        "emit_summaries": emit_summaries,
        "accumulator_seed": gfx1201_int8_accumulator_seed(
            AcceleratorTarget("hip", architecture), input_features, GFX1201_MIN_FULL_GRID_TILES
        ),
    }
    constants = {name: item for name, item in constants.items() if name in function.arg_names}
    signature, attributes = {}, {}
    for index, parameter in enumerate(function.params):
        name = parameter.name
        if name in constants:
            continue
        assert not parameter.is_constexpr, f"missing constexpr {name!r} for {function.__name__}"
        if (
            (name == "bias_ptr" and not with_bias)
            or (name == "norm_weight_ptr" and (not affine or not has_norm))
            or (name in ("cos_ptr", "sin_ptr") and rotary_dim == 0)
        ):
            constants[name], signature[name] = None, "constexpr"
        elif name.endswith("_ptr"):
            signature[name] = (
                norm_weight_ptr_type
                if name == "norm_weight_ptr"
                else _GLUON_POINTER_TYPES.get(name, "*fp32")
            )
            attributes[(index,)] = [["tt.divisibility", 16]]
        else:
            signature[name] = "i32"
    extra = amd_tuning.resolve_gluon_compile_options(
        operation,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        mask_rows=mask_rows,
        mask_block_lengths=mask_block_lengths,
        mean_pool_summary=mean_pool_summary,
        emit_summaries=emit_summaries,
        has_norm=has_norm,
        waves_per_eu=gluon_plan.waves_per_eu,
        lds_only_fence_attrs=LDS_ONLY_FENCE_ATTRS,
    )
    compiled = triton.compile(
        GluonASTSource(function, signature, constexprs=constants, attrs=attributes),
        target=hip_target(architecture),
        options={"num_warps": gluon_plan.num_warps, **extra},
    )
    amdgcn = assert_amdgcn_clean(compiled, check_lds_only_fences=True)
    assert "v_wmma_i32_16x16x16_iu8" in amdgcn
    if operation != "value":
        assert "v_permlanex16_b32" in amdgcn
    assert "buffer_load_b64" in amdgcn
    assert "buffer_store_b64" in amdgcn
    assert compiled.metadata.shared <= 16384
    expected_seed = constants["accumulator_seed"]
    assert (f"dense<{GFX1201_INT8_ACCUMULATOR_SEED}>" in compiled.asm["ttgir"]) is (
        expected_seed != 0
    )
    truncations = [line for line in compiled.asm["ttgir"].splitlines() if "arith.truncf" in line]
    assert bool(truncations) is (operation == "value")
    assert all("f32" in line and "bf16" in line for line in truncations)
    return compiled


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_amd_gluon_kernels_compile_offline_for_rdna4(operation, head_dim):
    rotary_dim = 0 if operation == "value" else (48 if head_dim == 64 else 96)
    _compile_amd_gluon_kernel(
        "gfx1201",
        operation,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        affine=True,
        with_bias=False,
        mean_pool_summary=False,
        mask_rows=False,
        mask_block_lengths=False,
    )


_AMD_QK_D64_VARIANTS = {
    "full_tiles_mean_routing",
    "block_lengths",
    "bias_without_norm",
    "dense_full_rotary",
    "no_norm_no_rope",
    "dense_no_norm_no_rope",
    "norm_no_rope",
    "no_norm_r64_bias",
}


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("operation", "head_dim", "spec"),
    [
        pytest.param(
            op,
            hd,
            spec,
            id=f"{op}-d{hd}-{spec[0]}",
        )
        for op in ("query", "key")
        for hd in (64, 128)
        for spec in _AMD_QK_COMPILE_VARIANTS
        if hd == 128 or spec[0] in _AMD_QK_D64_VARIANTS
    ],
)
def test_amd_gluon_qk_compile_variants_keep_zero_spills(operation, head_dim, spec):
    (
        variant,
        affine,
        with_bias,
        mean_pool_summary,
        mask_rows,
        mask_bl,
        full_rotary,
        emit_summaries,
        has_norm,
    ) = spec
    if "no_rope" in variant:
        rotary_dim = 0
    elif "_r64_" in variant:
        rotary_dim = 64
    else:
        rotary_dim = head_dim if full_rotary else (48 if head_dim == 64 else 96)
    _compile_amd_gluon_kernel(
        "gfx1201",
        operation,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        affine=affine,
        with_bias=with_bias,
        mean_pool_summary=mean_pool_summary,
        mask_rows=mask_rows,
        mask_block_lengths=mask_bl,
        emit_summaries=emit_summaries,
        has_norm=has_norm,
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(("variant", "with_bias", "mask_rows", "mask_bl"), _AMD_V_COMPILE_VARIANTS)
def test_amd_gluon_value_compile_variants_keep_zero_spills(
    head_dim,
    variant,
    with_bias,
    mask_rows,
    mask_bl,
):
    _compile_amd_gluon_kernel(
        "gfx1201",
        "value",
        head_dim=head_dim,
        rotary_dim=0,
        affine=True,
        with_bias=with_bias,
        mean_pool_summary=False,
        mask_rows=mask_rows,
        mask_block_lengths=mask_bl,
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("operation", ["query", "key", "value"])
def test_amd_gluon_gfx1200_compiles_unseeded_with_zero_spills(operation):
    """Verify gfx1200 compiles all AMD Gluon projections unseeded (no gfx1201 0x155555 seed)."""
    _compile_amd_gluon_kernel(
        "gfx1200",
        operation,
        head_dim=128,
        rotary_dim=0 if operation == "value" else 96,
        affine=True,
        with_bias=False,
        mean_pool_summary=False,
        mask_rows=False,
        mask_block_lengths=False,
    )


def _compile_sparse_kernel(
    architecture,
    operation,
    variant,
    *,
    input_features,
    use_tma,
    norm_weight_ptr_type: str = "*bf16",
):
    function = getattr(nv_kernels, f"int8_piper_project_{operation}_nvidia_kernel")
    has_norm = "no_norm" not in variant
    rotary_dim = 0 if "no_rope" in variant else 96
    constants = {
        "input_features": input_features,
        "heads": 3,
        "rotary_dim": rotary_dim,
        "norm_epsilon": 1e-5 if has_norm else None,
        "softmax_scale": 128**-0.5,
        "mean_pool_summary": variant in ("full_tiles_mean_routing", "mean_routing"),
        "mask_block_lengths": variant == "block_lengths",
        "mask_rows": variant
        not in (
            "full_tiles",
            "full_tiles_mean_routing",
            "dense_full_tiles",
            "dense_no_norm_no_rope",
        ),
        "emit_summaries": not variant.startswith("dense_"),
    }
    constants = {name: value for name, value in constants.items() if name in function.arg_names}
    signature, attributes = {}, {}
    for index, parameter in enumerate(function.params):
        name = parameter.name
        if name in constants:
            continue
        assert not parameter.is_constexpr, f"missing constexpr {name!r} for {function.__name__}"
        omitted_bias = name == "bias_ptr" and variant not in (
            "bias_without_norm",
            "no_norm_no_rope",
            "no_norm_with_rope",
        )
        omitted_norm = name == "norm_weight_ptr" and (
            variant == "bias_without_norm" or not has_norm
        )
        omitted_rope = name in ("cos_ptr", "sin_ptr") and rotary_dim == 0
        if omitted_bias or omitted_norm or omitted_rope:
            constants[name], signature[name] = None, "constexpr"
        elif use_tma and name in ("input_ptr", "weight_ptr"):
            signature[name] = _TMA_DESCRIPTOR_SIGNATURE
        elif name.endswith("_ptr"):
            signature[name] = (
                norm_weight_ptr_type
                if name == "norm_weight_ptr"
                else _GLUON_POINTER_TYPES.get(name, "*fp32")
            )
            # Launches specialize PyTorch's 16-byte-aligned allocations; cp.async relies on it.
            attributes[(index,)] = [["tt.divisibility", 16]]
        else:
            signature[name] = "i32"
    compiled = compile_and_assert_zero_spills(
        GluonASTSource(function, signature, constexprs=constants, attrs=attributes),
        cuda_target(architecture),
        {"num_warps": 4},
        max_cuda_spill_bytes=PROJECTION_SPILL_STORE_BUDGET_BYTES,
    )
    assert compiled.asm["cubin"]
    # Two programs share each SM's 99 KiB of shared memory.
    assert compiled.metadata.shared <= 99 * 1024 // 2
    truncations = [line for line in compiled.asm["ttgir"].splitlines() if "arith.truncf" in line]
    # Only V rounds its per-tile means to BF16.
    assert bool(truncations) is (operation == "value")
    assert all("f32" in line and "bf16" in line for line in truncations)


# SM86 and SM87 build the same PTX as SM89; SM80's differs in instruction order.
# Split non-TMA variants round-robin across SM80 and SM89 (100% union coverage);
# SM120 always dispatches TMA (gluon_tma) in production and covers all 20 variants below.
@pytest.mark.skipif(sys.platform != "linux", reason="offline compiler coverage on Linux")
@pytest.mark.parametrize(
    ("architecture", "operation", "variant"),
    arch_covering_params(
        _OPERATION_VARIANTS,
        split=(80, 89),
        id_fn=lambda arch, c: f"sm{arch}-{c[0]}-{c[1]}",
    ),
)
def test_gluon_kernels_compile_for_two_programs_per_sm(architecture, operation, variant):
    _compile_sparse_kernel(
        architecture, operation, variant, input_features=_INPUT_FEATURES, use_tma=False
    )


@pytest.mark.skipif(sys.platform != "linux", reason="offline compiler coverage on Linux")
@pytest.mark.parametrize(("input_features", "operation", "variant"), _SM120_TMA_COMPILE_CASES)
def test_sm120_tma_kernels_compile_for_two_programs_per_sm(input_features, operation, variant):
    _compile_sparse_kernel(120, operation, variant, input_features=input_features, use_tma=True)


@pytest.mark.skipif(sys.platform != "linux", reason="offline compiler coverage on Linux")
@pytest.mark.parametrize(
    ("architecture", "use_tma", "operation", "variant"),
    [
        (120, True, "query", "dense_full_tiles"),
        (120, True, "key", "full_tiles"),
        (89, False, "query", "dense_full_tiles"),
        (89, False, "key", "full_tiles"),
    ],
)
def test_nvidia_gluon_fp32_norm_weight_canaries_stay_within_spill_budget(
    architecture, use_tma, operation, variant
):
    """Verify FP32 norm_weight_ptr (used by direct FP32 norms and folded weight_offset) compiles."""
    _compile_sparse_kernel(
        architecture,
        operation,
        variant,
        input_features=_INPUT_FEATURES,
        use_tma=use_tma,
        norm_weight_ptr_type="*fp32",
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("operation", ["query", "key"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_amd_gluon_fp32_norm_weight_canaries_keep_zero_spills(operation, head_dim):
    """Verify AMD RDNA4 Gluon Q/K kernels stay spill-free with FP32 norm_weight_ptr."""
    _compile_amd_gluon_kernel(
        "gfx1201",
        operation,
        head_dim=head_dim,
        rotary_dim=48 if head_dim == 64 else 96,
        affine=True,
        with_bias=False,
        mean_pool_summary=False,
        mask_rows=False,
        mask_block_lengths=False,
        norm_weight_ptr_type="*fp32",
    )
