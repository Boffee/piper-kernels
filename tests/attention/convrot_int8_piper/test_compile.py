"""Offline compilation checks for dense ConvRot INT8 Piper projection kernels."""

import sys

import pytest
import torch
import triton
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    assert_amdgcn_clean,
    assert_lds_only_fences,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from _nvidia_resources import PROJECTION_SPILL_STORE_BUDGET_BYTES
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.compiler import ASTSource
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.amd_compiler_workarounds import (
    LDS_ONLY_FENCE_ATTRS,
    lds_only_fence_options,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_piper import kernels
from piper_kernels.attention._projected.convrot.int8_piper._amd import backend as amd_backend
from piper_kernels.attention._projected.convrot.int8_piper._amd import kernels as amd_kernels
from piper_kernels.attention._projected.convrot.int8_piper._amd import launch as amd_launch
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import kernels as nv_kernels
from piper_kernels.attention._projected.convrot.int8_piper.contracts import DenseProjectionInputs

_GFX1201_TARGET = AcceleratorTarget("hip", "gfx1201")

_GLUON_POINTER_TYPES = {
    "input_ptr": "*i8",
    "weight_ptr": "*i8",
    "query_ptr": "*i8",
    "value_ptr": "*i8",
    "stored_ptr": "*bf16",
    "norm_weight_ptr": "*bf16",
    "bias_ptr": "*bf16",
}

_AMD_GLUON_COMPILE_CASES = [
    ("query", "full_tiles", True, False, False, False),
    ("query", "ragged_tail", True, False, True, False),
    ("query", "bias_without_norm", False, True, True, False),
    ("query", "full_rotary", True, True, False, True),
    ("key", "full_tiles", True, False, False, False),
    ("key", "ragged_tail", True, False, True, False),
    ("key", "bias_without_norm", False, True, True, False),
    ("key", "full_rotary", True, True, False, True),
    ("value", "full_tiles", False, False, False, False),
    ("value", "ragged_tail", False, False, True, False),
    ("value", "bias_tail", False, True, True, False),
]

# Register allocation depends on the specialized input width, and small widths can
# hide spills that production widths show, so kernels compile at H3's 5376 features.
_INPUT_FEATURES = 5376

# Each kernel varies only the constexprs it reads: Q its scale granularity.
_COMPILE_VARIANTS = [
    *(("query", variant) for variant in ("full_tiles", "masked_tail", "per_warp")),
    ("query", "bias_without_norm"),
    *(("key", variant) for variant in ("full_tiles", "masked_tail", "bias_without_norm")),
    *(("value", variant) for variant in ("full_tiles", "masked_tail", "bias_without_norm")),
]

_TMA_DESCRIPTOR_SIGNATURE = (
    f"tensordesc<i8[128,64],{gl.NVMMASharedLayout.get_default_for([128, 64], gl.int8)!r}>"
)

_SM120_TMA_COMPILE_CASES = [
    *(
        pytest.param(
            _INPUT_FEATURES, operation, variant, id=f"k{_INPUT_FEATURES}-{operation}-{variant}"
        )
        for operation, variant in _COMPILE_VARIANTS
    ),
    # Non-multiple-of-3-stage K-loop smoke coverage at 4096 without doubling all 10 variants.
    pytest.param(4096, "query", "per_warp", id="k4096-query-per_warp-smoke"),
    pytest.param(4096, "key", "masked_tail", id="k4096-key-masked_tail-smoke"),
    pytest.param(4096, "value", "bias_without_norm", id="k4096-value-bias_without_norm-smoke"),
]


def _compile_rdna4_triton_kernel(
    function,
    *,
    constants,
    options,
    arch="gfx1201",
    none_ptrs=(),
):
    resolved_constants, signature = {}, {}
    for parameter in function.params:
        name = parameter.name
        if parameter.is_constexpr:
            resolved_constants[name] = constants[name]
        elif name in none_ptrs:
            resolved_constants[name] = None
            signature[name] = "constexpr"
        elif name.endswith("_ptr"):
            signature[name] = _GLUON_POINTER_TYPES.get(name, "*fp32")
        else:
            signature[name] = "i32"
    return triton.compile(
        ASTSource(function, signature, constexprs=resolved_constants),
        target=hip_target(arch),
        options=options,
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("affine", [False, True])
def test_production_query_launches_compile_for_rdna4(head_dim, affine):
    input_features, heads, rotary_dim = 272, 3, head_dim * 3 // 4
    plan = amd_backend.BACKEND.plan_projection(
        _GFX1201_TARGET,
        DenseProjectionInputs(
            operation="query",
            head_dim=head_dim,
            input_features=input_features,
            heads=heads,
            rotary_dim=rotary_dim,
            operands_aligned=False,
            per_thread_scales=False,
        ),
    )
    assert plan.kernel == "triton"
    launches = plan.to_execution_plan().iter_row_block_launches(
        2, 193, input_features, heads, block_m=64
    )
    expected_head_tiles = 2 if head_dim == 64 else 3
    assert [grid for grid, *_ in launches] == [
        (3, expected_head_tiles, 2),
        (1, expected_head_tiles, 2),
    ]
    none_ptrs = () if affine else ("norm_weight_ptr", "bias_ptr")
    options = {
        "num_warps": plan.num_warps,
        "num_stages": plan.num_stages,
        **lds_only_fence_options(plan.lds_only_fences),
    }
    for _grid, _offset, aligned_rows, aligned_projection in launches:
        compiled = _compile_rdna4_triton_kernel(
            kernels.int8_piper_project_query_kernel,
            constants={
                "input_features": input_features,
                "heads": heads,
                "head_dim": head_dim,
                "rotary_dim": rotary_dim,
                "norm_epsilon": 1e-6,
                "softmax_scale": head_dim**-0.5,
                "heads_per_program": plan.heads_per_program,
                "block_k": plan.block_k,
                "group_m": plan.group_m,
                "round_rsqrt_to_nearest": plan.round_rsqrt_to_nearest,
                "aligned_projection": aligned_projection,
                "mask_ragged_tail": not aligned_rows,
                "per_thread_scales": False,
            },
            options=options,
            none_ptrs=none_ptrs,
        )
        assert "v_wmma_i32_16x16x16_iu8" in compiled.asm["amdgcn"]
        assert compiled.metadata.shared <= 65536
        assert "arith.truncf" not in compiled.asm["ttgir"]
        assert_lds_only_fences(compiled.asm["amdgcn"])


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("operation", ["key", "value"])
def test_context_launches_compile_for_rdna4(head_dim, operation):
    input_features, heads, rotary_dim = 272, 3, head_dim * 3 // 4
    plan = amd_backend.BACKEND.plan_projection(
        _GFX1201_TARGET,
        DenseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=input_features,
            heads=heads,
            rotary_dim=0 if operation == "value" else rotary_dim,
            operands_aligned=False,
        ),
    )
    assert plan.kernel == "triton"
    execution_plan = plan.to_execution_plan()
    options = {
        "num_warps": plan.num_warps,
        "num_stages": plan.num_stages,
        **lds_only_fence_options(plan.lds_only_fences),
    }
    if operation == "key":
        launches = execution_plan.iter_row_block_launches(2, 193, input_features, heads)
        assert len(launches) == 2
        for _grid, _offset, aligned_rows, aligned_projection in launches:
            compiled = _compile_rdna4_triton_kernel(
                kernels.int8_piper_project_key_kernel,
                constants={
                    "input_features": input_features,
                    "heads": heads,
                    "heads_per_program": plan.heads_per_program,
                    "head_dim": head_dim,
                    "rotary_dim": rotary_dim,
                    "norm_epsilon": 1e-6,
                    "aligned_projection": aligned_projection,
                    "mask_ragged_tail": not aligned_rows,
                    "block_m": plan.block_m,
                    "block_n": head_dim * plan.heads_per_program,
                    "block_k": plan.block_k,
                    "round_rsqrt_to_nearest": plan.round_rsqrt_to_nearest,
                    "group_m": plan.group_m,
                },
                options=options,
            )
            assert "v_wmma_i32_16x16x16_iu8" in compiled.asm["amdgcn"]
            assert compiled.metadata.shared <= 65536
            assert "arith.truncf" in compiled.asm["ttgir"]
            assert_lds_only_fences(compiled.asm["amdgcn"])
    else:
        compiled_chunk = _compile_rdna4_triton_kernel(
            kernels.int8_piper_chunk_dequantized_input_mean_kernel,
            constants={"input_features": input_features, "block_k": 128},
            options={"num_warps": 4},
        )
        assert compiled_chunk.metadata.shared <= 65536
        assert "arith.truncf" not in compiled_chunk.asm["ttgir"]
        compiled_mean = _compile_rdna4_triton_kernel(
            kernels.int8_piper_project_prepared_chunk_means_kernel,
            constants={
                "input_features": input_features,
                "output_features": heads * head_dim,
                "heads": heads,
                "head_dim": head_dim,
                "block_n": plan.resolve_value_mean_block_n(head_dim),
                "block_k": plan.block_k,
            },
            options={"num_warps": 4},
        )
        assert compiled_mean.metadata.shared <= 65536
        assert "arith.truncf" not in compiled_mean.asm["ttgir"]

        launches = execution_plan.iter_row_block_launches(2, 193, input_features, heads, block_m=64)
        assert len(launches) == 2
        for aligned_projection in dict.fromkeys(launch[3] for launch in launches):
            compiled = _compile_rdna4_triton_kernel(
                kernels.int8_piper_project_value_kernel,
                constants={
                    "input_features": input_features,
                    "heads": heads,
                    "head_dim": head_dim,
                    "heads_per_program": plan.heads_per_program,
                    "block_k": plan.block_k,
                    "group_m": plan.group_m,
                    "packed_amd": plan.packed_value,
                    "aligned_projection": aligned_projection,
                },
                options=options,
            )
            assert "v_wmma_i32_16x16x16_iu8" in compiled.asm["amdgcn"]
            assert compiled.metadata.shared <= 65536
            assert "arith.truncf" not in compiled.asm["ttgir"]
            assert_lds_only_fences(compiled.asm["amdgcn"])


def _amd_plan_for(
    q_in: torch.Tensor,
    w: torch.Tensor,
    *,
    operation: str,
    head_dim: int,
    rotary_dim: int = 0,
    storage_sequence_length: int | None = None,
    per_thread_scales: bool = False,
):
    aligned = amd_launch.check_operands_aligned(
        q_in,
        w,
        operation=operation,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        storage_sequence_length=storage_sequence_length,
    )
    return amd_backend.BACKEND.plan_projection(
        _GFX1201_TARGET,
        DenseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=q_in.shape[2],
            heads=w.shape[0] // head_dim,
            rotary_dim=rotary_dim,
            operands_aligned=aligned,
            per_thread_scales=per_thread_scales,
        ),
    )


def test_amd_dense_policy_and_gluon_eligibility_contracts():
    with FakeTensorMode():
        q_in = torch.empty((1, 256, 256), device="cuda:0", dtype=torch.int8)
        w_d64_even = torch.empty((4 * 64, 256), device="cuda:0", dtype=torch.int8)
        w_d64_odd = torch.empty((3 * 64, 256), device="cuda:0", dtype=torch.int8)
        w_d128 = torch.empty((3 * 128, 256), device="cuda:0", dtype=torch.int8)

        assert (
            _amd_plan_for(q_in, w_d64_even, operation="query", head_dim=64, rotary_dim=48).kernel
            == "gluon"
        )
        assert (
            _amd_plan_for(q_in, w_d128, operation="key", head_dim=128, rotary_dim=96).kernel
            == "gluon"
        )
        assert (
            _amd_plan_for(
                q_in,
                w_d128,
                operation="query",
                head_dim=128,
                rotary_dim=96,
                per_thread_scales=True,
            ).kernel
            == "triton"
        )
        assert (
            _amd_plan_for(
                q_in,
                w_d128,
                operation="key",
                head_dim=128,
                rotary_dim=96,
                per_thread_scales=True,
            ).kernel
            == "gluon"
        )
        assert _amd_plan_for(q_in, w_d64_odd, operation="value", head_dim=64).kernel == "triton"
        assert (
            _amd_plan_for(
                q_in[:, ::2], w_d64_even, operation="query", head_dim=64, rotary_dim=48
            ).kernel
            == "triton"
        )
        assert (
            _amd_plan_for(q_in, w_d64_even[:, ::2], operation="value", head_dim=64).kernel
            == "triton"
        )
        # Signed 32-bit byte-offset check for BF16 key storage: 8_388_608 * 128 * 2 == 2**31,
        # while FP32 rotary indexing (8_388_608 * 32 + 64) * 4 stays under 2**31 for query.
        q_large = torch.empty((1, 8_388_608, 64), device="cuda:0", dtype=torch.int8)
        w_small = torch.empty((2 * 64, 64), device="cuda:0", dtype=torch.int8)
        assert (
            _amd_plan_for(
                q_large,
                w_small,
                operation="query",
                head_dim=64,
                rotary_dim=32,
                storage_sequence_length=8_388_608,
            ).kernel
            == "gluon"
        )
        assert (
            _amd_plan_for(
                q_large,
                w_small,
                operation="key",
                head_dim=64,
                rotary_dim=32,
                storage_sequence_length=8_388_608,
            ).kernel
            == "triton"
        )


def _compile_amd_gluon_dense_kernel(
    architecture: str,
    operation: str,
    *,
    head_dim: int,
    rotary_dim: int,
    affine: bool,
    with_bias: bool,
    mask_rows: bool,
):
    function = getattr(amd_kernels, f"int8_piper_project_{operation}_amd_kernel")
    input_features = 2048 if head_dim == 64 else 5376
    heads = 32 if head_dim == 64 else 56
    plan = amd_backend.BACKEND.plan_projection(
        AcceleratorTarget("hip", architecture),
        DenseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=input_features,
            heads=heads,
            rotary_dim=rotary_dim,
            operands_aligned=True,
        ),
    )
    assert plan.kernel == "gluon"
    constants = {
        "input_features": input_features,
        "heads": heads,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "norm_epsilon": 1e-6,
        "softmax_scale": head_dim**-0.5,
        "mask_rows": mask_rows,
        "group_m": plan.group_m,
    }
    constants = {name: item for name, item in constants.items() if name in function.arg_names}
    signature, attributes = {}, {}
    for index, name in enumerate(function.arg_names):
        if name in constants:
            continue
        if (name == "bias_ptr" and not with_bias) or (name == "norm_weight_ptr" and not affine):
            constants[name], signature[name] = None, "constexpr"
        elif name.endswith("_ptr"):
            signature[name] = _GLUON_POINTER_TYPES.get(name, "*fp32")
            attributes[(index,)] = [["tt.divisibility", 16]]
        else:
            signature[name] = "i32"
    attrs = LDS_ONLY_FENCE_ATTRS
    if plan.waves_per_eu is not None:
        attrs = (("amdgpu-waves-per-eu", plan.waves_per_eu), *attrs)
    extra = {"llvm_fn_attrs": attrs} if attrs else {}
    compiled = triton.compile(
        GluonASTSource(function, signature, constexprs=constants, attrs=attributes),
        target=hip_target(architecture),
        options={"num_warps": plan.num_warps, **extra},
    )
    amdgcn = assert_amdgcn_clean(compiled, check_lds_only_fences=True)
    assert "v_wmma_i32_16x16x16_iu8" in amdgcn
    if operation == "query" or (operation == "key" and head_dim == 64 and rotary_dim == 48):
        assert "v_permlanex16_b32" in amdgcn
    assert "buffer_load_b64" in amdgcn
    expected_store = "buffer_store_b128" if operation == "key" else "buffer_store_b64"
    assert expected_store in amdgcn
    assert compiled.metadata.shared <= 16384
    truncations = [line for line in compiled.asm["ttgir"].splitlines() if "arith.truncf" in line]
    assert bool(truncations) is (operation == "key")
    assert all("f32" in line and "bf16" in line for line in truncations)
    return compiled


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("operation", "variant", "affine", "with_bias", "mask_rows", "full_rotary"),
    _AMD_GLUON_COMPILE_CASES,
)
def test_amd_gluon_dense_kernels_compile_offline_without_spills(
    head_dim,
    operation,
    variant,
    affine,
    with_bias,
    mask_rows,
    full_rotary,
):
    del variant
    fallback_rotary = 48 if head_dim == 64 else 96
    rotary_dim = 0 if operation == "value" else (head_dim if full_rotary else fallback_rotary)
    _compile_amd_gluon_dense_kernel(
        "gfx1201",
        operation,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        affine=affine,
        with_bias=with_bias,
        mask_rows=mask_rows,
    )


def _compile_dense_kernel(architecture, operation, variant, *, input_features, use_tma):
    function = getattr(nv_kernels, f"int8_piper_project_{operation}_nvidia_kernel")
    constants = {
        "input_features": input_features,
        "heads": 3,
        "rotary_dim": 96,
        "norm_epsilon": 1e-5,
        "softmax_scale": 128**-0.5,
        "per_thread_scales": variant != "per_warp",
        "is_causal": variant == "causal",
        "mask_rows": variant != "full_tiles",
    }
    constants = {name: value for name, value in constants.items() if name in function.arg_names}
    signature, attributes = {}, {}
    for index, name in enumerate(function.arg_names):
        if name in constants:
            continue
        omitted_bias = name == "bias_ptr" and variant != "bias_without_norm"
        omitted_norm = name == "norm_weight_ptr" and variant == "bias_without_norm"
        if omitted_bias or omitted_norm:
            constants[name], signature[name] = None, "constexpr"
        elif use_tma and name in ("input_ptr", "weight_ptr"):
            signature[name] = _TMA_DESCRIPTOR_SIGNATURE
        elif name.endswith("_ptr"):
            signature[name] = _GLUON_POINTER_TYPES.get(name, "*fp32")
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
    # K rounds its transformed rows to BF16 for the centered encoder; Q and V stay FP32.
    assert bool(truncations) is (operation == "key")
    if operation == "key":
        assert all("f32" in line and "bf16" in line for line in truncations)


# SM120 always dispatches TMA (gluon_tma) in production and is covered below.
@pytest.mark.skipif(sys.platform != "linux", reason="offline compiler coverage on Linux")
@pytest.mark.parametrize(("operation", "variant"), _COMPILE_VARIANTS)
def test_gluon_kernels_compile_for_two_programs_per_sm(operation, variant):
    _compile_dense_kernel(89, operation, variant, input_features=_INPUT_FEATURES, use_tma=False)


@pytest.mark.skipif(sys.platform != "linux", reason="offline compiler coverage on Linux")
@pytest.mark.parametrize(("input_features", "operation", "variant"), _SM120_TMA_COMPILE_CASES)
def test_sm120_tma_kernels_compile_for_two_programs_per_sm(input_features, operation, variant):
    _compile_dense_kernel(120, operation, variant, input_features=input_features, use_tma=True)
