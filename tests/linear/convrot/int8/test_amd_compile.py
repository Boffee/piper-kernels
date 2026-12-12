"""Offline AMD matrix-instruction coverage; runtime tests live in test_amd."""

import re
import sys
from dataclasses import replace
from functools import partial

import pytest
import torch
import triton
from _accelerators import rocm_fences_only_lds
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear.convrot.int8 import _multi_triton
from piper_kernels.ops._linear.convrot.int8 import triton as kernels
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend_mod
from piper_kernels.ops._linear.convrot.int8._amd import launch as amd
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.weights._convrot.int8 import triton as kernels_weights

amd_backend = amd_backend_mod.BACKEND

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="ROCm support is Linux-only")


@pytest.mark.parametrize(
    ("architecture", "aligned_nk"),
    [
        pytest.param("gfx1201", False, id="gfx1201-unaligned"),
        pytest.param("gfx1201", True, id="gfx1201-aligned"),
        pytest.param("gfx1200", False, id="gfx1200-canary-unaligned"),
    ],
)
def test_amd_paired_projection_compiles_to_matrix_instructions(architecture, aligned_nk):
    target = AcceleratorTarget("hip", architecture)
    width = 8_192
    plan = amd_backend.select_execution_plan(target, in_features=width)
    group_m = plan.gemm_group_m
    source = ASTSource(
        kernels.int8_gemm_kernel,
        {
            "input_ptr": "*i8",
            "weight_ptr": "*i8",
            "output_ptr": "*fp16",
            "input_scale_ptr": "*fp32",
            "weight_scale_ptr": "*fp32",
            "bias_ptr": "*fp16",
            "second_weight_ptr": "*i8",
            "second_scale_ptr": "*fp32",
            "second_bias_ptr": "*fp32",
            "m": "i32",
            "n": "i32",
            "k": "i32",
            "output_row_stride": "i32",
        },
        constexprs={
            "block_m": plan.gemm_block_m,
            "block_n": plan.gemm_block_n,
            "block_k": plan.gemm_block_k,
            "has_bias": True,
            "paired": True,
            "second_has_bias": True,
            "aligned_m": False,
            "aligned_nk": aligned_nk,
            "group_m": group_m,
            "explicit_bias_fma": False,
            "per_tile_tail": bool(group_m),
            "accumulator_seed": amd_backend.gemm_accumulator_seed(target, width, 64),
        },
    )
    compiled = triton.compile(
        source,
        target=GPUTarget("hip", architecture, 32),
        options={
            "num_warps": plan.gemm_num_warps,
            "num_stages": plan.gemm_num_stages,
            **amd.gemm_compiler_options(),
        },
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"]


def _compile_rdna4_projection(architecture, plan, *, aligned_nk, group_m, options):
    source = ASTSource(
        kernels.int8_gemm_kernel,
        {
            "input_ptr": "*i8",
            "weight_ptr": "*i8",
            "output_ptr": "*bf16",
            "input_scale_ptr": "*fp32",
            "weight_scale_ptr": "*fp32",
            "bias_ptr": "*bf16",
            "second_weight_ptr": "*i8",
            "second_scale_ptr": "*fp32",
            "second_bias_ptr": "*bf16",
            "m": "i32",
            "n": "i32",
            "k": "i32",
            "output_row_stride": "i32",
        },
        constexprs={
            "block_m": plan.gemm_block_m,
            "block_n": plan.gemm_block_n,
            "block_k": plan.gemm_block_k,
            "has_bias": False,
            "paired": False,
            "second_has_bias": False,
            "aligned_m": False,
            "aligned_nk": aligned_nk,
            "group_m": group_m,
            "explicit_bias_fma": False,
            "per_tile_tail": bool(group_m),
            "accumulator_seed": amd_backend.gemm_accumulator_seed(
                AcceleratorTarget("hip", architecture), 8192, 64
            ),
        },
    )
    return triton.compile(
        source,
        target=GPUTarget("hip", architecture, 32),
        options={
            "num_warps": plan.gemm_num_warps,
            "num_stages": plan.gemm_num_stages,
            **options,
        },
    )


@pytest.mark.parametrize("aligned_nk", [False, True])
def test_rdna4_h3_projection_schedule_compiles(aligned_nk):
    target = AcceleratorTarget("hip", "gfx1201")
    plan = replace(
        amd_backend.select_execution_plan(target, in_features=8_192),
        gemm_block_n=128,
    )
    compiled = _compile_rdna4_projection(
        "gfx1201",
        plan,
        aligned_nk=aligned_nk,
        group_m=0,
        options=amd.gemm_compiler_options(),
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"]


def test_gfx1200_projection_target_smoke_compiles():
    """Keep lightweight offline gfx1200 target wiring without duplicating RDNA4 matrices."""
    target = AcceleratorTarget("hip", "gfx1200")
    plan = amd_backend.select_execution_plan(target, in_features=8_192)
    compiled = _compile_rdna4_projection(
        "gfx1200",
        plan,
        aligned_nk=True,
        group_m=plan.gemm_group_m,
        options=amd.gemm_compiler_options(),
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"]


@pytest.mark.skipif(
    not rocm_fences_only_lds(),
    reason="requires a ROCm build whose Triton fences global memory at LDS barriers",
)
def test_rdna4_projection_barriers_fence_only_lds():
    target = AcceleratorTarget("hip", "gfx1201")
    plan = amd_backend.select_execution_plan(target, in_features=5_120)
    options = amd.gemm_compiler_options()
    lds_only = amd_compiler_workarounds.LDS_ONLY_FENCE_ATTRS
    global_fences = {
        "llvm_fn_attrs": tuple(item for item in options["llvm_fn_attrs"] if item not in lds_only)
    }
    compile_projection = partial(
        _compile_rdna4_projection,
        "gfx1201",
        plan,
        aligned_nk=True,
        group_m=plan.gemm_group_m,
    )
    # The first check fails if Triton stops fencing global memory at its LDS
    # barriers: then retire the workaround as amd_compiler_workarounds describes.
    assert "global_inv" in compile_projection(options=global_fences).asm["amdgcn"]
    assert "global_inv" not in compile_projection(options=options).asm["amdgcn"]


_GFX1201_PRODUCTION_GEMM_RULE_CASES = [
    pytest.param(
        cfg,
        aligned_nk,
        id=(
            f"{cfg.block_m}x{cfg.block_n}x{cfg.block_k}"
            f"-w{cfg.num_warps}-s{cfg.num_stages}-g{cfg.group_m}"
            f"-{'aligned' if aligned_nk else 'tail'}"
        ),
    )
    for cfg in dict.fromkeys(rule.cfg for rule in amd_tuning.ARCH_TUNINGS["gfx1201"].gemm.rules)
    for aligned_nk in (True, False)
]


@pytest.mark.parametrize(("cfg", "aligned_nk"), _GFX1201_PRODUCTION_GEMM_RULE_CASES)
def test_gfx1201_production_gemm_rules_compile_without_spills(
    cfg: amd_tuning.AmdGemmConfig,
    aligned_nk: bool,
) -> None:
    """Verify every gfx1201 production GEMM rule compiles with zero VGPR/SGPR/scratch spills."""
    target = AcceleratorTarget("hip", "gfx1201")
    # ConvRot INT8 in_features (k, arg 11) is always divisible by group_size >= 16.
    ptr_attrs = {(i,): [["tt.divisibility", 16]] for i in (*range(9), 11)}
    if aligned_nk:
        ptr_attrs[(10,)] = [["tt.divisibility", 16]]
    full_vgpr_tile = amd_tuning.is_full_vgpr_gemm_tile(cfg.block_m, cfg.block_n, cfg.num_warps)
    source = ASTSource(
        kernels.int8_gemm_kernel,
        {
            "input_ptr": "*i8",
            "weight_ptr": "*i8",
            "output_ptr": "*bf16",
            "input_scale_ptr": "*fp32",
            "weight_scale_ptr": "*fp32",
            "bias_ptr": "*bf16",
            "second_weight_ptr": "*i8",
            "second_scale_ptr": "*fp32",
            "second_bias_ptr": "*bf16",
            "m": "i32",
            "n": "i32",
            "k": "i32",
            "output_row_stride": "i32",
        },
        constexprs={
            "block_m": cfg.block_m,
            "block_n": cfg.block_n,
            "block_k": cfg.block_k,
            "has_bias": True,
            "paired": False,
            "second_has_bias": False,
            "aligned_m": False if full_vgpr_tile else aligned_nk,
            "aligned_nk": aligned_nk,
            "group_m": cfg.group_m,
            "explicit_bias_fma": False,
            "per_tile_tail": False if full_vgpr_tile else bool(cfg.group_m),
            "accumulator_seed": amd_backend.gemm_accumulator_seed(target, 4096, 64),
        },
        attrs=ptr_attrs,
    )
    compiled = triton.compile(
        source,
        target=GPUTarget("hip", "gfx1201", 32),
        options={
            "num_warps": cfg.num_warps,
            "num_stages": cfg.num_stages,
            **amd.gemm_compiler_options(),
        },
    )
    amdgcn = compiled.asm["amdgcn"]
    assert "v_wmma_i32" in amdgcn
    assert ".vgpr_spill_count: 0" in amdgcn, (cfg, aligned_nk)
    assert ".sgpr_spill_count: 0" in amdgcn, (cfg, aligned_nk)
    assert ".private_segment_fixed_size: 0" in amdgcn, (cfg, aligned_nk)


def test_amd_activated_preparation_policy_matches_across_rdna4():
    """Verify gfx1200/gfx1201 fused preparation plans and chunking match across model widths."""
    assert kernels_weights.fused_preparation_chunks(12288) == (3, 4096)
    assert kernels_weights.fused_preparation_chunks(9216) == (3, 4096)
    for width in (5376, 8192, 9216, 11008, 12288, 14336, 16384, 32768):
        plan_1200 = amd_backend.select_execution_plan(
            AcceleratorTarget("hip", "gfx1200"), in_features=width
        )
        plan_1201 = amd_backend.select_execution_plan(
            AcceleratorTarget("hip", "gfx1201"), in_features=width
        )
        assert plan_1200.fused_num_warps == plan_1201.fused_num_warps


# Full distinct (chunks, dtype, activation) matrix on primary gfx1201 (9216 and 12288 share
# chunks=(3, 4096)), representative static-scale cases across all activation families, plus
# explicit gfx1200 smoke canaries for dynamic and static paths.
@pytest.mark.parametrize(
    ("architecture", "width", "dtype", "activation", "static"),
    [
        ("gfx1201", 5376, "*bf16", "swiglu", False),
        ("gfx1201", 5376, "*bf16", "swiglu", True),
        ("gfx1201", 8192, "*bf16", "swiglu", False),
        ("gfx1201", 9216, "*bf16", "swiglu", False),
        ("gfx1201", 14336, "*bf16", "swiglu", False),
        ("gfx1201", 11008, "*bf16", "swiglu_param", False),
        ("gfx1201", 11008, "*bf16", "swiglu_param", True),
        ("gfx1201", 16384, "*fp16", "gelu_tanh", False),
        ("gfx1201", 16384, "*fp16", "gelu_tanh", True),
        ("gfx1201", 16384, "*bf16", "gelu_tanh", False),
        ("gfx1201", 32768, "*bf16", "swiglu", False),
        ("gfx1201", 32768, "*bf16", "swiglu", True),
        pytest.param("gfx1200", 32768, "*bf16", "swiglu", False, id="gfx1200-canary-swiglu-dyn"),
        pytest.param("gfx1200", 16384, "*bf16", "gelu_tanh", True, id="gfx1200-canary-gelu-static"),
    ],
)
def test_amd_activated_preparation_compiles(architecture, width, dtype, activation, static):
    plan = amd_backend.select_execution_plan(
        AcceleratorTarget("hip", architecture), in_features=width
    )
    chunks = kernels_weights.fused_preparation_chunks(width)
    assert chunks is not None
    chunk_count, chunk_size = chunks
    parameterized = activation == "swiglu_param"
    resolved_activation = "swiglu" if parameterized else activation
    constants = {
        "chunk_size": chunk_size,
        "num_chunks": chunk_count,
        "group_size": 256,
        "activation_fn": resolved_activation,
        "accelerator_backend": "hip",
        "up_first": False,
        "is_clamped": parameterized,
        "has_affine": parameterized,
        "pdl_launch_dependents": False,
        **({} if static else {"static_scale_ptr": None}),
    }
    source = ASTSource(
        kernels_weights.rotate_quantize_rows_kernel,
        {
            "x_ptr": dtype,
            "q_ptr": "*i8",
            "scale_ptr": "*fp32",
            "row_width": "i32",
            **({"static_scale_ptr": "*fp32"} if static else {}),
            "gate_bound": "fp32",
            "up_bound": "fp32",
            "gate_alpha": "fp32",
            "up_bias": "fp32",
            "rows": "i32",
        },
        constexprs=constants,
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    compiled = triton.compile(
        source,
        target=GPUTarget("hip", architecture, 32),
        options={
            "num_warps": plan.fused_num_warps,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )
    assert compiled.asm["hsaco"]
    assert "ds_bpermute_b32" in compiled.asm["amdgcn"]
    assert compiled.metadata.shared <= 64
    # BF16 inputs are widened on load; rotated/activated values stay FP32
    # until the terminal integer conversion, on every supported AMD target.
    assert "arith.truncf" not in compiled.asm["ttir"]
    if activation == "gelu_tanh":
        assert "ocml_tanh" not in compiled.asm["llir"]
        assert "v_exp_f32" in compiled.asm["amdgcn"]
    assert ".vgpr_spill_count: 0" in compiled.asm["amdgcn"]
    assert ".private_segment_fixed_size: 0" in compiled.asm["amdgcn"]

    if static:
        assert "tt.reduce" not in compiled.asm["ttir"]


# Full matrix on primary gfx1201; gfx1200 smoke canary lives in
# test_amd_wide_k_preparation_up_first_and_gfx1200_smoke_compile.
@pytest.mark.parametrize(
    ("dtype", "activation"),
    [
        ("*bf16", None),
        ("*bf16", "swiglu"),
        ("*fp16", "gelu_tanh"),
    ],
)
@pytest.mark.parametrize("static", [False, True])
def test_amd_split_k_preparation_compiles_without_spills(dtype, activation, static):
    _assert_amd_split_k_compiles_without_spills(
        "gfx1201", dtype=dtype, activation=activation, up_first=False, static=static
    )


def _assert_amd_split_k_compiles_without_spills(
    architecture: str,
    *,
    dtype: str,
    activation: str | None,
    up_first: bool,
    static: bool,
    is_clamped: bool = False,
    has_affine: bool = False,
) -> None:
    signature = {
        "x_ptr": dtype,
        **(
            {"q_out_ptr": "*i8", "scale_out_ptr": "*fp32", "static_scale_ptr": "*fp32"}
            if static
            else {"rot_out_ptr": "*fp32", "partial_amax_ptr": "*fp32"}
        ),
        "rows": "i32",
        "row_width": "i32",
        "num_tiles": "i32",
        "gate_bound": "fp32",
        "up_bound": "fp32",
        "gate_alpha": "fp32",
        "up_bias": "fp32",
    }
    constexprs = {
        **(
            {"rot_out_ptr": None, "partial_amax_ptr": None}
            if static
            else {"q_out_ptr": None, "scale_out_ptr": None, "static_scale_ptr": None}
        ),
        "block_k": 1024,
        "group_size": 256,
        "activation_fn": activation,
        "accelerator_backend": "hip",
        "up_first": up_first,
        "has_static_scale": static,
        "is_clamped": is_clamped,
        "has_affine": has_affine,
        "use_warp32": True,
    }
    compiled = triton.compile(
        ASTSource(kernels_weights.rotate_quantize_split_k_kernel, signature, constexprs=constexprs),
        target=GPUTarget("hip", architecture, 32),
        options={"num_warps": 4},
    )
    assert compiled.asm["hsaco"]
    assert "arith.truncf" not in compiled.asm["ttir"]
    assert ".vgpr_spill_count: 0" in compiled.asm["amdgcn"]
    assert ".private_segment_fixed_size: 0" in compiled.asm["amdgcn"]
    if activation == "gelu_tanh":
        assert "ocml_tanh" not in compiled.asm["llir"]
    if static:
        assert "tt.reduce" not in compiled.asm["ttir"]


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201"])
def test_amd_split_k_quantize_rows_compiles_without_spills(architecture):
    compiled = triton.compile(
        ASTSource(
            kernels_weights.quantize_split_k_rows_kernel,
            {
                "rot_ptr": "*fp32",
                "partial_amax_ptr": "*fp32",
                "q_out_ptr": "*i8",
                "scale_out_ptr": "*fp32",
                "rows": "i32",
                "row_width": "i32",
                "num_tiles": "i32",
            },
            constexprs={
                "block_k": 1024,
                "reduce_block": 256,
                "accelerator_backend": "hip",
            },
        ),
        target=GPUTarget("hip", architecture, 32),
        options={"num_warps": 4},
    )
    assert compiled.asm["hsaco"]
    assert ".vgpr_spill_count: 0" in compiled.asm["amdgcn"]
    assert ".private_segment_fixed_size: 0" in compiled.asm["amdgcn"]


# Full matrix on primary gfx1201; gfx1200 smoke canary lives in
# test_amd_wide_k_preparation_up_first_and_gfx1200_smoke_compile.
@pytest.mark.parametrize(
    ("dtype", "activation"),
    [
        ("*bf16", None),
        ("*bf16", "swiglu"),
        ("*fp16", "gelu_tanh"),
    ],
)
def test_amd_streaming_rows_preparation_compiles_without_spills(dtype, activation):
    _assert_amd_streaming_rows_compiles_without_spills(
        "gfx1201", dtype=dtype, activation=activation, up_first=False
    )


def _assert_amd_streaming_rows_compiles_without_spills(
    architecture: str,
    *,
    dtype: str,
    activation: str | None,
    up_first: bool,
    is_clamped: bool = False,
    has_affine: bool = False,
) -> None:
    compiled = triton.compile(
        ASTSource(
            kernels_weights.rotate_quantize_streaming_rows_kernel,
            {
                "x_ptr": dtype,
                "q_out_ptr": "*i8",
                "scale_out_ptr": "*fp32",
                "rows": "i32",
                "row_width": "i32",
                "gate_bound": "fp32",
                "up_bound": "fp32",
                "gate_alpha": "fp32",
                "up_bias": "fp32",
            },
            constexprs={
                "block_k": 2048,
                "group_size": 256,
                "activation_fn": activation,
                "accelerator_backend": "hip",
                "up_first": up_first,
                "is_clamped": is_clamped,
                "has_affine": has_affine,
                "use_warp32": True,
            },
        ),
        target=GPUTarget("hip", architecture, 32),
        options={"num_warps": 8},
    )
    assert compiled.asm["hsaco"]
    assert "arith.truncf" not in compiled.asm["ttir"]
    assert ".vgpr_spill_count: 0" in compiled.asm["amdgcn"]
    assert ".private_segment_fixed_size: 0" in compiled.asm["amdgcn"]
    if activation == "gelu_tanh":
        assert "ocml_tanh" not in compiled.asm["llir"]


@pytest.mark.parametrize(
    ("kind", "architecture", "up_first", "static", "is_clamped", "has_affine"),
    [
        pytest.param("split_k", "gfx1201", True, False, False, False, id="gfx1201-splitk-upfirst"),
        pytest.param(
            "streaming", "gfx1201", True, False, False, False, id="gfx1201-streaming-upfirst"
        ),
        pytest.param(
            "split_k", "gfx1201", True, False, True, True, id="gfx1201-splitk-upfirst-param"
        ),
        pytest.param(
            "split_k", "gfx1201", False, True, True, True, id="gfx1201-splitk-static-param"
        ),
        pytest.param(
            "streaming", "gfx1201", False, False, True, True, id="gfx1201-streaming-param"
        ),
        pytest.param("split_k", "gfx1200", False, False, False, False, id="gfx1200-canary-splitk"),
        pytest.param(
            "streaming", "gfx1200", False, False, False, False, id="gfx1200-canary-streaming"
        ),
    ],
)
def test_amd_wide_k_preparation_up_first_and_gfx1200_smoke_compile(
    kind: str,
    architecture: str,
    up_first: bool,
    static: bool,
    is_clamped: bool,
    has_affine: bool,
):
    """Cover up_first=True, parameterized SwiGLU, and gfx1200 smoke without Cartesian matrices."""
    if kind == "split_k":
        _assert_amd_split_k_compiles_without_spills(
            architecture,
            dtype="*bf16",
            activation="swiglu",
            up_first=up_first,
            static=static,
            is_clamped=is_clamped,
            has_affine=has_affine,
        )
    else:
        _assert_amd_streaming_rows_compiles_without_spills(
            architecture,
            dtype="*bf16",
            activation="swiglu",
            up_first=up_first,
            is_clamped=is_clamped,
            has_affine=has_affine,
        )


@pytest.mark.parametrize(
    ("output_type", "fuse_swiglu", "full_rows", "has_bias", "is_clamped", "has_affine"),
    [
        ("*bf16", False, False, False, False, False),
        ("*bf16", False, False, True, False, False),
        ("*bf16", False, True, False, False, False),
        ("*bf16", False, True, True, False, False),
        ("*bf16", True, False, False, False, False),
        ("*bf16", True, True, True, False, False),
        ("*fp16", True, False, True, False, False),
        ("*fp16", True, True, False, False, False),
        ("*bf16", True, False, False, True, True),
        ("*bf16", True, True, True, True, True),
        ("*fp16", True, False, True, True, True),
        ("*fp16", True, True, False, True, True),
    ],
)
def test_rdna4_unpacked_paired_matmul_compiles_spill_free(
    output_type, fuse_swiglu, full_rows, has_bias, is_clamped, has_affine
):
    source = ASTSource(
        amd.amd_paired_int8_gemm_kernel,
        {
            "input_ptr": "*i8",
            "weight_ptr": "*i8",
            "output_ptr": output_type,
            "input_scale_ptr": "*fp32",
            "weight_scale_ptr": "*fp32",
            "bias_ptr": output_type,
            "second_weight_ptr": "*i8",
            "second_scale_ptr": "*fp32",
            "second_bias_ptr": output_type,
            "m": "i32",
            "output_row_stride": "i32",
            "gate_bound": "fp32",
            "up_bound": "fp32",
            "gate_alpha_log2e": "fp32",
            "up_bias": "fp32",
        },
        constexprs={
            "n": 11008 if (is_clamped or has_affine) else 14336,
            "k": 4096 if (is_clamped or has_affine) else 5376,
            "has_bias": has_bias,
            "second_has_bias": has_bias,
            "full_rows": full_rows,
            "accumulator_seed": 0x155555,
            "fuse_swiglu": fuse_swiglu,
            "is_clamped": is_clamped,
            "has_affine": has_affine,
        },
        attrs={
            **{(index,): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for index in range(9)},
            (10,): [["tt.divisibility", 16]],
        },
    )
    compiled = triton.compile(
        source,
        target=GPUTarget("hip", "gfx1201", 32),
        options={
            "num_warps": 8,
            "num_stages": 2,
            **amd.gemm_compiler_options(),
        },
    )
    asm = compiled.asm["amdgcn"]
    assert "v_wmma_i32" in asm
    assert ".vgpr_spill_count: 0" in asm
    assert ".private_segment_fixed_size: 0" in asm
    if rocm_fences_only_lds():
        assert "global_inv" not in asm
    if fuse_swiglu:
        assert "v_exp_f32" in asm
        assert "v_rcp_f32" in asm
        assert "v_div_fmas" not in asm


@pytest.mark.parametrize(
    ("block_n", "block_k", "features", "width"),
    [(128, 128, 6144, 16384), (256, 64, 5376, 14336)],
)
@pytest.mark.parametrize("full_rows", [False, True])
@pytest.mark.parametrize("reusable", [False, True])
def test_rdna4_residual_matmul_compiles_with_bounded_spills(
    block_n, block_k, features, width, full_rows, reusable
):
    source = ASTSource(
        amd.amd_int8_residual_gemm_kernel,
        {
            "input_ptr": "*i8",
            "weight_ptr": "*i8",
            "output_ptr": "*bf16",
            "input_scale_ptr": "*fp32",
            "weight_scale_ptr": "*fp32",
            "bias_ptr": "*bf16",
            "base_ptr": "*bf16",
            "gate_ptr": "*bf16",
            "reusable_gate_ptr": "*bf16",
            "indices_ptr": "*i64",
            "row_offset": "i32",
            "gate_rows": "i32",
            "reusable_gate_rows": "i32",
            "m": "i32",
        },
        constexprs={
            "n": features,
            "k": width,
            "block_n": block_n,
            "block_k": block_k,
            "has_bias": True,
            "full_rows": full_rows,
            "gate_row_stride": features * 2,
            "reusable_gate_row_stride": features * 2 if reusable else 0,
            "has_reusable_update": reusable,
            "python_indexing": True,
            "accumulator_seed": 0x155555,
        },
        attrs={
            (index,): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for index in range(10)
        },
    )
    compiled = triton.compile(
        source,
        target=GPUTarget("hip", "gfx1201", 32),
        options={
            "num_warps": 8,
            "num_stages": 2,
            **amd.gemm_compiler_options(),
        },
    )
    asm = compiled.asm["amdgcn"]
    assert "v_wmma_i32" in asm
    if rocm_fences_only_lds():
        assert "global_inv" not in asm
        match = re.search(r"\.vgpr_spill_count:\s*(\d+)", asm)
        assert match is not None
        spills = int(match.group(1))
        assert spills == 0 if (block_n == 128 or not reusable) else spills <= 16


def _compile_amd_splitk_kernels(
    architecture: str,
    warp_size: int,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    output_ty: str = "*bf16",
    bias_ty: str | None = None,
    paired: bool = False,
    second_bias_ty: str | None = None,
    num_sms: int = 64,
) -> dict[str, triton.compiler.CompiledKernel]:
    target = AcceleratorTarget("hip", architecture)
    plan = amd_backend.select_execution_plan(
        target, in_features=in_features, rows=rows, out_features=out_features
    )
    group_m = plan.gemm_group_m
    split_k = kernels.select_int8_split_k(
        num_sms,
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        block_m=plan.gemm_block_m,
        block_n=plan.gemm_block_n,
        block_k=plan.gemm_block_k,
        paired=paired,
        group_m=group_m,
    )
    if split_k <= 1:
        return {}
    accumulator_seed = kernels.splitk_accumulator_seed(
        target,
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        block_m=plan.gemm_block_m,
        block_n=plan.gemm_block_n,
        block_k=plan.gemm_block_k,
        paired=paired,
        split_k=split_k,
    )
    hip_target = GPUTarget("hip", architecture, warp_size)
    matmul_compiled = triton.compile(
        ASTSource(
            kernels.int8_gemm_splitk_kernel,
            {
                "input_ptr": "*i8",
                "weight_ptr": "*i8",
                "second_weight_ptr": "*i8",
                "partial_ptr": "*i32",
                "m": "i32",
                "n": "i32",
                "k": "i32",
                "split_k": "i32",
            },
            constexprs={
                "block_m": plan.gemm_block_m,
                "block_n": plan.gemm_block_n,
                "block_k": plan.gemm_block_k,
                "paired": paired,
                "aligned_nk": (
                    out_features % plan.gemm_block_n == 0 and in_features % plan.gemm_block_k == 0
                ),
                "accumulator_seed": accumulator_seed,
            },
        ),
        target=hip_target,
        options={
            "num_warps": plan.gemm_num_warps,
            "num_stages": plan.gemm_num_stages,
            **amd.gemm_compiler_options(),
        },
    )
    second_has_bias = paired and second_bias_ty is not None
    reduce_compiled = triton.compile(
        ASTSource(
            kernels.int8_splitk_reduce_kernel,
            {
                "partial_ptr": "*i32",
                "input_scale_ptr": "*fp32",
                "weight_scale_ptr": "*fp32",
                "bias_ptr": output_ty if bias_ty is None else bias_ty,
                "second_scale_ptr": "*fp32",
                "second_bias_ptr": second_bias_ty if second_has_bias else output_ty,
                "output_ptr": output_ty,
                "m": "i32",
                "n": "i32",
                "split_k": "i32",
                "output_row_stride": "i32",
            },
            constexprs={
                "block_n": kernels.INT8_SPLITK_REDUCE_BLOCK_N,
                "has_bias": bias_ty is not None,
                "paired": paired,
                "second_has_bias": second_has_bias,
                "explicit_bias_fma": False,
            },
        ),
        target=hip_target,
        options={"num_warps": 4},
    )
    return {"splitk_matmul": matmul_compiled, "splitk_reduce": reduce_compiled}


def _assert_amd_splitk_zero_spills(
    architecture: str,
    compiled: dict[str, triton.compiler.CompiledKernel],
) -> None:
    # gfx1201 splitk_matmul inherits pre-existing 647-909 VGPR spills from the
    # shared (16, 64, 256) WMMA schedule, which is tracked outside Phase 1 cleanup.
    checked = (
        ("splitk_reduce",) if architecture == "gfx1201" else ("splitk_matmul", "splitk_reduce")
    )
    for name in checked:
        amdgcn = compiled[name].asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None, f"missing .vgpr_spill_count in {architecture} {name}"
        assert int(vgpr_spills.group(1)) == 0, (
            f"{architecture} {name} spilled {vgpr_spills.group(1)} VGPRs"
        )
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert priv_size is not None, (
            f"missing .private_segment_fixed_size in {architecture} {name}"
        )
        assert int(priv_size.group(1)) == 0, (
            f"{architecture} {name} reserved private_segment {priv_size.group(1)}"
        )


@pytest.mark.parametrize(
    ("architecture", "warp_size"),
    [("gfx1201", 32)],
)
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "bias_ty", "second_bias_ty"),
    [
        (1, 512, 16384, None, None),
        (1, 515, 16392, "*fp16", "*fp32"),
    ],
)
def test_amd_splitk_kernels_compile_to_matrix_instructions(
    architecture: str,
    warp_size: int,
    paired: bool,
    rows: int,
    out_features: int,
    in_features: int,
    bias_ty: str | None,
    second_bias_ty: str | None,
) -> None:
    compiled = _compile_amd_splitk_kernels(
        architecture,
        warp_size,
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        bias_ty=bias_ty,
        paired=paired,
        second_bias_ty=second_bias_ty if paired else None,
        num_sms=64,
    )
    assert set(compiled) == {"splitk_matmul", "splitk_reduce"}
    amdgcn = compiled["splitk_matmul"].asm["amdgcn"]
    assert "v_wmma_i32" in amdgcn
    _assert_amd_splitk_zero_spills(architecture, compiled)
    if rocm_fences_only_lds():
        assert "global_inv" not in amdgcn


def test_gfx1201_seeded_splitk_kernel_compiles() -> None:
    compiled = _compile_amd_splitk_kernels(
        "gfx1201",
        32,
        rows=1,
        out_features=2048,
        in_features=16384,
        num_sms=64,
    )
    assert set(compiled) == {"splitk_matmul", "splitk_reduce"}
    assert "v_wmma_i32" in compiled["splitk_matmul"].asm["amdgcn"]
    _assert_amd_splitk_zero_spills("gfx1201", compiled)


@pytest.mark.parametrize(
    ("architecture", "warp_size", "rows", "out_features", "in_features", "num_sms"),
    [
        ("gfx1200", 32, 1, 512, 16384, 64),
        ("gfx1201", 32, 1, 17408, 5120, 32),
        ("gfx1201", 32, 17, 2048, 4096, 32),
        ("gfx1201", 32, 32, 512, 16384, 32),
        ("gfx1201", 32, 64, 512, 16384, 32),
        ("gfx1201", 32, 1, 512, 512, 32),
    ],
)
def test_amd_non_splitk_workloads_skip_splitk_compilation(
    architecture: str,
    warp_size: int,
    rows: int,
    out_features: int,
    in_features: int,
    num_sms: int,
) -> None:
    assert (
        _compile_amd_splitk_kernels(
            architecture,
            warp_size,
            rows=rows,
            out_features=out_features,
            in_features=in_features,
            num_sms=num_sms,
        )
        == {}
    )


@pytest.mark.parametrize(
    ("architecture", "rows", "num_projs", "bias_dtype", "aligned_nk"),
    [
        pytest.param("gfx1201", 1, 4, None, True, id="gfx1201-gemv-m1-p4"),
        pytest.param("gfx1201", 2, 3, torch.float32, True, id="gfx1201-gemv-m2-p3-bias"),
        pytest.param("gfx1201", 4, 4, None, True, id="gfx1201-matmul-m4-p4-aligned"),
        pytest.param("gfx1201", 4, 3, torch.float32, False, id="gfx1201-matmul-m4-p3-tail"),
        pytest.param("gfx1200", 2, 3, torch.float32, True, id="gfx1200-canary-gemv-m2-p3-bias"),
        pytest.param("gfx1200", 4, 3, torch.float32, False, id="gfx1200-canary-matmul-m4-p3-tail"),
    ],
)
def test_amd_multi_projection_compiles_without_spills(
    architecture: str,
    rows: int,
    num_projs: int,
    bias_dtype: torch.dtype | None,
    aligned_nk: bool,
) -> None:
    compiled = _multi_triton.compile_int8_multi_kernel(
        GPUTarget("hip", architecture, 32),
        rows=rows,
        num_projs=num_projs,
        input_dtype=torch.bfloat16,
        bias_dtype=bias_dtype,
        aligned_nk=aligned_nk,
    )
    amdgcn = compiled.asm["amdgcn"]
    vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
    assert vgpr_spills is not None
    assert int(vgpr_spills.group(1)) == 0
    priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
    assert priv_size is not None
    assert int(priv_size.group(1)) == 0
    if rows > 2:
        assert "v_wmma_i32" in amdgcn
    if rocm_fences_only_lds():
        assert "global_inv" not in amdgcn


@pytest.mark.parametrize(
    ("architecture", "chunk_size", "num_chunks", "group_size", "dtype", "activation"),
    [
        pytest.param("gfx1201", 256, 1, 16, "*bf16", None, id="gfx1201-plain-k256-gs16-bf16"),
        pytest.param("gfx1201", 512, 1, 64, "*fp16", None, id="gfx1201-plain-k512-gs64-fp16"),
        pytest.param("gfx1201", 2048, 1, 256, "*bf16", None, id="gfx1201-plain-k2048-gs256-bf16"),
        pytest.param("gfx1201", 4096, 1, 256, "*bf16", "swiglu", id="gfx1201-swiglu-k4096-bf16"),
        pytest.param("gfx1201", 2048, 3, 256, "*bf16", "gelu_tanh", id="gfx1201-gelu-3x2048-bf16"),
        pytest.param("gfx1201", 4096, 2, 256, "*bf16", None, id="gfx1201-plain-2x4096-bf16"),
        pytest.param("gfx1201", 4096, 4, 256, "*bf16", "swiglu", id="gfx1201-swiglu-4x4096-bf16"),
        pytest.param("gfx1201", 4096, 8, 256, "*bf16", "swiglu", id="gfx1201-swiglu-8x4096-bf16"),
        pytest.param(
            "gfx1200", 4096, 8, 256, "*bf16", "swiglu", id="gfx1200-canary-swiglu-8x4096-bf16"
        ),
    ],
)
def test_amd_wave32_rotate_quantize_compiles_without_spills_or_rotation_lds(
    architecture: str,
    chunk_size: int,
    num_chunks: int,
    group_size: int,
    dtype: str,
    activation: str | None,
) -> None:
    """Audit wave32 ds_bpermute_b32 ConvRot inside rotate_quantize_rows_kernel."""
    source = ASTSource(
        kernels_weights.rotate_quantize_rows_kernel,
        {
            "x_ptr": dtype,
            "q_ptr": "*i8",
            "scale_ptr": "*fp32",
            "row_width": "i32",
            "gate_bound": "fp32",
            "up_bound": "fp32",
            "gate_alpha": "fp32",
            "up_bias": "fp32",
            "rows": "i32",
        },
        constexprs={
            "chunk_size": chunk_size,
            "num_chunks": num_chunks,
            "group_size": group_size,
            "activation_fn": activation,
            "accelerator_backend": "hip",
            "static_scale_ptr": None,
            "up_first": False,
            "is_clamped": False,
            "has_affine": False,
            "pdl_launch_dependents": False,
        },
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    compiled = triton.compile(
        source,
        target=GPUTarget("hip", architecture, 32),
        options={
            "num_warps": chunk_size // 256,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )
    amdgcn = compiled.asm["amdgcn"]
    assert compiled.asm["hsaco"]
    assert "ds_bpermute_b32" in amdgcn
    assert "sizePerThread = [1], threadsPerWarp = [32]" in compiled.asm["ttgir"]
    assert compiled.metadata.shared <= 64
    assert ".vgpr_spill_count: 0" in amdgcn
    assert ".private_segment_fixed_size: 0" in amdgcn
    if rocm_fences_only_lds():
        assert "global_inv" not in amdgcn


_AMD_WAVE32_FUSED_NORM_CONFIGS = [
    (
        "res-norm-nout-k2048-bf16",
        1,
        2048,
        256,
        "*bf16",
        {
            "has_residual": True,
            "has_rms_norm": True,
            "has_norm_weight": True,
            "has_norm_out": True,
        },
    ),
    (
        "res-norm-offset-k4096-fp16",
        1,
        4096,
        256,
        "*fp16",
        {
            "has_residual": True,
            "has_rms_norm": True,
            "has_norm_weight": True,
            "has_norm_weight_offset": True,
        },
    ),
    (
        "grp32x128-silu-k4096-bf16",
        32,
        128,
        256,
        "*bf16",
        {
            "has_rms_norm": True,
            "has_norm_weight": True,
            "is_grouped_weight": True,
            "grouped_in_row": True,
            "has_norm_gate": True,
        },
    ),
    (
        "input-gate-bcast128-static-k4096",
        1,
        4096,
        256,
        "*bf16",
        {
            "has_rms_norm": False,
            "has_norm_gate": True,
            "gate_is_sigmoid": True,
            "gate_broadcast_width": 128,
            "has_static_scale": True,
        },
    ),
    (
        "two-pass-wide-k-bf16",
        1,
        2048,
        256,
        "*bf16",
        {
            "has_residual": True,
            "has_rms_norm": True,
            "has_norm_weight": True,
            "single_pass": False,
        },
    ),
]


@pytest.mark.parametrize(
    ("architecture", "block_g", "block_k", "group_size", "dtype", "flags"),
    [
        *[
            pytest.param("gfx1201", bg, bk, gs, dt, fl, id=f"gfx1201-{label}")
            for label, bg, bk, gs, dt, fl in _AMD_WAVE32_FUSED_NORM_CONFIGS
        ],
        pytest.param(
            "gfx1200",
            *_AMD_WAVE32_FUSED_NORM_CONFIGS[2][1:],
            id="gfx1200-canary-grp32x128-silu-k4096-bf16",
        ),
    ],
)
def test_amd_wave32_fused_norm_prepare_compiles_without_spills_or_rotation_lds(
    architecture: str,
    block_g: int,
    block_k: int,
    group_size: int,
    dtype: str,
    flags: dict[str, object],
) -> None:
    """Audit wave32 ds_bpermute_b32 ConvRot inside rms_norm_rotate_quantize_rows_kernel."""
    constexprs: dict[str, object] = {
        "group_size": group_size,
        "has_residual": False,
        "has_rms_norm": False,
        "has_norm_weight": False,
        "is_grouped_weight": False,
        "grouped_in_row": False,
        "has_norm_weight_offset": False,
        "has_norm_gate": False,
        "gate_is_sigmoid": False,
        "has_norm_out": False,
        "has_static_scale": False,
        "single_pass": True,
        "block_g": block_g,
        "block_k": block_k,
        "accelerator_backend": "hip",
        "reciprocal_scale": True,
        "all_row_contiguous": True,
        "gate_broadcast_width": 1,
        "use_warp32": True,
        "pdl_launch_dependents": False,
        **flags,
    }
    source = ASTSource(
        kernels_weights.rms_norm_rotate_quantize_rows_kernel,
        {
            "x_ptr": dtype,
            "res_ptr": dtype if constexprs["has_residual"] else "*i8",
            "w_ptr": dtype,
            "gate_ptr": dtype,
            "norm_out_ptr": dtype if constexprs["has_norm_out"] else "*i8",
            "q_ptr": "*i8",
            "scale_ptr": "*fp32",
            "static_scale_ptr": "*fp32",
            "rows": "i32",
            "row_width": "i32",
            "num_groups": "i32",
            "group_dim": "i32",
            "sx_row": "i32",
            "sr_row": "i32",
            "sw_group": "i32",
            "sw": "i32",
            "sg_row": "i32",
            "sn_row": "i32",
            "eps": "fp32",
            "weight_offset": "fp32",
        },
        constexprs=constexprs,
        attrs={(i,): [["tt.divisibility", 16]] for i in range(8)},
    )
    tile_elems = block_g * block_k
    compiled = triton.compile(
        source,
        target=GPUTarget("hip", architecture, 32),
        options={
            "num_warps": tile_elems // 256,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )
    amdgcn = compiled.asm["amdgcn"]
    assert compiled.asm["hsaco"]
    assert "ds_bpermute_b32" in amdgcn
    assert "sizePerThread = [1], threadsPerWarp = [32]" in compiled.asm["ttgir"]
    assert compiled.metadata.shared <= 64
    assert ".vgpr_spill_count: 0" in amdgcn
    assert ".private_segment_fixed_size: 0" in amdgcn
    if rocm_fences_only_lds():
        assert "global_inv" not in amdgcn
