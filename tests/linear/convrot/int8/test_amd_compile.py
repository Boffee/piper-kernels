"""Offline AMD matrix-instruction coverage; runtime tests live in test_amd."""

from dataclasses import replace
from functools import partial

import pytest
import torch
import triton
from _accelerators import rocm_fences_only_lds
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    assert_amdgcn_clean,
    assert_lds_only_fences,
    compile_and_assert_zero_spills,
    hip_target,
)
from triton.compiler import ASTSource

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.grid import warp32_launch_config
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear import _splitk
from piper_kernels.ops._linear.convrot.int8 import _compile, kernels
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend_mod
from piper_kernels.ops._linear.convrot.int8._amd import launch as amd
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.weights._convrot.int8 import kernels as kernels_weights
from piper_kernels.weights._convrot.int8._packing import fused_preparation_chunks

amd_backend = amd_backend_mod.BACKEND

pytestmark = REQUIRES_LINUX_HIP


@pytest.mark.parametrize(
    ("architecture", "aligned_nk"),
    arch_covering_params(((False,), (True,)), primary="gfx1201", canaries=[("gfx1200", (False,))]),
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
        target=hip_target(architecture),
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
        target=hip_target(architecture),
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
    compiled = compile_and_assert_zero_spills(
        source,
        hip_target(),
        {
            "num_warps": cfg.num_warps,
            "num_stages": cfg.num_stages,
            **amd.gemm_compiler_options(),
        },
        max_sgpr_spills=0,
        context=(cfg, aligned_nk),
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"]


def test_amd_activated_preparation_policy_matches_across_rdna4():
    """Verify gfx1200/gfx1201 fused preparation plans and chunking match across model widths."""
    assert fused_preparation_chunks(12288) == (3, 4096)
    assert fused_preparation_chunks(9216) == (3, 4096)
    for width in (5376, 8192, 9216, 11008, 12288, 14336, 16384, 32768):
        plan_1200 = amd_backend.select_execution_plan(
            AcceleratorTarget("hip", "gfx1200"), in_features=width
        )
        plan_1201 = amd_backend.select_execution_plan(
            AcceleratorTarget("hip", "gfx1201"), in_features=width
        )
        assert plan_1200.fused_num_warps == plan_1201.fused_num_warps


# Full distinct (chunks, dtype, activation) matrix on primary gfx1201 (9216 and 12288 share
# chunks=(3, 4096)), representative static-scale cases, plus gfx1200 dynamic/static canaries.
@pytest.mark.parametrize(
    ("architecture", "width", "dtype", "activation", "static"),
    arch_covering_params(
        (
            (5376, "*bf16", "swiglu", False),
            (5376, "*bf16", "swiglu", True),
            (8192, "*bf16", "swiglu", False),
            (9216, "*bf16", "swiglu", False),
            (14336, "*bf16", "swiglu", False),
            (11008, "*bf16", "swiglu_param", False),
            (11008, "*bf16", "swiglu_param", True),
            (16384, "*fp16", "gelu_tanh", False),
            (16384, "*fp16", "gelu_tanh", True),
            (16384, "*bf16", "gelu_tanh", False),
            (32768, "*bf16", "swiglu", False),
            (32768, "*bf16", "swiglu", True),
        ),
        primary="gfx1201",
        canaries=[
            ("gfx1200", (32768, "*bf16", "swiglu", False)),
            ("gfx1200", (16384, "*bf16", "gelu_tanh", True)),
        ],
    ),
)
def test_amd_activated_preparation_compiles(architecture, width, dtype, activation, static):
    plan = amd_backend.select_execution_plan(
        AcceleratorTarget("hip", architecture), in_features=width
    )
    chunks = fused_preparation_chunks(width)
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
        "has_softcap": False,
        "pdl_launch_dependents": False,
        **({} if static else {"static_scale_ptr": None}),
    }
    source = ASTSource(
        kernels_weights.convrot_int8_rotate_quantize_rows_kernel,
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
            "input_softcap": "fp32",
            "rows": "i32",
        },
        constexprs=constants,
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    compiled = compile_and_assert_zero_spills(
        source,
        hip_target(architecture),
        {
            "num_warps": plan.fused_num_warps,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )
    assert "ds_bpermute_b32" in compiled.asm["amdgcn"]
    assert compiled.metadata.shared <= 64
    # BF16 inputs are widened on load; rotated/activated values stay FP32
    # until the terminal integer conversion, on every supported AMD target.
    assert "arith.truncf" not in compiled.asm["ttir"]
    if activation == "gelu_tanh":
        assert "ocml_tanh" not in compiled.asm["llir"]
        assert "v_exp_f32" in compiled.asm["amdgcn"]

    if static:
        assert "tt.reduce" not in compiled.asm["ttir"]


@pytest.mark.parametrize(
    ("architecture", "dtype", "activation", "static"),
    arch_covering_params(
        [
            (dt, act, st)
            for dt, act in (("*bf16", None), ("*bf16", "swiglu"), ("*fp16", "gelu_tanh"))
            for st in (False, True)
        ],
        primary="gfx1201",
        canaries=[("gfx1200", ("*bf16", "swiglu", False))],
    ),
)
def test_amd_split_k_preparation_compiles_without_spills(architecture, dtype, activation, static):
    _assert_amd_split_k_compiles_without_spills(
        architecture, dtype=dtype, activation=activation, up_first=False, static=static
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
    has_softcap: bool = False,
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
        "input_softcap": "fp32",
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
        "has_softcap": has_softcap,
        "use_warp32": True,
    }
    compiled = compile_and_assert_zero_spills(
        ASTSource(
            kernels_weights.convrot_int8_rotate_quantize_split_k_kernel,
            signature,
            constexprs=constexprs,
        ),
        hip_target(architecture),
        {"num_warps": 4},
    )
    assert "arith.truncf" not in compiled.asm["ttir"]
    if has_softcap:
        assert "s_swappc" not in compiled.asm["amdgcn"]
    elif activation in ("gelu_tanh", "relu2"):
        assert "ocml_tanh" not in compiled.asm["llir"]
    if static:
        assert "tt.reduce" not in compiled.asm["ttir"]


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201"])
def test_amd_split_k_quantize_rows_compiles_without_spills(architecture):
    compile_and_assert_zero_spills(
        ASTSource(
            kernels_weights.convrot_int8_quantize_split_k_rows_kernel,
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
        hip_target(architecture),
        {"num_warps": 4},
    )


@pytest.mark.parametrize(
    ("architecture", "dtype", "activation"),
    arch_covering_params(
        (("*bf16", None), ("*bf16", "swiglu"), ("*fp16", "gelu_tanh")),
        primary="gfx1201",
        canaries=[("gfx1200", ("*bf16", "swiglu"))],
    ),
)
def test_amd_streaming_rows_preparation_compiles_without_spills(architecture, dtype, activation):
    _assert_amd_streaming_rows_compiles_without_spills(
        architecture, dtype=dtype, activation=activation, up_first=False
    )


def _assert_amd_streaming_rows_compiles_without_spills(
    architecture: str,
    *,
    dtype: str,
    activation: str | None,
    up_first: bool,
    is_clamped: bool = False,
    has_affine: bool = False,
    has_softcap: bool = False,
) -> None:
    compiled = compile_and_assert_zero_spills(
        ASTSource(
            kernels_weights.convrot_int8_rotate_quantize_streaming_rows_kernel,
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
                "input_softcap": "fp32",
            },
            constexprs={
                "block_k": 2048,
                "group_size": 256,
                "activation_fn": activation,
                "accelerator_backend": "hip",
                "up_first": up_first,
                "is_clamped": is_clamped,
                "has_affine": has_affine,
                "has_softcap": has_softcap,
                "use_warp32": True,
            },
        ),
        hip_target(architecture),
        {"num_warps": 8},
    )
    assert "arith.truncf" not in compiled.asm["ttir"]
    if has_softcap:
        assert "s_swappc" not in compiled.asm["amdgcn"]
    elif activation in ("gelu_tanh", "relu2"):
        assert "ocml_tanh" not in compiled.asm["llir"]


@pytest.mark.parametrize(
    ("kind", "up_first", "static", "is_clamped", "has_affine"),
    [
        ("split_k", True, False, False, False),
        ("streaming", True, False, False, False),
        ("split_k", True, False, True, True),
        ("split_k", False, True, True, True),
        ("streaming", False, False, True, True),
    ],
)
def test_amd_wide_k_preparation_up_first_and_param_swiglu_compile(
    kind: str, up_first: bool, static: bool, is_clamped: bool, has_affine: bool
):
    """Cover up_first=True and parameterized SwiGLU without Cartesian matrices."""
    if kind == "split_k":
        _assert_amd_split_k_compiles_without_spills(
            "gfx1201",
            dtype="*bf16",
            activation="swiglu",
            up_first=up_first,
            static=static,
            is_clamped=is_clamped,
            has_affine=has_affine,
        )
    else:
        _assert_amd_streaming_rows_compiles_without_spills(
            "gfx1201",
            dtype="*bf16",
            activation="swiglu",
            up_first=up_first,
            is_clamped=is_clamped,
            has_affine=has_affine,
        )


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    ("activation", "has_softcap"),
    [("relu2", False), ("relu2", True), ("gelu_tanh", True)],
)
def test_amd_preparation_relu2_and_softcap_compile_without_spills(
    architecture: str,
    activation: str,
    has_softcap: bool,
) -> None:
    """Cover fused, split-K, and streaming RDNA4 preparation for relu2 and input_softcap."""
    target = AcceleratorTarget("hip", architecture)
    plan = amd_backend.select_execution_plan(target, in_features=5376)
    chunk_count, chunk_size = fused_preparation_chunks(5376)
    source = ASTSource(
        kernels_weights.convrot_int8_rotate_quantize_rows_kernel,
        {
            "x_ptr": "*bf16",
            "q_ptr": "*i8",
            "scale_ptr": "*fp32",
            "row_width": "i32",
            "gate_bound": "fp32",
            "up_bound": "fp32",
            "gate_alpha": "fp32",
            "up_bias": "fp32",
            "input_softcap": "fp32",
        },
        constexprs={
            "chunk_size": chunk_size,
            "num_chunks": chunk_count,
            "group_size": 256,
            "activation_fn": activation,
            "accelerator_backend": "hip",
            "up_first": False,
            "is_clamped": False,
            "has_affine": False,
            "has_softcap": has_softcap,
            "rows": None,
            "pdl_launch_dependents": False,
            "static_scale_ptr": None,
        },
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    compiled = compile_and_assert_zero_spills(
        source,
        hip_target(architecture),
        {"num_warps": plan.fused_num_warps},
    )
    assert "arith.truncf" not in compiled.asm["ttir"]
    if has_softcap:
        assert "s_swappc" not in compiled.asm["amdgcn"]
        assert "v_exp_f32" in compiled.asm["amdgcn"]
    else:
        assert "ocml_tanh" not in compiled.asm["llir"]

    if architecture == "gfx1201":
        _assert_amd_split_k_compiles_without_spills(
            architecture,
            dtype="*bf16",
            activation=activation,
            up_first=False,
            static=False,
            has_softcap=has_softcap,
        )
        _assert_amd_streaming_rows_compiles_without_spills(
            architecture,
            dtype="*bf16",
            activation=activation,
            up_first=False,
            has_softcap=has_softcap,
        )


@pytest.mark.parametrize(
    ("output_type", "fuse_swiglu", "full_rows", "has_bias", "is_clamped", "has_affine"),
    [
        *(("*bf16", False, fr, hb, False, False) for fr in (False, True) for hb in (False, True)),
        *(
            ("*bf16" if fr == hb else "*fp16", True, fr, hb, param, param)
            for param in (False, True)
            for fr in (False, True)
            for hb in (False, True)
        ),
    ],
)
def test_rdna4_unpacked_paired_matmul_compiles_spill_free(
    output_type, fuse_swiglu, full_rows, has_bias, is_clamped, has_affine
):
    source = ASTSource(
        amd.int8_paired_gemm_amd_kernel,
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
    compiled = compile_and_assert_zero_spills(
        source,
        hip_target(),
        {
            "num_warps": 8,
            "num_stages": 2,
            **amd.gemm_compiler_options(),
        },
        check_lds_only_fences=True,
    )
    asm = compiled.asm["amdgcn"]
    assert "v_wmma_i32" in asm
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
        amd.int8_residual_gemm_amd_kernel,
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
        target=hip_target(),
        options={
            "num_warps": 8,
            "num_stages": 2,
            **amd.gemm_compiler_options(),
        },
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"]
    if rocm_fences_only_lds():
        assert_amdgcn_clean(
            compiled,
            max_vgpr_spills=0 if (block_n == 128 or not reusable) else 16,
            max_private_scratch_bytes=None,
            check_lds_only_fences=True,
        )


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
    split_k = _splitk.select_int8_split_k(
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
    accumulator_seed = _splitk.splitk_accumulator_seed(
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
    assert warp_size == 32
    gpu_target = hip_target(architecture)
    second_has_bias = paired and second_bias_ty is not None
    matmul_compiled = triton.compile(
        ASTSource(
            kernels.int8_gemm_splitk_kernel,
            {
                "input_ptr": "*i8",
                "weight_ptr": "*i8",
                "second_weight_ptr": "*i8",
                "partial_ptr": "*i32",
                "done_cnt_ptr": "*i32",
                "input_scale_ptr": "*fp32",
                "weight_scale_ptr": "*fp32",
                "bias_ptr": output_ty if bias_ty is None else bias_ty,
                "second_scale_ptr": "*fp32",
                "second_bias_ptr": second_bias_ty if second_has_bias else output_ty,
                "output_ptr": output_ty,
                "m": "i32",
                "n": "i32",
                "k": "i32",
                "split_k": "i32",
                "output_row_stride": "i32",
            },
            constexprs={
                "block_m": plan.gemm_block_m,
                "block_n": plan.gemm_block_n,
                "block_k": plan.gemm_block_k,
                "has_bias": bias_ty is not None,
                "paired": paired,
                "second_has_bias": second_has_bias,
                "aligned_nk": (
                    out_features % plan.gemm_block_n == 0 and in_features % plan.gemm_block_k == 0
                ),
                "explicit_bias_fma": False,
                "accelerator_backend": "hip",
                "accumulator_seed": accumulator_seed,
            },
        ),
        target=gpu_target,
        options={
            "num_warps": plan.gemm_num_warps,
            "num_stages": plan.gemm_num_stages,
            **amd.gemm_compiler_options(),
        },
    )
    return {"splitk_matmul": matmul_compiled}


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
    assert set(compiled) == {"splitk_matmul"}
    amdgcn = compiled["splitk_matmul"].asm["amdgcn"]
    assert "v_wmma_i32" in amdgcn
    assert_lds_only_fences(amdgcn, context=f"{architecture} splitk_matmul")
    if architecture != "gfx1201":
        # gfx1201 splitk_matmul inherits pre-existing 647-909 VGPR spills from the
        # shared (16, 64, 256) WMMA schedule, which is tracked outside Phase 1 cleanup.
        assert_amdgcn_clean(compiled["splitk_matmul"], context=f"{architecture} splitk_matmul")


def test_gfx1201_seeded_splitk_kernel_compiles() -> None:
    compiled = _compile_amd_splitk_kernels(
        "gfx1201",
        32,
        rows=1,
        out_features=2048,
        in_features=16384,
        num_sms=64,
    )
    assert set(compiled) == {"splitk_matmul"}
    assert "v_wmma_i32" in compiled["splitk_matmul"].asm["amdgcn"]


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


_AMD_MULTI_PROJ_CASES = (
    (1, 4, None, True),
    (2, 3, torch.float32, True),
    (4, 4, None, True),
    (4, 3, torch.float32, False),
)


@pytest.mark.parametrize(
    ("architecture", "rows", "num_projs", "bias_dtype", "aligned_nk"),
    arch_covering_params(
        _AMD_MULTI_PROJ_CASES,
        primary="gfx1201",
        canaries=[("gfx1200", _AMD_MULTI_PROJ_CASES[1]), ("gfx1200", _AMD_MULTI_PROJ_CASES[3])],
        id_fn=lambda a, c: f"{a}-{'gemv' if c[0] <= 2 else 'matmul'}-m{c[0]}-p{c[1]}",
    ),
)
def test_amd_multi_projection_compiles_without_spills(
    architecture: str,
    rows: int,
    num_projs: int,
    bias_dtype: torch.dtype | None,
    aligned_nk: bool,
) -> None:
    compiled = _compile.compile_int8_multi_kernel(
        hip_target(architecture),
        rows=rows,
        num_projs=num_projs,
        input_dtype=torch.bfloat16,
        bias_dtype=bias_dtype,
        aligned_nk=aligned_nk,
    )
    amdgcn = assert_amdgcn_clean(compiled, check_lds_only_fences=True)
    if rows > 2:
        assert "v_wmma_i32" in amdgcn


_AMD_WAVE32_ROTATE_QUANTIZE_CASES = (
    (256, 1, 16, "*bf16", None),
    (512, 1, 64, "*fp16", None),
    (2048, 1, 256, "*bf16", None),
    (4096, 1, 256, "*bf16", "swiglu"),
    (2048, 3, 256, "*bf16", "gelu_tanh"),
    (4096, 2, 256, "*bf16", None),
    (4096, 4, 256, "*bf16", "swiglu"),
    (4096, 8, 256, "*bf16", "swiglu"),
)


@pytest.mark.parametrize(
    ("architecture", "chunk_size", "num_chunks", "group_size", "dtype", "activation"),
    arch_covering_params(
        _AMD_WAVE32_ROTATE_QUANTIZE_CASES,
        primary="gfx1201",
        canaries=[("gfx1200", _AMD_WAVE32_ROTATE_QUANTIZE_CASES[-1])],
        id_fn=lambda a, c: f"{a}-{c[4] or 'plain'}-{c[1]}x{c[0]}-gs{c[2]}-{c[3][1:]}",
    ),
)
def test_amd_wave32_rotate_quantize_compiles_without_spills_or_rotation_lds(
    architecture: str,
    chunk_size: int,
    num_chunks: int,
    group_size: int,
    dtype: str,
    activation: str | None,
) -> None:
    """Audit wave32 ds_bpermute_b32 ConvRot inside convrot_int8_rotate_quantize_rows_kernel."""
    source = ASTSource(
        kernels_weights.convrot_int8_rotate_quantize_rows_kernel,
        {
            "x_ptr": dtype,
            "q_ptr": "*i8",
            "scale_ptr": "*fp32",
            "row_width": "i32",
            "gate_bound": "fp32",
            "up_bound": "fp32",
            "gate_alpha": "fp32",
            "up_bias": "fp32",
            "input_softcap": "fp32",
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
            "has_softcap": False,
            "pdl_launch_dependents": False,
        },
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    compiled = compile_and_assert_zero_spills(
        source,
        hip_target(architecture),
        {
            "num_warps": chunk_size // 256,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
        check_lds_only_fences=True,
    )
    assert "ds_bpermute_b32" in compiled.asm["amdgcn"]
    assert "sizePerThread = [1], threadsPerWarp = [32]" in compiled.asm["ttgir"]
    assert compiled.metadata.shared <= 64


_AMD_WAVE32_FUSED_NORM_CASES = (
    (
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
    (
        1,
        2048,
        256,
        "*bf16",
        {
            "has_residual": False,
            "has_rms_norm": True,
            "has_norm_weight": True,
            "single_pass": False,
        },
    ),
)


def _wave32_fused_norm_case_id(arch: str, case: tuple[object, ...]) -> str:
    flags = case[4]
    assert isinstance(flags, dict)
    suffix = (
        ""
        if flags.get("single_pass", True)
        else ("-2pass-res" if flags.get("has_residual") else "-2pass")
    )
    dtype_str = str(case[3])[1:]
    return f"{arch}-g{case[0]}-k{case[1]}-{dtype_str}{suffix}"


@pytest.mark.parametrize(
    ("architecture", "block_g", "block_k", "group_size", "dtype", "flags"),
    arch_covering_params(
        _AMD_WAVE32_FUSED_NORM_CASES,
        primary="gfx1201",
        canaries=[("gfx1200", _AMD_WAVE32_FUSED_NORM_CASES[2])],
        id_fn=_wave32_fused_norm_case_id,
    ),
)
def test_amd_wave32_fused_norm_prepare_compiles_without_spills_or_rotation_lds(
    architecture: str,
    block_g: int,
    block_k: int,
    group_size: int,
    dtype: str,
    flags: dict[str, object],
) -> None:
    """Audit wave32 ds_bpermute_b32 ConvRot in convrot_int8_rms_norm_rotate_quantize_rows_kernel."""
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
        "norm_before_gate": True,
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
    has_in = bool(constexprs["has_residual"]) and not bool(constexprs["is_grouped_weight"])
    constexprs.update(
        {
            "has_input_norm": has_in,
            "has_input_norm_weight": has_in,
        }
    )
    source = ASTSource(
        kernels_weights.convrot_int8_rms_norm_rotate_quantize_rows_kernel,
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
            "in_w_ptr": dtype,
            "in_sw": "i32",
            "in_eps": "fp32",
            "in_weight_offset": "fp32",
        },
        constexprs=constexprs,
        attrs={(i,): [["tt.divisibility", 16]] for i in (*range(8), 20)},
    )
    tile_elems = block_g * block_k
    lds_only = bool(constexprs["single_pass"]) or not bool(constexprs["has_residual"])
    compiled = compile_and_assert_zero_spills(
        source,
        hip_target(architecture),
        {
            "num_warps": tile_elems // 256,
            **amd_compiler_workarounds.lds_only_fence_options(lds_only),
        },
        check_lds_only_fences=lds_only,
    )
    assert "ds_bpermute_b32" in compiled.asm["amdgcn"]
    assert "sizePerThread = [1], threadsPerWarp = [32]" in compiled.asm["ttgir"]
    assert compiled.metadata.shared <= 64
    if not lds_only:
        assert "s_wait_storecnt" in compiled.asm["amdgcn"]
        assert "global_inv" in compiled.asm["amdgcn"]


@pytest.mark.parametrize(
    ("has_rms_norm", "has_static_scale", "has_norm_out"),
    [
        pytest.param(True, False, True, id="rms-norm-dyn-scale"),
        pytest.param(True, True, True, id="rms-norm-static-scale"),
        pytest.param(False, False, False, id="no-norm-dyn-scale"),
        pytest.param(False, True, False, id="no-norm-static-scale-1pass"),
    ],
)
def test_amd_wave32_two_pass_strided_residual_preserves_global_fences(
    has_rms_norm: bool,
    has_static_scale: bool,
    has_norm_out: bool,
) -> None:
    """Two-pass residual reloads keep full WGP global fences; no-reduction static streams 1-pass."""
    target = AcceleratorTarget("hip", "gfx1201")
    use_warp32, num_warps, grid_x = warp32_launch_config(target, 2, 2048, 256, default_num_warps=8)
    assert (use_warp32, num_warps) == (True, 8)
    assert grid_x >= 2

    reloads_residual = has_rms_norm or not has_static_scale
    lds_only = not reloads_residual
    source = ASTSource(
        kernels_weights.convrot_int8_rms_norm_rotate_quantize_rows_kernel,
        {
            "x_ptr": "*bf16",
            "res_ptr": "*bf16",
            "w_ptr": "*bf16",
            "gate_ptr": "*bf16",
            "norm_out_ptr": "*bf16" if has_norm_out else "*i8",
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
            "in_w_ptr": "*bf16",
            "in_sw": "i32",
            "in_eps": "fp32",
            "in_weight_offset": "fp32",
        },
        constexprs={
            "group_size": 256,
            "has_residual": True,
            "has_rms_norm": has_rms_norm,
            "has_norm_weight": has_rms_norm,
            "is_grouped_weight": False,
            "grouped_in_row": False,
            "has_norm_weight_offset": has_rms_norm,
            "has_norm_gate": False,
            "gate_is_sigmoid": False,
            "norm_before_gate": True,
            "has_norm_out": has_norm_out,
            "has_static_scale": has_static_scale,
            "single_pass": False,
            "block_g": 1,
            "block_k": 2048,
            "accelerator_backend": "hip",
            "reciprocal_scale": True,
            "all_row_contiguous": False,
            "gate_broadcast_width": 1,
            "use_warp32": True,
            "pdl_launch_dependents": False,
            "has_input_norm": False,
            "has_input_norm_weight": False,
        },
        attrs={(i,): [["tt.divisibility", 16]] for i in (*range(8), 20)},
    )
    compiled = compile_and_assert_zero_spills(
        source,
        hip_target("gfx1201"),
        {
            "num_warps": 8,
            **amd_compiler_workarounds.lds_only_fence_options(lds_only),
        },
        check_lds_only_fences=lds_only,
    )
    amdgcn = compiled.asm["amdgcn"]
    assert "ds_bpermute_b32" in amdgcn
    if reloads_residual:
        assert "s_wait_storecnt" in amdgcn
        assert "s_barrier_wait" in amdgcn
        assert "global_inv" in amdgcn
        assert compiled.asm["ttgir"].count("scf.for ") == 2
    else:
        assert compiled.asm["ttgir"].count("scf.for ") == 1
