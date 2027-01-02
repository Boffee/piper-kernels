"""Offline AMD matrix-instruction coverage; runtime tests live in test_amd."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Any

import pytest
import torch
import triton
from _accelerators import rocm_fences_only_lds
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    assert_amdgcn_clean,
    compile_and_assert_zero_spills,
    hip_target,
)
from triton.compiler import ASTSource

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton._amd.accumulator_seed import gfx1201_int8_accumulator_seed
from piper_kernels._triton.grid import warp32_launch_config, warp32_num_warps
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig
from piper_kernels.ops._linear.convrot.int8 import _compile, kernels
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend_mod
from piper_kernels.ops._linear.convrot.int8._amd import kernels as amd_kernels
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.int8.contracts import LinearExecutionPlan
from piper_kernels.weights._convrot.int8 import kernels as kernels_weights
from piper_kernels.weights._convrot.int8.dispatch import fused_preparation_chunks

amd_backend = amd_backend_mod.BACKEND
pytestmark = REQUIRES_LINUX_HIP


def _fill[V](names: str, val: V) -> dict[str, V]:
    return dict.fromkeys(names.split(), val)


def _flags(true_names: str, **extra: object) -> dict[str, object]:
    return {**_fill(true_names, True), **extra}


_PREP_SCALARS = _fill("gate_bound up_bound gate_alpha up_bias input_softcap", "fp32")
_DIV16_01 = {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]}
_GEMM_CE_FALSE = _fill("has_bias paired second_has_bias aligned_m explicit_bias_fma", False)
_FUSED_NORM_DEFAULTS: dict[str, object] = {
    **_fill(
        "has_residual has_norm is_layer_norm has_norm_weight has_norm_bias is_grouped_affine "
        "grouped_in_row has_norm_gate gate_is_sigmoid has_mod_scale has_mod_shift "
        "mod_is_indexed mod_has_repeat mod_has_period has_norm_out has_static_scale "
        "pdl_launch_dependents has_input_norm input_norm_is_layer has_input_norm_weight "
        "has_input_norm_bias",
        False,
    ),
    **_fill(
        "norm_before_gate mod_python_indexing single_pass reciprocal_scale "
        "all_row_contiguous use_warp32 affine_unit_stride",
        True,
    ),
    "accelerator_backend": "hip",
    "gate_broadcast_width": 1,
}


def _gemm_attrs(arch: str = "gfx1201") -> tuple[tuple[str, str], ...]:
    plan = amd_backend.multi_gemm_plan(AcceleratorTarget("hip", arch))
    assert plan is not None
    return plan.gemm_llvm_fn_attrs


def _gemm_opts(warps: int, stages: int, arch: str = "gfx1201") -> dict[str, object]:
    return {"num_warps": warps, "num_stages": stages, "llvm_fn_attrs": _gemm_attrs(arch)}


def _fused_chunks(plan: LinearExecutionPlan, width: int) -> tuple[int, int, int]:
    assert plan.fuse_rotation_quantization
    fused = fused_preparation_chunks(width)
    assert fused is not None
    chunks, chunk = fused
    return chunks, chunk, warp32_num_warps(chunk)


def _gemm_source(
    bm: int,
    bn: int,
    bk: int,
    *,
    out_ty: str = "*bf16",
    bias_ty: str = "*bf16",
    bias2_ty: str = "*bf16",
    attrs: dict[tuple[int, ...], list[list[object]]] | None = None,
    **ce: object,
) -> ASTSource:
    sig = {
        **_fill("input_ptr weight_ptr second_weight_ptr", "*i8"),
        "output_ptr": out_ty,
        **_fill("input_scale_ptr weight_scale_ptr second_scale_ptr", "*fp32"),
        "bias_ptr": bias_ty,
        "second_bias_ptr": bias2_ty,
        **_fill("m n k output_row_stride", "i32"),
    }
    return ASTSource(
        kernels.int8_gemm_kernel,
        sig,
        constexprs={**_GEMM_CE_FALSE, "block_m": bm, "block_n": bn, "block_k": bk, **ce},
        attrs=attrs,
    )


def _compile_proj(
    arch: str, plan: LinearExecutionPlan, *, aligned_nk: bool, group_m: int, opts: dict[str, object]
) -> triton.compiler.CompiledKernel:
    src = _gemm_source(
        plan.gemm_block_m,
        plan.gemm_block_n,
        plan.gemm_block_k,
        aligned_nk=aligned_nk,
        group_m=group_m,
        per_tile_tail=bool(group_m),
        accumulator_seed=gfx1201_int8_accumulator_seed(AcceleratorTarget("hip", arch), 8192, 64),
    )
    return triton.compile(
        src,
        target=hip_target(arch),
        options={"num_warps": plan.gemm_num_warps, "num_stages": plan.gemm_num_stages, **opts},
    )


def _rotquant_src(
    dtype: str, chunk: int, chunks: int, gs: int, act: str | None, **kw: bool
) -> ASTSource:
    static, param = kw.get("static", False), kw.get("param", False)
    softcap, rows_arg = kw.get("has_softcap", False), kw.get("rows_arg", True)
    sig = {
        "x_ptr": dtype,
        "q_ptr": "*i8",
        "scale_ptr": "*fp32",
        "row_width": "i32",
        **({"static_scale_ptr": "*fp32"} if static else {}),
        **_PREP_SCALARS,
        **({"rows": "i32"} if rows_arg else {}),
    }
    ce: dict[str, object] = {
        **_fill("up_first pdl_launch_dependents", False),
        "chunk_size": chunk,
        "num_chunks": chunks,
        "group_size": gs,
        "activation_fn": act,
        "accelerator_backend": "hip",
        "is_clamped": param,
        "has_affine": param,
        "has_softcap": softcap,
        **({} if static else {"static_scale_ptr": None}),
        **({} if rows_arg else {"rows": None}),
    }
    return ASTSource(
        kernels_weights.convrot_int8_rotate_quantize_rows_kernel,
        sig,
        constexprs=ce,
        attrs=_DIV16_01,
    )


def _ptr32_attrs(n: int, *extra_div16: int) -> dict[tuple[int, ...], list[list[object]]]:
    return {
        **{(i,): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for i in range(n)},
        **{(i,): [["tt.divisibility", 16]] for i in extra_div16},
    }


def _assert_wide_k_prep(kind: str, arch: str, dtype: str, act: str | None, **kw: bool) -> None:
    static, param = kw.get("static", False), kw.get("param", False)
    softcap = kw.get("has_softcap", False)
    ce: dict[str, object] = {
        "group_size": 256,
        "activation_fn": act,
        "accelerator_backend": "hip",
        "up_first": kw.get("up_first", False),
        **_fill("is_clamped has_affine", param),
        "has_softcap": softcap,
        "use_warp32": True,
    }
    sig: dict[str, str] = {"x_ptr": dtype}
    if kind == "split_k":
        fn = kernels_weights.convrot_int8_rotate_quantize_split_k_kernel
        out_sig = (
            {"q_out_ptr": "*i8", **_fill("scale_out_ptr static_scale_ptr", "*fp32")}
            if static
            else _fill("rot_out_ptr partial_amax_ptr", "*fp32")
        )
        null_k = (
            "rot_out_ptr partial_amax_ptr" if static else "q_out_ptr scale_out_ptr static_scale_ptr"
        )
        sig.update({**out_sig, **_fill("rows row_width num_tiles", "i32"), **_PREP_SCALARS})
        ce.update({**_fill(null_k, None), "block_k": 1024, "has_static_scale": static})
        warps = 4
    else:
        fn = kernels_weights.convrot_int8_rotate_quantize_streaming_rows_kernel
        sig.update(
            {
                "q_out_ptr": "*i8",
                "scale_out_ptr": "*fp32",
                **_fill("rows row_width", "i32"),
                **_PREP_SCALARS,
            }
        )
        ce["block_k"], warps = 2048, 8

    compiled = compile_and_assert_zero_spills(
        ASTSource(fn, sig, constexprs=ce), hip_target(arch), {"num_warps": warps}
    )
    assert "arith.truncf" not in compiled.asm["ttir"]
    if softcap or act == "gelu":
        assert "s_swappc" not in compiled.asm["amdgcn"]
    if not softcap and act in ("gelu", "gelu_tanh", "relu2"):
        assert "ocml_tanh" not in compiled.asm["llir"]
    if kind == "split_k" and static:
        assert "tt.reduce" not in compiled.asm["ttir"]


def _assert_wave32_rot_lds(
    compiled: triton.compiler.CompiledKernel, *, check_layout: bool = True
) -> None:
    assert "ds_bpermute_b32" in compiled.asm["amdgcn"]
    if check_layout:
        assert "sizePerThread = [1], threadsPerWarp = [32]" in compiled.asm["ttgir"]
    assert compiled.metadata.shared <= 64


def _compile_fused_norm(
    arch: str, dtype: str, warps: int, ce: dict[str, object], *, lds_only: bool
) -> triton.compiler.CompiledKernel:
    sig = {
        **_fill("x_ptr w_ptr b_ptr gate_ptr ms_ptr mt_ptr in_w_ptr in_b_ptr", dtype),
        "mod_idx_ptr": "*i32" if ce["mod_is_indexed"] else dtype,
        "res_ptr": dtype if ce["has_residual"] else "*i8",
        "norm_out_ptr": dtype if ce["has_norm_out"] else "*i8",
        "q_ptr": "*i8",
        **_fill("scale_ptr static_scale_ptr", "*fp32"),
        **_fill(
            "rows row_width num_groups group_dim num_cond sx_row sr_row sw_group sw sb_group sb "
            "sg_row ms_row_stride mt_row_stride mod_repeat mod_period sn_row in_sw in_sb "
            "mod_row_offset",
            "i32",
        ),
        **_fill("eps weight_offset mod_scale_offset in_eps in_weight_offset", "fp32"),
    }
    src = ASTSource(
        kernels_weights.convrot_int8_norm_rotate_quantize_rows_kernel,
        sig,
        constexprs=ce,
        attrs={(i,): [["tt.divisibility", 16]] for i in (*range(12), 32, 34)},
    )
    return compile_and_assert_zero_spills(
        src,
        hip_target(arch),
        {"num_warps": warps, **amd_compiler_workarounds.lds_only_fence_options(lds_only)},
        check_lds_only_fences=lds_only,
    )


@pytest.mark.parametrize(
    ("arch", "aligned_nk"),
    arch_covering_params(((False,), (True,)), primary="gfx1201", canaries=[("gfx1200", (False,))]),
)
def test_amd_paired_projection_compiles_to_matrix_instructions(arch: str, aligned_nk: bool) -> None:
    target = AcceleratorTarget("hip", arch)
    plan = amd_backend.select_execution_plan(target, in_features=8_192)
    src = _gemm_source(
        plan.gemm_block_m,
        plan.gemm_block_n,
        plan.gemm_block_k,
        out_ty="*fp16",
        bias_ty="*fp16",
        bias2_ty="*fp32",
        has_bias=True,
        paired=True,
        second_has_bias=True,
        aligned_nk=aligned_nk,
        group_m=plan.gemm_group_m,
        per_tile_tail=bool(plan.gemm_group_m),
        accumulator_seed=gfx1201_int8_accumulator_seed(target, 8_192, 64),
    )
    compiled = triton.compile(
        src,
        target=hip_target(arch),
        options=_gemm_opts(plan.gemm_num_warps, plan.gemm_num_stages, arch),
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"]


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(("gfx1201", False, 128, False), id="gfx1201-h3-tail"),
        pytest.param(("gfx1201", True, 128, False), id="gfx1201-h3-aligned"),
        pytest.param(("gfx1200", True, None, True), id="gfx1200-smoke"),
    ],
)
def test_rdna4_h3_and_gfx1200_projection_schedules_compile(
    spec: tuple[str, bool, int | None, bool],
) -> None:
    arch, aligned_nk, block_n, use_gm = spec
    plan = amd_backend.select_execution_plan(AcceleratorTarget("hip", arch), in_features=8_192)
    if block_n is not None:
        plan = replace(plan, gemm_block_n=block_n)
    compiled = _compile_proj(
        arch,
        plan,
        aligned_nk=aligned_nk,
        group_m=plan.gemm_group_m if use_gm else 0,
        opts={"llvm_fn_attrs": _gemm_attrs(arch)},
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"]


@pytest.mark.skipif(
    not rocm_fences_only_lds(),
    reason="requires a ROCm build whose Triton fences global memory at LDS barriers",
)
def test_rdna4_projection_barriers_fence_only_lds() -> None:
    plan = amd_backend.select_execution_plan(AcceleratorTarget("hip", "gfx1201"), in_features=5_120)
    attrs, lds_only = _gemm_attrs("gfx1201"), amd_compiler_workarounds.LDS_ONLY_FENCE_ATTRS
    run = partial(_compile_proj, "gfx1201", plan, aligned_nk=True, group_m=plan.gemm_group_m)
    # First check fails if Triton stops fencing global memory at LDS barriers: retire workaround.
    assert (
        "global_inv"
        in run(opts={"llvm_fn_attrs": tuple(x for x in attrs if x not in lds_only)}).asm["amdgcn"]
    )
    assert "global_inv" not in run(opts={"llvm_fn_attrs": attrs}).asm["amdgcn"]


_GFX1201_GEMM_CASES = [
    pytest.param(
        c,
        aligned_m,
        aligned_nk,
        id=(
            f"{c.block_m}x{c.block_n}x{c.block_k}-w{c.num_warps}-s{c.num_stages}"
            f"-g{c.group_size_m}-{'am' if aligned_m else 'pm'}-{'ank' if aligned_nk else 'tnk'}"
        ),
    )
    for c in dict.fromkeys(e.config for e in amd_tuning.ARCH_TUNINGS["gfx1201"].gemm.tiles)
    for aligned_m, aligned_nk in ((True, True), (False, True), (False, False))
    if not (aligned_m and amd_tuning.is_full_vgpr_gemm_tile(c.block_m, c.block_n, c.num_warps))
]


@pytest.mark.parametrize(("cfg", "aligned_m", "aligned_nk"), _GFX1201_GEMM_CASES)
def test_gfx1201_production_gemm_rules_compile_without_spills(
    cfg: TileConfig, aligned_m: bool, aligned_nk: bool
) -> None:
    """Verify every gfx1201 production GEMM tile compiles with zero VGPR/SGPR/scratch spills."""
    ptr_attrs: dict[tuple[int, ...], list[list[object]]] = {
        (i,): [["tt.divisibility", 16]] for i in (*range(9), 11, *([10] if aligned_nk else []))
    }
    full_vgpr = amd_tuning.is_full_vgpr_gemm_tile(cfg.block_m, cfg.block_n, cfg.num_warps)
    src = _gemm_source(
        cfg.block_m,
        cfg.block_n,
        cfg.block_k,
        has_bias=True,
        aligned_m=aligned_m,
        aligned_nk=aligned_nk,
        group_m=cfg.group_size_m,
        per_tile_tail=False if full_vgpr else bool(cfg.group_size_m),
        accumulator_seed=gfx1201_int8_accumulator_seed(
            AcceleratorTarget("hip", "gfx1201"), 4096, 64
        ),
        attrs=ptr_attrs,
    )
    compiled = compile_and_assert_zero_spills(
        src,
        hip_target(),
        _gemm_opts(cfg.num_warps, cfg.num_stages),
        max_sgpr_spills=0,
        context=(cfg, aligned_m, aligned_nk),
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"]


def test_amd_activated_preparation_policy_matches_across_rdna4() -> None:
    t0, t1 = AcceleratorTarget("hip", "gfx1200"), AcceleratorTarget("hip", "gfx1201")
    for w in (9216, 12288):
        assert _fused_chunks(amd_backend.select_execution_plan(t1, in_features=w), w) == (
            3,
            4096,
            16,
        )
    for w in (5376, 8192, 9216, 11008, 12288, 14336, 16384, 32768):
        assert (
            amd_backend.select_execution_plan(t0, in_features=w).fuse_rotation_quantization
            is amd_backend.select_execution_plan(t1, in_features=w).fuse_rotation_quantization
        )


@pytest.mark.parametrize(
    ("arch", "width", "dtype", "act", "static"),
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
def test_amd_activated_preparation_compiles(
    arch: str, width: int, dtype: str, act: str, static: bool
) -> None:
    plan = amd_backend.select_execution_plan(AcceleratorTarget("hip", arch), in_features=width)
    chunks, chunk, num_warps = _fused_chunks(plan, width)
    param = act == "swiglu_param"
    src = _rotquant_src(
        dtype, chunk, chunks, 256, "swiglu" if param else act, static=static, param=param
    )
    compiled = compile_and_assert_zero_spills(
        src,
        hip_target(arch),
        {
            "num_warps": num_warps,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )
    _assert_wave32_rot_lds(compiled, check_layout=False)
    assert "arith.truncf" not in compiled.asm["ttir"]
    if act == "gelu_tanh":
        assert "ocml_tanh" not in compiled.asm["llir"]
        assert "v_exp_f32" in compiled.asm["amdgcn"]
    if static:
        assert "tt.reduce" not in compiled.asm["ttir"]


@pytest.mark.parametrize(
    ("arch", "kind", "dtype", "act", "up_first", "static", "param"),
    [
        *arch_covering_params(
            [
                ("split_k", dt, a, False, st, False)
                for dt, a in (("*bf16", None), ("*bf16", "swiglu"), ("*fp16", "gelu_tanh"))
                for st in (False, True)
            ],
            primary="gfx1201",
            canaries=[("gfx1200", ("split_k", "*bf16", "swiglu", False, False, False))],
        ),
        *arch_covering_params(
            [
                ("streaming", dt, a, False, False, False)
                for dt, a in (("*bf16", None), ("*bf16", "swiglu"), ("*fp16", "gelu_tanh"))
            ],
            primary="gfx1201",
            canaries=[("gfx1200", ("streaming", "*bf16", "swiglu", False, False, False))],
        ),
        ("gfx1201", "split_k", "*bf16", "swiglu", True, False, False),
        ("gfx1201", "streaming", "*bf16", "swiglu", True, False, False),
        ("gfx1201", "split_k", "*bf16", "swiglu", True, False, True),
        ("gfx1201", "split_k", "*bf16", "swiglu", False, True, True),
        ("gfx1201", "streaming", "*bf16", "swiglu", False, False, True),
    ],
)
def test_amd_wide_k_preparation_compiles_without_spills(
    arch: str, kind: str, dtype: str, act: str | None, up_first: bool, static: bool, param: bool
) -> None:
    _assert_wide_k_prep(kind, arch, dtype, act, up_first=up_first, static=static, param=param)


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_amd_split_k_quantize_rows_compiles_without_spills(arch: str) -> None:
    src = ASTSource(
        kernels_weights.convrot_int8_quantize_split_k_rows_kernel,
        {
            **_fill("rot_ptr partial_amax_ptr scale_out_ptr", "*fp32"),
            "q_out_ptr": "*i8",
            **_fill("rows row_width num_tiles", "i32"),
        },
        constexprs={"block_k": 1024, "reduce_block": 256, "accelerator_backend": "hip"},
    )
    compile_and_assert_zero_spills(src, hip_target(arch), {"num_warps": 4})


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    ("act", "softcap"),
    [("relu2", False), ("relu2", True), ("gelu", False), ("gelu", True), ("gelu_tanh", True)],
)
def test_amd_preparation_relu2_and_softcap_compile_without_spills(
    arch: str, act: str, softcap: bool
) -> None:
    """Cover fused, split-K, and streaming RDNA4 preparation for relu2 and input_softcap."""
    plan = amd_backend.select_execution_plan(AcceleratorTarget("hip", arch), in_features=5376)
    chunks, chunk, num_warps = _fused_chunks(plan, 5376)
    src = _rotquant_src("*bf16", chunk, chunks, 256, act, has_softcap=softcap, rows_arg=False)
    compiled = compile_and_assert_zero_spills(src, hip_target(arch), {"num_warps": num_warps})
    assert "arith.truncf" not in compiled.asm["ttir"]
    if softcap:
        assert "s_swappc" not in compiled.asm["amdgcn"]
        assert "v_exp_f32" in compiled.asm["amdgcn"]
    else:
        if act == "gelu":
            assert "s_swappc" not in compiled.asm["amdgcn"]
        assert "ocml_tanh" not in compiled.asm["llir"]
    if arch == "gfx1201":
        for kind in ("split_k", "streaming"):
            _assert_wide_k_prep(kind, arch, "*bf16", act, has_softcap=softcap)


@pytest.mark.parametrize(
    ("arch", "out_ty", "fuse_swiglu", "full_rows", "has_bias", "param"),
    arch_covering_params(
        [
            *(("*bf16", False, fr, hb, False) for fr in (False, True) for hb in (False, True)),
            *(
                ("*bf16" if fr == hb else "*fp16", True, fr, hb, p)
                for p in (False, True)
                for fr in (False, True)
                for hb in (False, True)
            ),
        ],
        primary="gfx1201",
        canaries=[
            ("gfx1200", ("*bf16", False, False, True, False)),
            ("gfx1200", ("*fp16", True, False, True, True)),
        ],
    ),
)
def test_rdna4_unpacked_paired_matmul_compiles_spill_free(
    arch: str,
    out_ty: str,
    fuse_swiglu: bool,
    full_rows: bool,
    has_bias: bool,
    param: bool,
) -> None:
    sig = {
        **_fill("input_ptr weight_ptr second_weight_ptr", "*i8"),
        **_fill("output_ptr bias_ptr second_bias_ptr", out_ty),
        **_fill("input_scale_ptr weight_scale_ptr second_scale_ptr", "*fp32"),
        **_fill("m output_row_stride", "i32"),
        **_fill("gate_bound up_bound gate_alpha_log2e up_bias", "fp32"),
    }
    ce: dict[str, object] = {
        "n": 11008 if param else 14336,
        "k": 4096 if param else 5376,
        "block_m": 128,
        "half_n": 64,
        "block_k": 128,
        "group_m": 8,
        **_fill("has_bias second_has_bias", has_bias),
        "full_rows": full_rows,
        "accumulator_seed": 0x155555 if arch == "gfx1201" else 0,
        "fuse_swiglu": fuse_swiglu,
        **_fill("is_clamped has_affine", param),
    }
    compiled = compile_and_assert_zero_spills(
        ASTSource(
            amd_kernels.int8_paired_gemm_amd_kernel, sig, constexprs=ce, attrs=_ptr32_attrs(9, 10)
        ),
        hip_target(arch),
        _gemm_opts(8, 2, arch),
        check_lds_only_fences=True,
    )
    asm = compiled.asm["amdgcn"]
    assert "v_wmma_i32" in asm
    if fuse_swiglu:
        assert "v_exp_f32" in asm
        assert "v_rcp_f32" in asm
        assert "v_div_fmas" not in asm


_GFX1201_PAIRED_TILE_CASES = [
    pytest.param(
        c,
        out_ty,
        fuse,
        id=(
            f"{c.block_m}x({c.block_n // 2}*2)x{c.block_k}-w{c.num_warps}"
            f"-s{c.num_stages}-g{c.group_size_m}-{out_ty[1:]}-{'swiglu' if fuse else 'paired'}"
        ),
    )
    for c in dict.fromkeys(
        (
            *(e.config for e in amd_tuning.ARCH_TUNINGS["gfx1201"].gemm.tiles),
            TileConfig(64, 64, 256, 8, 3, 8),
            TileConfig(64, 128, 128, 4, 3, 8),
            TileConfig(128, 256, 64, 8, 2, 8),
        )
    )
    if (c.block_m // 16) * (c.block_n // 32) >= c.num_warps
    for out_ty, fuse in (
        ("*bf16", False),
        ("*bf16", True),
        ("*fp16", True),
        *((("*fp32", False),) if c.block_m == 128 else ()),
    )
]


@pytest.mark.parametrize(("cfg", "out_ty", "fuse_swiglu"), _GFX1201_PAIRED_TILE_CASES)
def test_gfx1201_generalized_paired_tiles_compile_without_spills(
    cfg: TileConfig, out_ty: str, fuse_swiglu: bool
) -> None:
    """Verify paired-eligible RDNA4 tiles compile spill-free across bf16/fp16/fp32 and SwiGLU."""
    sig = {
        **_fill("input_ptr weight_ptr second_weight_ptr", "*i8"),
        **_fill("output_ptr bias_ptr second_bias_ptr", out_ty),
        **_fill("input_scale_ptr weight_scale_ptr second_scale_ptr", "*fp32"),
        **_fill("m output_row_stride", "i32"),
        **_fill("gate_bound up_bound gate_alpha_log2e up_bias", "fp32"),
    }
    ce: dict[str, object] = {
        "n": 14336,
        "k": 4096,
        "block_m": cfg.block_m,
        "half_n": cfg.block_n // 2,
        "block_k": cfg.block_k,
        "group_m": cfg.group_size_m,
        "has_bias": True,
        "second_has_bias": True,
        "full_rows": False,
        "accumulator_seed": 0x155555,
        "fuse_swiglu": fuse_swiglu,
        "is_clamped": fuse_swiglu,
        "has_affine": fuse_swiglu,
    }
    compiled = compile_and_assert_zero_spills(
        ASTSource(
            amd_kernels.int8_paired_gemm_amd_kernel, sig, constexprs=ce, attrs=_ptr32_attrs(9, 10)
        ),
        hip_target("gfx1201"),
        _gemm_opts(cfg.num_warps, cfg.num_stages),
        max_sgpr_spills=0,
        check_lds_only_fences=True,
        context=(cfg, out_ty, fuse_swiglu),
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"]


@pytest.mark.parametrize(
    "cfg",
    [
        TileConfig(128, 128, 128, 8, 2, 8),
        TileConfig(128, 256, 64, 8, 2, 8),
    ],
)
def test_gfx1201_partial_m_aligned_nk_avoids_weight_tail_masking(cfg: TileConfig) -> None:
    """Unbundling aligned_m from aligned_nk keeps weight loads unmasked on partial-M tiles."""
    ptr_attrs: dict[tuple[int, ...], list[list[object]]] = {
        (i,): [["tt.divisibility", 16]] for i in (*range(9), 10, 11)
    }

    def _compile_case(aligned_nk: bool) -> triton.compiler.CompiledKernel:
        src = _gemm_source(
            cfg.block_m,
            cfg.block_n,
            cfg.block_k,
            has_bias=True,
            aligned_m=False,
            aligned_nk=aligned_nk,
            group_m=cfg.group_size_m,
            per_tile_tail=False,
            accumulator_seed=0x155555,
            attrs=ptr_attrs,
        )
        return compile_and_assert_zero_spills(
            src,
            hip_target("gfx1201"),
            _gemm_opts(cfg.num_warps, cfg.num_stages),
            max_sgpr_spills=0,
            check_lds_only_fences=True,
        )

    aligned_compiled = _compile_case(True)
    tail_compiled = _compile_case(False)
    assert "v_wmma_i32" in aligned_compiled.asm["amdgcn"]

    def _i8_load_lines(ttir: str) -> list[str]:
        return [line for line in ttir.splitlines() if "tt.load " in line and "!tt.ptr<i8>" in line]

    aligned_loads = _i8_load_lines(aligned_compiled.asm["ttir"])
    tail_loads = _i8_load_lines(tail_compiled.asm["ttir"])
    # Weight tile load (second i8 load) drops its mask operand when aligned_nk=True.
    assert any("," not in line.split("tt.load ", 1)[1].split(" :", 1)[0] for line in aligned_loads)
    assert all("," in line.split("tt.load ", 1)[1].split(" :", 1)[0] for line in tail_loads)


_GFX1201_RESIDUAL_TILES = tuple(
    dict.fromkeys(e.config for e in amd_tuning.ARCH_TUNINGS["gfx1201"].gemm.tiles)
)


@pytest.mark.parametrize(
    ("arch", "cfg", "aligned_m", "aligned_nk", "n_div16", "reusable", "seed"),
    arch_covering_params(
        [
            # All 16-aligned N/K combinations (both tile-aligned and non-tile-multiple shapes
            # such as 128x128x128 / 129x224x512) must compile with 0 spills for reusable=F/T.
            (cfg, aligned_m, aligned_nk, True, reusable, 0x155555)
            for cfg in _GFX1201_RESIDUAL_TILES
            for aligned_m in (False, True)
            for aligned_nk in (False, True)
            for reusable in (False, True)
        ]
        + [
            # Non-16-aligned N (e.g. N=335, K div16) without reusable update must also be 0-spill.
            (cfg, False, False, False, False, 0x155555)
            for cfg in _GFX1201_RESIDUAL_TILES
        ]
        + [
            # Small-K (accumulator_seed=0) canary on gfx1201 exercises the unseeded dot path.
            (_GFX1201_RESIDUAL_TILES[0], False, False, True, True, 0),
            (_GFX1201_RESIDUAL_TILES[-1], False, True, True, True, 0),
        ],
        primary="gfx1201",
        canaries=[
            ("gfx1200", (_GFX1201_RESIDUAL_TILES[0], False, False, True, True, 0)),
            ("gfx1200", (_GFX1201_RESIDUAL_TILES[-1], False, True, True, True, 0)),
        ],
    ),
)
def test_rdna4_residual_matmul_compiles_without_spills(
    arch: str,
    cfg: TileConfig,
    aligned_m: bool,
    aligned_nk: bool,
    n_div16: bool,
    reusable: bool,
    seed: int,
) -> None:
    sig = {
        **_fill("input_ptr weight_ptr", "*i8"),
        "output_ptr": "*bf16",
        **_fill("input_scale_ptr weight_scale_ptr", "*fp32"),
        "bias_ptr": "*bf16",
        **_fill("m n k", "i32"),
        **_fill("residual_base_ptr residual_gate_ptr residual_reusable_gate_ptr", "*bf16"),
        "residual_indices_ptr": "*i64",
        **_fill(
            "residual_row_offset residual_gate_rows residual_reusable_gate_rows",
            "i32",
        ),
    }
    div_names = {
        "input_ptr",
        "weight_ptr",
        "output_ptr",
        "residual_base_ptr",
        "residual_gate_ptr",
        "residual_reusable_gate_ptr",
        "k",
    }
    if n_div16:
        div_names.add("n")
    if aligned_m:
        div_names.add("m")
    attrs = {
        (idx,): [["tt.divisibility", 16]]
        for idx, name in enumerate(kernels.int8_residual_gemm_kernel.arg_names)
        if name in div_names
    }
    gate_stride = 4096 if n_div16 else 335
    ce: dict[str, object] = {
        "block_m": cfg.block_m,
        "block_n": cfg.block_n,
        "block_k": cfg.block_k,
        "has_bias": True,
        "aligned_m": aligned_m,
        "aligned_nk": aligned_nk,
        "group_m": cfg.group_size_m,
        "explicit_bias_fma": False,
        "per_tile_tail": False,
        "residual_gate_row_stride": gate_stride,
        "residual_reusable_gate_row_stride": gate_stride if reusable else 0,
        "residual_has_reusable_update": reusable,
        "residual_python_indexing": True,
        "accumulator_seed": seed,
    }
    compiled = triton.compile(
        ASTSource(kernels.int8_residual_gemm_kernel, sig, constexprs=ce, attrs=attrs),
        target=hip_target(arch),
        options=_gemm_opts(cfg.num_warps, cfg.num_stages, arch),
    )
    assert "v_wmma_i32" in compiled.asm["amdgcn"]
    if rocm_fences_only_lds():
        assert_amdgcn_clean(
            compiled,
            max_vgpr_spills=0,
            max_sgpr_spills=0,
            max_private_scratch_bytes=0,
            check_global_scratch=True,
            check_lds_only_fences=True,
        )


@pytest.mark.parametrize(
    "spec",
    [
        ("gfx1201", False, 1, 512, 16384, None, None, 0),
        ("gfx1201", False, 1, 515, 16400, "*fp16", None, 0),
        ("gfx1201", True, 1, 512, 16384, None, None, 4096),
        ("gfx1201", True, 1, 515, 16400, "*fp16", "*fp32", 0),
        ("gfx1201", False, 1, 2048, 16384, None, None, 8192),
    ],
)
def test_amd_splitk_kernels_compile_to_matrix_instructions(
    spec: tuple[str, bool, int, int, int, str | None, str | None, int],
) -> None:
    arch, paired, rows, out_f, in_f, b_ty, b2_ty, seed_k = spec
    target = AcceleratorTarget("hip", arch)
    plan = amd_backend.select_execution_plan(
        target, in_features=in_f, rows=rows, out_features=out_f
    )
    seed = gfx1201_int8_accumulator_seed(target, seed_k, 64) if seed_k else 0
    if seed_k == 8192:
        assert seed > 0
    b2_on = paired and b2_ty is not None
    sig = {
        **_fill("input_ptr weight_ptr second_weight_ptr", "*i8"),
        **_fill("partial_ptr done_cnt_ptr", "*i32"),
        **_fill("input_scale_ptr weight_scale_ptr second_scale_ptr", "*fp32"),
        "bias_ptr": "*bf16" if b_ty is None else b_ty,
        "second_bias_ptr": b2_ty if b2_on else "*bf16",
        "output_ptr": "*bf16",
        **_fill("m n k split_k output_row_stride", "i32"),
    }
    aligned_nk = out_f % plan.gemm_block_n == 0 and in_f % plan.gemm_block_k == 0
    ce: dict[str, object] = {
        "block_m": plan.gemm_block_m,
        "block_n": plan.gemm_block_n,
        "block_k": plan.gemm_block_k,
        "has_bias": b_ty is not None,
        "paired": paired,
        "second_has_bias": b2_on,
        "aligned_nk": aligned_nk,
        "explicit_bias_fma": False,
        "accelerator_backend": "hip",
        "accumulator_seed": seed,
    }
    div16_indices = (*range(11), 13, *((12, 15) if aligned_nk else ()))
    compiled = triton.compile(
        ASTSource(
            kernels.int8_gemm_splitk_kernel,
            sig,
            constexprs=ce,
            attrs={(i,): [["tt.divisibility", 16]] for i in div16_indices},
        ),
        target=hip_target(arch),
        options=_gemm_opts(plan.gemm_num_warps, plan.gemm_num_stages, arch),
    )
    amdgcn = assert_amdgcn_clean(compiled, max_sgpr_spills=0, check_global_scratch=True)
    assert "v_wmma_i32" in amdgcn
    assert "global_inv scope:SCOPE_DEV" in amdgcn
    # Only the arrive-last device-scope acq_rel atomic emits global_inv; LDS barriers stay local.
    if rocm_fences_only_lds():
        assert amdgcn.count("global_inv") == 1


_AMD_MULTI_PROJ_CASES = (
    (1, 4, None, True),
    (2, 3, torch.float32, True),
    (4, 4, None, True),
    (4, 3, torch.float32, False),
)


@pytest.mark.parametrize(
    ("arch", "rows", "num_projs", "bias_dtype", "aligned_nk"),
    arch_covering_params(
        _AMD_MULTI_PROJ_CASES,
        primary="gfx1201",
        canaries=[("gfx1200", _AMD_MULTI_PROJ_CASES[1]), ("gfx1200", _AMD_MULTI_PROJ_CASES[3])],
        id_fn=lambda a, c: f"{a}-{'gemv' if c[0] <= 2 else 'matmul'}-m{c[0]}-p{c[1]}",
    ),
)
def test_amd_multi_projection_compiles_without_spills(
    arch: str, rows: int, num_projs: int, bias_dtype: torch.dtype | None, aligned_nk: bool
) -> None:
    compiled = _compile.compile_int8_multi_kernel(
        hip_target(arch),
        rows=rows,
        num_projs=num_projs,
        input_dtype=torch.bfloat16,
        bias_dtype=bias_dtype,
        aligned_nk=aligned_nk,
    )
    amdgcn = assert_amdgcn_clean(compiled, check_lds_only_fences=True)
    if rows > 2:
        assert "v_wmma_i32" in amdgcn


_AMD_WAVE32_ROTQUANT_CASES = (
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
    ("arch", "chunk", "chunks", "gs", "dtype", "act"),
    arch_covering_params(
        _AMD_WAVE32_ROTQUANT_CASES,
        primary="gfx1201",
        canaries=[("gfx1200", _AMD_WAVE32_ROTQUANT_CASES[-1])],
        id_fn=lambda a, c: f"{a}-{c[4] or 'plain'}-{c[1]}x{c[0]}-gs{c[2]}-{c[3][1:]}",
    ),
)
def test_amd_wave32_rotate_quantize_compiles_without_spills_or_rotation_lds(
    arch: str, chunk: int, chunks: int, gs: int, dtype: str, act: str | None
) -> None:
    """Audit wave32 ds_bpermute_b32 ConvRot inside convrot_int8_rotate_quantize_rows_kernel."""
    compiled = compile_and_assert_zero_spills(
        _rotquant_src(dtype, chunk, chunks, gs, act),
        hip_target(arch),
        {"num_warps": chunk // 256, **amd_compiler_workarounds.lds_only_fence_options(True)},
        check_lds_only_fences=True,
    )
    _assert_wave32_rot_lds(compiled)


_FUSED_NORM_CASES: tuple[tuple[int, int, int, str, dict[str, object]], ...] = (
    (1, 2048, 256, "*bf16", _flags("has_residual has_norm has_norm_weight has_norm_out")),
    (
        1,
        4096,
        256,
        "*fp16",
        _flags("has_residual has_norm has_norm_weight"),
    ),
    (
        1,
        4096,
        256,
        "*bf16",
        _flags(
            "has_residual has_norm is_layer_norm has_norm_weight has_norm_bias "
            "has_mod_scale has_mod_shift mod_is_indexed has_norm_out"
        ),
    ),
    (
        32,
        128,
        256,
        "*bf16",
        _flags("has_norm has_norm_weight is_grouped_affine grouped_in_row has_norm_gate"),
    ),
    (
        1,
        4096,
        256,
        "*bf16",
        _flags(
            "has_norm_gate gate_is_sigmoid has_static_scale",
            has_norm=False,
            gate_broadcast_width=128,
        ),
    ),
    (1, 2048, 256, "*bf16", _flags("has_residual has_norm has_norm_weight", single_pass=False)),
    (
        1,
        2048,
        256,
        "*bf16",
        _flags("has_norm has_norm_weight", has_residual=False, single_pass=False),
    ),
)


def _norm_case_id(arch: str, c: tuple[Any, ...]) -> str:
    fl = c[4]
    sfx = (
        "-adaln"
        if fl.get("mod_is_indexed")
        else (
            ""
            if fl.get("single_pass", True)
            else ("-2pass-res" if fl.get("has_residual") else "-2pass")
        )
    )
    return f"{arch}-g{c[0]}-k{c[1]}-{str(c[3])[1:]}{sfx}"


@pytest.mark.parametrize(
    ("arch", "bg", "bk", "gs", "dtype", "flags"),
    arch_covering_params(
        _FUSED_NORM_CASES,
        primary="gfx1201",
        canaries=[("gfx1200", _FUSED_NORM_CASES[2]), ("gfx1200", _FUSED_NORM_CASES[3])],
        id_fn=_norm_case_id,
    ),
)
def test_amd_wave32_fused_norm_prepare_compiles_without_spills_or_rotation_lds(
    arch: str, bg: int, bk: int, gs: int, dtype: str, flags: dict[str, object]
) -> None:
    """Audit wave32 ds_bpermute_b32 ConvRot in convrot_int8_norm_rotate_quantize_rows_kernel."""
    ce: dict[str, object] = {
        **_FUSED_NORM_DEFAULTS,
        "group_size": gs,
        "block_g": bg,
        "block_k": bk,
        **flags,
    }
    has_in = bool(ce["has_residual"]) and not bool(ce["is_grouped_affine"])
    ce.update(_fill("has_input_norm has_input_norm_weight", has_in))
    if bool(ce["is_layer_norm"]) and has_in:
        ce.update(_fill("input_norm_is_layer has_input_norm_bias", True))
    lds_only = bool(ce["single_pass"]) or not bool(ce["has_residual"])
    compiled = _compile_fused_norm(arch, dtype, (bg * bk) // 256, ce, lds_only=lds_only)
    _assert_wave32_rot_lds(compiled)
    if not lds_only:
        assert "s_wait_storecnt" in compiled.asm["amdgcn"]
        assert "global_inv" in compiled.asm["amdgcn"]


@pytest.mark.parametrize(
    ("has_norm", "has_static_scale", "has_norm_out"),
    [
        pytest.param(True, False, True, id="rms-norm-dyn-scale"),
        pytest.param(True, True, True, id="rms-norm-static-scale"),
        pytest.param(False, False, False, id="no-norm-dyn-scale"),
        pytest.param(False, True, False, id="no-norm-static-scale-1pass"),
    ],
)
def test_amd_wave32_two_pass_strided_residual_preserves_global_fences(
    has_norm: bool, has_static_scale: bool, has_norm_out: bool
) -> None:
    """Two-pass residual reloads keep full WGP global fences; no-reduction static streams 1-pass."""
    use_w32, warps, grid_x = warp32_launch_config(
        AcceleratorTarget("hip", "gfx1201"), 2, 2048, 256, default_num_warps=8
    )
    assert (use_w32, warps) == (True, 8)
    assert grid_x >= 2

    reloads = has_norm or not has_static_scale
    ce: dict[str, object] = {
        **_FUSED_NORM_DEFAULTS,
        "group_size": 256,
        "block_g": 1,
        "block_k": 2048,
        "has_residual": True,
        **_fill("has_norm has_norm_weight", has_norm),
        "has_norm_out": has_norm_out,
        "has_static_scale": has_static_scale,
        "single_pass": False,
        "all_row_contiguous": False,
    }
    compiled = _compile_fused_norm("gfx1201", "*bf16", 8, ce, lds_only=not reloads)
    amdgcn = compiled.asm["amdgcn"]
    assert "ds_bpermute_b32" in amdgcn
    if reloads:
        assert "s_wait_storecnt" in amdgcn
        assert "s_barrier_wait" in amdgcn
        assert "global_inv" in amdgcn
        assert compiled.asm["ttgir"].count("scf.for ") == 2
    else:
        assert compiled.asm["ttgir"].count("scf.for ") == 1
