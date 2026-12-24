"""Offline multi-target compile, spill, and barrier tests for ``moe_router``."""

from __future__ import annotations

import pytest
from _accelerators import rocm_fences_only_lds
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe_router._amd import tuning as amd_tuning
from piper_kernels.ops._moe_router._nvidia import tuning as nv_tuning
from piper_kernels.ops._moe_router.kernels import (
    moe_router_reduce_topk_kernel,
    moe_router_splitk_simt_kernel,
    moe_router_splitk_tc_kernel,
)

_TC_SIG: dict[str, str] = {
    "x_ptr": "*bf16",
    "w_ptr": "*bf16",
    "partials_ptr": "*fp32",
    "q_ptr": "*i8",
    "scale_ptr": "*fp32",
    "static_scale_ptr": "*fp32",
    "rows": "i32",
    "num_experts": "i32",
    "hidden_size": "i32",
    "num_e_tiles": "i32",
    "stride_xm": "i32",
    "stride_xk": "i32",
    "stride_we": "i32",
    "stride_wk": "i32",
}

_TOPK_SIG: dict[str, str] = {
    "partials_ptr": "*fp32",
    "x_ptr": "*bf16",
    "sw_ptr": "*bf16",
    "bias_ptr": "*fp32",
    "corr_ptr": "*fp32",
    "ids_ptr": "*i32",
    "weights_ptr": "*fp32",
    "q_ptr": "*i8",
    "scale_ptr": "*fp32",
    "static_scale_ptr": "*fp32",
    "rows": "i32",
    "num_experts": "i32",
    "hidden_size": "i32",
    "top_k": "i32",
    "num_shared_experts": "i32",
    "num_shared_gates": "i32",
    "stride_xm": "i32",
    "stride_xk": "i32",
    "stride_swe": "i32",
    "stride_swk": "i32",
    "stride_b": "i32",
    "stride_c": "i32",
    "scaling_factor": "fp32",
}

_FUSED_SIMT_SIG: dict[str, str] = {
    "x_ptr": "*bf16",
    "w_ptr": "*bf16",
    "sw_ptr": "*bf16",
    "partials_ptr": "*fp32",
    "done_cnt_ptr": "*i32",
    "bias_ptr": "*fp32",
    "corr_ptr": "*fp32",
    "ids_ptr": "*i32",
    "weights_ptr": "*fp32",
    "q_ptr": "*i8",
    "scale_ptr": "*fp32",
    "static_scale_ptr": "*fp32",
    "rows": "i32",
    "num_experts": "i32",
    "total_cols": "i32",
    "hidden_size": "i32",
    "top_k": "i32",
    "num_shared_experts": "i32",
    "stride_xm": "i32",
    "stride_xk": "i32",
    "stride_we": "i32",
    "stride_wk": "i32",
    "stride_swe": "i32",
    "stride_swk": "i32",
    "stride_b": "i32",
    "stride_c": "i32",
    "scaling_factor": "fp32",
}


@pytest.mark.parametrize(
    ("arch", "use_pdl"),
    [
        pytest.param(80, False, id="sm80"),
        pytest.param(89, False, id="sm89"),
        pytest.param(120, True, id="sm120-pdl"),
    ],
)
@pytest.mark.parametrize(
    ("block_e", "block_k_out", "block_s", "prep_chunks"),
    [
        pytest.param(256, 8, 2, 2, id="e256-k8-prep2"),
        pytest.param(1024, 64, 64, 0, id="e1024-k64-noprep"),
    ],
)
def test_offline_fused_simt_nvidia_compile_zero_spills(
    arch: int,
    use_pdl: bool,
    block_e: int,
    block_k_out: int,
    block_s: int,
    prep_chunks: int,
) -> None:
    """Verify 0-spill NVIDIA offline compilation, .cg coherence, atomic reset, and PDL."""
    arch_tbl = nv_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", f"sm{arch}"))
    assert arch_tbl is not None
    num_warps = arch_tbl.simt.num_warps
    source = ASTSource(
        fn=moe_router_splitk_simt_kernel,
        signature=_FUSED_SIMT_SIG,
        constexprs={
            "split_k": 4,
            "block_m": 1,
            "block_k": 1024,
            "has_shared_gate": True,
            "k_contiguous": True,
            "k_aligned": True,
            "use_pdl": use_pdl,
            "group_size": 64 if prep_chunks > 0 else 256,
            "prep_block_size": num_warps * 256 if prep_chunks > 0 else 1024,
            "prep_chunks": prep_chunks,
            "has_static_scale": False,
            "accelerator_backend": "cuda",
            "fuse_topk": True,
            "block_e": block_e,
            "block_k_out": block_k_out,
            "block_s": block_s,
            "is_sigmoid": True,
            "renormalize": True,
            "has_bias": True,
            "has_corr": True,
            "has_shared": True,
        },
    )
    options: dict[str, object] = {"num_warps": num_warps, "num_stages": 1}
    if use_pdl:
        options["launch_pdl"] = True
    compiled = compile_and_assert_zero_spills(
        source,
        cuda_target(arch),
        options,
        context=f"sm{arch}-e{block_e}-w{num_warps}",
    )
    ptx = compiled.asm["ptx"]
    assert isinstance(ptx, str)
    assert "atom.global.gpu.acq_rel.add.u32" in ptx
    assert "exch.b32" in ptx
    assert ".cg." in ptx
    if use_pdl:
        assert "griddepcontrol.wait" in ptx
        # Only the winning last CTA signals dependents (not the prep CTA when prep_chunks > 0).
        assert ptx.count("griddepcontrol.launch_dependents") == 1


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("block_e", "block_k_out", "block_s", "prep_chunks"),
    [
        pytest.param(256, 8, 2, 2, id="e256-k8-prep2"),
        pytest.param(1024, 64, 64, 0, id="e1024-k64-noprep"),
    ],
)
def test_offline_fused_simt_amd_compile_zero_spills(
    block_e: int,
    block_k_out: int,
    block_s: int,
    prep_chunks: int,
) -> None:
    """Verify 0-spill AMD RDNA4 offline compilation, store drain, atomic reset, and LDS fences."""
    arch_tbl = amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1201"))
    assert arch_tbl is not None
    num_warps = arch_tbl.simt.num_warps
    source = ASTSource(
        fn=moe_router_splitk_simt_kernel,
        signature=_FUSED_SIMT_SIG,
        constexprs={
            "split_k": 4,
            "block_m": 1,
            "block_k": 1024,
            "has_shared_gate": True,
            "k_contiguous": True,
            "k_aligned": True,
            "use_pdl": False,
            "group_size": 64 if prep_chunks > 0 else 256,
            "prep_block_size": num_warps * 256 if prep_chunks > 0 else 1024,
            "prep_chunks": prep_chunks,
            "has_static_scale": False,
            "accelerator_backend": "hip",
            "fuse_topk": True,
            "block_e": block_e,
            "block_k_out": block_k_out,
            "block_s": block_s,
            "is_sigmoid": True,
            "renormalize": True,
            "has_bias": True,
            "has_corr": True,
            "has_shared": True,
        },
    )
    options: dict[str, object] = {
        "num_warps": num_warps,
        "num_stages": 1,
        **lds_only_fence_options(True),
    }
    compiled = compile_and_assert_zero_spills(
        source,
        hip_target("gfx1201"),
        options,
        max_vgpr_spills=0,
        max_sgpr_spills=0,
        max_private_scratch_bytes=0,
        check_global_scratch=True,
        context=f"gfx1201-e{block_e}-w{num_warps}",
    )
    amdgcn = compiled.asm["amdgcn"]
    assert isinstance(amdgcn, str)
    assert "global_atomic_add_u32" in amdgcn
    assert "global_atomic_swap_b32" in amdgcn
    assert "s_wait_storecnt 0x0" in amdgcn
    assert "global_inv scope:SCOPE_DEV" in amdgcn
    # Only the arrive-last device-scope acq_rel atomic emits global_inv; LDS barriers stay local.
    if rocm_fences_only_lds():
        assert amdgcn.count("global_inv") == 1


@pytest.mark.parametrize(
    ("target", "use_pdl"),
    [
        pytest.param(cuda_target(80), False, id="sm80"),
        pytest.param(cuda_target(120), True, id="sm120-pdl"),
        pytest.param(hip_target("gfx1201"), False, marks=REQUIRES_LINUX_HIP, id="gfx1201"),
    ],
)
def test_offline_production_tc_and_topk_compile_zero_spills(
    target: object,
    use_pdl: bool,
) -> None:
    """Verify every shipped V2 TC WaveSchedule tile and Stage-2 topk config compiles 0-spill."""
    acc = AcceleratorTarget.from_compiler_target(target)
    arch_tbl = (
        nv_tuning.resolve_arch_tuning(acc)
        if acc.is_nvidia_cuda
        else amd_tuning.resolve_arch_tuning(acc)
    )
    assert arch_tbl is not None
    extra_opts: dict[str, object] = (
        lds_only_fence_options(True)
        if acc.is_amd_hip
        else ({"launch_pdl": True} if use_pdl else {})
    )
    hip_tc_kwargs: dict[str, object] = (
        {
            "max_vgpr_spills": 0,
            "max_sgpr_spills": None,
            "max_private_scratch_bytes": 0,
            "check_global_scratch": True,
            "check_lds_only_fences": True,
        }
        if acc.is_amd_hip
        else {}
    )
    hip_topk_kwargs: dict[str, object] = (
        {**hip_tc_kwargs, "max_sgpr_spills": 0} if acc.is_amd_hip else {}
    )

    for entry in arch_tbl.tc.tiles:
        tile = entry.config
        for k_aligned, prep_chunks, tag in (
            (True, 2, "prep2"),
            (False, 0, "unaligned"),
        ):
            tc_src = ASTSource(
                fn=moe_router_splitk_tc_kernel,
                signature=_TC_SIG,
                constexprs={
                    "split_k": 4,
                    "block_m": tile.block_m,
                    "block_n": tile.block_n,
                    "block_k": tile.block_k,
                    "k_contiguous": True,
                    "k_aligned": k_aligned,
                    "use_pdl": use_pdl,
                    "group_size": 256,
                    "prep_block_size": tile.num_warps * 256,
                    "prep_chunks": prep_chunks,
                    "has_static_scale": False,
                    "accelerator_backend": acc.backend,
                },
            )
            compile_and_assert_zero_spills(
                tc_src,
                target,  # type: ignore[arg-type]
                {"num_warps": tile.num_warps, "num_stages": tile.num_stages, **extra_opts},
                context=f"{acc.architecture}-tc-{tag}-{tile}",
                **hip_tc_kwargs,  # type: ignore[arg-type]
            )

    simt_fp32_src = ASTSource(
        fn=moe_router_splitk_simt_kernel,
        signature={**_FUSED_SIMT_SIG, "w_ptr": "*fp32"},
        constexprs={
            "split_k": 4,
            "block_m": 16,
            "block_k": arch_tbl.simt.block_size,
            "has_shared_gate": True,
            "k_contiguous": True,
            "k_aligned": False,
            "use_pdl": use_pdl,
            "group_size": 256,
            "prep_block_size": arch_tbl.simt.num_warps * 256,
            "prep_chunks": 2,
            "has_static_scale": False,
            "accelerator_backend": acc.backend,
            "fuse_topk": False,
            "block_e": 16,
            "block_k_out": 2,
            "block_s": 2,
            "is_sigmoid": False,
            "renormalize": False,
            "has_bias": False,
            "has_corr": False,
            "has_shared": False,
        },
    )
    compile_and_assert_zero_spills(
        simt_fp32_src,
        target,  # type: ignore[arg-type]
        {"num_warps": arch_tbl.simt.num_warps, "num_stages": 1, **extra_opts},
        context=f"{acc.architecture}-simt-fp32-{arch_tbl.simt}",
        **hip_topk_kwargs,  # type: ignore[arg-type]
    )

    topk_src = ASTSource(
        fn=moe_router_reduce_topk_kernel,
        signature=_TOPK_SIG,
        constexprs={
            "split_k": 4,
            "block_e": 2048,
            "block_k_out": 64,
            "block_s": 2,
            "block_sg_k": arch_tbl.topk.block_size,
            "is_sigmoid": True,
            "renormalize": True,
            "has_bias": True,
            "has_corr": True,
            "has_shared": True,
            "sg_mode": 2,
            "sg_k_contiguous": True,
            "use_pdl": use_pdl,
            "group_size": 256,
            "prep_block_size": arch_tbl.topk.num_warps * 256,
            "prep_chunks": 2,
            "has_static_scale": False,
            "accelerator_backend": acc.backend,
        },
    )
    compile_and_assert_zero_spills(
        topk_src,
        target,  # type: ignore[arg-type]
        {"num_warps": arch_tbl.topk.num_warps, **extra_opts},
        context=f"{acc.architecture}-topk-{arch_tbl.topk}",
        **hip_topk_kwargs,  # type: ignore[arg-type]
    )
