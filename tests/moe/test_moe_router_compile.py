"""Offline multi-target compile, spill, and barrier tests for ``moe_router``."""

from __future__ import annotations

import pytest
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels.ops._moe_router.kernels import moe_router_splitk_simt_kernel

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
    ("block_e", "block_k_out", "block_s", "num_warps", "prep_chunks"),
    [
        pytest.param(256, 8, 2, 4, 2, id="e256-k8-prep2-w4"),
        pytest.param(1024, 64, 64, 4, 0, id="e1024-k64-noprep-w4"),
    ],
)
def test_offline_fused_simt_nvidia_compile_zero_spills(
    arch: int,
    use_pdl: bool,
    block_e: int,
    block_k_out: int,
    block_s: int,
    num_warps: int,
    prep_chunks: int,
) -> None:
    """Verify 0-spill NVIDIA offline compilation, .cg coherence, atomic reset, and PDL."""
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
    ("block_e", "block_k_out", "block_s", "num_warps", "prep_chunks"),
    [
        pytest.param(256, 8, 2, 4, 2, id="e256-k8-prep2-w4"),
        pytest.param(1024, 64, 64, 4, 0, id="e1024-k64-noprep-w4"),
    ],
)
def test_offline_fused_simt_amd_compile_zero_spills(
    block_e: int,
    block_k_out: int,
    block_s: int,
    num_warps: int,
    prep_chunks: int,
) -> None:
    """Verify 0-spill AMD RDNA4 offline compilation, store drain, atomic reset, and LDS fences."""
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
        check_lds_only_fences=True,
        context=f"gfx1201-e{block_e}-w{num_warps}",
    )
    amdgcn = compiled.asm["amdgcn"]
    assert isinstance(amdgcn, str)
    assert "global_atomic_add_u32" in amdgcn
    assert "global_atomic_swap_b32" in amdgcn
    assert "s_wait_storecnt 0x0" in amdgcn
