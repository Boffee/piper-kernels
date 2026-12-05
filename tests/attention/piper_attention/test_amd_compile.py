"""Offline coverage of dense RDNA4 signed QK and mixed-sign PV lowering."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import triton
from _accelerators import rocm_fences_only_lds
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels.attention._piper import _compile
from piper_kernels.attention._piper._amd import gluon as amd_gluon

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="ROCm support is Linux-only")

_PINNED_LOAD_BARRIER = "sched.barrier(i32 1)"


def _compile_dense_kernel(
    architecture="gfx1201",
    head_dim=128,
    causal=False,
    dtype="bf16",
    wide=False,
    *,
    window_mode=None,
    store_lse=False,
    has_sink=False,
    llvm_fn_attrs=amd_gluon._LLVM_FN_ATTRS,
):
    resolved_mode = ("causal" if causal else "none") if window_mode is None else window_mode
    constants = {
        "query_heads_per_kv_head": 3,
        "head_dim": head_dim,
        "window_mode": resolved_mode,
        "wide_query_offsets": wide,
        "wide_context_offsets": wide,
        "store_lse": store_lse,
        "has_sink": has_sink,
    }
    if not store_lse:
        constants["lse_ptr"] = None
    if not has_sink:
        constants["sinks_ptr"] = None
    kernel = amd_gluon._dense_piper_kernel
    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature["lse_ptr"] = "*fp32" if store_lse else "constexpr"
    signature["sinks_ptr"] = "*fp32" if has_sink else "constexpr"
    if has_sink:
        signature.update(stride_s="i64")
    if wide:
        signature["window_left"] = "i64"
        signature["window_right"] = "i64"
    signature.update(
        dict.fromkeys(
            (
                "query_scale_ptr",
                "key_scale_ptr",
                "key_center_ptr",
                "multiplier_ptr",
                "value_mean_ptr",
            ),
            "*fp32",
        )
    )
    signature.update(
        query_ptr="*i8",
        key_ptr="*i8",
        value_ptr="*i8",
        output_ptr=f"*{dtype}",
    )
    if wide:
        signature.update(
            dict.fromkeys(
                ("query_start", "global_query_start", "stride_ob", "stride_oh", "stride_om"),
                "i64",
            )
        )
    return triton.compile(
        GluonASTSource(kernel, signature, constexprs=constants),
        target=GPUTarget("hip", architecture, 32),
        options={"num_warps": 4, "num_stages": 1, "llvm_fn_attrs": llvm_fn_attrs},
    )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("wide", [False, True])
def test_dense_amd_compilation(head_dim, causal, dtype, wide):
    compiled = _compile_dense_kernel("gfx1201", head_dim, causal, dtype, wide)
    assert compiled.asm["hsaco"]
    instructions = [
        line.replace(" ", "")
        for line in compiled.asm["amdgcn"].splitlines()
        if "v_wmma_i32_16x16x16_iu8" in line
    ]
    assert any("0x3e22f983neg_lo:[1,1,0]" in line for line in instructions)
    assert any("0x3e22f983neg_lo:[1,0,0]" in line for line in instructions)
    assert all(",0neg_lo:[1,0,0]" not in line for line in instructions)
    assert all("clamp" not in line for line in instructions)
    assert compiled.asm["ttgir"].count("arith.truncf") == 1  # final output only
    if rocm_fences_only_lds():
        assert "global_inv" not in compiled.asm["amdgcn"]
    # Non-ROCm builds leave Triton 3.9's warp-pipeline load barriers in place.
    if torch.version.hip is not None or not amd_compiler_workarounds.UNPINNED_WARP_PIPELINE_ATTRS:
        assert "global_load_b64" not in compiled.asm["amdgcn"]
    assert compiled.asm["amdgcn"].count("v_div_scale_f32") == 2
    assert re.search(r"amdhsa_private_segment_fixed_size\s+0\b", compiled.asm["amdgcn"])


def test_dense_amd_gfx1200_smoke_compilation():
    """Keep lightweight Gluon gfx1200 target coverage without doubling the variant matrix."""
    compiled = _compile_dense_kernel("gfx1200", head_dim=64)
    assert compiled.asm["hsaco"]
    assert "v_wmma_i32_16x16x16_iu8" in compiled.asm["amdgcn"]


def _compile_llvm_ir_with_scalar_fma(scalar_fma: bool, head_dim: int = 128) -> str:
    """Compile in a fresh process: Triton keys kernels on globals at first compile."""
    tests_root = Path(__file__).resolve().parents[2]
    script = f"""
import sys
from triton.experimental.gluon import language as gl
from piper_kernels.attention._kernels.piper._amd import fragments

fragments._SCALAR_FMA = gl.constexpr({scalar_fma!r})
sys.path.insert(0, {str(tests_root)!r})
from attention.piper_attention.test_amd_compile import _compile_dense_kernel

sys.stdout.write(_compile_dense_kernel(head_dim={head_dim}).asm["llir"])
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("head_dim", [64, 128])
def test_dense_amd_scalar_fma_emits_no_vector_fma(head_dim):
    llvm_ir = _compile_llvm_ir_with_scalar_fma(True, head_dim)
    # RDNA4 has no packed FP32 FMA, so vector FMAs would only add register pressure.
    assert "@llvm.fma.v" not in llvm_ir
    assert "v_fma_f32 $0, $1, $2, $3" in llvm_ir  # block_max score scaling


@pytest.mark.skipif(
    not amd_compiler_workarounds.USE_SCALAR_FMA,
    reason="the installed Triton keeps these FMAs scalar",
)
def test_dense_amd_plain_fma_is_still_vectorized():
    # When this fails, the installed Triton no longer vectorizes these FMAs:
    # retire USE_SCALAR_FMA as amd_compiler_workarounds describes.
    assert "@llvm.fma.v" in _compile_llvm_ir_with_scalar_fma(False)


@pytest.mark.skipif(
    torch.version.hip is None or not amd_compiler_workarounds.UNPINNED_WARP_PIPELINE_ATTRS,
    reason="requires a ROCm build whose Triton pins warp-pipeline memory operations",
)
def test_dense_amd_launch_attributes_unpin_warp_pipeline_loads():
    pinned = _compile_dense_kernel(llvm_fn_attrs=(("target-features", "-cumode"),))
    unpinned = _compile_dense_kernel()
    # The first check fails if Triton changes how it pins loads, which would
    # otherwise silently disable the workaround, or stops pinning them: then
    # retire the workaround as amd_compiler_workarounds describes.
    assert _PINNED_LOAD_BARRIER in pinned.asm["llir"]
    assert _PINNED_LOAD_BARRIER not in unpinned.asm["llir"]
    assert "sched_barrier mask(0x00000001)" not in unpinned.asm["amdgcn"]


def _assert_zero_spills_amdgcn(compiled, *, check_sgpr_spills: bool = True) -> str:
    assert compiled.asm["hsaco"]
    assert compiled.metadata.global_scratch_size == 0
    amdgcn = compiled.asm["amdgcn"]
    if rocm_fences_only_lds():
        assert "global_inv" not in amdgcn
    vgpr_spills = re.search(r"vgpr_spill[^:]*:\s*(\d+)", amdgcn)
    sgpr_spills = re.search(r"sgpr_spill[^:]*:\s*(\d+)", amdgcn)
    priv_size = re.search(r"amdhsa_private_segment_fixed_size\s+(\d+)", amdgcn)
    assert vgpr_spills is not None
    assert int(vgpr_spills.group(1)) == 0
    assert sgpr_spills is not None
    if check_sgpr_spills:
        assert int(sgpr_spills.group(1)) == 0
    assert priv_size is not None
    assert int(priv_size.group(1)) == 0
    return amdgcn


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("store_lse", [False, True])
def test_dense_amd_windowed_compile_zero_spills(head_dim: int, store_lse: bool) -> None:
    compiled = _compile_dense_kernel(
        head_dim=head_dim,
        window_mode="windowed",
        store_lse=store_lse,
    )
    amdgcn = compiled.asm["amdgcn"]
    assert compiled.asm["hsaco"]
    assert compiled.metadata.global_scratch_size == 0
    vgpr_spills = re.search(r"vgpr_spill[^:]*:\s*(\d+)", amdgcn)
    sgpr_spills = re.search(r"sgpr_spill[^:]*:\s*(\d+)", amdgcn)
    assert vgpr_spills is not None
    assert int(vgpr_spills.group(1)) == 0
    assert sgpr_spills is not None
    assert int(sgpr_spills.group(1)) == 0


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dense_amd_k1024_v1024_compile_zero_spills(head_dim: int, dtype: torch.dtype) -> None:
    target = GPUTarget("hip", "gfx1201", 32)
    for mask_heads in (False, True) if head_dim == 64 else (False,):
        key_compiled, value_compiled = _compile.compile_amd_dense_quantize_kernels(
            target,
            dtype=dtype,
            head_dim=head_dim,
            mask_heads=mask_heads,
        )
        key_gcn = _assert_zero_spills_amdgcn(key_compiled, check_sgpr_spills=True)
        value_gcn = _assert_zero_spills_amdgcn(value_compiled, check_sgpr_spills=True)
        assert "ds_swizzle_b32" in key_gcn
        assert "global_load_b128" in key_gcn
        assert "global_load_b128" in value_gcn
        assert "global_store_b64" in value_gcn


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("window_mode", ["none", "causal", "windowed"])
@pytest.mark.parametrize("store_lse", [False, True])
def test_dense_amd_sinks_compile_zero_spills(
    head_dim: int,
    window_mode: str,
    store_lse: bool,
) -> None:
    compiled = _compile_dense_kernel(
        head_dim=head_dim,
        window_mode=window_mode,
        store_lse=store_lse,
        has_sink=True,
    )
    _assert_zero_spills_amdgcn(compiled, check_sgpr_spills=True)


def test_dense_amd_k1024_v1024_gfx1200_smoke() -> None:
    key_compiled, value_compiled = _compile.compile_amd_dense_quantize_kernels(
        GPUTarget("hip", "gfx1200", 32),
        dtype=torch.bfloat16,
        head_dim=128,
    )
    assert "ds_swizzle_b32" in _assert_zero_spills_amdgcn(key_compiled, check_sgpr_spills=True)
    assert "global_store_b64" in _assert_zero_spills_amdgcn(value_compiled, check_sgpr_spills=True)
