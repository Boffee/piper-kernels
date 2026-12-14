"""Offline coverage of dense RDNA4 signed QK and mixed-sign PV lowering."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
import triton
from _compile_resources import REQUIRES_LINUX_HIP, assert_amdgcn_clean, hip_target
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._amd import kernels as amd_kernels
from piper_kernels.attention._piper._amd import launch as amd_launch
from piper_kernels.attention._piper._amd import tuning as amd_tuning

pytestmark = REQUIRES_LINUX_HIP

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
    llvm_fn_attrs=amd_launch.LLVM_FN_ATTRS,
):
    resolved_mode = ("causal" if causal else "none") if window_mode is None else window_mode
    arch = amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", architecture))
    assert arch is not None
    cfg = amd_tuning.match_attention_rule(
        arch.attention,
        head_dim=head_dim,
        window_mode=resolved_mode,
    )
    constants = {
        "query_heads_per_kv_head": 3,
        "head_dim": head_dim,
        "window_mode": resolved_mode,
        "wide_query_offsets": wide,
        "wide_context_offsets": wide,
        "store_lse": store_lse,
        "has_sink": has_sink,
        "peel_boundary": cfg.peel_boundary,
    }
    if not store_lse:
        constants["lse_ptr"] = None
    if not has_sink:
        constants["sinks_ptr"] = None
    kernel = amd_kernels.piper_attention_amd_kernel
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
        target=hip_target(architecture),
        options={"num_warps": 4, "num_stages": 1, "llvm_fn_attrs": llvm_fn_attrs},
    )


# Strength-2 orthogonal covering matrix instead of the 2x2x2x2 (16-case) Cartesian
# product: covers every pair of (head_dim, causal, dtype, wide), includes the default
# (bf16, causal=False, wide=False) specializations reused by the scalar-FMA test, and
# covers highest-pressure (D128, causal=True, wide=True).
_DENSE_AMD_COMPILE_CASES = [
    pytest.param(
        head_dim,
        causal,
        dtype,
        wide,
        id=(
            f"d{head_dim}-{'causal' if causal else 'noncausal'}-"
            f"{dtype}-{'wide' if wide else 'narrow'}"
        ),
    )
    for head_dim in (64, 128)
    for causal, dtype, wide in (
        (False, "bf16", False),
        (False, "fp16", True),
        (True, "bf16", True),
        (True, "fp16", False),
    )
]


@pytest.mark.parametrize(("head_dim", "causal", "dtype", "wide"), _DENSE_AMD_COMPILE_CASES)
def test_dense_amd_compilation(head_dim, causal, dtype, wide):
    compiled = _compile_dense_kernel("gfx1201", head_dim, causal, dtype, wide)
    amdgcn = assert_amdgcn_clean(compiled, check_lds_only_fences=True)
    instructions = [
        line.replace(" ", "") for line in amdgcn.splitlines() if "v_wmma_i32_16x16x16_iu8" in line
    ]
    assert any("0x3e22f983neg_lo:[1,1,0]" in line for line in instructions)
    assert any("0x3e22f983neg_lo:[1,0,0]" in line for line in instructions)
    assert all(",0neg_lo:[1,0,0]" not in line for line in instructions)
    assert all("clamp" not in line for line in instructions)
    assert compiled.asm["ttgir"].count("arith.truncf") == 1  # final output only
    # Non-ROCm builds leave Triton 3.9's warp-pipeline load barriers in place.
    if torch.version.hip is not None or not amd_compiler_workarounds.UNPINNED_WARP_PIPELINE_ATTRS:
        assert "global_load_b64" not in amdgcn
    assert amdgcn.count("v_div_scale_f32") == 2


def test_dense_amd_gfx1200_smoke_compilation():
    """Keep lightweight Gluon gfx1200 target coverage without doubling the variant matrix."""
    compiled = _compile_dense_kernel("gfx1200", head_dim=64)
    assert compiled.asm["hsaco"]
    assert "v_wmma_i32_16x16x16_iu8" in compiled.asm["amdgcn"]


def _compile_llvm_ir_with_scalar_fma(scalar_fma: bool, head_dim: int = 128) -> str:
    """Compile in-process when matching the active global; isolate overrides in a subprocess."""
    if scalar_fma is amd_compiler_workarounds.USE_SCALAR_FMA:
        return _compile_dense_kernel(head_dim=head_dim).asm["llir"]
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


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("store_lse", [False, True])
def test_dense_amd_windowed_compile_zero_spills(head_dim: int, store_lse: bool) -> None:
    compiled = _compile_dense_kernel(
        head_dim=head_dim,
        window_mode="windowed",
        store_lse=store_lse,
    )
    assert_amdgcn_clean(compiled, max_sgpr_spills=0, check_global_scratch=True)


@pytest.mark.parametrize(
    ("head_dim", "dtype", "mask_heads"),
    [
        pytest.param(64, torch.bfloat16, False, id="d64-bf16-nomask"),
        pytest.param(64, torch.float16, True, id="d64-fp16-maskheads"),
        pytest.param(128, torch.bfloat16, False, id="d128-bf16"),
        pytest.param(128, torch.float16, False, id="d128-fp16"),
    ],
)
def test_dense_amd_k1024_v1024_compile_zero_spills(
    head_dim: int, dtype: torch.dtype, mask_heads: bool
) -> None:
    key_compiled, value_compiled = amd_launch.compile_dense_quantize_kernels(
        hip_target("gfx1201"),
        dtype=dtype,
        head_dim=head_dim,
        mask_heads=mask_heads,
    )
    key_gcn = assert_amdgcn_clean(
        key_compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )
    value_gcn = assert_amdgcn_clean(
        value_compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )
    assert "ds_swizzle_b32" in key_gcn
    assert "global_load_b128" in key_gcn
    assert "global_load_b128" in value_gcn
    assert "global_store_b64" in value_gcn


# Covering matrix instead of the 2x3x2 (12-case) Cartesian product: covers every
# (head_dim, window_mode) pair and both store_lse flags on every head_dim and window_mode.
@pytest.mark.parametrize(
    ("head_dim", "window_mode", "store_lse"),
    [
        pytest.param(d, wm, lse, id=f"d{d}-{wm}-{'lse' if lse else 'nolse'}")
        for d, wm, lse in (
            (64, "none", False),
            (64, "causal", True),
            (64, "windowed", False),
            (128, "none", True),
            (128, "causal", False),
            (128, "windowed", True),
        )
    ],
)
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
    assert_amdgcn_clean(
        compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )


def test_dense_amd_k1024_v1024_gfx1200_smoke() -> None:
    key_compiled, value_compiled = amd_launch.compile_dense_quantize_kernels(
        hip_target("gfx1200"),
        dtype=torch.bfloat16,
        head_dim=128,
    )
    assert "ds_swizzle_b32" in assert_amdgcn_clean(
        key_compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )
    assert "global_store_b64" in assert_amdgcn_clean(
        value_compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )
