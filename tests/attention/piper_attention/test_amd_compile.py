"""Offline coverage of dense RDNA4 pinned-VOPD signed QK and mixed-sign PV lowering."""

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
    aligned_output=True,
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
        "aligned_output": aligned_output,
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


# Strength-2 orthogonal covering matrix across D=64/128/256, causal/noncausal,
# bf16/fp16, and narrow/wide offsets.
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
    for head_dim in (64, 128, 256)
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
    amdgcn = assert_amdgcn_clean(
        compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )
    instructions = [
        line.replace(" ", "") for line in amdgcn.splitlines() if "v_wmma_i32_16x16x16_iu8" in line
    ]
    if head_dim in (64, 128):
        assert any("0x3e22f983neg_lo:[1,1,0]" in line for line in instructions)
    else:
        assert any(",0neg_lo:[1,1,0]" in line for line in instructions)
    assert any("0x3e22f983neg_lo:[1,0,0]" in line for line in instructions)
    assert all(",0neg_lo:[1,0,0]" not in line for line in instructions)
    assert all("clamp" not in line for line in instructions)
    assert "v_dual_fmac_f32" in amdgcn
    assert "ds_load_b128" in amdgcn
    assert "global_store_b128" in amdgcn
    assert compiled.metadata.shared <= 8192
    # Non-ROCm builds leave Triton 3.9's warp-pipeline load barriers in place.
    if torch.version.hip is not None or not amd_compiler_workarounds.UNPINNED_WARP_PIPELINE_ATTRS:
        assert "global_load_b64" not in amdgcn


@pytest.mark.parametrize("head_dim", [64, 256])
def test_dense_amd_gfx1200_smoke_compilation(head_dim):
    """Keep lightweight Gluon gfx1200 target coverage without doubling the variant matrix."""
    compiled = _compile_dense_kernel("gfx1200", head_dim=head_dim)
    assert compiled.asm["hsaco"]
    amdgcn = assert_amdgcn_clean(
        compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )
    assert "v_wmma_i32_16x16x16_iu8" in amdgcn
    assert "global_store_b128" in amdgcn


def test_dense_amd_unaligned_output_compilation():
    """Verify strided/unaligned output path compiles cleanly without spills or scratch."""
    compiled = _compile_dense_kernel("gfx1201", head_dim=256, aligned_output=False)
    assert compiled.asm["hsaco"]
    assert_amdgcn_clean(
        compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )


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


@pytest.mark.parametrize("head_dim", [64, 128, 256])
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
        pytest.param(256, torch.bfloat16, False, id="d256-bf16"),
        pytest.param(256, torch.float16, False, id="d256-fp16"),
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


# Covering matrix across D=64/128/256, all window modes, and store_lse with sinks.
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
            (256, "none", False),
            (256, "causal", True),
            (256, "windowed", True),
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


@pytest.mark.parametrize("head_dim", [128, 256])
def test_dense_amd_k1024_v1024_gfx1200_smoke(head_dim: int) -> None:
    key_compiled, value_compiled = amd_launch.compile_dense_quantize_kernels(
        hip_target("gfx1200"),
        dtype=torch.bfloat16,
        head_dim=head_dim,
    )
    assert "ds_swizzle_b32" in assert_amdgcn_clean(
        key_compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )
    assert "global_store_b64" in assert_amdgcn_clean(
        value_compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )
