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
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper import _compile
from piper_kernels.attention._piper._amd import gluon as amd_gluon
from piper_kernels.attention._trellis_kv import _pool as _trellis_pool
from piper_kernels.attention._trellis_kv import triton as _trellis_triton
from piper_kernels.attention._trellis_kv._amd import backend as _trellis_amd_backend
from piper_kernels.attention._trellis_kv._amd import kernels as _trellis_amd_kernels
from piper_kernels.attention._trellis_kv._amd import tuning as _trellis_amd_tuning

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


# Strength-2 orthogonal covering matrix instead of the 2x2x2x2 (16-case) Cartesian
# product: covers every pair of (head_dim, causal, dtype, wide), includes the default
# (bf16, causal=False, wide=False) specializations reused by the scalar-FMA test, and
# covers highest-pressure (D128, causal=True, wide=True).
_DENSE_AMD_COMPILE_CASES = [
    pytest.param(64, False, "bf16", False, id="d64-noncausal-bf16-narrow"),
    pytest.param(64, False, "fp16", True, id="d64-noncausal-fp16-wide"),
    pytest.param(64, True, "bf16", True, id="d64-causal-bf16-wide"),
    pytest.param(64, True, "fp16", False, id="d64-causal-fp16-narrow"),
    pytest.param(128, False, "bf16", False, id="d128-noncausal-bf16-narrow"),
    pytest.param(128, False, "fp16", True, id="d128-noncausal-fp16-wide"),
    pytest.param(128, True, "bf16", True, id="d128-causal-bf16-wide"),
    pytest.param(128, True, "fp16", False, id="d128-causal-fp16-narrow"),
]


@pytest.mark.parametrize(("head_dim", "causal", "dtype", "wide"), _DENSE_AMD_COMPILE_CASES)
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


def _assert_zero_spills_amdgcn(
    compiled,
    *,
    check_sgpr_spills: bool = True,
    check_global_inv: bool = True,
) -> str:
    assert compiled.asm["hsaco"]
    assert compiled.metadata.global_scratch_size == 0
    amdgcn = compiled.asm["amdgcn"]
    if check_global_inv and rocm_fences_only_lds():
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
    target = GPUTarget("hip", "gfx1201", 32)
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


# Covering matrix instead of the 2x3x2 (12-case) Cartesian product: covers every
# (head_dim, window_mode) pair and both store_lse flags on every head_dim and window_mode.
@pytest.mark.parametrize(
    ("head_dim", "window_mode", "store_lse"),
    [
        pytest.param(64, "none", False, id="d64-none-nolse"),
        pytest.param(64, "causal", True, id="d64-causal-lse"),
        pytest.param(64, "windowed", False, id="d64-windowed-nolse"),
        pytest.param(128, "none", True, id="d128-none-lse"),
        pytest.param(128, "causal", False, id="d128-causal-nolse"),
        pytest.param(128, "windowed", True, id="d128-windowed-lse"),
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
    _assert_zero_spills_amdgcn(compiled, check_sgpr_spills=True)


def test_dense_amd_k1024_v1024_gfx1200_smoke() -> None:
    key_compiled, value_compiled = _compile.compile_amd_dense_quantize_kernels(
        GPUTarget("hip", "gfx1200", 32),
        dtype=torch.bfloat16,
        head_dim=128,
    )
    assert "ds_swizzle_b32" in _assert_zero_spills_amdgcn(key_compiled, check_sgpr_spills=True)
    assert "global_store_b64" in _assert_zero_spills_amdgcn(value_compiled, check_sgpr_spills=True)


_TRELLIS_M0_AMD_SIG: dict[str, str] = {
    "q_int8_ptr": "*i8",
    "q_scale_ptr": "*fp32",
    "k_bs_ptr": "*u32",
    "k_scale_ptr": "*fp32",
    "v_bs_ptr": "*u32",
    "v_scale_ptr": "*fp32",
    "page_table_ptr": "*i32",
    "num_pages_ptr": "*i32",
    "blk_table_ptr": "*i32",
    "num_blocks_ptr": "*i32",
    "tail_len_ptr": "*i32",
    "q_offsets_ptr": "*i32",
    "union_mask_ptr": "*i32",
    "union_cnt_ptr": "*i32",
    "out_rot_ptr": "*fp32",
    "lse_ptr": "*fp32",
    "k_bs_s0": "i64",
    "k_sc_s0": "i64",
    "v_bs_s0": "i64",
    "v_sc_s0": "i64",
    "pt_sb": "i64",
    "pt_sp": "i64",
    "bt_s0": "i64",
    "bt_s1": "i64",
    "bt_sq": "i64",
    "nb_sb": "i64",
    "nb_sh": "i64",
    "nb_sq": "i64",
    "seq_q": "i32",
    "M_pad": "i32",
    "num_pool_pages": "i32",
    "max_pages": "i32",
    "max_blocks": "i32",
    "tail_cap": "i32",
    "window_left": "i64",
    "window_right": "i64",
    "q_offset_scalar": "i64",
    "split_k": "i32",
    "H_eff": "i32",
    "n_union_groups": "i32",
}
_TRELLIS_M0_AMD_ATTRS = {(idx,): [["tt.divisibility", 16]] for idx in range(16)}


def _compile_trellis_m0_amd(  # noqa: PLR0913 - test helper parameters
    architecture: str,
    *,
    head_dim: int,
    k_bpw: int,
    v_bpw: int,
    sparse: bool,
    per_query: bool,
    windowed: bool,
    is_fallback: bool = False,
    page_tokens: int = 64,
    has_page_table: bool = True,
    gqa: int = 8,
):
    arch = _trellis_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", architecture))
    assert arch is not None
    frozen = _trellis_amd_tuning.match_rule(arch.frozen.rules, head_dim=head_dim, m=8)
    return triton.compile(
        GluonASTSource(
            _trellis_amd_kernels.trellis_decode_m0_amd_kernel,
            _TRELLIS_M0_AMD_SIG,
            constexprs={
                "GQA": gqa,
                "PACK_GQA": True,
                "HAS_PAGE_TABLE": has_page_table,
                "IS_SPARSE_BLK4": sparse,
                "SPARSE_PER_HEAD": sparse,
                "SPARSE_PER_QUERY": per_query,
                "HAS_Q_OFFSETS": False,
                "HAS_WIN_LEFT": windowed,
                "HAS_WIN_RIGHT": windowed,
                "HAS_TAIL_LEN": windowed,
                "BLOCK_M": 16,
                "HEAD_DIM": head_dim,
                "PAGE_TOK": page_tokens,
                "K_BPW": k_bpw,
                "V_BPW": v_bpw,
                "L_BITS": 11,
                "HAS_UNION_MASK": False,
                "SPARSE_GROUP_Q": 8 if is_fallback else 1,
                "IS_FALLBACK_M0": is_fallback,
                "FALLBACK_M_PAD": 64 if is_fallback else 1,
                "HAS_FROZEN_PAGE_CAP": sparse,
            },
            attrs=_TRELLIS_M0_AMD_ATTRS,
        ),
        target=GPUTarget("hip", architecture, 32),
        options={
            "num_warps": frozen.warps,
            "num_stages": 1,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )


@pytest.mark.parametrize(
    (
        "head_dim",
        "k_bpw",
        "v_bpw",
        "sparse",
        "per_query",
        "windowed",
        "is_fallback",
        "page_tokens",
        "has_page_table",
    ),
    [
        pytest.param(128, 4, 4, False, False, False, False, 64, True, id="m0_d128_k4_dense"),
        pytest.param(128, 3, 3, True, False, False, False, 64, True, id="m0_d128_k3_sparse"),
        pytest.param(128, 4, 4, True, False, False, False, 4, False, id="m0_d128_k4_pt4_nopt"),
        pytest.param(128, 6, 6, False, False, True, False, 64, True, id="m0_d128_k6_win"),
        pytest.param(128, 4, 4, True, True, False, False, 64, True, id="m0_d128_k4_sparse_pq"),
        pytest.param(256, 4, 4, False, False, False, False, 64, True, id="m0_d256_k4_dense"),
        pytest.param(256, 5, 5, True, False, False, False, 64, True, id="m0_d256_k5_sparse"),
        pytest.param(256, 4, 4, True, False, False, False, 4, False, id="m0_d256_k4_pt4_nopt"),
        pytest.param(256, 6, 6, False, False, True, False, 64, True, id="m0_d256_k6_win"),
        pytest.param(256, 4, 4, True, True, True, False, 64, True, id="m0_d256_k4_sparse_pq_win"),
        pytest.param(256, 6, 6, True, True, True, True, 64, True, id="m0_d256_k6_fallback_win"),
    ],
)
def test_trellis_kv_amd_decode_m0_compile_zero_spills(
    head_dim: int,
    k_bpw: int,
    v_bpw: int,
    sparse: bool,
    per_query: bool,
    windowed: bool,
    is_fallback: bool,
    page_tokens: int,
    has_page_table: bool,
) -> None:
    compiled = _compile_trellis_m0_amd(
        "gfx1201",
        head_dim=head_dim,
        k_bpw=k_bpw,
        v_bpw=v_bpw,
        sparse=sparse,
        per_query=per_query,
        windowed=windowed,
        is_fallback=is_fallback,
        page_tokens=page_tokens,
        has_page_table=has_page_table,
    )
    _assert_zero_spills_amdgcn(compiled, check_sgpr_spills=True)
    isa = compiled.asm["amdgcn"]
    assert "global_store_b128" in isa, "Expected vectorized global_store_b128 epilogue stores"
    max_bar = 2 if head_dim == 256 else 0
    assert isa.count("s_barrier_wait") <= max_bar, (
        f"Expected <={max_bar} s_barrier_wait for D={head_dim}, got {isa.count('s_barrier_wait')}"
    )
    assert isa.count("s_and_saveexec_b32") <= 4, (
        f"Expected branchless hot-loop loads (<=4 s_and_saveexec_b32), "
        f"got {isa.count('s_and_saveexec_b32')}"
    )


@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_amd_decode_m0_multi_block_per_query_zero_spills(head_dim: int) -> None:
    """Verify MODE 0 sparse per-query with GQA > 16 (M_BLOCKS_PER_Q > 1) compiles cleanly."""
    compiled = _compile_trellis_m0_amd(
        "gfx1201",
        head_dim=head_dim,
        k_bpw=4,
        v_bpw=4,
        sparse=True,
        per_query=True,
        windowed=False,
        gqa=24,
    )
    _assert_zero_spills_amdgcn(compiled, check_sgpr_spills=True)


_FUSED_TAIL_AMD_SIG: dict[str, str] = {
    "q_ptr": "*bf16",
    "tk_ptr": "*bf16",
    "tv_ptr": "*bf16",
    "tail_len_ptr": "*i32",
    "tail_mask_ptr": "*i32",
    "q_sb": "i64",
    "q_sh": "i64",
    "q_ss": "i64",
    "tk_sb": "i64",
    "tk_sh": "i64",
    "tk_st": "i64",
    "tv_sb": "i64",
    "tv_sh": "i64",
    "tv_st": "i64",
    "tm_sb": "i64",
    "tm_sh": "i64",
    "tm_sq": "i64",
    "tail_cap": "i32",
    "sm_scale_log2": "fp32",
    "tail_left": "i64",
    "tail_right": "i64",
}

_TRELLIS_REDUCE_AMD_SIG: dict[str, str] = {
    "out_rot_ptr": "*fp32",
    "lse_ptr": "*fp32",
    "tail_out_ptr": "*fp32",
    "tail_lse_ptr": "*fp32",
    "sinks_ptr": "*fp32",
    "final_out_ptr": "*bf16",
    "final_lse_ptr": "*fp32",
    "sinks_stride": "i64",
    "Hq": "i32",
    "Hkv": "i32",
    "seq_q": "i32",
    "M_pad": "i32",
    "split_k": "i32",
    "M_pad_tail": "i32",
    "tail_split_k": "i32",
    "gate_ptr": "*bf16",
    "gate_sb": "i64",
    "gate_sq": "i64",
    "gate_sh": "i64",
    "gate_sd": "i64",
    "rot_buf_ptr": "*fp32",
    "grp_amax_ptr": "*fp32",
    "done_cnt_ptr": "*i32",
    "static_scale_ptr": "*fp32",
    "scale_ptr": "*fp32",
    **_FUSED_TAIL_AMD_SIG,
}


def _compile_reduce_convrot_amd(
    architecture: str,
    *,
    head_dim: int,
    group_size: int,
    static_scale: bool,
    num_heads_pad: int = 16,
    block_s: int = 32,
    num_warps: int = 8,
    frozen_flat: bool = False,
    fused_tail: bool = False,
    has_frozen: bool = True,
):
    needs_stride64 = (group_size == 256) and (head_dim == 128)
    use_last_cta_quant = (not static_scale) or needs_stride64
    convrot_sig = {**_TRELLIS_REDUCE_AMD_SIG, "final_out_ptr": "*i8"}
    return triton.compile(
        ASTSource(
            _trellis_triton._split_kv_reduce_unrotate_kernel,
            convrot_sig,
            constexprs={
                "GQA": 8,
                "PACK_GQA": True,
                "D": head_dim,
                "HAS_FROZEN": has_frozen,
                "HAS_TAIL": True,
                "HAS_SINKS": True,
                "BLOCK_S": block_s,
                "FROZEN_PER_QUERY": has_frozen and (not frozen_flat),
                "M_PAD_PER_Q": 16,
                "FROZEN_GROUP_Q": 8,
                "FROZEN_FLAT": frozen_flat,
                "HAS_GATE": True,
                "GATE_IS_SCALAR": False,
                "GATE_CONTIG_D": True,
                "CONVROT_H4_GROUPS": min(group_size, head_dim),
                "NEEDS_STRIDE64": needs_stride64,
                "HAS_STATIC_SCALE": static_scale,
                "USE_LAST_CTA_QUANT": use_last_cta_quant,
                "NUM_HEADS_PAD": num_heads_pad,
                "ACCEL_BACKEND": "hip",
                "RECIP_SCALE": True,
                "PDL_WAIT": False,
                "PDL_LAUNCH_DEPENDENTS": False,
                "PDL_MAX_GRID_X": 0,
                "FUSED_TAIL": fused_tail,
                "HAS_TAIL_LEFT": fused_tail,
                "HAS_TAIL_RIGHT": fused_tail,
                "SPARSE_TAIL": fused_tail,
                "SPARSE_PER_HEAD": fused_tail,
                "SPARSE_PER_QUERY": fused_tail,
            },
            attrs={(idx,): [["tt.divisibility", 16]] for idx in range(7)},
        ),
        target=GPUTarget("hip", architecture, 32),
        options={"num_warps": num_warps, **amd_compiler_workarounds.lds_only_fence_options(True)},
    )


_TRELLIS_LIVE_TAIL_AMD_SIG: dict[str, str] = {
    "q_ptr": "*bf16",
    "tk_ptr": "*bf16",
    "tv_ptr": "*bf16",
    "tail_len_ptr": "*i32",
    "tail_out_ptr": "*fp32",
    "tail_lse_ptr": "*fp32",
    "q_sb": "i64",
    "q_sh": "i64",
    "q_ss": "i64",
    "tk_sb": "i64",
    "tk_sh": "i64",
    "tk_st": "i64",
    "tv_sb": "i64",
    "tv_sh": "i64",
    "tv_st": "i64",
    "seq_q": "i32",
    "tail_cap": "i32",
    "M_pad_tail": "i32",
    "tail_split_k": "i32",
    "H_eff": "i32",
    "sm_scale": "fp32",
    "tail_left": "i64",
    "tail_right": "i64",
    "tail_mask_ptr": "*i32",
    "tm_sb": "i64",
    "tm_sh": "i64",
    "tm_sq": "i64",
    "mask_words": "i32",
}
_TRELLIS_LIVE_TAIL_AMD_ATTRS = {(idx,): [["tt.divisibility", 16]] for idx in range(6)}


def _unique_amd_tail_rule_probes(
    rules: tuple[_trellis_amd_tuning.Rule[_trellis_amd_tuning.TailConfig], ...],
) -> list[tuple[int, int]]:
    """Derive one ``(head_dim, m_real)`` probe per distinct ``(head_dim, TailConfig)`` rule."""
    probes: list[tuple[int, int]] = []
    for head_dim in (128, 256):
        prev_max_m = 0
        seen: set[_trellis_amd_tuning.TailConfig] = set()
        for rule in rules:
            if rule.d != head_dim:
                continue
            if rule.max_m is None:
                m_real = max(256, prev_max_m + 1)
            else:
                m_real = 8 if prev_max_m < 8 <= rule.max_m else rule.max_m
                prev_max_m = max(prev_max_m, rule.max_m)
            assert _trellis_amd_tuning.match_rule(rules, head_dim=head_dim, m=m_real) == rule.cfg
            if rule.cfg not in seen:
                seen.add(rule.cfg)
                probes.append((head_dim, m_real))
    return probes


_TRELLIS_LIVE_TAIL_AMD_HEAD_M_RAW = _unique_amd_tail_rule_probes(
    _trellis_amd_tuning.ARCH_TUNINGS["gfx1201"].tail.rules
)
_TRELLIS_LIVE_TAIL_AMD_HEAD_M_CASES = [
    pytest.param(head_dim, m_real, id=f"d{head_dim}-m{m_real}")
    for head_dim, m_real in _TRELLIS_LIVE_TAIL_AMD_HEAD_M_RAW
]


@pytest.mark.parametrize(("head_dim", "m_real"), _TRELLIS_LIVE_TAIL_AMD_HEAD_M_CASES)
@pytest.mark.parametrize(
    ("sparse_tail", "sparse_pq"),
    [
        pytest.param(False, False, id="dense"),
        pytest.param(True, False, id="sparse"),
        pytest.param(True, True, id="sparse_pq"),
    ],
)
def test_trellis_kv_amd_live_tail_zero_spills(
    head_dim: int, m_real: int, sparse_tail: bool, sparse_pq: bool
) -> None:
    target = GPUTarget("hip", "gfx1201", 32)
    arch = _trellis_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1201"))
    assert arch is not None
    tail = _trellis_amd_tuning.match_rule(arch.tail.rules, head_dim=head_dim, m=m_real)
    compiled = triton.compile(
        ASTSource(
            _trellis_triton._live_tail_attn_kernel,
            _TRELLIS_LIVE_TAIL_AMD_SIG,
            constexprs={
                "GQA": 8,
                "PACK_GQA": True,
                "HAS_LEFT": True,
                "HAS_RIGHT": True,
                "BLOCK_M": tail.bm,
                "BLOCK_N": tail.bn,
                "D": head_dim,
                "SPARSE_TAIL": sparse_tail,
                "SPARSE_PER_HEAD": sparse_tail,
                "SPARSE_PER_QUERY": sparse_pq,
            },
            attrs=_TRELLIS_LIVE_TAIL_AMD_ATTRS,
        ),
        target=target,
        options={"num_warps": tail.warps, "num_stages": tail.stages},
    )
    _assert_zero_spills_amdgcn(compiled, check_sgpr_spills=True, check_global_inv=False)


_TRELLIS_PREP_Q_AMD_SIG: dict[str, str] = {
    "q_ptr": "*bf16",
    "q_int8_ptr": "*i8",
    "q_scale_ptr": "*fp32",
    "q_sb": "i64",
    "q_sh": "i64",
    "q_ss": "i64",
    "Hq": "i32",
    "Hkv": "i32",
    "seq_q": "i32",
    "M_pad": "i32",
    "sm_scale": "fp32",
    "q_prep_ctas": "i64",
    "num_pages_ptr": "*i32",
    "bt_ptr": "*i32",
    "nb_ptr": "*i32",
    "tail_mask_ptr": "*i32",
    "bt_sb": "i64",
    "bt_sh": "i64",
    "bt_sq": "i64",
    "nb_sb": "i64",
    "nb_sq": "i64",
    "max_pages": "i32",
    "max_blocks": "i32",
    "tail_mask_words": "i32",
    "done_cnt_ptr": "*i32",
    "total_tokens": "i32",
}
_TRELLIS_PREP_Q_AMD_ATTRS = {(idx,): [["tt.divisibility", 16]] for idx in (0, 1, 2, 12, 13, 14, 15)}


@pytest.mark.parametrize(
    ("head_dim", "has_q", "has_tm", "spq", "sph", "zero_done"),
    [
        pytest.param(128, True, False, False, False, False, id="d128-q-only"),
        pytest.param(128, True, False, False, False, True, id="d128-q-zero"),
        pytest.param(128, True, True, False, False, True, id="d128-q-tm"),
        pytest.param(128, True, True, True, False, False, id="d128-q-tm-pq"),
        pytest.param(128, True, True, True, True, True, id="d128-q-tm-pq-ph-zero"),
        pytest.param(128, False, True, True, True, True, id="d128-tm-only"),
        pytest.param(256, True, False, False, False, True, id="d256-q-zero"),
        pytest.param(256, True, True, True, True, True, id="d256-q-tm-pq-ph-zero"),
    ],
)
def test_trellis_kv_amd_prep_query_zero_spills(
    head_dim: int,
    has_q: bool,
    has_tm: bool,
    spq: bool,
    sph: bool,
    zero_done: bool,
) -> None:
    compiled_pq = triton.compile(
        ASTSource(
            _trellis_triton._prep_query_int8_kernel,
            _TRELLIS_PREP_Q_AMD_SIG,
            constexprs={
                "GQA": 8,
                "PACK_GQA": True,
                "D": head_dim,
                "PACK_PER_QUERY": False,
                "M_PAD_PER_Q": 1,
                "FROZEN_GROUP_Q": 1,
                "PDL_LAUNCH_DEPENDENTS": False,
                "PDL_MAX_GRID_X": 256,
                "HAS_Q_PREP": has_q,
                "HAS_TAIL_MASK": has_tm,
                "SPARSE_PER_HEAD": sph,
                "SPARSE_PER_QUERY": spq,
                "BLKS4_PER_PAGE": 16,
                "ZERO_DONE_CNT": zero_done,
            },
            attrs=_TRELLIS_PREP_Q_AMD_ATTRS,
        ),
        target=GPUTarget("hip", "gfx1201", 32),
        options={"num_warps": 1},
    )
    _assert_zero_spills_amdgcn(compiled_pq, check_sgpr_spills=True, check_global_inv=False)


def test_trellis_kv_amd_sparse_union_hash_zero_spills() -> None:
    union_sig = {
        "bt_ptr": "*i32",
        "nb_ptr": "*i32",
        "q_offsets_ptr": "*i32",
        "out_blk_ptr": "*i32",
        "out_mask_ptr": "*i32",
        "out_cnt_ptr": "*i32",
        "bt_sb": "i64",
        "bt_sh": "i64",
        "bt_sq": "i64",
        "nb_sb": "i64",
        "nb_sq": "i64",
        "seq_q": "i32",
        "max_blocks": "i32",
        "max_valid_blk": "i32",
        "u_cap": "i32",
        "win_left": "i64",
        "win_right": "i64",
        "q_offset_scalar": "i64",
        "num_pages_ptr": "*i32",
        "max_pages": "i32",
    }
    compiled_uh = triton.compile(
        GluonASTSource(
            _trellis_amd_kernels.build_sparse_union_hash_amd_kernel,
            union_sig,
            constexprs={
                "G_Q": 16,
                "HASH_CAP": _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_CAP,
                "MASK_WORDS": 2,
                "SPARSE_PER_HEAD": True,
                "H_KV": 4,
                "HAS_Q_OFFSETS": True,
                "HAS_WIN_LEFT": True,
                "HAS_WIN_RIGHT": True,
                "NUM_WARPS": _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_WARPS,
                "BLKS4_PER_PAGE": 16,
                "HAS_FROZEN_PAGE_CAP": True,
            },
            attrs={(idx,): [["tt.divisibility", 16]] for idx in range(6)},
        ),
        target=GPUTarget("hip", "gfx1201", 32),
        options={
            "num_warps": _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_WARPS,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )
    _assert_zero_spills_amdgcn(compiled_uh, check_sgpr_spills=True, check_global_inv=False)


def test_trellis_kv_amd_prefill_m1_union_zero_spills() -> None:
    compiled_m1 = triton.compile(
        GluonASTSource(
            _trellis_amd_kernels.trellis_prefill_m1_amd_kernel,
            _TRELLIS_M0_AMD_SIG,
            constexprs={
                "GQA": 8,
                "PACK_GQA": True,
                "HAS_PAGE_TABLE": True,
                "IS_SPARSE_BLK4": True,
                "SPARSE_PER_HEAD": True,
                "SPARSE_PER_QUERY": True,
                "HAS_Q_OFFSETS": False,
                "HAS_WIN_LEFT": False,
                "HAS_WIN_RIGHT": False,
                "HAS_TAIL_LEN": False,
                "BLOCK_M": 64,
                "HEAD_DIM": 128,
                "PAGE_TOK": 64,
                "K_BPW": 4,
                "V_BPW": 4,
                "L_BITS": 11,
                "HAS_UNION_MASK": True,
                "SPARSE_GROUP_Q": 8,
                "IS_FALLBACK_M0": False,
                "FALLBACK_M_PAD": 1,
                "HAS_FROZEN_PAGE_CAP": True,
            },
            attrs=_TRELLIS_M0_AMD_ATTRS,
        ),
        target=GPUTarget("hip", "gfx1201", 32),
        options={"num_warps": 4, **amd_compiler_workarounds.lds_only_fence_options(True)},
    )
    _assert_zero_spills_amdgcn(compiled_m1, check_sgpr_spills=True)


@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_amd_split_kv_stage1_zero_spills(head_dim: int) -> None:
    stage1_sig = {
        "out_rot_ptr": "*fp32",
        "lse_ptr": "*fp32",
        "mid_out_ptr": "*fp32",
        "mid_lse_ptr": "*fp32",
        "Hq": "i32",
        "Hkv": "i32",
        "seq_q": "i32",
        "M_pad": "i32",
        "split_k": "i32",
        "num_chunks": "i32",
    }
    compiled_s1 = triton.compile(
        ASTSource(
            _trellis_triton._split_kv_reduce_stage1_kernel,
            stage1_sig,
            constexprs={
                "GQA": 8,
                "PACK_GQA": True,
                "D": head_dim,
                "CHUNK_S": 32,
                "FROZEN_PER_QUERY": False,
                "M_PAD_PER_Q": 1,
                "FROZEN_GROUP_Q": 1,
                "PDL_LAUNCH_DEPENDENTS": False,
            },
            attrs={(idx,): [["tt.divisibility", 16]] for idx in range(4)},
        ),
        target=GPUTarget("hip", "gfx1201", 32),
        options={"num_warps": 4},
    )
    _assert_zero_spills_amdgcn(compiled_s1, check_sgpr_spills=True, check_global_inv=False)


# Full 11-mode float reduce matrix at highest-pressure D=256, plus a 4-case D=128 covering
# subset spanning all 4 ReduceConfig tiers (BLOCK_S=4/8/16/32), frozen_per_query, frozen_flat,
# fused_tail, and tail-only mode.
_TRELLIS_REDUCE_AMD_D256_MODES = (
    (False, 1, 1, False, 4, 1, False, False, True),
    (False, 1, 1, True, 4, 1, True, False, True),
    (False, 1, 1, False, 4, 1, True, True, True),
    (False, 1, 1, False, 4, 1, True, True, False),
    (False, 1, 1, False, 8, 2, False, False, True),
    (False, 1, 1, True, 8, 2, True, True, True),
    (False, 1, 1, False, 16, 8, True, True, True),
    (False, 1, 1, False, 32, 8, True, False, True),
    (False, 1, 1, False, 32, 8, True, True, True),
    (True, 8, 1, False, 32, 8, False, False, True),
    (True, 64, 8, False, 32, 8, True, True, True),
)
_TRELLIS_REDUCE_AMD_CASES = [
    *(
        pytest.param(
            256,
            fpq,
            mpq,
            fgq,
            flat,
            bs,
            nw,
            gate,
            ftail,
            hfroz,
            id=(
                f"d256-bs{bs}-nw{nw}-fpq{int(fpq)}-"
                f"flat{int(flat)}-g{int(gate)}-ft{int(ftail)}-fr{int(hfroz)}"
            ),
        )
        for fpq, mpq, fgq, flat, bs, nw, gate, ftail, hfroz in _TRELLIS_REDUCE_AMD_D256_MODES
    ),
    pytest.param(128, False, 1, 1, False, 4, 1, True, True, False, id="d128-bs4-nw1-tailonly"),
    pytest.param(128, False, 1, 1, True, 8, 2, True, True, True, id="d128-bs8-nw2-flat-ft"),
    pytest.param(128, False, 1, 1, False, 16, 8, True, True, True, id="d128-bs16-nw8-ft"),
    pytest.param(128, True, 64, 8, False, 32, 8, True, True, True, id="d128-bs32-nw8-fpq-gq8-ft"),
]


@pytest.mark.parametrize(
    (
        "head_dim",
        "frozen_per_query",
        "m_pad_per_q",
        "frozen_group_q",
        "frozen_flat",
        "block_s",
        "nw",
        "has_gate",
        "fused_tail",
        "has_frozen",
    ),
    _TRELLIS_REDUCE_AMD_CASES,
)
def test_trellis_kv_amd_reduce_unrotate_zero_spills(
    head_dim: int,
    frozen_per_query: bool,
    m_pad_per_q: int,
    frozen_group_q: int,
    frozen_flat: bool,
    block_s: int,
    nw: int,
    has_gate: bool,
    fused_tail: bool,
    has_frozen: bool,
) -> None:
    compiled_r = triton.compile(
        ASTSource(
            _trellis_triton._split_kv_reduce_unrotate_kernel,
            _TRELLIS_REDUCE_AMD_SIG,
            constexprs={
                "GQA": 8,
                "PACK_GQA": True,
                "D": head_dim,
                "HAS_FROZEN": has_frozen,
                "HAS_TAIL": True,
                "HAS_SINKS": True,
                "BLOCK_S": block_s,
                "FROZEN_PER_QUERY": frozen_per_query,
                "M_PAD_PER_Q": m_pad_per_q,
                "FROZEN_GROUP_Q": frozen_group_q,
                "FROZEN_FLAT": frozen_flat,
                "HAS_GATE": has_gate,
                "GATE_IS_SCALAR": False,
                "GATE_CONTIG_D": True,
                "CONVROT_H4_GROUPS": 0,
                "NEEDS_STRIDE64": False,
                "HAS_STATIC_SCALE": False,
                "USE_LAST_CTA_QUANT": False,
                "NUM_HEADS_PAD": 1,
                "ACCEL_BACKEND": "hip",
                "RECIP_SCALE": True,
                "PDL_WAIT": False,
                "PDL_LAUNCH_DEPENDENTS": False,
                "PDL_MAX_GRID_X": 0,
                "FUSED_TAIL": fused_tail,
                "HAS_TAIL_LEFT": fused_tail,
                "HAS_TAIL_RIGHT": fused_tail,
                "SPARSE_TAIL": fused_tail,
                "SPARSE_PER_HEAD": fused_tail,
                "SPARSE_PER_QUERY": fused_tail,
            },
            attrs={(idx,): [["tt.divisibility", 16]] for idx in range(7)},
        ),
        target=GPUTarget("hip", "gfx1201", 32),
        options={"num_warps": nw, **amd_compiler_workarounds.lds_only_fence_options(True)},
    )
    _assert_zero_spills_amdgcn(compiled_r, check_sgpr_spills=True, check_global_inv=True)


# Full 8-mode ConvRot reduce matrix on D=128 (exercises stride-64 handoff across all tiers),
# plus 4 covering D=256 modes (including static_scale=True with needs_done_cnt=False).
_TRELLIS_CONVROT_REDUCE_AMD_D128_MODES = (
    (16, False, 16, 32, 8, False, False, True),
    (64, False, 16, 32, 8, False, True, True),
    (256, False, 16, 32, 8, False, False, True),
    (256, False, 32, 32, 8, False, True, True),
    (256, False, 16, 16, 8, False, True, True),
    (256, False, 16, 8, 4, True, True, True),
    (256, True, 16, 32, 8, False, True, True),
    (256, False, 32, 4, 4, False, True, False),
)
_TRELLIS_CONVROT_REDUCE_AMD_CASES = [
    *(
        pytest.param(
            128,
            gs,
            static_scale,
            nhp,
            block_s,
            nw,
            frozen_flat,
            fused_tail,
            has_frozen,
            id=(
                f"d128-gs{gs}-st{int(static_scale)}-hp{nhp}-bs{block_s}-"
                f"flat{int(frozen_flat)}-ft{int(fused_tail)}-fr{int(has_frozen)}"
            ),
        )
        for gs, static_scale, nhp, block_s, nw, frozen_flat, fused_tail, has_frozen in (
            _TRELLIS_CONVROT_REDUCE_AMD_D128_MODES
        )
    ),
    pytest.param(256, 16, False, 16, 32, 8, False, False, True, id="d256-gs16-dyn"),
    pytest.param(256, 256, False, 16, 8, 4, True, True, True, id="d256-gs256-flat-ft"),
    pytest.param(256, 256, True, 16, 32, 8, False, True, True, id="d256-gs256-static-nodone"),
    pytest.param(256, 256, False, 32, 4, 4, False, True, False, id="d256-gs256-tailonly"),
]


@pytest.mark.parametrize(
    (
        "head_dim",
        "gs",
        "static_scale",
        "nhp",
        "block_s",
        "nw",
        "frozen_flat",
        "fused_tail",
        "has_frozen",
    ),
    _TRELLIS_CONVROT_REDUCE_AMD_CASES,
)
def test_trellis_kv_amd_convrot_reduce_zero_spills(
    head_dim: int,
    gs: int,
    static_scale: bool,
    nhp: int,
    block_s: int,
    nw: int,
    frozen_flat: bool,
    fused_tail: bool,
    has_frozen: bool,
) -> None:
    compiled_c = _compile_reduce_convrot_amd(
        "gfx1201",
        head_dim=head_dim,
        group_size=gs,
        static_scale=static_scale,
        num_heads_pad=nhp,
        block_s=block_s,
        num_warps=nw,
        frozen_flat=frozen_flat,
        fused_tail=fused_tail,
        has_frozen=has_frozen,
    )
    needs_stride64 = (gs == 256) and (head_dim == 128)
    needs_done_cnt = (not static_scale) or needs_stride64
    amdgcn = _assert_zero_spills_amdgcn(
        compiled_c,
        check_sgpr_spills=True,
        check_global_inv=not needs_done_cnt,
    )
    if needs_done_cnt:
        assert "s_wait_storecnt 0x0" in amdgcn
        assert "global_atomic_add_u32" in amdgcn
        assert "scope:SCOPE_DEV" in amdgcn
    else:
        assert "global_atomic_add_u32" not in amdgcn


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("heads_pad", [16, 32])
def test_trellis_kv_amd_quantize_convrot_groups_zero_spills(head_dim: int, heads_pad: int) -> None:
    quant_grp_sig = {
        "rot_buf_ptr": "*fp32",
        "grp_amax_ptr": "*fp32",
        "qdata_ptr": "*i8",
        "scale_ptr": "*fp32",
        "Hq": "i32",
    }
    compiled_qg = triton.compile(
        ASTSource(
            _trellis_triton._quantize_convrot_groups_kernel,
            quant_grp_sig,
            constexprs={
                "NUM_HEADS_PAD": heads_pad,
                "D": head_dim,
                "ACCEL_BACKEND": "hip",
                "RECIP_SCALE": True,
                "PDL_WAIT": False,
                "PDL_LAUNCH_DEPENDENTS": False,
                "PDL_MAX_GRID_X": 0,
            },
            attrs={(idx,): [["tt.divisibility", 16]] for idx in range(4)},
        ),
        target=GPUTarget("hip", "gfx1201", 32),
        options={"num_warps": 1},
    )
    _assert_zero_spills_amdgcn(compiled_qg, check_sgpr_spills=True, check_global_inv=False)


@pytest.mark.parametrize(
    ("groups_pad", "nw", "static_scale"),
    [
        pytest.param(1, 2, False, id="g1-nw2-dyn"),
        pytest.param(8, 4, False, id="g8-nw4-dyn"),
        pytest.param(16, 8, True, id="g16-nw8-static"),
    ],
)
def test_trellis_kv_amd_quantize_convrot_stride64_zero_spills(
    groups_pad: int, nw: int, static_scale: bool
) -> None:
    quant_s64_sig = {
        "rot_buf_ptr": "*fp32",
        "static_scale_ptr": "*fp32",
        "qdata_ptr": "*i8",
        "scale_ptr": "*fp32",
        "num_groups": "i32",
    }
    compiled_s64 = triton.compile(
        ASTSource(
            _trellis_triton._quantize_convrot_stride64_kernel,
            quant_s64_sig,
            constexprs={
                "NUM_GROUPS_PAD": groups_pad,
                "HAS_STATIC_SCALE": static_scale,
                "ACCEL_BACKEND": "hip",
                "RECIP_SCALE": True,
                "PDL_WAIT": False,
                "PDL_LAUNCH_DEPENDENTS": False,
                "PDL_MAX_GRID_X": 0,
            },
            attrs={(idx,): [["tt.divisibility", 16]] for idx in range(4)},
        ),
        target=GPUTarget("hip", "gfx1201", 32),
        options={"num_warps": nw, **amd_compiler_workarounds.lds_only_fence_options(True)},
    )
    _assert_zero_spills_amdgcn(compiled_s64, check_sgpr_spills=True, check_global_inv=True)


@pytest.mark.parametrize("kind", ["m0", "reduce_float", "reduce_convrot"])
def test_trellis_kv_amd_gfx1200_smoke_compilation(kind: str) -> None:
    """Keep lightweight gfx1200 target smoke coverage for Trellis KV MODE 0 and reduce."""
    if kind == "m0":
        compiled_m0 = _compile_trellis_m0_amd(
            "gfx1200",
            head_dim=256,
            k_bpw=6,
            v_bpw=6,
            sparse=False,
            per_query=False,
            windowed=True,
        )
        _assert_zero_spills_amdgcn(compiled_m0, check_sgpr_spills=True)
        return
    if kind == "reduce_float":
        compiled_red = triton.compile(
            ASTSource(
                _trellis_triton._split_kv_reduce_unrotate_kernel,
                _TRELLIS_REDUCE_AMD_SIG,
                constexprs={
                    "GQA": 8,
                    "PACK_GQA": True,
                    "D": 256,
                    "HAS_FROZEN": True,
                    "HAS_TAIL": True,
                    "HAS_SINKS": True,
                    "BLOCK_S": 32,
                    "FROZEN_PER_QUERY": False,
                    "M_PAD_PER_Q": 1,
                    "FROZEN_GROUP_Q": 1,
                    "FROZEN_FLAT": False,
                    "HAS_GATE": True,
                    "GATE_IS_SCALAR": False,
                    "GATE_CONTIG_D": True,
                    "CONVROT_H4_GROUPS": 0,
                    "NEEDS_STRIDE64": False,
                    "HAS_STATIC_SCALE": False,
                    "USE_LAST_CTA_QUANT": False,
                    "NUM_HEADS_PAD": 1,
                    "ACCEL_BACKEND": "hip",
                    "RECIP_SCALE": True,
                    "PDL_WAIT": False,
                    "PDL_LAUNCH_DEPENDENTS": False,
                    "PDL_MAX_GRID_X": 0,
                    "FUSED_TAIL": True,
                    "HAS_TAIL_LEFT": True,
                    "HAS_TAIL_RIGHT": True,
                    "SPARSE_TAIL": True,
                    "SPARSE_PER_HEAD": True,
                    "SPARSE_PER_QUERY": True,
                },
                attrs={(idx,): [["tt.divisibility", 16]] for idx in range(7)},
            ),
            target=GPUTarget("hip", "gfx1200", 32),
            options={"num_warps": 8, **amd_compiler_workarounds.lds_only_fence_options(True)},
        )
        _assert_zero_spills_amdgcn(compiled_red, check_sgpr_spills=True, check_global_inv=True)
        return

    compiled_conv = _compile_reduce_convrot_amd(
        "gfx1200",
        head_dim=256,
        group_size=256,
        static_scale=False,
        fused_tail=True,
    )
    amdgcn = _assert_zero_spills_amdgcn(
        compiled_conv, check_sgpr_spills=True, check_global_inv=False
    )
    assert "s_wait_storecnt 0x0" in amdgcn
    assert "global_atomic_add_u32" in amdgcn


def _compile_trellis_encoder_amd(
    architecture: str,
    *,
    head_dim: int,
    bpw: int,
    page_tokens: int,
    fuse_kv: bool = True,
):
    l_bits = _trellis_pool.TRELLIS_KV_STATE_BITS
    m_bits = l_bits - bpw
    cap = 1 << m_bits
    arch_tuning = _trellis_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", architecture))
    enc_plan = _trellis_amd_backend.make_backend(arch_tuning).plan_encoder_for_wgps(
        bpw=bpw,
        head_dim=head_dim,
        total_tokens=page_tokens * 2,
        fuse_kv=fuse_kv,
        num_wgps=32,
    )
    threads = enc_plan.num_warps * 32
    sig = {
        "w_pairs_u64_ptr": "*u64",
        "q0_h2_ptr": "*u32",
        "bp_ptr": "*u16" if bpw == 2 else "*u32",
        "x_rot_t_ptr": "*fp16",
        "x_rms_ptr": "*fp32",
        "page_ids_ptr": "*i32",
        "k_bs_ptr": "*u32",
        "k_sc_ptr": "*fp32",
        "v_bs_ptr": "*u32",
        "v_sc_ptr": "*fp32",
        "k_bs_s0": "i64",
        "k_sc_s0": "i64",
        "v_bs_s0": "i64",
        "v_sc_s0": "i64",
        "w_side_stride": "i64",
        "x_rot_side_stride": "i64",
        "x_rms_side_stride": "i64",
        "num_groups_per_side": "i32",
        "total_tokens": "i32",
        "grid_slots": "i32",
        "num_pool_pages": "i32",
        "kv_heads": "i32",
    }
    return triton.compile(
        GluonASTSource(
            _trellis_amd_kernels.v1_viterbi_encode_paged_amd_kernel,
            sig,
            constexprs={
                "PAGE_TOK": page_tokens,
                "T": head_dim,
                "L": l_bits,
                "K": bpw,
                "CAP": cap,
                "NA": 1 << bpw,
                "SPAN": _trellis_pool.TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[bpw],
                "WPB": (bpw * head_dim) // 32,
                "INV_SCALE": _trellis_pool.TRELLIS_KV_INV_CODE_SCALE,
                "IS_VALUE": False,
                "THREADS": threads,
                "STATES_PER_TH": cap // threads,
                "USE_READLANE": (m_bits < bpw) and (cap == 32),
                "FUSE_KV": fuse_kv,
            },
            attrs={(idx,): [["tt.divisibility", 16]] for idx in range(10)},
        ),
        target=GPUTarget("hip", architecture, 32),
        options={
            "num_warps": threads // 32,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )


@pytest.mark.parametrize(
    ("head_dim", "bpw", "page_tokens", "fuse_kv"),
    [
        (128, 2, 64, True),
        (128, 3, 64, True),
        (128, 4, 64, True),
        (128, 4, 64, False),
        (128, 4, 4, True),
        (128, 5, 64, True),
        (128, 6, 64, True),
        (256, 2, 64, True),
        (256, 4, 64, True),
        (256, 4, 4, False),
        (256, 6, 64, True),
    ],
)
def test_trellis_kv_amd_viterbi_encoder_zero_spills(
    head_dim: int, bpw: int, page_tokens: int, fuse_kv: bool
) -> None:
    compiled = _compile_trellis_encoder_amd(
        "gfx1201", head_dim=head_dim, bpw=bpw, page_tokens=page_tokens, fuse_kv=fuse_kv
    )
    _assert_zero_spills_amdgcn(compiled, check_sgpr_spills=True, check_global_inv=False)


def test_trellis_kv_amd_viterbi_encoder_gfx1200_smoke() -> None:
    compiled = _compile_trellis_encoder_amd(
        "gfx1200", head_dim=256, bpw=4, page_tokens=4, fuse_kv=True
    )
    _assert_zero_spills_amdgcn(compiled, check_sgpr_spills=True, check_global_inv=False)


def test_trellis_kv_amd_stage_config() -> None:
    """Verify AMD gfx120x 1-shot plan owns fused-tail cap, last-CTA quant, LDS fences, and 0 PDL."""
    inputs_cls = _trellis_amd_backend.AttentionInputs
    amd_be = _trellis_amd_backend.make_backend(
        _trellis_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1201"))
    )

    m1_plan = amd_be.plan(
        inputs_cls(
            batch=1,
            seq_q=1,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=16,
            max_blocks=0,
            tail_cap=64,
            has_frozen=True,
            has_tail=True,
            is_sparse=False,
            sparse_per_query=False,
            has_sparse_window=False,
            active_pages_hint=16,
            frozen_left=-1,
            use_fused_convrot=True,
            needs_rot_buf=True,
        ),
        num_wgps=32,
    )
    assert m1_plan.accel_backend == "hip"
    assert m1_plan.eff_split_k == 32
    assert m1_plan.use_fused_small_tail is True
    assert m1_plan.use_last_cta_quant is True
    assert m1_plan.run_pre_reduce is None
    assert m1_plan.prep_kwargs == {}
    assert m1_plan.tail_kwargs == {}
    assert m1_plan.reduce_block_s == 8
    assert m1_plan.reduce_num_warps == 4
    assert m1_plan.reduce_kwargs == amd_compiler_workarounds.lds_only_fence_options(True)
    assert m1_plan.quant_stride64_kwargs == amd_compiler_workarounds.lds_only_fence_options(True)
    assert m1_plan.quant_groups_kwargs == {}

    # seq_q > 1 caps fused tail at 16, and total_tokens > 16 switches to parallel quant.
    batch_plan = amd_be.plan(
        inputs_cls(
            batch=8,
            seq_q=4,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=4,
            max_blocks=0,
            tail_cap=32,
            has_frozen=True,
            has_tail=True,
            is_sparse=False,
            sparse_per_query=False,
            has_sparse_window=False,
            active_pages_hint=4,
            frozen_left=-1,
            use_fused_convrot=True,
            needs_rot_buf=True,
        ),
        num_wgps=32,
    )
    assert batch_plan.use_fused_small_tail is False
    assert batch_plan.use_last_cta_quant is False
    assert batch_plan.eff_split_k <= 4
    assert batch_plan.reduce_block_s == 4
    assert batch_plan.reduce_num_warps == 1

    # Per-query sparse hash union + MODE 0 fallback pass adds 16 trailing guard rows.
    hash_plan = amd_be.plan(
        inputs_cls(
            batch=1,
            seq_q=64,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=256,
            max_blocks=256,
            tail_cap=0,
            has_frozen=True,
            has_tail=False,
            is_sparse=True,
            sparse_per_query=True,
            has_sparse_window=False,
            active_pages_hint=256,
            frozen_left=-1,
            use_fused_convrot=False,
            needs_rot_buf=False,
        ),
        num_wgps=32,
    )
    assert hash_plan.use_sparse_union is True
    assert hash_plan.hash_union is not None
    assert hash_plan.hash_union.kwargs["HASH_CAP"] == 4096
    assert hash_plan.frozen_pass is not None
    assert hash_plan.fallback_pass is not None
    assert hash_plan.fallback_pass.block_m == 16
    assert hash_plan.m_pad == hash_plan.n_union_groups * hash_plan.frozen_pass.block_m + 16

    # Above 32 KB LDS hash cap: falls cleanly to bitonic union with AMD 8-warp cap.
    bitonic_plan = amd_be.plan(
        inputs_cls(
            batch=1,
            seq_q=64,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=512,
            max_blocks=2048,
            tail_cap=0,
            has_frozen=True,
            has_tail=False,
            is_sparse=True,
            sparse_per_query=True,
            has_sparse_window=False,
            active_pages_hint=512,
            frozen_left=-1,
            use_fused_convrot=False,
            needs_rot_buf=False,
        ),
        num_wgps=32,
    )
    assert bitonic_plan.use_sparse_union is True
    assert bitonic_plan.hash_union is None
    assert bitonic_plan.bitonic_union_pad == 8192
    assert bitonic_plan.bitonic_union_warps == 8
    assert bitonic_plan.fallback_pass is not None

    # 1-shot encoder planning resolves grid sizing and warps cleanly on CPU.
    enc_plan = amd_be.plan_encoder_for_wgps(
        bpw=4, head_dim=128, total_tokens=1024, fuse_kv=True, num_wgps=32
    )
    assert enc_plan.rht_num_warps == 4
    assert enc_plan.num_warps == 4
    assert 1 <= enc_plan.grid_ctas <= 32 * 8
    assert isinstance(enc_plan.launch, _trellis_amd_backend.AmdEncoderLaunch)
    assert enc_plan.launch.grid_ctas == enc_plan.grid_ctas
    assert enc_plan.launch.num_warps == enc_plan.num_warps
    assert enc_plan.launch.bp_step_stride == 128


def test_trellis_kv_amd_compile_matrices_cover_arch_tunings() -> None:
    """Guard against silent drift when gfx1201 ARCH_TUNINGS tail rules are autotuned."""
    tail_rules = _trellis_amd_tuning.ARCH_TUNINGS["gfx1201"].tail.rules
    expected_tail = {(r.d, r.cfg) for r in tail_rules}
    covered_tail = {
        (d, _trellis_amd_tuning.match_rule(tail_rules, head_dim=d, m=m))
        for d, m in _TRELLIS_LIVE_TAIL_AMD_HEAD_M_RAW
    }
    assert covered_tail == expected_tail
