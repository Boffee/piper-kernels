"""Offline zero-spill Triton/Gluon compilation tests for sparse indexer kernels."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.compiler import build_kernel_source
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_indexer.contracts import (
    SparseIndexerRadixInputs,
    SparseIndexerRadixPlan,
    SparseIndexerScoreInputs,
)
from piper_kernels.attention._sparse_indexer.dispatch import (
    fused_score_hist_launch_params,
    select_radix_plan,
    select_score_plan,
)
from piper_kernels.attention._sparse_indexer.kernels import (
    sparse_indexer_radix_filter_kernel,
    sparse_indexer_radix_finalize_kernel,
    sparse_indexer_radix_hist_kernel,
    sparse_indexer_radix_single_tile_kernel,
    sparse_indexer_score_hist_kernel,
    sparse_indexer_score_kernel,
)

_ARG_OVERRIDES: dict[str, str] = {
    "q_ptr": "*bf16",
    "k_ptr": "*i8",
    "k_sc_ptr": "*fp32",
    "w_ptr": "*fp32",
    "u_ptr": "*u32",
    "cand_u_ptr": "*u32",
    "scale": "fp32",
}
_SCORE_DIV16_STRIDES: tuple[str, ...] = (
    "stride_qb",
    "stride_qq",
    "stride_qh",
    "stride_kb",
    "stride_kk",
    "stride_ub",
    "stride_uq",
)
_AMD_LDS_OPTS: dict[str, object] = lds_only_fence_options(True)


def _arg_type(name: str) -> str:
    if name.startswith("stride_"):
        return "i64"
    return "*i32" if name.endswith("_ptr") else "i32"


def _compile_zero_spills(
    kernel: Any,
    constexprs: Mapping[str, object],
    target: GPUTarget,
    options: Mapping[str, object],
    *,
    context: str,
    overrides: Mapping[str, str] = _ARG_OVERRIDES,
    align_ptrs: bool = False,
    div16_ints: tuple[str, ...] = (),
    is_gluon: bool = False,
) -> None:
    is_hip = target.backend == "hip"
    compile_and_assert_zero_spills(
        build_kernel_source(
            kernel,
            constexprs=dict(constexprs),
            overrides=dict(overrides),
            default_arg_type=_arg_type,
            align_ptrs=align_ptrs,
            div16_ints=div16_ints,
            is_gluon=is_gluon,
        ),
        target,
        dict(options),
        context=context,
        max_vgpr_spills=0 if is_hip else None,
        max_sgpr_spills=0 if is_hip else None,
        max_private_scratch_bytes=0 if is_hip else None,
        check_global_scratch=is_hip,
        check_lds_only_fences=is_hip and bool(options.get("llvm_fn_attrs")),
    )


def _amd_radix_plan(
    arch: str,
    num_wgps: int,
    *,
    top_k: int = 2048,
    k_blocks: int = 131072,
    max_chunk_rows: int = 1,
) -> SparseIndexerRadixPlan:
    plan = select_radix_plan(
        AcceleratorTarget("hip", arch),
        SparseIndexerRadixInputs(
            max_chunk_rows=max_chunk_rows,
            k_blocks=k_blocks,
            top_k=top_k,
            q_chunk=max_chunk_rows,
        ),
        num_sms=num_wgps,
    )
    assert plan.fuse_hist_in_score is False
    return plan


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("arch", "num_wgps", "h_idx", "d_idx"),
    [
        pytest.param("gfx1201", 32, 4, 128, id="gfx1201-h4-d128-decode"),
        pytest.param("gfx1201", 32, 16, 256, id="gfx1201-h16-d256-4chunk"),
        pytest.param("gfx1200", 28, 4, 128, id="gfx1200-h4-d128-smoke"),
    ],
)
def test_amd_score_hist_compiles_zero_spills(
    arch: str,
    num_wgps: int,
    h_idx: int,
    d_idx: int,
) -> None:
    """Verify AMD RDNA4 score_hist (compute_hist=False + lds_only_fences) has 0 spills."""
    plan = _amd_radix_plan(arch, num_wgps)
    assert plan.fused_score_hist_splits > 0
    assert h_idx <= plan.fused_score_hist_max_h
    block_k = plan.fused_score_hist_block_k
    block_h, block_d, d_chunks, num_warps, num_stages = fused_score_hist_launch_params(
        h_idx, d_idx, block_k
    )
    _compile_zero_spills(
        sparse_indexer_score_hist_kernel,
        {
            "has_weights": True,
            "has_q_offsets": True,
            "has_num_key_blocks": True,
            "exact_h": h_idx == block_h,
            "exact_d": d_idx == block_d * d_chunks,
            "hist_bits": plan.hist_bits,
            "block_h": block_h,
            "block_k": block_k,
            "block_d": block_d,
            "d_chunks": d_chunks,
            "compute_hist": False,
            "hist_block": 1024,
            "wait_zero_pdl": False,
            "use_pdl": False,
        },
        hip_target(arch),
        {"num_warps": num_warps, "num_stages": num_stages, **_AMD_LDS_OPTS},
        context=f"{arch}-score-hist-h{h_idx}-d{d_idx}-nohist",
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("arch", "q_chunk", "k_blocks", "h_idx", "d_idx", "exp_q_subs"),
    [
        pytest.param("gfx1201", 4, 131072, 4, 128, 1, id="gfx1201-int8-q4-bd128"),
        pytest.param("gfx1201", 32, 131072, 4, 128, 2, id="gfx1201-int8-q32-qsubs2"),
        pytest.param("gfx1201", 64, 131072, 4, 128, 4, id="gfx1201-int8-q64-qsubs4"),
        pytest.param("gfx1200", 64, 131072, 4, 128, 4, id="gfx1200-int8-q64-qsubs4-smoke"),
    ],
)
def test_amd_int8_score_bd128_qsubs_compiles_zero_spills(
    arch: str,
    q_chunk: int,
    k_blocks: int,
    h_idx: int,
    d_idx: int,
    exp_q_subs: int,
) -> None:
    """Verify AMD RDNA4 INT8 score single-D-tile / K-reuse schedules compile with 0 spills."""
    plan = select_score_plan(
        AcceleratorTarget("hip", arch),
        SparseIndexerScoreInputs(
            q_chunk=q_chunk, k_blocks=k_blocks, h_idx=h_idx, d_idx=d_idx, is_int8=True
        ),
    )
    assert (plan.block_d, plan.q_subs) == (128, exp_q_subs)
    _compile_zero_spills(
        sparse_indexer_score_kernel,
        {
            "is_int8": True,
            "has_weights": True,
            "has_q_offsets": True,
            "has_num_key_blocks": True,
            "use_ieee_dot": False,
            "single_h_chunk": h_idx <= plan.block_h,
            "exact_h": h_idx == plan.block_h,
            "exact_d": (d_idx % plan.block_d) == 0,
            "swap_grid": plan.swap_grid,
            "block_q": plan.block_q,
            "block_h": plan.block_h,
            "block_k": plan.block_k,
            "block_d": plan.block_d,
            "q_subs": plan.q_subs,
            "wait_q_pdl": False,
            "use_pdl": False,
        },
        hip_target(arch),
        {"num_warps": plan.num_warps, "num_stages": plan.num_stages, **_AMD_LDS_OPTS},
        overrides={**_ARG_OVERRIDES, "q_ptr": "*i8"},
        align_ptrs=True,
        div16_ints=_SCORE_DIV16_STRIDES,
        context=f"{arch}-score-q{q_chunk}-bd{plan.block_d}-qs{plan.q_subs}",
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("arch", "num_wgps"),
    [
        pytest.param("gfx1201", 32, id="gfx1201"),
        pytest.param("gfx1200", 28, id="gfx1200-smoke"),
    ],
)
def test_amd_radix_hist_and_filter_compile_zero_spills(arch: str, num_wgps: int) -> None:
    """Verify AMD RDNA4 LDS-atomic 11-bit hist and filter compile with 0 VGPR/SGPR spills."""
    plan = _amd_radix_plan(arch, num_wgps)
    assert plan.use_parallel_hist is True
    assert plan.hist_bits == 11
    target = hip_target(arch)
    common = {
        "has_q_offsets": True,
        "has_num_key_blocks": True,
        "hist_bits": plan.hist_bits,
        "block_n": plan.block_n,
        "use_pdl": False,
    }
    _compile_zero_spills(
        sparse_indexer_radix_hist_kernel,
        common,
        target,
        {"num_warps": plan.hist_warps, **_AMD_LDS_OPTS},
        align_ptrs=True,
        is_gluon=True,
        context=f"{arch}-radix-hist-bn{plan.block_n}-hb{plan.hist_bits}",
    )
    _compile_zero_spills(
        sparse_indexer_radix_filter_kernel,
        common,
        target,
        {"num_warps": plan.filter_warps, **_AMD_LDS_OPTS},
        context=f"{arch}-radix-filter-bn{plan.block_n}-hb{plan.hist_bits}",
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("arch", "num_wgps", "k_blocks"),
    [
        pytest.param("gfx1201", 32, 256, id="gfx1201-k256"),
        pytest.param("gfx1201", 32, 4096, id="gfx1201-k4096"),
        pytest.param("gfx1201", 32, 8192, id="gfx1201-k8192"),
        pytest.param("gfx1200", 28, 8192, id="gfx1200-k8192-smoke"),
    ],
)
def test_amd_radix_single_tile_compiles_zero_spills(
    arch: str,
    num_wgps: int,
    k_blocks: int,
) -> None:
    """Verify AMD RDNA4 LDS-atomic single-tile 8-bit radix compiles with 0 VGPR/SGPR spills."""
    plan = _amd_radix_plan(arch, num_wgps, top_k=128, k_blocks=k_blocks)
    assert plan.use_parallel_hist is False
    assert plan.single_cta_block_n == k_blocks
    _compile_zero_spills(
        sparse_indexer_radix_single_tile_kernel,
        {
            "has_q_offsets": True,
            "has_num_key_blocks": True,
            "store_open_tail": True,
            "block_n": plan.single_cta_block_n,
            "use_pdl": False,
        },
        hip_target(arch),
        {"num_warps": plan.single_cta_warps, **_AMD_LDS_OPTS},
        align_ptrs=True,
        is_gluon=True,
        context=f"{arch}-radix-1tile-bn{plan.single_cta_block_n}-w{plan.single_cta_warps}",
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("arch", "num_wgps", "top_k", "has_offsets", "store_open_tail", "clear_hist"),
    [
        pytest.param("gfx1201", 32, 512, True, True, True, id="gfx1201-tk512-tail-prefill"),
        pytest.param("gfx1201", 32, 1024, False, False, False, id="gfx1201-tk1024-decode"),
        pytest.param("gfx1201", 32, 2048, False, False, False, id="gfx1201-tk2048-decode-scalar"),
        pytest.param("gfx1201", 32, 2048, True, False, False, id="gfx1201-tk2048-decode-tensor"),
        pytest.param("gfx1201", 32, 2048, True, True, True, id="gfx1201-tk2048-tail-prefill"),
        pytest.param("gfx1200", 28, 2048, True, True, True, id="gfx1200-tk2048-tail-smoke"),
    ],
)
def test_amd_radix_finalize_compiles_zero_spills(
    arch: str,
    num_wgps: int,
    top_k: int,
    has_offsets: bool,
    store_open_tail: bool,
    clear_hist: bool,
) -> None:
    """Verify AMD RDNA4 parallel radix finalize (hb=11, bn=1024) has 0 VGPR/SGPR spills."""
    plan = _amd_radix_plan(arch, num_wgps, top_k=top_k)
    assert (plan.hist_bits, plan.finalize_block_n) == (11, 1024)
    if top_k > 512:
        assert (plan.finalize_reg_cap, plan.finalize_warps) == (4096, 16)
    else:
        assert plan.finalize_reg_cap == 2048
    _compile_zero_spills(
        sparse_indexer_radix_finalize_kernel,
        {
            "has_q_offsets": has_offsets,
            "has_num_key_blocks": has_offsets,
            "store_open_tail": store_open_tail,
            "hist_bits": plan.hist_bits,
            "block_n": plan.finalize_block_n,
            "reg_cap": plan.finalize_reg_cap,
            "top_k_pad": top_k,
            "clear_hist": clear_hist,
            "use_pdl": False,
        },
        hip_target(arch),
        {"num_warps": plan.finalize_warps},
        context=(
            f"{arch}-finalize-tk{top_k}-off={has_offsets}-tail={store_open_tail}-clear={clear_hist}"
        ),
    )


@pytest.mark.parametrize(
    ("arch", "use_pdl", "hist_bits", "hist_bn", "single_bn", "single_warps"),
    [
        pytest.param(80, False, 11, 2048, 8192, 16, id="sm80-hb11-1tile8k"),
        pytest.param(120, True, 11, 2048, 8192, 16, id="sm120-pdl-hb11-1tile8k"),
        pytest.param(120, True, 10, 1024, 4096, 8, id="sm120-pdl-hb10-1tile4k"),
    ],
)
def test_nvidia_portable_lds_radix_kernels_compile_zero_spills(
    arch: int,
    use_pdl: bool,
    hist_bits: int,
    hist_bn: int,
    single_bn: int,
    single_warps: int,
) -> None:
    """Verify portable LDS-atomic radix_hist and single_tile compile cleanly on CUDA targets."""
    target = cuda_target(arch)
    _compile_zero_spills(
        sparse_indexer_radix_hist_kernel,
        {
            "has_q_offsets": True,
            "has_num_key_blocks": True,
            "hist_bits": hist_bits,
            "block_n": hist_bn,
            "use_pdl": use_pdl,
        },
        target,
        {"num_warps": 8},
        align_ptrs=True,
        is_gluon=True,
        context=f"sm{arch}-radix-hist-hb{hist_bits}-bn{hist_bn}",
    )
    _compile_zero_spills(
        sparse_indexer_radix_single_tile_kernel,
        {
            "has_q_offsets": True,
            "has_num_key_blocks": True,
            "store_open_tail": True,
            "block_n": single_bn,
            "use_pdl": use_pdl,
        },
        target,
        {"num_warps": single_warps},
        align_ptrs=True,
        is_gluon=True,
        context=f"sm{arch}-radix-1tile-bn{single_bn}-w{single_warps}",
    )
