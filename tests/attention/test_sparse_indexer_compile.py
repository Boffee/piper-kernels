"""Offline zero-spill Triton compilation tests for sparse indexer kernels."""

from __future__ import annotations

import functools

import pytest
from _compile_resources import REQUIRES_LINUX_HIP, compile_and_assert_zero_spills, hip_target

from piper_kernels._triton.compiler import build_kernel_source
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_indexer.contracts import (
    SparseIndexerRadixInputs,
    SparseIndexerRadixPlan,
)
from piper_kernels.attention._sparse_indexer.dispatch import (
    fused_score_hist_launch_params,
    select_radix_plan,
)
from piper_kernels.attention._sparse_indexer.kernels import (
    sparse_indexer_radix_filter_kernel,
    sparse_indexer_radix_finalize_kernel,
    sparse_indexer_radix_hist_kernel,
    sparse_indexer_score_hist_kernel,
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


def _arg_type(name: str) -> str:
    if name.startswith("stride_"):
        return "i64"
    if name.endswith("_ptr"):
        return "*i32"
    return "i32"


_compile_hip_zero_spills = functools.partial(
    compile_and_assert_zero_spills,
    max_vgpr_spills=0,
    max_sgpr_spills=0,
    max_private_scratch_bytes=0,
    check_global_scratch=True,
)


def _amd_radix_plan(arch: str, num_wgps: int, *, top_k: int = 2048) -> SparseIndexerRadixPlan:
    plan = select_radix_plan(
        AcceleratorTarget("hip", arch),
        SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=131072, top_k=top_k, q_chunk=1),
        num_sms=num_wgps,
    )
    assert plan.use_parallel_hist is True
    assert plan.hist_bits == 10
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
    """Verify AMD RDNA4 fused score+hist (hist_bits=10) compiles with 0 VGPR/SGPR spills."""
    plan = _amd_radix_plan(arch, num_wgps)
    assert plan.fused_score_hist_splits > 0
    assert h_idx <= plan.fused_score_hist_max_h
    block_k = plan.fused_score_hist_block_k
    block_h, block_d, d_chunks, num_warps, num_stages = fused_score_hist_launch_params(
        h_idx, d_idx, block_k
    )

    _compile_hip_zero_spills(
        build_kernel_source(
            sparse_indexer_score_hist_kernel,
            constexprs={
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
                "compute_hist": True,
                "hist_block": 1024,
                "wait_zero_pdl": False,
                "use_pdl": False,
            },
            overrides=_ARG_OVERRIDES,
            default_arg_type=_arg_type,
        ),
        hip_target(arch),
        {"num_warps": num_warps, "num_stages": num_stages},
        context=f"{arch}-score-hist-h{h_idx}-d{d_idx}-hb{plan.hist_bits}",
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
    """Verify AMD RDNA4 parallel radix hist and filter (hist_bits=10) have 0 VGPR/SGPR spills."""
    plan = _amd_radix_plan(arch, num_wgps)
    common_constexprs = {
        "has_q_offsets": True,
        "has_num_key_blocks": True,
        "hist_bits": plan.hist_bits,
        "block_n": plan.block_n,
        "use_pdl": False,
    }
    target = hip_target(arch)
    for label, kernel, num_warps in (
        ("hist", sparse_indexer_radix_hist_kernel, plan.hist_warps),
        ("filter", sparse_indexer_radix_filter_kernel, plan.filter_warps),
    ):
        _compile_hip_zero_spills(
            build_kernel_source(
                kernel,
                constexprs=common_constexprs,
                overrides=_ARG_OVERRIDES,
                default_arg_type=_arg_type,
            ),
            target,
            {"num_warps": num_warps},
            context=f"{arch}-radix-{label}-bn{plan.block_n}-hb{plan.hist_bits}",
        )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("arch", "num_wgps", "top_k", "store_open_tail", "clear_hist"),
    [
        pytest.param("gfx1201", 32, 512, True, True, id="gfx1201-tk512-tail-prefill"),
        pytest.param("gfx1201", 32, 1024, False, False, id="gfx1201-tk1024-decode"),
        pytest.param("gfx1201", 32, 2048, False, False, id="gfx1201-tk2048-decode"),
        pytest.param("gfx1201", 32, 2048, True, True, id="gfx1201-tk2048-tail-prefill"),
        pytest.param("gfx1200", 28, 2048, True, True, id="gfx1200-tk2048-tail-smoke"),
    ],
)
def test_amd_radix_finalize_compiles_zero_spills(
    arch: str,
    num_wgps: int,
    top_k: int,
    store_open_tail: bool,
    clear_hist: bool,
) -> None:
    """Verify AMD RDNA4 parallel radix finalize (reg_cap=2048/4096) has 0 VGPR/SGPR spills."""
    plan = _amd_radix_plan(arch, num_wgps, top_k=top_k)
    if top_k > 512:
        assert (plan.finalize_reg_cap, plan.finalize_block_n, plan.finalize_warps) == (
            4096,
            2048,
            16,
        )
    else:
        assert (plan.finalize_reg_cap, plan.finalize_block_n) == (2048, 1024)

    _compile_hip_zero_spills(
        build_kernel_source(
            sparse_indexer_radix_finalize_kernel,
            constexprs={
                "has_q_offsets": True,
                "has_num_key_blocks": True,
                "store_open_tail": store_open_tail,
                "hist_bits": plan.hist_bits,
                "block_n": plan.finalize_block_n,
                "reg_cap": plan.finalize_reg_cap,
                "top_k_pad": top_k,
                "clear_hist": clear_hist,
                "use_pdl": False,
            },
            overrides=_ARG_OVERRIDES,
            default_arg_type=_arg_type,
        ),
        hip_target(arch),
        {"num_warps": plan.finalize_warps},
        context=f"{arch}-finalize-tk{top_k}-tail={store_open_tail}-clear={clear_hist}",
    )
