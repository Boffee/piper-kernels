"""Offline zero-spill Triton/Gluon compilation tests for sparse indexer kernels."""

from __future__ import annotations

import re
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
from triton.compiler import CompiledKernel

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.compiler import build_kernel_source
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_indexer.contracts import (
    FUSED_SCORE_HIST_MAX_H,
    SparseIndexerRadixInputs,
    SparseIndexerRadixPlan,
    SparseIndexerScoreInputs,
)
from piper_kernels.attention._sparse_indexer.dispatch import (
    fused_score_hist_geometry,
    select_radix_plan,
    select_score_plan,
)
from piper_kernels.attention._sparse_indexer.kernels import (
    sparse_indexer_quantize_q_int8_kernel,
    sparse_indexer_radix_filter_kernel,
    sparse_indexer_radix_finalize_kernel,
    sparse_indexer_radix_hist_kernel,
    sparse_indexer_radix_single_tile_kernel,
    sparse_indexer_score_hist_kernel,
    sparse_indexer_score_kernel,
    sparse_indexer_zero_hist_kernel,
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
) -> CompiledKernel:
    is_hip = target.backend == "hip"
    return compile_and_assert_zero_spills(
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
    d_idx: int = 128,
) -> SparseIndexerRadixPlan:
    plan = select_radix_plan(
        AcceleratorTarget("hip", arch),
        SparseIndexerRadixInputs(
            max_chunk_rows=max_chunk_rows,
            k_blocks=k_blocks,
            top_k=top_k,
            q_chunk=max_chunk_rows,
            d_idx=d_idx,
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
        pytest.param("gfx1201", 32, 32, 128, id="gfx1201-h32-d128-decode"),
        pytest.param("gfx1201", 32, 48, 128, id="gfx1201-h48-d128-nonpow2"),
        pytest.param("gfx1201", 32, 64, 128, id="gfx1201-h64-d128-decode"),
        pytest.param("gfx1201", 32, 64, 256, id="gfx1201-h64-d256-4chunk"),
        pytest.param("gfx1200", 28, 4, 128, id="gfx1200-h4-d128-smoke"),
        pytest.param("gfx1200", 28, 64, 128, id="gfx1200-h64-d128-smoke"),
    ],
)
def test_amd_score_hist_compiles_zero_spills(
    arch: str,
    num_wgps: int,
    h_idx: int,
    d_idx: int,
) -> None:
    """Verify AMD RDNA4 score_hist (compute_hist=False + lds_only_fences) has 0 spills."""
    plan = _amd_radix_plan(arch, num_wgps, d_idx=d_idx)
    assert plan.fused_score_hist_splits > 0
    assert h_idx <= FUSED_SCORE_HIST_MAX_H
    block_k = plan.fused_score_hist_block_k
    block_h, block_d, d_chunks = fused_score_hist_geometry(h_idx, d_idx)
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
        {
            "num_warps": plan.fused_score_hist_warps,
            "num_stages": plan.fused_score_hist_stages,
            **_AMD_LDS_OPTS,
        },
        align_ptrs=True,
        div16_ints=_SCORE_DIV16_STRIDES,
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
        pytest.param("gfx1201", 32, 16384, id="gfx1201-k16384"),
        pytest.param("gfx1200", 28, 8192, id="gfx1200-k8192-smoke"),
        pytest.param("gfx1200", 28, 16384, id="gfx1200-k16384-smoke"),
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
    assert plan.block_n == k_blocks
    _compile_zero_spills(
        sparse_indexer_radix_single_tile_kernel,
        {
            "has_q_offsets": True,
            "has_num_key_blocks": True,
            "store_open_tail": True,
            "block_n": plan.block_n,
            "use_pdl": False,
        },
        hip_target(arch),
        {"num_warps": plan.single_tile_warps, **_AMD_LDS_OPTS},
        align_ptrs=True,
        is_gluon=True,
        context=f"{arch}-radix-1tile-bn{plan.block_n}-w{plan.single_tile_warps}",
    )


@REQUIRES_LINUX_HIP
def test_amd_radix_no_cand_finalize_compiles_zero_spills() -> None:
    """Verify top_k>2048 no-cand-workspace finalize compiles 0-spill on RDNA4."""
    target = hip_target("gfx1201")
    _compile_zero_spills(
        sparse_indexer_radix_finalize_kernel,
        {
            "has_q_offsets": True,
            "has_num_key_blocks": True,
            "store_open_tail": True,
            "hist_bits": 11,
            "block_n": 1024,
            "reg_cap": 4096,
            "top_k_pad": 16,
            "has_cand_workspace": False,
            "clear_hist": True,
            "use_pdl": False,
        },
        target,
        {"num_warps": 16},
        context="gfx1201-finalize-no-cand-workspace",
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
            "has_cand_workspace": True,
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
        pytest.param(80, False, 11, 2048, 16384, 16, id="sm80-hb11-1tile16k"),
        pytest.param(120, True, 11, 2048, 8192, 16, id="sm120-pdl-hb11-1tile8k"),
        pytest.param(120, True, 11, 2048, 16384, 16, id="sm120-pdl-hb11-1tile16k"),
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
    """Verify portable LDS-atomic radix_hist, 1-tile (up to 16K), and no-cand finalize on CUDA."""
    target = cuda_target(arch)
    accel = AcceleratorTarget("cuda", f"sm{arch}")
    nv_plan = select_radix_plan(
        accel,
        SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=32768, top_k=256, q_chunk=1, d_idx=128),
    )
    radix_common: dict[str, object] = {
        "has_q_offsets": True,
        "has_num_key_blocks": True,
        "hist_bits": hist_bits,
        "block_n": hist_bn,
        "use_pdl": use_pdl,
    }
    hist_compiled = _compile_zero_spills(
        sparse_indexer_radix_hist_kernel,
        radix_common,
        target,
        {"num_warps": nv_plan.hist_warps},
        align_ptrs=True,
        is_gluon=True,
        context=f"sm{arch}-radix-hist-hb{hist_bits}-bn{hist_bn}",
    )
    _compile_zero_spills(
        sparse_indexer_radix_filter_kernel,
        radix_common,
        target,
        {"num_warps": nv_plan.filter_warps},
        context=f"sm{arch}-radix-filter-hb{hist_bits}-bn{hist_bn}",
    )
    # Verify the post-zero barrier is hoisted out of the K-tile inner loop (0 in-loop bar.sync).
    ptx_lines = hist_compiled.asm["ptx"].splitlines()
    loop_headers = [
        (i, m.group(1))
        for i, line in enumerate(ptx_lines)
        if "Inner Loop Header" in line and (m := re.match(r"^\s*(\$L__BB\w+):", line)) is not None
    ]
    assert loop_headers, f"expected inner K-tile loop header in sm{arch} radix_hist PTX"
    for hdr_idx, label in loop_headers:
        backedges = [
            i for i in range(hdr_idx + 1, len(ptx_lines)) if f"bra \t{label};" in ptx_lines[i]
        ]
        assert backedges, f"missing backedge for {label} in sm{arch} radix_hist PTX"
        loop_body = "\n".join(ptx_lines[hdr_idx : backedges[-1]])
        assert "bar.sync" not in loop_body, f"unexpected in-loop bar.sync in {label}"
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
    if single_bn == 16384:
        _compile_zero_spills(
            sparse_indexer_radix_finalize_kernel,
            {
                "has_q_offsets": True,
                "has_num_key_blocks": True,
                "store_open_tail": True,
                "hist_bits": hist_bits,
                "block_n": 1024,
                "reg_cap": 4096,
                "top_k_pad": 16,
                "has_cand_workspace": False,
                "clear_hist": False,
                "use_pdl": use_pdl,
            },
            target,
            {"num_warps": nv_plan.finalize_warps},
            context=f"sm{arch}-finalize-no-cand-workspace",
        )
        for d_idx in (128, 256):
            sh_plan = select_radix_plan(
                accel,
                SparseIndexerRadixInputs(
                    max_chunk_rows=1, k_blocks=32768, top_k=256, q_chunk=1, d_idx=d_idx
                ),
            )
            block_h, block_d, d_chunks = fused_score_hist_geometry(4, d_idx)
            score_hist_compiled = _compile_zero_spills(
                sparse_indexer_score_hist_kernel,
                {
                    "has_weights": True,
                    "has_q_offsets": True,
                    "has_num_key_blocks": True,
                    "exact_h": block_h == 4,
                    "exact_d": block_d * d_chunks == d_idx,
                    "hist_bits": hist_bits,
                    "block_h": block_h,
                    "block_k": sh_plan.fused_score_hist_block_k,
                    "block_d": block_d,
                    "d_chunks": d_chunks,
                    "compute_hist": True,
                    "hist_block": 1024,
                    "wait_zero_pdl": use_pdl,
                    "use_pdl": use_pdl,
                },
                target,
                {
                    "num_warps": sh_plan.fused_score_hist_warps,
                    "num_stages": sh_plan.fused_score_hist_stages,
                },
                context=f"sm{arch}-score-hist-fused-d{d_idx}-hb{hist_bits}",
            )
            score_ptx = score_hist_compiled.asm["ptx"]
            assert "red.global.gpu.relaxed.add.u32" in score_ptx
            assert "atom.global.gpu.acq_rel" not in score_ptx


@pytest.mark.parametrize(
    ("target", "h_idx", "q_chunk", "exp_bq", "exp_q_subs"),
    [
        pytest.param(cuda_target(120), 4, 6, 8, 1, id="sm120-h4-q6-m32"),
        pytest.param(cuda_target(120), 16, 6, 4, 2, id="sm120-h16-q6-qsubs2"),
        pytest.param(
            hip_target("gfx1201"), 4, 6, 8, 1, marks=REQUIRES_LINUX_HIP, id="gfx1201-h4-q6-m32"
        ),
        pytest.param(
            hip_target("gfx1201"), 8, 16, 8, 2, marks=REQUIRES_LINUX_HIP, id="gfx1201-h8-q16-qsubs2"
        ),
        pytest.param(
            hip_target("gfx1201"), 16, 6, 4, 2, marks=REQUIRES_LINUX_HIP, id="gfx1201-h16-q6-qsubs2"
        ),
        pytest.param(
            hip_target("gfx1201"), 32, 5, 2, 2, marks=REQUIRES_LINUX_HIP, id="gfx1201-h32-q5-qsubs2"
        ),
        pytest.param(
            hip_target("gfx1201"),
            64,
            16,
            1,
            4,
            marks=REQUIRES_LINUX_HIP,
            id="gfx1201-h64-q16-qsubs4",
        ),
        pytest.param(
            hip_target("gfx1201"),
            128,
            16,
            1,
            1,
            marks=REQUIRES_LINUX_HIP,
            id="gfx1201-h128-q16-multih",
        ),
    ],
)
def test_score_mtp_m32_and_partial_qsubs_compile_zero_spills(
    target: GPUTarget, h_idx: int, q_chunk: int, exp_bq: int, exp_q_subs: int
) -> None:
    """Verify intermediate M=32 (block_q=8, block_h=4) and partial q_subs compile with 0 spills."""
    accel = AcceleratorTarget.from_compiler_target(target)
    plan = select_score_plan(
        accel,
        SparseIndexerScoreInputs(
            q_chunk=q_chunk, k_blocks=16384, h_idx=h_idx, d_idx=128, is_int8=True, batch=16
        ),
    )
    assert (plan.block_q, plan.q_subs) == (exp_bq, exp_q_subs)
    opts: dict[str, object] = {"num_warps": plan.num_warps, "num_stages": plan.num_stages}
    if target.backend == "hip":
        opts.update(_AMD_LDS_OPTS)
    use_pdl = target.backend == "cuda"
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
            "exact_d": (128 % plan.block_d) == 0,
            "swap_grid": plan.swap_grid,
            "block_q": plan.block_q,
            "block_h": plan.block_h,
            "block_k": plan.block_k,
            "block_d": plan.block_d,
            "q_subs": plan.q_subs,
            "wait_q_pdl": use_pdl,
            "use_pdl": use_pdl,
        },
        target,
        opts,
        overrides={**_ARG_OVERRIDES, "q_ptr": "*i8"},
        align_ptrs=True,
        div16_ints=_SCORE_DIV16_STRIDES,
        context=f"{target.arch}-score-h{h_idx}-q{q_chunk}-bq{plan.block_q}-qs{plan.q_subs}",
    )


def test_sm120_primary_only_entry_kernels_emit_pdl_without_launch_pdl() -> None:
    """All 4 entry PDL producers emit launch_dependents with launch_pdl=False (no early launch)."""
    target = cuda_target(120)
    accel = AcceleratorTarget.from_compiler_target(target)
    q_comp = _compile_zero_spills(
        sparse_indexer_quantize_q_int8_kernel,
        {"has_weights": True, "block_d": 128, "use_pdl": True},
        target,
        {"num_warps": 4},
        overrides={**_ARG_OVERRIDES, "q_i8_ptr": "*i8", "q_eff_sc_ptr": "*fp32"},
        context="sm120-quantize-q-pdl-primary",
    )
    z_comp = _compile_zero_spills(
        sparse_indexer_zero_hist_kernel,
        {"hist_bits": 11, "use_pdl": True},
        target,
        {"num_warps": 4},
        context="sm120-zero-hist-pdl-primary",
    )
    sh_plan = select_radix_plan(
        accel,
        SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=4096, top_k=64, q_chunk=1, d_idx=128),
    )
    sh_bh, sh_bd, sh_d_chunks = fused_score_hist_geometry(4, 128)
    sh_comp = _compile_zero_spills(
        sparse_indexer_score_hist_kernel,
        {
            "has_weights": True,
            "has_q_offsets": True,
            "has_num_key_blocks": True,
            "exact_h": sh_bh == 4,
            "exact_d": sh_bd * sh_d_chunks == 128,
            "hist_bits": sh_plan.hist_bits,
            "block_h": sh_bh,
            "block_k": sh_plan.fused_score_hist_block_k,
            "block_d": sh_bd,
            "d_chunks": sh_d_chunks,
            "compute_hist": False,
            "hist_block": 1024,
            "wait_zero_pdl": False,
            "use_pdl": True,
        },
        target,
        {
            "num_warps": sh_plan.fused_score_hist_warps,
            "num_stages": sh_plan.fused_score_hist_stages,
        },
        context="sm120-score-hist-1tile-pdl-primary",
    )
    bf16_plan = select_score_plan(
        accel,
        SparseIndexerScoreInputs(q_chunk=4, k_blocks=4096, h_idx=4, d_idx=128, is_int8=False),
    )
    bf16_comp = _compile_zero_spills(
        sparse_indexer_score_kernel,
        {
            "is_int8": False,
            "has_weights": True,
            "has_q_offsets": True,
            "has_num_key_blocks": True,
            "use_ieee_dot": False,
            "single_h_chunk": True,
            "exact_h": True,
            "exact_d": True,
            "swap_grid": bf16_plan.swap_grid,
            "block_q": bf16_plan.block_q,
            "block_h": bf16_plan.block_h,
            "block_k": bf16_plan.block_k,
            "block_d": bf16_plan.block_d,
            "q_subs": 1,
            "wait_q_pdl": False,
            "use_pdl": True,
        },
        target,
        {"num_warps": bf16_plan.num_warps, "num_stages": bf16_plan.num_stages},
        overrides={**_ARG_OVERRIDES, "k_ptr": "*bf16"},
        align_ptrs=True,
        div16_ints=_SCORE_DIV16_STRIDES,
        context="sm120-bf16-score-pdl-primary",
    )
    for label, comp in (
        ("quantize_q", q_comp),
        ("zero_hist", z_comp),
        ("score_hist_1tile", sh_comp),
        ("bf16_score", bf16_comp),
    ):
        assert comp.metadata.launch_pdl is False, label
        ptx = comp.asm["ptx"]
        assert isinstance(ptx, str)
        assert "griddepcontrol.launch_dependents" in ptx, label
        assert "griddepcontrol.wait" not in ptx, label
