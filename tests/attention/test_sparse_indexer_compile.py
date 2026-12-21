"""Offline zero-spill Triton compilation tests for sparse indexer kernels."""

from __future__ import annotations

import pytest
from _compile_resources import REQUIRES_LINUX_HIP, compile_and_assert_zero_spills, hip_target
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_indexer._amd import backend as amd_backend
from piper_kernels.attention._sparse_indexer.contracts import SparseIndexerRadixInputs
from piper_kernels.attention._sparse_indexer.kernels import sparse_indexer_radix_finalize_kernel

_FINALIZE_SIG: dict[str, str] = {
    **dict.fromkeys(("u_ptr", "cand_u_ptr"), "*u32"),
    **dict.fromkeys(
        (
            "hist_ptr",
            "cand_ids_ptr",
            "q_offsets_ptr",
            "num_key_blocks_ptr",
            "out_ids_ptr",
            "out_counts_ptr",
            "out_tail_starts_ptr",
            "out_tail_lens_ptr",
        ),
        "*i32",
    ),
    **dict.fromkeys(
        (
            "stride_ub",
            "stride_uq",
            "stride_hist_row",
            "stride_cand_row",
            "stride_ob",
            "stride_oq",
            "stride_cb",
            "stride_cq",
        ),
        "i64",
    ),
    **dict.fromkeys(
        (
            "q_start",
            "q_offset_scalar",
            "q_chunk",
            "k_blocks",
            "top_k",
            "cand_cap",
            "block_tokens",
            "window_left",
            "eff_right",
        ),
        "i32",
    ),
}


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("arch", "num_wgps", "top_k", "store_open_tail", "clear_hist"),
    [
        pytest.param("gfx1201", 32, 1024, False, False, id="gfx1201-tk1024-decode"),
        pytest.param("gfx1201", 32, 2048, False, False, id="gfx1201-tk2048-decode"),
        pytest.param("gfx1201", 32, 2048, True, True, id="gfx1201-tk2048-tail-prefill"),
        pytest.param("gfx1200", 28, 2048, True, True, id="gfx1200-tk2048-tail-smoke"),
    ],
)
def test_amd_large_topk_radix_finalize_compiles_zero_spills(
    arch: str,
    num_wgps: int,
    top_k: int,
    store_open_tail: bool,
    clear_hist: bool,
) -> None:
    """Verify AMD RDNA4 large-top_k finalize (reg_cap=4096, 16 warps) has 0 VGPR/SGPR spills."""
    accel = AcceleratorTarget("hip", arch)
    plan = amd_backend.BACKEND.plan_radix(
        accel,
        SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=131072, top_k=top_k, q_chunk=1),
        num_sms=num_wgps,
    )
    assert plan.use_parallel_hist is True
    assert plan.hist_bits == 10
    assert plan.finalize_reg_cap == 4096
    assert plan.finalize_block_n == 2048
    assert plan.finalize_warps == 16

    compile_and_assert_zero_spills(
        ASTSource(
            sparse_indexer_radix_finalize_kernel,
            _FINALIZE_SIG,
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
        ),
        hip_target(arch),
        {"num_warps": plan.finalize_warps},
        max_vgpr_spills=0,
        max_sgpr_spills=0,
        max_private_scratch_bytes=0,
        check_global_scratch=True,
        context=f"{arch}-finalize-tk{top_k}-tail={store_open_tail}-clear={clear_hist}",
    )
