"""CPU unit tests for sparse indexer tuning tables, invariants, and 7-GPU planner parity."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_indexer._amd import backend as amd_backend
from piper_kernels.attention._sparse_indexer._amd import tuning as amd_tuning
from piper_kernels.attention._sparse_indexer._nvidia import backend as nv_backend
from piper_kernels.attention._sparse_indexer._nvidia import tuning as nv_tuning
from piper_kernels.attention._sparse_indexer.contracts import (
    PARALLEL_HIST_MAX_TOP_K,
    SINGLE_TILE_MAX_K,
    SparseIndexerRadixInputs,
    SparseIndexerRadixPlan,
    SparseIndexerScoreInputs,
    SparseIndexerScorePlan,
    hist_workspace_stride,
)

_NV_ARCH_SMS: tuple[tuple[str, int], ...] = (
    ("sm80", 108),
    ("sm86", 80),
    ("sm89", 128),
    ("sm120", 170),
    ("sm121", 48),
)
_AMD_ARCH_WGPS: tuple[tuple[str, int], ...] = (
    ("gfx1200", 28),
    ("gfx1201", 32),
)


def test_contracts_constants_and_histogram_stride() -> None:
    """Verify ABI constants and histogram stride helper."""
    assert PARALLEL_HIST_MAX_TOP_K == 2048
    assert SINGLE_TILE_MAX_K == 8192
    assert hist_workspace_stride(10) == 1026
    assert hist_workspace_stride(11) == 2050


def test_nvidia_production_score_plans_across_canonical_gpus() -> None:
    """Verify bit-exact NVIDIA score plans across sm80/sm86/sm89/sm120/sm121 and all regimes."""
    for arch, _ in _NV_ARCH_SMS:
        target = AcceleratorTarget("cuda", arch)
        expected_h32_warps = 8 if arch == "sm89" else 4

        # FP32 & multi-H (> 64 heads) stay 0-spill at K=64, 4w, 2s.
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=16, k_blocks=1024, h_idx=4, d_idx=128, is_fp32=True),
        ) == SparseIndexerScorePlan(
            block_q=16,
            block_h=4,
            block_k=64,
            block_d=32,
            num_warps=4,
            num_stages=2,
            swap_grid=True,
        )
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=8, k_blocks=1024, h_idx=128, d_idx=128, is_int8=True),
        ) == SparseIndexerScorePlan(
            block_q=1,
            block_h=64,
            block_k=64,
            block_d=64,
            num_warps=4,
            num_stages=2,
            swap_grid=True,
        )

        # Tiny K_blocks <= 64 keeps block_k=64 and skips K-reuse.
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=64, k_blocks=64, h_idx=4, d_idx=128, is_int8=True),
        ) == SparseIndexerScorePlan(
            block_q=16,
            block_h=4,
            block_k=64,
            block_d=64,
            num_warps=4,
            num_stages=3,
            swap_grid=True,
        )

        # Single-H BF16 H=32 prefill: 8 warps on sm89 vs 4 warps on sm80/sm86/sm120/sm121;
        # sm120/sm121 autotune single_h_block_k=64 for long-context K=16384 throughput.
        is_sm12x = arch in ("sm120", "sm121")
        exp_single_bk = 64 if is_sm12x else 128
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=16, k_blocks=1024, h_idx=32, d_idx=128),
        ) == SparseIndexerScorePlan(
            block_q=2,
            block_h=32,
            block_k=exp_single_bk,
            block_d=32,
            num_warps=expected_h32_warps,
            num_stages=3,
            swap_grid=True,
        )
        # Same sm89 8-warp override on INT8 H=32 prefill (M=64 tile).
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=16, k_blocks=1024, h_idx=32, d_idx=128, is_int8=True),
        ) == SparseIndexerScorePlan(
            block_q=2,
            block_h=32,
            block_k=exp_single_bk,
            block_d=64,
            num_warps=expected_h32_warps,
            num_stages=3,
            swap_grid=True,
        )

        # INT8 H=64 K-reuse Q_SUBS ladder (2, 4, 8, 16) on sm8x; sm12x disables H=64 Q_SUBS.
        for q_chunk, expected_q_subs in ((2, 2), (3, 2), (4, 4), (7, 4), (8, 8), (15, 8), (32, 16)):
            assert nv_backend.BACKEND.plan_score(
                target,
                SparseIndexerScoreInputs(
                    q_chunk=q_chunk, k_blocks=1024, h_idx=64, d_idx=96, is_int8=True
                ),
            ) == SparseIndexerScorePlan(
                block_q=1,
                block_h=64,
                block_k=exp_single_bk,
                block_d=64 if is_sm12x else 128,
                num_warps=4,
                num_stages=3 if is_sm12x else 2,
                swap_grid=True,
                q_subs=1 if is_sm12x else expected_q_subs,
            )

        # INT8 H=4 Qwen4 K-reuse Q_SUBS=2 at q_chunk >= 32, D <= 128.
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=64, k_blocks=1024, h_idx=4, d_idx=128, is_int8=True),
        ) == SparseIndexerScorePlan(
            block_q=16,
            block_h=4,
            block_k=exp_single_bk,
            block_d=128,
            num_warps=4,
            num_stages=2,
            swap_grid=True,
            q_subs=2,
        )

        # INT8 H=16 prefill expands block_q to 8 on sm8x (M=128 -> 8w); sm12x uses block_q=4 (4w).
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=8, k_blocks=1024, h_idx=16, d_idx=128, is_int8=True),
        ) == SparseIndexerScorePlan(
            block_q=4 if is_sm12x else 8,
            block_h=16,
            block_k=exp_single_bk,
            block_d=64,
            num_warps=4 if is_sm12x else 8,
            num_stages=3,
            swap_grid=True,
        )

        # INT8 D=256 skips single-D-tile K-reuse.
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=64, k_blocks=1024, h_idx=4, d_idx=256, is_int8=True),
        ) == SparseIndexerScorePlan(
            block_q=16,
            block_h=4,
            block_k=exp_single_bk,
            block_d=64,
            num_warps=4,
            num_stages=3,
            swap_grid=True,
        )


def test_nvidia_production_radix_and_pdl_plans_across_canonical_gpus() -> None:
    """Verify bit-exact NVIDIA radix, fused decode score+hist, and PDL plans on all 5 GPUs."""
    for arch, num_sms in _NV_ARCH_SMS:
        target = AcceleratorTarget("cuda", arch)
        expect_pdl = arch in ("sm120", "sm121")

        # Small-row decode up to K=8192 uses single-tile 16-warp LDS radix, zero workspace.
        short_plan = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=8192, top_k=256, q_chunk=1),
            num_sms=num_sms,
        )
        assert short_plan == SparseIndexerRadixPlan(
            num_splits=1,
            cand_cap=0,
            block_n=8192,
            finalize_block_n=2048,
            finalize_reg_cap=2048,
            hist_warps=8,
            filter_warps=8,
            finalize_warps=8,
            single_tile_warps=16,
            hist_bits=10,
            fused_score_hist_splits=min(64, max(1, num_sms)),
            fused_score_hist_max_h=64,
            fused_score_hist_block_k=128,
            use_pdl=expect_pdl,
        )
        assert short_plan.use_parallel_hist is False

        # K=16384 uses 2-half single-tile for top_k>512 & prefill; Q=1 tk<=512 stays fused parallel.
        q1_16k_tk512 = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=16384, top_k=512, q_chunk=1),
            num_sms=num_sms,
        )
        assert q1_16k_tk512.use_parallel_hist is True
        q1_16k_tk2048 = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=16384, top_k=2048, q_chunk=1),
            num_sms=num_sms,
        )
        assert q1_16k_tk2048.use_parallel_hist is False
        assert (q1_16k_tk2048.block_n, q1_16k_tk2048.single_tile_warps, q1_16k_tk2048.cand_cap) == (
            16384,
            16,
            0,
        )

        # Long DSA decode (top_k=2048, K=131072): parallel 11-bit hist + fused score+hist + PDL.
        dsa_plan = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=131072, top_k=2048, q_chunk=1),
            num_sms=num_sms,
        )
        assert dsa_plan.use_parallel_hist is True
        assert dsa_plan.hist_bits == 11
        assert dsa_plan.block_n == 2048
        assert dsa_plan.finalize_reg_cap == 4096
        assert dsa_plan.use_pdl is expect_pdl
        assert dsa_plan.fused_score_hist_max_h == 64
        assert dsa_plan.fused_score_hist_block_k == 128

        # High-row prefill K=16384 uses 2-half single-tile (0 workspace); K=32768 uses parallel.
        prefill_16k = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=64, k_blocks=16384, top_k=256, q_chunk=64),
            num_sms=num_sms,
        )
        assert prefill_16k.use_parallel_hist is False
        assert prefill_16k.use_pdl is False
        assert prefill_16k.fused_score_hist_splits == 0
        assert (prefill_16k.block_n, prefill_16k.single_tile_warps, prefill_16k.cand_cap) == (
            16384,
            16,
            0,
        )

        prefill_32k = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=64, k_blocks=32768, top_k=256, q_chunk=64),
            num_sms=num_sms,
        )
        assert prefill_32k.use_parallel_hist is True
        assert prefill_32k.num_splits >= 4
        assert prefill_32k.filter_warps == 4
        assert prefill_32k.finalize_warps == 4
        assert prefill_32k.cand_cap == 16384

        # Large top_k > 2048 with K > 16384 runs parallel hist + finalize without cand workspace.
        large_tk = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=32768, top_k=4096, q_chunk=1),
            num_sms=num_sms,
        )
        assert large_tk.use_parallel_hist is True
        assert large_tk.cand_cap == 0


def test_amd_production_score_and_radix_plans_across_canonical_gpus() -> None:
    """Verify bit-exact AMD RDNA4 score K-reuse/L2 thresholds and LDS-atomic radix plans."""
    for arch, num_wgps in _AMD_ARCH_WGPS:
        target = AcceleratorTarget("hip", arch)
        eff_cus = num_wgps * 2
        bf16_threshold_blocks = 16384 if arch == "gfx1201" else 32768
        int8_threshold_blocks = 32768 if arch == "gfx1201" else 65536
        expected_fp32_warps = 4 if arch == "gfx1201" else 8

        # Key buffer at threshold (4 MiB gfx1201, 8 MiB gfx1200) keeps standard (K, Q) grid order.
        at_threshold = amd_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(
                q_chunk=16, k_blocks=bf16_threshold_blocks, h_idx=4, d_idx=128
            ),
        )
        assert at_threshold == SparseIndexerScorePlan(
            block_q=16,
            block_h=4,
            block_k=64,
            block_d=64,
            num_warps=4,
            num_stages=2,
            swap_grid=False,
        )
        # Just above threshold switches to swapped (Q, K) grid order for L2/Infinity-Cache K reuse.
        above_threshold = amd_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(
                q_chunk=16, k_blocks=bf16_threshold_blocks + 1, h_idx=4, d_idx=128
            ),
        )
        assert above_threshold.swap_grid is True

        # INT8 H=4 D=128: small-M uses single D-tile (bd=128, qs=1); Q>=32 derives exact
        # floor_pow2(Q // 16) q_subs (2 at Q=32, 4 at Q>=64) without wasting masked sub-tiles.
        for q_chunk, exp_bd, exp_qs in ((4, 128, 1), (16, 64, 1), (32, 128, 2), (64, 128, 4)):
            p_int8 = amd_backend.BACKEND.plan_score(
                target,
                SparseIndexerScoreInputs(
                    q_chunk=q_chunk, k_blocks=131072, h_idx=4, d_idx=128, is_int8=True
                ),
            )
            assert (p_int8.block_d, p_int8.q_subs) == (exp_bd, exp_qs)

        # FP32 uses max BLOCK_D=32 (4w on gfx1201, 8w on gfx1200); INT8 H=16 uses 4w and 1B keys.
        fp32_plan = amd_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=4, k_blocks=1024, h_idx=4, d_idx=128, is_fp32=True),
        )
        assert fp32_plan.num_warps == expected_fp32_warps
        assert fp32_plan.block_d == 32
        int8_plan = amd_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(
                q_chunk=16, k_blocks=int8_threshold_blocks, h_idx=16, d_idx=128, is_int8=True
            ),
        )
        assert int8_plan.num_warps == 4
        assert int8_plan.block_d == 64
        # Exact threshold in 1-byte INT8 keys -> swap_grid=False.
        assert int8_plan.swap_grid is False

        # Single-tile 4x8-bit up to K=16384 (4096 -> 8w, 8192 -> 16w, 16384 -> 32w, 0 workspace).
        short_radix = amd_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=8192, top_k=2048, q_chunk=1),
            num_sms=num_wgps,
        )
        assert short_radix == SparseIndexerRadixPlan(
            num_splits=1,
            cand_cap=0,
            block_n=8192,
            finalize_block_n=1024,
            finalize_reg_cap=4096,
            hist_warps=4,
            filter_warps=4,
            finalize_warps=16,
            single_tile_warps=16,
            hist_bits=10,
            fused_score_hist_splits=eff_cus,
            fused_score_hist_max_h=16,
            fused_score_hist_block_k=128,
            fuse_hist_in_score=False,
        )
        assert short_radix.use_parallel_hist is False
        assert (
            amd_backend.BACKEND.plan_radix(
                target,
                SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=4096, top_k=128, q_chunk=1),
                num_sms=num_wgps,
            ).single_tile_warps
            == 8
        )
        amd_16k = amd_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=64, k_blocks=16384, top_k=2048, q_chunk=64),
            num_sms=num_wgps,
        )
        assert amd_16k.use_parallel_hist is False
        assert (amd_16k.block_n, amd_16k.single_tile_warps, amd_16k.cand_cap) == (16384, 32, 0)
        amd_large_tk = amd_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=32768, top_k=4096, q_chunk=1),
            num_sms=num_wgps,
        )
        assert amd_large_tk.use_parallel_hist is True
        assert amd_large_tk.cand_cap == 0

        # Medium parallel decode (K=32768): saturates all CUs in score_hist (no atomics) + 11-bit.
        med_radix = amd_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=32768, top_k=256, q_chunk=1),
            num_sms=num_wgps,
        )
        assert med_radix.use_parallel_hist is True
        assert med_radix.hist_bits == 11
        assert med_radix.fuse_hist_in_score is False
        assert med_radix.num_splits == 16
        assert med_radix.fused_score_hist_splits == eff_cus
        assert med_radix.fused_score_hist_block_k == 128

        # Large-top_k DSA decode (top_k=2048, K=131072): 11-bit LDS hist + reg_cap=4096, bn=1024.
        for tk, exp_rc, exp_fw in ((512, 2048, 8), (513, 4096, 16), (2048, 4096, 16)):
            p = amd_backend.BACKEND.plan_radix(
                target,
                SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=131072, top_k=tk, q_chunk=1),
                num_sms=num_wgps,
            )
            assert p.use_parallel_hist is True
            assert p.hist_bits == 11
            assert p.finalize_reg_cap == exp_rc
            assert p.finalize_block_n == 1024
            assert p.finalize_warps == exp_fw
            assert p.num_splits == 64
            assert p.fused_score_hist_splits == eff_cus

        # Large-batch prefill (M=64, K=131072) also stays on parallel LDS-atomic radix.
        prefill_radix = amd_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=64, k_blocks=131072, top_k=2048, q_chunk=64),
            num_sms=num_wgps,
        )
        assert prefill_radix.use_parallel_hist is True
        assert prefill_radix.hist_bits == 11
        assert prefill_radix.num_splits == 4
        assert prefill_radix.fused_score_hist_splits == 0


def test_make_backend_overrides_produce_distinct_plans() -> None:
    """Verify explicit tuning overrides via make_backend alter emitted plans cleanly."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    base_nv = nv_tuning.ARCH_TUNINGS["sm120"]
    alt_nv = nv_backend.make_backend(
        replace(
            base_nv,
            use_pdl=False,
            score=replace(base_nv.score, single_h_block_k=64, h32_prefill_warps=8),
            radix=replace(base_nv.radix, small_rows_block_n=2048, hist_bits_large_topk=10),
        )
    )
    score_in = SparseIndexerScoreInputs(q_chunk=16, k_blocks=1024, h_idx=32, d_idx=128)
    assert nv_backend.BACKEND.plan_score(sm120, score_in) != alt_nv.plan_score(sm120, score_in)
    radix_in = SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=32768, top_k=2048, q_chunk=1)
    p_base = nv_backend.BACKEND.plan_radix(sm120, radix_in, num_sms=170)
    p_alt = alt_nv.plan_radix(sm120, radix_in, num_sms=170)
    assert p_base.use_pdl is True
    assert p_alt.use_pdl is False
    assert p_base.block_n == 1024
    assert p_alt.block_n == 2048
    assert p_base.hist_bits == 11
    assert p_alt.hist_bits == 10

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    base_amd = amd_tuning.ARCH_TUNINGS["gfx1201"]
    alt_amd = amd_backend.make_backend(
        replace(
            base_amd,
            score=replace(base_amd.score, swap_grid_key_bytes_threshold=0, block_k=128),
            radix=replace(
                base_amd.radix,
                block_n=1024,
                split_ctas_per_cu=2,
                finalize_warps=4,
            ),
        )
    )
    amd_score_in = SparseIndexerScoreInputs(q_chunk=16, k_blocks=4096, h_idx=4, d_idx=128)
    assert amd_backend.BACKEND.plan_score(gfx1201, amd_score_in).swap_grid is False
    assert alt_amd.plan_score(gfx1201, amd_score_in).swap_grid is True
    assert alt_amd.plan_score(gfx1201, amd_score_in).block_k == 128
    amd_radix_in = SparseIndexerRadixInputs(
        max_chunk_rows=16, k_blocks=131072, top_k=256, q_chunk=16
    )
    assert amd_backend.BACKEND.plan_radix(gfx1201, amd_radix_in, num_sms=32).num_splits == 16
    assert alt_amd.plan_radix(gfx1201, amd_radix_in, num_sms=32).num_splits == 8
    amd_fin_in = SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=32768, top_k=512, q_chunk=1)
    assert amd_backend.BACKEND.plan_radix(gfx1201, amd_fin_in, num_sms=32).finalize_warps == 8
    assert alt_amd.plan_radix(gfx1201, amd_fin_in, num_sms=32).finalize_warps == 4


def test_validate_tuning_and_unsupported_target_rejection() -> None:
    """Verify validate_tuning rejects illegal tables and planners reject unsupported GPUs."""
    nv_base = nv_tuning.ARCH_TUNINGS["sm80"]
    with pytest.raises(ValueError, match="use_pdl"):
        nv_tuning.validate_tuning(replace(nv_base, use_pdl=True), arch="sm80")
    with pytest.raises(ValueError, match="single_h_block_k"):
        nv_tuning.validate_tuning(
            replace(nv_base, score=replace(nv_base.score, single_h_block_k=32)), arch="sm80"
        )
    with pytest.raises(ValueError, match="hist_bits_large_topk"):
        nv_tuning.validate_tuning(
            replace(nv_base, radix=replace(nv_base.radix, hist_bits_large_topk=12)), arch="sm80"
        )
    with pytest.raises(ValueError, match="Unsupported NVIDIA architecture"):
        nv_tuning.validate_tuning(nv_base, arch="sm90")

    amd_base = amd_tuning.ARCH_TUNINGS["gfx1200"]
    with pytest.raises(ValueError, match="swap_grid_key_bytes_threshold"):
        amd_tuning.validate_tuning(
            replace(amd_base, score=replace(amd_base.score, swap_grid_key_bytes_threshold=-1)),
            arch="gfx1200",
        )
    with pytest.raises(ValueError, match="split_ctas_per_cu"):
        amd_tuning.validate_tuning(
            replace(amd_base, radix=replace(amd_base.radix, split_ctas_per_cu=0)),
            arch="gfx1200",
        )
    with pytest.raises(ValueError, match="Unsupported AMD architecture"):
        amd_tuning.validate_tuning(amd_base, arch="gfx1100")

    unsupported = AcceleratorTarget("cuda", "sm90")
    with pytest.raises(ValueError, match="no NVIDIA tuning"):
        nv_backend.BACKEND.plan_score(
            unsupported, SparseIndexerScoreInputs(q_chunk=1, k_blocks=64, h_idx=4, d_idx=64)
        )
    with pytest.raises(ValueError, match="no AMD RDNA4 tuning"):
        amd_backend.BACKEND.plan_radix(
            unsupported, SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=64, top_k=16)
        )
