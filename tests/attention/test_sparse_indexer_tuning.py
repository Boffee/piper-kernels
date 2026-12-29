"""CPU unit tests for V2 sparse indexer tuning tables, invariants, and 7-GPU planners."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, TileConfig, TraitTable
from piper_kernels.attention._sparse_indexer._amd import backend as amd_backend
from piper_kernels.attention._sparse_indexer._amd import tuning as amd_tuning
from piper_kernels.attention._sparse_indexer._nvidia import backend as nv_backend
from piper_kernels.attention._sparse_indexer._nvidia import tuning as nv_tuning
from piper_kernels.attention._sparse_indexer.contracts import (
    PARALLEL_HIST_MAX_TOP_K,
    SINGLE_TILE_MAX_K,
    SINGLE_TILE_TWO_HALF_MAX_K,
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
    assert SINGLE_TILE_TWO_HALF_MAX_K == 16384
    assert hist_workspace_stride(10) == 1026
    assert hist_workspace_stride(11) == 2050


def test_nvidia_production_score_plans_across_canonical_gpus() -> None:
    """Verify NVIDIA V2 score plans and analytical SM-occupancy K-reuse across all 5 GPUs."""
    for arch, num_sms in _NV_ARCH_SMS:
        target = AcceleratorTarget("cuda", arch)
        is_sm12x = arch in ("sm120", "sm121")
        exp_bk = 64 if is_sm12x else 128

        # FP32 & multi-H (> 64 heads) stay 0-spill at block_k=64.
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=16, k_blocks=1024, h_idx=4, d_idx=128, is_fp32=True),
            num_sms=num_sms,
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
            num_sms=num_sms,
        ) == SparseIndexerScorePlan(
            block_q=1,
            block_h=64,
            block_k=64,
            block_d=64,
            num_warps=4,
            num_stages=3,
            swap_grid=True,
        )

        # Tiny K_blocks <= 64 keeps block_k=64 and skips K-reuse.
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=64, k_blocks=64, h_idx=4, d_idx=128, is_int8=True),
            num_sms=num_sms,
        ) == SparseIndexerScorePlan(
            block_q=16,
            block_h=4,
            block_k=64,
            block_d=64,
            num_warps=4,
            num_stages=3,
            swap_grid=True,
        )

        # Single-H BF16 H=32 prefill uses tuned TraitTable[TileConfig] directly.
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=16, k_blocks=1024, h_idx=32, d_idx=128),
            num_sms=num_sms,
        ) == SparseIndexerScorePlan(
            block_q=2,
            block_h=32,
            block_k=exp_bk,
            block_d=32,
            num_warps=4,
            num_stages=3,
            swap_grid=True,
        )

        # Analytical INT8 K-reuse q_subs scales with SM occupancy, including partial MTP windows
        # (q_chunk=5..7 with block_q=4 -> q_tiles=2 -> q_subs=2).
        partial_mtp = nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(
                q_chunk=6, k_blocks=16384, h_idx=16, d_idx=128, is_int8=True, batch=16
            ),
            num_sms=num_sms,
        )
        assert (partial_mtp.block_q, partial_mtp.block_h, partial_mtp.q_subs) == (4, 16, 2)

        # Intermediate M=32 tiling covers (8, 4), (4, 8), and (2, 16) without 2-3x Q padding.
        for q_chunk, h_idx, expected in ((6, 4, (8, 4)), (4, 8, (4, 8)), (2, 16, (2, 16))):
            m32 = nv_backend.BACKEND.plan_score(
                target,
                SparseIndexerScoreInputs(
                    q_chunk=q_chunk, k_blocks=4096, h_idx=h_idx, d_idx=128, is_int8=True, batch=64
                ),
                num_sms=num_sms,
            )
            assert (m32.block_q, m32.block_h) == expected

        # Analytical INT8 K-reuse q_subs scales with SM occupancy:
        # - Short K=1024 H=64 on 170-SM sm120 stays at q_subs=1 to keep >=2 CTAs/SM.
        # - Long K=16384 H=64 unlocks q_subs=16 across all 5 NVIDIA GPUs (including sm120!).
        long_h64 = nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=64, k_blocks=16384, h_idx=64, d_idx=96, is_int8=True),
            num_sms=num_sms,
        )
        assert long_h64.block_d == 128
        assert long_h64.num_stages == 2
        assert long_h64.q_subs >= 8
        if arch == "sm120":
            short_h64 = nv_backend.BACKEND.plan_score(
                target,
                SparseIndexerScoreInputs(
                    q_chunk=32, k_blocks=1024, h_idx=64, d_idx=128, is_int8=True
                ),
                num_sms=num_sms,
            )
            assert short_h64.q_subs == 1
            assert long_h64.q_subs == 16

        # INT8 H=4 long-context prefill unlocks K-reuse q_subs=2 on 170-SM sm120.
        long_h4 = nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=64, k_blocks=16384, h_idx=4, d_idx=128, is_int8=True),
            num_sms=num_sms,
        )
        assert long_h4.block_d == 128
        assert long_h4.q_subs >= 2

        # INT8 D=256 skips single-D-tile K-reuse.
        assert nv_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=64, k_blocks=1024, h_idx=4, d_idx=256, is_int8=True),
            num_sms=num_sms,
        ) == SparseIndexerScorePlan(
            block_q=16,
            block_h=4,
            block_k=exp_bk,
            block_d=64,
            num_warps=4,
            num_stages=3,
            swap_grid=True,
        )


def test_nvidia_production_radix_and_pdl_plans_across_canonical_gpus() -> None:
    """Verify NVIDIA V2 radix, score_hist, and hardware-derived PDL plans on all 5 GPUs."""
    for arch, num_sms in _NV_ARCH_SMS:
        target = AcceleratorTarget("cuda", arch)
        expect_pdl = arch in ("sm120", "sm121")

        # Small-row decode up to K=8192 uses single-tile 16-warp LDS radix, zero workspace.
        short_plan = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(
                max_chunk_rows=1, k_blocks=8192, top_k=256, q_chunk=1, d_idx=128
            ),
            num_sms=num_sms,
        )
        is_sm12x = arch in ("sm120", "sm121")
        assert short_plan == SparseIndexerRadixPlan(
            num_splits=1,
            cand_cap=0,
            block_n=8192,
            finalize_block_n=1024 if is_sm12x else 2048,
            finalize_reg_cap=2048,
            hist_warps=4 if is_sm12x else 8,
            filter_warps=4 if is_sm12x else 8,
            finalize_warps=8,
            single_tile_warps=16,
            hist_bits=11,
            fused_score_hist_splits=64,
            fused_score_hist_max_h=64,
            fused_score_hist_block_k=128,
            fused_score_hist_warps=8 if is_sm12x else 4,
            fused_score_hist_stages=1 if is_sm12x else 2,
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

        # Long DSA decode (top_k=2048, K=131072, d_idx=256): 4-chunk score_hist uses 8w/1s.
        dsa_plan = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(
                max_chunk_rows=1, k_blocks=131072, top_k=2048, q_chunk=1, d_idx=256
            ),
            num_sms=num_sms,
        )
        assert dsa_plan.use_parallel_hist is True
        assert dsa_plan.hist_bits == 11
        assert dsa_plan.finalize_reg_cap == 4096
        assert dsa_plan.use_pdl is expect_pdl
        assert (
            dsa_plan.fused_score_hist_block_k,
            dsa_plan.fused_score_hist_warps,
            dsa_plan.fused_score_hist_stages,
        ) == (128, 8, 1)

        # High-row prefill K=16384 uses 2-half single-tile (0 workspace); K=32768 uses parallel.
        prefill_16k = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=64, k_blocks=16384, top_k=256, q_chunk=64),
            num_sms=num_sms,
        )
        assert prefill_16k.use_parallel_hist is False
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
        assert prefill_32k.num_splits >= 2
        assert prefill_32k.cand_cap == 16384

        # Large top_k > 2048 with K > 16384 runs parallel hist + finalize without cand workspace.
        large_tk = nv_backend.BACKEND.plan_radix(
            target,
            SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=32768, top_k=4096, q_chunk=1),
            num_sms=num_sms,
        )
        assert large_tk.use_parallel_hist is True
        assert large_tk.cand_cap == 0

        # Batched Q=1 decode (B=64, K=4096) targets 2 waves instead of truncating eff_cus // B.
        if arch == "sm120":
            b64_q1 = nv_backend.BACKEND.plan_radix(
                target,
                SparseIndexerRadixInputs(max_chunk_rows=64, k_blocks=4096, top_k=512, q_chunk=1),
                num_sms=num_sms,
            )
            assert b64_q1.fused_score_hist_splits == 5


def test_amd_production_score_and_radix_plans_across_canonical_gpus() -> None:
    """Verify AMD RDNA4 V2 score (LLC swap_grid, K-reuse) and LDS-atomic radix plans."""
    for arch, num_wgps in _AMD_ARCH_WGPS:
        target = AcceleratorTarget("hip", arch)
        eff_cus = num_wgps * 2
        # LLC // 16: 4 MiB on gfx1201 (64 MiB IC), 2 MiB on gfx1200 (32 MiB IC).
        bf16_threshold_blocks = 16384 if arch == "gfx1201" else 8192
        int8_threshold_blocks = 32768 if arch == "gfx1201" else 16384

        at_threshold = amd_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(
                q_chunk=16, k_blocks=bf16_threshold_blocks, h_idx=4, d_idx=128
            ),
            num_sms=num_wgps,
        )
        assert at_threshold == SparseIndexerScorePlan(
            block_q=16,
            block_h=4,
            block_k=128,
            block_d=64,
            num_warps=4,
            num_stages=1,
            swap_grid=False,
        )
        above_threshold = amd_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(
                q_chunk=16, k_blocks=bf16_threshold_blocks + 1, h_idx=4, d_idx=128
            ),
            num_sms=num_wgps,
        )
        assert above_threshold.swap_grid is True

        # INT8 H=4 D=128: small-M uses single D-tile (bd=128, qs=1); multi-tile Q (>16) derives
        # exact q_subs, including partial windows (q_chunk=24 -> q_tiles=2 -> q_subs=2).
        for q_chunk, exp_bd, exp_qs in (
            (4, 128, 1),
            (16, 64, 1),
            (24, 128, 2),
            (32, 128, 2),
            (64, 128, 4),
        ):
            p_int8 = amd_backend.BACKEND.plan_score(
                target,
                SparseIndexerScoreInputs(
                    q_chunk=q_chunk, k_blocks=131072, h_idx=4, d_idx=128, is_int8=True
                ),
                num_sms=num_wgps,
            )
            assert (p_int8.block_d, p_int8.q_subs) == (exp_bd, exp_qs)

        fp32_plan = amd_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=4, k_blocks=1024, h_idx=4, d_idx=128, is_fp32=True),
            num_sms=num_wgps,
        )
        assert fp32_plan.num_warps == 4
        assert fp32_plan.block_d == 32

        # INT8 single-D-tile K-reuse generalizes to all M=64 shapes (H<=64, partial MTP).
        int8_plan = amd_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(
                q_chunk=16, k_blocks=int8_threshold_blocks, h_idx=16, d_idx=128, is_int8=True
            ),
            num_sms=num_wgps,
        )
        assert int8_plan == SparseIndexerScorePlan(
            block_q=4,
            block_h=16,
            block_k=64,
            block_d=128,
            num_warps=4,
            num_stages=1,
            swap_grid=False,
            q_subs=4,
        )
        for q_chunk, h_idx, batch, exp_bq, exp_bh, exp_qs in (
            (16, 8, 16, 8, 8, 2),
            (6, 16, 16, 4, 16, 2),
            (5, 32, 16, 2, 32, 2),
            (16, 64, 1, 1, 64, 4),
        ):
            p_m64 = amd_backend.BACKEND.plan_score(
                target,
                SparseIndexerScoreInputs(
                    q_chunk=q_chunk,
                    k_blocks=16384,
                    h_idx=h_idx,
                    d_idx=128,
                    is_int8=True,
                    batch=batch,
                ),
                num_sms=num_wgps,
            )
            assert (p_m64.block_q, p_m64.block_h, p_m64.block_k, p_m64.block_d, p_m64.q_subs) == (
                exp_bq,
                exp_bh,
                64,
                128,
                exp_qs,
            )
        int8_d256 = amd_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(
                q_chunk=16, k_blocks=int8_threshold_blocks // 2, h_idx=16, d_idx=256, is_int8=True
            ),
            num_sms=num_wgps,
        )
        assert (int8_d256.block_d, int8_d256.q_subs, int8_d256.swap_grid) == (64, 1, False)
        # Non-16-aligned d_idx and multi-H (>64 heads) stay off the single-D-tile K-reuse path.
        int8_unaligned_d = amd_backend.BACKEND.plan_score(
            target,
            SparseIndexerScoreInputs(q_chunk=32, k_blocks=16384, h_idx=16, d_idx=40, is_int8=True),
            num_sms=num_wgps,
        )
        assert (int8_unaligned_d.block_d, int8_unaligned_d.q_subs) == (32, 1)
        for is_int8 in (False, True):
            multi_h = amd_backend.BACKEND.plan_score(
                target,
                SparseIndexerScoreInputs(
                    q_chunk=16, k_blocks=16384, h_idx=128, d_idx=128, is_int8=is_int8
                ),
                num_sms=num_wgps,
            )
            assert (multi_h.block_k, multi_h.q_subs) == (64, 1)
        # Tiny k_blocks <= 64 clamps tuned block_k=128 down to 64 and skips K-reuse.
        for is_int8 in (False, True):
            tiny_k = amd_backend.BACKEND.plan_score(
                target,
                SparseIndexerScoreInputs(
                    q_chunk=64, k_blocks=64, h_idx=4, d_idx=128, is_int8=is_int8
                ),
                num_sms=num_wgps,
            )
            assert (tiny_k.block_k, tiny_k.q_subs) == (64, 1)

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
            hist_bits=11,
            fused_score_hist_splits=eff_cus,
            fused_score_hist_max_h=16,
            fused_score_hist_block_k=128,
            fused_score_hist_warps=4,
            fused_score_hist_stages=2,
            fuse_hist_in_score=False,
            lds_only_fences=True,
        )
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
            assert p.fused_score_hist_splits == eff_cus

        # Large-batch prefill (M=64, K=131072) stays on parallel LDS-atomic radix.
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
    """Verify explicit V2 tuning overrides via make_backend alter emitted plans cleanly."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    base_nv = nv_tuning.ARCH_TUNINGS["sm120"]
    alt_nv = nv_backend.make_backend(
        replace(
            base_nv,
            score=TraitTable(
                traits=("dtype",),
                entries={
                    **base_nv.score.entries,
                    ("bfloat16",): TileConfig(64, 128, 32, num_warps=8, num_stages=2),
                },
            ),
            radix_scan=BlockConfig(block_size=1024, num_warps=8),
            radix_finalize=TraitTable(
                traits=("block_size",),
                entries={
                    **base_nv.radix_finalize.entries,
                    (4096,): BlockConfig(block_size=1024, num_warps=4),
                },
            ),
        )
    )
    score_in = SparseIndexerScoreInputs(q_chunk=16, k_blocks=1024, h_idx=32, d_idx=128)
    assert nv_backend.BACKEND.plan_score(sm120, score_in) != alt_nv.plan_score(sm120, score_in)
    radix_in = SparseIndexerRadixInputs(max_chunk_rows=32, k_blocks=131072, top_k=2048, q_chunk=32)
    p_base = nv_backend.BACKEND.plan_radix(sm120, radix_in, num_sms=170)
    p_alt = alt_nv.plan_radix(sm120, radix_in, num_sms=170)
    assert (p_base.block_n, p_base.hist_warps, p_base.finalize_warps) == (2048, 4, 8)
    assert not p_base.lds_only_fences
    assert (p_alt.block_n, p_alt.hist_warps, p_alt.finalize_warps) == (1024, 8, 4)

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    base_amd = amd_tuning.ARCH_TUNINGS["gfx1201"]
    alt_amd = amd_backend.make_backend(
        replace(
            base_amd,
            score=TraitTable(
                traits=("dtype",),
                entries={
                    **base_amd.score.entries,
                    ("bfloat16",): TileConfig(64, 128, 64, num_warps=8, num_stages=1),
                },
            ),
            radix_scan=BlockConfig(block_size=1024, num_warps=8),
            radix_finalize=TraitTable(
                traits=("block_size",),
                entries={
                    **base_amd.radix_finalize.entries,
                    (2048,): BlockConfig(block_size=1024, num_warps=4),
                },
            ),
        )
    )
    amd_score_in = SparseIndexerScoreInputs(q_chunk=16, k_blocks=4096, h_idx=4, d_idx=128)
    assert alt_amd.plan_score(gfx1201, amd_score_in).block_k == 128
    amd_fin_in = SparseIndexerRadixInputs(max_chunk_rows=1, k_blocks=32768, top_k=512, q_chunk=1)
    amd_fin_plan = amd_backend.BACKEND.plan_radix(gfx1201, amd_fin_in, num_sms=32)
    assert amd_fin_plan.finalize_warps == 8
    assert amd_fin_plan.lds_only_fences
    assert alt_amd.plan_radix(gfx1201, amd_fin_in, num_sms=32).finalize_warps == 4


def test_validate_tuning_and_unsupported_target_rejection() -> None:
    """Verify validate_tuning rejects illegal tables and planners reject unsupported GPUs."""
    nv_base = nv_tuning.ARCH_TUNINGS["sm80"]
    with pytest.raises(ValueError, match="block_k=64"):
        nv_tuning.validate_tuning(
            replace(
                nv_base,
                score=TraitTable(
                    traits=("dtype",),
                    entries={
                        **nv_base.score.entries,
                        ("int8",): TileConfig(64, 64, 32, num_warps=4, num_stages=2),
                    },
                ),
            ),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="num_stages=1"):
        nv_tuning.validate_tuning(
            replace(
                nv_base,
                score_hist=TraitTable(
                    traits=("head_dim",),
                    entries={
                        **nv_base.score_hist.entries,
                        (256,): BlockConfig(block_size=128, num_warps=8, num_stages=2),
                    },
                ),
            ),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="Unsupported"):
        nv_tuning.validate_tuning(nv_base, arch="sm90")

    amd_base = amd_tuning.ARCH_TUNINGS["gfx1200"]
    with pytest.raises(ValueError, match="block_size=1024, num_warps=16"):
        amd_tuning.validate_tuning(
            replace(
                amd_base,
                radix_finalize=TraitTable(
                    traits=("block_size",),
                    entries={
                        **amd_base.radix_finalize.entries,
                        (4096,): BlockConfig(block_size=1024, num_warps=8),
                    },
                ),
            ),
            arch="gfx1200",
        )
    with pytest.raises(ValueError, match="Unsupported"):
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

    # Single-K-tile INT8 workloads (k_blocks <= block_k) must not enable q_subs K-reuse.
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm120_arch = nv_tuning.ARCH_TUNINGS["sm120"]
    be_bk128 = nv_backend.make_backend(
        replace(
            sm120_arch,
            score=TraitTable(
                traits=("dtype",),
                entries={
                    **sm120_arch.score.entries,
                    ("int8",): TileConfig(64, 128, 64, num_warps=4, num_stages=2),
                },
            ),
        )
    )
    single_k_tile = be_bk128.plan_score(
        sm120,
        SparseIndexerScoreInputs(q_chunk=64, k_blocks=128, h_idx=4, d_idx=128, is_int8=True),
        num_sms=1,
    )
    assert single_k_tile.block_k == 128
    assert single_k_tile.q_subs == 1
    multi_k_tile = be_bk128.plan_score(
        sm120,
        SparseIndexerScoreInputs(q_chunk=64, k_blocks=256, h_idx=4, d_idx=128, is_int8=True),
        num_sms=1,
    )
    assert multi_k_tile.q_subs > 1
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    amd_single_k = amd_backend.BACKEND.plan_score(
        gfx1201,
        SparseIndexerScoreInputs(q_chunk=64, k_blocks=64, h_idx=4, d_idx=128, is_int8=True),
        num_sms=1,
    )
    assert amd_single_k.q_subs == 1
    amd_multi_k = amd_backend.BACKEND.plan_score(
        gfx1201,
        SparseIndexerScoreInputs(q_chunk=64, k_blocks=128, h_idx=4, d_idx=128, is_int8=True),
        num_sms=1,
    )
    assert amd_multi_k.q_subs > 1

    # Parallel radix derives target_warps_per_cu from resolve_max_warps_per_cu (sm80=64,
    # sm120=48, gfx1201=32//2=16); at eff_cus=32, rows=16, scan=BlockConfig(4096, 8) that
    # yields distinct split counts 16 > 12 > 8.
    scan_8w = BlockConfig(4096, 8)
    radix_inp = SparseIndexerRadixInputs(max_chunk_rows=16, k_blocks=262_144, top_k=2048)
    sm80_be = nv_backend.make_backend(replace(nv_tuning.ARCH_TUNINGS["sm80"], radix_scan=scan_8w))
    sm120_be = nv_backend.make_backend(replace(sm120_arch, radix_scan=scan_8w))
    amd_be = amd_backend.make_backend(
        replace(amd_tuning.ARCH_TUNINGS["gfx1201"], radix_scan=scan_8w)
    )
    assert (
        sm80_be.plan_radix(AcceleratorTarget("cuda", "sm80"), radix_inp, num_sms=32).num_splits
        == 16
    )
    assert sm120_be.plan_radix(sm120, radix_inp, num_sms=32).num_splits == 12
    assert amd_be.plan_radix(gfx1201, radix_inp, num_sms=16).num_splits == 8
