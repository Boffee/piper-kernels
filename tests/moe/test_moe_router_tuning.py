"""Pure-CPU V2 tuning schema, WaveSchedule, Split-K, and planner tests for ``moe_router``."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import BlockConfig, DispatchThreshold, TileConfig, WaveSchedule, WaveTile
from piper_kernels.ops._moe_router._amd import backend as amd_backend
from piper_kernels.ops._moe_router._amd import tuning as amd_tuning
from piper_kernels.ops._moe_router._nvidia import backend as nv_backend
from piper_kernels.ops._moe_router._nvidia import tuning as nv_tuning
from piper_kernels.ops._moe_router.contracts import TRITON_MAX_EXPERTS, MoERouterInputs


def test_production_plans_across_all_seven_canonical_gpus() -> None:
    """Verify PDL gating, AMD flags, TC/SIMT/BLAS crossovers, and overrides across all 7 GPUs."""
    nv_pdl = {"sm80": False, "sm86": False, "sm89": False, "sm120": True, "sm121": True}
    canonical_targets = (
        *(
            (
                AcceleratorTarget("cuda", arch),
                nv_backend.BACKEND,
                nv_tuning.ARCH_TUNINGS[arch],
                exp_pdl,
                False,
            )
            for arch, exp_pdl in nv_pdl.items()
        ),
        *(
            (
                AcceleratorTarget("hip", arch),
                amd_backend.BACKEND,
                amd_tuning.ARCH_TUNINGS[arch],
                False,
                True,
            )
            for arch in SUPPORTED_AMD_ARCHITECTURES
        ),
    )
    for tgt, backend, cfg, exp_pdl, is_amd in canonical_targets:
        # Decode M=1 uses 1-launch fused SIMT; E=2048 uses 2-stage SIMT + topk.
        p_m1 = backend.plan(
            tgt, MoERouterInputs(rows=1, num_experts=256, hidden_size=4096, top_k=8)
        )
        assert p_m1.splitk is not None
        assert p_m1.topk is not None
        assert (p_m1.splitk.mode, p_m1.splitk.block_m, p_m1.fuse_topk, p_m1.use_pdl) == (
            "simt",
            1,
            True,
            exp_pdl,
        )
        assert p_m1.lds_only_fences is is_amd
        assert p_m1.wave32_prep_grid is is_amd

        # Multi-row BF16 uses Split-K TC up to tc_max_rows, then BLAS + topk.
        tc_rows = 256 if cfg.tc_max_rows.limit is None else cfg.tc_max_rows.limit
        p_tc = backend.plan(
            tgt,
            MoERouterInputs(rows=tc_rows, num_experts=256, hidden_size=4096, top_k=8),
        )
        assert p_tc.splitk is not None
        assert p_tc.splitk.mode == "tc"
        assert p_tc.use_pdl is exp_pdl
        assert p_tc.lds_only_fences is is_amd
        assert p_tc.wave32_prep_grid is is_amd
        assert p_tc.topk is not None
        assert p_tc.topk.num_warps == cfg.topk.num_warps
        if cfg.tc_max_rows.limit is not None:
            p_blas = backend.plan(
                tgt,
                MoERouterInputs(
                    rows=cfg.tc_max_rows.limit + 1, num_experts=256, hidden_size=4096, top_k=8
                ),
            )
            assert p_blas.splitk is None
            assert p_blas.topk is not None
            assert not p_blas.use_pdl

        # FP32 weights use Split-K SIMT up to simt_max_rows, then BLAS + topk.
        simt_rows = 32 if cfg.simt_max_rows.limit is None else cfg.simt_max_rows.limit
        p_fp32 = backend.plan(
            tgt,
            MoERouterInputs(
                rows=simt_rows,
                num_experts=256,
                hidden_size=2048,
                top_k=8,
                is_same_16bit=False,
                has_fp32_routed_weight=True,
            ),
        )
        assert p_fp32.splitk is not None
        assert p_fp32.splitk.mode == "simt"
        assert p_fp32.splitk.block_k == cfg.simt.block_size
        if cfg.simt_max_rows.limit is not None:
            p_fp32_blas = backend.plan(
                tgt,
                MoERouterInputs(
                    rows=cfg.simt_max_rows.limit + 1,
                    num_experts=256,
                    hidden_size=2048,
                    top_k=8,
                    is_same_16bit=False,
                    has_fp32_routed_weight=True,
                ),
            )
            assert p_fp32_blas.splitk is None
            assert p_fp32_blas.topk is not None

        # Beyond register-resident top-k caps falls back to BLAS + reference top-k.
        p_over = backend.plan(
            tgt,
            MoERouterInputs(rows=16, num_experts=TRITON_MAX_EXPERTS + 1, hidden_size=2048, top_k=8),
        )
        assert p_over.splitk is None
        assert p_over.topk is None


def test_make_backend_overrides_and_cu_scaling() -> None:
    """Verify explicit overrides and CU-scaled analytical Split-K work cleanly."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    nv_base = nv_tuning.ARCH_TUNINGS["sm120"]

    custom = nv_backend.make_backend(
        replace(
            nv_base,
            tc=WaveSchedule(tiles=(WaveTile(TileConfig(32, 32, 64, num_warps=8, num_stages=2)),)),
            simt=BlockConfig(block_size=512, num_warps=8),
            topk=BlockConfig(block_size=512, num_warps=4),
            tc_max_rows=DispatchThreshold(limit=32),
            simt_max_rows=DispatchThreshold(limit=8),
            fused_simt_max_rows=DispatchThreshold(limit=4),
        )
    )
    p_tc = custom.plan(
        sm120,
        MoERouterInputs(
            rows=16,
            num_experts=256,
            hidden_size=4096,
            top_k=8,
            num_shared_experts=1,
            num_shared_gates=1,
        ),
    )
    assert p_tc.splitk is not None
    assert (
        p_tc.splitk.block_m,
        p_tc.splitk.block_n,
        p_tc.splitk.block_k,
        p_tc.splitk.num_warps,
    ) == (32, 32, 64, 8)
    assert p_tc.topk is not None
    assert (p_tc.topk.num_warps, p_tc.topk.block_sg_k) == (4, 512)
    # Single-row SIMT block_k derives from 128-bit vector load width (8x32x16B / 2B = 2048).
    p_m1_w8 = custom.plan(
        sm120, MoERouterInputs(rows=1, num_experts=256, hidden_size=4096, top_k=8)
    )
    assert p_m1_w8.splitk is not None
    assert (p_m1_w8.splitk.mode, p_m1_w8.splitk.block_k, p_m1_w8.fuse_topk) == ("simt", 2048, True)
    # PDL peels the first K-tile out of the TC loop: 2 K-tiles/CTA -> 1 loop iter -> num_stages=1.
    p_peel = nv_backend.make_backend(
        replace(
            nv_base,
            tc=WaveSchedule(tiles=(WaveTile(TileConfig(16, 16, 128, num_warps=4, num_stages=2)),)),
        )
    ).plan(sm120, MoERouterInputs(rows=4, num_experts=256, hidden_size=4096, top_k=8))
    assert p_peel.splitk is not None
    assert (p_peel.use_pdl, p_peel.splitk.split_k, p_peel.splitk.num_stages) == (True, 16, 1)
    assert custom.plan(
        sm120, MoERouterInputs(rows=4, num_experts=256, hidden_size=4096, top_k=8)
    ).fuse_topk

    # Disabling multi-row FP32 SIMT (simt_max_rows=0) must never disable fused SIMT decode.
    no_fp32_simt = nv_backend.make_backend(
        replace(
            nv_base,
            simt_max_rows=DispatchThreshold(limit=0),
            fused_simt_max_rows=DispatchThreshold(limit=2),
        )
    )
    p_decode = no_fp32_simt.plan(
        sm120, MoERouterInputs(rows=2, num_experts=256, hidden_size=4096, top_k=8)
    )
    assert p_decode.splitk is not None
    assert (p_decode.splitk.mode, p_decode.fuse_topk) == ("simt", True)
    assert (
        no_fp32_simt.plan(
            sm120,
            MoERouterInputs(
                rows=8,
                num_experts=256,
                hidden_size=4096,
                top_k=8,
                is_same_16bit=False,
                has_fp32_routed_weight=True,
            ),
        ).splitk
        is None
    )

    # Same live MP count scales 2x on RDNA4 (2 CUs/WGP) vs NVIDIA (1 CU/SM) in Split-K.
    inp = MoERouterInputs(rows=1, num_experts=128, hidden_size=8192, top_k=8)
    p_nv = nv_backend.BACKEND.plan(sm120, inp, num_multiprocessors=32)
    p_amd = amd_backend.BACKEND.plan(gfx1201, inp, num_multiprocessors=32)
    assert p_nv.splitk is not None
    assert p_amd.splitk is not None
    assert p_amd.splitk.split_k == 2 * p_nv.splitk.split_k


def test_validate_tuning_rejects_invalid_configs_and_unsupported_targets() -> None:
    """validate_tuning and backends reject illegal schemas, bool-as-int, and unknown GPUs."""
    nv_base = nv_tuning.ARCH_TUNINGS["sm80"]
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]

    with pytest.raises(ValueError, match="Unsupported architecture"):
        nv_tuning.validate_tuning(nv_base, arch="sm75")
    with pytest.raises(ValueError, match="num_warps"):
        nv_tuning.validate_tuning(
            replace(nv_base, simt=BlockConfig(block_size=256, num_warps=True)),  # type: ignore[arg-type]
            arch="sm80",
        )
    with pytest.raises(ValueError, match="block_size"):
        nv_tuning.validate_tuning(
            replace(nv_base, topk=BlockConfig(block_size=2048, num_warps=8)), arch="sm80"
        )
    with pytest.raises(ValueError, match="limit"):
        nv_tuning.validate_tuning(
            replace(nv_base, fused_simt_max_rows=DispatchThreshold(limit=0)), arch="sm80"
        )
    with pytest.raises(ValueError, match="Unsupported architecture"):
        amd_tuning.validate_tuning(amd_base, arch="gfx1100")

    inp = MoERouterInputs(rows=16, num_experts=256, hidden_size=4096, top_k=8)
    with pytest.raises(ValueError, match="no NVIDIA tuning"):
        nv_backend.BACKEND.plan(AcceleratorTarget("cuda", "sm75"), inp)
    with pytest.raises(ValueError, match="no AMD RDNA4 tuning"):
        amd_backend.BACKEND.plan(AcceleratorTarget("hip", "gfx1100"), inp)
