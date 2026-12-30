"""Pure-CPU V2 tuning schema, validation, and 1-shot backend planner tests for HC."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    DispatchThreshold,
    TileConfig,
    TraitTable,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.ops._hyper_connections._amd import backend as amd_backend
from piper_kernels.ops._hyper_connections._amd import tuning as amd_tuning
from piper_kernels.ops._hyper_connections._nvidia import backend as nv_backend
from piper_kernels.ops._hyper_connections._nvidia import tuning as nv_tuning
from piper_kernels.ops._hyper_connections.contracts import (
    HcPrepareInputs,
    MhcRmsProjInputs,
)


def test_mhc_proj_mutually_exclusive_flags() -> None:
    """Verify mhc_proj rejects mutually exclusive use_ieee_dot + split_fp32_w flags."""
    sm120 = AcceleratorTarget(backend="cuda", architecture="sm120")
    with pytest.raises(ValueError, match="mutually exclusive"):
        nv_backend.BACKEND.plan_mhc_rms_proj(
            sm120,
            MhcRmsProjInputs(use_ieee_dot=True, split_fp32_w=True, block_n=32),
        )


def test_production_plans_across_all_seven_canonical_gpus() -> None:
    """Verify V2 plans, PDL gating, and TraitTable lookups across all 7 canonical GPUs."""
    nv_cases = (
        ("sm80", 108, False),
        ("sm86", 82, False),
        ("sm89", 128, False),
        ("sm120", 170, True),
        ("sm121", 48, True),
    )
    for arch, sms, exp_pdl in nv_cases:
        target = AcceleratorTarget(backend="cuda", architecture=arch)
        tbl = nv_tuning.ARCH_TUNINGS[arch]

        m1 = nv_backend.BACKEND.plan_m1(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1),
            num_sms=sms,
        )
        assert (
            m1.down_block_n,
            m1.down_block_k,
            m1.down_num_warps,
            m1.down_num_stages,
            m1.up_block_h,
            m1.up_num_warps,
            m1.up_num_stages,
            m1.use_pdl,
        ) == (
            tbl.m1_down.block_n,
            tbl.m1_down.block_k,
            tbl.m1_down.num_warps,
            tbl.m1_down.num_stages,
            tbl.m1_up.block_size,
            tbl.m1_up.num_warps,
            tbl.m1_up.num_stages,
            exp_pdl,
        )
        assert m1.split_k >= 1
        assert (m1.split_k & (m1.split_k - 1)) == 0

        tc = nv_backend.BACKEND.plan_tc(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16),
            num_sms=sms,
        )
        assert tc.max_fused_rows == tbl.tc_max_rows.limit
        assert tc.use_pdl is exp_pdl
        assert (tc.prep_default_warps, tc.reduce_num_stages, tc.lds_only_fences) == (8, 2, False)

        int8_m1 = nv_backend.BACKEND.plan_int8_m1(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1),
        )
        nv_spec: Any = int8_m1.spec
        assert int8_m1.align_bytes == 4
        assert (
            nv_spec.down_block_n,
            nv_spec.down_block_k,
            nv_spec.down_num_warps,
            nv_spec.down_num_stages,
            nv_spec.up_num_warps,
            nv_spec.up_num_stages,
            nv_spec.use_pdl,
        ) == (
            tbl.int8_m1_down.block_n,
            tbl.int8_m1_down.block_k,
            tbl.int8_m1_down.num_warps,
            tbl.int8_m1_down.num_stages,
            tbl.int8_m1_up.num_warps,
            tbl.int8_m1_up.num_stages,
            exp_pdl,
        )
        assert nv_spec.down_one_shot is True

        int8_tc = nv_backend.BACKEND.plan_int8_tc(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16),
            num_sms=sms,
        )
        assert int8_tc.max_fused_rows == tbl.int8_tc_max_rows.limit
        assert (
            int8_tc.use_pdl,
            int8_tc.prep_default_warps,
            int8_tc.reduce_num_stages,
            int8_tc.lds_only_fences,
        ) == (exp_pdl, 8, 2, False)

        for use_ieee, split_fp32, bn, dtype_key in (
            (False, False, 32, "bfloat16"),
            (False, False, 64, "bfloat16"),
            (False, True, 32, "bfloat16_fp32w"),
            (False, True, 64, "bfloat16_fp32w"),
            (True, False, 32, "float32"),
            (True, False, 64, "float32"),
        ):
            proj = nv_backend.BACKEND.plan_mhc_rms_proj(
                target,
                MhcRmsProjInputs(use_ieee_dot=use_ieee, split_fp32_w=split_fp32, block_n=bn),
            )
            exp_cfg = tbl.mhc_proj.entries[(dtype_key, bn)]
            assert (proj.block_m, proj.block_k, proj.num_warps, proj.num_stages) == (
                exp_cfg.block_m,
                exp_cfg.block_k,
                exp_cfg.num_warps,
                exp_cfg.num_stages,
            )

    for arch, wgps in (("gfx1200", 28), ("gfx1201", 32)):
        target = AcceleratorTarget(backend="hip", architecture=arch)
        tbl = amd_tuning.ARCH_TUNINGS[arch]

        m1 = amd_backend.BACKEND.plan_m1(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1),
            num_sms=wgps,
        )
        assert (m1.down_block_k, m1.down_num_warps, m1.down_num_stages, m1.use_pdl) == (
            tbl.m1_down.block_k,
            tbl.m1_down.num_warps,
            tbl.m1_down.num_stages,
            False,
        )

        int8_m1 = amd_backend.BACKEND.plan_int8_m1(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1),
        )
        amd_spec: Any = int8_m1.spec
        assert (
            int8_m1.align_bytes,
            amd_spec.down_block_n,
            amd_spec.down_block_k,
            amd_spec.down_num_warps,
            amd_spec.down_num_stages,
            amd_spec.up_block_h,
            amd_spec.up_block_r_u32,
            amd_spec.up_num_warps,
            amd_spec.up_num_stages,
            amd_spec.num_wgps,
        ) == (
            8,
            tbl.int8_m1_down.block_n,
            tbl.int8_m1_down.block_k,
            tbl.int8_m1_down.num_warps,
            tbl.int8_m1_down.num_stages,
            tbl.int8_m1_up.block_size // 4,
            64,
            tbl.int8_m1_up.num_warps,
            tbl.int8_m1_up.num_stages,
            target.default_multiprocessor_count,
        )
        int8_m1_live: Any = amd_backend.BACKEND.plan_int8_m1(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1),
            num_sms=wgps,
        ).spec
        assert int8_m1_live.num_wgps == wgps
        assert not hasattr(amd_spec, "use_pdl")

        int8_tc = amd_backend.BACKEND.plan_int8_tc(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16),
            num_sms=wgps,
        )
        assert (
            int8_tc.max_fused_rows,
            int8_tc.prep_default_warps,
            int8_tc.reduce_num_stages,
            int8_tc.lds_only_fences,
            int8_tc.use_pdl,
        ) == (tbl.int8_tc_max_rows.limit, 4, 1, True, False)


def test_hc_prepare_occupancy_and_stream_alignment_invariants() -> None:
    """Verify M=1 occupancy clamping, stream-aligned Split-K, and non-divisible-rank planning."""
    sm86 = AcceleratorTarget(backend="cuda", architecture="sm86")
    sm120 = AcceleratorTarget(backend="cuda", architecture="sm120")
    gfx1200 = AcceleratorTarget(backend="hip", architecture="gfx1200")
    gfx1201 = AcceleratorTarget(backend="hip", architecture="gfx1201")

    # Small hidden_dim clamps up_block_h cleanly via L0 clamp_pow2_block_size, and live num_sms
    # scales NVIDIA int8_m1 up_block_h cleanly for smaller SKUs sharing an architecture table.
    m1_small_nv = nv_backend.BACKEND.plan_m1(
        sm120,
        HcPrepareInputs(num_streams=4, hidden_dim=256, rank=64, n_down=68, total_rows=1),
        num_sms=170,
    )
    assert m1_small_nv.up_block_h <= 2
    assert m1_small_nv.down_block_k <= 1024
    int8_m1_170: Any = nv_backend.BACKEND.plan_int8_m1(
        sm120,
        HcPrepareInputs(num_streams=4, hidden_dim=320, rank=256, n_down=260, total_rows=1),
        num_sms=170,
    ).spec
    int8_m1_48: Any = nv_backend.BACKEND.plan_int8_m1(
        sm120,
        HcPrepareInputs(num_streams=4, hidden_dim=320, rank=256, n_down=260, total_rows=1),
        num_sms=48,
    ).spec
    assert int8_m1_170.up_block_h < int8_m1_48.up_block_h

    m1_small_amd = amd_backend.BACKEND.plan_m1(
        gfx1201,
        HcPrepareInputs(num_streams=4, hidden_dim=256, rank=64, n_down=68, total_rows=1),
        num_sms=32,
    )
    assert m1_small_amd.up_block_h <= 4
    assert m1_small_amd.down_block_k == 1024

    # AMD RDNA4 M=1 must still Split-K when rank fits inside the CU wave budget (no collapse to 1).
    for target, wgps in ((gfx1200, 28), (gfx1201, 32)):
        m1_r128 = amd_backend.BACKEND.plan_m1(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=128, n_down=132, total_rows=1),
            num_sms=wgps,
        )
        assert m1_r128.split_k > 1

    # Rows in 17..31 already pad to >= 32 under block_m=16, so block_m=32 stays eligible,
    # whereas rows <= 16 stay capped at block_m=16 to avoid 2x wasted M-padding.
    bm_sched = WaveSchedule(
        tiles=(
            WaveTile(TileConfig(16, 16, 128, 4, 1), wave_cost=1.0),
            WaveTile(TileConfig(32, 16, 128, 4, 1), wave_cost=1.2),
        )
    )
    be_bm = nv_backend.make_backend(replace(nv_tuning.ARCH_TUNINGS["sm120"], tc_up=bm_sched))
    plan_m8 = be_bm.plan_tc(
        sm120,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=8),
        num_sms=170,
    )
    plan_m20 = be_bm.plan_tc(
        sm120,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=20),
        num_sms=170,
    )
    assert plan_m8.up_block_m == 16
    assert plan_m20.up_block_m == 32

    # Wide rank (> 256) on AMD int8_m1 caps packed gh <= 16 for 0B spills.
    m1_amd_g8: Any = amd_backend.BACKEND.plan_int8_m1(
        gfx1201, HcPrepareInputs(num_streams=8, hidden_dim=2048, rank=512, n_down=520, total_rows=1)
    ).spec
    assert (m1_amd_g8.up_block_r_u32, m1_amd_g8.up_num_warps, m1_amd_g8.up_block_h) == (128, 2, 2)

    # Stream count scaling keeps packed gh = block_g * up_block_h within schedule bounds.
    for target, sms, max_gh in ((gfx1201, 32, 64), (sm120, 170, 128)):
        be = amd_backend.BACKEND if target.is_amd_hip else nv_backend.BACKEND
        for streams in (1, 2, 4, 6, 8):
            tc_g = be.plan_tc(
                target,
                HcPrepareInputs(
                    num_streams=streams,
                    hidden_dim=2048,
                    rank=256,
                    n_down=256 + streams,
                    total_rows=16,
                ),
                num_sms=sms,
            )
            block_g = 1 << (streams - 1).bit_length() if streams > 1 else 1
            assert tc_g.up_block_h >= 1
            assert 16 <= block_g * tc_g.up_block_h <= max_gh

    # Non-32-divisible rank (e.g. rank=80, 144) stays eligible for block_n=32 without forcing
    # down_block_n down to 16 (hc_down_int8_tc_kernel uses dedicated inject tiles).
    bn32_sched = WaveSchedule(
        tiles=(WaveTile(TileConfig(32, 32, 128, 4, 2), wave_cost=1.0),),
    )
    be_bn32_nv = nv_backend.make_backend(
        replace(nv_tuning.ARCH_TUNINGS["sm120"], int8_tc_down=bn32_sched)
    )
    be_bn32_amd = amd_backend.make_backend(
        replace(amd_tuning.ARCH_TUNINGS["gfx1201"], int8_tc_down=bn32_sched)
    )
    for target, sms, be in ((sm120, 170, be_bn32_nv), (gfx1201, 32, be_bn32_amd)):
        for rank in (80, 144):
            plan = be.plan_int8_tc(
                target,
                HcPrepareInputs(
                    num_streams=4, hidden_dim=2048, rank=rank, n_down=rank, total_rows=32
                ),
                num_sms=sms,
            )
            assert plan.down_block_n == 32

    # Stream-aligned Split-K invariant holds across all GPUs, rows, and hidden_dims.
    for target, sms in ((sm86, 80), (sm120, 170), (gfx1200, 28), (gfx1201, 32)):
        be = amd_backend.BACKEND if target.is_amd_hip else nv_backend.BACKEND
        for rows in (16, 32, 64, 128):
            for hidden_dim in (192, 256, 2048, 2560, 4096):
                plan = be.plan_int8_tc(
                    target,
                    HcPrepareInputs(
                        num_streams=4,
                        hidden_dim=hidden_dim,
                        rank=256,
                        n_down=260,
                        total_rows=rows,
                    ),
                    num_sms=sms,
                )
                assert hidden_dim % plan.down_block_k == 0
                assert plan.split_k % 4 == 0
                assert (hidden_dim // plan.down_block_k) % (plan.split_k // 4) == 0


def test_make_backend_overrides_produce_distinct_plans() -> None:
    """Verify explicit V2 arch overrides alter NVIDIA and AMD planner outputs for every stage."""
    sm120 = AcceleratorTarget(backend="cuda", architecture="sm120")
    nv_base = nv_tuning.ARCH_TUNINGS["sm120"]
    inp_m1 = HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1)
    inp_tc = HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16)
    proj_inp = MhcRmsProjInputs(use_ieee_dot=False, split_fp32_w=False, block_n=32)

    nv_override = nv_backend.make_backend(
        replace(
            nv_base,
            m1_down=TileConfig(block_m=1, block_n=2, block_k=256, num_warps=2, num_stages=1),
            m1_up=BlockConfig(block_size=8, num_warps=2, num_stages=1),
            tc_down=WaveSchedule(
                tiles=(
                    WaveTile(
                        config=TileConfig(
                            block_m=16, block_n=32, block_k=64, num_warps=8, num_stages=1
                        )
                    ),
                )
            ),
            tc_up=WaveSchedule(
                tiles=(
                    WaveTile(
                        config=TileConfig(
                            block_m=32, block_n=32, block_k=128, num_warps=8, num_stages=1
                        )
                    ),
                )
            ),
            tc_max_rows=DispatchThreshold(limit=64),
            int8_m1_down=TileConfig(block_m=1, block_n=2, block_k=256, num_warps=1, num_stages=1),
            int8_m1_up=BlockConfig(block_size=8, num_warps=4, num_stages=1),
            int8_tc_down=WaveSchedule(
                tiles=(
                    WaveTile(
                        config=TileConfig(
                            block_m=32, block_n=16, block_k=128, num_warps=8, num_stages=1
                        )
                    ),
                )
            ),
            int8_tc_up=WaveSchedule(
                tiles=(
                    WaveTile(
                        config=TileConfig(
                            block_m=32, block_n=32, block_k=128, num_warps=8, num_stages=1
                        )
                    ),
                )
            ),
            int8_tc_max_rows=DispatchThreshold(limit=64),
            mhc_proj=TraitTable(
                traits=nv_base.mhc_proj.traits,
                entries={
                    **nv_base.mhc_proj.entries,
                    ("bfloat16", 32): TileConfig(
                        block_m=64, block_n=1, block_k=32, num_warps=8, num_stages=1
                    ),
                },
            ),
        )
    )
    assert nv_override.plan_m1(sm120, inp_m1, num_sms=170) != (
        nv_backend.BACKEND.plan_m1(sm120, inp_m1, num_sms=170)
    )
    assert nv_override.plan_tc(sm120, inp_tc, num_sms=170) != (
        nv_backend.BACKEND.plan_tc(sm120, inp_tc, num_sms=170)
    )
    assert nv_override.plan_int8_m1(sm120, inp_m1) != nv_backend.BACKEND.plan_int8_m1(sm120, inp_m1)
    assert nv_override.plan_int8_tc(sm120, inp_tc, num_sms=170) != (
        nv_backend.BACKEND.plan_int8_tc(sm120, inp_tc, num_sms=170)
    )
    assert nv_override.plan_mhc_rms_proj(sm120, proj_inp) != (
        nv_backend.BACKEND.plan_mhc_rms_proj(sm120, proj_inp)
    )

    gfx1201 = AcceleratorTarget(backend="hip", architecture="gfx1201")
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]
    amd_override = amd_backend.make_backend(
        replace(
            amd_base,
            m1_down=TileConfig(block_m=1, block_n=2, block_k=512, num_warps=2, num_stages=1),
            m1_up=BlockConfig(block_size=4, num_warps=4, num_stages=2),
            tc_down=WaveSchedule(
                tiles=(
                    WaveTile(
                        config=TileConfig(
                            block_m=32, block_n=32, block_k=64, num_warps=2, num_stages=2
                        )
                    ),
                )
            ),
            tc_up=WaveSchedule(
                tiles=(
                    WaveTile(
                        config=TileConfig(
                            block_m=32, block_n=32, block_k=64, num_warps=2, num_stages=2
                        )
                    ),
                )
            ),
            tc_max_rows=DispatchThreshold(limit=32),
            int8_m1_down=TileConfig(block_m=1, block_n=2, block_k=1024, num_warps=4, num_stages=2),
            int8_m1_up=BlockConfig(block_size=16, num_warps=1, num_stages=2),
            int8_tc_down=WaveSchedule(
                tiles=(
                    WaveTile(
                        config=TileConfig(
                            block_m=32, block_n=16, block_k=128, num_warps=8, num_stages=2
                        )
                    ),
                )
            ),
            int8_tc_up=WaveSchedule(
                tiles=(
                    WaveTile(
                        config=TileConfig(
                            block_m=32, block_n=32, block_k=128, num_warps=8, num_stages=1
                        )
                    ),
                )
            ),
            int8_tc_max_rows=DispatchThreshold(limit=64),
            mhc_proj=TraitTable(
                traits=amd_base.mhc_proj.traits,
                entries={
                    **amd_base.mhc_proj.entries,
                    ("bfloat16", 32): TileConfig(
                        block_m=64, block_n=1, block_k=32, num_warps=8, num_stages=1
                    ),
                },
            ),
        )
    )
    assert amd_override.plan_m1(gfx1201, inp_m1, num_sms=32) != (
        amd_backend.BACKEND.plan_m1(gfx1201, inp_m1, num_sms=32)
    )
    assert amd_override.plan_tc(gfx1201, inp_tc, num_sms=32) != (
        amd_backend.BACKEND.plan_tc(gfx1201, inp_tc, num_sms=32)
    )
    assert amd_override.plan_int8_m1(gfx1201, inp_m1) != amd_backend.BACKEND.plan_int8_m1(
        gfx1201, inp_m1
    )
    assert amd_override.plan_int8_tc(gfx1201, inp_tc, num_sms=32) != (
        amd_backend.BACKEND.plan_int8_tc(gfx1201, inp_tc, num_sms=32)
    )
    assert amd_override.plan_mhc_rms_proj(gfx1201, proj_inp) != (
        amd_backend.BACKEND.plan_mhc_rms_proj(gfx1201, proj_inp)
    )


def test_validate_tuning_rejects_invalid_configs_and_unsupported_targets() -> None:
    """Verify V2 SCHEMA validation rejects illegal invariants and unknown architectures."""
    nv_base = nv_tuning.ARCH_TUNINGS["sm80"]
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]

    with pytest.raises(ValueError, match="Unsupported architecture"):
        nv_tuning.validate_tuning(nv_base, arch="sm75")
    with pytest.raises(ValueError, match="block_k // 256"):
        nv_tuning.validate_tuning(
            replace(
                nv_base,
                int8_m1_down=TileConfig(
                    block_m=1, block_n=4, block_k=512, num_warps=4, num_stages=2
                ),
            ),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="tc_max_rows"):
        nv_tuning.validate_tuning(
            replace(nv_base, tc_max_rows=DispatchThreshold(limit=-1)),
            arch="sm80",
        )
    nv_tuning.validate_tuning(
        replace(nv_base, tc_max_rows=DispatchThreshold(limit=None)),
        arch="sm80",
    )
    with pytest.raises(ValueError, match="Unsupported architecture"):
        amd_tuning.validate_tuning(amd_base, arch="gfx1100")
    with pytest.raises(ValueError, match="block_k // 256"):
        amd_tuning.validate_tuning(
            replace(
                amd_base,
                int8_m1_down=TileConfig(
                    block_m=1, block_n=4, block_k=2048, num_warps=4, num_stages=1
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="block_k <= 128"):
        amd_tuning.validate_tuning(
            replace(
                amd_base,
                int8_tc_down=WaveSchedule(
                    tiles=(
                        WaveTile(
                            config=TileConfig(
                                block_m=16, block_n=64, block_k=256, num_warps=4, num_stages=1
                            )
                        ),
                    )
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="<= 4096"):
        amd_tuning.validate_tuning(
            replace(
                amd_base,
                tc_up=WaveSchedule(
                    tiles=(
                        WaveTile(
                            config=TileConfig(
                                block_m=64, block_n=128, block_k=64, num_warps=8, num_stages=1
                            )
                        ),
                    )
                ),
            ),
            arch="gfx1201",
        )
    amd_wide_bf16 = replace(
        amd_base,
        tc_down=WaveSchedule(
            tiles=(
                WaveTile(config=TileConfig(64, 32, 64, num_warps=8, num_stages=2)),
                WaveTile(config=TileConfig(64, 16, 64, num_warps=8, num_stages=1)),
            )
        ),
        tc_up=WaveSchedule(
            tiles=(
                WaveTile(config=TileConfig(32, 128, 64, num_warps=8, num_stages=1), wave_cost=1.1),
                WaveTile(config=TileConfig(64, 64, 64, num_warps=8, num_stages=1), wave_cost=1.0),
            )
        ),
    )
    amd_tuning.validate_tuning(amd_wide_bf16, arch="gfx1201")
    wide_bf16_be = amd_backend.make_backend(amd_wide_bf16)
    wide_bf16_m32 = wide_bf16_be.plan_tc(
        AcceleratorTarget("hip", "gfx1201"),
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=32),
        num_sms=32,
    )
    assert (wide_bf16_m32.up_block_m, wide_bf16_m32.up_block_h, wide_bf16_m32.up_num_warps) == (
        32,
        32,
        8,
    )
    wide_bf16_m64 = wide_bf16_be.plan_tc(
        AcceleratorTarget("hip", "gfx1201"),
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=64),
        num_sms=32,
    )
    assert (wide_bf16_m64.block_m, wide_bf16_m64.down_block_n, wide_bf16_m64.down_num_warps) == (
        64,
        32,
        8,
    )
    assert (wide_bf16_m64.up_block_m, wide_bf16_m64.up_block_h, wide_bf16_m64.up_num_warps) == (
        64,
        16,
        8,
    )

    with pytest.raises(ValueError, match="<= 4096"):
        amd_tuning.validate_tuning(
            replace(
                amd_base,
                int8_tc_down=WaveSchedule(
                    tiles=(
                        WaveTile(
                            config=TileConfig(
                                block_m=128, block_n=64, block_k=128, num_warps=8, num_stages=1
                            )
                        ),
                    )
                ),
            ),
            arch="gfx1201",
        )
    amd_wide = replace(
        amd_base,
        int8_tc_down=WaveSchedule(
            tiles=(
                WaveTile(config=TileConfig(64, 64, 128, num_warps=8, num_stages=1)),
                WaveTile(config=TileConfig(128, 32, 128, num_warps=8, num_stages=1)),
                WaveTile(config=TileConfig(64, 32, 64, num_warps=4, num_stages=2)),
            )
        ),
        int8_tc_up=WaveSchedule(
            tiles=(
                WaveTile(config=TileConfig(64, 128, 128, num_warps=8, num_stages=1)),
                WaveTile(config=TileConfig(128, 64, 128, num_warps=8, num_stages=1)),
                WaveTile(config=TileConfig(128, 128, 64, num_warps=8, num_stages=1)),
            )
        ),
    )
    amd_tuning.validate_tuning(amd_wide, arch="gfx1201")
    wide_plan = amd_backend.make_backend(amd_wide).plan_int8_tc(
        AcceleratorTarget("hip", "gfx1201"),
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=64),
        num_sms=32,
    )
    assert (wide_plan.block_m, wide_plan.down_block_n) == (64, 64)
    assert (wide_plan.up_block_m, wide_plan.up_block_h) == (64, 32)
    amd_wide_m128 = replace(
        amd_base,
        int8_tc_down=WaveSchedule(
            tiles=(WaveTile(config=TileConfig(128, 32, 128, num_warps=8, num_stages=1)),)
        ),
        int8_tc_up=WaveSchedule(
            tiles=(WaveTile(config=TileConfig(128, 128, 64, num_warps=8, num_stages=1)),)
        ),
    )
    wide_m128_plan = amd_backend.make_backend(amd_wide_m128).plan_int8_tc(
        AcceleratorTarget("hip", "gfx1201"),
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=128),
        num_sms=32,
    )
    assert (wide_m128_plan.block_m, wide_m128_plan.down_block_n) == (128, 32)
    assert (wide_m128_plan.up_block_m, wide_m128_plan.up_block_h) == (128, 32)

    inp = HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16)
    with pytest.raises(ValueError, match="no NVIDIA tuning"):
        nv_backend.BACKEND.plan_tc(AcceleratorTarget("cuda", "sm75"), inp)
    with pytest.raises(ValueError, match="no AMD tuning"):
        amd_backend.BACKEND.plan_tc(AcceleratorTarget("hip", "gfx1100"), inp)


def test_amd_wave_planners_use_physical_wgps_for_two_term_and_cus_for_legacy() -> None:
    """Verify AMD TC planners divide waves by 32 WGPs for 2-term schedules and 64 CUs for legacy."""
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    tile_32 = TileConfig(16, 32, 64, 4, 1)
    tile_64 = TileConfig(16, 64, 64, 4, 1)
    legacy = WaveSchedule(
        tiles=(WaveTile(tile_32, wave_cost=1.0), WaveTile(tile_64, wave_cost=1.5))
    )
    two_term = WaveSchedule(
        tiles=(
            WaveTile(tile_32, wave_cost=1.0, cta_cost=0.001),
            WaveTile(tile_64, wave_cost=1.5, cta_cost=0.001),
        )
    )
    assert not legacy.has_two_term_costs
    assert two_term.has_two_term_costs
    assert not WaveSchedule(tiles=()).has_two_term_costs

    # rows=16, cols=4*512=2048 -> tile_32 spawns 64 CTAs (1 CU wave / 2 WGP waves),
    # tile_64 spawns 32 CTAs (1 wave under both). Legacy picks tile_32 (up_block_h=8);
    # 2-term picks tile_64 (up_block_h=16).
    inp = HcPrepareInputs(num_streams=4, hidden_dim=512, rank=256, n_down=260, total_rows=16)
    base = amd_tuning.ARCH_TUNINGS["gfx1201"]
    legacy_be = amd_backend.make_backend(replace(base, tc_up=legacy, int8_tc_up=legacy))
    two_term_be = amd_backend.make_backend(replace(base, tc_up=two_term, int8_tc_up=two_term))
    assert legacy_be.plan_tc(gfx1201, inp, num_sms=32).up_block_h == 8
    assert two_term_be.plan_tc(gfx1201, inp, num_sms=32).up_block_h == 16
    assert legacy_be.plan_int8_tc(gfx1201, inp, num_sms=32).up_block_h == 8
    assert two_term_be.plan_int8_tc(gfx1201, inp, num_sms=32).up_block_h == 16


def test_hc_m1_splitk_caps_warps_per_cu_to_hardware_limit() -> None:
    """Verify AMD RDNA4 M=1 Split-K targets 16w/CU (50% of 32) while NVIDIA targets 24w/SM."""
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    sm120 = AcceleratorTarget("cuda", "sm120")
    inp = HcPrepareInputs(num_streams=4, hidden_dim=4096, rank=96, n_down=96, total_rows=1)
    # Apples-to-apples at 64 compute units with a 2-warp m1_down tile (block_n=1, 96 base CTAs):
    # - gfx1201 (32 WGPs = 64 CUs, 16w/CU): 8 waves/CU = 512 CTA budget (512//96=5) -> split_k == 4
    # - sm120   (64 SMs,           24w/SM): 12 waves/SM = 768 CTA budget (768//96=8) -> split_k == 8
    # (16w/SM on sm120 would have produced split_k == 4, proving 24 vs 16 discrimination.)
    assert amd_backend.BACKEND.plan_m1(gfx1201, inp, num_sms=32).split_k == 4
    sm120_2w = nv_backend.make_backend(
        replace(
            nv_tuning.ARCH_TUNINGS["sm120"],
            m1_down=replace(nv_tuning.ARCH_TUNINGS["sm120"].m1_down, block_n=1, num_warps=2),
        )
    )
    assert sm120_2w.plan_m1(sm120, inp, num_sms=64).split_k == 8
