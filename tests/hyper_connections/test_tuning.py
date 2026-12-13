"""Pure-CPU tuning schema, validation, and 1-shot backend planner tests for Hyper-Connections."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels.ops._hyper_connections._amd import backend as amd_backend
from piper_kernels.ops._hyper_connections._amd import tuning as amd_tuning
from piper_kernels.ops._hyper_connections._nvidia import backend as nv_backend
from piper_kernels.ops._hyper_connections._nvidia import tuning as nv_tuning
from piper_kernels.ops._hyper_connections.contracts import (
    SHARED_STAGES,
    HcPrepareInputs,
    MhcRmsProjInputs,
)


def test_canonical_tuning_tables_cover_all_seven_gpus_and_validate() -> None:
    """Every canonical NVIDIA and AMD GPU has a valid tuning table and stage vocabulary."""
    assert set(nv_tuning.ARCH_TUNINGS) == set(SUPPORTED_NVIDIA_ARCHITECTURES)
    assert set(amd_tuning.ARCH_TUNINGS) == set(SUPPORTED_AMD_ARCHITECTURES)
    assert set(SHARED_STAGES) == {"dense_m1", "dense_tc", "int8_m1", "int8_tc", "mhc_proj"}
    assert set(nv_tuning.VENDOR_STAGES) == {"use_pdl"}
    assert not amd_tuning.VENDOR_STAGES

    for arch, table in nv_tuning.ARCH_TUNINGS.items():
        nv_tuning.validate_tuning(table, arch=arch)
    for arch, table in amd_tuning.ARCH_TUNINGS.items():
        amd_tuning.validate_tuning(table, arch=arch)


def test_production_plan_parity_across_all_seven_canonical_gpus() -> None:
    """Verify bit-exact production plans across sm80/sm86/sm89/sm120/sm121 and gfx1200/gfx1201."""
    nvidia_cases = (
        # (arch, num_sms, expected_m1_sk_small, expected_m1_sk_large, expected_tc_max_sk,
        #  expected_int8_m16_bn, expected_int8_m16_warps, expected_int8_m32_bk, expected_use_pdl)
        ("sm80", 108, 8, 4, 32, 32, 4, 256, False),
        ("sm86", 82, 4, 2, 16, 32, 4, 256, False),
        ("sm89", 128, 8, 4, 32, 32, 4, 256, False),
        ("sm120", 170, 8, 4, 32, 16, 2, 128, True),
        ("sm121", 48, 8, 4, 32, 16, 2, 128, True),
    )
    for (
        arch,
        sms,
        exp_m1_small,
        exp_m1_large,
        exp_tc_max_sk,
        exp_int8_m16_bn,
        exp_int8_m16_warps,
        exp_int8_m32_bk,
        exp_pdl,
    ) in nvidia_cases:
        target = AcceleratorTarget(backend="cuda", architecture=arch)
        m1_small = nv_backend.BACKEND.plan_dense_m1(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1),
            num_sms=sms,
        )
        m1_large = nv_backend.BACKEND.plan_dense_m1(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=512, n_down=516, total_rows=1),
            num_sms=sms,
        )
        assert m1_small.split_k == exp_m1_small
        assert m1_large.split_k == exp_m1_large
        assert (
            m1_small.down_block_k,
            m1_small.down_num_warps,
            m1_small.down_num_stages,
            m1_small.up_block_h,
            m1_small.up_num_warps,
            m1_small.up_num_stages,
        ) == (256, 1, 2, 4, 4, 2)

        tc_small_n = nv_backend.BACKEND.plan_dense_tc(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=32, n_down=32, total_rows=4),
            num_sms=sms,
        )
        assert tc_small_n.split_k == exp_tc_max_sk
        assert tc_small_n.down_num_warps == exp_int8_m16_warps
        assert (
            tc_small_n.prep_default_warps,
            tc_small_n.reduce_num_stages,
            tc_small_n.lds_only_fences,
            tc_small_n.use_pdl,
        ) == (8, 2, False, False)

        int8_m1 = nv_backend.BACKEND.plan_int8_m1(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1),
        )
        nv_m1_spec: Any = int8_m1.spec
        assert (
            int8_m1.align_bytes,
            nv_m1_spec.down_block_n,
            nv_m1_spec.down_block_k,
            nv_m1_spec.down_num_warps,
            nv_m1_spec.active_split_k,
            nv_m1_spec.use_pdl,
        ) == (4, 4, 256, 1, 32, exp_pdl)

        int8_m16 = nv_backend.BACKEND.plan_int8_tc(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16),
            num_sms=sms,
        )
        assert (
            int8_m16.down_block_n,
            int8_m16.down_block_k,
            int8_m16.split_k,
            int8_m16.down_num_warps,
            int8_m16.use_pdl,
            int8_m16.prep_default_warps,
            int8_m16.reduce_num_stages,
            int8_m16.lds_only_fences,
        ) == (exp_int8_m16_bn, 256, 32, exp_int8_m16_warps, exp_pdl, 8, 2, False)

        int8_m32 = nv_backend.BACKEND.plan_int8_tc(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=32),
            num_sms=sms,
        )
        assert int8_m32.down_block_k == exp_int8_m32_bk
        assert int8_m32.use_pdl is exp_pdl

        proj_16 = nv_backend.BACKEND.plan_mhc_rms_proj(
            target, MhcRmsProjInputs(use_ieee_dot=False, split_fp32_w=False, block_n=32)
        )
        proj_split_32 = nv_backend.BACKEND.plan_mhc_rms_proj(
            target, MhcRmsProjInputs(use_ieee_dot=False, split_fp32_w=True, block_n=32)
        )
        proj_split_64 = nv_backend.BACKEND.plan_mhc_rms_proj(
            target, MhcRmsProjInputs(use_ieee_dot=False, split_fp32_w=True, block_n=64)
        )
        proj_ieee = nv_backend.BACKEND.plan_mhc_rms_proj(
            target, MhcRmsProjInputs(use_ieee_dot=True, split_fp32_w=False, block_n=64)
        )
        assert (proj_16.block_m, proj_16.block_k, proj_16.num_warps, proj_16.num_stages) == (
            32,
            64,
            4,
            2,
        )
        assert (
            proj_split_32.block_m,
            proj_split_32.block_k,
            proj_split_32.num_warps,
            proj_split_32.num_stages,
        ) == (32, 64, 4, 2)
        assert (
            proj_split_64.block_m,
            proj_split_64.block_k,
            proj_split_64.num_warps,
            proj_split_64.num_stages,
        ) == (32, 32, 4, 2)
        assert (
            proj_ieee.block_m,
            proj_ieee.block_k,
            proj_ieee.num_warps,
            proj_ieee.num_stages,
        ) == (
            32,
            32,
            4,
            1,
        )

    for arch, wgps in (("gfx1200", 16), ("gfx1201", 32)):
        target = AcceleratorTarget(backend="hip", architecture=arch)
        int8_m1 = amd_backend.BACKEND.plan_int8_m1(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1),
        )
        amd_m1_spec: Any = int8_m1.spec
        assert (
            int8_m1.align_bytes,
            amd_m1_spec.down_block_n,
            amd_m1_spec.down_block_k,
            amd_m1_spec.down_num_warps,
            amd_m1_spec.up_block_h,
            amd_m1_spec.up_block_r_u32,
            amd_m1_spec.up_num_warps,
        ) == (8, 4, 2048, 8, 8, 64, 1)
        assert not hasattr(amd_m1_spec, "use_pdl")

        int8_tc = amd_backend.BACKEND.plan_int8_tc(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16),
            num_sms=wgps,
        )
        assert (
            int8_tc.prep_default_warps,
            int8_tc.reduce_num_stages,
            int8_tc.lds_only_fences,
            int8_tc.use_pdl,
        ) == (4, 1, True, False)

        proj_split_32 = amd_backend.BACKEND.plan_mhc_rms_proj(
            target, MhcRmsProjInputs(use_ieee_dot=False, split_fp32_w=True, block_n=32)
        )
        proj_split_64 = amd_backend.BACKEND.plan_mhc_rms_proj(
            target, MhcRmsProjInputs(use_ieee_dot=False, split_fp32_w=True, block_n=64)
        )
        assert (
            proj_split_32.block_m,
            proj_split_32.block_k,
            proj_split_32.num_warps,
            proj_split_32.num_stages,
        ) == (32, 64, 2, 1)
        assert (
            proj_split_64.block_m,
            proj_split_64.block_k,
            proj_split_64.num_warps,
            proj_split_64.num_stages,
        ) == (32, 32, 4, 1)


def test_hc_prepare_amd_schedules() -> None:
    """Verify RDNA4 schedules account for WGP->CU counts and avoid +inject Split-K cliffs."""
    gfx1201 = AcceleratorTarget(backend="hip", architecture="gfx1201")
    gfx1200 = AcceleratorTarget(backend="hip", architecture="gfx1200")

    m1_9070 = amd_backend.BACKEND.plan_dense_m1(
        gfx1201,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1),
        num_sms=32,
    )
    assert (m1_9070.split_k, m1_9070.down_block_k, m1_9070.down_num_warps) == (4, 1024, 4)
    assert (m1_9070.up_block_h, m1_9070.up_block_r, m1_9070.up_num_warps) == (8, 256, 4)

    m1_9060 = amd_backend.BACKEND.plan_dense_m1(
        gfx1200,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1),
        num_sms=16,
    )
    assert (m1_9060.split_k, m1_9060.down_block_k, m1_9060.down_num_warps) == (2, 1024, 4)
    m1_small = amd_backend.BACKEND.plan_dense_m1(
        gfx1201,
        HcPrepareInputs(num_streams=4, hidden_dim=256, rank=64, n_down=68, total_rows=1),
        num_sms=32,
    )
    assert (m1_small.down_block_k, m1_small.down_num_warps, m1_small.up_block_h) == (256, 1, 2)

    for target, sms in ((gfx1201, 32), (gfx1200, 16), (gfx1201, 0)):
        for rows in (4, 16, 32, None):
            tc = amd_backend.BACKEND.plan_dense_tc(
                target,
                HcPrepareInputs(
                    num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=rows
                ),
                num_sms=sms,
            )
            assert (tc.split_k, tc.down_block_k, tc.down_num_warps) == (8, 128, 4)
            assert (tc.up_block_h, tc.up_block_r, tc.up_num_warps) == (16, 64, 4)
            assert tc.block_m == (32 if rows is not None and rows > 16 else 16)

    for streams, expected_bh in ((1, 16), (2, 16), (4, 16), (6, 8), (8, 8)):
        tc_g = amd_backend.BACKEND.plan_dense_tc(
            gfx1201,
            HcPrepareInputs(
                num_streams=streams,
                hidden_dim=2048,
                rank=256,
                n_down=256 + streams,
                total_rows=4,
            ),
            num_sms=32,
        )
        assert tc_g.up_block_h == expected_bh
        block_g = 1 << (streams - 1).bit_length() if streams > 1 else 1
        assert 16 <= block_g * tc_g.up_block_h <= 64


def test_hc_prepare_int8_schedules() -> None:
    """Verify Triton-free ConvRot INT8 M=1 and TC plan selection across NVIDIA and AMD."""
    sm86 = AcceleratorTarget(backend="cuda", architecture="sm86")
    sm120 = AcceleratorTarget(backend="cuda", architecture="sm120")
    gfx1200 = AcceleratorTarget(backend="hip", architecture="gfx1200")
    gfx1201 = AcceleratorTarget(backend="hip", architecture="gfx1201")

    m1_8192: Any = nv_backend.BACKEND.plan_int8_m1(
        sm120, HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1)
    ).spec
    assert (m1_8192.active_split_k, m1_8192.reduce_split_k, m1_8192.down_block_k) == (32, 32, 256)
    assert (m1_8192.down_num_warps, m1_8192.down_one_shot, m1_8192.use_pdl) == (1, True, True)

    m1_10240: Any = nv_backend.BACKEND.plan_int8_m1(
        sm86, HcPrepareInputs(num_streams=4, hidden_dim=2560, rank=256, n_down=260, total_rows=1)
    ).spec
    assert (m1_10240.active_split_k, m1_10240.reduce_split_k, m1_10240.down_block_k) == (
        20,
        32,
        512,
    )
    assert (m1_10240.down_num_warps, m1_10240.down_one_shot, m1_10240.use_pdl) == (2, True, False)

    m1_wide: Any = nv_backend.BACKEND.plan_int8_m1(
        sm120, HcPrepareInputs(num_streams=4, hidden_dim=5120, rank=512, n_down=516, total_rows=1)
    ).spec
    assert (m1_wide.down_block_k, m1_wide.down_block_n, m1_wide.down_num_warps) == (1024, 2, 4)
    assert m1_wide.up_block_r_u32 == 64

    tc_sm120_m16 = nv_backend.BACKEND.plan_int8_tc(
        sm120,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16),
        num_sms=170,
    )
    assert (
        tc_sm120_m16.block_m,
        tc_sm120_m16.down_block_k,
        tc_sm120_m16.split_k,
        tc_sm120_m16.down_num_warps,
        tc_sm120_m16.use_pdl,
    ) == (16, 256, 32, 2, True)
    assert tc_sm120_m16.max_fused_rows == 128

    tc_sm120_h2560_m16 = nv_backend.BACKEND.plan_int8_tc(
        sm120,
        HcPrepareInputs(num_streams=4, hidden_dim=2560, rank=256, n_down=260, total_rows=16),
        num_sms=170,
    )
    assert (
        tc_sm120_h2560_m16.block_m,
        tc_sm120_h2560_m16.down_block_k,
        tc_sm120_h2560_m16.split_k,
    ) == (16, 256, 40)

    tc_sm120_m32 = nv_backend.BACKEND.plan_int8_tc(
        sm120,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=32),
        num_sms=170,
    )
    assert (tc_sm120_m32.block_m, tc_sm120_m32.up_block_h, tc_sm120_m32.up_num_warps) == (32, 8, 4)

    m1_amd_8192: Any = amd_backend.BACKEND.plan_int8_m1(
        gfx1201, HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1)
    ).spec
    assert (
        m1_amd_8192.down_block_n,
        m1_amd_8192.down_block_k,
        m1_amd_8192.down_num_warps,
        m1_amd_8192.up_block_h,
        m1_amd_8192.up_block_r_u32,
        m1_amd_8192.up_num_warps,
    ) == (4, 2048, 8, 8, 64, 1)

    m1_amd_g8: Any = amd_backend.BACKEND.plan_int8_m1(
        gfx1201, HcPrepareInputs(num_streams=8, hidden_dim=2048, rank=512, n_down=520, total_rows=1)
    ).spec
    assert (m1_amd_g8.up_block_r_u32, m1_amd_g8.up_num_warps, m1_amd_g8.up_block_h) == (128, 2, 2)

    tc_amd_m16 = amd_backend.BACKEND.plan_int8_tc(
        gfx1201,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16),
        num_sms=32,
    )
    assert (
        tc_amd_m16.max_fused_rows,
        tc_amd_m16.down_block_n,
        tc_amd_m16.down_block_k,
        tc_amd_m16.split_k,
        tc_amd_m16.down_num_warps,
        tc_amd_m16.up_block_r,
        tc_amd_m16.down_num_stages,
        tc_amd_m16.up_num_stages,
        tc_amd_m16.use_pdl,
    ) == (128, 64, 128, 32, 4, 256, 1, 1, False)

    tc_amd_h2560_m16 = amd_backend.BACKEND.plan_int8_tc(
        gfx1201,
        HcPrepareInputs(num_streams=4, hidden_dim=2560, rank=256, n_down=260, total_rows=16),
        num_sms=32,
    )
    assert (
        tc_amd_h2560_m16.down_block_n,
        tc_amd_h2560_m16.down_block_k,
        tc_amd_h2560_m16.split_k,
        tc_amd_h2560_m16.down_num_warps,
    ) == (64, 128, 20, 4)

    tc_amd_r96_m16 = amd_backend.BACKEND.plan_int8_tc(
        gfx1201,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=96, n_down=100, total_rows=16),
        num_sms=32,
    )
    assert (
        tc_amd_r96_m16.down_block_n,
        tc_amd_r96_m16.down_block_k,
        tc_amd_r96_m16.split_k,
        tc_amd_r96_m16.down_num_warps,
    ) == (32, 256, 32, 4)

    tc_amd_m32 = amd_backend.BACKEND.plan_int8_tc(
        gfx1201,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=32),
        num_sms=32,
    )
    assert (
        tc_amd_m32.block_m,
        tc_amd_m32.down_block_n,
        tc_amd_m32.down_block_k,
        tc_amd_m32.split_k,
        tc_amd_m32.down_num_warps,
    ) == (32, 32, 256, 16, 4)

    tc_amd_m64 = amd_backend.BACKEND.plan_int8_tc(
        gfx1201,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=64),
        num_sms=32,
    )
    assert (
        tc_amd_m64.block_m,
        tc_amd_m64.down_block_n,
        tc_amd_m64.down_block_k,
        tc_amd_m64.split_k,
        tc_amd_m64.up_block_r,
    ) == (32, 32, 256, 8, 128)

    tc_gfx1200_m32 = amd_backend.BACKEND.plan_int8_tc(
        gfx1200,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=32),
        num_sms=16,
    )
    assert (tc_gfx1200_m32.block_m, tc_gfx1200_m32.down_block_n, tc_gfx1200_m32.split_k) == (
        32,
        32,
        8,
    )

    tc_amd_r80 = amd_backend.BACKEND.plan_int8_tc(
        gfx1201,
        HcPrepareInputs(num_streams=4, hidden_dim=256, rank=80, n_down=84, total_rows=32),
        num_sms=32,
    )
    assert (tc_amd_r80.block_m, tc_amd_r80.down_block_n) == (32, 16)

    for target, sms in ((sm86, 80), (sm120, 170), (gfx1200, 16), (gfx1201, 32)):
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


def test_hc_prepare_int8_ampere_ada_schedules() -> None:
    """Verify sm80/sm86/sm89 one-shot K=256 TC plan rules across SM counts and row sizes."""
    sm86 = AcceleratorTarget(backend="cuda", architecture="sm86")
    sm89 = AcceleratorTarget(backend="cuda", architecture="sm89")
    for sms in (0, 58, 80, 128):
        tc_sm89_m16 = nv_backend.BACKEND.plan_int8_tc(
            sm89,
            HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16),
            num_sms=sms,
        )
        assert (
            tc_sm89_m16.block_m,
            tc_sm89_m16.down_block_n,
            tc_sm89_m16.down_block_k,
            tc_sm89_m16.split_k,
            tc_sm89_m16.down_num_warps,
            tc_sm89_m16.use_pdl,
        ) == (16, 32, 256, 32, 4, False)

    tc_sm89_h2560_m16 = nv_backend.BACKEND.plan_int8_tc(
        sm89,
        HcPrepareInputs(num_streams=4, hidden_dim=2560, rank=256, n_down=260, total_rows=4),
        num_sms=58,
    )
    assert (
        tc_sm89_h2560_m16.down_block_n,
        tc_sm89_h2560_m16.down_block_k,
        tc_sm89_h2560_m16.split_k,
    ) == (32, 256, 40)

    tc_sm86_h4096_m16 = nv_backend.BACKEND.plan_int8_tc(
        sm86,
        HcPrepareInputs(num_streams=4, hidden_dim=4096, rank=256, n_down=260, total_rows=16),
        num_sms=80,
    )
    assert (tc_sm86_h4096_m16.down_block_n, tc_sm86_h4096_m16.down_block_k) == (16, 256)

    tc_sm89_m32 = nv_backend.BACKEND.plan_int8_tc(
        sm89,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=32),
        num_sms=58,
    )
    assert (
        tc_sm89_m32.block_m,
        tc_sm89_m32.down_block_n,
        tc_sm89_m32.down_block_k,
        tc_sm89_m32.split_k,
    ) == (32, 16, 256, 32)

    tc_sm89_m64 = nv_backend.BACKEND.plan_int8_tc(
        sm89,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=64),
        num_sms=58,
    )
    assert (tc_sm89_m64.block_m, tc_sm89_m64.down_block_n, tc_sm89_m64.down_block_k) == (
        32,
        16,
        128,
    )

    tc_sm89_r144 = nv_backend.BACKEND.plan_int8_tc(
        sm89,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=144, n_down=148, total_rows=4),
        num_sms=58,
    )
    assert (
        tc_sm89_r144.down_block_n,
        tc_sm89_r144.down_block_k,
        tc_sm89_r144.split_k,
    ) == (16, 256, 32)


def test_make_backend_overrides_produce_distinct_plans() -> None:
    """Verify explicit arch overrides alter NVIDIA and AMD planner outputs across every stage."""
    sm120 = AcceleratorTarget(backend="cuda", architecture="sm120")
    nv_base = nv_tuning.ARCH_TUNINGS["sm120"]
    inp_m1 = HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=1)
    inp_tc = HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16)
    proj_inp = MhcRmsProjInputs(use_ieee_dot=False, split_fp32_w=False, block_n=32)

    nv_override = nv_backend.make_backend(
        replace(
            nv_base,
            use_pdl=False,
            dense_m1=replace(nv_base.dense_m1, small_n_split_k=16, up_block_h=8),
            dense_tc=replace(nv_base.dense_tc, max_fused_rows=64, down_small_warps=4),
            int8_m1=nv_tuning.NvidiaInt8M1Tuning(
                rules=(
                    nv_tuning.NvidiaInt8M1Rule(
                        cfg=nv_tuning.NvidiaInt8M1Config(
                            down_block_n=2,
                            down_block_k=512,
                            max_split_k=8,
                            up_block_h=2,
                            up_num_warps=2,
                        )
                    ),
                )
            ),
            int8_tc=replace(nv_base.int8_tc, one_shot_wide_block_n=32, down_small_warps=4),
            mhc_proj=nv_tuning.MhcProjTuning(
                rules=(
                    nv_tuning.MhcProjRule(
                        use_ieee_dot=False,
                        split_fp32_w=False,
                        cfg=nv_tuning.MhcProjConfig(
                            block_m=64, block_k=32, num_warps=8, num_stages=1
                        ),
                    ),
                    *nv_base.mhc_proj.rules,
                )
            ),
        )
    )
    assert nv_override.plan_dense_m1(sm120, inp_m1, num_sms=170) != (
        nv_backend.BACKEND.plan_dense_m1(sm120, inp_m1, num_sms=170)
    )
    assert nv_override.plan_dense_tc(sm120, inp_tc, num_sms=170) != (
        nv_backend.BACKEND.plan_dense_tc(sm120, inp_tc, num_sms=170)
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
            dense_m1=replace(amd_base.dense_m1, large_k_block_k=512, large_h_up_block_h=4),
            dense_tc=replace(amd_base.dense_tc, max_fused_rows=64, up_max_block_r=128),
            int8_m1=replace(amd_base.int8_m1, large_k_block_k=1024, up_r256_target_gh=16),
            int8_tc=replace(amd_base.int8_tc, m16_down_block_n=32, down_num_warps=8),
            mhc_proj=amd_tuning.MhcProjTuning(
                rules=(
                    amd_tuning.MhcProjRule(
                        use_ieee_dot=False,
                        split_fp32_w=False,
                        cfg=amd_tuning.MhcProjConfig(
                            block_m=64, block_k=32, num_warps=8, num_stages=2
                        ),
                    ),
                    *amd_base.mhc_proj.rules,
                )
            ),
        )
    )
    assert amd_override.plan_dense_m1(gfx1201, inp_m1, num_sms=32) != (
        amd_backend.BACKEND.plan_dense_m1(gfx1201, inp_m1, num_sms=32)
    )
    assert amd_override.plan_dense_tc(gfx1201, inp_tc, num_sms=32) != (
        amd_backend.BACKEND.plan_dense_tc(gfx1201, inp_tc, num_sms=32)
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
    """Verify validate_tuning and backends reject illegal invariants and unknown architectures."""
    nv_base = nv_tuning.ARCH_TUNINGS["sm80"]
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]

    with pytest.raises(ValueError, match="hardware PDL"):
        nv_tuning.validate_tuning(replace(nv_base, use_pdl=True), arch="sm80")
    with pytest.raises(ValueError, match="Unsupported NVIDIA"):
        nv_tuning.validate_tuning(nv_base, arch="sm75")
    with pytest.raises(ValueError, match="large_n_split_k"):
        nv_tuning.validate_tuning(
            replace(nv_base, dense_m1=replace(nv_base.dense_m1, large_n_split_k=16)),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="catch-all"):
        nv_tuning.validate_tuning(
            replace(
                nv_base,
                int8_m1=nv_tuning.NvidiaInt8M1Tuning(
                    rules=(
                        nv_tuning.NvidiaInt8M1Rule(
                            max_flat_dim=8192,
                            cfg=nv_base.int8_m1.rules[0].cfg,
                        ),
                    )
                ),
            ),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        nv_tuning.validate_tuning(
            replace(
                nv_base,
                mhc_proj=nv_tuning.MhcProjTuning(
                    rules=(
                        nv_tuning.MhcProjRule(
                            use_ieee_dot=True,
                            split_fp32_w=True,
                            cfg=nv_base.mhc_proj.rules[0].cfg,
                        ),
                        *nv_base.mhc_proj.rules,
                    )
                ),
            ),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="Unsupported AMD"):
        amd_tuning.validate_tuning(amd_base, arch="gfx1100")
    with pytest.raises(ValueError, match="m16_down_block_n"):
        amd_tuning.validate_tuning(
            replace(amd_base, int8_tc=replace(amd_base.int8_tc, m16_down_block_n=48)),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="missing catch-all"):
        amd_tuning.validate_tuning(
            replace(amd_base, mhc_proj=amd_tuning.MhcProjTuning(rules=amd_base.mhc_proj.rules[:1])),
            arch="gfx1201",
        )

    inp = HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=256, n_down=260, total_rows=16)
    with pytest.raises(ValueError, match="no NVIDIA tuning"):
        nv_backend.BACKEND.plan_dense_tc(AcceleratorTarget("cuda", "sm75"), inp)
    with pytest.raises(ValueError, match="no AMD tuning"):
        amd_backend.BACKEND.plan_dense_tc(AcceleratorTarget("hip", "gfx1100"), inp)
