"""Pure-CPU tuning schema, validation, and 1-shot backend planner tests for ``SlotCache``."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels.cache._slot_cache._amd import backend as amd_backend
from piper_kernels.cache._slot_cache._amd import tuning as amd_tuning
from piper_kernels.cache._slot_cache._nvidia import backend as nv_backend
from piper_kernels.cache._slot_cache._nvidia import tuning as nv_tuning
from piper_kernels.cache._slot_cache.contracts import SHARED_STAGES, SlotCacheInputs


def test_canonical_tuning_tables_cover_all_seven_gpus_and_validate() -> None:
    """Every canonical NVIDIA and AMD GPU has a valid tuning table and stage vocabulary."""
    assert set(nv_tuning.ARCH_TUNINGS) == set(SUPPORTED_NVIDIA_ARCHITECTURES)
    assert set(amd_tuning.ARCH_TUNINGS) == set(SUPPORTED_AMD_ARCHITECTURES)
    assert set(SHARED_STAGES) == {"ewma", "s3_fifo", "transfer", "waves"}
    assert set(nv_tuning.VENDOR_STAGES) == {"use_pdl"}
    assert not amd_tuning.VENDOR_STAGES

    for arch, table in nv_tuning.ARCH_TUNINGS.items():
        nv_tuning.validate_tuning(table, arch=arch)
    for arch, table in amd_tuning.ARCH_TUNINGS.items():
        amd_tuning.validate_tuning(table, arch=arch)


def test_production_plan_parity_across_all_seven_canonical_gpus() -> None:
    """Verify exact production launch geometry, cache modifiers, and PDL across all 7 GPUs."""
    nv_expected_pdl = {
        "sm80": False,
        "sm86": False,
        "sm89": False,
        "sm120": True,
        "sm121": True,
    }
    for arch, exp_pdl in nv_expected_pdl.items():
        target = AcceleratorTarget("cuda", arch)
        for n_req, exp_bq, exp_bscan, exp_mt, exp_warps in (
            (1, 16, 64, False, 1),
            (16, 16, 64, False, 1),
            (17, 64, 64, False, 1),
            (64, 64, 64, False, 1),
            (65, 512, 512, False, 4),
            (512, 512, 512, False, 4),
            (513, 512, 512, True, 4),
        ):
            plan = nv_backend.BACKEND.plan(
                target,
                SlotCacheInputs(
                    num_requested=n_req, max_copies=8, max_slot_bytes=4096, use_pdl=True
                ),
            )
            assert plan.use_pdl is exp_pdl
            assert (
                plan.ewma.fetch_block_q,
                plan.ewma.fetch_block_scan,
                plan.ewma.fetch_multi_tile,
                plan.ewma.fetch_num_warps,
                plan.ewma.fetch_cache_modifier,
                plan.ewma.rebalance_block,
                plan.ewma.rebalance_num_warps,
                plan.ewma.rebalance_cache_modifier,
                plan.ewma.use_pdl,
            ) == (exp_bq, exp_bscan, exp_mt, exp_warps, "", 512, 8, "", exp_pdl)
            assert (
                plan.s3_fifo.block,
                plan.s3_fifo.batch_w,
                plan.s3_fifo.scan_w,
                plan.s3_fifo.num_warps,
                plan.s3_fifo.cache_modifier,
                plan.s3_fifo.use_pdl,
            ) == (512, 512, 512, 8, "", exp_pdl)
            assert (
                plan.waves.plan_block_q,
                plan.waves.plan_block_scan,
                plan.waves.plan_multi_tile,
                plan.waves.plan_num_warps,
                plan.waves.plan_cache_modifier,
                plan.waves.stage_block,
                plan.waves.stage_num_warps,
                plan.waves.stage_cache_modifier,
            ) == (exp_bq, exp_bscan, exp_mt, exp_warps, "", 512, 1, "")

        # Zero copies disables PDL even when arch.use_pdl and inputs.use_pdl are True.
        zero_copy_plan = nv_backend.BACKEND.plan(
            target,
            SlotCacheInputs(num_requested=16, max_copies=0, max_slot_bytes=4096, use_pdl=True),
        )
        assert zero_copy_plan.use_pdl is exp_pdl
        assert not zero_copy_plan.ewma.use_pdl
        assert not zero_copy_plan.s3_fifo.use_pdl
        assert not zero_copy_plan.transfer.use_pdl

        # Transfer geometry matches legacy select_transfer_geometry across all byte regimes.
        for slot_bytes, exp_bw, exp_tiles, exp_warps in (
            (128, 64, 1, 4),
            (256, 64, 1, 4),
            (1024, 256, 1, 4),
            (4096, 1024, 1, 4),
            (8192, 1024, 2, 8),
            (16384, 1024, 4, 8),
            (20480, 4096, 2, 8),
            (65536, 4096, 4, 8),
        ):
            tr = nv_backend.BACKEND.plan(
                target,
                SlotCacheInputs(max_copies=4, max_slot_bytes=slot_bytes, use_pdl=True),
            ).transfer
            assert (tr.block_words, tr.tiles_per_item, tr.num_warps, tr.max_grid, tr.use_pdl) == (
                exp_bw,
                exp_tiles,
                exp_warps,
                512,
                exp_pdl,
            )

    for arch in SUPPORTED_AMD_ARCHITECTURES:
        target = AcceleratorTarget("hip", arch)
        small = amd_backend.BACKEND.plan(
            target,
            SlotCacheInputs(num_requested=32, max_copies=8, max_slot_bytes=4096, use_pdl=True),
        )
        large = amd_backend.BACKEND.plan(
            target,
            SlotCacheInputs(num_requested=256, max_copies=8, max_slot_bytes=65536, use_pdl=True),
        )
        assert not small.use_pdl
        assert not small.ewma.use_pdl
        assert not small.s3_fifo.use_pdl
        assert not small.transfer.use_pdl
        # Single-warp small query omits .cg; multi-warp rebalance/s3_fifo/large query emit .cg.
        assert small.ewma.fetch_cache_modifier == ""
        assert small.ewma.rebalance_cache_modifier == ".cg"
        assert small.s3_fifo.cache_modifier == ".cg"
        assert small.waves.plan_cache_modifier == ""
        assert small.waves.stage_cache_modifier == ""
        assert large.ewma.fetch_cache_modifier == ".cg"
        assert large.waves.plan_cache_modifier == ".cg"
        transfer_key = (
            large.transfer.block_words,
            large.transfer.tiles_per_item,
            large.transfer.num_warps,
        )
        assert transfer_key == (4096, 4, 8)


def test_make_backend_overrides_produce_distinct_plans() -> None:
    """Explicit arch overrides alter NVIDIA and AMD planner outputs across every stage."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    nv_base = nv_tuning.ARCH_TUNINGS["sm120"]
    nv_override = nv_backend.make_backend(
        replace(
            nv_base,
            use_pdl=False,
            ewma=replace(nv_base.ewma, small_block_scan=128, large_warps=8, rebalance_block=256),
            s3_fifo=replace(nv_base.s3_fifo, block=256, batch_w=256, num_warps=4),
            transfer=replace(nv_base.transfer, large_block_words=2048, max_grid=256),
            waves=replace(nv_base.waves, plan_small_warps=2, stage_block=256, stage_warps=2),
        )
    )
    inp_small = SlotCacheInputs(num_requested=16, max_copies=8, max_slot_bytes=65536, use_pdl=True)
    inp_large = SlotCacheInputs(num_requested=256, max_copies=8, max_slot_bytes=65536, use_pdl=True)
    assert nv_override.plan(sm120, inp_small) != nv_backend.BACKEND.plan(sm120, inp_small)
    assert nv_override.plan(sm120, inp_large) != nv_backend.BACKEND.plan(sm120, inp_large)

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]
    amd_override = amd_backend.make_backend(
        replace(
            amd_base,
            ewma=replace(amd_base.ewma, small_warps=2),
            s3_fifo=replace(amd_base.s3_fifo, num_warps=4),
            transfer=replace(amd_base.transfer, small_warps=2, max_grid=1024),
            waves=replace(amd_base.waves, plan_small_warps=2, stage_warps=2),
        )
    )
    overridden = amd_override.plan(gfx1201, inp_small)
    assert overridden != amd_backend.BACKEND.plan(gfx1201, inp_small)
    # Multi-warp AMD override automatically enables .cg coherence.
    assert overridden.ewma.fetch_cache_modifier == ".cg"
    assert overridden.waves.plan_cache_modifier == ".cg"
    assert overridden.waves.stage_cache_modifier == ".cg"


def test_validate_tuning_rejects_invalid_configs_and_unsupported_targets() -> None:
    """validate_tuning and backends reject illegal invariants, bool-as-int, and unknown GPUs."""
    nv_base = nv_tuning.ARCH_TUNINGS["sm80"]
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]

    with pytest.raises(ValueError, match="hardware PDL"):
        nv_tuning.validate_tuning(replace(nv_base, use_pdl=True), arch="sm80")
    with pytest.raises(ValueError, match="use_pdl"):
        nv_tuning.validate_tuning(replace(nv_base, use_pdl=1), arch="sm80")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported NVIDIA"):
        nv_tuning.validate_tuning(nv_base, arch="sm75")
    with pytest.raises(ValueError, match="small_warps"):
        nv_tuning.validate_tuning(
            replace(nv_base, ewma=replace(nv_base.ewma, small_warps=True)),  # type: ignore[arg-type]
            arch="sm80",
        )
    with pytest.raises(ValueError, match="rebalance_block"):
        nv_tuning.validate_tuning(
            replace(nv_base, ewma=replace(nv_base.ewma, rebalance_block=48)),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="batch_w"):
        nv_tuning.validate_tuning(
            replace(nv_base, s3_fifo=replace(nv_base.s3_fifo, batch_w=64)),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="max_grid"):
        nv_tuning.validate_tuning(
            replace(nv_base, transfer=replace(nv_base.transfer, max_grid=0)),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="max_grid"):
        nv_tuning.validate_tuning(
            replace(nv_base, transfer=replace(nv_base.transfer, max_grid=True)),  # type: ignore[arg-type]
            arch="sm80",
        )
    with pytest.raises(ValueError, match="stage_warps"):
        nv_tuning.validate_tuning(
            replace(nv_base, waves=replace(nv_base.waves, stage_warps=3)),
            arch="sm80",
        )

    with pytest.raises(ValueError, match="Unsupported AMD"):
        amd_tuning.validate_tuning(amd_base, arch="gfx1100")
    with pytest.raises(ValueError, match="large_block_words"):
        amd_tuning.validate_tuning(
            replace(amd_base, transfer=replace(amd_base.transfer, large_block_words=128)),
            arch="gfx1201",
        )

    inp = SlotCacheInputs(num_requested=16, max_copies=4, max_slot_bytes=4096)
    with pytest.raises(ValueError, match="no NVIDIA tuning"):
        nv_backend.BACKEND.plan(AcceleratorTarget("cuda", "sm75"), inp)
    with pytest.raises(ValueError, match="no AMD RDNA4 tuning"):
        amd_backend.BACKEND.plan(AcceleratorTarget("hip", "gfx1100"), inp)
