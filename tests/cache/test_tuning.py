"""Pure-CPU tuning schema, validation, and 1-shot backend planner tests for ``cache``."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels.cache._slot_cache._amd import backend as amd_backend
from piper_kernels.cache._slot_cache._amd import tuning as amd_tuning
from piper_kernels.cache._slot_cache._nvidia import backend as nv_backend
from piper_kernels.cache._slot_cache._nvidia import tuning as nv_tuning
from piper_kernels.cache._slot_cache.contracts import SlotCacheInputs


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
            (513, 512, 512, True, 8),
        ):
            inp = SlotCacheInputs(
                num_requested=n_req, max_copies=8, max_slot_bytes=4096, use_pdl=True
            )
            ewma = nv_backend.BACKEND.plan_ewma(target, inp)
            s3 = nv_backend.BACKEND.plan_s3_fifo(target, inp)
            assert (
                ewma.fetch_block_q,
                ewma.fetch_block_scan,
                ewma.fetch_multi_tile,
                ewma.fetch_num_warps,
                ewma.fetch_cache_modifier,
                ewma.wave_map_block,
                ewma.wave_map_num_warps,
                ewma.wave_map_cache_modifier,
                ewma.use_pdl,
            ) == (exp_bq, exp_bscan, exp_mt, exp_warps, "", 512, 1, "", exp_pdl)
            assert (s3.block_w, s3.num_warps, s3.cache_modifier, s3.use_pdl) == (
                512,
                8,
                "",
                exp_pdl,
            )

        # Zero copies disables PDL even when arch.use_pdl and inputs.use_pdl are True.
        zero_inp = SlotCacheInputs(
            num_requested=16, max_copies=0, max_slot_bytes=4096, use_pdl=True
        )
        assert nv_backend.BACKEND.plan_ewma(target, zero_inp).use_pdl is exp_pdl
        assert not nv_backend.BACKEND.plan_s3_fifo(target, zero_inp).use_pdl
        assert not nv_backend.BACKEND.plan_transfer(target, zero_inp).use_pdl

        small_w = 2 if arch in ("sm120", "sm121") else 4
        large_bw = 2048 if arch in ("sm120", "sm121") else 4096
        exp_ex_grid = 32 if arch in ("sm120", "sm121") else 16
        for slot_bytes, exp_bw, exp_tiles, exp_warps in (
            (128, 64, 1, small_w),
            (256, 64, 1, small_w),
            (1024, 256, 1, small_w),
            (4096, 1024, 1, small_w),
            (8192, 1024, 2, 8),
            (16384, 1024, 4, 8),
            (20480, large_bw, 3 if large_bw == 2048 else 2, 8),
            (65536, large_bw, 8 if large_bw == 2048 else 4, 8),
        ):
            tr = nv_backend.BACKEND.plan_transfer(
                target,
                SlotCacheInputs(max_copies=4, max_slot_bytes=slot_bytes, use_pdl=True),
            )
            assert (
                tr.block_words,
                tr.tiles_per_item,
                tr.num_warps,
                tr.exchange_max_grid,
                tr.use_pdl,
            ) == (
                exp_bw,
                exp_tiles,
                exp_warps,
                exp_ex_grid,
                exp_pdl,
            )

    for arch in SUPPORTED_AMD_ARCHITECTURES:
        target = AcceleratorTarget("hip", arch)
        amd_small_in = SlotCacheInputs(
            num_requested=32, max_copies=8, max_slot_bytes=4096, use_pdl=True
        )
        amd_large_in = SlotCacheInputs(
            num_requested=256, max_copies=8, max_slot_bytes=65536, use_pdl=True
        )
        amd_mt_in = SlotCacheInputs(
            num_requested=513, max_copies=8, max_slot_bytes=65536, use_pdl=True
        )
        small_ewma = amd_backend.BACKEND.plan_ewma(target, amd_small_in)
        small_s3 = amd_backend.BACKEND.plan_s3_fifo(target, amd_small_in)
        small_tr = amd_backend.BACKEND.plan_transfer(target, amd_small_in)
        large_ewma = amd_backend.BACKEND.plan_ewma(target, amd_large_in)
        mt_ewma = amd_backend.BACKEND.plan_ewma(target, amd_mt_in)
        large_tr = amd_backend.BACKEND.plan_transfer(target, amd_large_in)
        assert not small_ewma.use_pdl
        assert not small_s3.use_pdl
        assert not small_tr.use_pdl
        assert small_ewma.fetch_cache_modifier == ""
        assert small_ewma.wave_map_cache_modifier == ""
        assert small_s3.cache_modifier == ".cg"
        assert large_ewma.fetch_cache_modifier == ".cg"
        assert (
            mt_ewma.fetch_multi_tile,
            mt_ewma.fetch_num_warps,
            mt_ewma.fetch_cache_modifier,
        ) == (
            True,
            8,
            ".cg",
        )
        assert large_tr.exchange_max_grid == (32 if arch == "gfx1201" else 16)
        assert (large_tr.block_words, large_tr.tiles_per_item, large_tr.num_warps) == (4096, 4, 8)


def test_make_backend_overrides_produce_distinct_plans() -> None:
    """Explicit arch overrides alter NVIDIA and AMD planner outputs across every stage."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    nv_base = nv_tuning.ARCH_TUNINGS["sm120"]
    nv_override = nv_backend.make_backend(
        replace(
            nv_base,
            use_pdl=False,
            ewma=replace(nv_base.ewma, small_block_scan=128, large_block_scan=256, large_warps=8),
            s3_fifo=replace(nv_base.s3_fifo, block_w=256, num_warps=4),
            transfer=replace(nv_base.transfer, large_block_words=2048, exchange_max_grid=8),
        )
    )
    inp_small = SlotCacheInputs(num_requested=16, max_copies=8, max_slot_bytes=65536, use_pdl=True)
    inp_large = SlotCacheInputs(num_requested=256, max_copies=8, max_slot_bytes=65536, use_pdl=True)
    assert nv_override.plan_ewma(sm120, inp_small) != nv_backend.BACKEND.plan_ewma(sm120, inp_small)
    assert nv_override.plan_s3_fifo(sm120, inp_small) != nv_backend.BACKEND.plan_s3_fifo(
        sm120, inp_small
    )
    assert nv_override.plan_transfer(sm120, inp_large) != nv_backend.BACKEND.plan_transfer(
        sm120, inp_large
    )
    assert nv_override.plan_ewma(sm120, inp_small).wave_map_block == 256
    assert nv_override.plan_transfer(sm120, inp_large).exchange_max_grid == 8

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]
    amd_override = amd_backend.make_backend(
        replace(
            amd_base,
            ewma=replace(amd_base.ewma, small_warps=2, large_warps=1),
            s3_fifo=replace(amd_base.s3_fifo, num_warps=4),
            transfer=replace(amd_base.transfer, small_warps=2, exchange_max_grid=16),
        )
    )
    overridden_ewma = amd_override.plan_ewma(gfx1201, inp_small)
    assert overridden_ewma != amd_backend.BACKEND.plan_ewma(gfx1201, inp_small)
    assert amd_override.plan_s3_fifo(gfx1201, inp_small) != amd_backend.BACKEND.plan_s3_fifo(
        gfx1201, inp_small
    )
    assert amd_override.plan_transfer(gfx1201, inp_small) != amd_backend.BACKEND.plan_transfer(
        gfx1201, inp_small
    )
    assert overridden_ewma.fetch_cache_modifier == ".cg"
    assert overridden_ewma.wave_map_cache_modifier == ".cg"
    overridden_mt = amd_override.plan_ewma(gfx1201, SlotCacheInputs(num_requested=513))
    assert (overridden_mt.fetch_num_warps, overridden_mt.fetch_cache_modifier) == (8, ".cg")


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
    with pytest.raises(ValueError, match="large_block_scan"):
        nv_tuning.validate_tuning(
            replace(nv_base, ewma=replace(nv_base.ewma, large_block_scan=48)),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="block_w"):
        nv_tuning.validate_tuning(
            replace(nv_base, s3_fifo=replace(nv_base.s3_fifo, block_w=64)),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="exchange_max_grid"):
        nv_tuning.validate_tuning(
            replace(nv_base, transfer=replace(nv_base.transfer, exchange_max_grid=0)),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="exchange_max_grid"):
        nv_tuning.validate_tuning(
            replace(nv_base, transfer=replace(nv_base.transfer, exchange_max_grid=128)),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="exchange_max_grid"):
        nv_tuning.validate_tuning(
            replace(nv_base, transfer=replace(nv_base.transfer, exchange_max_grid=True)),  # type: ignore[arg-type]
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
    for method in ("plan_ewma", "plan_s3_fifo", "plan_transfer"):
        with pytest.raises(ValueError, match="no NVIDIA tuning"):
            getattr(nv_backend.BACKEND, method)(AcceleratorTarget("cuda", "sm75"), inp)
        with pytest.raises(ValueError, match="no AMD RDNA4 tuning"):
            getattr(amd_backend.BACKEND, method)(AcceleratorTarget("hip", "gfx1100"), inp)
