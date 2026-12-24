"""Pure-CPU V2 tuning schema, validation, and 1-shot backend planner tests for ``cache``."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels._tuning import BlockConfig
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
        cfg = nv_tuning.ARCH_TUNINGS[arch]
        for n_req, exp_bq, exp_mt in (
            (1, 16, False),
            (16, 16, False),
            (17, 64, False),
            (64, 64, False),
            (65, 512, False),
            (512, 512, False),
            (513, 512, True),
        ):
            inp = SlotCacheInputs(
                num_requested=n_req, max_copies=8, max_slot_bytes=4096, use_pdl=True
            )
            ewma = nv_backend.BACKEND.plan_ewma(target, inp)
            s3 = nv_backend.BACKEND.plan_s3_fifo(target, inp)
            assert (
                ewma.block_q,
                ewma.block_scan,
                ewma.multi_tile,
                ewma.num_warps,
                ewma.cache_modifier,
                ewma.use_pdl,
                ewma.maxnreg,
            ) == (exp_bq, cfg.ewma.block_size, exp_mt, cfg.ewma.num_warps, "", exp_pdl, 255)
            assert (s3.block_w, s3.num_warps, s3.cache_modifier, s3.use_pdl, s3.maxnreg) == (
                cfg.s3_fifo.block_size,
                cfg.s3_fifo.num_warps,
                "",
                exp_pdl,
                255,
            )

        # Zero copies disables PDL on S3-FIFO/transfer even on PDL hardware.
        zero_inp = SlotCacheInputs(
            num_requested=16, max_copies=0, max_slot_bytes=4096, use_pdl=True
        )
        assert nv_backend.BACKEND.plan_ewma(target, zero_inp).use_pdl is exp_pdl
        assert not nv_backend.BACKEND.plan_s3_fifo(target, zero_inp).use_pdl
        assert not nv_backend.BACKEND.plan_transfer(target, zero_inp).use_pdl

        max_bw = cfg.transfer.block_size
        tr_warps = cfg.transfer.num_warps
        for slot_bytes, exp_bw in (
            (128, 64),
            (256, 64),
            (400, 128),
            (1020, 256),
            (1024, 256),
            (3072, 1024),
            (4096, min(1024, max_bw)),
            (12288, min(4096, max_bw)),
            (16384, min(4096, max_bw)),
            (20480, max_bw),
            (65536, max_bw),
        ):
            tr = nv_backend.BACKEND.plan_transfer(
                target,
                SlotCacheInputs(max_copies=4, max_slot_bytes=slot_bytes, use_pdl=True),
            )
            assert (tr.block_words, tr.num_warps, tr.use_pdl) == (exp_bw, tr_warps, exp_pdl)

    for arch in SUPPORTED_AMD_ARCHITECTURES:
        target = AcceleratorTarget("hip", arch)
        cfg = amd_tuning.ARCH_TUNINGS[arch]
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
        assert small_ewma.maxnreg is None
        assert small_s3.maxnreg is None
        exp_ewma_cm = ".cg" if cfg.ewma.num_warps > 1 else ""
        assert small_ewma.cache_modifier == exp_ewma_cm
        assert large_ewma.cache_modifier == exp_ewma_cm
        assert small_s3.cache_modifier == ".cg"
        assert (mt_ewma.multi_tile, mt_ewma.num_warps, mt_ewma.cache_modifier) == (
            True,
            cfg.ewma.num_warps,
            exp_ewma_cm,
        )
        assert (large_tr.block_words, large_tr.num_warps) == (4096, 8)


def test_make_backend_overrides_produce_distinct_plans() -> None:
    """Explicit arch overrides alter NVIDIA and AMD planner outputs across every stage."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    nv_base = nv_tuning.ARCH_TUNINGS["sm120"]
    nv_override = nv_backend.make_backend(
        replace(
            nv_base,
            ewma=BlockConfig(block_size=128, num_warps=2),
            s3_fifo=BlockConfig(block_size=256, num_warps=4),
            transfer=BlockConfig(block_size=1024, num_warps=4),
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
    assert nv_override.plan_ewma(sm120, inp_small).block_scan == 128

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]
    amd_override = amd_backend.make_backend(
        replace(
            amd_base,
            ewma=BlockConfig(block_size=64, num_warps=1),
            s3_fifo=BlockConfig(block_size=512, num_warps=4),
            transfer=BlockConfig(block_size=2048, num_warps=4),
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
    assert overridden_ewma.cache_modifier == ""


def test_validate_tuning_rejects_invalid_configs_and_unsupported_targets() -> None:
    """validate_tuning and backends reject illegal invariants, bool-as-int, and unknown GPUs."""
    nv_base = nv_tuning.ARCH_TUNINGS["sm80"]
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]

    with pytest.raises(ValueError, match="Unsupported architecture"):
        nv_tuning.validate_tuning(nv_base, arch="sm75")
    with pytest.raises(ValueError, match="num_warps"):
        nv_tuning.validate_tuning(
            replace(nv_base, ewma=BlockConfig(block_size=256, num_warps=True)),  # type: ignore[arg-type]
            arch="sm80",
        )
    with pytest.raises(ValueError, match="block_size"):
        nv_tuning.validate_tuning(
            replace(nv_base, ewma=BlockConfig(block_size=48, num_warps=4)),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="block_size"):
        nv_tuning.validate_tuning(
            replace(nv_base, s3_fifo=BlockConfig(block_size=64, num_warps=4)),
            arch="sm80",
        )
    with pytest.raises(ValueError, match="Unsupported architecture"):
        amd_tuning.validate_tuning(amd_base, arch="gfx1100")
    with pytest.raises(ValueError, match="block_size"):
        amd_tuning.validate_tuning(
            replace(amd_base, transfer=BlockConfig(block_size=128, num_warps=4)),
            arch="gfx1201",
        )

    inp = SlotCacheInputs(num_requested=16, max_copies=4, max_slot_bytes=4096)
    for method in ("plan_ewma", "plan_s3_fifo", "plan_transfer"):
        with pytest.raises(ValueError, match="no NVIDIA tuning"):
            getattr(nv_backend.BACKEND, method)(AcceleratorTarget("cuda", "sm75"), inp)
        with pytest.raises(ValueError, match="no AMD RDNA4 tuning"):
            getattr(amd_backend.BACKEND, method)(AcceleratorTarget("hip", "gfx1100"), inp)
