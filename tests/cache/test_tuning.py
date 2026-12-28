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
        default_mps = target.default_multiprocessor_count
        assert default_mps is not None
        mp_q = min(32, max(4, default_mps // 4))
        mp_h = min(32, max(4, default_mps // 2))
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
            eff_tile = min(slot_bytes, exp_bw * 4)
            need = (64 * 1024 + eff_tile - 1) // eff_tile
            exp_grid = max(mp_q, min(need, mp_h))
            tr = nv_backend.BACKEND.plan_transfer(
                target,
                SlotCacheInputs(max_copies=4, max_slot_bytes=slot_bytes, use_pdl=True),
            )
            assert (tr.block_words, tr.num_warps, tr.max_grid, tr.use_pdl) == (
                exp_bw,
                tr_warps,
                exp_grid,
                exp_pdl,
            )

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
        exp_amd_large = 8 if arch == "gfx1201" else 4
        exp_amd_small = 16 if arch == "gfx1201" else 8
        assert large_tr.max_grid == exp_amd_large
        assert small_tr.max_grid == exp_amd_small


def test_transfer_max_grid_scales_with_mp_count_tile_size_and_host_mode() -> None:
    """Host transfers bound MP occupancy by live MPs while protecting small tiles and VRAM."""
    sm80 = AcceleratorTarget("cuda", "sm80")
    sm86 = AcceleratorTarget("cuda", "sm86")
    sm89 = AcceleratorTarget("cuda", "sm89")
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm121 = AcceleratorTarget("cuda", "sm121")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")

    def _plan(
        target: AcceleratorTarget,
        *,
        slot_bytes: int,
        has_host: bool = True,
        num_mps: int = 0,
    ) -> int:
        be = nv_backend.BACKEND if target.is_nvidia_cuda else amd_backend.BACKEND
        return be.plan_transfer(
            target,
            SlotCacheInputs(
                max_copies=64,
                max_slot_bytes=slot_bytes,
                has_host=has_host,
                num_multiprocessors=num_mps,
            ),
        ).max_grid

    # Default arch MP fallback (num_mps=0) across canonical NVIDIA and AMD targets.
    assert _plan(sm80, slot_bytes=4 * 1024 * 1024) == 27
    assert _plan(sm86, slot_bytes=4 * 1024 * 1024) == 20
    assert _plan(sm121, slot_bytes=4 * 1024 * 1024) == 12
    assert _plan(gfx1201, slot_bytes=4 * 1024 * 1024) == 8
    assert _plan(gfx1200, slot_bytes=4 * 1024 * 1024) == 4

    # Large host slabs (>= 16 KiB/tile): <= 25% of live MPs clamped to [4, 32].
    assert _plan(sm120, slot_bytes=4 * 1024 * 1024, num_mps=170) == 32  # RTX 5090
    assert _plan(sm120, slot_bytes=4 * 1024 * 1024, num_mps=30) == 7  # RTX 5060
    assert _plan(sm89, slot_bytes=4 * 1024 * 1024, num_mps=24) == 6  # RTX 4060
    assert _plan(sm121, slot_bytes=4 * 1024 * 1024, num_mps=48) == 12  # DGX Spark
    assert _plan(gfx1201, slot_bytes=4 * 1024 * 1024, num_mps=32) == 8  # RX 9070 XT
    assert _plan(gfx1201, slot_bytes=4 * 1024 * 1024, num_mps=28) == 7  # RX 9070
    assert _plan(gfx1200, slot_bytes=4 * 1024 * 1024, num_mps=16) == 4  # RX 9060 XT
    assert _plan(gfx1200, slot_bytes=4 * 1024 * 1024, num_mps=1) == 4  # floor

    # Small host pages (< 16 KiB/tile): Little's-Law floor (including interior values) up to 50%.
    assert _plan(gfx1201, slot_bytes=8192, num_mps=32) == 8
    assert _plan(gfx1201, slot_bytes=6144, num_mps=32) == 11  # interior ceil(64 KiB / 6 KiB)
    assert _plan(gfx1201, slot_bytes=4096, num_mps=32) == 16
    assert _plan(gfx1201, slot_bytes=2176, num_mps=32) == 16  # small KV pages
    assert _plan(gfx1200, slot_bytes=12288, num_mps=16) == 6  # interior ceil(64 KiB / 12 KiB)
    assert _plan(gfx1200, slot_bytes=2176, num_mps=16) == 8
    assert _plan(sm120, slot_bytes=2176, num_mps=30) == 15
    assert _plan(sm121, slot_bytes=4096, num_mps=48) == 16  # interior ceil(64 KiB / 4 KiB)
    assert _plan(sm121, slot_bytes=2176, num_mps=48) == 24
    assert _plan(sm120, slot_bytes=2176, num_mps=170) == 32
    assert _plan(gfx1201, slot_bytes=0, num_mps=32) == 16  # defensive 4B floor, no div-by-zero

    # Narrower tuned transfer block_size clamps effective tile bytes to block_words * 4.
    narrow_amd = amd_backend.make_backend(
        replace(
            amd_tuning.ARCH_TUNINGS["gfx1201"], transfer=BlockConfig(block_size=1024, num_warps=8)
        )
    )
    assert (
        narrow_amd.plan_transfer(
            gfx1201,
            SlotCacheInputs(max_copies=64, max_slot_bytes=65536, num_multiprocessors=32),
        ).max_grid
        == 16
    )

    # Pure VRAM-to-VRAM put_sources (has_host=False): full MP width up to 32.
    assert _plan(gfx1201, slot_bytes=4 * 1024 * 1024, has_host=False, num_mps=32) == 32
    assert _plan(gfx1201, slot_bytes=2176, has_host=False, num_mps=32) == 32
    assert _plan(gfx1200, slot_bytes=4 * 1024 * 1024, has_host=False, num_mps=16) == 16
    assert _plan(sm120, slot_bytes=4 * 1024 * 1024, has_host=False, num_mps=30) == 30
    assert _plan(sm120, slot_bytes=4 * 1024 * 1024, has_host=False, num_mps=170) == 32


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
