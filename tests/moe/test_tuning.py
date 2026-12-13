"""Unit tests for MoE 4-role tuning tables, invariants, and pure-CPU vendor backends."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe import contracts
from piper_kernels.ops._moe._amd import backend as amd_backend
from piper_kernels.ops._moe._amd import tuning as amd_tuning
from piper_kernels.ops._moe._nvidia import backend as nv_backend
from piper_kernels.ops._moe._nvidia import tuning as nv_tuning


def test_stage_vocabularies_and_canonical_arch_coverage() -> None:
    """Verify SHARED_STAGES / VENDOR_STAGES disjointness and exact 7-GPU coverage."""
    assert set(contracts.SHARED_STAGES) == {
        "int8_prefill",
        "int8_gemv",
        "trellis_gemv",
        "trellis_gluon",
        "epilogue",
        "trellis_scratch_bytes",
    }
    assert set(nv_tuning.VENDOR_STAGES) == {"use_pdl"}
    assert set(amd_tuning.VENDOR_STAGES) == {"use_int8_accumulator_seed", "coop_decode"}
    assert contracts.SHARED_STAGES.isdisjoint(nv_tuning.VENDOR_STAGES)
    assert contracts.SHARED_STAGES.isdisjoint(amd_tuning.VENDOR_STAGES)
    assert nv_tuning.VENDOR_STAGES.isdisjoint(amd_tuning.VENDOR_STAGES)

    assert set(nv_tuning.ARCH_TUNINGS) == {"sm80", "sm86", "sm89", "sm120", "sm121"}
    assert set(amd_tuning.ARCH_TUNINGS) == {"gfx1200", "gfx1201"}

    for arch, table in nv_tuning.ARCH_TUNINGS.items():
        nv_tuning.validate_tuning(table, arch=arch)
        assert nv_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", arch)) == table
    for arch, table in amd_tuning.ARCH_TUNINGS.items():
        amd_tuning.validate_tuning(table, arch=arch)
        assert amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", arch)) == table


def test_resolve_arch_tuning_rejects_unsupported_targets() -> None:
    """Verify unlisted or wrong-vendor architectures resolve to None."""
    for target in (
        AcceleratorTarget("cuda", "sm75"),
        AcceleratorTarget("cuda", "sm87"),
        AcceleratorTarget("cuda", "sm90"),
        AcceleratorTarget("cuda", "sm100"),
        AcceleratorTarget("hip", "gfx1201"),
        AcceleratorTarget("cpu", None),
    ):
        assert nv_tuning.resolve_arch_tuning(target) is None

    for target in (
        AcceleratorTarget("hip", "gfx1100"),
        AcceleratorTarget("hip", "gfx942"),
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cpu", None),
    ):
        assert amd_tuning.resolve_arch_tuning(target) is None


def test_nvidia_arch_tuning_invariants_and_rejections() -> None:
    """Verify NVIDIA tuning values across SM80..SM121 and strict validation rejections."""
    sm80 = nv_tuning.ARCH_TUNINGS["sm80"]
    sm89 = nv_tuning.ARCH_TUNINGS["sm89"]
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]
    sm121 = nv_tuning.ARCH_TUNINGS["sm121"]

    assert sm80.use_pdl is False
    assert sm89.use_pdl is False
    assert sm120.use_pdl is True
    assert sm121.use_pdl is True
    assert sm120.trellis_scratch_bytes == 64 * 1024 * 1024
    assert sm121.trellis_scratch_bytes == 32 * 1024 * 1024

    # Reject PDL on SM80/SM86/SM89.
    for arch in ("sm80", "sm86", "sm89"):
        with pytest.raises(ValueError, match="use_pdl=True"):
            nv_tuning.validate_tuning(
                replace(nv_tuning.ARCH_TUNINGS[arch], use_pdl=True), arch=arch
            )

    # Reject non-bool use_pdl (int 1 is not bool).
    bad_pdl: Any = replace(sm120, use_pdl=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="use_pdl"):
        nv_tuning.validate_tuning(bad_pdl, arch="sm120")

    # Reject bool-for-int in int8_gemv and unsupported batched_block_m=2.
    bad_bm = replace(sm120, int8_gemv=replace(sm120.int8_gemv, batched_block_m=2))
    with pytest.raises(ValueError, match="NvidiaInt8GemvConfig"):
        nv_tuning.validate_tuning(bad_bm, arch="sm120")

    bad_bool: Any = replace(sm120, int8_gemv=replace(sm120.int8_gemv, batched_max_avg_m=True))
    with pytest.raises(ValueError, match="NvidiaInt8GemvConfig"):
        nv_tuning.validate_tuning(bad_bool, arch="sm120")

    # Reject missing unconditional catch-all in trellis_gemv.
    no_catchall_gemv = replace(
        sm120,
        trellis_gemv=nv_tuning.NvidiaTrellisGemvTuning(rules=(sm120.trellis_gemv.rules[0],)),
    )
    with pytest.raises(ValueError, match="catch-all"):
        nv_tuning.validate_tuning(no_catchall_gemv, arch="sm120")

    # Reject missing is_bs256 catch-all in trellis_gluon.
    no_catchall_gluon = replace(
        sm120,
        trellis_gluon=nv_tuning.NvidiaTrellisGluonTuning(rules=(sm120.trellis_gluon.rules[0],)),
    )
    with pytest.raises(ValueError, match="catch-all"):
        nv_tuning.validate_tuning(no_catchall_gluon, arch="sm120")

    # Reject invalid epilogue warps and Trellis prefill scratch budgets.
    bad_ep = replace(sm120, epilogue=replace(sm120.epilogue, weighted_reduce_prefill_warps=8))
    with pytest.raises(ValueError, match="EpilogueConfig"):
        nv_tuning.validate_tuning(bad_ep, arch="sm120")

    bad_scratch = replace(sm120, trellis_scratch_bytes=1024)
    with pytest.raises(ValueError, match="trellis_scratch_bytes"):
        nv_tuning.validate_tuning(bad_scratch, arch="sm120")

    bad_scratch_bool: Any = replace(sm120, trellis_scratch_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="trellis_scratch_bytes"):
        nv_tuning.validate_tuning(bad_scratch_bool, arch="sm120")


def test_amd_arch_tuning_invariants_and_rejections() -> None:
    """Verify AMD gfx1200/gfx1201 tuning values and strict RDNA4 validation rejections."""
    gfx1200 = amd_tuning.ARCH_TUNINGS["gfx1200"]
    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]

    assert gfx1200.use_int8_accumulator_seed is False
    assert gfx1201.use_int8_accumulator_seed is True
    assert gfx1201.epilogue.weighted_reduce_prefill_warps == 2
    assert gfx1201.epilogue.activate_prefill_narrow_warps == 2
    assert gfx1200.trellis_scratch_bytes == 32 * 1024 * 1024
    assert gfx1201.trellis_scratch_bytes == 32 * 1024 * 1024

    # Reject non-bool use_int8_accumulator_seed.
    bad_seed: Any = replace(gfx1201, use_int8_accumulator_seed=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="use_int8_accumulator_seed"):
        amd_tuning.validate_tuning(bad_seed, arch="gfx1201")

    # Reject coop_grid_pad_ctas=0 and fused_down_coop_max_bpr=4 (> 3 unrolled blocks).
    bad_coop = replace(gfx1201, coop_decode=replace(gfx1201.coop_decode, coop_grid_pad_ctas=0))
    with pytest.raises(ValueError, match="AmdCoopDecodeConfig"):
        amd_tuning.validate_tuning(bad_coop, arch="gfx1201")

    bad_bpr = replace(gfx1201, coop_decode=replace(gfx1201.coop_decode, fused_down_coop_max_bpr=4))
    with pytest.raises(ValueError, match="AmdCoopDecodeConfig"):
        amd_tuning.validate_tuning(bad_bpr, arch="gfx1201")

    # Reject unbatched_max_rows > max_batched_rows.
    bad_int8 = replace(gfx1201, int8_gemv=replace(gfx1201.int8_gemv, unbatched_max_rows=8))
    with pytest.raises(ValueError, match="AmdInt8GemvConfig"):
        amd_tuning.validate_tuning(bad_int8, arch="gfx1201")

    # Reject 8-warp batched_lds on bpr=4 (must be <= 4 warps).
    bad_lds_gemv = replace(
        gfx1201,
        trellis_gemv=amd_tuning.AmdTrellisGemvTuning(
            rules=(
                amd_tuning.AmdTrellisGemvRule(
                    batched=True,
                    block_size=256,
                    bpr_values=(4,),
                    cfg=amd_tuning.AmdTrellisGemvConfig(
                        kind="batched_lds", num_warps=8, rows_per_warp=1, unroll_k=1
                    ),
                ),
                gfx1201.trellis_gemv.rules[-1],
            )
        ),
    )
    with pytest.raises(ValueError, match="batched_lds"):
        amd_tuning.validate_tuning(bad_lds_gemv, arch="gfx1201")

    # Reject Gluon WMMA config overflowing 64 KiB RDNA4 LDS.
    overflow_cfg = amd_tuning.AmdTrellisGluonConfig(
        block_m=256, block_n=128, warps_m=8, num_warps=16, block_k=128, num_stages=2
    )
    bad_gluon = replace(
        gfx1201,
        trellis_gluon=amd_tuning.AmdTrellisGluonTuning(
            rules=(amd_tuning.AmdTrellisGluonRule(cfg=overflow_cfg),)
        ),
    )
    with pytest.raises(ValueError, match="AmdTrellisGluonConfig"):
        amd_tuning.validate_tuning(bad_gluon, arch="gfx1201")

    # Reject invalid Trellis prefill scratch budget on AMD.
    bad_amd_scratch = replace(gfx1201, trellis_scratch_bytes=1024)
    with pytest.raises(ValueError, match="trellis_scratch_bytes"):
        amd_tuning.validate_tuning(bad_amd_scratch, arch="gfx1201")


def test_vendor_backends_respect_make_backend_overrides() -> None:
    """Verify make_backend(patched_arch) overrides planner decisions without mutating BACKEND."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    assert nv_backend.BACKEND.use_pdl(sm120) is True
    no_pdl_be = nv_backend.make_backend(replace(nv_tuning.ARCH_TUNINGS["sm120"], use_pdl=False))
    assert no_pdl_be.use_pdl(sm120) is False
    assert nv_backend.BACKEND.use_pdl(sm120) is True

    assert amd_backend.BACKEND.int8_accumulator_seed(gfx1200, 4096, 64) == 0
    assert amd_backend.BACKEND.int8_accumulator_seed(gfx1201, 4096, 64) != 0
    no_seed_be = amd_backend.make_backend(
        replace(amd_tuning.ARCH_TUNINGS["gfx1201"], use_int8_accumulator_seed=False)
    )
    assert no_seed_be.int8_accumulator_seed(gfx1201, 4096, 64) == 0
    assert amd_backend.BACKEND.int8_accumulator_seed(gfx1201, 4096, 64) != 0

    assert nv_backend.BACKEND.trellis_scratch_bytes(sm120) == 64 * 1024 * 1024
    small_nv_be = nv_backend.make_backend(
        replace(nv_tuning.ARCH_TUNINGS["sm120"], trellis_scratch_bytes=16 * 1024 * 1024)
    )
    assert small_nv_be.trellis_scratch_bytes(sm120) == 16 * 1024 * 1024
    assert nv_backend.BACKEND.trellis_scratch_bytes(sm120) == 64 * 1024 * 1024

    assert amd_backend.BACKEND.trellis_scratch_bytes(gfx1201) == 32 * 1024 * 1024
    large_amd_be = amd_backend.make_backend(
        replace(amd_tuning.ARCH_TUNINGS["gfx1201"], trellis_scratch_bytes=64 * 1024 * 1024)
    )
    assert large_amd_be.trellis_scratch_bytes(gfx1201) == 64 * 1024 * 1024
    assert amd_backend.BACKEND.trellis_scratch_bytes(gfx1201) == 32 * 1024 * 1024
