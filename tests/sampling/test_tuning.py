"""Pure-CPU V2 tuning schema, chunk-planning, and backend tests for ``ops._sampling``."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels._tuning import BlockConfig
from piper_kernels.ops._sampling._amd import backend as amd_backend
from piper_kernels.ops._sampling._amd import tuning as amd_tuning
from piper_kernels.ops._sampling._nvidia import backend as nv_backend
from piper_kernels.ops._sampling._nvidia import tuning as nv_tuning
from piper_kernels.ops._sampling.contracts import (
    COMPACT_CAP,
    MAX_VOCAB_CHUNKS,
    SamplingInputs,
    compute_num_chunks,
)


def test_compute_num_chunks_cu_scaling_defaults_and_clamping() -> None:
    """Verify analytical 4*CU occupancy scaling, default MP fallback, and min/max bounds."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    # Default fallback uses target.default_multiprocessor_count * cus_per_multiprocessor:
    # sm120: 170 * 1 * 4 = 680 -> ceil(680/16) = 43; gfx1201: 32 * 2 * 4 = 256 -> ceil(256/16) = 16.
    assert compute_num_chunks(sm120, num_rows=16, vocab_size=128_256) == 43
    assert compute_num_chunks(gfx1201, num_rows=16, vocab_size=128_256) == 16
    # Same live MP count scales 2x on RDNA4 WGP (2 CUs/WGP) vs NVIDIA SM (1 CU/SM).
    assert compute_num_chunks(sm120, num_rows=32, vocab_size=128_256, num_multiprocessors=32) == 4
    assert compute_num_chunks(gfx1201, num_rows=32, vocab_size=128_256, num_multiprocessors=32) == 8
    # Small vocab clamps by MIN_CHUNK_ELEMS=2048; tiny batch clamps at MAX_VOCAB_CHUNKS=64.
    assert compute_num_chunks(sm120, num_rows=1, vocab_size=4096) == 2
    assert compute_num_chunks(sm120, num_rows=1, vocab_size=151_936) == MAX_VOCAB_CHUNKS
    # Increasing stats_warps scales waves/CU inversely to maintain target warp occupancy.
    assert (
        compute_num_chunks(
            gfx1201, num_rows=32, vocab_size=128_256, num_multiprocessors=32, stats_warps=8
        )
        == 4
    )


def test_production_plans_and_overrides_across_all_seven_canonical_gpus() -> None:
    """Verify NVIDIA and AMD planners reflect tuning.json and explicit overrides."""
    inp = SamplingInputs(num_rows=16, vocab_size=128_256)
    for arch in SUPPORTED_NVIDIA_ARCHITECTURES:
        target = AcceleratorTarget("cuda", arch)
        cfg = nv_tuning.ARCH_TUNINGS[arch]
        plan = nv_backend.BACKEND.plan(target, inp)
        assert (
            plan.num_chunks,
            plan.stats_block_v,
            plan.stats_warps,
            plan.compact_block_v,
            plan.compact_warps,
            plan.reduce_warps,
            plan.fallback_block_v,
            plan.fallback_warps,
        ) == (
            compute_num_chunks(
                target,
                num_rows=inp.num_rows,
                vocab_size=inp.vocab_size,
                stats_warps=cfg.stats.num_warps,
            ),
            cfg.stats.block_size,
            cfg.stats.num_warps,
            cfg.compact.block_size,
            cfg.compact.num_warps,
            cfg.reduce.num_warps,
            cfg.fallback.block_size,
            cfg.fallback.num_warps,
        )

    for arch in SUPPORTED_AMD_ARCHITECTURES:
        target = AcceleratorTarget("hip", arch)
        cfg = amd_tuning.ARCH_TUNINGS[arch]
        plan = amd_backend.BACKEND.plan(target, inp)
        assert (
            plan.stats_block_v,
            plan.stats_warps,
            plan.compact_block_v,
            plan.compact_warps,
            plan.reduce_warps,
            plan.fallback_block_v,
            plan.fallback_warps,
        ) == (
            cfg.stats.block_size,
            cfg.stats.num_warps,
            cfg.compact.block_size,
            cfg.compact.num_warps,
            cfg.reduce.num_warps,
            cfg.fallback.block_size,
            cfg.fallback.num_warps,
        )

    sm120 = AcceleratorTarget("cuda", "sm120")
    nv_base = nv_tuning.ARCH_TUNINGS["sm120"]
    nv_override = nv_backend.make_backend(
        replace(
            nv_base,
            stats=BlockConfig(block_size=4096, num_warps=8),
            compact=BlockConfig(block_size=1024, num_warps=4),
            reduce=BlockConfig(block_size=COMPACT_CAP, num_warps=8),
            fallback=BlockConfig(block_size=1024, num_warps=4),
        )
    )
    override_plan = nv_override.plan(sm120, inp)
    prod_plan = nv_backend.BACKEND.plan(sm120, inp)
    assert override_plan != prod_plan
    # Doubling stats_warps from 4 to 8 halves target waves/CU (4 -> 2), scaling num_chunks down.
    assert override_plan.num_chunks == compute_num_chunks(
        sm120, num_rows=inp.num_rows, vocab_size=inp.vocab_size, stats_warps=8
    )
    assert override_plan.num_chunks < prod_plan.num_chunks

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]
    amd_override = amd_backend.make_backend(
        replace(amd_base, fallback=BlockConfig(block_size=4096, num_warps=4))
    )
    assert amd_override.plan(gfx1201, inp) != amd_backend.BACKEND.plan(gfx1201, inp)


def test_validate_tuning_rejects_invalid_configs_and_unsupported_targets() -> None:
    """validate_tuning and backends reject illegal BlockConfigs, bool-as-int, and unknown GPUs."""
    nv_base = nv_tuning.ARCH_TUNINGS["sm80"]
    amd_base = amd_tuning.ARCH_TUNINGS["gfx1201"]

    with pytest.raises(ValueError, match="Unsupported architecture"):
        nv_tuning.validate_tuning(nv_base, arch="sm75")
    with pytest.raises(ValueError, match="block_size"):
        nv_tuning.validate_tuning(
            replace(nv_base, reduce=BlockConfig(block_size=64, num_warps=4)), arch="sm80"
        )
    with pytest.raises(ValueError, match="num_warps"):
        nv_tuning.validate_tuning(
            replace(nv_base, stats=BlockConfig(block_size=2048, num_warps=True)),  # type: ignore[arg-type]
            arch="sm80",
        )
    with pytest.raises(ValueError, match="block_size"):
        nv_tuning.validate_tuning(
            replace(nv_base, compact=BlockConfig(block_size=512, num_warps=4)), arch="sm80"
        )
    with pytest.raises(ValueError, match="Unsupported architecture"):
        amd_tuning.validate_tuning(amd_base, arch="gfx1100")
    with pytest.raises(ValueError, match="num_warps"):
        amd_tuning.validate_tuning(
            replace(amd_base, fallback=BlockConfig(block_size=1024, num_warps=2)), arch="gfx1201"
        )

    inp = SamplingInputs(num_rows=4, vocab_size=32_768)
    with pytest.raises(ValueError, match="no NVIDIA tuning"):
        nv_backend.BACKEND.plan(AcceleratorTarget("cuda", "sm75"), inp)
    with pytest.raises(ValueError, match="no AMD RDNA4 tuning"):
        amd_backend.BACKEND.plan(AcceleratorTarget("hip", "gfx1100"), inp)
