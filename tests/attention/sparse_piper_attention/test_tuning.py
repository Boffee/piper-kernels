"""CPU tests for V2 Sparse Piper Attention closed-vocabulary tuning tables and planners."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    TileConfig,
    TraitTable,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.attention._piper import contracts
from piper_kernels.attention._piper._amd import backend as amd_backend
from piper_kernels.attention._piper._amd import tuning as amd_tuning
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning


@pytest.mark.parametrize("arch", ["sm80", "sm86", "sm89"])
def test_nvidia_sm8x_production_plans_match_reference_policy(arch: str) -> None:
    target = AcceleratorTarget("cuda", arch)
    score = nv_backend.BACKEND.plan_minmax_score(target, contracts.MinmaxScoreInputs(64))
    assert score is not None
    assert score.lds_only_fences is False
    for head_dim in (64, 128, 256):
        prep_mm = nv_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(head_dim, contracts.MINMAX_ROUTING)
        )
        assert prep_mm.use_fused_prep is True
        assert prep_mm.num_warps in nv_tuning.PREP_NUM_WARPS_VALUES
        assert (
            nv_backend.BACKEND.plan_prep(
                target, contracts.PrepInputs(head_dim, contracts.MEAN_ROUTING)
            ).use_fused_prep
            is False
        )

    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(64)
    ) == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, max_registers=168, paired_k128=False
    )
    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(128)
    ) == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, max_registers=None, paired_k128=True
    )
    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(256)
    ) == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, max_registers=None, paired_k128=False
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_nvidia_sm12x_production_plans_match_reference_policy(arch: str) -> None:
    target = AcceleratorTarget("cuda", arch)
    small = nv_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(query_blocks=16, key_blocks=64, batch_heads=4)
    )
    large = nv_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(query_blocks=512, key_blocks=512, batch_heads=8)
    )
    assert small is not None
    assert large is not None
    assert small.lds_only_fences is False
    assert large.lds_only_fences is False
    assert small.block_m * small.block_n <= large.block_m * large.block_n

    for head_dim in (64, 128, 256):
        prep = nv_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(head_dim, contracts.MINMAX_ROUTING)
        )
        assert prep.use_fused_prep is True
        assert prep.num_warps in nv_tuning.PREP_NUM_WARPS_VALUES

    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(64)
    ) == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, max_registers=None, paired_k128=True
    )
    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(128)
    ) == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, max_registers=248, paired_k128=True
    )
    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(256)
    ) == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, max_registers=None, paired_k128=False
    )


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_amd_rdna4_production_plans_match_reference_policy(arch: str) -> None:
    target = AcceleratorTarget("hip", arch)
    small = amd_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(query_blocks=16, key_blocks=64, batch_heads=4)
    )
    large = amd_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(query_blocks=256, key_blocks=256, batch_heads=8)
    )
    assert small is not None
    assert large is not None
    assert small.lds_only_fences is True
    assert large.lds_only_fences is True
    assert small.block_m * small.block_n <= large.block_m * large.block_n

    expected_amd_plans = {
        64: contracts.AttentionPlan(
            block_m=64, num_warps=4, num_stages=1, wgp_mode=False, paired_k128=True
        ),
        128: contracts.AttentionPlan(
            block_m=64, num_warps=4, num_stages=1, wgp_mode=False, paired_k128=True
        ),
        256: contracts.AttentionPlan(
            block_m=64, num_warps=4, num_stages=1, wgp_mode=True, paired_k128=False
        ),
    }
    for head_dim, expected_plan in expected_amd_plans.items():
        prep = amd_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(head_dim, contracts.MINMAX_ROUTING)
        )
        assert prep == contracts.PrepPlan(use_fused_prep=True)
        plan = amd_backend.BACKEND.plan_attention(target, contracts.AttentionInputs(head_dim))
        assert plan == expected_plan


def test_nvidia_validate_tuning_rejects_illegal_configs() -> None:
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]

    with pytest.raises(ValueError, match="non-empty"):
        nv_tuning.validate_tuning(
            replace(sm120, minmax_score=WaveSchedule(tiles=())),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="unsupported for head_dim=256"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                attention=TraitTable(
                    traits=("head_dim",),
                    entries={
                        **sm120.attention.entries,
                        (256,): WarpTileConfig(64, 128, 64, 4, 1),
                    },
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="maxnreg"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                attention=TraitTable(
                    traits=("head_dim",),
                    entries={
                        **sm120.attention.entries,
                        (128,): WarpTileConfig(64, 128, 64, 4, 1, maxnreg=32),
                    },
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="num_warps"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                prep=TraitTable(
                    traits=("head_dim",),
                    entries={**sm120.prep.entries, (64,): BlockConfig(block_size=64, num_warps=16)},
                ),
            ),
            arch="sm120",
        )


def test_amd_validate_tuning_rejects_illegal_configs() -> None:
    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]
    with pytest.raises(ValueError, match="non-empty"):
        amd_tuning.validate_tuning(
            replace(gfx1201, minmax_score=WaveSchedule(tiles=())),
            arch="gfx1201",
        )
    # Boundary: 64x64/8w uses 32 paired FP32 accum VGPRs/lane (legal);
    # 64x64/4w and 128x64/8w use 64 (illegal).
    amd_tuning.validate_tuning(
        replace(
            gfx1201,
            minmax_score=WaveSchedule(tiles=(WaveTile(TileConfig(64, 64, 16, 8, 1)),)),
        ),
        arch="gfx1201",
    )
    for bad_tile in (TileConfig(64, 64, 16, 4, 1), TileConfig(128, 64, 16, 8, 1)):
        with pytest.raises(ValueError, match="needs 64 FP32 accumulator VGPRs/lane \\(max 32\\)"):
            amd_tuning.validate_tuning(
                replace(
                    gfx1201,
                    minmax_score=WaveSchedule(tiles=(WaveTile(bad_tile),)),
                ),
                arch="gfx1201",
            )
    with pytest.raises(ValueError, match="variant"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                attention=TraitTable(
                    traits=("head_dim",),
                    entries={
                        **gfx1201.attention.entries,
                        (64,): WarpTileConfig(64, 64, 64, 4, 1, variant="invalid"),
                    },
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="unsupported"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                attention=TraitTable(
                    traits=("head_dim",),
                    entries={
                        **gfx1201.attention.entries,
                        (256,): WarpTileConfig(64, 128, 64, 4, 1, variant="wgp"),
                    },
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="keys mismatch"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                attention=TraitTable(
                    traits=("head_dim",),
                    entries={(64,): WarpTileConfig(64, 64, 64, 4, 1, variant="wgp")},
                ),
            ),
            arch="gfx1201",
        )


def test_make_backend_pins_candidate_arch_tuning() -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    custom_nv = replace(
        nv_tuning.ARCH_TUNINGS["sm120"],
        minmax_score=WaveSchedule(tiles=(WaveTile(TileConfig(64, 32, 16, 4, 1)),)),
        attention=TraitTable(
            traits=("head_dim",),
            entries={
                (64,): WarpTileConfig(64, 128, 64, 4, 1),
                (128,): WarpTileConfig(64, 64, 64, 4, 1),
                (256,): WarpTileConfig(64, 64, 64, 4, 1),
            },
        ),
        prep=TraitTable(
            traits=("head_dim",),
            entries={
                (64,): BlockConfig(64, 8),
                (128,): BlockConfig(64, 8),
                (256,): BlockConfig(64, 2),
            },
        ),
    )
    be_nv = nv_backend.make_backend(custom_nv)
    assert be_nv.plan_prep(sm120, contracts.PrepInputs(64, contracts.MINMAX_ROUTING)) == (
        contracts.PrepPlan(use_fused_prep=True, num_warps=8)
    )
    assert be_nv.plan_attention(sm120, contracts.AttentionInputs(64)).paired_k128 is True
    assert be_nv.plan_attention(sm120, contracts.AttentionInputs(128)).paired_k128 is False

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    custom_amd = replace(
        amd_tuning.ARCH_TUNINGS["gfx1201"],
        attention=TraitTable(
            traits=("head_dim",),
            entries={
                (64,): WarpTileConfig(64, 64, 64, 4, 1, variant="cu"),
                (128,): WarpTileConfig(64, 128, 64, 4, 1, variant="wgp"),
                (256,): WarpTileConfig(64, 64, 64, 4, 1, variant="cu"),
            },
        ),
    )
    be_amd = amd_backend.make_backend(custom_amd)
    assert be_amd.plan_attention(gfx1201, contracts.AttentionInputs(64)) == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, wgp_mode=False, paired_k128=False
    )
    assert be_amd.plan_attention(
        gfx1201, contracts.AttentionInputs(128)
    ) == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, wgp_mode=True, paired_k128=True
    )
    assert be_amd.plan_attention(
        gfx1201, contracts.AttentionInputs(256)
    ) == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, wgp_mode=False, paired_k128=False
    )


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_attention_schedule_invariants(head_dim: int) -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    schedule = nv_backend.BACKEND.plan_attention(sm120, contracts.AttentionInputs(head_dim))
    assert schedule.block_m == 64
    assert schedule.num_warps == 4
    if head_dim == 256:
        assert schedule.paired_k128 is False


@pytest.mark.parametrize(
    ("backend_mod", "target", "expect_lds_only_fences"),
    [
        (nv_backend, AcceleratorTarget("cuda", "sm120"), False),
        (amd_backend, AcceleratorTarget("hip", "gfx1201"), True),
    ],
    ids=["sm120", "rdna4"],
)
def test_minmax_score_schedules_have_valid_tiles_and_scale_with_grid(
    backend_mod, target, expect_lds_only_fences
) -> None:
    schedules = [
        backend_mod.BACKEND.plan_minmax_score(
            target, contracts.MinmaxScoreInputs(query_blocks=blocks, key_blocks=256, batch_heads=8)
        )
        for blocks in (1, 16, 64, 128, 384, 1024)
    ]
    for schedule in schedules:
        assert schedule is not None
        assert _is_power_of_two(schedule.block_m)
        assert _is_power_of_two(schedule.block_n)
        assert _is_power_of_two(schedule.block_k)
        assert 128 % schedule.block_k == 0
        assert schedule.lds_only_fences is expect_lds_only_fences
    areas = [s.block_m * s.block_n for s in schedules if s is not None]
    assert areas[-1] >= areas[0]
