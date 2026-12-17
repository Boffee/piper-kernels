"""CPU tests for Sparse Piper Attention declarative tuning tables and backend planners."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_piper import contracts
from piper_kernels.attention._sparse_piper._amd import backend as amd_backend
from piper_kernels.attention._sparse_piper._amd import tuning as amd_tuning
from piper_kernels.attention._sparse_piper._nvidia import backend as nv_backend
from piper_kernels.attention._sparse_piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._sparse_piper._nvidia.tuning import (
    MinmaxScoreConfig,
    MinmaxScoreRule,
    MinmaxScoreTuning,
)


@pytest.mark.parametrize("arch", ["sm80", "sm86", "sm89"])
def test_nvidia_sm8x_production_plans_match_reference_policy(arch: str) -> None:
    target = AcceleratorTarget("cuda", arch)
    assert nv_backend.BACKEND.plan_minmax_score(target, contracts.MinmaxScoreInputs(64)) is None
    for head_dim in (64, 128, 256):
        assert nv_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(head_dim, 64, contracts.MINMAX_ROUTING)
        ) == contracts.PrepPlan(use_fused_prep=True)
        assert nv_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(head_dim, 4096, contracts.MEAN_ROUTING)
        ) == contracts.PrepPlan(use_fused_prep=False)

    d64 = nv_backend.BACKEND.plan_attention(target, contracts.AttentionInputs(64))
    assert d64 == contracts.AttentionPlan(
        block_m=64, num_warps=4, max_registers=168, paired_k128=False
    )
    d128 = nv_backend.BACKEND.plan_attention(target, contracts.AttentionInputs(128))
    assert d128 == contracts.AttentionPlan(
        block_m=64, num_warps=4, max_registers=None, paired_k128=True
    )
    d256 = nv_backend.BACKEND.plan_attention(target, contracts.AttentionInputs(256))
    assert d256 == contracts.AttentionPlan(
        block_m=64, num_warps=4, max_registers=None, paired_k128=False
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_nvidia_sm12x_production_plans_match_reference_policy(arch: str) -> None:
    target = AcceleratorTarget("cuda", arch)
    assert nv_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(128)
    ) == contracts.MinmaxScorePlan(32, 32, 32, lds_only_fences=False)
    assert nv_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(256)
    ) == contracts.MinmaxScorePlan(32, 32, 16, lds_only_fences=False)
    assert nv_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(257)
    ) == contracts.MinmaxScorePlan(64, 32, 16, lds_only_fences=False)

    for head_dim in (64, 128):
        assert nv_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(head_dim, 64, contracts.MINMAX_ROUTING)
        ) == contracts.PrepPlan(use_fused_prep=True)
    assert nv_backend.BACKEND.plan_prep(
        target, contracts.PrepInputs(256, 1023, contracts.MINMAX_ROUTING)
    ) == contracts.PrepPlan(use_fused_prep=False)
    assert nv_backend.BACKEND.plan_prep(
        target, contracts.PrepInputs(256, 1024, contracts.MINMAX_ROUTING)
    ) == contracts.PrepPlan(use_fused_prep=True)

    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(64)
    ) == contracts.AttentionPlan(block_m=64, num_warps=4, max_registers=None, paired_k128=False)
    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(128)
    ) == contracts.AttentionPlan(block_m=64, num_warps=4, max_registers=248, paired_k128=True)
    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(256)
    ) == contracts.AttentionPlan(block_m=64, num_warps=4, max_registers=None, paired_k128=False)


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_amd_rdna4_production_plans_match_reference_policy(arch: str) -> None:
    target = AcceleratorTarget("hip", arch)
    if arch == "gfx1201":
        assert amd_backend.BACKEND.plan_minmax_score(
            target, contracts.MinmaxScoreInputs(16)
        ) == contracts.MinmaxScorePlan(32, 32, 32, lds_only_fences=True)
        assert amd_backend.BACKEND.plan_minmax_score(
            target, contracts.MinmaxScoreInputs(64)
        ) == contracts.MinmaxScorePlan(32, 32, 16, lds_only_fences=True)
        assert amd_backend.BACKEND.plan_minmax_score(
            target, contracts.MinmaxScoreInputs(127)
        ) == contracts.MinmaxScorePlan(64, 32, 16, lds_only_fences=True)
    else:
        assert amd_backend.BACKEND.plan_minmax_score(
            target, contracts.MinmaxScoreInputs(127)
        ) == contracts.MinmaxScorePlan(32, 64, 16, lds_only_fences=True)
    assert amd_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(128)
    ) == contracts.MinmaxScorePlan(64, 32, 16, lds_only_fences=True)

    expected_amd_plans = {
        64: contracts.AttentionPlan(block_m=64, num_warps=4, wgp_mode=False, paired_k128=True),
        128: contracts.AttentionPlan(block_m=64, num_warps=4, wgp_mode=False, paired_k128=True),
        256: contracts.AttentionPlan(block_m=64, num_warps=4, wgp_mode=True, paired_k128=False),
    }
    for head_dim, expected_plan in expected_amd_plans.items():
        prep = amd_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(head_dim, 2048, contracts.MINMAX_ROUTING)
        )
        assert prep == contracts.PrepPlan(use_fused_prep=True)
        plan = amd_backend.BACKEND.plan_attention(target, contracts.AttentionInputs(head_dim))
        assert plan == expected_plan


def test_nvidia_validate_tuning_rejects_illegal_configs() -> None:
    sm89 = nv_tuning.ARCH_TUNINGS["sm89"]
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]

    # Both enabled and disabled minmax_score are valid across SM8x and SM12x.
    nv_tuning.validate_tuning(
        replace(
            sm89,
            minmax_score=MinmaxScoreTuning(
                rules=(MinmaxScoreRule(cfg=MinmaxScoreConfig(64, 64, 16, False)),)
            ),
        ),
        arch="sm89",
    )
    nv_tuning.validate_tuning(
        replace(sm120, minmax_score=MinmaxScoreTuning(rules=(MinmaxScoreRule(cfg=None),))),
        arch="sm120",
    )
    with pytest.raises(ValueError, match="lds_only_fences must be False"):
        nv_tuning.validate_tuning(
            replace(
                sm89,
                minmax_score=MinmaxScoreTuning(
                    rules=(MinmaxScoreRule(cfg=MinmaxScoreConfig(64, 64, 16, True)),)
                ),
            ),
            arch="sm89",
        )
    with pytest.raises(ValueError, match="paired_k128=True is unsupported for d=256"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                attention=replace(
                    sm120.attention,
                    rules=(
                        nv_tuning.NvidiaAttentionRule(
                            d=256,
                            cfg=nv_tuning.NvidiaAttentionConfig(paired_k128=True),
                        ),
                        *sm120.attention.rules,
                    ),
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="paired_k128 must be a bool"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                attention=replace(
                    sm120.attention,
                    rules=(
                        nv_tuning.NvidiaAttentionRule(
                            d=128,
                            cfg=nv_tuning.NvidiaAttentionConfig(paired_k128=1),  # type: ignore[arg-type]
                        ),
                        *sm120.attention.rules,
                    ),
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="max_registers must be None or in"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                attention=replace(
                    sm120.attention,
                    rules=(
                        nv_tuning.NvidiaAttentionRule(
                            d=128,
                            cfg=nv_tuning.NvidiaAttentionConfig(paired_k128=True, max_registers=32),
                        ),
                        *sm120.attention.rules,
                    ),
                ),
            ),
            arch="sm120",
        )


def test_amd_validate_tuning_rejects_illegal_configs() -> None:
    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]
    with pytest.raises(ValueError, match="disabled minmax_score is not allowed"):
        amd_tuning.validate_tuning(
            replace(gfx1201, minmax_score=MinmaxScoreTuning(rules=(MinmaxScoreRule(cfg=None),))),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="wgp_mode must be a bool"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                attention=amd_tuning.AmdAttentionTuning(
                    rules=(
                        amd_tuning.AmdAttentionRule(
                            d=64,
                            cfg=amd_tuning.AmdAttentionConfig(wgp_mode=1),  # type: ignore[arg-type]
                        ),
                        amd_tuning.AmdAttentionRule(
                            d=128, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=True)
                        ),
                        amd_tuning.AmdAttentionRule(
                            d=256, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=True)
                        ),
                    )
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="paired_k128 must be a bool"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                attention=amd_tuning.AmdAttentionTuning(
                    rules=(
                        amd_tuning.AmdAttentionRule(
                            d=64,
                            cfg=amd_tuning.AmdAttentionConfig(
                                wgp_mode=False,
                                paired_k128=1,  # type: ignore[arg-type]
                            ),
                        ),
                        amd_tuning.AmdAttentionRule(
                            d=128, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=False)
                        ),
                        amd_tuning.AmdAttentionRule(
                            d=256, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=True)
                        ),
                    )
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="paired_k128=True is unsupported for d=256"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                attention=amd_tuning.AmdAttentionTuning(
                    rules=(
                        amd_tuning.AmdAttentionRule(
                            d=64, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=False)
                        ),
                        amd_tuning.AmdAttentionRule(
                            d=128, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=False)
                        ),
                        amd_tuning.AmdAttentionRule(
                            d=256,
                            cfg=amd_tuning.AmdAttentionConfig(wgp_mode=True, paired_k128=True),
                        ),
                    )
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="missing attention rules"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                attention=amd_tuning.AmdAttentionTuning(
                    rules=(
                        amd_tuning.AmdAttentionRule(
                            d=64, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=True)
                        ),
                        amd_tuning.AmdAttentionRule(
                            d=128, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=True)
                        ),
                    )
                ),
            ),
            arch="gfx1201",
        )


def test_make_backend_pins_candidate_arch_tuning() -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    custom_nv = replace(
        nv_tuning.ARCH_TUNINGS["sm120"],
        attention=nv_tuning.NvidiaAttentionTuning(
            rules=(
                nv_tuning.NvidiaAttentionRule(
                    d=64, cfg=nv_tuning.NvidiaAttentionConfig(paired_k128=True, max_registers=None)
                ),
                nv_tuning.NvidiaAttentionRule(
                    d=128, cfg=nv_tuning.NvidiaAttentionConfig(paired_k128=False)
                ),
                nv_tuning.NvidiaAttentionRule(
                    d=256, cfg=nv_tuning.NvidiaAttentionConfig(paired_k128=False)
                ),
            )
        ),
        prep=nv_tuning.NvidiaPrepConfig(
            fused_prep_min_seq_d64=4096,
            fused_prep_min_seq_d128=2048,
            fused_prep_min_seq_d256=2048,
        ),
    )
    be_nv = nv_backend.make_backend(custom_nv)
    plan_nv = be_nv.plan_prep(sm120, contracts.PrepInputs(64, 2048, contracts.MINMAX_ROUTING))
    assert plan_nv.use_fused_prep is False
    assert be_nv.plan_attention(sm120, contracts.AttentionInputs(64)).paired_k128 is True
    assert be_nv.plan_attention(sm120, contracts.AttentionInputs(128)).paired_k128 is False

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    custom_amd = replace(
        amd_tuning.ARCH_TUNINGS["gfx1201"],
        attention=amd_tuning.AmdAttentionTuning(
            rules=(
                amd_tuning.AmdAttentionRule(
                    d=64, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=False, paired_k128=False)
                ),
                amd_tuning.AmdAttentionRule(
                    d=128, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=True, paired_k128=True)
                ),
                amd_tuning.AmdAttentionRule(
                    d=256, cfg=amd_tuning.AmdAttentionConfig(wgp_mode=False, paired_k128=False)
                ),
            )
        ),
    )
    be_amd = amd_backend.make_backend(custom_amd)
    assert be_amd.plan_attention(gfx1201, contracts.AttentionInputs(64)) == contracts.AttentionPlan(
        block_m=64, num_warps=4, wgp_mode=False, paired_k128=False
    )
    assert be_amd.plan_attention(
        gfx1201, contracts.AttentionInputs(128)
    ) == contracts.AttentionPlan(block_m=64, num_warps=4, wgp_mode=True, paired_k128=True)
    assert be_amd.plan_attention(
        gfx1201, contracts.AttentionInputs(256)
    ) == contracts.AttentionPlan(block_m=64, num_warps=4, wgp_mode=False, paired_k128=False)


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
def test_minmax_score_schedules_have_valid_tiles_and_monotonic_query_regimes(
    backend_mod, target, expect_lds_only_fences
) -> None:
    schedules = [
        backend_mod.BACKEND.plan_minmax_score(
            target, contracts.MinmaxScoreInputs(query_blocks=blocks)
        )
        for blocks in (1, 27, 64, 65, 127, 128, 384)
    ]
    for schedule in schedules:
        assert schedule is not None
        assert _is_power_of_two(schedule.block_m)
        assert _is_power_of_two(schedule.block_n)
        assert _is_power_of_two(schedule.block_k)
        assert 128 % schedule.block_k == 0
        assert schedule.lds_only_fences is expect_lds_only_fences
    block_ms = [schedule.block_m for schedule in schedules if schedule is not None]
    assert block_ms == sorted(block_ms)
    assert block_ms[-1] > block_ms[0]
