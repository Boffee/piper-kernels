"""CPU tests for Sparse Piper Attention declarative tuning tables and backend planners."""

from __future__ import annotations

from dataclasses import fields, replace

import pytest

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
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


def test_arch_tuning_tables_cover_all_supported_gpus_and_validate() -> None:
    assert tuple(nv_tuning.ARCH_TUNINGS) == SUPPORTED_NVIDIA_ARCHITECTURES
    assert tuple(amd_tuning.ARCH_TUNINGS) == SUPPORTED_AMD_ARCHITECTURES

    for arch, table in nv_tuning.ARCH_TUNINGS.items():
        nv_tuning.validate_tuning(table, arch=arch)
    for arch, table in amd_tuning.ARCH_TUNINGS.items():
        amd_tuning.validate_tuning(table, arch=arch)

    assert frozenset({"minmax_score", "attention"}) == contracts.SHARED_STAGES
    assert frozenset({"prep"}) == nv_tuning.VENDOR_STAGES
    assert frozenset() == amd_tuning.VENDOR_STAGES
    assert {f.name for f in fields(nv_tuning.NvidiaArchTuning)} == (
        contracts.SHARED_STAGES | nv_tuning.VENDOR_STAGES
    )
    assert {f.name for f in fields(amd_tuning.AmdArchTuning)} == (
        contracts.SHARED_STAGES | amd_tuning.VENDOR_STAGES
    )


@pytest.mark.parametrize("arch", ["sm80", "sm86", "sm89"])
def test_nvidia_sm8x_production_plans_match_reference_policy(arch: str) -> None:
    target = AcceleratorTarget("cuda", arch)
    assert nv_backend.BACKEND.plan_minmax_score(target, contracts.MinmaxScoreInputs(64)) is None
    assert nv_backend.BACKEND.plan_prep(
        target, contracts.PrepInputs(64, 64, contracts.MINMAX_ROUTING)
    ) == contracts.PrepPlan(skip_dense_routing=True, use_fused_prep=True)
    assert nv_backend.BACKEND.plan_prep(
        target, contracts.PrepInputs(128, 64, contracts.MINMAX_ROUTING)
    ) == contracts.PrepPlan(skip_dense_routing=False, use_fused_prep=True)
    assert nv_backend.BACKEND.plan_prep(
        target, contracts.PrepInputs(64, 4096, contracts.MEAN_ROUTING)
    ) == contracts.PrepPlan(skip_dense_routing=True, use_fused_prep=False)

    d64 = nv_backend.BACKEND.plan_attention(
        target,
        contracts.AttentionInputs(64, 32768, 32768, True, False, 32768),
    )
    assert d64 == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, max_registers=168, use_tma=False
    )
    d128 = nv_backend.BACKEND.plan_attention(
        target,
        contracts.AttentionInputs(128, 32768, 32768, False, False, 8192),
    )
    assert d128 == contracts.AttentionPlan(
        block_m=64, num_warps=4, num_stages=1, max_registers=None, use_tma=False
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_nvidia_sm12x_production_plans_match_reference_policy(arch: str) -> None:
    target = AcceleratorTarget("cuda", arch)
    assert nv_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(64)
    ) == contracts.MinmaxScorePlan(64, 64, 16, lds_only_fences=False)
    assert nv_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(65)
    ) == contracts.MinmaxScorePlan(128, 32, 16, lds_only_fences=False)

    assert (
        nv_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(64, 2047, contracts.MINMAX_ROUTING)
        ).use_fused_prep
        is False
    )
    assert (
        nv_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(64, 2048, contracts.MINMAX_ROUTING)
        ).use_fused_prep
        is True
    )
    assert (
        nv_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(128, 1023, contracts.MINMAX_ROUTING)
        ).use_fused_prep
        is False
    )
    assert (
        nv_backend.BACKEND.plan_prep(
            target, contracts.PrepInputs(128, 1024, contracts.MINMAX_ROUTING)
        ).use_fused_prep
        is True
    )

    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(64, 32768, 32768, True, False, 32768)
    ) == contracts.AttentionPlan(block_m=128, num_warps=4, use_tma=True)
    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(64, 32768, 32768, True, True, 32768)
    ) == contracts.AttentionPlan(block_m=64, num_warps=4, use_tma=True)
    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(64, 8192, 8192, False, False, 1024)
    ) == contracts.AttentionPlan(block_m=64, num_warps=2, use_tma=True)
    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(64, 8192, 8192, False, False, 512)
    ) == contracts.AttentionPlan(block_m=64, num_warps=4, use_tma=True)
    assert nv_backend.BACKEND.plan_attention(
        target, contracts.AttentionInputs(128, 32768, 32768, False, False, 4096)
    ) == contracts.AttentionPlan(block_m=64, num_warps=4, use_tma=True)


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_amd_rdna4_production_plans_match_reference_policy(arch: str) -> None:
    target = AcceleratorTarget("hip", arch)
    assert amd_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(127)
    ) == contracts.MinmaxScorePlan(32, 64, 16, lds_only_fences=True)
    assert amd_backend.BACKEND.plan_minmax_score(
        target, contracts.MinmaxScoreInputs(128)
    ) == contracts.MinmaxScorePlan(64, 32, 16, lds_only_fences=True)

    for head_dim in (64, 128):
        plan = amd_backend.BACKEND.plan_attention(
            target, contracts.AttentionInputs(head_dim, 2048, 2048, False, False, 512)
        )
        assert plan.block_m == 64
        assert plan.num_warps == 4
        assert plan.num_stages == 1
        assert plan.unpinned_warp_pipeline is True
        assert plan.lds_only_fences is True
        assert plan.waves_per_eu is None


def test_nvidia_validate_tuning_rejects_illegal_configs() -> None:
    sm89 = nv_tuning.ARCH_TUNINGS["sm89"]
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]

    with pytest.raises(ValueError, match="requires TMA support"):
        nv_tuning.validate_tuning(
            replace(sm89, attention=replace(sm89.attention, use_tma=True)),
            arch="sm89",
        )
    with pytest.raises(ValueError, match="fused minmax_score is not enabled"):
        nv_tuning.validate_tuning(
            replace(
                sm89,
                minmax_score=MinmaxScoreTuning(
                    rules=(MinmaxScoreRule(cfg=MinmaxScoreConfig(64, 64, 16, False)),)
                ),
            ),
            arch="sm89",
        )
    with pytest.raises(ValueError, match="disabled minmax_score is not allowed"):
        nv_tuning.validate_tuning(
            replace(sm120, minmax_score=MinmaxScoreTuning(rules=(MinmaxScoreRule(cfg=None),))),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="invalid block_m=128"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                attention=replace(
                    sm120.attention,
                    rules=(
                        nv_tuning.NvidiaAttentionRule(
                            d=64,
                            skip_dense_routing=False,
                            cfg=nv_tuning.NvidiaAttentionConfig(128, 4),
                        ),
                        *sm120.attention.rules,
                    ),
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="invalid num_warps=2"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                attention=replace(
                    sm120.attention,
                    rules=(
                        nv_tuning.NvidiaAttentionRule(
                            d=128,
                            cfg=nv_tuning.NvidiaAttentionConfig(64, 2),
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
    with pytest.raises(ValueError, match="num_warps must be 4"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                attention=amd_tuning.AmdAttentionTuning(
                    rules=(
                        amd_tuning.AmdAttentionRule(
                            d=64, cfg=amd_tuning.AmdAttentionConfig(num_warps=8, num_stages=1)
                        ),
                        amd_tuning.AmdAttentionRule(
                            d=128, cfg=amd_tuning.AmdAttentionConfig(num_warps=4, num_stages=1)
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
                            d=64, cfg=amd_tuning.AmdAttentionConfig(num_warps=4, num_stages=1)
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
        prep=nv_tuning.NvidiaPrepConfig(
            skip_dense_routing_d64=False,
            fused_prep_min_seq_d64=4096,
            fused_prep_min_seq_d128=2048,
        ),
    )
    be_nv = nv_backend.make_backend(custom_nv)
    assert be_nv.skip_dense_routing_for(sm120, 64) is False
    assert (
        be_nv.plan_prep(
            sm120, contracts.PrepInputs(64, 2048, contracts.MINMAX_ROUTING)
        ).use_fused_prep
        is False
    )

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    custom_amd = replace(
        amd_tuning.ARCH_TUNINGS["gfx1201"],
        attention=amd_tuning.AmdAttentionTuning(
            rules=(
                amd_tuning.AmdAttentionRule(
                    d=64,
                    cfg=amd_tuning.AmdAttentionConfig(
                        num_warps=4, num_stages=2, waves_per_eu="6,8"
                    ),
                ),
                amd_tuning.AmdAttentionRule(
                    d=128,
                    cfg=amd_tuning.AmdAttentionConfig(
                        num_warps=4, num_stages=2, waves_per_eu="4,8"
                    ),
                ),
            )
        ),
    )
    be_amd = amd_backend.make_backend(custom_amd)
    plan64 = be_amd.plan_attention(
        gfx1201, contracts.AttentionInputs(64, 512, 512, False, False, 256)
    )
    assert plan64.num_stages == 2
    assert plan64.waves_per_eu == "6,8"
    plan128 = be_amd.plan_attention(
        gfx1201, contracts.AttentionInputs(128, 512, 512, False, False, 256)
    )
    assert plan128.num_stages == 2
    assert plan128.waves_per_eu == "4,8"
