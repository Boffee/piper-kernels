"""Pure-CPU 1-shot planner, tuning invariants, and reference tests for dense ConvRot Piper."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_piper._amd import backend as amd_backend
from piper_kernels.attention._projected.convrot.int8_piper._amd import tuning as amd_tuning
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import backend as nv_backend
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._projected.convrot.int8_piper.contracts import (
    DenseProjectionInputs,
    ProjectionOperation,
)
from piper_kernels.attention._projected.convrot.int8_piper.reference import (
    reference_project_key,
    reference_project_query,
    reference_project_value,
    unpack_amd_value_codes,
)

_OPERATIONS: tuple[ProjectionOperation, ...] = ("query", "key", "value")


@pytest.mark.parametrize("arch", ["sm89", "sm120", "sm121"])
@pytest.mark.parametrize("operation", _OPERATIONS)
def test_nvidia_production_plans_match_target_schedules(
    arch: str, operation: ProjectionOperation
) -> None:
    target = AcceleratorTarget("cuda", arch)
    aligned_d128 = nv_backend.BACKEND.plan_projection(
        target,
        DenseProjectionInputs(
            operation=operation,
            head_dim=128,
            input_features=4096,
            heads=16,
            rotary_dim=96,
            operands_aligned=True,
        ),
    )
    expected_gluon = "gluon_async_copy" if arch == "sm89" else "gluon_tma"
    assert aligned_d128.kernel == expected_gluon
    assert aligned_d128.uses_gluon
    assert (aligned_d128.block_m, aligned_d128.block_k, aligned_d128.heads_per_program) == (
        128,
        64,
        1,
    )
    assert (aligned_d128.num_warps, aligned_d128.num_stages, aligned_d128.group_m) == (4, 3, 0)
    assert aligned_d128.round_rsqrt_to_nearest is True
    assert aligned_d128.resolve_value_mean_block_n(128) == 32
    assert aligned_d128.packed_value is False

    for head_dim, input_features, aligned in (
        (64, 2048, True),
        (128, 4128, True),
        (128, 4096, False),
    ):
        fallback = nv_backend.BACKEND.plan_projection(
            target,
            DenseProjectionInputs(
                operation=operation,
                head_dim=head_dim,
                input_features=input_features,
                heads=16,
                rotary_dim=32,
                operands_aligned=aligned,
            ),
        )
        assert fallback.kernel == "triton"
        assert not fallback.uses_gluon
        expected_triton = (64, 128, 1, 4, 3, 8) if arch == "sm89" else (64, 128, 2, 8, 3, 0)
        assert (
            fallback.block_m,
            fallback.block_k,
            fallback.heads_per_program,
            fallback.num_warps,
            fallback.num_stages,
            fallback.group_m,
        ) == expected_triton


@pytest.mark.parametrize("arch", ["gfx1201", "gfx1200"])
@pytest.mark.parametrize("operation", _OPERATIONS)
def test_amd_production_plans_match_target_schedules(
    arch: str, operation: ProjectionOperation
) -> None:
    target = AcceleratorTarget("hip", arch)
    for head_dim, expected_hpp in ((64, 2), (128, 1)):
        gluon_plan = amd_backend.BACKEND.plan_projection(
            target,
            DenseProjectionInputs(
                operation=operation,
                head_dim=head_dim,
                input_features=2048,
                heads=16,
                rotary_dim=48 if head_dim == 64 else 96,
                operands_aligned=True,
            ),
        )
        assert gluon_plan.kernel == "gluon"
        assert gluon_plan.uses_gluon
        assert (
            gluon_plan.block_m,
            gluon_plan.block_k,
            gluon_plan.heads_per_program,
            gluon_plan.num_warps,
            gluon_plan.num_stages,
            gluon_plan.group_m,
        ) == (128, 64, expected_hpp, 8, 2, 8)
        expected_waves = {
            ("query", 64): "4,8",
            ("query", 128): "6,8",
            ("key", 64): None,
            ("key", 128): None,
            ("value", 64): "6,8",
            ("value", 128): "6,8",
        }[(operation, head_dim)]
        assert gluon_plan.waves_per_eu == expected_waves
        assert gluon_plan.lds_only_fences is True
        assert gluon_plan.packed_value is True

        triton_plan = amd_backend.BACKEND.plan_projection(
            target,
            DenseProjectionInputs(
                operation=operation,
                head_dim=head_dim,
                input_features=2080,
                heads=16,
                rotary_dim=48 if head_dim == 64 else 96,
                operands_aligned=True,
            ),
        )
        assert triton_plan.kernel == "triton"
        assert not triton_plan.uses_gluon
        expected_triton = {
            ("query", 64): (64, 64, 2, 8, 2, 8),
            ("query", 128): (64, 64, 1, 8, 2, 8),
            ("key", 64): (64, 128, 2, 4, 1, 8),
            ("key", 128): (64, 128, 2, 8, 1, 0),
            ("value", 64): (64, 128, 2, 4, 2, 0),
            ("value", 128): (64, 128, 2, 8, 2, 8),
        }[(operation, head_dim)]
        assert (
            triton_plan.block_m,
            triton_plan.block_k,
            triton_plan.heads_per_program,
            triton_plan.num_warps,
            triton_plan.num_stages,
            triton_plan.group_m,
        ) == expected_triton
        assert triton_plan.waves_per_eu is None
        assert triton_plan.packed_value is True


def test_nvidia_tuning_invariants_reject_illegal_configs() -> None:
    sm89_base = nv_tuning.ARCH_TUNINGS["sm89"]
    sm120_base = nv_tuning.ARCH_TUNINGS["sm120"]
    tma_cfg = sm120_base.query.rules[0].cfg
    async_cfg = sm89_base.query.rules[0].cfg
    triton_cfg = sm89_base.query.rules[1].cfg

    # gluon_tma illegal on sm89
    with pytest.raises(ValueError, match="TMA"):
        nv_tuning.validate_tuning(
            replace(
                sm89_base,
                query=nv_tuning.NvidiaProjectionTuning(
                    rules=(
                        nv_tuning.NvidiaProjectionRule(
                            head_dim=128, gluon_eligible=True, cfg=tma_cfg
                        ),
                        nv_tuning.NvidiaProjectionRule(cfg=triton_cfg),
                    )
                ),
            ),
            arch="sm89",
        )

    # Gluon illegal when head_dim != 128 or gluon_eligible is False/None
    for bad_rule in (
        nv_tuning.NvidiaProjectionRule(head_dim=64, gluon_eligible=True, cfg=async_cfg),
        nv_tuning.NvidiaProjectionRule(head_dim=128, gluon_eligible=False, cfg=async_cfg),
        nv_tuning.NvidiaProjectionRule(head_dim=128, gluon_eligible=None, cfg=async_cfg),
        nv_tuning.NvidiaProjectionRule(head_dim=None, gluon_eligible=True, cfg=async_cfg),
    ):
        with pytest.raises(ValueError, match="Gluon"):
            nv_tuning.validate_tuning(
                replace(
                    sm89_base,
                    query=nv_tuning.NvidiaProjectionTuning(
                        rules=(bad_rule, nv_tuning.NvidiaProjectionRule(cfg=triton_cfg))
                    ),
                ),
                arch="sm89",
            )

    # Wrong Gluon tile geometry
    with pytest.raises(ValueError, match="Gluon"):
        nv_tuning.validate_tuning(
            replace(
                sm120_base,
                key=nv_tuning.NvidiaProjectionTuning(
                    rules=(
                        nv_tuning.NvidiaProjectionRule(
                            head_dim=128,
                            gluon_eligible=True,
                            cfg=replace(tma_cfg, num_warps=8),
                        ),
                        nv_tuning.NvidiaProjectionRule(cfg=triton_cfg),
                    )
                ),
            ),
            arch="sm120",
        )

    # Missing completeness (no fallback for (128, False))
    with pytest.raises(ValueError, match="No matching"):
        nv_tuning.validate_tuning(
            replace(
                sm120_base,
                value=nv_tuning.NvidiaProjectionTuning(
                    rules=(
                        nv_tuning.NvidiaProjectionRule(
                            head_dim=128, gluon_eligible=True, cfg=tma_cfg
                        ),
                        nv_tuning.NvidiaProjectionRule(head_dim=64, cfg=triton_cfg),
                    )
                ),
            ),
            arch="sm120",
        )


def test_amd_tuning_invariants_reject_illegal_configs() -> None:
    base = amd_tuning.ARCH_TUNINGS["gfx1201"]
    d64_gluon = base.query.rules[0].cfg
    d128_gluon = base.query.rules[1].cfg
    triton_cfg = base.query.rules[2].cfg

    # Gluon illegal when gluon_eligible is False/None or wrong hpp
    for bad_rule in (
        amd_tuning.AmdProjectionRule(head_dim=64, gluon_eligible=False, cfg=d64_gluon),
        amd_tuning.AmdProjectionRule(head_dim=64, gluon_eligible=None, cfg=d64_gluon),
        amd_tuning.AmdProjectionRule(head_dim=64, gluon_eligible=True, cfg=d128_gluon),
        amd_tuning.AmdProjectionRule(head_dim=128, gluon_eligible=True, cfg=d64_gluon),
    ):
        with pytest.raises(ValueError, match="Gluon"):
            amd_tuning.validate_tuning(
                replace(
                    base,
                    query=amd_tuning.AmdProjectionTuning(rules=(bad_rule, *base.query.rules)),
                ),
                arch="gfx1201",
            )

    # Triton forbids waves_per_eu
    with pytest.raises(ValueError, match="waves_per_eu"):
        amd_tuning.validate_tuning(
            replace(
                base,
                value=amd_tuning.AmdProjectionTuning(
                    rules=(
                        base.value.rules[0],
                        base.value.rules[1],
                        amd_tuning.AmdProjectionRule(cfg=replace(triton_cfg, waves_per_eu="6,8")),
                    )
                ),
            ),
            arch="gfx1201",
        )


@pytest.mark.parametrize("arch", ["sm89", "sm120"])
@pytest.mark.parametrize("operation", _OPERATIONS)
def test_nvidia_planner_produces_distinct_plans_per_candidate(
    arch: str, operation: ProjectionOperation
) -> None:
    target = AcceleratorTarget("cuda", arch)
    base = nv_tuning.ARCH_TUNINGS[arch]
    mean_ns = (32, 64) if operation == "value" else (32,)
    gluon_kernels = ("gluon_async_copy",) if arch == "sm89" else ("gluon_async_copy", "gluon_tma")

    # Aligned D128 regime: Gluon candidates + Triton candidates all yield distinct plans.
    d128_candidates = [
        nv_tuning.NvidiaProjectionConfig(k, 128, 64, 1, 4, 3, 0, True, mn)
        for k in gluon_kernels
        for mn in mean_ns
    ] + [
        nv_tuning.NvidiaProjectionConfig("triton", 64, bk, hpp, nw, st, gm, True, mn)
        for bk in (64, 128)
        for hpp in (1, 2)
        for nw in (4, 8)
        for st in (2, 3, 4)
        for gm in (0, 8)
        for mn in mean_ns
    ]
    d128_inputs = DenseProjectionInputs(
        operation=operation,
        head_dim=128,
        input_features=4096,
        heads=16,
        rotary_dim=96,
        operands_aligned=True,
    )
    plans = set()
    for cfg in d128_candidates:
        stage = getattr(base, operation)
        custom = replace(
            base,
            **{
                operation: replace(
                    stage,
                    rules=(
                        nv_tuning.NvidiaProjectionRule(head_dim=128, gluon_eligible=True, cfg=cfg),
                        *stage.rules,
                    ),
                )
            },
        )
        nv_tuning.validate_tuning(custom, arch=arch)
        plan = nv_backend.make_backend(custom).plan_projection(target, d128_inputs)
        plans.add(plan)
    assert len(plans) == len(d128_candidates)


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_amd_planner_produces_distinct_plans_per_candidate(
    operation: ProjectionOperation, head_dim: int
) -> None:
    target = AcceleratorTarget("hip", "gfx1201")
    base = amd_tuning.ARCH_TUNINGS["gfx1201"]
    candidates = [
        amd_tuning.AmdProjectionConfig("gluon", 128, 64, 128 // head_dim, 8, 2, 8, True, wpe)
        for wpe in (None, "4,8", "6,8", "8,8")
    ] + [
        amd_tuning.AmdProjectionConfig("triton", 64, bk, hpp, nw, st, gm, True, None)
        for bk in (64, 128)
        for hpp in (1, 2)
        for nw in (4, 8)
        for st in (1, 2, 3)
        for gm in (0, 8)
    ]
    inputs = DenseProjectionInputs(
        operation=operation,
        head_dim=head_dim,
        input_features=2048,
        heads=16,
        rotary_dim=48 if head_dim == 64 else 96,
        operands_aligned=True,
    )
    plans = set()
    for cfg in candidates:
        stage = getattr(base, operation)
        custom = replace(
            base,
            **{
                operation: replace(
                    stage,
                    rules=(
                        amd_tuning.AmdProjectionRule(
                            head_dim=head_dim, gluon_eligible=True, cfg=cfg
                        ),
                        *stage.rules,
                    ),
                )
            },
        )
        amd_tuning.validate_tuning(custom, arch="gfx1201")
        plan = amd_backend.make_backend(custom).plan_projection(target, inputs)
        plans.add(plan)
    assert len(plans) == len(candidates)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_cpu_reference_projections_preserve_shapes_and_amd_wmma_roundtrip(head_dim: int) -> None:
    torch.manual_seed(42 + head_dim)
    batch, seq, heads, features = 1, 70, 2, 128
    x = torch.randint(-127, 128, (batch, seq, features), dtype=torch.int8)
    xs = torch.rand((batch, seq), dtype=torch.float32) * 0.01 + 0.001
    w = torch.randint(-127, 128, (heads * head_dim, features), dtype=torch.int8)
    ws = torch.rand((heads * head_dim, 1), dtype=torch.float32) * 0.01 + 0.001
    norm = torch.rand(head_dim, dtype=torch.bfloat16) + 0.5
    angles = torch.rand((seq, head_dim // 2), dtype=torch.float32)
    bias = torch.randn(heads * head_dim, dtype=torch.bfloat16)

    q_codes, q_scales = reference_project_query(
        x,
        xs,
        w,
        ws,
        norm,
        angles.cos(),
        angles.sin(),
        1e-6,
        head_dim**-0.5,
        head_dim=head_dim,
        bias=bias,
    )
    assert q_codes.shape == (batch, heads, 128, head_dim)
    assert q_scales.shape == (batch, heads, 128)

    k_codes, k_scales, k_centers = reference_project_key(
        x,
        xs,
        w,
        ws,
        norm,
        angles.cos(),
        angles.sin(),
        1e-6,
        head_dim=head_dim,
        bias=bias,
    )
    assert k_codes.shape == (batch, heads, 128, head_dim)
    assert k_scales.shape == (batch, heads, 128)
    assert k_centers.shape == (batch, heads, 1, head_dim)

    v_nv, m_nv, mean_nv = reference_project_value(
        x, xs, w, ws, head_dim=head_dim, bias=bias, packed_amd=False
    )
    v_amd, m_amd, mean_amd = reference_project_value(
        x, xs, w, ws, head_dim=head_dim, bias=bias, packed_amd=True
    )
    assert v_nv.shape == (batch, heads, 2, head_dim, 64)
    assert v_amd.shape == (batch, heads, 2, head_dim, 64)
    torch.testing.assert_close(m_nv, m_amd, rtol=0, atol=0)
    torch.testing.assert_close(mean_nv, mean_amd, rtol=0, atol=0)
    unpacked = unpack_amd_value_codes(v_amd, heads, head_dim)
    expected_unpacked = v_nv.permute(0, 1, 2, 4, 3).reshape(batch, heads, -1, head_dim)
    torch.testing.assert_close(unpacked, expected_unpacked, rtol=0, atol=0)
