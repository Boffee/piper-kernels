"""Host-only sparse Piper execution-policy and schedule checks."""

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_piper._amd import backend as amd_backend
from piper_kernels.attention._sparse_piper._amd import tuning as amd_tuning
from piper_kernels.attention._sparse_piper._nvidia import backend as nv_backend
from piper_kernels.attention._sparse_piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._sparse_piper.contracts import (
    AttentionInputs,
    MinmaxScoreInputs,
)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("skip_dense_routing", [False, True])
@pytest.mark.parametrize("coarse", [False, True])
def test_attention_schedule_invariants_and_monotonic_regimes(
    head_dim: int, skip_dense_routing: bool, coarse: bool
) -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    lengths = (64, 4096, 8192, 32768, 100000)
    schedules = [
        nv_backend.BACKEND.plan_attention(
            sm120,
            AttentionInputs(
                head_dim=head_dim,
                query_rows=length,
                key_rows=length,
                skip_dense_routing=skip_dense_routing,
                has_coarse_residual=coarse,
                selected_key_rows=2048,
            ),
        )
        for length in lengths
    ]
    for schedule in schedules:
        assert schedule.block_m in (64, 128)
        assert schedule.num_warps in (2, 4)
        # D128 and coarse-residual schedules keep the 64-row query granularity.
        if head_dim == 128 or coarse:
            assert schedule.block_m == 64
    block_ms = [schedule.block_m for schedule in schedules]
    assert block_ms == sorted(block_ms)
    if head_dim == 64 and skip_dense_routing and not coarse:
        assert block_ms[-1] > block_ms[0]


def test_short_query_chunk_and_tiny_key_budget_retain_full_warp_occupancy() -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    short_chunk = nv_backend.BACKEND.plan_attention(
        sm120,
        AttentionInputs(
            head_dim=64,
            query_rows=64,
            key_rows=100000,
            skip_dense_routing=True,
            has_coarse_residual=False,
            selected_key_rows=2048,
        ),
    )
    assert short_chunk.block_m == 64

    tiny_budget = nv_backend.BACKEND.plan_attention(
        sm120,
        AttentionInputs(
            head_dim=64,
            query_rows=8192,
            key_rows=8192,
            skip_dense_routing=False,
            has_coarse_residual=False,
            selected_key_rows=128,
        ),
    )
    large_budget = nv_backend.BACKEND.plan_attention(
        sm120,
        AttentionInputs(
            head_dim=64,
            query_rows=8192,
            key_rows=8192,
            skip_dense_routing=False,
            has_coarse_residual=False,
            selected_key_rows=2048,
        ),
    )
    assert tiny_budget.num_warps >= large_budget.num_warps
    assert tiny_budget.num_warps == 4


@pytest.mark.parametrize(
    ("target", "tma", "async_copy"),
    [
        (AcceleratorTarget("cuda", "sm120"), True, False),
        (AcceleratorTarget("cuda", "sm121"), True, False),
        *[(AcceleratorTarget("cuda", f"sm{arch}"), False, True) for arch in (80, 86, 89)],
        (AcceleratorTarget("cuda", "sm90"), False, False),
        (AcceleratorTarget("cuda", "sm100"), False, False),
        (AcceleratorTarget("hip", "gfx1201"), False, False),
        (AcceleratorTarget("cpu"), False, False),
    ],
)
def test_each_target_selects_at_most_one_load_path(target, tma, async_copy):
    arch = nv_tuning.resolve_arch_tuning(target)
    assert (arch is not None and arch.attention.use_tma) is tma
    assert (arch is not None and not arch.attention.use_tma) is async_copy
    assert (arch is not None) is (tma or async_copy)


def test_sm8x_caps_only_d64_registers():
    sm89 = AcceleratorTarget("cuda", "sm89")
    d64_plan = nv_backend.BACKEND.plan_attention(
        sm89,
        AttentionInputs(
            head_dim=64,
            query_rows=128,
            key_rows=128,
            skip_dense_routing=False,
            has_coarse_residual=False,
            selected_key_rows=128,
        ),
    )
    d128_plan = nv_backend.BACKEND.plan_attention(
        sm89,
        AttentionInputs(
            head_dim=128,
            query_rows=128,
            key_rows=128,
            skip_dense_routing=False,
            has_coarse_residual=False,
            selected_key_rows=128,
        ),
    )
    assert d64_plan.max_registers is not None
    assert 0 < d64_plan.max_registers <= 255
    assert d128_plan.max_registers is None


@pytest.mark.parametrize(
    ("target", "supported"),
    [
        (AcceleratorTarget("cuda", "sm120"), True),
        (AcceleratorTarget("cuda", "sm121"), True),
        *[(AcceleratorTarget("cuda", f"sm{arch}"), False) for arch in (80, 86, 89)],
        (AcceleratorTarget("cuda", "sm90"), False),
        (AcceleratorTarget("cuda", "sm100"), False),
        (AcceleratorTarget("hip", "gfx1201"), False),
        (AcceleratorTarget("cpu"), False),
    ],
)
def test_minmax_score_kernel_is_limited_to_sm12x(target, supported):
    arch = nv_tuning.resolve_arch_tuning(target)
    enabled = (
        arch is not None
        and nv_tuning.match_minmax_score_config(arch.minmax_score, query_blocks=64) is not None
    )
    assert enabled is supported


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
):
    schedules = [
        backend_mod.BACKEND.plan_minmax_score(target, MinmaxScoreInputs(query_blocks=blocks))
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


def test_amd_target_resolution_covers_rdna4_only() -> None:
    assert amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1200")) is not None
    assert amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1201")) is not None
    assert amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1100")) is None
    assert amd_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm120")) is None
