"""CPU tests for dense Piper Attention tuning tables, backend plans, and execution plans."""

from __future__ import annotations

import sys
from dataclasses import fields, replace

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper import dispatch as _piper_dispatch
from piper_kernels.attention._piper._amd import backend as amd_backend
from piper_kernels.attention._piper._amd import tuning as amd_tuning
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._piper.contracts import (
    WINDOW_MODES,
    PiperAttentionExecutionPlan,
    PiperAttentionInputs,
    WindowMode,
)

_NV_ARCHES = ("sm80", "sm86", "sm89", "sm120", "sm121")
_AMD_ARCHES = ("gfx1200", "gfx1201")
_NV_TARGETS = tuple(AcceleratorTarget(backend="cuda", architecture=arch) for arch in _NV_ARCHES)
_SM120 = AcceleratorTarget(backend="cuda", architecture="sm120")


@pytest.mark.parametrize("arch", _NV_ARCHES)
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("window_mode", WINDOW_MODES)
@pytest.mark.parametrize("quantized_query", [False, True])
def test_nvidia_production_schedule_parity(
    arch: str,
    head_dim: int,
    window_mode: WindowMode,
    quantized_query: bool,
) -> None:
    """Verify JSON-backed NVIDIA schedules match the direct-MMA sync and SM12x WS policy."""
    target = AcceleratorTarget("cuda", arch)
    plan = nv_backend.BACKEND.plan_attention(
        target,
        PiperAttentionInputs(
            head_dim=head_dim,
            window_mode=window_mode,
            quantized_query=quantized_query,
        ),
    )
    assert plan.accel_backend == "cuda"
    assert plan.qk_granularity == "per_token"
    assert plan.supports_quantized_query is (arch in ("sm89", "sm120", "sm121"))
    assert plan.execution_plan is not None
    ep = plan.execution_plan
    is_sm12x = arch in ("sm120", "sm121")
    if is_sm12x:
        if head_dim == 64 and window_mode == "windowed":
            expected_kernel, expected_block_m, expected_stages = "sync", 64, 3
        else:
            expected_kernel = "ws"
            expected_block_m = 128
            expected_stages = 2 if head_dim == 256 else 3
    else:
        expected_kernel = "sync"
        expected_block_m = 128 if (head_dim == 64 and window_mode != "causal") else 64
        expected_stages = 2
    assert ep.kernel == expected_kernel
    assert ep.block_m == expected_block_m
    assert plan.block_m == expected_block_m
    assert ep.num_stages == expected_stages
    assert ep.max_registers is None
    expected_ctas = 2 if (is_sm12x and window_mode == "none") else 0
    assert ep.output_ctas_per_sm == expected_ctas
    assert plan.output_ctas_per_sm == expected_ctas


@pytest.mark.parametrize("arch", _AMD_ARCHES)
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("window_mode", WINDOW_MODES)
def test_amd_production_schedule_parity(
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
    head_dim: int,
    window_mode: WindowMode,
) -> None:
    """Verify JSON-backed AMD schedules match the RDNA4 peeled-boundary & CU-mode policy."""
    monkeypatch.setattr(sys, "platform", "linux")
    target = AcceleratorTarget("hip", arch)
    plan = amd_backend.BACKEND.plan_attention(
        target,
        PiperAttentionInputs(
            head_dim=head_dim,
            window_mode=window_mode,
            quantized_query=False,
        ),
    )
    assert plan.accel_backend == "hip"
    assert plan.block_m == 64
    assert plan.qk_granularity == "per_token"
    assert plan.supports_quantized_query is True
    assert plan.execution_plan is None
    assert plan.output_ctas_per_sm == 0
    assert plan.peel_boundary is (window_mode != "windowed")
    assert plan.wgp_mode is False


def test_nvidia_validate_tuning_rejects_invalid_tables() -> None:
    """Verify NVIDIA validator catches illegal WS combos, bounds, and missing rules."""
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]

    bad_ws_bm = nv_tuning.NvidiaAttentionRule(
        head_dim=64,
        window_mode="none",
        cfg=nv_tuning.NvidiaAttentionConfig(block_m=64, kernel="ws"),
    )
    bad_ws_bm_tbl = replace(
        sm120,
        attention=replace(sm120.attention, rules=(bad_ws_bm, *sm120.attention.rules)),
    )
    with pytest.raises(ValueError, match="kernel='ws' requires block_m=128"):
        nv_tuning.validate_tuning(bad_ws_bm_tbl, arch="sm120")

    bad_ws_arch = nv_tuning.NvidiaAttentionRule(
        head_dim=128,
        cfg=nv_tuning.NvidiaAttentionConfig(block_m=128, kernel="ws"),
    )
    bad_ws_arch_tbl = replace(
        sm120,
        attention=replace(sm120.attention, rules=(bad_ws_arch, *sm120.attention.rules)),
    )
    with pytest.raises(ValueError, match="kernel='ws' requires SM12x"):
        nv_tuning.validate_tuning(bad_ws_arch_tbl, arch="sm89")

    bad_stages = nv_tuning.NvidiaAttentionRule(
        head_dim=128,
        cfg=nv_tuning.NvidiaAttentionConfig(block_m=64, num_stages=1),
    )
    bad_stages_tbl = replace(
        sm120,
        attention=replace(sm120.attention, rules=(bad_stages, *sm120.attention.rules)),
    )
    with pytest.raises(ValueError, match="num_stages"):
        nv_tuning.validate_tuning(bad_stages_tbl, arch="sm120")

    bad_reg = nv_tuning.NvidiaAttentionRule(
        head_dim=128,
        cfg=nv_tuning.NvidiaAttentionConfig(block_m=64, max_registers=32),
    )
    bad_reg_tbl = replace(
        sm120,
        attention=replace(sm120.attention, rules=(bad_reg, *sm120.attention.rules)),
    )
    with pytest.raises(ValueError, match="max_registers"):
        nv_tuning.validate_tuning(bad_reg_tbl, arch="sm120")

    only_d64 = tuple(r for r in sm120.attention.rules if r.head_dim == 64)
    only_d64_tbl = replace(sm120, attention=replace(sm120.attention, rules=only_d64))
    with pytest.raises(ValueError, match="No matching NVIDIA"):
        nv_tuning.validate_tuning(only_d64_tbl, arch="sm120")


def test_amd_validate_tuning_rejects_invalid_tables() -> None:
    """Verify AMD tuning validator catches illegal windowed peel_boundary and missing rules."""
    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]

    bad_windowed = amd_tuning.AmdAttentionRule(
        head_dim=128,
        window_mode="windowed",
        cfg=amd_tuning.AmdAttentionConfig(peel_boundary=True, wgp_mode=True),
    )
    bad_windowed_tbl = replace(
        gfx1201,
        attention=replace(gfx1201.attention, rules=(bad_windowed, *gfx1201.attention.rules)),
    )
    with pytest.raises(ValueError, match="peel_boundary=True"):
        amd_tuning.validate_tuning(bad_windowed_tbl, arch="gfx1201")

    bad_catchall = amd_tuning.AmdAttentionRule(
        head_dim=128,
        window_mode=None,
        cfg=amd_tuning.AmdAttentionConfig(peel_boundary=True, wgp_mode=True),
    )
    bad_catchall_tbl = replace(
        gfx1201,
        attention=replace(gfx1201.attention, rules=(bad_catchall, *gfx1201.attention.rules)),
    )
    with pytest.raises(ValueError, match="peel_boundary=True"):
        amd_tuning.validate_tuning(bad_catchall_tbl, arch="gfx1201")

    only_d64 = tuple(r for r in gfx1201.attention.rules if r.head_dim == 64)
    only_d64_tbl = replace(gfx1201, attention=replace(gfx1201.attention, rules=only_d64))
    with pytest.raises(ValueError, match="No matching AMD"):
        amd_tuning.validate_tuning(only_d64_tbl, arch="gfx1201")


def test_pinned_backend_overrides_are_respected() -> None:
    """Verify make_backend(arch) pins a custom tuning table without device probes."""
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]
    custom_nv = replace(
        sm120,
        attention=replace(sm120.attention, output_ctas_per_sm=4),
    )
    nv_be = nv_backend.make_backend(custom_nv)
    nv_plan = nv_be.plan_attention(
        AcceleratorTarget("cuda", "sm120"),
        PiperAttentionInputs(head_dim=64, window_mode="none"),
    )
    assert nv_plan.output_ctas_per_sm == 4

    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]
    custom_amd = replace(
        gfx1201,
        attention=amd_tuning.AmdAttentionTuning(
            rules=(
                amd_tuning.AmdAttentionRule(
                    head_dim=64,
                    cfg=amd_tuning.AmdAttentionConfig(peel_boundary=False, wgp_mode=False),
                ),
                amd_tuning.AmdAttentionRule(
                    head_dim=128,
                    cfg=amd_tuning.AmdAttentionConfig(peel_boundary=False, wgp_mode=False),
                ),
            )
        ),
    )
    amd_be = amd_backend.make_backend(custom_amd)
    amd_plan = amd_be.plan_attention(
        AcceleratorTarget("hip", "gfx1201"),
        PiperAttentionInputs(head_dim=128, window_mode="causal"),
    )
    assert amd_plan.peel_boundary is False
    assert amd_plan.wgp_mode is False


def _select_execution_plan(
    target: AcceleratorTarget,
    *,
    head_dim: int = 128,
    is_causal: bool = False,
    quantized_query: bool = False,
    window_mode: WindowMode | None = None,
) -> PiperAttentionExecutionPlan:
    return _piper_dispatch.select_execution_plan(
        target,
        head_dim=head_dim,
        is_causal=is_causal,
        quantized_query=quantized_query,
        window_mode=window_mode,
    )


@pytest.mark.parametrize("target", list(_NV_TARGETS))
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
def test_execution_plan_is_sequence_length_invariant(
    target: AcceleratorTarget,
    head_dim: int,
    is_causal: bool,
) -> None:
    plans = [
        _piper_dispatch.default_execution_plan(
            torch.empty((1, 8, sequence, head_dim), device="meta"), is_causal, target=target
        )
        for sequence in (1, 65, 1024, 8192, 131073)
    ]
    assert all(plan == plans[0] for plan in plans)


def test_execution_plan_serializes_all_launch_choices() -> None:
    plan = replace(
        _select_execution_plan(_SM120, is_causal=False),
        block_m=128,
        kernel="ws",
        num_stages=3,
        max_registers=232,
    )
    serialized = plan.as_dict()
    expected_keys = {field_info.name for field_info in fields(PiperAttentionExecutionPlan)}
    assert set(serialized) == expected_keys
    for key in expected_keys:
        assert serialized[key] == getattr(plan, key)


@pytest.mark.parametrize(
    "changes",
    [
        {"block_m": 16},
        {"kernel": "invalid"},
        {"kernel": "ws", "block_m": 64},
        {"num_stages": 1},
        {"num_stages": 5},
        {"max_registers": 32},
        {"max_registers": 256},
        {"max_registers": True},
        {"output_ctas_per_sm": -1},
        {"output_ctas_per_sm": True},
    ],
)
def test_execution_plan_rejects_invalid_launch_choices(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match=r"must be|requires"):
        replace(_select_execution_plan(_SM120), **changes)
