"""CPU tests for dense Piper Attention tuning tables, backend plans, and execution plans."""

from __future__ import annotations

import sys
from dataclasses import fields, replace

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper import dispatch as _piper_dispatch
from piper_kernels.attention._piper._amd import backend as amd_backend
from piper_kernels.attention._piper._amd import tuning as amd_tuning
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._piper.contracts import (
    WINDOW_MODES,
    PiperAttentionInputs,
    PiperAttentionPlan,
    WindowMode,
    resolve_window_mode,
)

_NV_ARCHES = ("sm80", "sm86", "sm89", "sm120", "sm121")
_AMD_ARCHES = ("gfx1200", "gfx1201")
_SM120 = AcceleratorTarget(backend="cuda", architecture="sm120")


@pytest.mark.parametrize("arch", _NV_ARCHES)
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("window_mode", WINDOW_MODES)
def test_nvidia_production_schedule_parity(
    arch: str,
    head_dim: int,
    window_mode: WindowMode,
) -> None:
    """Verify JSON-backed NVIDIA schedules match the direct-MMA cp.async policy."""
    target = AcceleratorTarget("cuda", arch)
    plan = nv_backend.BACKEND.plan_attention(
        target,
        PiperAttentionInputs(head_dim=head_dim, window_mode=window_mode),
    )
    assert plan.accel_backend == "cuda"
    assert plan.supports_quantized_query is (arch in ("sm89", "sm120", "sm121"))
    is_sm12x = arch in ("sm120", "sm121")
    if is_sm12x:
        expected_block_m = 128 if (head_dim == 256 and window_mode != "windowed") else 64
        if head_dim == 64 and window_mode == "causal":
            expected_max_regs: int | None = 232
        elif head_dim == 128 and window_mode == "none":
            expected_max_regs = 240
        else:
            expected_max_regs = None
    else:
        expected_block_m = 128 if (head_dim == 64 and window_mode != "causal") else 64
        expected_max_regs = None
    assert plan.block_m == expected_block_m
    assert plan.max_registers == expected_max_regs
    expected_ctas = 2 if (is_sm12x and window_mode == "none") else 0
    assert plan.output_ctas_per_sm == expected_ctas
    assert plan.wgp_mode is False


@pytest.mark.parametrize("arch", _AMD_ARCHES)
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("window_mode", WINDOW_MODES)
def test_amd_production_schedule_parity(
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
    head_dim: int,
    window_mode: WindowMode,
) -> None:
    """Verify JSON-backed AMD schedules match the zero-spill RDNA4 WGP-mode policy."""
    monkeypatch.setattr(sys, "platform", "linux")
    target = AcceleratorTarget("hip", arch)
    plan = amd_backend.BACKEND.plan_attention(
        target,
        PiperAttentionInputs(head_dim=head_dim, window_mode=window_mode),
    )
    assert plan.accel_backend == "hip"
    assert plan.block_m == 64
    assert plan.supports_quantized_query is True
    assert plan.max_registers is None
    assert plan.output_ctas_per_sm == 0
    assert plan.wgp_mode is (head_dim == 256 or window_mode == "windowed")


def test_nvidia_validate_tuning_rejects_invalid_tables() -> None:
    """Verify NVIDIA validator catches invalid block sizes, register caps, and missing rules."""
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]

    bad_bm = nv_tuning.NvidiaAttentionRule(
        head_dim=128,
        cfg=nv_tuning.NvidiaAttentionConfig(block_m=32),
    )
    bad_bm_tbl = replace(
        sm120,
        attention=replace(sm120.attention, rules=(bad_bm, *sm120.attention.rules)),
    )
    with pytest.raises(ValueError, match="block_m"):
        nv_tuning.validate_tuning(bad_bm_tbl, arch="sm120")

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
    """Verify AMD tuning validator catches invalid wgp_mode and missing rules."""
    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]

    bad_wgp = amd_tuning.AmdAttentionRule(
        head_dim=128,
        window_mode="causal",
        cfg=amd_tuning.AmdAttentionConfig(wgp_mode=1),  # type: ignore[arg-type]
    )
    bad_wgp_tbl = replace(
        gfx1201,
        attention=replace(gfx1201.attention, rules=(bad_wgp, *gfx1201.attention.rules)),
    )
    with pytest.raises(ValueError, match="wgp_mode must be bool"):
        amd_tuning.validate_tuning(bad_wgp_tbl, arch="gfx1201")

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
                    cfg=amd_tuning.AmdAttentionConfig(wgp_mode=False),
                ),
                amd_tuning.AmdAttentionRule(
                    head_dim=128,
                    cfg=amd_tuning.AmdAttentionConfig(wgp_mode=False),
                ),
            )
        ),
    )
    amd_be = amd_backend.make_backend(custom_amd)
    amd_plan = amd_be.plan_attention(
        AcceleratorTarget("hip", "gfx1201"),
        PiperAttentionInputs(head_dim=128, window_mode="causal"),
    )
    assert amd_plan.wgp_mode is False


def _select_plan(
    target: AcceleratorTarget,
    *,
    head_dim: int = 128,
    is_causal: bool = False,
    window_mode: WindowMode | None = None,
) -> PiperAttentionPlan:
    return _piper_dispatch.plan_attention(
        target,
        PiperAttentionInputs(
            head_dim=head_dim,
            window_mode=resolve_window_mode(is_causal, window_mode),
        ),
    )


def test_execution_plan_serializes_all_launch_choices() -> None:
    plan = replace(
        _select_plan(_SM120, is_causal=False),
        block_m=128,
        max_registers=232,
    )
    serialized = plan.as_dict()
    expected_keys = {field_info.name for field_info in fields(PiperAttentionPlan)}
    assert set(serialized) == expected_keys
    for key in expected_keys:
        assert serialized[key] == getattr(plan, key)


@pytest.mark.parametrize(
    "changes",
    [
        {"block_m": 16},
        {"max_registers": 32},
        {"max_registers": 256},
        {"max_registers": True},
        {"output_ctas_per_sm": -1},
        {"output_ctas_per_sm": True},
        {"wgp_mode": 1},
    ],
)
def test_execution_plan_rejects_invalid_launch_choices(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match=r"must be|requires"):
        replace(_select_plan(_SM120), **changes)
