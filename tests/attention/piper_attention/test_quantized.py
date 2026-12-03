"""Target gate and Q/K quantization granularity contracts for quantized dense Piper."""

import sys

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention.piper_attention import _backend
from piper_kernels.attention.piper_attention import _quantized_dispatch as dispatch
from piper_kernels.attention.piper_attention._nvidia import policy as nvidia_policy


@pytest.mark.parametrize("architecture", ["sm80", "sm89", "sm90", "sm100", "sm120", "sm121"])
def test_native_quantized_query_target_gate(architecture):
    assert dispatch.supports_quantized_query(AcceleratorTarget("cuda", architecture)) is (
        architecture in ("sm89", "sm120", "sm121")
    )


@pytest.mark.parametrize(
    ("target", "granularity"),
    [
        (AcceleratorTarget("cuda", "sm89"), "per_thread"),
        (AcceleratorTarget("cuda", "sm120"), "per_warp"),
        (AcceleratorTarget("cuda", "sm121"), "per_warp"),
        (AcceleratorTarget("hip", "gfx1201"), "per_warp"),
    ],
)
def test_select_qk_quantization_follows_the_target_plans(target, granularity):
    assert dispatch.select_qk_quantization(target) == granularity
    if target.is_nvidia_cuda:
        plan = nvidia_policy.select_execution_plan(
            target, head_dim=64, is_causal=False, query_length=65
        )
        assert plan.grouped_qk is (granularity == "per_warp")


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201", "gfx1100", "gfx942"])
@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_native_amd_target_gate(monkeypatch, architecture, platform):
    monkeypatch.setattr(sys, "platform", platform)
    target = AcceleratorTarget("hip", architecture)
    expected = platform in ("linux", "win32") and architecture in ("gfx1200", "gfx1201")
    assert dispatch.supports_quantized_query(target) is expected
    assert dispatch.supports_quantized_query(target) is _backend.supports_amd_target(target)
