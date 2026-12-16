"""CPU and optional live RDNA4 tests for dense Piper Attention Model C autotune stages."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from _accelerators import rdna4_available

from piper_kernels._triton.targets import AcceleratorTarget
from scripts.autotune import engine
from scripts.autotune.piper_attention import _harness as piper_harness
from scripts.autotune.piper_attention import amd as amd_stages
from scripts.autotune.piper_attention import nvidia as nv_stages

from ._helpers import make_fake_triton_spills


def test_piper_attention_spill_probes_wire_targets_and_lse_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify NVIDIA and AMD spill probes exercise both lse modes and set SGPR flags."""
    probed: list[tuple[str, bool, int]] = []
    launched_args: list[Any] = []
    _fake_triton_spills = make_fake_triton_spills(log=probed)

    def _fake_attn_fixture(
        _dev: torch.device,
        wl: piper_harness.AttentionWorkload,
        **_kwargs: object,
    ) -> SimpleNamespace:
        q = torch.empty((1, 2, 64, wl.head_dim), dtype=torch.bfloat16)
        return SimpleNamespace(
            workload=wl,
            query_bhsd=q,
            key_bhsd=q,
            value_bhsd=q,
            scale=wl.head_dim**-0.5,
            reference_bhsd=None,
        )

    monkeypatch.setattr(engine, "triton_spills", _fake_triton_spills)

    # 1. NVIDIA attention spill probe
    monkeypatch.setattr(nv_stages, "make_attention_fixture", _fake_attn_fixture)
    monkeypatch.setattr(
        nv_stages.nv_launch,
        "prepare_context",
        lambda *_a, **kw: SimpleNamespace(execution_plan=kw["execution_plan"]),
    )
    monkeypatch.setattr(nv_stages.nv_launch, "prepare_query", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(
        nv_stages.nv_launch,
        "launch_attention_into",
        lambda ctx, _pq, out, **kw: (
            launched_args.append((ctx.execution_plan, kw.get("lse") is not None)) or out
        ),
    )
    monkeypatch.setattr(
        nv_stages,
        "replace",
        lambda obj, **kw: SimpleNamespace(**{**obj.__dict__, **kw}),
    )

    h_nv = nv_stages.ATTENTION.prepare(torch.device("cpu"), AcceleratorTarget("cuda", "sm120"))
    assert h_nv.spills is not None
    nv_sync_cfg = nv_stages.nv_tuning.NvidiaAttentionConfig(
        block_m=64, kernel="sync", num_stages=2, max_registers=232
    )
    assert h_nv.spills((128, "causal", False), nv_sync_cfg) == 0
    assert probed[-1] == ("None", False, 2)
    assert len(launched_args) == 2
    assert {has_lse for _, has_lse in launched_args} == {False, True}

    launched_args.clear()
    nv_ws_cfg = nv_stages.nv_tuning.NvidiaAttentionConfig(
        block_m=128, kernel="ws", num_stages=2, max_registers=None
    )
    assert h_nv.spills((256, "causal", False), nv_ws_cfg) == 0
    assert probed[-1] == ("None", False, 2)
    assert len(launched_args) == 2
    assert {has_lse for _, has_lse in launched_args} == {False, True}

    # 2. AMD attention spill probe
    launched_args.clear()
    monkeypatch.setattr(amd_stages, "make_attention_fixture", _fake_attn_fixture)
    monkeypatch.setattr(
        amd_stages.amd_launch, "prepare_context", lambda *_a, **_kw: SimpleNamespace()
    )
    monkeypatch.setattr(
        amd_stages.amd_launch, "prepare_query", lambda *_a, **_kw: SimpleNamespace()
    )
    monkeypatch.setattr(
        amd_stages.amd_launch,
        "launch_attention_into",
        lambda _ctx, _pq, out, **kw: (
            launched_args.append((kw["launch"], kw.get("lse") is not None)) or out
        ),
    )

    h_amd = amd_stages.ATTENTION.prepare(torch.device("cpu"), AcceleratorTarget("hip", "gfx1201"))
    assert h_amd.spills is not None
    amd_cfg = amd_stages.amd_tuning.AmdAttentionConfig(peel_boundary=True, wgp_mode=True)
    assert h_amd.spills((128, "causal"), amd_cfg) == 0
    assert probed[-1] == ("None", True, 2)
    assert len(launched_args) == 2
    assert {has_lse for _, has_lse in launched_args} == {False, True}


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires live RDNA4 ROCm GPU")
def test_live_rdna4_autotune_smoke_spills_and_reference_parity() -> None:
    """Verify live AMD autotune attention harness passes spills and parity on RDNA4."""
    dev = torch.device("cuda")
    target = AcceleratorTarget.from_device(dev)

    h_attn = amd_stages.ATTENTION.prepare(dev, target)
    assert h_attn.spills is not None
    assert h_attn.check is not None
    prod_cfg = amd_stages.amd_tuning.AmdAttentionConfig(peel_boundary=True, wgp_mode=False)
    alt_cfg = amd_stages.amd_tuning.AmdAttentionConfig(peel_boundary=False, wgp_mode=False)
    assert h_attn.spills((128, "causal"), prod_cfg) == 0
    assert h_attn.spills((256, "causal"), alt_cfg) == 0
    runners = h_attn.runners((256, "causal"))
    assert isinstance(runners, list)
    prod_out = runners[0](prod_cfg).clone()
    alt_out = runners[0](alt_cfg).clone()
    assert h_attn.check(prod_out, alt_out)


def test_piper_attention_autotune_space_describes_sm89_sm120_and_rdna4() -> None:
    """Verify Model C space expansion covers SM120 WS, SM89 sync-only, and RDNA4."""
    sm120_desc = engine.describe_stage_space(
        nv_stages.ATTENTION, AcceleratorTarget("cuda", "sm120")
    )
    sm89_desc = engine.describe_stage_space(nv_stages.ATTENTION, AcceleratorTarget("cuda", "sm89"))
    rdna4_desc = engine.describe_stage_space(
        amd_stages.ATTENTION, AcceleratorTarget("hip", "gfx1201")
    )
    assert "NvidiaAttentionConfig[ws] (active on 18/18 shapes)" in sm120_desc
    assert "Production coverage: 18/18 shapes inside declared space" in sm120_desc
    assert "NvidiaAttentionConfig[ws] (active on 0/18 shapes)" in sm89_desc
    assert "Production coverage: 18/18 shapes inside declared space" in sm89_desc
    assert "Production coverage: 9/9 shapes inside declared space" in rdna4_desc
