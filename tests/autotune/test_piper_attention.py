"""CPU and optional live RDNA4 tests for dense Piper Attention Model C autotune stages."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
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


def test_piper_attention_stage_discovery_describe_and_coverage() -> None:
    """Verify plugin discovery, --describe formatting, and 100% writable stage coverage."""
    engine.discover_plugins()
    cuda_stages = engine.select_stages(
        ["piper_attention"], target=AcceleratorTarget("cuda", "sm120")
    )
    hip_stages = engine.select_stages(
        ["piper_attention"], target=AcceleratorTarget("hip", "gfx1201")
    )

    assert [s.stage_id for s in cuda_stages] == [
        "piper_attention.attention",
        "piper_attention.lse_merge",
    ]
    assert [s.stage_id for s in hip_stages] == [
        "piper_attention.attention",
        "piper_attention.lse_merge",
    ]

    for stage in (*cuda_stages, *hip_stages):
        assert stage.is_writable
        engine.validate_stage_space(stage)

    sm120 = AcceleratorTarget("cuda", "sm120")
    sm80 = AcceleratorTarget("cuda", "sm80")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    for stage, tgt, token, cov in (
        (cuda_stages[0], sm120, "NvidiaAttentionConfig", "12/12"),
        (cuda_stages[0], sm80, "NvidiaAttentionConfig", "12/12"),
        (cuda_stages[1], sm120, "LseMergeConfig", "1/1"),
        (hip_stages[0], gfx1201, "AmdAttentionConfig", "6/6"),
        (hip_stages[1], gfx1201, "LseMergeConfig", "1/1"),
    ):
        desc = engine.describe_stage_space(stage, tgt)
        assert token in desc
        assert f"Production coverage: {cov}" in desc

    cov = [row for row in engine.stage_coverage_summary() if "attention/_piper/" in row[0]]
    assert cov == [
        ("attention/_piper/_amd", "attention", "writable"),
        ("attention/_piper/_amd", "lse_merge", "writable"),
        ("attention/_piper/_nvidia", "attention", "writable"),
        ("attention/_piper/_nvidia", "lse_merge", "writable"),
    ]


def test_piper_attention_lossless_rule_roundtrip_and_json_write(tmp_path: Path) -> None:
    """Verify both NVIDIA and AMD rule builders round-trip production and custom winners cleanly."""
    # NVIDIA production round-trip & in-place write.
    nv_dest = tmp_path / "nv_tuning.json"
    shutil.copy(nv_stages.nv_tuning.TUNING_DATA_PATH, nv_dest)
    for arch_name in ("sm80", "sm86", "sm89", "sm120", "sm121"):
        target = AcceleratorTarget("cuda", arch_name)
        arch = nv_stages.nv_tuning.ARCH_TUNINGS[arch_name]
        results = tuple(
            engine.ShapeResult(
                shape,
                nv_stages.nv_tuning.match_attention_rule(
                    arch.attention,
                    head_dim=shape[0],
                    window_mode=shape[1],
                    quantized_query=shape[2],
                ),
                1.0,
                0,
                None,
                None,
                1,
            )
            for shape in nv_stages.NVIDIA_ATTENTION_SHAPES
        )
        rules = nv_stages.build_nvidia_attention_rules(
            engine.StageReport("piper_attention.attention", results, 0.0, 0.0, 0.0)
        )
        engine.validate_stage_rules(nv_stages.ATTENTION, target, rules)
        rebuilt = nv_stages.nv_tuning.NvidiaAttentionTuning(
            rules=rules,
            supports_quantized_query=arch.attention.supports_quantized_query,
            output_ctas_per_sm=arch.attention.output_ctas_per_sm,
        )
        for res in results:
            assert (
                nv_stages.nv_tuning.match_attention_rule(
                    rebuilt,
                    head_dim=res.shape[0],
                    window_mode=res.shape[1],
                    quantized_query=res.shape[2],
                )
                == res.winner
            )

    _, changed = engine.write_stage_patch(
        nv_stages.LSE_MERGE,
        AcceleratorTarget("cuda", "sm120"),
        {"num_warps": 8},
        provenance={"source": "test"},
        dest_override=nv_dest,
    )
    assert changed
    assert json.loads(nv_dest.read_text(encoding="utf-8"))["sm120"]["lse_merge"]["num_warps"] == 8

    # AMD production round-trip & in-place write.
    amd_dest = tmp_path / "amd_tuning.json"
    shutil.copy(amd_stages.amd_tuning.TUNING_DATA_PATH, amd_dest)
    for arch_name in ("gfx1200", "gfx1201"):
        target = AcceleratorTarget("hip", arch_name)
        arch = amd_stages.amd_tuning.ARCH_TUNINGS[arch_name]
        results = tuple(
            engine.ShapeResult(
                shape,
                amd_stages.amd_tuning.match_attention_rule(
                    arch.attention,
                    head_dim=shape[0],
                    window_mode=shape[1],
                ),
                1.0,
                0,
                None,
                None,
                1,
            )
            for shape in amd_stages.AMD_ATTENTION_SHAPES
        )
        rules = amd_stages.build_amd_attention_rules(
            engine.StageReport("piper_attention.attention", results, 0.0, 0.0, 0.0)
        )
        engine.validate_stage_rules(amd_stages.ATTENTION, target, rules)
        rebuilt = amd_stages.amd_tuning.AmdAttentionTuning(rules=rules)
        for res in results:
            assert (
                amd_stages.amd_tuning.match_attention_rule(
                    rebuilt,
                    head_dim=res.shape[0],
                    window_mode=res.shape[1],
                )
                == res.winner
            )

    _, amd_changed = engine.write_stage_patch(
        amd_stages.LSE_MERGE,
        AcceleratorTarget("hip", "gfx1201"),
        {"num_warps": 2},
        provenance={"source": "test"},
        dest_override=amd_dest,
    )
    assert amd_changed
    assert (
        json.loads(amd_dest.read_text(encoding="utf-8"))["gfx1201"]["lse_merge"]["num_warps"] == 2
    )


def test_piper_attention_spill_probes_wire_exact_kernels_and_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify NVIDIA and AMD spill probes invoke the exact target kernels and SGPR flags."""
    probed: list[tuple[str, bool, int]] = []
    launched_args: list[Any] = []

    def _fake_triton_spills(
        kernel: object,
        probes: object,
        *,
        include_amd_sgpr: bool = False,
    ) -> int:
        assert isinstance(probes, list)
        for p in probes:
            p()
        probed.append((getattr(kernel, "__name__", str(kernel)), include_amd_sgpr, len(probes)))
        return 0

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

    # 1. NVIDIA attention spill probe
    monkeypatch.setattr(nv_stages, "triton_spills", _fake_triton_spills)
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
    # Replace dataclass replace on SimpleNamespace via a tiny helper for the mock.
    monkeypatch.setattr(
        nv_stages,
        "replace",
        lambda obj, **kw: SimpleNamespace(**{**obj.__dict__, **kw}),
    )

    h_nv = nv_stages.ATTENTION.prepare(torch.device("cpu"), AcceleratorTarget("cuda", "sm120"))
    assert h_nv.spills is not None
    nv_cfg = nv_stages.nv_tuning.NvidiaAttentionConfig(
        block_m=64, max_registers=232, fuse_query_quantization=False
    )
    assert h_nv.spills((128, "causal", False), nv_cfg) == 0
    assert probed[-1] == ("dense_piper_attention_nvidia_kernel", False, 2)
    assert len(launched_args) == 2
    assert {has_lse for _, has_lse in launched_args} == {False, True}

    # 2. AMD attention spill probe
    launched_args.clear()
    monkeypatch.setattr(amd_stages, "triton_spills", _fake_triton_spills)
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
    assert probed[-1] == ("dense_piper_attention_amd_kernel", True, 2)
    assert len(launched_args) == 2
    assert {has_lse for _, has_lse in launched_args} == {False, True}

    # 3. Shared LSE merge spill probes (NVIDIA + AMD)
    launched_args.clear()
    monkeypatch.setattr(piper_harness, "triton_spills", _fake_triton_spills)
    monkeypatch.setattr(
        piper_harness,
        "launch_merge_attention_lse_chunk",
        lambda *_a, **kw: launched_args.append(kw["num_warps"]),
    )
    h_nv_lse = nv_stages.LSE_MERGE.prepare(torch.device("cpu"), AcceleratorTarget("cuda", "sm120"))
    assert h_nv_lse.spills is not None
    lse_cfg = nv_stages.LseMergeConfig(num_warps=4)
    assert h_nv_lse.spills("lse_merge", lse_cfg) == 0
    assert probed[-1] == ("merge_two_attention_waves_kernel", False, 4)

    h_amd_lse = amd_stages.LSE_MERGE.prepare(
        torch.device("cpu"), AcceleratorTarget("hip", "gfx1201")
    )
    assert h_amd_lse.spills is not None
    assert h_amd_lse.spills("lse_merge", lse_cfg) == 0
    assert probed[-1] == ("merge_two_attention_waves_kernel", True, 4)


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires live RDNA4 ROCm GPU")
def test_live_rdna4_autotune_smoke_spills_and_reference_parity() -> None:
    """Verify live AMD autotune attention & lse_merge harnesses pass spills and parity on RDNA4."""
    dev = torch.device("cuda")
    target = AcceleratorTarget.from_device(dev)

    h_attn = amd_stages.ATTENTION.prepare(dev, target)
    assert h_attn.spills is not None
    assert h_attn.check is not None
    prod_cfg = amd_stages.amd_tuning.AmdAttentionConfig(peel_boundary=True, wgp_mode=True)
    alt_cfg = amd_stages.amd_tuning.AmdAttentionConfig(peel_boundary=False, wgp_mode=True)
    assert h_attn.spills((128, "causal"), prod_cfg) == 0
    assert h_attn.spills((128, "causal"), alt_cfg) == 0
    runners = h_attn.runners((128, "causal"))
    assert isinstance(runners, list)
    prod_out = runners[0](prod_cfg).clone()
    alt_out = runners[0](alt_cfg).clone()
    assert h_attn.check(prod_out, alt_out)

    h_lse = amd_stages.LSE_MERGE.prepare(dev, target)
    assert h_lse.spills is not None
    assert h_lse.check is not None
    lse_cfg = amd_stages.LseMergeConfig(num_warps=4)
    assert h_lse.spills("lse_merge", lse_cfg) == 0
    lse_runners = h_lse.runners("lse_merge")
    assert isinstance(lse_runners, list)
    lse_prod = lse_runners[0](lse_cfg).clone()
    lse_alt = lse_runners[0](amd_stages.LseMergeConfig(num_warps=2)).clone()
    assert h_lse.check(lse_prod, lse_alt)
