"""CPU and GPU tests for Unified Piper Attention autotune stages."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from _accelerators import rdna4_available, sparse_piper_native_available

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper import contracts
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning
from scripts.autotune import engine
from scripts.autotune.piper_attention import _harness as pa_harness
from scripts.autotune.piper_attention import amd as amd_stages
from scripts.autotune.piper_attention import nvidia as nv_stages

from ._helpers import assert_stage_distinguishes_all_candidates


def test_piper_attention_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu = torch.device("cpu")

    def _forbid_in_timed_runner(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("reference validation must not run inside timed runners")

    monkeypatch.setattr(pa_harness, "compute_reference_attention", _forbid_in_timed_runner)
    monkeypatch.setattr(pa_harness, "attention_output_parity", _forbid_in_timed_runner)

    for target, stage_defn in (
        (AcceleratorTarget("cuda", "sm120"), nv_stages.MINMAX_SCORE),
        (AcceleratorTarget("cuda", "sm89"), nv_stages.MINMAX_SCORE),
        (AcceleratorTarget("hip", "gfx1201"), amd_stages.MINMAX_SCORE),
    ):
        captured: list[Any] = []

        def _capture_score(
            query_summary: torch.Tensor,
            _k0: torch.Tensor,
            _k1: torch.Tensor,
            _mode: int,
            *,
            score_scale: float | None = None,
            backend: Any,
            _t: AcceleratorTarget = target,
            _out: list[Any] = captured,
        ) -> torch.Tensor:
            del score_scale
            plan = backend.plan_minmax_score(
                _t, contracts.MinmaxScoreInputs(query_blocks=int(query_summary.shape[2]))
            )
            _out.append(plan)
            return torch.empty((1, 1, 1, 1), dtype=torch.float32)

        monkeypatch.setattr(pa_harness, "routing_scores", _capture_score)
        assert_stage_distinguishes_all_candidates(
            stage_defn, target, captured, shapes=(stage_defn.resolve_shapes(target)[0],), device=cpu
        )

    def _fake_prepared_fixture(
        dev: torch.device,
        spec: pa_harness.AttentionWorkloadSpec,
        *,
        base_backend: Any,
        seed: int = 200,
    ) -> SimpleNamespace:
        del base_backend, seed
        return SimpleNamespace(
            spec=spec,
            attention_inputs=spec.attention_inputs(),
            output_bshd=torch.empty((1, 1, 1, spec.head_dim), dtype=torch.bfloat16, device=dev),
            raw_fixture=None,
        )

    monkeypatch.setattr(pa_harness, "make_prepared_attention_fixture", _fake_prepared_fixture)

    for target, stage_defn in (
        (AcceleratorTarget("cuda", "sm89"), nv_stages.ATTENTION),
        (AcceleratorTarget("cuda", "sm120"), nv_stages.ATTENTION),
        (AcceleratorTarget("hip", "gfx1201"), amd_stages.ATTENTION),
    ):
        captured_attn: list[Any] = []

        def _capture_prepared(
            fix: pa_harness.PreparedAttentionFixture,
            backend: Any,
            tgt: AcceleratorTarget,
            _out: list[Any] = captured_attn,
        ) -> torch.Tensor:
            _out.append(backend.plan_attention(tgt, fix.attention_inputs))
            return fix.output_bshd

        monkeypatch.setattr(pa_harness, "launch_prepared_attention_fixture", _capture_prepared)
        assert_stage_distinguishes_all_candidates(stage_defn, target, captured_attn, device=cpu)


def test_nvidia_prep_stage_distinguishes_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu = torch.device("cpu")
    sm120 = AcceleratorTarget("cuda", "sm120")

    def _fake_prep_fixture(
        dev: torch.device,
        *,
        heads: int,
        kv_heads: int,
        seq: int,
        head_dim: int,
        seed: int,
        **_kwargs: object,
    ) -> SimpleNamespace:
        del heads, kv_heads, seq, seed
        return SimpleNamespace(
            query_bhsd=torch.empty((1, 1, 64, head_dim), dtype=torch.bfloat16, device=dev),
            head_dim=head_dim,
        )

    captured_prep: list[Any] = []

    def _capture_prep(fix: Any, backend: Any) -> torch.Tensor:
        captured_prep.append(backend.plan_prep(sm120, contracts.PrepInputs(fix.head_dim)))
        return fix.query_bhsd

    monkeypatch.setattr(pa_harness, "make_prep_workload_fixture", _fake_prep_fixture)
    monkeypatch.setattr(pa_harness, "run_prep_workload_fixture", _capture_prep)
    assert_stage_distinguishes_all_candidates(nv_stages.PREP, sm120, captured_prep, device=cpu)


def test_attention_shapes_preserve_distinct_sparse_and_dense_regimes() -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    seen_inputs: list[contracts.AttentionInputs] = []
    prod = nv_tuning.ARCH_TUNINGS["sm120"]

    for trait_key in nv_stages.ATTENTION.resolve_shapes(sm120):
        head_dim = int(trait_key[0])
        specs = nv_stages._attention_workloads(head_dim)
        assert any(spec.keep_ratio < 1.0 and spec.seq >= 65536 for spec in specs)
        assert any(spec.dense_query_suffix_blocks > 0 for spec in specs)
        assert any(spec.keep_ratio == 1.0 and spec.window_mode is None for spec in specs)
        assert any(spec.window_mode == "causal" and spec.return_lse for spec in specs)
        for spec in specs:
            attn_inputs = spec.attention_inputs()
            seen_inputs.append(attn_inputs)
            assert attn_inputs == contracts.AttentionInputs(head_dim=head_dim)
        assert prod.attention.select(head_dim=head_dim) == nv_stages.ATTENTION.prod_cfg(  # type: ignore[misc]
            prod, trait_key
        )

    assert len(set(seen_inputs)) == len(nv_stages.ATTENTION.resolve_shapes(sm120))

    rdna4 = AcceleratorTarget("hip", "gfx1201")
    for trait_key in amd_stages.ATTENTION.resolve_shapes(rdna4):
        head_dim = int(trait_key[0])
        specs = amd_stages._amd_attention_workloads(head_dim)
        assert any(spec.keep_ratio < 1.0 for spec in specs)
        assert any(spec.keep_ratio == 1.0 and spec.window_mode is None for spec in specs)
        assert any(spec.window_mode == "causal" and spec.return_lse for spec in specs)


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(),
    reason="requires supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU",
)
def test_piper_attention_autotune_live_gpu_harness_and_spill_probes() -> None:
    dev = torch.device("cuda", 0)
    target = AcceleratorTarget.from_device(dev)
    stages = engine.select_stages(["piper_attention"], target=target)
    assert stages
    for stage_defn in stages:
        assert stage_defn.tuning is not None
        assert stage_defn.prod_cfg is not None
        base_table = stage_defn.tuning.resolve_arch_tuning(target)
        assert base_table is not None
        shape = stage_defn.resolve_shapes(target)[0]
        prod = stage_defn.prod_cfg(base_table, shape)
        harness = stage_defn.prepare(dev, target)
        raw_runners = harness.runners(shape)
        runners = (raw_runners,) if callable(raw_runners) else tuple(raw_runners)
        assert runners
        outs = [runner(prod).clone() for runner in runners]
        assert harness.check is not None
        for runner, out in zip(runners, outs, strict=True):
            assert harness.check(out, runner(prod))
        assert harness.spills is not None
        spill_bytes = harness.spills(shape, prod)
        assert isinstance(spill_bytes, int)
        assert spill_bytes >= 0
        if rdna4_available() and stage_defn.stage_id == "piper_attention.attention":
            assert spill_bytes == 0
