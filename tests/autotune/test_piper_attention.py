"""CPU and GPU tests for Unified Piper Attention and ConvRot Sparse Projection autotune stages."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from _accelerators import rdna4_available, sparse_piper_native_available

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper import contracts
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._projected.convrot.int8_piper.contracts import (
    SparseProjectionInputs,
)
from piper_kernels.attention._projected.convrot.int8_piper.reference import (
    reference_project_value,
)
from scripts.autotune import engine
from scripts.autotune.convrot_int8_piper import _harness as sparse_proj_harness
from scripts.autotune.convrot_int8_piper import amd as amd_sparse_proj_stages
from scripts.autotune.convrot_int8_piper import nvidia as nv_sparse_proj_stages
from scripts.autotune.piper_attention import _harness as pa_harness
from scripts.autotune.piper_attention import amd as amd_stages
from scripts.autotune.piper_attention import nvidia as nv_stages

from ._helpers import all_stage_candidates, assert_stage_distinguishes_all_candidates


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


def test_nvidia_prep_stage_distinguishes_all_candidates_without_timed_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu = torch.device("cpu")
    sm120 = AcceleratorTarget("cuda", "sm120")

    def _forbid_in_timed_runner(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("reference validation must not run inside timed runners")

    monkeypatch.setattr(pa_harness, "compute_reference_attention", _forbid_in_timed_runner)
    monkeypatch.setattr(pa_harness, "attention_output_parity", _forbid_in_timed_runner)

    captured_prep: list[Any] = []

    def _capture_prep(
        query: torch.Tensor,
        _key: torch.Tensor,
        _value: torch.Tensor,
        layout: Any,
        *,
        sparse_key_blocks: int,
        backend: Any,
        **_kwargs: Any,
    ) -> torch.Tensor:
        seq = int(query.shape[1])
        d = int(query.shape[-1])
        full_keep = layout.keeps_all_blocks(sparse_key_blocks)
        prep = backend.plan_prep(sm120, contracts.PrepInputs(d, seq, contracts.MINMAX_ROUTING))
        effective_fuse = (not full_keep) and prep.use_fused_prep
        captured_prep.append((d, seq, full_keep, effective_fuse))
        return torch.empty_like(query)

    monkeypatch.setattr(pa_harness, "run_sparse_piper_attention", _capture_prep)
    assert_stage_distinguishes_all_candidates(nv_stages.PREP, sm120, captured_prep, device=cpu)


def test_attention_shapes_preserve_distinct_sparse_and_dense_regimes() -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    seen_inputs: list[contracts.AttentionInputs] = []
    prod = nv_tuning.ARCH_TUNINGS["sm120"]

    for head_dim in nv_stages.ATTENTION.resolve_shapes(sm120):
        specs = nv_stages._attention_workloads(head_dim)
        assert any(spec.keep_ratio < 1.0 and spec.seq >= 65536 for spec in specs)
        assert any(spec.dense_query_suffix_blocks > 0 for spec in specs)
        assert any(spec.keep_ratio == 1.0 and spec.window_mode is None for spec in specs)
        assert any(spec.window_mode == "causal" and spec.return_lse for spec in specs)
        for spec in specs:
            attn_inputs = spec.attention_inputs()
            seen_inputs.append(attn_inputs)
            assert attn_inputs == contracts.AttentionInputs(head_dim=head_dim)
        assert nv_tuning.match_attention_rule(
            prod.attention,
            head_dim=head_dim,
        ) == nv_stages.ATTENTION.prod_cfg(prod, head_dim)  # type: ignore[misc]

    assert len(set(seen_inputs)) == len(nv_stages.ATTENTION.resolve_shapes(sm120))

    rdna4 = AcceleratorTarget("hip", "gfx1201")
    for head_dim in amd_stages.ATTENTION.resolve_shapes(rdna4):
        specs = amd_stages._amd_attention_workloads(head_dim)
        assert any(spec.keep_ratio < 1.0 for spec in specs)
        assert any(spec.keep_ratio == 1.0 and spec.window_mode is None for spec in specs)
        assert any(spec.window_mode == "causal" and spec.return_lse for spec in specs)


def test_nvidia_prep_spill_probes_only_probe_fused_kernel_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    cpu = torch.device("cpu")
    probed: list[tuple[str, list[tuple[int, int, bool, bool]]]] = []

    def _fake_run(
        query: torch.Tensor,
        _key: torch.Tensor,
        _value: torch.Tensor,
        layout: Any,
        *,
        sparse_key_blocks: int,
        backend: Any,
        **_kwargs: Any,
    ) -> torch.Tensor:
        seq = int(query.shape[1])
        d = int(query.shape[-1])
        full_keep = layout.keeps_all_blocks(sparse_key_blocks)
        prep = backend.plan_prep(sm120, contracts.PrepInputs(d, seq, contracts.MINMAX_ROUTING))
        probed[-1][1].append((d, seq, full_keep, (not full_keep) and prep.use_fused_prep))
        return torch.empty_like(query)

    def _fake_spills(kernel: object, probes: Any, *, include_amd_sgpr: bool = False) -> int:
        assert not include_amd_sgpr
        probed.append((getattr(kernel, "__name__", str(kernel)), []))
        for probe in probes:
            probe()
        return 0

    monkeypatch.setattr(pa_harness, "run_sparse_piper_attention", _fake_run)
    monkeypatch.setattr(engine, "triton_spills", _fake_spills)

    harness = nv_stages.PREP.prepare(cpu, sm120)
    assert harness.spills is not None

    for cand in all_stage_candidates(nv_stages.PREP, sm120, "prep"):
        probed.clear()
        assert harness.spills("prep", cand) == 0
        assert len(probed) == 1
        assert probed[0][0] == "None"
        runs = probed[0][1]
        # Attention spill probe must cover both sparse and full-keep D64 workloads.
        assert {full_keep for _, _, full_keep, _ in runs[:2]} == {False, True}
        # Fused-prep probes must only append sparse workloads where fused prep is active.
        assert runs[2:]
        assert all((not full_keep) and fused for _, _, full_keep, fused in runs[2:])

    # A candidate that disables fused prep across all probe lengths skips the fused-prep probes.
    probed.clear()
    disabled_cfg = nv_tuning.NvidiaPrepConfig(
        fused_prep_min_seq_d64=999999,
        fused_prep_min_seq_d128=999999,
        fused_prep_min_seq_d256=999999,
    )
    assert harness.spills("prep", disabled_cfg) == 0
    assert len(probed) == 1
    assert len(probed[0][1]) == 2
    assert all(not fused for _, _, _, fused in probed[0][1])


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


def test_convrot_int8_piper_autotune_stages_and_distinct_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every active sparse ConvRot projection candidate produces a distinct plan on CPU."""
    cpu = torch.device("cpu")

    def _meta_proj_fixture(
        _dev: torch.device,
        spec: sparse_proj_harness.ProjectionWorkloadSpec,
        *,
        seed: int = 100,
    ) -> SimpleNamespace:
        del seed
        return SimpleNamespace(spec=spec, primary_output=torch.empty((1,), device="meta"))

    monkeypatch.setattr(sparse_proj_harness, "make_projection_fixture", _meta_proj_fixture)

    targets = (
        (
            AcceleratorTarget("cuda", "sm89"),
            (nv_sparse_proj_stages.QUERY, nv_sparse_proj_stages.KEY, nv_sparse_proj_stages.VALUE),
        ),
        (
            AcceleratorTarget("cuda", "sm120"),
            (nv_sparse_proj_stages.QUERY, nv_sparse_proj_stages.KEY, nv_sparse_proj_stages.VALUE),
        ),
        (
            AcceleratorTarget("hip", "gfx1201"),
            (
                amd_sparse_proj_stages.QUERY,
                amd_sparse_proj_stages.KEY,
                amd_sparse_proj_stages.VALUE,
            ),
        ),
    )

    for target, stages in targets:
        captured: list[Any] = []

        def _capture_run(
            fix: sparse_proj_harness.ProjectionFixture,
            backend: Any,
            *,
            target: AcceleratorTarget,
            _out: list[Any] = captured,
        ) -> torch.Tensor:
            spec = fix.spec
            inputs = SparseProjectionInputs(
                operation=spec.operation,
                head_dim=spec.head_dim,
                input_features=spec.input_features,
                heads=spec.heads,
                rotary_dim=spec.rotary_dim,
                operands_aligned=True,
            )
            _out.append(backend.plan_projection(target, inputs))
            return fix.primary_output

        monkeypatch.setattr(sparse_proj_harness, "run_projection_fixture", _capture_run)

        for stage_defn in stages:
            assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)


def test_convrot_int8_piper_value_parity_dense_workloads_and_spill_caps() -> None:
    """Verify V dequantized parity handles BF16 mean ties and Q/K tune both sparse and dense."""
    assert nv_sparse_proj_stages.QUERY.max_spill_bytes == 32
    assert nv_sparse_proj_stages.KEY.max_spill_bytes == 32
    assert nv_sparse_proj_stages.VALUE.max_spill_bytes == 0
    assert amd_sparse_proj_stages.QUERY.max_spill_bytes == 0
    assert amd_sparse_proj_stages.KEY.max_spill_bytes == 0
    assert amd_sparse_proj_stages.VALUE.max_spill_bytes == 0

    for op in ("query", "key"):
        for shape in ((64, False), (128, True)):
            specs = sparse_proj_harness.workloads_for_shape(op, shape, packed_amd=False)
            assert any(s.emit_summaries for s in specs)
            assert any(not s.emit_summaries for s in specs)

    torch.manual_seed(773)
    for packed_amd in (False, True):
        qdata = torch.randint(-127, 128, (1, 128, 256), dtype=torch.int8)
        qscale = torch.rand((1, 128), dtype=torch.float32) * 0.01 + 0.001
        w = torch.randint(-127, 128, (2 * 128, 256), dtype=torch.int8)
        ws = torch.rand((2 * 128, 1), dtype=torch.float32) * 0.01 + 0.001
        expected = reference_project_value(
            qdata, qscale, w, ws, head_dim=128, packed_amd=packed_amd
        )
        assert sparse_proj_harness.projection_outputs_match_reference(
            "value", expected, expected, packed_amd=packed_amd
        )

        # Simulate a 1-ULP BF16 mean rounding tie (shifts multiplier by ~(255/127) * Δmean).
        base_val = expected[2][:, :, :1, :1]
        stepped = torch.nextafter(base_val, torch.full_like(base_val, float("inf")))
        shifted_mean = expected[2].clone()
        shifted_mean[:, :, :1, :1] = stepped
        actual_delta = (stepped.float() - base_val.float()).abs()
        assert float(actual_delta.max()) > 0.0
        shifted_mult = expected[1].clone()
        shifted_mult[:, :, :64] = shifted_mult[:, :, :64] + (255.0 / 127.0) * actual_delta.squeeze(
            -1
        )
        perturbed = (expected[0], shifted_mult, shifted_mean)
        decoded_ref = sparse_proj_harness.reconstruct_value(*expected, packed_amd=packed_amd)
        decoded_pert = sparse_proj_harness.reconstruct_value(*perturbed, packed_amd=packed_amd)
        row_scale = (expected[1] / 255.0)[..., None]
        assert bool(
            ((decoded_pert - decoded_ref).abs() <= torch.clamp(row_scale * 1.15, min=5e-4)).all()
        )
        assert sparse_proj_harness.projection_outputs_match_reference(
            "value", perturbed, expected, packed_amd=packed_amd
        )

        # Corrupted value mean must still fail parity.
        bad_mean = (expected[0], expected[1], expected[2] + 5.0)
        assert not sparse_proj_harness.projection_outputs_match_reference(
            "value", bad_mean, expected, packed_amd=packed_amd
        )
