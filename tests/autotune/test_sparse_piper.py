"""CPU and GPU tests for Sparse Piper Model C autotuning stages."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from _accelerators import rdna4_available, sparse_piper_native_available

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels.attention._sparse_piper import contracts
from piper_kernels.attention._sparse_piper._nvidia import tuning as nv_tuning
from scripts.autotune import engine
from scripts.autotune.sparse_piper import _harness as sp_harness
from scripts.autotune.sparse_piper import amd as amd_stages
from scripts.autotune.sparse_piper import nvidia as nv_stages


def _all_stage_candidates(
    defn: engine.StageDefinition[Any, Any],
    target: AcceleratorTarget,
    shape: Any,
) -> list[Any]:
    validator = engine.make_candidate_validator(defn, target)
    coarse, _ = engine.expand_coarse_space(defn.space, target, shape, validator=validator)
    refined = engine.expand_refine_space(defn.space, target, shape, coarse, validator=validator)
    return list(dict.fromkeys([*coarse, *refined]))


def test_sparse_piper_stage_selection_coverage_and_describe() -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    assert [s.stage_id for s in engine.select_stages(["sparse_piper"], target=sm120)] == [
        "sparse_piper.minmax_score",
        "sparse_piper.attention",
        "sparse_piper.prep",
    ]
    assert [s.stage_id for s in engine.select_stages(["sparse_piper"], target=gfx1201)] == [
        "sparse_piper.minmax_score",
        "sparse_piper.attention",
    ]

    cov = [row for row in engine.stage_coverage_summary() if "/_sparse_piper/" in row[0]]
    assert cov == [
        ("attention/_sparse_piper/_amd", "minmax_score", "writable"),
        ("attention/_sparse_piper/_amd", "attention", "writable"),
        ("attention/_sparse_piper/_nvidia", "minmax_score", "writable"),
        ("attention/_sparse_piper/_nvidia", "attention", "writable"),
        ("attention/_sparse_piper/_nvidia", "prep", "writable"),
    ]

    for stage_defn, tgt, cov_token in (
        (nv_stages.MINMAX_SCORE, sm120, "4/4"),
        (nv_stages.MINMAX_SCORE, sm89, "4/4"),
        (nv_stages.ATTENTION, sm120, "7/7"),
        (nv_stages.ATTENTION, sm89, "2/2"),
        (nv_stages.PREP, sm120, "1/1"),
        (nv_stages.PREP, sm89, "1/1"),
        (amd_stages.MINMAX_SCORE, gfx1201, "5/5"),
        (amd_stages.ATTENTION, gfx1201, "2/2"),
    ):
        desc = engine.describe_stage_space(stage_defn, tgt)
        assert f"Production coverage: {cov_token}" in desc


def test_sparse_piper_stages_write_roundtrip_to_temp_json(tmp_path: Path) -> None:
    for stage_defn, backend_name, archs in (
        (nv_stages.MINMAX_SCORE, "cuda", SUPPORTED_NVIDIA_ARCHITECTURES),
        (nv_stages.ATTENTION, "cuda", SUPPORTED_NVIDIA_ARCHITECTURES),
        (nv_stages.PREP, "cuda", SUPPORTED_NVIDIA_ARCHITECTURES),
        (amd_stages.MINMAX_SCORE, "hip", SUPPORTED_AMD_ARCHITECTURES),
        (amd_stages.ATTENTION, "hip", SUPPORTED_AMD_ARCHITECTURES),
    ):
        assert stage_defn.tuning is not None
        assert stage_defn.prod_cfg is not None
        src_json: Path = stage_defn.tuning.TUNING_DATA_PATH
        for arch_name in archs:
            target = AcceleratorTarget(backend_name, arch_name)
            base_table = stage_defn.tuning.ARCH_TUNINGS[arch_name]
            shapes = stage_defn.resolve_shapes(target)
            results = tuple(
                engine.ShapeResult(
                    s,
                    stage_defn.prod_cfg(base_table, s),
                    1.0,
                    0,
                    stage_defn.prod_cfg(base_table, s),
                    1.0,
                    1,
                )
                for s in shapes
            )
            patch = engine.build_stage_patch(
                stage_defn, engine.StageReport(stage_defn.stage_id, results, 0.0, 0.0, 0.0)
            )
            dest = tmp_path / f"{backend_name}_{arch_name}_{stage_defn.stage_name}.json"
            dest.write_text(src_json.read_text(encoding="utf-8"), encoding="utf-8")
            written_path, _changed = engine.write_stage_patch(
                stage_defn,
                target,
                patch,
                provenance={"source": "test"},
                dest_override=dest,
            )
            assert written_path == dest


def test_sparse_piper_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu = torch.device("cpu")

    def _forbid_in_timed_runner(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("reference validation must not run inside timed runners")

    monkeypatch.setattr(sp_harness, "compute_reference_attention", _forbid_in_timed_runner)
    monkeypatch.setattr(sp_harness, "attention_output_parity", _forbid_in_timed_runner)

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

        monkeypatch.setattr(sp_harness, "routing_scores", _capture_score)
        shape = stage_defn.resolve_shapes(target)[0]
        cands = _all_stage_candidates(stage_defn, target, shape)
        runner = stage_defn.prepare(cpu, target).runners(shape)
        assert callable(runner)
        sigs: dict[Any, Any] = {}
        for cand in cands:
            captured.clear()
            runner(cand)
            sigs[cand] = tuple(captured)
        assert len(set(sigs.values())) == len(cands), (target.architecture, stage_defn.stage_id)

    def _fake_prepared_fixture(
        dev: torch.device,
        tgt: AcceleratorTarget,
        spec: sp_harness.AttentionWorkloadSpec,
        *,
        base_backend: Any,
        seed: int = 200,
    ) -> SimpleNamespace:
        del seed
        return SimpleNamespace(
            spec=spec,
            attention_inputs=spec.attention_inputs(tgt, base_backend),
            output_bshd=torch.empty((1, 1, 1, spec.head_dim), dtype=torch.bfloat16, device=dev),
            raw_fixture=None,
        )

    monkeypatch.setattr(sp_harness, "make_prepared_attention_fixture", _fake_prepared_fixture)

    for target, stage_defn in (
        (AcceleratorTarget("cuda", "sm89"), nv_stages.ATTENTION),
        (AcceleratorTarget("cuda", "sm120"), nv_stages.ATTENTION),
        (AcceleratorTarget("hip", "gfx1201"), amd_stages.ATTENTION),
    ):
        captured_attn: list[Any] = []

        def _capture_prepared(
            fix: sp_harness.PreparedAttentionFixture,
            backend: Any,
            tgt: AcceleratorTarget,
            _bound_cache: Any,
            _out: list[Any] = captured_attn,
        ) -> torch.Tensor:
            _out.append(backend.plan_attention(tgt, fix.attention_inputs))
            return fix.output_bshd

        monkeypatch.setattr(sp_harness, "launch_prepared_attention_fixture", _capture_prepared)
        for shape in stage_defn.resolve_shapes(target):
            cands = _all_stage_candidates(stage_defn, target, shape)
            runners = stage_defn.prepare(cpu, target).runners(shape)
            assert not callable(runners)
            sigs = {}
            for cand in cands:
                captured_attn.clear()
                for runner in runners:
                    runner(cand)
                sigs[cand] = tuple(captured_attn)
            assert len(set(sigs.values())) == len(cands), (
                target.architecture,
                stage_defn.stage_id,
                shape,
            )


def test_nvidia_prep_stage_distinguishes_all_candidates_without_timed_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu = torch.device("cpu")
    sm120 = AcceleratorTarget("cuda", "sm120")

    def _forbid_in_timed_runner(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("reference validation must not run inside timed runners")

    monkeypatch.setattr(sp_harness, "compute_reference_attention", _forbid_in_timed_runner)
    monkeypatch.setattr(sp_harness, "attention_output_parity", _forbid_in_timed_runner)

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
        effective_skip = full_keep and prep.skip_dense_routing
        captured_prep.append((d, seq, full_keep, effective_skip, effective_fuse))
        return torch.empty_like(query)

    monkeypatch.setattr(sp_harness, "run_sparse_piper_attention", _capture_prep)
    prep_shape = nv_stages.PREP.resolve_shapes(sm120)[0]
    prep_cands = _all_stage_candidates(nv_stages.PREP, sm120, prep_shape)
    prep_runners = nv_stages.PREP.prepare(cpu, sm120).runners(prep_shape)
    assert not callable(prep_runners)
    prep_sigs: dict[Any, Any] = {}
    for cand in prep_cands:
        captured_prep.clear()
        for runner in prep_runners:
            runner(cand)
        prep_sigs[cand] = tuple(captured_prep)
    assert len(set(prep_sigs.values())) == len(prep_cands)


def test_nvidia_attention_shapes_preserve_distinct_regimes_and_coarse_residual() -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    seen_inputs: list[contracts.AttentionInputs] = []
    prod = nv_tuning.ARCH_TUNINGS["sm120"]

    for shape in nv_stages.ATTENTION.resolve_shapes(sm120):
        spec = nv_stages._attention_workloads(shape)[0]
        attn_inputs = spec.attention_inputs(sm120, nv_stages.nv_backend.BACKEND)
        seen_inputs.append(attn_inputs)
        head_dim, skip_dense, has_coarse, seq, selected_rows = shape
        assert attn_inputs.head_dim == head_dim
        assert attn_inputs.query_rows == seq
        assert attn_inputs.key_rows == seq
        assert attn_inputs.skip_dense_routing is skip_dense
        assert attn_inputs.has_coarse_residual is has_coarse
        assert spec.has_coarse_residual is has_coarse
        if not skip_dense:
            assert attn_inputs.selected_key_rows == selected_rows
        assert nv_tuning.match_attention_rule(
            prod.attention,
            head_dim=attn_inputs.head_dim,
            query_rows=attn_inputs.query_rows,
            key_rows=attn_inputs.key_rows,
            skip_dense_routing=attn_inputs.skip_dense_routing,
            has_coarse_residual=attn_inputs.has_coarse_residual,
            selected_key_rows=attn_inputs.selected_key_rows,
        ) == nv_stages.ATTENTION.prod_cfg(prod, shape)  # type: ignore[misc]

    assert len(set(seen_inputs)) == len(seen_inputs)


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

    monkeypatch.setattr(sp_harness, "run_sparse_piper_attention", _fake_run)
    monkeypatch.setattr(nv_stages, "triton_spills", _fake_spills)

    harness = nv_stages.PREP.prepare(cpu, sm120)
    assert harness.spills is not None

    for cand in _all_stage_candidates(nv_stages.PREP, sm120, "prep"):
        probed.clear()
        assert harness.spills("prep", cand) == 0
        kernel_names = [name for name, _ in probed]
        assert kernel_names == [
            "sparse_piper_attention_nvidia_kernel",
            "sparse_piper_quantize_query_with_summary_kernel",
        ]
        # Attention spill probe must cover both sparse and full-keep D64 workloads.
        assert {full_keep for _, _, full_keep, _ in probed[0][1]} == {False, True}
        # Fused-prep spill probe must ONLY launch on sparse workloads where fused prep is active.
        assert probed[1][1]
        assert all((not full_keep) and fused for _, _, full_keep, fused in probed[1][1])

    # A candidate that disables fused prep across all probe lengths skips the fused-prep probe.
    probed.clear()
    disabled_cfg = nv_tuning.NvidiaPrepConfig(
        skip_dense_routing_d64=False,
        fused_prep_min_seq_d64=999999,
        fused_prep_min_seq_d128=999999,
    )
    assert harness.spills("prep", disabled_cfg) == 0
    assert [name for name, _ in probed] == ["sparse_piper_attention_nvidia_kernel"]


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(),
    reason="requires supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU",
)
def test_sparse_piper_autotune_live_gpu_harness_and_spill_probes() -> None:
    dev = torch.device("cuda", 0)
    target = AcceleratorTarget.from_device(dev)
    stages = engine.select_stages(["sparse_piper"], target=target)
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
        if rdna4_available() and stage_defn.stage_id == "sparse_piper.attention":
            assert spill_bytes == 0
