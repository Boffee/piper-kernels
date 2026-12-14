"""CPU and GPU tests for Sparse Piper Model C autotuning stages."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from _accelerators import rdna4_available, sparse_piper_native_available

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_sparse_piper.contracts import (
    SparseProjectionInputs,
)
from piper_kernels.attention._sparse_piper import contracts
from piper_kernels.attention._sparse_piper._nvidia import tuning as nv_tuning
from scripts.autotune import engine
from scripts.autotune.convrot_int8_sparse_piper import _harness as sparse_proj_harness
from scripts.autotune.convrot_int8_sparse_piper import amd as amd_sparse_proj_stages
from scripts.autotune.convrot_int8_sparse_piper import nvidia as nv_sparse_proj_stages
from scripts.autotune.sparse_piper import _harness as sp_harness
from scripts.autotune.sparse_piper import amd as amd_stages
from scripts.autotune.sparse_piper import nvidia as nv_stages

from ._helpers import all_stage_candidates, assert_stage_distinguishes_all_candidates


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
        assert_stage_distinguishes_all_candidates(
            stage_defn, target, captured, shapes=(stage_defn.resolve_shapes(target)[0],), device=cpu
        )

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
        assert_stage_distinguishes_all_candidates(stage_defn, target, captured_attn, device=cpu)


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
    assert_stage_distinguishes_all_candidates(nv_stages.PREP, sm120, captured_prep, device=cpu)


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

    for cand in all_stage_candidates(nv_stages.PREP, sm120, "prep"):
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


def test_convrot_int8_sparse_piper_autotune_stages_and_distinct_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every active sparse ConvRot projection candidate produces a distinct plan on CPU."""
    cpu = torch.device("cpu")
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
                value_format=spec.value_format,
            )
            _out.append(backend.plan_projection(target, inputs))
            return fix.primary_output

        monkeypatch.setattr(sparse_proj_harness, "run_projection_fixture", _capture_run)

        for stage_defn in stages:
            assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)
