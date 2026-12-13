"""CPU tests for Hyper-Connections Model C autotune stages, search spaces, and spill probes."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._hyper_connections.contracts import HcPrepareInputs, MhcRmsProjInputs
from scripts.autotune import engine
from scripts.autotune.hyper_connections import _harness as hc_harness
from scripts.autotune.hyper_connections import amd as amd_hc_stages
from scripts.autotune.hyper_connections import nvidia as nv_hc_stages


def _all_stage_candidates(
    defn: engine.StageDefinition[Any, Any],
    target: AcceleratorTarget,
    shape: Any,
) -> list[Any]:
    validator = engine.make_candidate_validator(defn, target)
    coarse, _ = engine.expand_coarse_space(defn.space, target, shape, validator=validator)
    refined = engine.expand_refine_space(defn.space, target, shape, coarse, validator=validator)
    return list(dict.fromkeys([*coarse, *refined]))


def test_hyper_connections_stage_selection_describe_and_coverage() -> None:
    """Verify hyper_connections stage registration, selection, --describe, and 11/11 coverage."""
    sm80 = AcceleratorTarget("cuda", "sm80")
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    expected_nv_ids = [
        "hyper_connections.dense_m1",
        "hyper_connections.dense_tc",
        "hyper_connections.int8_m1",
        "hyper_connections.int8_tc",
        "hyper_connections.mhc_proj",
        "hyper_connections.use_pdl",
    ]
    expected_amd_ids = [
        "hyper_connections.dense_m1",
        "hyper_connections.dense_tc",
        "hyper_connections.int8_m1",
        "hyper_connections.int8_tc",
        "hyper_connections.mhc_proj",
    ]
    assert [s.stage_id for s in engine.select_stages(["hyper_connections"], target=sm80)] == (
        expected_nv_ids
    )
    assert [s.stage_id for s in engine.select_stages(["hyper_connections"], target=sm120)] == (
        expected_nv_ids
    )
    assert [s.stage_id for s in engine.select_stages(["hyper_connections"], target=gfx1201)] == (
        expected_amd_ids
    )

    for stage_defn, tgt, token, expected_cov in (
        (nv_hc_stages.DENSE_M1, sm120, "NvidiaDenseM1Config", "Production coverage: 1/1"),
        (nv_hc_stages.DENSE_TC, sm120, "NvidiaDenseTcConfig", "Production coverage: 1/1"),
        (nv_hc_stages.INT8_M1, sm120, "NvidiaInt8M1Config", "Production coverage: 3/3"),
        (nv_hc_stages.INT8_TC, sm120, "NvidiaInt8TcConfig", "Production coverage: 1/1"),
        (nv_hc_stages.MHC_PROJ, sm120, "MhcProjConfig", "Production coverage: 6/6"),
        (nv_hc_stages.USE_PDL, sm120, "PDL", "Production coverage: 1/1"),
        (nv_hc_stages.USE_PDL, sm80, "PDL", "Production coverage: 1/1"),
        (amd_hc_stages.DENSE_M1, gfx1201, "AmdDenseM1Config", "Production coverage: 1/1"),
        (amd_hc_stages.DENSE_TC, gfx1201, "AmdDenseTcConfig", "Production coverage: 1/1"),
        (amd_hc_stages.INT8_M1, gfx1201, "AmdInt8M1Config", "Production coverage: 1/1"),
        (amd_hc_stages.INT8_TC, gfx1201, "AmdInt8TcConfig", "Production coverage: 1/1"),
        (amd_hc_stages.MHC_PROJ, gfx1201, "MhcProjConfig", "Production coverage: 6/6"),
    ):
        desc = engine.describe_stage_space(stage_defn, tgt)
        assert token in desc
        assert expected_cov in desc

    cov = [row for row in engine.stage_coverage_summary() if "ops/_hyper_connections/" in row[0]]
    assert cov == [
        ("ops/_hyper_connections/_amd", "dense_m1", "writable"),
        ("ops/_hyper_connections/_amd", "dense_tc", "writable"),
        ("ops/_hyper_connections/_amd", "int8_m1", "writable"),
        ("ops/_hyper_connections/_amd", "int8_tc", "writable"),
        ("ops/_hyper_connections/_amd", "mhc_proj", "writable"),
        ("ops/_hyper_connections/_nvidia", "use_pdl", "writable"),
        ("ops/_hyper_connections/_nvidia", "dense_m1", "writable"),
        ("ops/_hyper_connections/_nvidia", "dense_tc", "writable"),
        ("ops/_hyper_connections/_nvidia", "int8_m1", "writable"),
        ("ops/_hyper_connections/_nvidia", "int8_tc", "writable"),
        ("ops/_hyper_connections/_nvidia", "mhc_proj", "writable"),
    ]


def _install_hc_plan_capture(
    monkeypatch: pytest.MonkeyPatch,
    target: AcceleratorTarget,
    num_sms: int,
) -> list[Any]:
    captured: list[Any] = []

    def _capture_dense(
        x: torch.Tensor,
        down_weight: torch.Tensor,
        _up_weight: torch.Tensor,
        *,
        inject_weight: torch.Tensor | None = None,
        backend: Any,
        **_kwargs: Any,
    ) -> torch.Tensor:
        total_rows = int(x.shape[0])
        num_streams, hidden_dim = int(x.shape[-2]), int(x.shape[-1])
        rank = int(down_weight.shape[0])
        n_down = rank + (num_streams if inject_weight is not None else 0)
        inp = HcPrepareInputs(
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=n_down,
            total_rows=total_rows,
        )
        if total_rows == 1:
            captured.append(("dense_m1", backend.plan_dense_m1(target, inp, num_sms=num_sms)))
        else:
            plan = backend.plan_dense_tc(target, inp, num_sms=num_sms)
            if total_rows > plan.max_fused_rows:
                captured.append(("dense_blas", total_rows))
            else:
                captured.append(("dense_tc", replace(plan, max_fused_rows=0)))
        return torch.empty((total_rows, hidden_dim), dtype=x.dtype)

    def _capture_int8(
        x: torch.Tensor,
        down_weight: Any,
        _up_weight: Any,
        *,
        inject_weight: torch.Tensor | None = None,
        prologue: Any = None,
        backend: Any,
        **_kwargs: Any,
    ) -> torch.Tensor:
        total_rows = int(x.shape[0])
        num_streams, hidden_dim = int(x.shape[-2]), int(x.shape[-1])
        rank = int(down_weight.shape[0])
        n_down = rank + (num_streams if inject_weight is not None else 0)
        inp = HcPrepareInputs(
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=n_down,
            total_rows=total_rows,
        )
        tc_plan = backend.plan_int8_tc(target, inp, num_sms=num_sms)
        if total_rows == 1 and not (prologue is not None and tc_plan.use_pdl):
            captured.append(("int8_m1", backend.plan_int8_m1(target, inp)))
        elif total_rows > tc_plan.max_fused_rows:
            captured.append(("int8_fallback", total_rows))
        else:
            captured.append(("int8_tc", replace(tc_plan, max_fused_rows=0)))
        return torch.empty((total_rows, hidden_dim), dtype=x.dtype)

    def _capture_mhc(
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        backend: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows, num_streams, hidden_dim = int(x.shape[0]), int(x.shape[-2]), int(x.shape[-1])
        out_dim = num_streams * (num_streams + 2)
        use_ieee_dot = x.dtype is torch.float32
        split_fp32_w = (not use_ieee_dot) and (weight.dtype is torch.float32)
        block_n = max(16, 1 << (out_dim - 1).bit_length())
        plan = backend.plan_mhc_rms_proj(
            target,
            MhcRmsProjInputs(
                use_ieee_dot=use_ieee_dot,
                split_fp32_w=split_fp32_w,
                block_n=block_n,
            ),
        )
        captured.append(("mhc_proj", plan))
        return (
            torch.empty((rows, hidden_dim), dtype=x.dtype),
            torch.empty((rows, num_streams, num_streams), dtype=torch.float32),
            torch.empty((rows, num_streams), dtype=torch.float32),
        )

    monkeypatch.setattr(hc_harness, "hc_prepare_triton", _capture_dense)
    monkeypatch.setattr(hc_harness, "hc_prepare_int8_triton", _capture_int8)
    monkeypatch.setattr(hc_harness, "mhc_prepare_triton", _capture_mhc)
    return captured


def test_hyper_connections_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every hyper_connections stage distinguishes all active candidates on all 7 GPUs."""
    cpu = torch.device("cpu")
    nv_stages_all = (
        nv_hc_stages.DENSE_M1,
        nv_hc_stages.DENSE_TC,
        nv_hc_stages.INT8_M1,
        nv_hc_stages.INT8_TC,
        nv_hc_stages.MHC_PROJ,
        nv_hc_stages.USE_PDL,
    )
    amd_stages_all = (
        amd_hc_stages.DENSE_M1,
        amd_hc_stages.DENSE_TC,
        amd_hc_stages.INT8_M1,
        amd_hc_stages.INT8_TC,
        amd_hc_stages.MHC_PROJ,
    )
    targets = (
        (AcceleratorTarget("cuda", "sm80"), 108, nv_stages_all),
        (AcceleratorTarget("cuda", "sm86"), 82, nv_stages_all),
        (AcceleratorTarget("cuda", "sm89"), 128, nv_stages_all),
        (AcceleratorTarget("cuda", "sm120"), 170, nv_stages_all),
        (AcceleratorTarget("cuda", "sm121"), 48, nv_stages_all),
        (AcceleratorTarget("hip", "gfx1200"), 16, amd_stages_all),
        (AcceleratorTarget("hip", "gfx1201"), 32, amd_stages_all),
    )

    for target, num_sms, stages in targets:
        captured = _install_hc_plan_capture(monkeypatch, target, num_sms)
        for stage_defn in stages:
            harness = stage_defn.prepare(cpu, target)
            shapes = stage_defn.shapes(target) if callable(stage_defn.shapes) else stage_defn.shapes
            for shape in shapes:
                all_cands = _all_stage_candidates(stage_defn, target, shape)
                assert all_cands, (target.architecture, stage_defn.stage_id, shape)
                runners = harness.runners(shape)
                assert not callable(runners)
                sigs: dict[Any, tuple[Any, ...]] = {}
                for cand in all_cands:
                    captured.clear()
                    for runner in runners:
                        runner(cand)
                    sigs[cand] = tuple(captured)
                assert len(set(sigs.values())) == len(all_cands), (
                    target.architecture,
                    stage_defn.stage_id,
                    shape,
                    len(set(sigs.values())),
                    len(all_cands),
                )


def test_dense_tc_spill_probes_respect_max_fused_rows_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD and NVIDIA dense_tc spill probes skip rows > max_fused_rows and probe rows=24."""
    cpu = torch.device("cpu")
    cases = (
        (
            AcceleratorTarget("hip", "gfx1201"),
            amd_hc_stages.DENSE_TC,
            amd_hc_stages.amd_tuning.ARCH_TUNINGS["gfx1201"].dense_tc,
            [16],
            [16, 24],
            32,
        ),
        (
            AcceleratorTarget("cuda", "sm120"),
            nv_hc_stages.DENSE_TC,
            nv_hc_stages.nv_tuning.ARCH_TUNINGS["sm120"].dense_tc,
            [4, 16],
            [4, 16, 24],
            170,
        ),
    )

    for target, stage_defn, base_cfg, expected_16, expected_32_64, num_sms in cases:
        probed_by_kernel: list[tuple[object, list[int]]] = []
        current_rows: list[int] = []

        def _fake_triton_spills(
            kernel: object,
            probes: Any,
            *,
            include_amd_sgpr: bool = False,
            _is_amd: bool = target.is_amd_hip,
            _log: list[tuple[object, list[int]]] = probed_by_kernel,
            _cur: list[int] = current_rows,
        ) -> int:
            assert include_amd_sgpr is _is_amd
            _cur.clear()
            for probe in probes:
                probe()
            assert _cur, f"Spill probe for {kernel} launched zero probes"
            _log.append((kernel, list(_cur)))
            return 0

        def _fake_hc_prepare_triton(
            x: torch.Tensor,
            down_weight: torch.Tensor,
            _up_weight: torch.Tensor,
            *,
            inject_weight: torch.Tensor | None = None,
            backend: Any,
            _t: AcceleratorTarget = target,
            _sms: int = num_sms,
            _cur: list[int] = current_rows,
            **_kwargs: Any,
        ) -> torch.Tensor:
            rows = int(x.shape[0])
            num_streams, hidden_dim = int(x.shape[-2]), int(x.shape[-1])
            rank = int(down_weight.shape[0])
            n_down = rank + (num_streams if inject_weight is not None else 0)
            plan = backend.plan_dense_tc(
                _t,
                HcPrepareInputs(
                    num_streams=num_streams,
                    hidden_dim=hidden_dim,
                    rank=rank,
                    n_down=n_down,
                    total_rows=rows,
                ),
                num_sms=_sms,
            )
            if rows > plan.max_fused_rows:
                raise RuntimeError(
                    f"Spill probe fell back to BLAS prefill for rows={rows} > "
                    f"max_fused_rows={plan.max_fused_rows}"
                )
            expected_block_m = 32 if rows > 16 else 16
            assert plan.block_m == expected_block_m
            _cur.append(rows)
            return torch.empty((rows, hidden_dim), dtype=x.dtype)

        monkeypatch.setattr(hc_harness, "triton_spills", _fake_triton_spills)
        monkeypatch.setattr(hc_harness, "hc_prepare_triton", _fake_hc_prepare_triton)

        harness = stage_defn.prepare(cpu, target)
        assert harness.spills is not None

        cfg_16 = replace(base_cfg, max_fused_rows=16)
        cfg_32 = replace(base_cfg, max_fused_rows=32)
        cfg_64 = replace(base_cfg, max_fused_rows=64)

        assert stage_defn.spill_key is not None
        assert stage_defn.spill_key("dense_tc", cfg_16) != stage_defn.spill_key("dense_tc", cfg_32)
        assert stage_defn.spill_key("dense_tc", cfg_32) == stage_defn.spill_key("dense_tc", cfg_64)

        probed_by_kernel.clear()
        assert harness.spills("dense_tc", cfg_16) == 0
        assert len(probed_by_kernel) == 2
        for _kernel, rows_seen in probed_by_kernel:
            assert rows_seen == expected_16
            assert all(r <= 16 for r in rows_seen)
            assert 24 not in rows_seen

        for cutoff_cfg in (cfg_32, cfg_64):
            probed_by_kernel.clear()
            assert harness.spills("dense_tc", cutoff_cfg) == 0
            assert len(probed_by_kernel) == 2
            for _kernel, rows_seen in probed_by_kernel:
                assert rows_seen == expected_32_64
                assert 24 in rows_seen
