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

from ._helpers import assert_stage_distinguishes_all_candidates


def _install_hc_plan_capture(
    monkeypatch: pytest.MonkeyPatch,
    target: AcceleratorTarget,
    num_sms: int,
) -> list[Any]:
    captured: list[Any] = []

    def _capture_hc(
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
            captured.append(("m1", backend.plan_m1(target, inp, num_sms=num_sms)))
        else:
            plan = backend.plan_tc(target, inp, num_sms=num_sms)
            if total_rows > plan.max_fused_rows:
                captured.append(("blas", total_rows))
            else:
                captured.append(("tc", replace(plan, max_fused_rows=0)))
        return torch.empty((total_rows, hidden_dim), dtype=x.dtype, device="meta")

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
        return torch.empty((total_rows, hidden_dim), dtype=x.dtype, device="meta")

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
            torch.empty((rows, hidden_dim), dtype=x.dtype, device="meta"),
            torch.empty((rows, num_streams, num_streams), dtype=torch.float32, device="meta"),
            torch.empty((rows, num_streams), dtype=torch.float32, device="meta"),
        )

    monkeypatch.setattr(hc_harness, "hc_prepare_triton", _capture_hc)
    monkeypatch.setattr(hc_harness, "hc_prepare_int8_triton", _capture_int8)
    monkeypatch.setattr(hc_harness, "mhc_prepare_triton", _capture_mhc)
    return captured


def _install_meta_hc_fixtures(monkeypatch: pytest.MonkeyPatch) -> None:
    meta = torch.device("meta")

    def _meta_hc(
        _dev: torch.device,
        spec: hc_harness.HcPrepareWorkloadSpec,
        *,
        seed: int = 0,
    ) -> hc_harness.HcPrepareFixture:
        del seed
        flat_dim = spec.num_streams * spec.hidden_dim
        dtype = torch.bfloat16
        return hc_harness.HcPrepareFixture(
            x=torch.empty((spec.rows, spec.num_streams, spec.hidden_dim), dtype=dtype, device=meta),
            down_weight=torch.empty((spec.rank, flat_dim), dtype=dtype, device=meta),
            up_weight=torch.empty((flat_dim, spec.rank), dtype=dtype, device=meta),
            down_bias=torch.empty((spec.rank,), dtype=dtype, device=meta),
            up_bias=torch.empty((flat_dim,), dtype=dtype, device=meta),
            inject_weight=(
                torch.empty((spec.num_streams, flat_dim), dtype=dtype, device=meta)
                if spec.has_inject
                else None
            ),
            inject_bias=(
                torch.empty((spec.num_streams,), dtype=dtype, device=meta)
                if spec.has_inject
                else None
            ),
        )

    def _meta_hc_int8(
        _dev: torch.device,
        spec: hc_harness.HcPrepareWorkloadSpec,
        *,
        seed: int = 0,
    ) -> hc_harness.HcPrepareInt8Fixture:
        del seed
        flat_dim = spec.num_streams * spec.hidden_dim
        dtype = torch.bfloat16
        up_gs = 256 if spec.rank % 256 == 0 else (64 if spec.rank % 64 == 0 else 16)
        down_w = hc_harness.ConvRotInt8Tensor.from_quantized(
            torch.empty((spec.rank, flat_dim), dtype=torch.int8, device=meta),
            torch.empty((spec.rank,), dtype=torch.float32, device=meta),
            group_size=256,
            logical_dtype=dtype,
        )
        up_w = hc_harness.ConvRotInt8Tensor.from_quantized(
            torch.empty((flat_dim, spec.rank), dtype=torch.int8, device=meta),
            torch.empty((flat_dim,), dtype=torch.float32, device=meta),
            group_size=up_gs,
            logical_dtype=dtype,
        )
        prologue = (
            hc_harness.HcPrologue(
                residual=None,
                residual_scale=None,
                residual_scale_mode="identity",
                norm=hc_harness.Norm.rms(torch.empty((spec.hidden_dim,), dtype=dtype, device=meta)),
            )
            if spec.with_norm_prologue
            else None
        )
        return hc_harness.HcPrepareInt8Fixture(
            x=torch.empty((spec.rows, spec.num_streams, spec.hidden_dim), dtype=dtype, device=meta),
            down_weight=down_w,
            up_weight=up_w,
            down_bias=torch.empty((spec.rank,), dtype=dtype, device=meta),
            up_bias=torch.empty((flat_dim,), dtype=dtype, device=meta),
            inject_weight=(
                torch.empty((spec.num_streams, flat_dim), dtype=dtype, device=meta)
                if spec.has_inject
                else None
            ),
            inject_bias=(
                torch.empty((spec.num_streams,), dtype=dtype, device=meta)
                if spec.has_inject
                else None
            ),
            prologue=prologue,
        )

    def _meta_mhc(
        _dev: torch.device,
        *,
        use_ieee_dot: bool,
        split_fp32_w: bool,
        block_n: int,
        rows: int = 128,
        hidden_dim: int = 2048,
        seed: int = 0,
    ) -> hc_harness.MhcPrepareFixture:
        del seed
        num_streams = 4 if block_n <= 32 else 6
        flat_dim = num_streams * hidden_dim
        out_dim = num_streams * (num_streams + 2)
        x_dtype = torch.float32 if use_ieee_dot else torch.bfloat16
        w_dtype = torch.float32 if (use_ieee_dot or split_fp32_w) else torch.bfloat16
        return hc_harness.MhcPrepareFixture(
            x=torch.empty((rows, num_streams, hidden_dim), dtype=x_dtype, device=meta),
            weight=torch.empty((out_dim, flat_dim), dtype=w_dtype, device=meta),
            bias=torch.empty((out_dim,), dtype=w_dtype, device=meta),
        )

    monkeypatch.setattr(hc_harness, "make_hc_prepare_fixture", _meta_hc)
    monkeypatch.setattr(hc_harness, "make_hc_prepare_int8_fixture", _meta_hc_int8)
    monkeypatch.setattr(nv_hc_stages, "make_hc_prepare_int8_fixture", _meta_hc_int8)
    monkeypatch.setattr(hc_harness, "make_mhc_prepare_fixture", _meta_mhc)


@pytest.mark.parametrize(
    ("backend", "arch", "num_sms"),
    [
        ("cuda", "sm80", 108),
        ("cuda", "sm86", 82),
        ("cuda", "sm89", 128),
        ("cuda", "sm120", 170),
        ("cuda", "sm121", 48),
        ("hip", "gfx1200", 16),
        ("hip", "gfx1201", 32),
    ],
    ids=["sm80", "sm86", "sm89", "sm120", "sm121", "gfx1200", "gfx1201"],
)
def test_hyper_connections_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    arch: str,
    num_sms: int,
) -> None:
    """Verify every hyper_connections stage distinguishes all active candidates on all 7 GPUs."""
    cpu = torch.device("cpu")
    _install_meta_hc_fixtures(monkeypatch)
    target = AcceleratorTarget(backend, arch)
    stages = (
        (
            nv_hc_stages.M1,
            nv_hc_stages.TC,
            nv_hc_stages.INT8_M1,
            nv_hc_stages.INT8_TC,
            nv_hc_stages.MHC_PROJ,
            nv_hc_stages.USE_PDL,
        )
        if backend == "cuda"
        else (
            amd_hc_stages.M1,
            amd_hc_stages.TC,
            amd_hc_stages.INT8_M1,
            amd_hc_stages.INT8_TC,
            amd_hc_stages.MHC_PROJ,
        )
    )
    captured = _install_hc_plan_capture(monkeypatch, target, num_sms)
    for stage_defn in stages:
        assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)


def test_tc_spill_probes_respect_max_fused_rows_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD and NVIDIA tc spill probes skip rows > max_fused_rows and probe rows=24."""
    cpu = torch.device("cpu")
    cases = (
        (
            AcceleratorTarget("hip", "gfx1201"),
            amd_hc_stages.TC,
            amd_hc_stages.amd_tuning.ARCH_TUNINGS["gfx1201"].tc,
            [16],
            [16, 24],
            32,
        ),
        (
            AcceleratorTarget("cuda", "sm120"),
            nv_hc_stages.TC,
            nv_hc_stages.nv_tuning.ARCH_TUNINGS["sm120"].tc,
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
            plan = backend.plan_tc(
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

        monkeypatch.setattr(engine, "triton_spills", _fake_triton_spills)
        monkeypatch.setattr(hc_harness, "hc_prepare_triton", _fake_hc_prepare_triton)

        harness = stage_defn.prepare(cpu, target)
        assert harness.spills is not None

        cfg_16 = replace(base_cfg, max_fused_rows=16)
        cfg_32 = replace(base_cfg, max_fused_rows=32)
        cfg_64 = replace(base_cfg, max_fused_rows=64)

        assert stage_defn.spill_key is not None
        assert stage_defn.spill_key("tc", cfg_16) != stage_defn.spill_key("tc", cfg_32)
        assert stage_defn.spill_key("tc", cfg_32) == stage_defn.spill_key("tc", cfg_64)

        probed_by_kernel.clear()
        assert harness.spills("tc", cfg_16) == 0
        assert probed_by_kernel == [(None, expected_16)]
        assert all(r <= 16 for r in probed_by_kernel[0][1])
        assert 24 not in probed_by_kernel[0][1]

        for cutoff_cfg in (cfg_32, cfg_64):
            probed_by_kernel.clear()
            assert harness.spills("tc", cutoff_cfg) == 0
            assert probed_by_kernel == [(None, expected_32_64)]
            assert 24 in probed_by_kernel[0][1]
