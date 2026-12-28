"""CPU tests for Hyper-Connections V2 autotune stages, search spaces, round-trips, and spills."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig
from piper_kernels.ops._hyper_connections.contracts import HcPrepareInputs, MhcRmsProjInputs
from scripts.autotune import engine
from scripts.autotune.hyper_connections import _calib as hc_calib
from scripts.autotune.hyper_connections import _harness as hc_harness
from scripts.autotune.hyper_connections import amd as amd_hc_stages
from scripts.autotune.hyper_connections import nvidia as nv_hc_stages

from ._helpers import (
    assert_stage_distinguishes_all_candidates,
    assert_stage_roundtrip,
    make_fake_triton_spills,
)


def _vendor_stages(backend: str) -> tuple[engine.StageDefinition[Any, Any], ...]:
    mod = nv_hc_stages if backend == "cuda" else amd_hc_stages
    return (
        mod.M1_DOWN,
        mod.M1_UP,
        mod.TC_DOWN,
        mod.TC_UP,
        mod.TC_MAX_ROWS,
        mod.INT8_M1_DOWN,
        mod.INT8_M1_UP,
        mod.INT8_TC_DOWN,
        mod.INT8_TC_UP,
        mod.INT8_TC_MAX_ROWS,
        mod.MHC_PROJ,
    )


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
            if not plan.allows_rows(total_rows):
                captured.append(("blas", total_rows))
            else:
                captured.append(("tc", replace(plan, max_fused_rows=0)))
        return torch.empty((total_rows, hidden_dim), dtype=x.dtype, device="meta")

    def _capture_int8(
        x: torch.Tensor,
        down_weight: Any,
        _up_weight: Any,
        *,
        inject_weight: torch.Tensor | hc_harness.ConvRotInt8Tensor | None = None,
        prologue: Any = None,
        backend: Any,
        **_kwargs: Any,
    ) -> torch.Tensor:
        total_rows = int(x.shape[0])
        num_streams, hidden_dim = int(x.shape[-2]), int(x.shape[-1])
        rank = int(down_weight.shape[0])
        is_qinj = isinstance(inject_weight, hc_harness.ConvRotInt8Tensor)
        tc_inp = HcPrepareInputs(
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=rank + (num_streams if is_qinj else 0),
            total_rows=total_rows,
        )
        tc_plan = backend.plan_int8_tc(target, tc_inp, num_sms=num_sms)
        if total_rows == 1:
            m1_inp = HcPrepareInputs(
                num_streams=num_streams,
                hidden_dim=hidden_dim,
                rank=rank,
                n_down=rank + (num_streams if inject_weight is not None else 0),
                total_rows=1,
            )
            captured.append(("int8_m1", backend.plan_int8_m1(target, m1_inp, num_sms=num_sms)))
        elif not tc_plan.allows_rows(total_rows):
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

    def _capture_calib(tag: str) -> Any:
        def _fn(tensors: tuple[Any, ...], *args: Any, **kwargs: Any) -> torch.Tensor:
            captured.append((tag, args[-1], tuple(sorted(kwargs.items()))))
            return tensors[-1]

        return _fn

    monkeypatch.setattr(hc_harness, "hc_prepare_triton", _capture_hc)
    monkeypatch.setattr(hc_harness, "hc_prepare_int8_triton", _capture_int8)
    monkeypatch.setattr(hc_harness, "mhc_prepare_triton", _capture_mhc)
    monkeypatch.setattr(hc_harness, "run_tc_down_calib", _capture_calib("tc_down_calib"))
    monkeypatch.setattr(hc_harness, "run_tc_up_calib", _capture_calib("tc_up_calib"))
    monkeypatch.setattr(hc_harness, "run_int8_tc_down_calib", _capture_calib("int8_tc_down_calib"))
    monkeypatch.setattr(hc_harness, "run_int8_tc_up_calib", _capture_calib("int8_tc_up_calib"))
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
        dtype = spec.dtype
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
        dtype = spec.dtype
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
        inject_w: torch.Tensor | hc_harness.ConvRotInt8Tensor | None
        if not spec.has_inject:
            inject_w = None
        elif spec.quant_inject:
            inject_w = hc_harness.ConvRotInt8Tensor.from_quantized(
                torch.empty((spec.num_streams, flat_dim), dtype=torch.int8, device=meta),
                torch.empty((spec.num_streams,), dtype=torch.float32, device=meta),
                group_size=256,
                logical_dtype=dtype,
            )
        else:
            inject_w = torch.empty((spec.num_streams, flat_dim), dtype=dtype, device=meta)
        return hc_harness.HcPrepareInt8Fixture(
            x=torch.empty((spec.rows, spec.num_streams, spec.hidden_dim), dtype=dtype, device=meta),
            down_weight=down_w,
            up_weight=up_w,
            down_bias=torch.empty((spec.rank,), dtype=dtype, device=meta),
            up_bias=torch.empty((flat_dim,), dtype=dtype, device=meta),
            inject_weight=inject_w,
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
        dtype_key: str,
        block_size: int,
        rows: int = 128,
        hidden_dim: int = 2048,
        x_dtype_override: torch.dtype | None = None,
        seed: int = 0,
    ) -> hc_harness.MhcPrepareFixture:
        del seed
        num_streams = 4 if block_size <= 32 else 6
        flat_dim = num_streams * hidden_dim
        out_dim = num_streams * (num_streams + 2)
        x_dtype = (
            x_dtype_override
            if x_dtype_override is not None
            else (torch.float32 if dtype_key == "float32" else torch.bfloat16)
        )
        w_dtype = torch.float32 if dtype_key in ("float32", "bfloat16_fp32w") else torch.bfloat16
        return hc_harness.MhcPrepareFixture(
            x=torch.empty((rows, num_streams, hidden_dim), dtype=x_dtype, device=meta),
            weight=torch.empty((out_dim, flat_dim), dtype=w_dtype, device=meta),
            bias=torch.empty((out_dim,), dtype=w_dtype, device=meta),
        )

    def _meta_tc_down(
        _dev: torch.device,
        calib_m: int,
        calib_rank: int,
        *,
        seed: int,
        flat_dim: int = 8192,
        split_k: int = 16,
    ) -> tuple[torch.Tensor, ...]:
        del seed, flat_dim, split_k
        return (torch.empty((calib_m, calib_rank), dtype=torch.bfloat16, device=meta),)

    def _meta_tc_up(
        _dev: torch.device, calib_m: int, calib_h: int, *, seed: int
    ) -> tuple[torch.Tensor, ...]:
        del seed
        return (torch.empty((calib_m, calib_h), dtype=torch.bfloat16, device=meta),)

    monkeypatch.setattr(hc_harness, "make_hc_prepare_fixture", _meta_hc)
    monkeypatch.setattr(hc_harness, "make_hc_prepare_int8_fixture", _meta_hc_int8)
    monkeypatch.setattr(hc_harness, "make_mhc_prepare_fixture", _meta_mhc)
    monkeypatch.setattr(hc_harness, "make_tc_down_calib_tensors", _meta_tc_down)
    monkeypatch.setattr(hc_harness, "make_tc_up_calib_tensors", _meta_tc_up)
    monkeypatch.setattr(hc_harness, "make_int8_tc_down_calib_tensors", _meta_tc_down)
    monkeypatch.setattr(hc_harness, "make_int8_tc_up_calib_tensors", _meta_tc_up)


@pytest.mark.parametrize(
    ("backend", "arch", "num_sms"),
    [
        ("cuda", "sm80", 108),
        ("cuda", "sm86", 82),
        ("cuda", "sm89", 128),
        ("cuda", "sm120", 170),
        ("cuda", "sm121", 48),
        ("hip", "gfx1200", 28),
        ("hip", "gfx1201", 32),
    ],
    ids=["sm80", "sm86", "sm89", "sm120", "sm121", "gfx1200", "gfx1201"],
)
def test_hyper_connections_v2_stages_distinguish_and_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    arch: str,
    num_sms: int,
) -> None:
    """Verify all 11 V2 stages distinguish candidates and round-trip cleanly on all 7 GPUs."""
    cpu = torch.device("cpu")
    _install_meta_hc_fixtures(monkeypatch)
    target = AcceleratorTarget(backend, arch)
    captured = _install_hc_plan_capture(monkeypatch, target, num_sms)

    for stage_defn in _vendor_stages(backend):
        assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)
        assert_stage_roundtrip(stage_defn, target)


def test_hyper_connections_wave_schedule_spill_probes_are_kernel_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify WaveSchedule spill probes scope to the owning kernel and stay on fused paths."""
    cpu = torch.device("cpu")
    _install_meta_hc_fixtures(monkeypatch)

    cases = (
        (
            AcceleratorTarget("cuda", "sm120"),
            170,
            nv_hc_stages.TC_DOWN,
            nv_hc_stages.nv_tuning.ARCH_TUNINGS["sm120"].tc_down.tiles[0].config,
            (hc_harness.hc_down_tc_kernel,),
        ),
        (
            AcceleratorTarget("cuda", "sm120"),
            170,
            nv_hc_stages.TC_UP,
            nv_hc_stages.nv_tuning.ARCH_TUNINGS["sm120"].tc_up.tiles[0].config,
            (hc_harness.hc_up_mix_packed_tc_kernel,),
        ),
        (
            AcceleratorTarget("hip", "gfx1201"),
            32,
            amd_hc_stages.INT8_TC_DOWN,
            amd_hc_stages.amd_tuning.ARCH_TUNINGS["gfx1201"].int8_tc_down.tiles[0].config,
            (hc_harness.hc_down_int8_tc_kernel,),
        ),
        (
            AcceleratorTarget("hip", "gfx1201"),
            32,
            amd_hc_stages.INT8_TC_UP,
            amd_hc_stages.amd_tuning.ARCH_TUNINGS["gfx1201"].int8_tc_up.tiles[0].config,
            (hc_harness.hc_up_mix_int8_tc_kernel,),
        ),
    )

    for target, sms, stage_defn, sample_tile, expected_kernels in cases:
        captured = _install_hc_plan_capture(monkeypatch, target, sms)
        log: list[tuple[str, bool, int]] = []
        unaligned_log: list[tuple[Any, ...]] = []
        monkeypatch.setattr(
            engine,
            "triton_spills",
            make_fake_triton_spills(
                expected_kernel=expected_kernels,
                expected_include_amd_sgpr=False,
                log=log,
            ),
        )

        def _fake_unaligned(
            _tgt: AcceleratorTarget,
            run_fn: Any,
            *,
            kernels: Any = None,
            include_amd_sgpr: bool | None = None,
            _exp: tuple[Any, ...] = expected_kernels,
            _ulog: list[tuple[Any, ...]] = unaligned_log,
            **_kwargs: Any,
        ) -> int:
            assert tuple(kernels) == _exp
            assert include_amd_sgpr is False
            run_fn()
            _ulog.append(tuple(kernels))
            return 0

        monkeypatch.setattr(hc_harness, "unaligned_spills", _fake_unaligned)
        harness = stage_defn.prepare(cpu, target)
        assert harness.spills is not None
        captured.clear()
        assert harness.spills((sample_tile.block_m, sample_tile.block_n), sample_tile) == 0
        assert len(log) == 1
        assert unaligned_log
        assert captured
        assert all(kind in ("tc", "int8_tc") for kind, _ in captured)
        if stage_defn is nv_hc_stages.TC_DOWN:
            # Forced max-split pass hits split_k=32 on every TC_DOWN spill spec (live + unaligned).
            assert sum(plan.split_k == 32 for _, plan in captured) >= len(captured) // 2
        elif stage_defn is amd_hc_stages.INT8_TC_DOWN:
            # Forced max-split pass hits split_k=32 on both h=2048 specs (rows=16 and rows=128 on
            # 32-WGP gfx1201) and stream-aligned max (>= 16) on h=2560 (not divisible by 32*bk).
            assert sum(plan.split_k == 32 for _, plan in captured) >= 4
            assert sum(plan.split_k >= 16 for _, plan in captured) >= len(captured) // 2


def test_int8_tc_down_calib_reduce_uses_pow4_convrot_group_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Stage-3 reduce calibration picks a valid H4 power-of-4 group_size for any rank."""
    recorded: list[tuple[int, float]] = []

    class _FakeKernel:
        def __init__(self, record: bool) -> None:
            self._record = record

        def __getitem__(self, _grid: Any) -> Any:
            def _launch(*_args: Any, **kwargs: Any) -> None:
                if self._record:
                    recorded.append((int(kwargs["group_size"]), float(kwargs["inv_sqrt_g"])))

            return _launch

    monkeypatch.setattr(hc_calib, "hc_down_int8_tc_kernel", _FakeKernel(False))
    monkeypatch.setattr(hc_calib, "hc_reduce_rot_quant_kernel", _FakeKernel(True))
    cfg = TileConfig(block_m=16, block_n=16, block_k=128)
    target = AcceleratorTarget("cuda", "sm86")
    for calib_rank in (32, 128, 256, 320):
        tensors = hc_calib.make_int8_tc_down_calib_tensors(
            torch.device("cpu"),
            16,
            calib_rank,
            seed=1,
            flat_dim=512,
            split_k=2,
        )
        hc_calib.run_int8_tc_down_calib(tensors, target, cfg, split_k=2, run_reduce=True)
    assert [gs for gs, _ in recorded] == [16, 64, 256, 64]
    for gs, inv_sqrt_g in recorded:
        assert inv_sqrt_g == pytest.approx(gs**-0.5)

    # Zero-tail down grid yields exact w * eff_mps CTAs on both pow2 and non-pow2 GPUs.
    for eff_mps in (28, 32, 82, 108, 128, 170):
        for bn in (16, 32, 64):
            for w in (1, 4, 8, 12, 24):
                m, r = hc_calib.down_calib_dims_for_ctas(w * eff_mps, 16, bn, eff_mps=eff_mps)
                assert r <= hc_calib.CALIB_DOWN_MAX_RANK
                assert (m // 16) * (r // bn) == w * eff_mps


@pytest.mark.parametrize(
    ("backend", "arch", "sms", "mod", "arch_table"),
    [
        ("cuda", "sm120", 170, nv_hc_stages, nv_hc_stages.nv_tuning.ARCH_TUNINGS["sm120"]),
        ("hip", "gfx1201", 32, amd_hc_stages, amd_hc_stages.amd_tuning.ARCH_TUNINGS["gfx1201"]),
    ],
)
def test_hyper_connections_wave_calibrators_emit_two_term_roofline_and_splitk(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    arch: str,
    sms: int,
    mod: Any,
    arch_table: Any,
) -> None:
    """Verify all 4 HC WaveSchedule stages attach 2-term roofline (+ NNLS Split-K on down)."""
    cpu = torch.device("cpu")
    _install_meta_hc_fixtures(monkeypatch)
    target = AcceleratorTarget(backend, arch)
    captured = _install_hc_plan_capture(monkeypatch, target, sms)

    for stage_defn, expect_k_ref, expect_reduce in (
        (mod.TC_DOWN, 8192, False),
        (mod.TC_UP, None, False),
        (mod.INT8_TC_DOWN, 8192, True),
        (mod.INT8_TC_UP, None, False),
    ):
        harness = stage_defn.prepare(cpu, target)
        assert harness.calibrate is not None
        sample_tile = getattr(arch_table, stage_defn.patch_field or "").tiles[0].config
        captured.clear()
        calls = 0

        def _fake_measure(fn: Any) -> float:
            nonlocal calls
            fn()
            calls += 1
            # Synthetic times: 1w=0.05, 4w=0.12, 8w=0.24, then k_ref/k_red s=1 + s_lo/s_hi probes.
            return (0.05, 0.12, 0.24, 0.05, 0.02, 0.03, 0.04)[min(calls - 1, 6)]

        cal = harness.calibrate(
            (sample_tile.block_m, sample_tile.block_n), sample_tile, _fake_measure
        )
        assert cal.wave_ms > 0.0
        assert cal.cta_ms is not None
        assert cal.cta_ms >= cal.wave_ms
        assert cal.k_ref == expect_k_ref
        if expect_k_ref is None:
            assert cal.split_fixed_ms is None
            assert cal.split_slope_ms is None
        else:
            assert cal.split_fixed_ms is not None
            assert cal.split_fixed_ms >= 0.0
            assert cal.split_slope_ms is not None
            assert cal.split_slope_ms >= 0.0
            if expect_reduce:
                assert any(("run_reduce", True) in kw for _, _, kw in captured)


def test_hyper_connections_wave_ring_rotates_weight_slot_for_bf16_and_int8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ColdWeightRing extracts and rotates the owning weight tensor slot (1=BF16, 2=INT8)."""
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    seen_weights: list[torch.Tensor] = []
    rotated_slots: list[torch.Tensor] = []

    class _FakeRing:
        def __init__(self, _dev: torch.device, *, dtype: torch.dtype) -> None:
            self.dtype = dtype

        def views(self, primary: torch.Tensor, *, max_slots: int = 64) -> tuple[torch.Tensor, ...]:
            assert max_slots >= 256
            seen_weights.append(primary)
            return (primary, primary + 1.0)

    monkeypatch.setattr(hc_harness, "ColdWeightRing", _FakeRing)
    monkeypatch.setattr(hc_harness, "device_multiprocessor_count", lambda _d: 32)
    monkeypatch.setattr(
        hc_harness,
        "make_tc_down_calib_tensors",
        lambda _d, m, r, *, seed, flat_dim=8192, split_k=16: (
            torch.zeros((1,), dtype=torch.bfloat16),
            torch.full((r, flat_dim), 7.0, dtype=torch.bfloat16),
            torch.zeros((1,), dtype=torch.bfloat16),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int32),
            torch.zeros((m, r), dtype=torch.bfloat16),
        ),
    )
    monkeypatch.setattr(
        hc_harness,
        "make_int8_tc_down_calib_tensors",
        lambda _d, m, r, *, seed, flat_dim=8192, split_k=16: (
            torch.zeros((1,), dtype=torch.int8),
            torch.zeros((1,), dtype=torch.float32),
            torch.full((r, flat_dim), 9, dtype=torch.int8),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((split_k, m, r), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.bfloat16),
            torch.zeros((m, r), dtype=torch.int8),
            torch.zeros((m,), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        hc_harness,
        "run_tc_down_calib",
        lambda ts, _t, _c, *, split_k=16: (rotated_slots.append(ts[1]), ts[-1])[1],
    )
    monkeypatch.setattr(
        hc_harness,
        "run_int8_tc_down_calib",
        lambda ts, _t, _c, *, split_k=16, run_reduce=False: (
            rotated_slots.append(ts[2]),
            ts[-1],
        )[1],
    )
    tok = engine._BENCHMARKING.set(True)
    try:
        for stage_defn, expected_val, expected_dtype in (
            (amd_hc_stages.TC_DOWN, 7.0, torch.bfloat16),
            (amd_hc_stages.INT8_TC_DOWN, 9, torch.int8),
        ):
            seen_weights.clear()
            rotated_slots.clear()
            h = stage_defn.prepare(torch.device("cuda:0"), gfx1201)
            tile = amd_hc_stages.amd_tuning.ARCH_TUNINGS["gfx1201"].tc_down.tiles[0].config
            runner = h.runners((tile.block_m, tile.block_n))
            assert callable(runner)
            runner(tile)
            assert len(seen_weights) == 1
            assert seen_weights[0].dtype is expected_dtype
            assert float(seen_weights[0][0, 0].item()) == expected_val
            assert [float(w[0, 0].item()) for w in rotated_slots] == [
                expected_val,
                expected_val + 1.0,
            ]
    finally:
        engine._BENCHMARKING.reset(tok)
