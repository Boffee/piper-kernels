"""CPU unit tests for Trellis KV V2 autotune stages, round-trips, and spill probes."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, TileConfig
from piper_kernels.attention._trellis_kv.contracts import AttentionInputs
from piper_kernels.weights._convrot.int8.dispatch import convrot_head_needs_rot_buf
from scripts.autotune import engine
from scripts.autotune.trellis_kv import _harness as trellis_harness
from scripts.autotune.trellis_kv import amd as amd_stages
from scripts.autotune.trellis_kv import nvidia as nv_stages

from ._helpers import (
    all_stage_candidates,
    assert_stage_distinguishes_all_candidates,
    assert_stage_roundtrip,
    make_fake_triton_spills,
)

_SM120 = AcceleratorTarget("cuda", "sm120")
_SM121 = AcceleratorTarget("cuda", "sm121")
_GFX1200 = AcceleratorTarget("hip", "gfx1200")
_GFX1201 = AcceleratorTarget("hip", "gfx1201")


def _make_fake_trellis_pool(
    _dev: torch.device,
    d: int,
    num_pages: int,
    *,
    bpw: int = 4,
    kv_heads: int = trellis_harness.KV_HEADS,
) -> SimpleNamespace:
    wpb = (bpw * d) // 32
    bs = torch.zeros((1,), dtype=torch.uint32).expand(num_pages, kv_heads, 64, wpb)
    sc = torch.zeros((1,), dtype=torch.float32).expand(num_pages, kv_heads, 64)
    return SimpleNamespace(
        key_bitstreams=bs,
        key_scale=sc,
        value_bitstreams=bs,
        value_scale=sc,
        key_bpw=bpw,
        value_bpw=bpw,
        bpw=bpw,
        buffers=lambda: (bs, sc, bs, sc),
    )


def _plan_trellis_from_run_attn(
    q: torch.Tensor,
    *,
    target: AcceleratorTarget,
    backend: Any,
    pool: Any,
    pages: tuple[torch.Tensor | None, torch.Tensor | None],
    tail: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    convrot_group_size: int = 0,
    num_units: int,
    is_amd: bool,
) -> Any:
    _pt, np_ = pages
    assert np_ is not None
    batch, seq_q, q_heads, head_dim = (int(x) for x in q.shape)
    num_pool_pages, kv_heads, page_tokens, _ = (int(x) for x in pool.key_bitstreams.shape)
    needs_rot_buf = convrot_head_needs_rot_buf(
        q_heads=q_heads,
        head_dim=head_dim,
        group_size=convrot_group_size,
        has_input_scale=False,
    )
    tail_cap = int(tail[0].shape[1]) if tail is not None else 0
    inp = AttentionInputs(
        batch=batch,
        seq_q=seq_q,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_tokens=page_tokens,
        max_pages=num_pool_pages,
        max_blocks=0,
        tail_cap=tail_cap,
        has_frozen=True,
        has_tail=tail_cap > 0,
        is_sparse=False,
        sparse_per_query=False,
        has_sparse_window=False,
        frozen_left=-1,
        needs_rot_buf=needs_rot_buf,
    )
    return (
        backend.plan(target, inp, num_wgps=num_units)
        if is_amd
        else backend.plan(target, inp, num_sms=num_units)
    )


def test_writable_trellis_kv_all_v2_stages_roundtrip_and_resolve_arch() -> None:
    """Verify every AMD and NVIDIA V2 trellis_kv stage round-trips cleanly on CPU."""
    assert engine.resolve_tuning_arch(nv_stages.nv_tuning, _SM121) == "sm121"
    with pytest.raises(KeyError, match="Unsupported tuning target"):
        engine.resolve_tuning_arch(nv_stages.nv_tuning, AcceleratorTarget("cuda", "sm90"))

    for stage in (
        nv_stages.ENCODER,
        nv_stages.SPARSE_UNION,
        nv_stages.FROZEN_D128,
        nv_stages.FROZEN_D256,
        nv_stages.TAIL_D128,
        nv_stages.TAIL_D256,
        nv_stages.REDUCE,
        nv_stages.FUSED_TAIL_MAX_CAP,
    ):
        assert_stage_roundtrip(stage, _SM120)

    for stage in (
        amd_stages.ENCODER,
        amd_stages.SPARSE_UNION,
        amd_stages.FROZEN_D128,
        amd_stages.FROZEN_D256,
        amd_stages.TAIL_D128,
        amd_stages.TAIL_D256,
        amd_stages.REDUCE,
        amd_stages.FUSED_TAIL_MAX_CAP,
        amd_stages.LAST_CTA_QUANT_MAX_TOKENS,
    ):
        assert_stage_roundtrip(stage, _GFX1201)


def test_trellis_kv_threshold_stages_spill_probes_and_candidate_distinction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD last_cta_quant and shared fused_tail thresholds distinguish & spill-check."""
    cpu = torch.device("cpu")

    # 1. AMD last_cta_quant_max_tokens probes D=128/256 on reduce kernel only with int8 parity.
    amd_probe_dims: list[int] = []

    def _fake_amd_run_attn(q: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        amd_probe_dims.append(int(q.shape[-1]))
        return torch.empty((1,), dtype=torch.int8)

    monkeypatch.setattr(amd_stages, "make_pool", _make_fake_trellis_pool)
    monkeypatch.setattr(amd_stages, "run_attn", _fake_amd_run_attn)
    monkeypatch.setattr(
        engine,
        "triton_spills",
        make_fake_triton_spills(
            expected_kernel=(
                trellis_harness.trellis_kernels.trellis_kv_split_reduce_unrotate_kernel,
            ),
            expected_include_amd_sgpr=True,
        ),
    )
    quant_harness = amd_stages.LAST_CTA_QUANT_MAX_TOKENS.prepare(cpu, _GFX1201)
    assert quant_harness.check is engine.default_int8_parity
    assert quant_harness.spills is not None
    assert quant_harness.spills(4, False) == 0
    assert amd_probe_dims == []
    assert quant_harness.spills(4, True) == 0
    assert amd_probe_dims == [128, 256]

    # 2. AMD last_cta_quant_max_tokens runners distinguish False vs True on every threshold shape.
    amd_plans: list[Any] = []

    def _capture_amd_run_attn(q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        amd_plans.append(
            _plan_trellis_from_run_attn(
                q,
                target=_GFX1201,
                backend=kwargs["backend"],
                pool=kwargs["pool"],
                pages=kwargs["pages"],
                convrot_group_size=int(kwargs.get("convrot_group_size", 0)),
                num_units=32,
                is_amd=True,
            )
        )
        return torch.empty((1,), dtype=torch.int8)

    monkeypatch.setattr(amd_stages, "run_attn", _capture_amd_run_attn)
    assert_stage_distinguishes_all_candidates(
        amd_stages.LAST_CTA_QUANT_MAX_TOKENS,
        _GFX1201,
        amd_plans,
        device=cpu,
        expected_count=2,
        transform=lambda rows: tuple(bool(plan.use_last_cta_quant) for plan in rows),
    )

    # 3. NVIDIA fused_tail_max_cap runners distinguish False vs True cleanly.
    nv_plans: list[Any] = []

    def _capture_nv_run_attn(q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        nv_plans.append(
            _plan_trellis_from_run_attn(
                q,
                target=_SM120,
                backend=kwargs["backend"],
                pool=kwargs["pool"],
                pages=kwargs["pages"],
                tail=kwargs.get("tail"),
                num_units=170,
                is_amd=False,
            )
        )
        return torch.empty((1,), dtype=torch.bfloat16)

    monkeypatch.setattr(trellis_harness, "make_pool", _make_fake_trellis_pool)
    monkeypatch.setattr(trellis_harness, "run_attn", _capture_nv_run_attn)
    assert_stage_distinguishes_all_candidates(
        nv_stages.FUSED_TAIL_MAX_CAP,
        _SM120,
        nv_plans,
        shapes=(16, 64),
        device=cpu,
        expected_count=2,
        transform=lambda rows: tuple(bool(plan.use_fused_small_tail) for plan in rows),
    )


def test_trellis_kv_amd_encoder_stage_distinguishes_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD encoder BlockConfig search space distinguishes every (block_size, num_warps)."""
    cpu = torch.device("cpu")
    for target, num_wgps in ((_GFX1200, 16), (_GFX1201, 32)):
        enc_plans: list[tuple[int, int]] = []

        def _capture_amd_freeze(
            key: torch.Tensor,
            *_args: Any,
            key_bpw: int,
            value_bpw: int,
            backend: Any,
            _tgt: AcceleratorTarget = target,
            _wgps: int = num_wgps,
            _out: list[tuple[int, int]] = enc_plans,
            **_kwargs: Any,
        ) -> None:
            enc_plan = backend.plan_encoder_for_target(
                _tgt,
                bpw=key_bpw,
                head_dim=int(key.shape[-1]),
                total_tokens=int(key.shape[0] * key.shape[1] * key.shape[2]),
                fuse_kv=(key_bpw == value_bpw),
                num_wgps=_wgps,
            )
            _out.append((int(enc_plan.rht_num_warps), int(enc_plan.grid_ctas)))

        monkeypatch.setattr(amd_stages, "freeze_trellis_kv_pages_dispatch", _capture_amd_freeze)
        assert_stage_distinguishes_all_candidates(
            amd_stages.ENCODER,
            target,
            enc_plans,
            shapes=("encoder",),
            device=cpu,
            expected_count=9,
        )

    # _amd_encoder_parity permits <=0.1% 1-ULP tie-break diffs and rejects larger/metadata diffs.
    ref = torch.zeros(2000, dtype=torch.int32)
    near = ref.clone()
    near[:2] = 1  # 0.1% exact boundary
    bad = ref.clone()
    bad[:3] = 1  # 0.15% > 0.1%
    assert amd_stages._amd_encoder_parity(ref, ref)
    assert amd_stages._amd_encoder_parity(ref, near)
    assert not amd_stages._amd_encoder_parity(ref, bad)
    assert not amd_stages._amd_encoder_parity(ref, ref.to(torch.int64))
    assert amd_stages._amd_encoder_parity(ref[:0], ref[:0])


def test_trellis_kv_frozen_wave_stages_runners_and_spill_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD/NVIDIA frozen WaveSchedule Stage-1 runners, SGPR spill flags, and calibration."""
    cpu = torch.device("cpu")
    runner_calls: list[tuple[int, int, bool, int]] = []
    probe_calls: list[tuple[int, bool, int]] = []
    spill_flags: list[tuple[bool, list[tuple[int, bool, int]]]] = []

    def _fake_launch_frozen(
        ctx: Any,
        _q_prep: Any,
        _pool_bufs: Any,
        *,
        page_table: Any,
        bpw: tuple[int, int],
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert ctx.plan.eff_split_k == 1
        assert ctx.plan.frozen_pass is not None
        assert "launch_pdl" not in ctx.plan.frozen_pass.kwargs
        runner_calls.append(
            (int(ctx.inp.max_pages), int(bpw[0]), page_table is not None, int(ctx.plan.m_pad))
        )
        return torch.empty((1,), dtype=torch.float32), torch.empty((1,), dtype=torch.float32)

    def _fake_run_attn(_q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        bpw = int(kwargs["pool"].bpw)
        probe_calls.append((bpw, kwargs.get("sparse") is not None, kwargs.get("block_tokens", 1)))
        return torch.empty((1,), dtype=torch.bfloat16)

    def _fake_triton_spills(
        _kernel: Any, probes: Any, *, include_amd_sgpr: bool = False, **_kw: Any
    ) -> int:
        probe_calls.clear()
        for probe in (probes,) if callable(probes) else probes:
            probe()
        spill_flags.append((include_amd_sgpr, list(probe_calls)))
        return 0

    i64_calls: list[int] = []

    def _fake_unaligned_spills(_target: Any, run_fn: Any, *, variants: Any = (), **_kw: Any) -> int:
        run_fn()
        i64_calls.append(len(variants))
        return 0

    monkeypatch.setattr(trellis_harness, "make_pool", _make_fake_trellis_pool)
    monkeypatch.setattr(trellis_harness, "launch_frozen_stage", _fake_launch_frozen)
    monkeypatch.setattr(trellis_harness, "run_attn", _fake_run_attn)
    monkeypatch.setattr(engine, "triton_spills", _fake_triton_spills)
    monkeypatch.setattr(trellis_harness, "unaligned_spills", _fake_unaligned_spills)

    amd_harness = amd_stages.FROZEN_D128.prepare(cpu, _GFX1201)
    assert amd_harness.calibrate is not None
    dec_cfg = TileConfig(16, 128, 32, num_warps=1, num_stages=1, variant="decode_m0")
    pre_cfg = TileConfig(64, 128, 64, num_warps=4, num_stages=1, variant="prefill_m1")

    cal_pages = trellis_harness.FROZEN_CALIB_K // 64
    for fn in amd_harness.runners(("decode_m0", 16, 128)):
        fn(dec_cfg)
    assert runner_calls == [(cal_pages, bpw, True, 16) for bpw in (4, 6)]

    runner_calls.clear()
    for fn in amd_harness.runners(("prefill_m1", 64, 128)):
        fn(pre_cfg)
    assert runner_calls == [(cal_pages, bpw, False, 4 * 32 * 64) for bpw in (4, 6)]

    assert amd_harness.spills is not None
    assert amd_harness.spills(("decode_m0", 16, 128), dec_cfg) == 0
    assert amd_harness.spills(("prefill_m1", 64, 128), pre_cfg) == 0

    nv_harness = nv_stages.FROZEN_D128.prepare(cpu, _SM120)
    assert nv_harness.calibrate is not None
    nv_dec = TileConfig(16, 128, 64, num_warps=2, num_stages=1, maxnreg=168, variant="decode_m0")
    nv_ws = TileConfig(64, 128, 64, num_warps=4, num_stages=1, maxnreg=128, variant="prefill_m1_ws")
    assert nv_harness.spills is not None
    assert nv_harness.spills(("decode_m0", 16, 128), nv_dec) == 0
    assert nv_harness.spills(("prefill_m1_ws", 64, 128), nv_ws) == 0
    assert i64_calls == [2, 2]
    assert spill_flags == [
        (True, [(6, False, 1), (6, True, 1)]),
        (False, [(6, False, 1), (6, True, 1)]),
        (False, [(6, False, 1), (6, True, 1)]),
        (False, [(6, False, 1), (6, True, 1)]),
    ]


def test_trellis_kv_cold_page_table_views_covers_amd_llc() -> None:
    """Cold page-table ring covers >2x LLC even at small-WGP k_red (gfx1201 32 WGPs, 24 pages)."""
    gfx1201_views = trellis_harness._cold_page_table_views(
        torch.device("cpu"), batch=32, pages=24, total_pages=21696
    )
    assert len(gfx1201_views) == 29
    assert int(torch.stack(gfx1201_views).unique().numel()) == 21696


def test_trellis_kv_reduce_stage_candidates_and_runners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD/NVIDIA V2 reduce BlockConfig guards, distinct candidates, and spill probes."""
    cpu = torch.device("cpu")

    amd_cands = all_stage_candidates(amd_stages.REDUCE, _GFX1201, "reduce")
    assert all(c.num_warps <= c.block_size // 4 for c in amd_cands)
    assert len(amd_cands) == 6
    wide_cfg = BlockConfig(block_size=64, num_warps=16)
    assert wide_cfg in amd_cands

    nv_cands = all_stage_candidates(nv_stages.REDUCE, _SM120, "reduce")
    assert all(c.num_warps <= c.block_size // 4 for c in nv_cands)
    assert len(nv_cands) == 5

    reduce_launches: list[tuple[int, int, int, int, int, int, int]] = []

    class _FakeReduceKernel:
        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            def _launch(*args: Any, **kwargs: Any) -> None:
                reduce_launches.append(
                    (
                        grid[0],
                        int(args[9]),
                        int(args[10]),
                        int(kwargs["head_dim"]),
                        int(kwargs["gqa"]),
                        int(kwargs["block_s"]),
                        int(kwargs["num_warps"]),
                    )
                )

            return _launch

    monkeypatch.setattr(
        trellis_harness.trellis_kernels,
        "trellis_kv_split_reduce_unrotate_kernel",
        _FakeReduceKernel(),
    )
    assert_stage_distinguishes_all_candidates(
        nv_stages.REDUCE, _SM120, reduce_launches, shapes=("reduce",), device=cpu, expected_count=5
    )
    assert_stage_distinguishes_all_candidates(
        amd_stages.REDUCE,
        _GFX1201,
        reduce_launches,
        shapes=("reduce",),
        device=cpu,
        expected_count=6,
    )

    reduce_launches.clear()
    nv_reduce = nv_stages.REDUCE.prepare(cpu, _SM120)
    nv_cfg = BlockConfig(block_size=32, num_warps=4)
    for fn in nv_reduce.runners("reduce"):
        fn(nv_cfg)
    assert reduce_launches == [
        (4 * 8 * sq, 4, sq, d, 8, min(32, sk), min(4, max(1, min(32, sk) // 4)))
        for sk in (16, 32)
        for sq in (1, 16)
        for d in (128, 256)
    ]

    amd_reduce = amd_stages.REDUCE.prepare(cpu, _GFX1201)
    assert amd_reduce.spills is not None
    assert nv_reduce.spills is not None
    monkeypatch.setattr(
        engine, "triton_spills", make_fake_triton_spills(expected_include_amd_sgpr=True)
    )
    assert amd_reduce.spills("reduce", wide_cfg) == 0
    monkeypatch.setattr(
        engine, "triton_spills", make_fake_triton_spills(expected_include_amd_sgpr=False)
    )
    assert nv_reduce.spills("reduce", nv_cfg) == 0


def test_trellis_kv_calibration_sparse_union_tail_and_nvidia_encoder_harnesses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise Stage-1 calibration, sparse_union/tail/encoder spill probes, and distinction."""
    cpu = torch.device("cpu")

    # 1. Frozen + tail WaveSchedule calibrators run Stage-1 + _PinnedAttentionBackend on CPU.
    cal_launches: list[str] = []

    class _FakeKernel:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def __getitem__(self, _grid: tuple[int, ...]) -> Any:
            def _launch(*_args: Any, **_kwargs: Any) -> None:
                cal_launches.append(self._tag)

            return _launch

    real_make_be = nv_stages.nv_backend.make_backend

    def _cpu_nv_backend(arch: Any = None) -> Any:
        base = real_make_be(arch)

        class _CpuNvidiaBackend:
            def plan_attention(self, _dev: torch.device, inputs: AttentionInputs) -> Any:
                plan = base.plan(_SM120, inputs, num_sms=170)
                if plan.frozen_pass is not None:
                    plan = replace(
                        plan,
                        frozen_pass=replace(plan.frozen_pass, kernel=_FakeKernel("frozen_stage1")),
                    )
                return plan

        return _CpuNvidiaBackend()

    def _fake_tail_stage(ctx: Any, _tail_rt: Any) -> tuple[torch.Tensor, torch.Tensor]:
        assert ctx.plan.tail_split_k == 1
        assert "launch_pdl" not in ctx.plan.tail_kwargs
        cal_launches.append("tail_stage1")
        return torch.empty((1,), dtype=torch.float32), torch.empty((1,), dtype=torch.float32)

    monkeypatch.setattr(trellis_harness, "device_multiprocessor_count", lambda _d: 170)
    monkeypatch.setattr(trellis_harness, "make_pool", _make_fake_trellis_pool)
    monkeypatch.setattr(
        trellis_harness,
        "run_attn",
        lambda _q, **_kw: (
            cal_launches.append("run_attn") or torch.empty((1,), dtype=torch.bfloat16)
        ),
    )
    monkeypatch.setattr(trellis_harness, "launch_separate_tail_stage", _fake_tail_stage)

    def _fake_measure(fn: Any) -> float:
        fn()
        return 0.5

    nv_frozen = trellis_harness.prepare_frozen_wave_stage(
        cpu,
        _SM120,
        head_dim=128,
        tuning=nv_stages.nv_tuning,
        make_backend=_cpu_nv_backend,
        stage_field="frozen_d128",
    )
    assert nv_frozen.calibrate is not None
    m0_cfg = TileConfig(16, 128, 64, num_warps=2, num_stages=1, maxnreg=168, variant="decode_m0")
    cal_f = nv_frozen.calibrate(("decode_m0", 16, 128), m0_cfg, _fake_measure)
    assert cal_f.k_ref == trellis_harness.FROZEN_CALIB_K
    assert "frozen_stage1" in cal_launches
    assert "run_attn" in cal_launches

    cal_launches.clear()
    nv_tail = nv_stages.TAIL_D128.prepare(cpu, _SM120)
    assert nv_tail.calibrate is not None
    t_cfg = TileConfig(16, 128, 32, num_warps=4, num_stages=2)
    for fn in nv_tail.runners((16, 128)):
        fn(t_cfg)
    assert cal_launches == ["tail_stage1"]
    cal_launches.clear()
    cal_t = nv_tail.calibrate((16, 128), t_cfg, _fake_measure)
    assert cal_t.k_ref == trellis_harness.TAIL_CALIB_K
    assert "tail_stage1" in cal_launches
    assert "run_attn" in cal_launches

    # 2. Tail & sparse_union spill probes scope to own kernels and include per-query 2600 workload.
    spill_counts: list[int] = []

    def _count_spills(
        _kernels: Any, probes: Any, *, include_amd_sgpr: bool = False, **_kw: Any
    ) -> int:
        items = (probes,) if callable(probes) else tuple(probes)
        for p in items:
            p()
        spill_counts.append(len(items))
        return 0

    monkeypatch.setattr(engine, "triton_spills", _count_spills)
    monkeypatch.setattr(trellis_harness, "unaligned_spills", lambda *_a, **_kw: 0)
    assert nv_tail.spills is not None
    assert nv_tail.spills((16, 128), t_cfg) == 0
    su_harness = nv_stages.SPARSE_UNION.prepare(cpu, _SM120)
    assert su_harness.spills is not None
    assert su_harness.spills("sparse_union", BlockConfig(4096, 16)) == 0
    assert su_harness.spills("sparse_union", BlockConfig(8192, 16)) == 0
    assert spill_counts[-2:] == [2, 4]


def test_trellis_kv_nvidia_encoder_distinction_and_tier2_spill_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify NVIDIA encoder distinguishes configs and spill-probes both Tier 2 and Tier 3."""
    cpu = torch.device("cpu")
    enc_seen: list[tuple[int, int, int, bool]] = []

    def _capture_nv_freeze(
        key: torch.Tensor,
        *_args: Any,
        key_bpw: int,
        value_bpw: int,
        backend: Any,
        **_kwargs: Any,
    ) -> None:
        ep = backend.plan_encoder_for_target(
            _SM120,
            bpw=key_bpw,
            head_dim=int(key.shape[-1]),
            total_tokens=int(key.shape[0] * key.shape[1] * key.shape[2]),
            fuse_kv=(key_bpw == value_bpw),
            num_sms=170,
        )
        launch = ep.launch
        enc_seen.append((launch.thr, launch.num_warps, launch.pairs, launch.dbuf))

    monkeypatch.setattr(trellis_harness, "freeze_trellis_kv_pages_dispatch", _capture_nv_freeze)
    monkeypatch.setattr(engine, "triton_spills", make_fake_triton_spills())
    monkeypatch.setattr(nv_stages, "unaligned_spills", lambda *_a, **_kw: 0)
    assert_stage_distinguishes_all_candidates(
        nv_stages.ENCODER, _SM120, enc_seen, shapes=((4,),), device=cpu, expected_count=6
    )
    enc_seen.clear()
    enc_h = nv_stages.ENCODER.prepare(cpu, _SM120)
    assert enc_h.spills is not None
    assert enc_h.spills((4,), BlockConfig(32, 4, 1)) == 0
    assert {pairs for _, _, pairs, _ in enc_seen} == {1, 4}
