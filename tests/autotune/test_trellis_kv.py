"""CPU unit tests for Trellis KV Model C autotune stages, round-trips, and spill probes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._trellis_kv.contracts import AttentionInputs
from scripts.autotune import engine
from scripts.autotune.trellis_kv import amd as amd_stages
from scripts.autotune.trellis_kv import nvidia as nv_stages

from ._helpers import (
    assert_stage_distinguishes_all_candidates,
    assert_stage_roundtrip,
    make_fake_triton_spills,
)


def test_writable_trellis_kv_sparse_union_and_encoder_roundtrip() -> None:
    """Verify writable trellis_kv sparse_union/encoder builders and direct arch resolution."""
    assert (
        engine.resolve_tuning_arch(nv_stages.nv_tuning, AcceleratorTarget("cuda", "sm121"))
        == "sm121"
    )
    with pytest.raises(KeyError, match="Unsupported tuning target"):
        engine.resolve_tuning_arch(nv_stages.nv_tuning, AcceleratorTarget("cuda", "sm90"))

    # Regression: mid-tier Hash winner followed by None/Bitonic must not extrapolate max_ucap // 2
    # past blk_tiers[idx + 1], and d=256 merged tail runs must not pop against split d=128 runs.
    nv_t = nv_stages.nv_tuning
    hash_256 = nv_t.SparseUnionHashConfig(bm=64, max_gq=16, max_ratio=8, max_ucap=5120)
    bitonic = nv_t.SparseUnionBitonicConfig(bm=64, max_gq=16, max_ratio=2, max_pad=8192)
    shared_64 = nv_t.SparseUnionSharedConfig(bm=64, max_gq=32)
    shared_128 = nv_t.SparseUnionSharedConfig(bm=128, max_gq=32)

    def _pick_sparse_union_edge(
        _base: object, shape: tuple[bool, int, int, int, int, int]
    ) -> nv_t.SparseUnionConfig:
        pq, d, gqa, sq, blks, bt = shape
        if pq:
            if blks == 256:
                return hash_256
            if blks == 2048 and bt == 1 and gqa == 16 and d == 256:
                return nv_t.SparseUnionHashConfig(bm=128, max_gq=16, max_ratio=2, max_ucap=5120)
            return bitonic if (gqa == 4 and blks == 512) else None
        if d == 128 and gqa == 4 and sq == 256 and blks == 512 and bt == 1:
            return shared_64
        return shared_128

    rebuilt_su, _ = assert_stage_roundtrip(
        nv_stages.SPARSE_UNION,
        AcceleratorTarget("cuda", "sm120"),
        winner_for_shape=_pick_sparse_union_edge,
    )
    # Diverging bt=1 vs bt=4 at blks=2048 round-trips cleanly via max_tokens without shadowing bt=4.
    assert nv_stages.SPARSE_UNION.prod_cfg is not None
    assert nv_stages.SPARSE_UNION.prod_cfg(
        rebuilt_su, (True, 256, 16, 256, 2048, 1)
    ) == nv_t.SparseUnionHashConfig(bm=128, max_gq=16, max_ratio=2, max_ucap=5120)
    assert nv_stages.SPARSE_UNION.prod_cfg(rebuilt_su, (True, 256, 16, 256, 2048, 4)) is None

    # Regression: bpw=3 medium_1pair (benchmarked at 30 pps) must round-trip when distinct from
    # throughput (max_pps must cover 30 rather than clamping at 24).
    bpw3_med = nv_t.NvidiaEncoderConfig(thr=64, st=4, ctas=8, grps=1, pairs=1, dbuf=False)
    bpw3_tp = nv_t.NvidiaEncoderConfig(thr=64, st=4, ctas=6, grps=1, pairs=4, dbuf=False)

    def _pick_encoder_bpw3(
        base: nv_t.NvidiaArchTuning, shape: tuple[str, int, int]
    ) -> nv_t.NvidiaEncoderConfig:
        tier, bpw, _d = shape
        if bpw == 3 and tier == "medium_1pair":
            return bpw3_med
        if bpw == 3 and tier == "throughput":
            return bpw3_tp
        return nv_stages.ENCODER.prod_cfg(base, shape)  # type: ignore[misc]

    rebuilt_enc, _ = assert_stage_roundtrip(
        nv_stages.ENCODER,
        AcceleratorTarget("cuda", "sm120"),
        winner_for_shape=_pick_encoder_bpw3,
    )
    assert nv_stages.ENCODER.prod_cfg is not None
    assert nv_stages.ENCODER.prod_cfg(rebuilt_enc, ("medium_1pair", 3, 128)) == bpw3_med
    assert nv_stages.ENCODER.prod_cfg(rebuilt_enc, ("throughput", 3, 128)) == bpw3_tp


def test_trellis_kv_vendor_stage_spill_probes_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD quant and NVIDIA PDL epilogue spill probes handle disabled/enabled candidates."""
    cpu = torch.device("cpu")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    sm120 = AcceleratorTarget("cuda", "sm120")

    dummy_pool = SimpleNamespace(
        key_bitstreams=torch.empty((0,), dtype=torch.uint32),
        key_scale=torch.empty((0,), dtype=torch.float32),
        value_bitstreams=torch.empty((0,), dtype=torch.uint32),
        value_scale=torch.empty((0,), dtype=torch.float32),
    )

    # 1. AMD quant spill probe skips last_cta_max_tokens=0 and probes both group sizes for > 0.
    amd_probe_groups: list[int] = []

    def _fake_amd_run_attn(_q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        amd_probe_groups.append(int(kwargs["convrot_group_size"]))
        return torch.empty((1,), dtype=torch.int8)

    monkeypatch.setattr(amd_stages, "make_pool", lambda *_args, **_kwargs: dummy_pool)
    monkeypatch.setattr(amd_stages, "run_attn", _fake_amd_run_attn)
    monkeypatch.setattr(
        engine,
        "triton_spills",
        make_fake_triton_spills(expected_include_amd_sgpr=True),
    )

    quant_harness = amd_stages.QUANT.prepare(cpu, gfx1201)
    assert quant_harness.spills is not None
    assert quant_harness.spills("quant", amd_stages.amd_tuning.AmdQuantTuning(0)) == 0
    assert amd_probe_groups == []
    assert quant_harness.spills("quant", amd_stages.amd_tuning.AmdQuantTuning(4)) == 0
    assert amd_probe_groups == [128, 256]

    # 2. NVIDIA pdl_epilogue spill probe skips False and probes both group sizes for True.
    nv_probe_groups: list[int] = []

    def _fake_nv_run_attn(_q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        nv_probe_groups.append(int(kwargs["convrot_group_size"]))
        return torch.empty((1,), dtype=torch.int8)

    monkeypatch.setattr(nv_stages, "make_pool", lambda *_args, **_kwargs: dummy_pool)
    monkeypatch.setattr(nv_stages, "run_attn", _fake_nv_run_attn)
    monkeypatch.setattr(
        engine,
        "triton_spills",
        make_fake_triton_spills(expected_include_amd_sgpr=False),
    )

    pdl_harness = nv_stages.PDL_EPILOGUE.prepare(cpu, sm120)
    assert pdl_harness.spills is not None
    assert pdl_harness.spills("pdl_epilogue", False) == 0
    assert nv_probe_groups == []
    assert pdl_harness.spills("pdl_epilogue", True) == 0
    assert nv_probe_groups == [128, 256]


def _make_fake_trellis_pool(
    _dev: torch.device,
    d: int,
    num_pages: int,
    *,
    bpw: int = 4,
    kv_heads: int = nv_stages.KV_HEADS,
) -> SimpleNamespace:
    wpb = (bpw * d) // 32
    bs = torch.zeros((1,), dtype=torch.uint32).expand(num_pages, kv_heads, 64, wpb)
    sc = torch.zeros((1,), dtype=torch.float32).expand(num_pages, kv_heads, 64)
    return SimpleNamespace(
        key_bitstreams=bs,
        key_scale=sc,
        value_bitstreams=bs,
        value_scale=sc,
    )


def _plan_trellis_from_run_attn(
    q: torch.Tensor,
    *,
    backend: Any,
    pool: Any,
    pages: tuple[torch.Tensor | None, torch.Tensor | None],
    convrot_group_size: int = 0,
    num_units: int,
    is_amd: bool,
) -> Any:
    pt, np_ = pages
    assert pt is None
    assert np_ is not None
    batch, seq_q, q_heads, head_dim = (int(x) for x in q.shape)
    assert tuple(np_.shape) == (batch,)
    num_pool_pages, kv_heads, page_tokens, _ = (int(x) for x in pool.key_bitstreams.shape)
    is_convrot = convrot_group_size > 0
    use_fused_convrot = is_convrot and (
        (convrot_group_size <= head_dim) or (q_heads * head_dim <= 4096)
    )
    inp = AttentionInputs(
        batch=batch,
        seq_q=seq_q,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_tokens=page_tokens,
        max_pages=num_pool_pages,
        max_blocks=0,
        tail_cap=0,
        has_frozen=True,
        has_tail=False,
        is_sparse=False,
        sparse_per_query=False,
        has_sparse_window=False,
        frozen_left=-1,
        use_fused_convrot=use_fused_convrot,
        needs_rot_buf=use_fused_convrot,
    )
    return backend.plan(inp, num_wgps=num_units) if is_amd else backend.plan(inp, num_sms=num_units)


def test_trellis_kv_nvidia_pdl_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify NVIDIA Trellis KV PDL autotune stages distinguish every active candidate."""
    cpu = torch.device("cpu")
    sm120 = AcceleratorTarget("cuda", "sm120")
    nv_plans: list[tuple[int, Any]] = []

    def _capture_nv_run_attn(q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        plan = _plan_trellis_from_run_attn(
            q,
            backend=kwargs["backend"],
            pool=kwargs["pool"],
            pages=kwargs["pages"],
            convrot_group_size=int(kwargs.get("convrot_group_size", 0)),
            num_units=170,
            is_amd=False,
        )
        nv_plans.append((int(q.shape[0]), plan))
        return torch.empty((1,), dtype=torch.bfloat16)

    monkeypatch.setattr(nv_stages, "make_pool", _make_fake_trellis_pool)
    monkeypatch.setattr(nv_stages, "run_attn", _capture_nv_run_attn)

    # 1. pdl_max_prep_grid_x: every runner stays in decode PDL and straddles every cap.
    prep_cands, _ = engine.expand_coarse_space(
        nv_stages.PDL_MAX_PREP_GRID_X.space, sm120, "pdl_max_prep_grid_x"
    )
    assert len(prep_cands) == 4
    prep_runners = nv_stages.PDL_MAX_PREP_GRID_X.prepare(cpu, sm120).runners("pdl_max_prep_grid_x")
    assert not callable(prep_runners)
    prep_sigs: dict[int, tuple[bool, ...]] = {}
    for cap in prep_cands:
        nv_plans.clear()
        for runner in prep_runners:
            runner(cap)
        fires: list[bool] = []
        for batch, plan in nv_plans:
            assert plan.prep_kwargs.get("pdl_launch_dependents") is True
            prep_grid_x = batch * plan.h_eff_frozen * plan.m_pad
            fires.append(prep_grid_x <= int(plan.prep_kwargs["pdl_max_grid_x"]))
        prep_sigs[cap] = tuple(fires)
    assert prep_sigs == {
        64: (True, False, False, False, False),
        128: (True, True, False, False, False),
        256: (True, True, True, False, False),
        512: (True, True, True, True, False),
    }

    # 2. pdl_max_epilogue_tokens: distinct reduce->quant PDL firing vector per cap.
    assert_stage_distinguishes_all_candidates(
        nv_stages.PDL_MAX_EPILOGUE_TOKENS,
        sm120,
        nv_plans,
        shapes=("pdl_max_epilogue_tokens",),
        device=cpu,
        expected_count=4,
        transform=lambda rows: tuple(
            bool(plan.reduce_kwargs.get("pdl_launch_dependents", False))
            and (plan.total_rows <= int(plan.reduce_kwargs["pdl_max_grid_x"]))
            for _, plan in rows
        ),
    )

    # 3. pdl_epilogue: False vs True differ in reduce/quant PDL kwargs.
    assert_stage_distinguishes_all_candidates(
        nv_stages.PDL_EPILOGUE,
        sm120,
        nv_plans,
        shapes=("pdl_epilogue",),
        device=cpu,
        expected_count=2,
        transform=lambda rows: tuple(
            (
                bool(plan.reduce_kwargs.get("pdl_launch_dependents", False)),
                bool(plan.quant_groups_kwargs.get("pdl_wait", False)),
                bool(plan.quant_stride64_kwargs.get("pdl_wait", False)),
            )
            for _, plan in rows
        ),
    )


def test_trellis_kv_amd_vendor_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD Trellis KV quant and encoder autotune stages distinguish all candidates."""
    cpu = torch.device("cpu")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    amd_plans: list[Any] = []

    def _capture_amd_run_attn(q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        amd_plans.append(
            _plan_trellis_from_run_attn(
                q,
                backend=kwargs["backend"],
                pool=kwargs["pool"],
                pages=kwargs["pages"],
                convrot_group_size=int(kwargs.get("convrot_group_size", 0)),
                num_units=32,
                is_amd=True,
            )
        )
        return torch.empty((1,), dtype=torch.int8)

    monkeypatch.setattr(amd_stages, "make_pool", _make_fake_trellis_pool)
    monkeypatch.setattr(amd_stages, "run_attn", _capture_amd_run_attn)

    assert_stage_distinguishes_all_candidates(
        amd_stages.QUANT,
        gfx1201,
        amd_plans,
        shapes=("quant",),
        device=cpu,
        expected_count=6,
        transform=lambda rows: tuple(bool(plan.use_last_cta_quant) for plan in rows),
    )

    for arch_name, num_wgps in (("gfx1200", 28), ("gfx1201", 32)):
        target = AcceleratorTarget("hip", arch_name)
        enc_plans: list[tuple[int, int]] = []

        def _capture_amd_freeze(
            key: torch.Tensor,
            *_args: Any,
            key_bpw: int,
            value_bpw: int,
            backend: Any,
            _wgps: int = num_wgps,
            _out: list[tuple[int, int]] = enc_plans,
            **_kwargs: Any,
        ) -> None:
            enc_plan = backend.plan_encoder_for_wgps(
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
            expected_count=21,
        )
