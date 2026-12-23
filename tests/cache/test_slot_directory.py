"""Tests for host-less ``SlotDirectory`` and EWMA directory planners."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest
import torch
from _accelerators import (
    forbid_device_probes,
    mock_cuda_target,
    rdna4_available,
    sm80_plus_available,
)
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.cache import (
    ExchangePlan,
    SlotDirectory,
    cache_build_wave_map_,
    cache_plan_fetch_,
    cache_plan_put_,
    cache_plan_waves_,
    slot_directory_storage_specs,
)
from piper_kernels.cache._slot_cache.reference import (
    cache_build_wave_map_reference_,
    cache_plan_fetch_reference_,
    cache_plan_waves_reference_,
)

_HAS_GPU = sm80_plus_available() or rdna4_available()
_GPU = pytest.mark.skipif(
    not _HAS_GPU, reason="requires NVIDIA SM80+ or AMD RDNA4 (gfx1200/gfx1201) GPU"
)


def _int32(values: Sequence[int] | Sequence[Sequence[int]], device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device=device)


def _meta_int32(*shape: int) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.int32, device="meta")


def _expect_error(
    match: str, fn: Callable[[], object], exc: type[BaseException] = ValueError
) -> None:
    with pytest.raises(exc, match=match):
        fn()


def _assert_fetch_plan_parity(actual: ExchangePlan, ref: ExchangePlan) -> None:
    for field in ("slot_ids", "fetch_items", "dst_slots", "num_ops"):
        act_t, ref_t = getattr(actual, field), getattr(ref, field)
        assert act_t is not None
        assert ref_t is not None
        assert torch.equal(act_t, ref_t)
    if actual.evict_items is None:
        assert ref.evict_items is None
    else:
        assert ref.evict_items is not None
        assert torch.equal(actual.evict_items, ref.evict_items)


def _assert_dir_parity(actual: SlotDirectory, ref: SlotDirectory) -> None:
    assert torch.equal(actual.item_to_slot, ref.item_to_slot)
    assert torch.equal(actual.slot_to_item, ref.slot_to_item)
    torch.testing.assert_close(actual.ewma, ref.ewma, rtol=1e-5, atol=1e-5)
    for act_t, ref_t in zip(actual.directory_tensors(), ref.directory_tensors(), strict=True):
        if act_t.is_floating_point():
            torch.testing.assert_close(act_t, ref_t, rtol=1e-5, atol=1e-5)
        else:
            assert torch.equal(act_t, ref_t)


def _empty_dir(
    items: int, res: int, scr: int = 0, dev: torch.device | str = "meta", **kw: Any
) -> SlotDirectory:
    return SlotDirectory.empty(num_items=items, num_resident=res, num_scratch=scr, device=dev, **kw)


def _make_dir_pair(
    items: int, res: int, scr: int, dev: torch.device, **kw: Any
) -> tuple[SlotDirectory, SlotDirectory]:
    return _empty_dir(items, res, scr, dev, **kw), _empty_dir(items, res, scr, dev, **kw)


def _fetch_out_buffers(
    device: torch.device | str, length: int, *, fill: int | None = 0x77
) -> dict[str, torch.Tensor]:
    def _buf(n: int) -> torch.Tensor:
        if fill is None:
            return torch.empty((n,), dtype=torch.int32, device=device)
        return torch.full((n,), fill, dtype=torch.int32, device=device)

    ctrl = _buf(1 + length)
    return {
        "out_num_ops": ctrl[:1],
        "out_fetch_items": ctrl[1:],
        "out_dst_slots": _buf(length),
        "out_evict_items": _buf(length),
    }


def _plan_fetch_pair(
    req: torch.Tensor,
    act: SlotDirectory,
    ref: SlotDirectory,
    *,
    out_len: int | None = None,
    **kw: Any,
) -> tuple[ExchangePlan, ExchangePlan]:
    fp_act = cache_plan_fetch_(req, act, **kw)
    ref_kw = {k: v for k, v in kw.items() if not k.startswith("out_")}
    if out_len is not None:
        ref_kw.update(_fetch_out_buffers(req.device, out_len))
    fp_ref = cache_plan_fetch_reference_(req, ref, **ref_kw)
    _assert_fetch_plan_parity(fp_act, fp_ref)
    _assert_dir_parity(act, ref)
    return fp_act, fp_ref


def _assert_fetch_ref_match(
    req: torch.Tensor,
    act: SlotDirectory,
    ref: SlotDirectory,
    slots_act: torch.Tensor,
    ev_act: torch.Tensor,
    out_len: int,
    **kw: Any,
) -> None:
    fp_r = cache_plan_fetch_reference_(req, ref, **_fetch_out_buffers(req.device, out_len), **kw)
    assert fp_r.slot_ids is not None
    assert fp_r.evict_items is not None
    assert torch.equal(slots_act, fp_r.slot_ids)
    assert torch.equal(ev_act, fp_r.evict_items)
    _assert_dir_parity(act, ref)


# ---------------------------------------------------------------------------
# Pure-CPU / meta / FakeTensorMode contract & validation tests
# ---------------------------------------------------------------------------


def test_slot_directory_specs_meta_and_fake_tracing() -> None:
    """Validate storage_specs, meta multi-tier planners, copy_scores_from_, and FakeTensorMode."""
    base_kw = {"num_items": 64, "num_resident": 16, "num_scratch": 8}
    assert slot_directory_storage_specs(**base_kw) == SlotDirectory.storage_specs(**base_kw)
    ewma_k = ("item_to_slot", "slot_to_item", "scratch_items", "ewma", "ewma_state")
    s3_k = (
        "item_to_slot",
        "slot_to_item",
        "scratch_items",
        "step",
        "s3_state",
        "s3_flags",
        "s3_stamp",
    )
    for policy, keys in (("ewma", ewma_k), ("s3_fifo", s3_k)):
        specs = slot_directory_storage_specs(**base_kw, policy=policy)
        assert (specs.policy, set(specs.tensors)) == (policy, set(keys))

    meta_dir = _empty_dir(32, 8, 4, tier_resident_counts=(3, 5), item_tier=_meta_int32(32))
    assert (meta_dir.device.type, meta_dir.num_tiers, meta_dir.tier_resident_counts) == (
        "meta",
        2,
        (3, 5),
    )

    meta_req = _meta_int32(2, 6)
    sub_kw = {"item_offset": 8, "item_count": 16}
    fp = cache_plan_fetch_(meta_req, meta_dir, max_promote=2, **sub_kw)
    assert isinstance(fp, ExchangePlan)
    for field, shape in (("slot_ids", (2, 6)), ("fetch_items", (6,)), ("dst_slots", (6,))):
        tensor = getattr(fp, field)
        assert tensor is not None
        assert (tensor.shape, tensor.dtype) == (shape, torch.int32)
    assert (fp.evict_items, fp.num_ops.shape) == (None, (1,))

    fp_ev = cache_plan_fetch_(meta_req, meta_dir, max_promote=2, record_evictions=True, **sub_kw)
    assert fp_ev.evict_items is not None
    assert (fp_ev.evict_items.shape, fp_ev.evict_items.dtype) == ((6,), torch.int32)

    wp = cache_plan_waves_(meta_req, meta_dir, **sub_kw)
    assert isinstance(wp, ExchangePlan)
    assert wp.fetch_items is not None
    assert (wp.fetch_items.shape, wp.num_ops.shape) == ((12,), (1,))

    wmap = cache_build_wave_map_(wp, meta_dir, wave=0, double_buffer=True)
    assert (wmap.shape, wmap.dtype) == ((32,), torch.int32)
    meta_dir.copy_scores_from_(_empty_dir(32, 10, 4))
    meta_dir.copy_scores_from_(meta_dir)

    with FakeTensorMode():
        fake_dir = _empty_dir(32, 8, 4, "cuda")
        fake_req = torch.empty((8,), dtype=torch.int32, device="cuda")
        out_kw = _fetch_out_buffers("cuda", 8, fill=None)
        fake_fp = cache_plan_fetch_(fake_req, fake_dir, **out_kw)
        assert fake_fp.slot_ids is not None
        assert fake_fp.slot_ids.shape == (8,)
        for f in ("fetch_items", "evict_items", "num_ops"):
            assert getattr(fake_fp, f) is out_kw[f"out_{f}"]
        wave_out = {k: out_kw[k] for k in ("out_num_ops", "out_fetch_items")}
        fake_wp = cache_plan_waves_(fake_req, fake_dir, **wave_out)
        assert fake_wp.fetch_items is out_kw["out_fetch_items"]
        assert cache_build_wave_map_(fake_wp, fake_dir, wave=1, double_buffer=True).shape == (32,)
        _empty_dir(32, 9, 4, "cuda").copy_scores_from_(fake_dir)


def test_slot_directory_symbolic_max_ops_and_tight_cap() -> None:
    """Validate num_resident-tightened default cap and symbolic max_ops/max_promote tracing."""
    for policy in ("ewma", "s3_fifo"):
        tight_dir = _empty_dir(64, 4, 2, "meta", policy=policy)
        tight_fp = cache_plan_fetch_(_meta_int32(20), tight_dir)
        assert tight_fp.fetch_items is not None
        assert tight_fp.fetch_items.shape == (6,)
        zero_fp = cache_plan_fetch_(_meta_int32(20), tight_dir, max_ops=0)
        assert zero_fp.fetch_items is not None
        assert zero_fp.fetch_items.shape == (0,)

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            sym_ops = shape_env.create_unbacked_symint()
            sym_prom = shape_env.create_unbacked_symint()
            torch._check(sym_ops >= 1)
            torch._check(sym_ops <= 12)
            torch._check(sym_prom >= 0)
            torch._check(sym_prom <= 8)
            s_dir = _empty_dir(64, 8, 4, "cuda", policy=policy)
            s_req = torch.empty((20,), dtype=torch.int32, device="cuda")
            s_buf_f = torch.empty((sym_ops,), dtype=torch.int32, device="cuda")
            s_buf_d = torch.empty((sym_ops,), dtype=torch.int32, device="cuda")
            s_num = torch.empty((1,), dtype=torch.int32, device="cuda")
            s_fp = cache_plan_fetch_(
                s_req,
                s_dir,
                max_promote=sym_prom,  # type: ignore[arg-type]
                max_ops=s_buf_f.shape[0],  # type: ignore[arg-type]
                out_fetch_items=s_buf_f,
                out_dst_slots=s_buf_d,
                out_num_ops=s_num,
            )
            assert s_fp.slot_ids is not None
            assert s_fp.slot_ids.shape == (20,)
            assert s_fp.fetch_items is s_buf_f
            assert s_fp.dst_slots is s_buf_d


def test_slot_directory_meta_validation_and_policy_errors() -> None:
    """Validation rejects bad policies, bounds, capacities, shapes, and score-transfer inputs."""
    ewma32 = _empty_dir(32, 8, 4)
    ewma32_mt = _empty_dir(32, 10, 4, tier_resident_counts=(3, 7), item_tier=[0] * 16 + [1] * 16)
    ewma16, s3_32 = _empty_dir(16, 4, 4), _empty_dir(32, 8, 4, policy="s3_fifo")
    ewma_grad = _empty_dir(32, 8, 4)
    ewma_grad.ewma.requires_grad_(True)
    req2d, req8 = _meta_int32(2, 6), _meta_int32(8)
    wp16 = cache_plan_waves_(req8, ewma16)

    def _bad_empty(match: str, **kw: Any) -> None:
        opts: dict[str, Any] = {"num_items": 16, "num_resident": 6, "device": "meta", **kw}
        _expect_error(match, lambda: SlotDirectory.empty(**opts))

    def _bad_fetch(
        match: str, req: torch.Tensor = req8, d: SlotDirectory = ewma16, **kw: Any
    ) -> None:
        _expect_error(match, lambda: cache_plan_fetch_(req, d, **kw))

    def _bad_waves(
        match: str, req: torch.Tensor = req8, d: SlotDirectory = ewma16, **kw: Any
    ) -> None:
        _expect_error(match, lambda: cache_plan_waves_(req, d, **kw))

    def _bad_wmap(match: str, d: SlotDirectory, **kw: Any) -> None:
        _expect_error(match, lambda: cache_build_wave_map_(wp16, d, wave=0, **kw))

    _expect_error(r"SlotDirectory\.empty", SlotDirectory, TypeError)
    _expect_error(
        "policy must be",
        lambda: slot_directory_storage_specs(num_items=16, num_resident=4, policy="lru"),  # type: ignore[arg-type]
    )
    _bad_empty("CUDA/ROCm GPU or meta", num_resident=4, device="cpu")
    _bad_empty("multi-tier SlotDirectory requires item_tier", tier_resident_counts=(2, 4))
    s3_mt: dict[str, Any] = {"policy": "s3_fifo", "tier_resident_counts": (2, 4)}
    _bad_empty("item_tier is only supported for policy='ewma'", item_tier=_meta_int32(16), **s3_mt)
    _bad_empty("multi-tier SlotDirectory requires policy='ewma'", **s3_mt)

    # Policy-specific operator & property mismatches.
    _expect_error("requires policy='s3_fifo'", lambda: cache_plan_put_(req2d, ewma32))
    _expect_error("only available for policy='ewma'", lambda: s3_32.ewma)
    _expect_error("only supported for policy='ewma'", lambda: s3_32.commit_resident_([0], [0]))
    _bad_waves("requires policy='ewma'", req2d, s3_32)
    _bad_fetch("only supported for policy='ewma'", req2d, s3_32, decay=0.95)
    _bad_fetch("only supported for policy='ewma'", req2d, s3_32, hysteresis=1.05)

    # Planner bounds, capacities, and output shapes.
    m3, m4, m8 = _meta_int32(3), _meta_int32(4), _meta_int32(8)
    _bad_fetch(r"item_offset \+ item_count", item_offset=10, item_count=8)
    _bad_fetch("out_fetch_items length", max_promote=4, out_fetch_items=m3, out_dst_slots=m3)
    _bad_fetch("out_dst_slots must be 1-D int32", out_dst_slots=_meta_int32())
    _bad_fetch(
        "out_evict_items must have shape", out_fetch_items=m8, out_dst_slots=m8, out_evict_items=m4
    )
    _bad_waves(r"item_offset \+ item_count", item_offset=10, item_count=8)
    _bad_waves("out_fetch_items length", out_fetch_items=m4)
    _bad_wmap("num_scratch > 0", _empty_dir(16, 4, 0))
    _bad_wmap("even num_scratch >= 2", _empty_dir(16, 4, 3), double_buffer=True)
    _bad_wmap("must have shape", ewma16, out=m4)

    # copy_scores_from_ type, policy, shape, and autograd validation.
    _expect_error(
        "requires a SlotDirectory",
        lambda: ewma32_mt.copy_scores_from_("not-a-dir"),  # type: ignore[arg-type]
        TypeError,
    )
    for dst, src, match, exc in (
        (s3_32, ewma32, "only supported for policy='ewma'", ValueError),
        (s3_32, s3_32, "only supported for policy='ewma'", ValueError),
        (ewma32_mt, s3_32, "only supported for policy='ewma'", ValueError),
        (ewma32_mt, ewma16, "num_items mismatch", ValueError),
        (ewma32_mt, ewma_grad, "autograd", RuntimeError),
        (ewma_grad, ewma32, "autograd", RuntimeError),
    ):
        _expect_error(match, lambda dst=dst, src=src: dst.copy_scores_from_(src), exc)


# ---------------------------------------------------------------------------
# Live GPU parity, safety, CUDA Graph, and torch.compile tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU
def test_plan_fetch_parity_subrange_evictions_scratch_and_packed_ctrl() -> None:
    """Verify reference parity for fetch planning, evictions, subranges, scratch, and ctrl pack."""
    dev = torch.device("cuda")
    # 4 layers x 16 items = 64 global items; layer 2 is [32, 48).
    init_res = [0, 1, 32, 33, 34, 35, 48, 49]
    act, ref = _make_dir_pair(64, 12, 4, dev, slot_base=10, initial_resident_items=init_res)
    out_kw = _fetch_out_buffers(dev, 16)
    sub_kw: dict[str, Any] = {"item_offset": 32, "item_count": 16}

    # Hits (0, 1 -> 32, 33), misses (6, 7, 8 -> 38, 39, 40), -1 sentinel, and OOB positive IDs.
    req1 = _int32([[0, 1, 6, 7], [8, -1, 16, 25]], dev)
    with capture_triton_launches() as launched:
        fp1, _ = _plan_fetch_pair(
            req1,
            act,
            ref,
            out_len=16,
            max_promote=2,
            decay=0.95,
            hysteresis=1.05,
            **sub_kw,
            **out_kw,
        )
    assert launched == ["slot_cache_directory_plan_fetch_kernel"]
    for field in ("num_ops", "fetch_items", "dst_slots", "evict_items"):
        assert getattr(fp1, field) is out_kw[f"out_{field}"]
    assert fp1.slot_ids is not None
    assert fp1.evict_items is not None
    assert fp1.fetch_items is not None
    assert fp1.dst_slots is not None
    assert torch.all(fp1.evict_items == -1)
    assert fp1.slot_ids[1, 1:].cpu().tolist() == [-1, -1, -1]
    assert float(act.ewma[48].item()) == 0.0
    n1 = int(fp1.num_ops.item())
    assert n1 == 3
    assert torch.all(fp1.fetch_items[n1:] == -1)
    assert torch.all(fp1.dst_slots[n1:] == -1)

    # Step 2: Saturate remaining empty resident slots and force 2 resident evictions.
    ev_kw = {**sub_kw, "max_promote": 4, "hysteresis": 0.0, "record_evictions": True}
    fp2, _ = _plan_fetch_pair(_int32([9, 10, 11, 12, 13, 14], dev), act, ref, **ev_kw)
    assert fp2.evict_items is not None
    assert int((fp2.evict_items >= 0).sum().item()) == 2

    # Step 3: Re-requesting an item sitting in persistent scratch emits 0 misses.
    lo = act.slot_base + act.num_resident
    scr_items = [e - 32 for e in range(32, 48) if lo <= int(act.item_to_slot[e].item()) < lo + 4]
    assert scr_items, "expected at least one item in persistent scratch"
    assert (
        int(_plan_fetch_pair(_int32(scr_items * 4, dev), act, ref, **ev_kw)[0].num_ops.item()) == 0
    )


@pytest.mark.gpu
@_GPU
def test_plan_fetch_multitier_evictions_and_unowned_items_parity() -> None:
    """Multi-tier eviction stays strictly within each item's tier and records exact victims."""
    dev = torch.device("cuda")
    item_tier = [0] * 12 + [1] * 12 + [-1] * 8
    init_res = [0, 1, 2, 3, 12, 13, 14, 15]
    act, ref = _make_dir_pair(
        32,
        8,
        4,
        dev,
        slot_base=4,
        initial_resident_items=init_res,
        tier_resident_counts=(4, 4),
        item_tier=item_tier,
    )
    for d in (act, ref):
        d.item_to_slot[24] = 0

    gen = torch.Generator(device="cpu").manual_seed(739)
    for step in range(12):
        req = torch.randint(-2, 34, (16,), generator=gen, dtype=torch.int32).to(dev)
        rec_ev = (step % 2) == 0
        hyst = 1.05 if rec_ev else 0.5
        fp, _ = _plan_fetch_pair(
            req, act, ref, max_promote=3, decay=0.92, hysteresis=hyst, record_evictions=rec_ev
        )
        assert (fp.evict_items is not None) == rec_ev
        s2i = act.slot_to_item.cpu().tolist()
        assert all(item_tier[x] == 0 for x in s2i[:4] if x >= 0)
        assert all(item_tier[x] == 1 for x in s2i[4:8] if x >= 0)
        assert int(act.item_to_slot[24].item()) == 0
        assert torch.all(act.item_to_slot[25:] == -1)


@pytest.mark.gpu
@_GPU
def test_plan_fetch_and_waves_multi_tile_parity() -> None:
    """Verify multi-tile (>512 requests) parity for both cache_plan_fetch_ and cache_plan_waves_."""
    dev = torch.device("cuda")
    num_items = 1024
    item_tier = [-1 if i % 17 == 0 else (i % 2) for i in range(num_items)]
    init_res = [i for i in range(num_items) if item_tier[i] == 0][:64] + [
        i for i in range(num_items) if item_tier[i] == 1
    ][:64]
    act, ref = _make_dir_pair(
        num_items,
        128,
        16,
        dev,
        initial_resident_items=init_res,
        tier_resident_counts=(64, 64),
        item_tier=item_tier,
    )

    gen = torch.Generator(device="cpu").manual_seed(42)
    req = torch.randint(-4, 520, (1200,), generator=gen, dtype=torch.int32).to(dev)
    _plan_fetch_pair(
        req, act, ref, item_offset=256, item_count=512, max_promote=10, record_evictions=True
    )

    out_m_act = torch.full((600,), 99, dtype=torch.int32, device=dev)
    out_n_act = torch.full((1,), 99, dtype=torch.int32, device=dev)
    wave_kw = {"item_offset": 256, "item_count": 512, "update_stats": True, "decay": 0.98}
    with capture_triton_launches() as launched:
        wp_act = cache_plan_waves_(
            req, act, out_fetch_items=out_m_act, out_num_ops=out_n_act, **wave_kw
        )
    assert launched == ["slot_cache_directory_plan_waves_kernel"]
    ref_m, ref_n = out_m_act.clone().fill_(99), out_n_act.clone().fill_(99)
    wp_ref = cache_plan_waves_reference_(
        req, ref, out_fetch_items=ref_m, out_num_ops=ref_n, **wave_kw
    )
    assert (wp_act.fetch_items is out_m_act, wp_act.num_ops is out_n_act) == (True, True)
    assert wp_ref.fetch_items is not None
    assert torch.equal(wp_act.fetch_items, wp_ref.fetch_items)
    assert torch.equal(wp_act.num_ops, wp_ref.num_ops)
    _assert_dir_parity(act, ref)

    i2s_before = act.item_to_slot.clone()
    wmap_buf = torch.full((num_items,), 77, dtype=torch.int32, device=dev)
    for db in (False, True):
        for wave in (0, 1, 2, 50):
            with capture_triton_launches() as w_launched:
                wm_act = cache_build_wave_map_(wp_act, act, wave, out=wmap_buf, double_buffer=db)
            assert w_launched == ["slot_cache_build_wave_map_kernel"]
            assert wm_act is wmap_buf
            assert torch.equal(
                wm_act, cache_build_wave_map_reference_(wp_ref, ref, wave, double_buffer=db)
            )
    assert torch.equal(act.item_to_slot, i2s_before)


@pytest.mark.gpu
@_GPU
def test_slot_directory_commit_resident_lifecycle_and_sentinels() -> None:
    """commit_resident_ handles evictions, scratch promotions, swaps, cursor, and GPU sentinels."""
    dev = torch.device("cuda")
    d = _empty_dir(24, 4, 4, dev, slot_base=2, initial_resident_items=[0, 1, 2])
    fp = cache_plan_fetch_(_int32([10, 11], dev), d, promote=False)
    assert int(fp.num_ops.item()) == 2
    assert int(d.item_to_slot[10].item()) >= d.slot_base + d.num_resident

    # Evict item 0, promote item 10 from scratch, and fill empty slot 3 with item 12.
    d.commit_resident_([10, 12], [0, 3])
    assert [int(d.item_to_slot[i].item()) for i in (0, 10, 12)] == [-1, 2, 5]
    assert d.slot_to_item.cpu().tolist() == [10, 1, 2, 12]
    scr_items = d.directory_tensors()[2].cpu().tolist()
    assert (10 in scr_items, 11 in scr_items) == (False, True)

    # Resident-to-resident swap via GPU tensors.
    d.commit_resident_(_int32([10, 1], dev), _int32([1, 0], dev))
    assert d.slot_to_item.cpu().tolist() == [1, 10, 2, 12]
    assert [int(d.item_to_slot[i].item()) for i in (1, 10)] == [2, 3]

    # Moving resident item 10 -> slot 2 vacates slot 1 and rewinds empty_cursor for next fetch.
    d.commit_resident_([10], [2])
    assert (d.slot_to_item.cpu().tolist(), int(d.item_to_slot[2].item())) == ([1, -1, 10, 12], -1)
    fp_fill = cache_plan_fetch_(_int32([20], dev), d, max_promote=1, hysteresis=1000.0)
    assert fp_fill.dst_slots is not None
    assert (int(fp_fill.num_ops.item()), int(fp_fill.dst_slots[0].item())) == (1, 1)
    assert d.slot_to_item.cpu().tolist() == [1, 20, 10, 12]

    _expect_error(
        "must not alias", lambda: d.commit_resident_(d.slot_to_item, _int32([0, 1, 2, 3], dev))
    )

    # Invalid/sentinel GPU tensor entries are exact GPU-side no-ops; mixed valid+sentinel updates.
    snap_i2s, snap_s2i = d.item_to_slot.clone(), d.slot_to_item.clone()
    d.commit_resident_(
        torch.tensor([-1, 999, 1 << 35], dtype=torch.int64, device=dev),
        torch.tensor([-1, 999, 0], dtype=torch.int64, device=dev),
    )
    assert torch.equal(d.item_to_slot, snap_i2s)
    assert torch.equal(d.slot_to_item, snap_s2i)

    d.commit_resident_(_int32([21, -1], dev), _int32([0, -1], dev))
    assert d.slot_to_item.cpu().tolist() == [21, 20, 10, 12]
    assert [int(d.item_to_slot[i].item()) for i in (1, 21, 12)] == [-1, 2, 5]

    # Lifecycle resets: clear_scratch_, reset_scores_, reset_.
    d.clear_scratch_()
    assert all(x == -1 for x in d.directory_tensors()[2].cpu().tolist())
    assert [int(d.item_to_slot[i].item()) for i in (11, 20)] == [-1, 3]

    ewma_state = d.directory_tensors()[4]
    cursor_before = int(ewma_state[2].item())
    assert int(ewma_state[0].item()) > 0
    d.reset_scores_()
    assert torch.all(d.ewma == 0)
    assert torch.all(ewma_state[:2] == 0)
    assert (int(ewma_state[2].item()), int(d.item_to_slot[20].item())) == (cursor_before, 3)
    assert torch.all(ewma_state[3:] == 0)

    d.reset_()
    assert torch.all(d.item_to_slot == -1)
    assert torch.all(d.slot_to_item == -1)
    assert torch.all(ewma_state == 0)


@pytest.mark.gpu
@_GPU
def test_directory_opcheck() -> None:
    """Verify torch.library.opcheck across EWMA directory planner custom_ops."""
    dev = torch.device("cuda")
    d = _empty_dir(64, 8, 4, dev, initial_resident_items=list(range(8)))
    bufs = _fetch_out_buffers(dev, 16, fill=0)
    num, miss = bufs["out_num_ops"], bufs["out_fetch_items"]
    dst, ev = bufs["out_dst_slots"], bufs["out_evict_items"]
    req, wmap = _int32([0, 1, 10, 11], dev), torch.zeros((64,), dtype=torch.int32, device=dev)
    ts = d.directory_tensors()

    for ev_arg, max_ops_arg in ((None, ()), (ev, (2,))):
        fetch_tail = (0, 0, 64, True, 2, 0.99, 1.05, *max_ops_arg)
        torch.library.opcheck(
            torch.ops.piper_kernels.cache_plan_fetch_.default,
            (req, *ts, None, None, miss, dst, ev_arg, num, *fetch_tail),
        )
    wave_tail = (d.num_resident, d.slot_base, d.num_tiers, 0, 64, True, 0.99)
    torch.library.opcheck(
        torch.ops.piper_kernels.cache_plan_waves_.default,
        (req, d.item_to_slot, *ts[2:5], None, miss, num, *wave_tail),
    )
    torch.library.opcheck(
        torch.ops.piper_kernels.cache_build_wave_map_.default,
        (miss, num, wmap, d.num_resident, d.num_scratch, 0, 0, True),
    )


@pytest.mark.gpu
@_GPU
def test_directory_torch_compile_fullgraph() -> None:
    """Verify torch.compile(fullgraph=True, dynamic=True) over fetch, wave, and score transfer."""
    dev = torch.device("cuda")
    d_act, d_ref = _make_dir_pair(64, 8, 4, dev, initial_resident_items=list(range(8)))
    sub_kw = {"item_offset": 0, "item_count": 32}
    with torch.inference_mode():
        out_kw = _fetch_out_buffers(dev, 16)
        wmap_buf = torch.full((64,), 0x77, dtype=torch.int32, device=dev)

        def _decode_step(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            fp = cache_plan_fetch_(ids, d_act, max_promote=2, **sub_kw, **out_kw)
            assert fp.slot_ids is not None
            assert fp.evict_items is not None
            return fp.slot_ids, fp.evict_items

        def _wave_step(ids: torch.Tensor) -> torch.Tensor:
            wave_out = {k: out_kw[k] for k in ("out_num_ops", "out_fetch_items")}
            wp = cache_plan_waves_(ids, d_act, **sub_kw, **wave_out)
            return cache_build_wave_map_(wp, d_act, wave=0, out=wmap_buf, double_buffer=True)

        compiled_decode = torch.compile(_decode_step, fullgraph=True, dynamic=True)
        compiled_wave = torch.compile(_wave_step, fullgraph=True, dynamic=True)
        for ids_list in ([0, 1, 12, 13], [2, 12, 14, 15, 16, 17]):
            ids_t = _int32(ids_list, dev)
            slots_act, ev_act = compiled_decode(ids_t)
            _assert_fetch_ref_match(
                ids_t, d_act, d_ref, slots_act, ev_act, 16, max_promote=2, **sub_kw
            )

        ids_w = _int32([0, 20, 21, 22, 23], dev)
        wp_r = cache_plan_waves_reference_(ids_w, d_ref, **sub_kw)
        assert torch.equal(
            compiled_wave(ids_w),
            cache_build_wave_map_reference_(wp_r, d_ref, wave=0, double_buffer=True),
        )
        _assert_dir_parity(d_act, d_ref)

    # Fullgraph score transfer under inference_mode matches reference.
    old_dir = _empty_dir(16, 4, 2, dev, initial_resident_items=[0, 1, 2, 3])
    for _ in range(30):
        cache_plan_fetch_(_int32([0, 1], dev), old_dir, decay=0.95)
    assert int(old_dir.directory_tensors()[4][1].item()) != 0

    new_act, new_ref = _make_dir_pair(16, 6, 2, dev, initial_resident_items=[0, 1, 2, 3, 4, 5])
    tr_kw = {"max_promote": 1, "decay": 0.98, "hysteresis": 1.05}

    def _compiled_transfer(req: torch.Tensor) -> torch.Tensor:
        new_act.copy_scores_from_(old_dir)
        plan = cache_plan_fetch_(req, new_act, **tr_kw)
        assert plan.slot_ids is not None
        return plan.slot_ids

    compiled_transfer = torch.compile(_compiled_transfer, fullgraph=True, dynamic=True)
    req_t = _int32([0, 4, 8], dev)
    with torch.inference_mode():
        out_act = compiled_transfer(req_t)
        new_ref.copy_scores_from_(old_dir)
    fp_ref = cache_plan_fetch_reference_(req_t, new_ref, **tr_kw)
    assert fp_ref.slot_ids is not None
    assert torch.equal(out_act, fp_ref.slot_ids)
    _assert_dir_parity(new_act, new_ref)


@pytest.mark.gpu
@_GPU
def test_directory_cuda_graph_replay() -> None:
    """Verify CUDA Graph capture and replay with changing inputs and zero host syncs."""
    dev = torch.device("cuda")
    d_g, d_gref = _make_dir_pair(32, 6, 4, dev, initial_resident_items=list(range(6)))
    g_req = _int32([0, 1, 8, 9], dev)
    with torch.inference_mode():
        out_kw = _fetch_out_buffers(dev, 8)
        g_out_slots = torch.full((4,), 0x77, dtype=torch.int32, device=dev)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            cache_plan_fetch_(g_req, d_g, max_promote=2, **out_kw)
        torch.cuda.current_stream(dev).wait_stream(s)
        cache_plan_fetch_reference_(g_req, d_gref, max_promote=2, record_evictions=True)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fp_g = cache_plan_fetch_(g_req, d_g, max_promote=2, **out_kw)
            assert fp_g.slot_ids is not None
            g_out_slots.copy_(fp_g.slot_ids)

        for next_ids in ([8, 9, 12, 13], [12, 13, 14, 15], [0, 12, 14, 15]):
            g_req.copy_(_int32(next_ids, dev))
            graph.replay()
            torch.cuda.synchronize()
            _assert_fetch_ref_match(
                g_req, d_g, d_gref, g_out_slots, out_kw["out_evict_items"], 8, max_promote=2
            )


@pytest.mark.gpu
@_GPU
def test_directory_edge_cases_empty_and_oversized_buffers() -> None:
    """Cover empty requests, zero resident/scratch, and oversized output buffers."""
    dev = torch.device("cuda")
    scr_only, scr_ref = _make_dir_pair(16, 0, 4, dev)
    out32 = _fetch_out_buffers(dev, 32, fill=7)
    out_keys = ("out_fetch_items", "out_dst_slots", "out_evict_items")
    fp_empty, _ = _plan_fetch_pair(
        torch.empty((0,), dtype=torch.int32, device=dev), scr_only, scr_ref, out_len=32, **out32
    )
    assert fp_empty.slot_ids is not None
    assert (fp_empty.slot_ids.shape, int(fp_empty.num_ops.item())) == ((0,), 0)
    assert all(bool(torch.all(out32[k] == -1)) for k in out_keys)

    req4 = _int32([1, 2, 3, 4], dev)
    out64 = _fetch_out_buffers(dev, 64, fill=99)
    out64_no_num = {k: out64[k] for k in out_keys}
    fp_zero = cache_plan_fetch_(req4, scr_only, item_offset=4, item_count=0, **out64_no_num)
    assert fp_zero.slot_ids is not None
    assert (bool(torch.all(fp_zero.slot_ids == -1)), int(fp_zero.num_ops.item())) == (True, 0)
    assert all(bool(torch.all(out64[k] == -1)) for k in out_keys)

    wp_over = cache_plan_waves_(
        req4, scr_only, out_fetch_items=out64["out_fetch_items"], out_num_ops=out32["out_num_ops"]
    )
    assert wp_over.fetch_items is not None
    assert (int(wp_over.num_ops.item()), wp_over.fetch_items[:4].cpu().tolist()) == (
        4,
        [1, 2, 3, 4],
    )
    assert torch.all(wp_over.fetch_items[4:] == -1)

    res_only, res_ref = _make_dir_pair(16, 4, 0, dev, initial_resident_items=[0, 1, 2, 3])
    assert int(_plan_fetch_pair(req4, res_only, res_ref, promote=False)[0].num_ops.item()) == 0


@pytest.mark.gpu
@_GPU
def test_directory_gpu_safety_and_copy_scores_guards() -> None:
    """Aliasing, device mismatch, autograd, and mutability guards fail without partial mutation."""
    dev = torch.device("cuda:0")
    req4 = _int32([1, 2, 3, 4], dev)
    res_only = _empty_dir(16, 4, 0, dev, initial_resident_items=[0, 1, 2, 3])
    res_only.ewma.fill_(3.25)
    snaps = [t.clone() for t in res_only.directory_tensors()]
    s4 = torch.zeros((4,), dtype=torch.int32, device=dev)

    for kw in (
        {"out_fetch_items": res_only.item_to_slot[:4], "out_dst_slots": s4},
        {"out_fetch_items": s4, "out_dst_slots": s4, "out_evict_items": res_only.slot_to_item},
    ):
        _expect_error("must not alias", lambda kw=kw: cache_plan_fetch_(req4, res_only, **kw))

    ewma_i32 = res_only.ewma.view(torch.int32)
    state_i32 = res_only.directory_tensors()[4].view(torch.int32)
    for kw in (
        {"update_stats": False, "out_fetch_items": ewma_i32[:4]},
        {"update_stats": False, "out_num_ops": state_i32[:1]},
        {"out_fetch_items": res_only.slot_to_item},
        {"out_num_ops": res_only.slot_to_item[:1]},
    ):
        _expect_error("must not alias", lambda kw=kw: cache_plan_waves_(req4, res_only, **kw))
    assert all(torch.equal(c, b) for c, b in zip(res_only.directory_tensors(), snaps, strict=True))

    w_dir = _empty_dir(16, 4, 4, dev, initial_resident_items=[0, 1, 2, 3])
    w_dir.ewma.fill_(2.5)
    wp_guard = cache_plan_waves_(req4, w_dir, update_stats=False)
    snap_w = (w_dir.item_to_slot.clone(), w_dir.ewma.clone())
    for bad_out in (w_dir.item_to_slot, w_dir.ewma.view(torch.int32)):
        _expect_error(
            "must not alias",
            lambda o=bad_out: cache_build_wave_map_(wp_guard, w_dir, wave=0, out=o),
        )
    assert torch.equal(w_dir.item_to_slot, snap_w[0])
    assert torch.equal(w_dir.ewma, snap_w[1])

    names = ("item_to_slot", "slot_to_item", "scratch_items", "ewma", "ewma_state")
    bad_ts = dict(zip(names, res_only.directory_tensors(), strict=True))
    bad_ts["ewma"] = res_only.ewma.clone().requires_grad_(True)
    _expect_error(
        "autograd",
        lambda: SlotDirectory.from_tensors(tensors=bad_ts, num_items=16, num_resident=4),
        RuntimeError,
    )

    # copy_scores_from_ device, aliasing, autograd, and inference-mode mutability guards.
    specs_d = slot_directory_storage_specs(num_items=8, num_resident=2, num_scratch=1)
    st_len = specs_d.tensors["ewma_state"][0][0]

    def _from_ov(*, item_tier: torch.Tensor | None = None, **ov: torch.Tensor) -> SlotDirectory:
        ts = {
            k: ov.get(k, torch.zeros(sh, dtype=dt, device=dev))
            for k, (sh, dt) in specs_d.tensors.items()
        }
        return SlotDirectory.from_tensors(
            tensors=ts, num_items=8, num_resident=2, num_scratch=1, item_tier=item_tier
        )

    _expect_error("device mismatch", lambda: _from_ov().copy_scores_from_(_empty_dir(8, 2, 1)))
    si64 = torch.zeros((64,), dtype=torch.int64, device=dev)
    sf32 = torch.zeros((32,), dtype=torch.float32, device=dev)
    for dst_ov, src_ov in (
        ({"ewma_state": si64[:st_len]}, {"ewma_state": si64[1 : 1 + st_len]}),
        ({"ewma": sf32[:8]}, {"ewma": sf32[1:9]}),
        ({"ewma": sf32[:8]}, {"ewma": sf32[:8]}),
        ({"ewma": si64.view(torch.float32)[:8]}, {"ewma_state": si64[:st_len]}),
        ({"ewma": sf32[:8]}, {"item_to_slot": sf32[:8].view(torch.int32)}),
        ({"ewma": sf32[:8]}, {"item_tier": sf32[:8].view(torch.int32)}),
    ):
        dst_d, src_d = _from_ov(**dst_ov), _from_ov(**src_ov)
        dst_d.ewma.fill_(3.0)
        src_d.directory_tensors()[4][1] = 1234
        snap_e, snap_s = dst_d.ewma.clone(), dst_d.directory_tensors()[4].clone()
        _expect_error("must not alias", lambda d=dst_d, s=src_d: d.copy_scores_from_(s))
        assert torch.equal(dst_d.ewma, snap_e)
        assert torch.equal(dst_d.directory_tensors()[4], snap_s)

    grad_src, grad_dst = _make_dir_pair(8, 2, 1, dev)
    grad_src.ewma.fill_(5.0).requires_grad_(True)
    _expect_error("autograd", lambda: grad_dst.copy_scores_from_(grad_src), RuntimeError)
    assert not grad_dst.ewma.requires_grad
    assert torch.all(grad_dst.ewma == 0.0)

    with torch.inference_mode():
        inf_dst = _empty_dir(8, 2, 1, dev)
    norm_src = _empty_dir(8, 2, 1, dev)
    norm_src.ewma.fill_(4.0)
    _expect_error(
        "Cannot mutate inference", lambda: inf_dst.copy_scores_from_(norm_src), RuntimeError
    )
    assert torch.all(inf_dst.ewma == 0.0)


@pytest.mark.gpu
@_GPU
def test_directory_ewma_renorm_sampled_large_tier_and_int64_bounds() -> None:
    """Cover EWMA inverse-scale renorm (>2^24), large-tier sampling (>32), and int64 non-wrap."""
    dev = torch.device("cuda")
    act, ref = _make_dir_pair(32, 8, 4, dev, initial_resident_items=list(range(8)))
    for step in range(12):
        req = torch.tensor(
            [step % 8, 8 + (step % 16), 1 << 32, -(1 << 33)], dtype=torch.int64, device=dev
        )
        fp, _ = _plan_fetch_pair(
            req, act, ref, max_promote=2, decay=0.1, hysteresis=0.5, record_evictions=True
        )
        assert fp.slot_ids is not None
        assert fp.slot_ids[2:].cpu().tolist() == [-1, -1]

    big_a, big_r = _make_dir_pair(128, 48, 4, dev, initial_resident_items=list(range(48)))
    req_big = _int32([*range(40), 50, 51, 52, 53], dev)
    for _ in range(4):
        _plan_fetch_pair(
            req_big, big_a, big_r, max_promote=3, decay=0.95, hysteresis=0.0, record_evictions=True
        )


@pytest.mark.gpu
@_GPU
def test_gpu_slot_directory_copy_scores_from_rebalance_continuity() -> None:
    """Verify EWMA score + scale continuity across multi-tier rebalancing."""
    dev = torch.device("cuda:0")
    item_tier = _int32([0] * 16 + [1] * 16, dev)
    old_kw = {"initial_resident_items": [0, 1, 2, 3, 16, 17], "tier_resident_counts": (4, 2)}
    old_dir = _empty_dir(32, 6, 4, dev, item_tier=item_tier, **old_kw)
    # Warm 350 steps (inv_sc >> 1000) so tier 1 experts [16..20] are hot and [24..31] stay cold.
    hot_req = _int32([0, 1, 16, 17, 18, 19, 20], dev)
    for _ in range(350):
        cache_plan_fetch_(hot_req, old_dir, max_promote=2, decay=0.98, hysteresis=1.05)

    # Rebuild with shifted tier_resident_counts (4, 2) -> (2, 5) and new total num_resident=7.
    new_kw = {"initial_resident_items": [0, 1, 16, 17, 18, 19, 20], "tier_resident_counts": (2, 5)}
    new_dir = _empty_dir(32, 7, 4, dev, item_tier=item_tier, **new_kw)
    snap_i2s, snap_s2i = new_dir.item_to_slot.clone(), new_dir.slot_to_item.clone()
    snap_state = new_dir.directory_tensors()[4].clone()

    new_dir.copy_scores_from_(old_dir)
    assert torch.equal(new_dir.ewma, old_dir.ewma)
    assert torch.equal(new_dir.item_to_slot, snap_i2s)
    assert torch.equal(new_dir.slot_to_item, snap_s2i)
    new_state = new_dir.directory_tensors()[4]
    assert (int(new_state[0].item()), int(new_state[1].item())) == (
        0,
        int(old_dir.directory_tensors()[4][1].item()),
    )
    assert torch.equal(new_state[2:], snap_state[2:])

    # 1-hit cold miss must NOT evict freshly rebalanced hot tier-1 experts (spills to scratch).
    rebal_kw = {"decay": 0.98, "hysteresis": 1.05, "record_evictions": True}
    fp_cold = cache_plan_fetch_(_int32([25], dev), new_dir, max_promote=2, **rebal_kw)
    assert fp_cold.evict_items is not None
    assert fp_cold.dst_slots is not None
    assert (int(fp_cold.num_ops.item()), int(fp_cold.evict_items[0].item())) == (1, -1)
    assert int(fp_cold.dst_slots[0].item()) >= new_dir.num_resident  # scratch slot, not resident
    assert torch.equal(new_dir.slot_to_item, snap_s2i)

    # New hot offloaded item accumulates hits at the SAME scale and promotes after overtaking.
    warm_item = _int32([26], dev)
    for _ in range(50):
        cache_plan_fetch_(warm_item, new_dir, max_promote=1, decay=0.98, hysteresis=1.05)
    new_dir.clear_scratch_()
    fp_prom = cache_plan_fetch_(warm_item, new_dir, max_promote=1, **rebal_kw)
    assert fp_prom.dst_slots is not None
    assert fp_prom.evict_items is not None
    assert int(fp_prom.num_ops.item()) == 1
    assert 2 <= int(fp_prom.dst_slots[0].item()) < new_dir.num_resident  # promoted into tier 1
    assert int(fp_prom.evict_items[0].item()) >= 16


def test_slot_directory_invalidate_meta_fake_and_validation() -> None:
    """Validate invalidate_() on meta/FakeTensorMode and reject invalid inputs before mutation."""
    for policy in ("ewma", "s3_fifo"):
        meta_dir = _empty_dir(16, 6, 2, "meta", policy=policy)
        meta_dir.invalidate_([])
        meta_dir.invalidate_([0, 3, 3, 15])
        meta_dir.invalidate_(_meta_int32(0))
        meta_dir.invalidate_(torch.empty((4,), dtype=torch.int64, device="meta"))

        _expect_error(
            "1-D int tensor or sequence of ints",
            lambda d=meta_dir: d.invalidate_("01"),  # type: ignore[arg-type]
            TypeError,
        )
        _expect_error("must be an integer", lambda d=meta_dir: d.invalidate_([True]), TypeError)
        _expect_error(r"out of \[0, 16\)", lambda d=meta_dir: d.invalidate_([-1]))
        _expect_error(r"out of \[0, 16\)", lambda d=meta_dir: d.invalidate_([16]))
        _expect_error("must be 1-D", lambda d=meta_dir: d.invalidate_(_meta_int32(2, 2)))
        _expect_error(
            "int32 or int64",
            lambda d=meta_dir: d.invalidate_(torch.empty((2,), dtype=torch.float32, device="meta")),
        )
        _expect_error(
            "must be on meta",
            lambda d=meta_dir: d.invalidate_(torch.tensor([0], dtype=torch.int32, device="cpu")),
        )

        with FakeTensorMode():
            f_dir = _empty_dir(16, 6, 2, "cuda:0", policy=policy)
            f_dir.invalidate_([])
            f_dir.invalidate_([1, 1, 4])
            f_dir.invalidate_(torch.empty((3,), dtype=torch.int32, device="cuda:0"))
            f_dir.invalidate_(torch.empty((0,), dtype=torch.int64, device="cuda:0"))


@pytest.mark.gpu
@_GPU
def test_gpu_ewma_invalidate_reclamation_and_multitier_parity() -> None:
    """Verify EWMA invalidate_() clears resident/scratch, lowers empty_cursor, and zeros scores."""
    dev = torch.device("cuda:0")
    act, ref = _make_dir_pair(
        24,
        6,
        3,
        dev,
        slot_base=4,
        initial_resident_items=[0, 1, 2, 12, 13, 14],
        tier_resident_counts=(3, 3),
        item_tier=[0] * 12 + [1] * 12,
    )
    for _ in range(3):
        req = _int32([0, 1, 2, 12, 13, 14], dev)
        cache_plan_fetch_(req, act, decay=0.95)
        cache_plan_fetch_reference_(req, ref, decay=0.95)
    req_scr = _int32([6, 7], dev)
    cache_plan_fetch_(req_scr, act, promote=False)
    cache_plan_fetch_reference_(req_scr, ref, promote=False)
    assert float(act.ewma[1].item()) > 0.0
    assert float(act.ewma[13].item()) > 0.0
    assert int(act.directory_tensors()[4][2].item()) == 6

    snap = [t.clone() for t in act.directory_tensors()]
    act.invalidate_(torch.tensor([-1, 24, 1 << 35], dtype=torch.int64, device=dev))
    for cur, before in zip(act.directory_tensors(), snap, strict=True):
        assert torch.equal(cur, before)

    inv_ids = torch.tensor([1, 13, 6, 1, 20, -1, 999], dtype=torch.int64, device=dev)
    act.invalidate_(inv_ids)
    ref.invalidate_([1, 13, 6, 20])
    _assert_dir_parity(act, ref)

    assert int(act.item_to_slot[1].item()) == -1
    assert int(act.item_to_slot[13].item()) == -1
    assert int(act.item_to_slot[6].item()) == -1
    assert int(act.item_to_slot[7].item()) >= act.slot_base + act.num_resident
    assert act.slot_to_item.cpu().tolist() == [0, -1, 2, 12, -1, 14]
    assert float(act.ewma[1].item()) == 0.0
    assert float(act.ewma[13].item()) == 0.0
    assert float(act.ewma[6].item()) == 0.0
    assert float(act.ewma[0].item()) > 0.0
    assert int(act.directory_tensors()[4][2].item()) == 1

    req_refill = _int32([8, 18], dev)
    fp_act = cache_plan_fetch_(
        req_refill, act, max_promote=2, hysteresis=1e6, record_evictions=True
    )
    fp_ref = cache_plan_fetch_reference_(
        req_refill, ref, max_promote=2, hysteresis=1e6, record_evictions=True
    )
    _assert_fetch_plan_parity(fp_act, fp_ref)
    _assert_dir_parity(act, ref)
    assert fp_act.evict_items is not None
    assert fp_act.dst_slots is not None
    assert torch.all(fp_act.evict_items == -1)
    assert sorted(fp_act.dst_slots.cpu().tolist()) == [1, 4]


@pytest.mark.gpu
@_GPU
def test_gpu_ewma_invalidate_slot_base_and_guards() -> None:
    """Verify EWMA invalidate_() isolates slot_base and rejects aliasing, autograd, immutability."""
    dev = torch.device("cuda:0")
    shared_i2s = torch.full((16,), -1, dtype=torch.int32, device=dev)
    dir_a = _empty_dir(
        16, 4, 2, dev, slot_base=0, item_to_slot=shared_i2s, initial_resident_items=[0, 1]
    )
    dir_b = _empty_dir(
        16, 4, 2, dev, slot_base=6, item_to_slot=shared_i2s, initial_resident_items=[8, 9]
    )
    dir_a.invalidate_([0, 8])
    assert int(shared_i2s[0].item()) == -1
    assert int(shared_i2s[8].item()) == 6
    assert dir_b.slot_to_item[0].item() == 8

    snap_a = [t.clone() for t in dir_a.directory_tensors()]
    for aliased in (dir_a.slot_to_item, dir_a.slot_to_item[::2], dir_a.item_to_slot[:4]):
        _expect_error("must not alias", lambda a=aliased: dir_a.invalidate_(a))
    _expect_error(
        "must not alias",
        lambda: dir_a.commit_resident_(dir_a.slot_to_item[::2], _int32([0, 1], dev)),
    )
    for cur, before in zip(dir_a.directory_tensors(), snap_a, strict=True):
        assert torch.equal(cur, before)

    grad_d = _empty_dir(8, 2, 1, dev, initial_resident_items=[0])
    grad_d.ewma.requires_grad_(True)
    _expect_error("autograd", lambda: grad_d.invalidate_([0]), RuntimeError)
    assert int(grad_d.item_to_slot[0].item()) == 0

    with torch.inference_mode():
        inf_d = _empty_dir(8, 2, 1, dev, initial_resident_items=[0])
    _expect_error("Cannot mutate inference", lambda: inf_d.invalidate_([0]), RuntimeError)
    assert int(inf_d.item_to_slot[0].item()) == 0


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize(("num_resident", "num_scratch"), [(0, 3), (4, 0)])
def test_gpu_ewma_invalidate_edge_capacities(num_resident: int, num_scratch: int) -> None:
    """Verify EWMA invalidate_() handles num_resident==0 and num_scratch==0 cleanly."""
    dev = torch.device("cuda:0")
    act, ref = _make_dir_pair(
        12,
        num_resident,
        num_scratch,
        dev,
        initial_resident_items=list(range(num_resident)) if num_resident > 0 else None,
    )
    req = _int32([0, 1, 2], dev)
    cache_plan_fetch_(req, act, max_promote=num_resident)
    cache_plan_fetch_reference_(req, ref, max_promote=num_resident)
    act.invalidate_(_int32([0, 2, -1], dev))
    ref.invalidate_([0, 2])
    _assert_dir_parity(act, ref)
    assert int(act.item_to_slot[0].item()) == -1
    assert int(act.item_to_slot[2].item()) == -1
    assert float(act.ewma[0].item()) == 0.0
    assert float(act.ewma[1].item()) > 0.0


@pytest.mark.gpu
@_GPU
def test_gpu_ewma_invalidate_compile_parity() -> None:
    """Verify torch.compile(fullgraph=True, dynamic=True) parity for EWMA invalidate_()."""
    dev = torch.device("cuda:0")
    act, ref = _make_dir_pair(24, 6, 2, dev, initial_resident_items=[0, 1, 2, 3, 4, 5])
    for _ in range(3):
        warm = _int32([0, 1, 2, 3, 4, 5], dev)
        cache_plan_fetch_(warm, act, decay=0.95)
        cache_plan_fetch_reference_(warm, ref, decay=0.95)

    @torch.compile(fullgraph=True, dynamic=True)
    def inv_and_fetch(inv_ids: torch.Tensor, req_ids: torch.Tensor) -> torch.Tensor:
        act.invalidate_(inv_ids)
        fp = cache_plan_fetch_(req_ids, act, max_promote=4, hysteresis=1e6, record_evictions=True)
        assert fp.evict_items is not None
        return fp.evict_items

    with torch.inference_mode():
        for inv_l, req_l in (([1, 4, -1], [10, 11]), ([0, 2, 5], [12, 13, 14])):
            inv_t, req_t = _int32(inv_l, dev), _int32(req_l, dev)
            ev_act = inv_and_fetch(inv_t, req_t)
            ref.invalidate_(inv_t)
            fp_ref = cache_plan_fetch_reference_(
                req_t, ref, max_promote=4, hysteresis=1e6, record_evictions=True
            )
            assert fp_ref.evict_items is not None
            assert torch.equal(ev_act, fp_ref.evict_items)
            assert torch.all(ev_act == -1)
            _assert_dir_parity(act, ref)


def test_slot_directory_mixed_cuda_meta_rejects_without_device_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed cuda+meta tensors in SlotDirectory / cache_plan_fetch_ reject without GPU probes."""
    fake_mode = FakeTensorMode()
    probe = forbid_device_probes(monkeypatch)
    _expect_error(
        "must be on cuda:0, got meta",
        lambda: SlotDirectory.empty(
            num_items=16,
            num_resident=4,
            device="cuda:0",
            tier_resident_counts=(2, 2),
            item_tier=_meta_int32(16),
        ),
    )

    with fake_mode:
        fake_dir = _empty_dir(16, 4, 2, "cuda:0")
        meta_dir = _empty_dir(16, 4, 2, "meta")
        specs = slot_directory_storage_specs(num_items=16, num_resident=4, num_scratch=2)
        mixed_ts = {
            k: torch.empty(sh, dtype=dt, device="meta" if k == "slot_to_item" else "cuda:0")
            for k, (sh, dt) in specs.tensors.items()
        }
        _expect_error(
            "must be on cuda:0, got meta",
            lambda: SlotDirectory.from_tensors(
                tensors=mixed_ts, num_items=16, num_resident=4, num_scratch=2
            ),
        )
        _expect_error(
            "must be on cuda:0, got meta",
            lambda: cache_plan_fetch_(_meta_int32(4), fake_dir),
        )
        _expect_error(
            "must be on meta, got cuda:0",
            lambda: cache_plan_fetch_(
                torch.empty((4,), dtype=torch.int32, device="cuda:0"), meta_dir
            ),
        )
    probe.assert_not_called()


@pytest.mark.gpu
@_GPU
def test_slot_directory_planners_unsupported_gpu_preserve_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All SlotDirectory in-place planners reject sm75 before bumping ._version or mutating."""
    dev = torch.device("cuda")
    ewma_dir = _empty_dir(16, 4, 2, dev, initial_resident_items=[0, 1])
    s3_dir = _empty_dir(16, 4, 2, dev, policy="s3_fifo", initial_resident_items=[0, 1])
    req_ne, req_e = _int32([0, 5, 6], dev), torch.zeros((0,), dtype=torch.int32, device=dev)

    def _buf(n: int) -> torch.Tensor:
        return torch.full((n,), 0x77, dtype=torch.int32, device=dev)

    fetch_out = _fetch_out_buffers(dev, 4, fill=0x77)
    put_out = {
        "out_src_indices": _buf(4),
        "out_dst_slots": _buf(4),
        "out_evict_items": _buf(4),
        "out_num_ops": _buf(1),
    }
    wave_out = {"out_fetch_items": _buf(4), "out_num_ops": _buf(1)}
    wmap_out = _buf(16)
    wp_ne = ExchangePlan(num_ops=_int32([2], dev), fetch_items=_int32([5, 6], dev))
    wp_e = ExchangePlan(
        num_ops=_int32([0], dev), fetch_items=torch.zeros((0,), dtype=torch.int32, device=dev)
    )
    watched = (
        *ewma_dir.directory_tensors(),
        *s3_dir.directory_tensors(),
        *fetch_out.values(),
        *put_out.values(),
        *wave_out.values(),
        wmap_out,
    )
    versions = [t._version for t in watched]
    snaps = [t.clone() for t in watched]

    mock_cuda_target(monkeypatch, (7, 5))
    calls: tuple[Callable[[], object], ...] = (
        *(lambda r=r: cache_plan_fetch_(r, ewma_dir, **fetch_out) for r in (req_ne, req_e)),
        *(lambda r=r: cache_plan_fetch_(r, s3_dir, **fetch_out) for r in (req_ne, req_e)),
        *(lambda r=r: cache_plan_put_(r, s3_dir, **put_out) for r in (req_ne, req_e)),
        *(lambda r=r: cache_plan_waves_(r, ewma_dir, **wave_out) for r in (req_ne, req_e)),
        *(
            lambda wp=wp: cache_build_wave_map_(wp, ewma_dir, wave=0, out=wmap_out)
            for wp in (wp_ne, wp_e)
        ),
    )
    for fn in calls:
        _expect_error("unsupported accelerator", fn)
        with torch.inference_mode():
            _expect_error("unsupported accelerator", fn)
        assert [t._version for t in watched] == versions
        for t, snap in zip(watched, snaps, strict=True):
            assert torch.equal(t, snap)

    probe = forbid_device_probes(monkeypatch)
    meta_wp = ExchangePlan(num_ops=_meta_int32(1), fetch_items=_meta_int32(2))
    mixed_calls: tuple[tuple[str, Callable[[], object]], ...] = (
        (
            f"requested_ids must be on {ewma_dir.device}, got meta",
            lambda: cache_plan_fetch_(_meta_int32(4), ewma_dir, **fetch_out),
        ),
        (
            f"requested_ids must be on {s3_dir.device}, got meta",
            lambda: cache_plan_fetch_(_meta_int32(4), s3_dir, **fetch_out),
        ),
        (
            f"item_ids must be on {s3_dir.device}, got meta",
            lambda: cache_plan_put_(_meta_int32(4), s3_dir, **put_out),
        ),
        (
            f"requested_ids must be on {ewma_dir.device}, got meta",
            lambda: cache_plan_waves_(_meta_int32(4), ewma_dir, **wave_out),
        ),
        (
            f"fetch_items must be on {ewma_dir.device}, got meta",
            lambda: cache_build_wave_map_(meta_wp, ewma_dir, wave=0, out=wmap_out),
        ),
    )
    for pattern, fn in mixed_calls:
        _expect_error(pattern, fn)
        with torch.inference_mode():
            _expect_error(pattern, fn)
        assert [t._version for t in watched] == versions
        for t, snap in zip(watched, snaps, strict=True):
            assert torch.equal(t, snap)
    # Direct custom_op omitting defaulted double_buffer also prevalidates above ADInplaceOrView.
    _expect_error(
        f"fetch_items must be on {wmap_out.device}, got meta",
        lambda: torch.ops.piper_kernels.cache_build_wave_map_.default(
            _meta_int32(2), _meta_int32(1), wmap_out, 4, 2, 0, 0
        ),
    )
    assert [t._version for t in watched] == versions
    probe.assert_not_called()

    monkeypatch.undo()
    with torch.inference_mode():
        _expect_error(
            "fetch_items must be a torch.Tensor",
            lambda: cache_build_wave_map_(
                ExchangePlan(num_ops=_int32([1], dev), fetch_items="bad"),  # type: ignore[arg-type]
                ewma_dir,
                wave=0,
                out=wmap_out,
            ),
            exc=TypeError,
        )
    assert [t._version for t in watched] == versions
    for t, snap in zip(watched, snaps, strict=True):
        assert torch.equal(t, snap)


@pytest.mark.gpu
@_GPU
def test_gpu_ewma_fetch_max_ops_parity_and_compile() -> None:
    """Verify max_ops caps EWMA promotions+scratch (including multi-tile and max_ops=0)."""
    dev = torch.device("cuda:0")
    gd = _empty_dir(1024, 32, 16, dev, initial_resident_items=list(range(32)))
    rd = _empty_dir(1024, 32, 16, dev, initial_resident_items=list(range(32)))

    _expect_error("max_ops", lambda: cache_plan_fetch_(_int32([0, 1], dev), gd, max_ops=-1))
    _expect_error(
        "max_ops",
        lambda: cache_plan_fetch_(_int32([0, 1], dev), gd, max_ops=False),  # type: ignore[arg-type]
        exc=TypeError,
    )

    # 1. max_ops=0 updates EWMA scores on all owned items but emits 0 ops and leaves misses -1.
    req0 = _int32([0, 1, 50, 50, 51, 52], dev)
    fp0 = cache_plan_fetch_(req0, gd, max_ops=0, record_evictions=True)
    ref0 = cache_plan_fetch_reference_(req0, rd, max_ops=0, record_evictions=True)
    _assert_fetch_plan_parity(fp0, ref0)
    _assert_dir_parity(gd, rd)
    assert fp0.fetch_items is not None
    assert (fp0.fetch_items.shape, int(fp0.num_ops.item())) == ((0,), 0)
    assert int(gd.item_to_slot[50].item()) == -1

    # 2. Multi-tile (>512) duplicate-heavy request capped at max_ops=12 with reusable [12] buffers.
    # Item 50 has higher EWMA from step 1, verifying EWMA still ranks globally before capping.
    req_mt = torch.cat(
        (
            torch.arange(0, 16, dtype=torch.int32, device=dev),
            torch.arange(50, 90, dtype=torch.int32, device=dev),
            torch.arange(0, 16, dtype=torch.int32, device=dev).repeat(40),
        )
    )
    buf12 = _fetch_out_buffers(dev, 12, fill=99)
    fp_mt = cache_plan_fetch_(req_mt, gd, max_promote=8, max_ops=12, **buf12)
    ref_mt = cache_plan_fetch_reference_(
        req_mt, rd, max_promote=8, max_ops=12, record_evictions=True
    )
    assert int(fp_mt.num_ops.item()) == 12
    _assert_fetch_plan_parity(fp_mt, ref_mt)
    _assert_dir_parity(gd, rd)

    # 2b. >512 unique misses (pre_sorted=False EWMA fallback path) capped at max_ops=12.
    req_unsorted = torch.arange(100, 700, dtype=torch.int32, device=dev)
    fp_us = cache_plan_fetch_(req_unsorted, gd, max_promote=8, max_ops=12, **buf12)
    ref_us = cache_plan_fetch_reference_(
        req_unsorted, rd, max_promote=8, max_ops=12, record_evictions=True
    )
    assert int(fp_us.num_ops.item()) == 12
    _assert_fetch_plan_parity(fp_us, ref_us)
    _assert_dir_parity(gd, rd)

    # 3. Oversized buffer (len=20 > max_ops=6) pads [6:20] with -1 and compiles fullgraph/dynamic.
    with torch.inference_mode():
        buf20 = _fetch_out_buffers(dev, 20, fill=88)

        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_ewma(req_ids: torch.Tensor) -> torch.Tensor:
            out = cache_plan_fetch_(req_ids, gd, max_ops=6, **buf20).slot_ids
            assert out is not None
            return out

        for req_c in (
            torch.arange(100, 130, dtype=torch.int32, device=dev),
            torch.arange(130, 175, dtype=torch.int32, device=dev),
        ):
            got_s = compiled_ewma(req_c)
            ref_c = cache_plan_fetch_reference_(
                req_c,
                rd,
                max_ops=6,
                record_evictions=True,
                out_fetch_items=torch.empty((20,), dtype=torch.int32, device=dev),
                out_dst_slots=torch.empty((20,), dtype=torch.int32, device=dev),
                out_evict_items=torch.empty((20,), dtype=torch.int32, device=dev),
                out_num_ops=torch.empty((1,), dtype=torch.int32, device=dev),
            )
            assert ref_c.slot_ids is not None
            assert ref_c.fetch_items is not None
            assert torch.equal(got_s, ref_c.slot_ids)
            assert torch.equal(buf20["out_fetch_items"], ref_c.fetch_items)
            assert torch.all(buf20["out_fetch_items"][6:] == -1)
            assert torch.all(buf20["out_dst_slots"][6:] == -1)
            assert torch.all(buf20["out_evict_items"][6:] == -1)
            _assert_dir_parity(gd, rd)
