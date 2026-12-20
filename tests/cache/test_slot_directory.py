"""Tests for host-less ``SlotDirectory`` and EWMA directory planners."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch
from _accelerators import rdna4_available, sm80_plus_available
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode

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


def _assert_fetch_plan_parity(actual: ExchangePlan, ref: ExchangePlan) -> None:
    assert actual.slot_ids is not None
    assert ref.slot_ids is not None
    assert actual.fetch_items is not None
    assert ref.fetch_items is not None
    assert actual.dst_slots is not None
    assert ref.dst_slots is not None
    assert torch.equal(actual.slot_ids, ref.slot_ids)
    assert torch.equal(actual.fetch_items, ref.fetch_items)
    assert torch.equal(actual.dst_slots, ref.dst_slots)
    assert torch.equal(actual.num_ops, ref.num_ops)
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


def _make_dir_pair(
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int,
    device: torch.device,
    slot_base: int = 0,
    initial_resident_items: Sequence[int] | None = None,
    tier_resident_counts: Sequence[int] | None = None,
    item_tier: Sequence[int] | None = None,
) -> tuple[SlotDirectory, SlotDirectory]:
    dirs = [
        SlotDirectory.empty(
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            device=device,
            slot_base=slot_base,
            initial_resident_items=initial_resident_items,
            tier_resident_counts=tier_resident_counts,
            item_tier=item_tier,
        )
        for _ in range(2)
    ]
    return dirs[0], dirs[1]


# ---------------------------------------------------------------------------
# Pure-CPU / meta / FakeTensorMode contract & validation tests
# ---------------------------------------------------------------------------


def test_slot_directory_specs_and_meta_construction() -> None:
    """Validate storage_specs, policy checks, meta construction, and output shapes."""
    specs = slot_directory_storage_specs(num_items=64, num_resident=16, num_scratch=8)
    assert specs == SlotDirectory.storage_specs(num_items=64, num_resident=16, num_scratch=8)
    assert specs.policy == "ewma"
    assert set(specs.tensors) == {
        "item_to_slot",
        "slot_to_item",
        "scratch_items",
        "ewma",
        "ewma_state",
    }

    s3_specs = slot_directory_storage_specs(
        num_items=64, num_resident=16, num_scratch=8, policy="s3_fifo"
    )
    assert s3_specs.policy == "s3_fifo"
    assert set(s3_specs.tensors) == {
        "item_to_slot",
        "slot_to_item",
        "scratch_items",
        "step",
        "s3_state",
        "s3_flags",
        "s3_stamp",
    }

    with pytest.raises(TypeError, match=r"SlotDirectory\.empty"):
        SlotDirectory()
    with pytest.raises(ValueError, match="policy must be"):
        slot_directory_storage_specs(num_items=16, num_resident=4, policy="lru")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CUDA/ROCm GPU or meta"):
        SlotDirectory.empty(num_items=16, num_resident=4, device="cpu")
    with pytest.raises(ValueError, match="multi-tier SlotDirectory requires item_tier"):
        SlotDirectory.empty(
            num_items=16, num_resident=6, tier_resident_counts=(2, 4), device="meta"
        )
    with pytest.raises(ValueError, match="item_tier is only supported for policy='ewma'"):
        SlotDirectory.empty(
            num_items=16,
            num_resident=6,
            policy="s3_fifo",
            tier_resident_counts=(2, 4),
            item_tier=torch.empty((16,), dtype=torch.int32, device="meta"),
            device="meta",
        )
    with pytest.raises(ValueError, match="multi-tier SlotDirectory requires policy='ewma'"):
        SlotDirectory.empty(
            num_items=16,
            num_resident=6,
            policy="s3_fifo",
            tier_resident_counts=(2, 4),
            device="meta",
        )

    meta_dir = SlotDirectory.empty(
        num_items=32,
        num_resident=8,
        num_scratch=4,
        tier_resident_counts=(3, 5),
        item_tier=torch.empty((32,), dtype=torch.int32, device="meta"),
        device="meta",
    )
    assert meta_dir.device.type == "meta"
    assert meta_dir.num_tiers == 2
    assert meta_dir.tier_resident_counts == (3, 5)

    meta_req = torch.empty((2, 6), dtype=torch.int32, device="meta")
    fp = cache_plan_fetch_(meta_req, meta_dir, item_offset=8, item_count=16, max_promote=2)
    assert isinstance(fp, ExchangePlan)
    assert fp.slot_ids is not None
    assert fp.slot_ids.shape == (2, 6)
    assert fp.slot_ids.dtype is torch.int32
    assert fp.fetch_items is not None
    assert fp.fetch_items.shape == (6,)
    assert fp.dst_slots is not None
    assert fp.dst_slots.shape == (6,)
    assert fp.evict_items is None
    assert fp.num_ops.shape == (1,)

    fp_ev = cache_plan_fetch_(
        meta_req, meta_dir, item_offset=8, item_count=16, max_promote=2, record_evictions=True
    )
    assert fp_ev.evict_items is not None
    assert fp_ev.evict_items.shape == (6,)
    assert fp_ev.evict_items.dtype is torch.int32

    wp = cache_plan_waves_(meta_req, meta_dir, item_offset=8, item_count=16)
    assert isinstance(wp, ExchangePlan)
    assert wp.fetch_items is not None
    assert wp.fetch_items.shape == (12,)
    assert wp.num_ops.shape == (1,)

    wmap = cache_build_wave_map_(wp, meta_dir, wave=0, double_buffer=True)
    assert wmap.shape == (32,)
    assert wmap.dtype is torch.int32


def test_slot_directory_policy_mismatch_errors() -> None:
    """Policy-specific properties and operators reject the wrong SlotDirectory policy."""
    meta_dir = SlotDirectory.empty(num_items=32, num_resident=8, num_scratch=4, device="meta")
    meta_req = torch.empty((2, 6), dtype=torch.int32, device="meta")
    with pytest.raises(ValueError, match="requires policy='s3_fifo'"):
        cache_plan_put_(meta_req, meta_dir)
    meta_s3 = SlotDirectory.empty(
        num_items=32, num_resident=8, num_scratch=4, policy="s3_fifo", device="meta"
    )
    with pytest.raises(ValueError, match="only available for policy='ewma'"):
        _ = meta_s3.ewma
    with pytest.raises(ValueError, match="only supported for policy='ewma'"):
        meta_s3.commit_resident_([0], [0])
    with pytest.raises(ValueError, match="requires policy='ewma'"):
        cache_plan_waves_(meta_req, meta_s3)
    with pytest.raises(ValueError, match="only supported for policy='ewma'"):
        cache_plan_fetch_(meta_req, meta_s3, decay=0.95)
    with pytest.raises(ValueError, match="only supported for policy='ewma'"):
        cache_plan_fetch_(meta_req, meta_s3, hysteresis=1.05)


def test_slot_directory_fake_tensor_mode_tracing() -> None:
    """Validate FakeTensorMode tracing across EWMA directory planners."""
    with FakeTensorMode():
        fake_dir = SlotDirectory.empty(num_items=32, num_resident=8, num_scratch=4, device="cuda")
        fake_req = torch.empty((8,), dtype=torch.int32, device="cuda")
        fake_ctrl = torch.empty((9,), dtype=torch.int32, device="cuda")
        fake_ctrl_num = fake_ctrl[:1]
        fake_ctrl_miss = fake_ctrl[1:]
        fake_dst = torch.empty((8,), dtype=torch.int32, device="cuda")
        fake_ev = torch.empty((8,), dtype=torch.int32, device="cuda")
        fake_fp = cache_plan_fetch_(
            fake_req,
            fake_dir,
            out_num_ops=fake_ctrl_num,
            out_fetch_items=fake_ctrl_miss,
            out_dst_slots=fake_dst,
            out_evict_items=fake_ev,
        )
        assert fake_fp.slot_ids is not None
        assert fake_fp.slot_ids.shape == (8,)
        assert fake_fp.fetch_items is fake_ctrl_miss
        assert fake_fp.evict_items is fake_ev
        assert fake_fp.num_ops is fake_ctrl_num

        fake_wp = cache_plan_waves_(
            fake_req, fake_dir, out_num_ops=fake_ctrl_num, out_fetch_items=fake_ctrl_miss
        )
        assert fake_wp.fetch_items is fake_ctrl_miss
        fake_wmap = cache_build_wave_map_(fake_wp, fake_dir, wave=1, double_buffer=True)
        assert fake_wmap.shape == (32,)


def test_slot_directory_meta_validation_errors() -> None:
    """Validation rejects bad bounds, capacities, shapes, and contradictory arguments."""
    meta_dir = SlotDirectory.empty(num_items=16, num_resident=4, num_scratch=4, device="meta")
    req = torch.empty((8,), dtype=torch.int32, device="meta")

    with pytest.raises(ValueError, match="item_offset \\+ item_count"):
        cache_plan_fetch_(req, meta_dir, item_offset=10, item_count=8)
    with pytest.raises(ValueError, match="item_offset \\+ item_count"):
        cache_plan_waves_(req, meta_dir, item_offset=10, item_count=8)

    with pytest.raises(ValueError, match="out_fetch_items length"):
        cache_plan_fetch_(
            req,
            meta_dir,
            max_promote=4,
            out_fetch_items=torch.empty((3,), dtype=torch.int32, device="meta"),
            out_dst_slots=torch.empty((3,), dtype=torch.int32, device="meta"),
        )
    with pytest.raises(ValueError, match="out_fetch_items length"):
        cache_plan_waves_(
            req,
            meta_dir,
            out_fetch_items=torch.empty((4,), dtype=torch.int32, device="meta"),
        )

    no_scr = SlotDirectory.empty(num_items=16, num_resident=4, num_scratch=0, device="meta")
    odd_scr = SlotDirectory.empty(num_items=16, num_resident=4, num_scratch=3, device="meta")
    wp = cache_plan_waves_(req, meta_dir)
    with pytest.raises(ValueError, match="num_scratch > 0"):
        cache_build_wave_map_(wp, no_scr, wave=0)
    with pytest.raises(ValueError, match="even num_scratch >= 2"):
        cache_build_wave_map_(wp, odd_scr, wave=0, double_buffer=True)
    with pytest.raises(ValueError, match="must have shape"):
        cache_build_wave_map_(
            wp, meta_dir, wave=0, out=torch.empty((4,), dtype=torch.int32, device="meta")
        )
    with pytest.raises(ValueError, match="out_dst_slots must be 1-D int32"):
        cache_plan_fetch_(
            req, meta_dir, out_dst_slots=torch.empty((), dtype=torch.int32, device="meta")
        )
    with pytest.raises(ValueError, match="out_evict_items must have shape"):
        cache_plan_fetch_(
            req,
            meta_dir,
            out_fetch_items=torch.empty((8,), dtype=torch.int32, device="meta"),
            out_dst_slots=torch.empty((8,), dtype=torch.int32, device="meta"),
            out_evict_items=torch.empty((4,), dtype=torch.int32, device="meta"),
        )


# ---------------------------------------------------------------------------
# Live GPU parity, safety, CUDA Graph, and torch.compile tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU
def test_plan_fetch_parity_subrange_evictions_scratch_and_packed_ctrl() -> None:
    """Verify reference parity for fetch planning, evictions, subranges, scratch, and ctrl pack."""
    dev = torch.device("cuda")
    # 4 layers x 16 items = 64 global items; layer 2 is [32, 48).
    act, ref = _make_dir_pair(
        num_items=64,
        num_resident=12,
        num_scratch=4,
        device=dev,
        slot_base=10,
        initial_resident_items=[0, 1, 32, 33, 34, 35, 48, 49],
    )

    # Packed GPU control buffer [num_misses | miss_items...] (disjoint views of one storage).
    ctrl = torch.full((1 + 16,), 0x77, dtype=torch.int32, device=dev)
    ctrl_num = ctrl[:1]
    ctrl_miss = ctrl[1:]
    dst_buf = torch.full((16,), 0x77, dtype=torch.int32, device=dev)
    evict_buf = torch.full((16,), 0x77, dtype=torch.int32, device=dev)

    # Include hits (0, 1 -> global 32, 33), misses (6, 7, 8 -> global 38, 39, 40),
    # negative sentinel (-1), and out-of-range positive ID (16 -> MUST NOT alias layer 3 item 48!).
    req1 = torch.tensor([[0, 1, 6, 7], [8, -1, 16, 25]], dtype=torch.int32, device=dev)
    with capture_triton_launches() as launched:
        fp_act = cache_plan_fetch_(
            req1,
            act,
            item_offset=32,
            item_count=16,
            max_promote=2,
            decay=0.95,
            hysteresis=1.05,
            out_num_ops=ctrl_num,
            out_fetch_items=ctrl_miss,
            out_dst_slots=dst_buf,
            out_evict_items=evict_buf,
        )
    assert launched == ["slot_cache_directory_plan_fetch_kernel"]
    fp_ref = cache_plan_fetch_reference_(
        req1,
        ref,
        item_offset=32,
        item_count=16,
        max_promote=2,
        decay=0.95,
        hysteresis=1.05,
        out_fetch_items=torch.empty((16,), dtype=torch.int32, device=dev),
        out_dst_slots=torch.empty((16,), dtype=torch.int32, device=dev),
        out_evict_items=torch.empty((16,), dtype=torch.int32, device=dev),
        out_num_ops=torch.empty((1,), dtype=torch.int32, device=dev),
    )

    assert fp_act.fetch_items is ctrl_miss
    assert fp_act.num_ops is ctrl_num
    assert fp_act.dst_slots is dst_buf
    assert fp_act.evict_items is evict_buf
    assert fp_act.slot_ids is not None
    _assert_fetch_plan_parity(fp_act, fp_ref)
    _assert_dir_parity(act, ref)

    # Empty slot fills and scratch spills produce evict_items == -1.
    assert torch.all(fp_act.evict_items == -1)
    assert fp_act.slot_ids[1, 1:].cpu().tolist() == [-1, -1, -1]
    assert float(act.ewma[48].item()) == 0.0

    n1 = int(fp_act.num_ops.item())
    assert n1 == 3
    assert torch.all(fp_act.fetch_items[n1:] == -1)
    assert torch.all(fp_act.dst_slots[n1:] == -1)

    # Step 2: Saturate remaining empty resident slots and force resident evictions!
    req2 = torch.tensor([9, 10, 11, 12, 13, 14], dtype=torch.int32, device=dev)
    fp2_act = cache_plan_fetch_(
        req2,
        act,
        item_offset=32,
        item_count=16,
        max_promote=4,
        hysteresis=0.0,
        record_evictions=True,
    )
    fp2_ref = cache_plan_fetch_reference_(
        req2,
        ref,
        item_offset=32,
        item_count=16,
        max_promote=4,
        hysteresis=0.0,
        record_evictions=True,
    )
    _assert_fetch_plan_parity(fp2_act, fp2_ref)
    assert fp2_act.evict_items is not None
    # Two resident slots were occupied (evicted >= 0), two empty (-1), two spilled (-1).
    assert int((fp2_act.evict_items >= 0).sum().item()) == 2
    _assert_dir_parity(act, ref)

    # Find an item currently sitting in scratch and request it repeatedly: 0 misses emitted!
    scr_slot_start = act.slot_base + act.num_resident
    scr_items = [
        e - 32
        for e in range(32, 48)
        if scr_slot_start <= int(act.item_to_slot[e].item()) < scr_slot_start + act.num_scratch
    ]
    assert scr_items, "expected at least one item in persistent scratch"
    req_scr = torch.tensor(scr_items * 4, dtype=torch.int32, device=dev)
    fp3_act = cache_plan_fetch_(
        req_scr,
        act,
        item_offset=32,
        item_count=16,
        max_promote=4,
        hysteresis=0.0,
        record_evictions=True,
    )
    fp3_ref = cache_plan_fetch_reference_(
        req_scr,
        ref,
        item_offset=32,
        item_count=16,
        max_promote=4,
        hysteresis=0.0,
        record_evictions=True,
    )
    assert int(fp3_act.num_ops.item()) == 0
    _assert_fetch_plan_parity(fp3_act, fp3_ref)
    _assert_dir_parity(act, ref)


@pytest.mark.gpu
@_GPU
def test_plan_fetch_multitier_evictions_and_unowned_items_parity() -> None:
    """Multi-tier eviction stays strictly within each item's tier and records exact victims."""
    dev = torch.device("cuda")
    item_tier = [0] * 12 + [1] * 12 + [-1] * 8
    init_res = [0, 1, 2, 3, 12, 13, 14, 15]
    act, ref = _make_dir_pair(
        num_items=32,
        num_resident=8,
        num_scratch=4,
        device=dev,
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
        fp_act = cache_plan_fetch_(
            req,
            act,
            max_promote=3,
            decay=0.92,
            hysteresis=1.05 if step % 2 == 0 else 0.5,
            record_evictions=rec_ev,
        )
        fp_ref = cache_plan_fetch_reference_(
            req,
            ref,
            max_promote=3,
            decay=0.92,
            hysteresis=1.05 if step % 2 == 0 else 0.5,
            record_evictions=rec_ev,
        )
        _assert_fetch_plan_parity(fp_act, fp_ref)
        if rec_ev:
            assert fp_act.evict_items is not None
        else:
            assert fp_act.evict_items is None
        _assert_dir_parity(act, ref)

        s2i = act.slot_to_item.cpu().tolist()
        for s in range(4):
            if s2i[s] >= 0:
                assert item_tier[s2i[s]] == 0
        for s in range(4, 8):
            if s2i[s] >= 0:
                assert item_tier[s2i[s]] == 1
        assert int(act.item_to_slot[24].item()) == 0
        assert torch.all(act.item_to_slot[25:] == -1)


@pytest.mark.gpu
@_GPU
def test_plan_fetch_and_waves_multi_tile_parity() -> None:
    """Verify multi-tile (>512 requests) parity for both cache_plan_fetch_ and cache_plan_waves_."""
    dev = torch.device("cuda")
    num_items = 1024
    item_tier = [0 if i % 2 == 0 else 1 for i in range(num_items)]
    for i in range(0, num_items, 17):
        item_tier[i] = -1
    init_res = [i for i in range(num_items) if item_tier[i] == 0][:64] + [
        i for i in range(num_items) if item_tier[i] == 1
    ][:64]
    act, ref = _make_dir_pair(
        num_items=num_items,
        num_resident=128,
        num_scratch=16,
        device=dev,
        initial_resident_items=init_res,
        tier_resident_counts=(64, 64),
        item_tier=item_tier,
    )

    gen = torch.Generator(device="cpu").manual_seed(42)
    req = torch.randint(-4, 520, (1200,), generator=gen, dtype=torch.int32).to(dev)
    fp_act = cache_plan_fetch_(
        req, act, item_offset=256, item_count=512, max_promote=10, record_evictions=True
    )
    fp_ref = cache_plan_fetch_reference_(
        req, ref, item_offset=256, item_count=512, max_promote=10, record_evictions=True
    )
    _assert_fetch_plan_parity(fp_act, fp_ref)
    _assert_dir_parity(act, ref)

    out_m_act = torch.full((600,), 99, dtype=torch.int32, device=dev)
    out_n_act = torch.full((1,), 99, dtype=torch.int32, device=dev)
    out_m_ref = torch.full((600,), 99, dtype=torch.int32, device=dev)
    out_n_ref = torch.full((1,), 99, dtype=torch.int32, device=dev)
    with capture_triton_launches() as launched:
        wp_act = cache_plan_waves_(
            req,
            act,
            item_offset=256,
            item_count=512,
            update_stats=True,
            decay=0.98,
            out_fetch_items=out_m_act,
            out_num_ops=out_n_act,
        )
    assert launched == ["slot_cache_directory_plan_waves_kernel"]
    wp_ref = cache_plan_waves_reference_(
        req,
        ref,
        item_offset=256,
        item_count=512,
        update_stats=True,
        decay=0.98,
        out_fetch_items=out_m_ref,
        out_num_ops=out_n_ref,
    )
    assert wp_act.fetch_items is out_m_act
    assert wp_act.num_ops is out_n_act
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
            wm_ref = cache_build_wave_map_reference_(wp_ref, ref, wave, double_buffer=db)
            assert wm_act is wmap_buf
            assert torch.equal(wm_act, wm_ref)
    assert torch.equal(act.item_to_slot, i2s_before)


@pytest.mark.gpu
@_GPU
def test_slot_directory_commit_resident_and_lifecycle() -> None:
    """commit_resident_ handles evictions, scratch promotions, swaps, and empty_cursor."""
    dev = torch.device("cuda")
    d = SlotDirectory.empty(
        num_items=24,
        num_resident=4,
        num_scratch=4,
        device=dev,
        slot_base=2,
        initial_resident_items=[0, 1, 2],
    )
    fp = cache_plan_fetch_(torch.tensor([10, 11], dtype=torch.int32, device=dev), d, promote=False)
    assert int(fp.num_ops.item()) == 2
    assert int(d.item_to_slot[10].item()) >= d.slot_base + d.num_resident

    d.commit_resident_([10, 12], [0, 3])
    assert int(d.item_to_slot[0].item()) == -1
    assert int(d.item_to_slot[10].item()) == d.slot_base + 0
    assert int(d.item_to_slot[12].item()) == d.slot_base + 3
    assert d.slot_to_item.cpu().tolist() == [10, 1, 2, 12]
    scr_items = d.directory_tensors()[2].cpu().tolist()
    assert 10 not in scr_items
    assert 11 in scr_items

    d.commit_resident_(
        torch.tensor([10, 1], dtype=torch.int32, device=dev),
        torch.tensor([1, 0], dtype=torch.int32, device=dev),
    )
    assert d.slot_to_item.cpu().tolist() == [1, 10, 2, 12]
    assert int(d.item_to_slot[1].item()) == d.slot_base + 0
    assert int(d.item_to_slot[10].item()) == d.slot_base + 1

    d.commit_resident_([10], [2])
    assert d.slot_to_item.cpu().tolist() == [1, -1, 10, 12]
    assert int(d.item_to_slot[2].item()) == -1
    fp_fill = cache_plan_fetch_(
        torch.tensor([20], dtype=torch.int32, device=dev), d, max_promote=1, hysteresis=1000.0
    )
    assert int(fp_fill.num_ops.item()) == 1
    assert fp_fill.dst_slots is not None
    assert int(fp_fill.dst_slots[0].item()) == 1
    assert d.slot_to_item.cpu().tolist() == [1, 20, 10, 12]

    with pytest.raises(ValueError, match="must not alias"):
        d.commit_resident_(
            d.slot_to_item, torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
        )

    d.clear_scratch_()
    assert all(x == -1 for x in d.directory_tensors()[2].cpu().tolist())
    assert int(d.item_to_slot[11].item()) == -1
    assert int(d.item_to_slot[20].item()) == d.slot_base + 1
    cursor_before = int(d.directory_tensors()[4][2].item())
    assert int(d.directory_tensors()[4][0].item()) > 0
    d.reset_scores_()
    assert torch.all(d.ewma == 0)
    assert torch.all(d.directory_tensors()[4][:2] == 0)
    assert int(d.directory_tensors()[4][2].item()) == cursor_before
    assert torch.all(d.directory_tensors()[4][3:] == 0)
    assert int(d.item_to_slot[20].item()) == d.slot_base + 1
    d.reset_()
    assert torch.all(d.item_to_slot == -1)
    assert torch.all(d.slot_to_item == -1)
    assert torch.all(d.directory_tensors()[4] == 0)


@pytest.mark.gpu
@_GPU
def test_slot_directory_commit_resident_gpu_sentinels() -> None:
    """Invalid/sentinel GPU tensor entries in commit_resident_ are exact GPU-side no-ops."""
    dev = torch.device("cuda")
    d = SlotDirectory.empty(
        num_items=24,
        num_resident=4,
        num_scratch=2,
        device=dev,
        slot_base=2,
        initial_resident_items=[1, 20, 10, 12],
    )
    snap_i2s = d.item_to_slot.clone()
    snap_s2i = d.slot_to_item.clone()
    d.commit_resident_(
        torch.tensor([-1, 999, 1 << 35], dtype=torch.int64, device=dev),
        torch.tensor([-1, 999, 0], dtype=torch.int64, device=dev),
    )
    assert torch.equal(d.item_to_slot, snap_i2s)
    assert torch.equal(d.slot_to_item, snap_s2i)

    d.commit_resident_(
        torch.tensor([21, -1], dtype=torch.int32, device=dev),
        torch.tensor([0, -1], dtype=torch.int32, device=dev),
    )
    assert d.slot_to_item.cpu().tolist() == [21, 20, 10, 12]
    assert int(d.item_to_slot[1].item()) == -1
    assert int(d.item_to_slot[21].item()) == d.slot_base + 0
    assert int(d.item_to_slot[12].item()) == d.slot_base + 3


@pytest.mark.gpu
@_GPU
def test_directory_opcheck() -> None:
    """Verify torch.library.opcheck across EWMA directory planner custom_ops."""
    dev = torch.device("cuda")
    d_compile = SlotDirectory.empty(
        num_items=64,
        num_resident=8,
        num_scratch=4,
        device=dev,
        initial_resident_items=list(range(8)),
    )
    ctrl = torch.empty((1 + 16,), dtype=torch.int32, device=dev)
    dst_slots_buf = torch.empty((16,), dtype=torch.int32, device=dev)
    evict_buf = torch.empty((16,), dtype=torch.int32, device=dev)
    wmap_buf = torch.empty((64,), dtype=torch.int32, device=dev)
    req = torch.tensor([0, 1, 10, 11], dtype=torch.int32, device=dev)

    for ev_arg in (None, evict_buf):
        torch.library.opcheck(
            torch.ops.piper_kernels.cache_plan_fetch_.default,
            (
                req,
                *d_compile.directory_tensors(),
                None,
                None,
                ctrl[1:],
                dst_slots_buf,
                ev_arg,
                ctrl[:1],
                0,
                0,
                64,
                True,
                2,
                0.99,
                1.05,
            ),
        )
    torch.library.opcheck(
        torch.ops.piper_kernels.cache_plan_waves_.default,
        (
            req,
            d_compile.item_to_slot,
            d_compile.directory_tensors()[2],
            d_compile.directory_tensors()[3],
            d_compile.directory_tensors()[4],
            None,
            ctrl[1:],
            ctrl[:1],
            d_compile.num_resident,
            d_compile.slot_base,
            d_compile.num_tiers,
            0,
            64,
            True,
            0.99,
        ),
    )
    torch.library.opcheck(
        torch.ops.piper_kernels.cache_build_wave_map_.default,
        (ctrl[1:], ctrl[:1], wmap_buf, d_compile.num_resident, d_compile.num_scratch, 0, 0, True),
    )


@pytest.mark.gpu
@_GPU
def test_directory_torch_compile_fullgraph() -> None:
    """Verify torch.compile(fullgraph=True, dynamic=True) over decode and wave planners."""
    dev = torch.device("cuda")
    d_act, d_ref = _make_dir_pair(
        num_items=64,
        num_resident=8,
        num_scratch=4,
        device=dev,
        initial_resident_items=list(range(8)),
    )

    with torch.inference_mode():
        inf_ctrl = torch.empty((1 + 16,), dtype=torch.int32, device=dev)
        inf_ctrl_num = inf_ctrl[:1]
        inf_ctrl_miss = inf_ctrl[1:]
        inf_dst_slots = torch.empty((16,), dtype=torch.int32, device=dev)
        inf_evicted = torch.empty((16,), dtype=torch.int32, device=dev)
        inf_wmap = torch.empty((64,), dtype=torch.int32, device=dev)

        def _decode_step(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            fp = cache_plan_fetch_(
                ids,
                d_act,
                item_offset=0,
                item_count=32,
                max_promote=2,
                out_num_ops=inf_ctrl_num,
                out_fetch_items=inf_ctrl_miss,
                out_dst_slots=inf_dst_slots,
                out_evict_items=inf_evicted,
            )
            assert fp.slot_ids is not None
            assert fp.evict_items is not None
            return fp.slot_ids, fp.evict_items

        def _wave_step(ids: torch.Tensor) -> torch.Tensor:
            wp = cache_plan_waves_(
                ids,
                d_act,
                item_offset=0,
                item_count=32,
                out_num_ops=inf_ctrl_num,
                out_fetch_items=inf_ctrl_miss,
            )
            return cache_build_wave_map_(wp, d_act, wave=0, out=inf_wmap, double_buffer=True)

        compiled_decode = torch.compile(_decode_step, fullgraph=True, dynamic=True)
        compiled_wave = torch.compile(_wave_step, fullgraph=True, dynamic=True)
        for ids_list in ([0, 1, 12, 13], [2, 12, 14, 15, 16, 17]):
            ids_t = torch.tensor(ids_list, dtype=torch.int32, device=dev)
            slots_act, ev_act = compiled_decode(ids_t)
            fp_r = cache_plan_fetch_reference_(
                ids_t,
                d_ref,
                item_offset=0,
                item_count=32,
                max_promote=2,
                out_fetch_items=torch.empty((16,), dtype=torch.int32, device=dev),
                out_dst_slots=torch.empty((16,), dtype=torch.int32, device=dev),
                out_evict_items=torch.empty((16,), dtype=torch.int32, device=dev),
                out_num_ops=torch.empty((1,), dtype=torch.int32, device=dev),
            )
            assert fp_r.slot_ids is not None
            assert fp_r.evict_items is not None
            assert torch.equal(slots_act, fp_r.slot_ids)
            assert torch.equal(ev_act, fp_r.evict_items)
            _assert_dir_parity(d_act, d_ref)

        ids_w = torch.tensor([0, 20, 21, 22, 23], dtype=torch.int32, device=dev)
        wm_c = compiled_wave(ids_w)
        wp_r = cache_plan_waves_reference_(ids_w, d_ref, item_offset=0, item_count=32)
        wm_r = cache_build_wave_map_reference_(wp_r, d_ref, wave=0, double_buffer=True)
        assert torch.equal(wm_c, wm_r)
        _assert_dir_parity(d_act, d_ref)


@pytest.mark.gpu
@_GPU
def test_directory_cuda_graph_replay() -> None:
    """Verify CUDA Graph capture and replay with changing inputs and zero host syncs."""
    dev = torch.device("cuda")
    d_g, d_gref = _make_dir_pair(
        num_items=32,
        num_resident=6,
        num_scratch=4,
        device=dev,
        initial_resident_items=list(range(6)),
    )
    g_req = torch.tensor([0, 1, 8, 9], dtype=torch.int32, device=dev)
    with torch.inference_mode():
        g_ctrl = torch.empty((1 + 8,), dtype=torch.int32, device=dev)
        g_ctrl_num = g_ctrl[:1]
        g_ctrl_miss = g_ctrl[1:]
        g_dst_slots = torch.empty((8,), dtype=torch.int32, device=dev)
        g_evicted = torch.empty((8,), dtype=torch.int32, device=dev)
        g_out_slots = torch.empty((4,), dtype=torch.int32, device=dev)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            cache_plan_fetch_(
                g_req,
                d_g,
                max_promote=2,
                out_num_ops=g_ctrl_num,
                out_fetch_items=g_ctrl_miss,
                out_dst_slots=g_dst_slots,
                out_evict_items=g_evicted,
            )
        torch.cuda.current_stream(dev).wait_stream(s)
        cache_plan_fetch_reference_(g_req, d_gref, max_promote=2, record_evictions=True)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fp_g = cache_plan_fetch_(
                g_req,
                d_g,
                max_promote=2,
                out_num_ops=g_ctrl_num,
                out_fetch_items=g_ctrl_miss,
                out_dst_slots=g_dst_slots,
                out_evict_items=g_evicted,
            )
            assert fp_g.slot_ids is not None
            g_out_slots.copy_(fp_g.slot_ids)

        for next_ids in ([8, 9, 12, 13], [12, 13, 14, 15], [0, 12, 14, 15]):
            g_req.copy_(torch.tensor(next_ids, dtype=torch.int32, device=dev))
            graph.replay()
            torch.cuda.synchronize()
            fp_r = cache_plan_fetch_reference_(
                g_req,
                d_gref,
                max_promote=2,
                out_fetch_items=torch.empty((8,), dtype=torch.int32, device=dev),
                out_dst_slots=torch.empty((8,), dtype=torch.int32, device=dev),
                out_evict_items=torch.empty((8,), dtype=torch.int32, device=dev),
                out_num_ops=torch.empty((1,), dtype=torch.int32, device=dev),
            )
            assert fp_r.slot_ids is not None
            assert fp_r.evict_items is not None
            assert torch.equal(g_out_slots, fp_r.slot_ids)
            assert torch.equal(g_evicted, fp_r.evict_items)
            _assert_dir_parity(d_g, d_gref)


@pytest.mark.gpu
@_GPU
def test_directory_edge_cases_empty_and_oversized_buffers() -> None:
    """Cover empty requests, zero resident/scratch, and oversized output buffers."""
    dev = torch.device("cuda")

    scr_only, scr_ref = _make_dir_pair(num_items=16, num_resident=0, num_scratch=4, device=dev)
    empty_req = torch.empty((0,), dtype=torch.int32, device=dev)
    out_m = torch.full((32,), 7, dtype=torch.int32, device=dev)
    out_d = torch.full((32,), 7, dtype=torch.int32, device=dev)
    out_e = torch.full((32,), 7, dtype=torch.int32, device=dev)
    out_n = torch.full((1,), 7, dtype=torch.int32, device=dev)
    fp_empty = cache_plan_fetch_(
        empty_req,
        scr_only,
        out_fetch_items=out_m,
        out_dst_slots=out_d,
        out_evict_items=out_e,
        out_num_ops=out_n,
    )
    fp_empty_ref = cache_plan_fetch_reference_(
        empty_req,
        scr_ref,
        out_fetch_items=torch.empty((32,), dtype=torch.int32, device=dev),
        out_dst_slots=torch.empty((32,), dtype=torch.int32, device=dev),
        out_evict_items=torch.empty((32,), dtype=torch.int32, device=dev),
        out_num_ops=torch.empty((1,), dtype=torch.int32, device=dev),
    )
    assert fp_empty.slot_ids is not None
    assert fp_empty.fetch_items is not None
    assert fp_empty.dst_slots is not None
    assert fp_empty_ref.fetch_items is not None
    assert fp_empty.slot_ids.shape == (0,)
    assert int(fp_empty.num_ops.item()) == 0
    assert torch.all(fp_empty.fetch_items == -1)
    assert torch.all(fp_empty.dst_slots == -1)
    assert fp_empty.evict_items is not None
    assert torch.all(fp_empty.evict_items == -1)
    assert torch.equal(fp_empty.fetch_items, fp_empty_ref.fetch_items)
    _assert_dir_parity(scr_only, scr_ref)

    req4 = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev)
    big_m = torch.full((64,), 99, dtype=torch.int32, device=dev)
    big_d = torch.full((64,), 99, dtype=torch.int32, device=dev)
    big_e = torch.full((64,), 99, dtype=torch.int32, device=dev)
    fp_zero_cnt = cache_plan_fetch_(
        req4,
        scr_only,
        item_offset=4,
        item_count=0,
        out_fetch_items=big_m,
        out_dst_slots=big_d,
        out_evict_items=big_e,
    )
    assert fp_zero_cnt.slot_ids is not None
    assert torch.all(fp_zero_cnt.slot_ids == -1)
    assert int(fp_zero_cnt.num_ops.item()) == 0
    assert torch.all(big_m == -1)
    assert torch.all(big_d == -1)
    assert torch.all(big_e == -1)

    wp_oversized = cache_plan_waves_(
        req4,
        scr_only,
        out_fetch_items=big_m,
        out_num_ops=out_n,
    )
    assert wp_oversized.fetch_items is not None
    assert int(wp_oversized.num_ops.item()) == 4
    assert wp_oversized.fetch_items[:4].cpu().tolist() == [1, 2, 3, 4]
    assert torch.all(wp_oversized.fetch_items[4:] == -1)

    res_only, res_ref = _make_dir_pair(
        num_items=16, num_resident=4, num_scratch=0, device=dev, initial_resident_items=[0, 1, 2, 3]
    )
    fp_ro = cache_plan_fetch_(req4, res_only, promote=False)
    fp_ro_ref = cache_plan_fetch_reference_(req4, res_ref, promote=False)
    assert int(fp_ro.num_ops.item()) == 0
    assert fp_ro.slot_ids is not None
    assert fp_ro_ref.slot_ids is not None
    assert torch.equal(fp_ro.slot_ids, fp_ro_ref.slot_ids)
    _assert_dir_parity(res_only, res_ref)


@pytest.mark.gpu
@_GPU
def test_directory_gpu_safety_guards() -> None:
    """Aliasing and autograd fail before mutating GPU directory state."""
    dev = torch.device("cuda")
    req4 = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev)
    res_only = SlotDirectory.empty(
        num_items=16, num_resident=4, num_scratch=0, device=dev, initial_resident_items=[0, 1, 2, 3]
    )
    snap_i2s = res_only.item_to_slot.clone()
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_fetch_(
            req4,
            res_only,
            out_fetch_items=res_only.item_to_slot[:4],
            out_dst_slots=torch.empty((4,), dtype=torch.int32, device=dev),
        )
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_fetch_(
            req4,
            res_only,
            out_fetch_items=torch.empty((4,), dtype=torch.int32, device=dev),
            out_dst_slots=torch.empty((4,), dtype=torch.int32, device=dev),
            out_evict_items=res_only.slot_to_item,
        )
    assert torch.equal(res_only.item_to_slot, snap_i2s)

    res_only.ewma.fill_(3.25)
    snap_ewma = res_only.ewma.clone()
    snap_state = res_only.directory_tensors()[4].clone()
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_waves_(
            req4,
            res_only,
            update_stats=False,
            out_fetch_items=res_only.ewma.view(torch.int32)[:4],
        )
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_waves_(
            req4,
            res_only,
            update_stats=False,
            out_num_ops=res_only.directory_tensors()[4].view(torch.int32)[:1],
        )
    snap_s2i = res_only.slot_to_item.clone()
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_waves_(req4, res_only, out_fetch_items=res_only.slot_to_item)
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_waves_(req4, res_only, out_num_ops=res_only.slot_to_item[:1])
    assert torch.equal(res_only.slot_to_item, snap_s2i)
    assert torch.equal(res_only.ewma, snap_ewma)
    assert torch.equal(res_only.directory_tensors()[4], snap_state)

    w_dir = SlotDirectory.empty(
        num_items=16, num_resident=4, num_scratch=4, device=dev, initial_resident_items=[0, 1, 2, 3]
    )
    w_dir.ewma.fill_(2.5)
    wp_guard = cache_plan_waves_(req4, w_dir, update_stats=False)
    snap_w_i2s = w_dir.item_to_slot.clone()
    snap_w_ewma = w_dir.ewma.clone()
    with pytest.raises(ValueError, match="must not alias"):
        cache_build_wave_map_(wp_guard, w_dir, wave=0, out=w_dir.item_to_slot)
    with pytest.raises(ValueError, match="must not alias"):
        cache_build_wave_map_(wp_guard, w_dir, wave=0, out=w_dir.ewma.view(torch.int32))
    assert torch.equal(w_dir.item_to_slot, snap_w_i2s)
    assert torch.equal(w_dir.ewma, snap_w_ewma)

    grad_ewma = res_only.ewma.clone().requires_grad_(True)
    field_names = (
        "item_to_slot",
        "slot_to_item",
        "scratch_items",
        "ewma",
        "ewma_state",
    )
    bad_tensors = dict(zip(field_names, res_only.directory_tensors(), strict=True))
    bad_tensors["ewma"] = grad_ewma
    with pytest.raises(RuntimeError, match="autograd"):
        SlotDirectory.from_tensors(tensors=bad_tensors, num_items=16, num_resident=4, num_scratch=0)


@pytest.mark.gpu
@_GPU
def test_directory_ewma_renorm_sampled_large_tier_and_int64_bounds() -> None:
    """Cover EWMA inverse-scale renorm (>2^24), large-tier sampling (>32), and int64 non-wrap."""
    dev = torch.device("cuda")
    act, ref = _make_dir_pair(
        num_items=32,
        num_resident=8,
        num_scratch=4,
        device=dev,
        initial_resident_items=list(range(8)),
    )
    for step in range(12):
        req = torch.tensor(
            [step % 8, 8 + (step % 16), 1 << 32, -(1 << 33)], dtype=torch.int64, device=dev
        )
        fp_a = cache_plan_fetch_(
            req, act, max_promote=2, decay=0.1, hysteresis=0.5, record_evictions=True
        )
        fp_r = cache_plan_fetch_reference_(
            req, ref, max_promote=2, decay=0.1, hysteresis=0.5, record_evictions=True
        )
        _assert_fetch_plan_parity(fp_a, fp_r)
        assert fp_a.slot_ids is not None
        assert fp_a.slot_ids[2].item() == -1
        assert fp_a.slot_ids[3].item() == -1
        _assert_dir_parity(act, ref)

    big_a, big_r = _make_dir_pair(
        num_items=128,
        num_resident=48,
        num_scratch=4,
        device=dev,
        initial_resident_items=list(range(48)),
    )
    req_big = torch.tensor([*range(40), 50, 51, 52, 53], dtype=torch.int32, device=dev)
    for _ in range(4):
        fp_ba = cache_plan_fetch_(
            req_big, big_a, max_promote=3, decay=0.95, hysteresis=0.0, record_evictions=True
        )
        fp_br = cache_plan_fetch_reference_(
            req_big, big_r, max_promote=3, decay=0.95, hysteresis=0.0, record_evictions=True
        )
        _assert_fetch_plan_parity(fp_ba, fp_br)
        _assert_dir_parity(big_a, big_r)


def test_slot_directory_copy_scores_from_validation_meta_and_fake() -> None:
    """Validate copy_scores_from_ errors, autograd guard, meta transfer, and FakeTensor tracing."""
    meta = torch.device("meta")
    ewma_a = SlotDirectory.empty(num_items=32, num_resident=8, num_scratch=4, device=meta)
    ewma_b = SlotDirectory.empty(
        num_items=32,
        num_resident=10,
        num_scratch=4,
        tier_resident_counts=(3, 7),
        item_tier=[0] * 16 + [1] * 16,
        device=meta,
    )
    ewma_small = SlotDirectory.empty(num_items=16, num_resident=4, num_scratch=2, device=meta)
    s3_a = SlotDirectory.empty(
        num_items=32, num_resident=8, num_scratch=4, policy="s3_fifo", device=meta
    )

    ewma_b.copy_scores_from_(ewma_a)
    ewma_b.copy_scores_from_(ewma_b)

    with pytest.raises(TypeError, match="requires a SlotDirectory"):
        ewma_b.copy_scores_from_("not-a-dir")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="only supported for policy='ewma'"):
        s3_a.copy_scores_from_(ewma_a)
    with pytest.raises(ValueError, match="only supported for policy='ewma'"):
        s3_a.copy_scores_from_(s3_a)
    with pytest.raises(ValueError, match="only supported for policy='ewma'"):
        ewma_b.copy_scores_from_(s3_a)
    with pytest.raises(ValueError, match="num_items mismatch"):
        ewma_b.copy_scores_from_(ewma_small)

    ewma_grad = SlotDirectory.empty(num_items=32, num_resident=8, num_scratch=4, device=meta)
    ewma_grad.ewma.requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd"):
        ewma_b.copy_scores_from_(ewma_grad)
    with pytest.raises(RuntimeError, match="autograd"):
        ewma_grad.copy_scores_from_(ewma_a)

    with FakeTensorMode():
        f_old = SlotDirectory.empty(num_items=32, num_resident=6, num_scratch=4, device="cuda")
        f_new = SlotDirectory.empty(num_items=32, num_resident=9, num_scratch=4, device="cuda")
        f_new.copy_scores_from_(f_old)


@pytest.mark.gpu
@_GPU
def test_gpu_slot_directory_copy_scores_from_rebalance_continuity() -> None:
    """Verify EWMA score + scale continuity across multi-tier rebalancing."""
    dev = torch.device("cuda:0")
    item_tier = torch.tensor([0] * 16 + [1] * 16, dtype=torch.int32, device=dev)
    old_dir = SlotDirectory.empty(
        num_items=32,
        num_resident=6,
        num_scratch=4,
        device=dev,
        initial_resident_items=[0, 1, 2, 3, 16, 17],
        tier_resident_counts=(4, 2),
        item_tier=item_tier,
    )

    # Warm 350 steps (inv_sc >> 1000) so tier 1 experts [16..20] are hot and [24..31] stay cold.
    hot_req = torch.tensor([0, 1, 16, 17, 18, 19, 20], dtype=torch.int32, device=dev)
    for _ in range(350):
        cache_plan_fetch_(hot_req, old_dir, max_promote=2, decay=0.98, hysteresis=1.05)

    # Rebuild with shifted tier_resident_counts (4,2) -> (2,5) and new total num_resident=7.
    new_res = [0, 1, 16, 17, 18, 19, 20]
    new_dir = SlotDirectory.empty(
        num_items=32,
        num_resident=7,
        num_scratch=4,
        device=dev,
        initial_resident_items=new_res,
        tier_resident_counts=(2, 5),
        item_tier=item_tier,
    )
    snap_i2s = new_dir.item_to_slot.clone()
    snap_s2i = new_dir.slot_to_item.clone()
    snap_state = new_dir.directory_tensors()[4].clone()

    new_dir.copy_scores_from_(old_dir)
    assert torch.equal(new_dir.ewma, old_dir.ewma)
    assert torch.equal(new_dir.item_to_slot, snap_i2s)
    assert torch.equal(new_dir.slot_to_item, snap_s2i)
    assert int(new_dir.directory_tensors()[4][0].item()) == 0  # step untouched
    assert int(new_dir.directory_tensors()[4][1].item()) == int(
        old_dir.directory_tensors()[4][1].item()
    )
    assert torch.equal(new_dir.directory_tensors()[4][2:], snap_state[2:])

    # 1-hit cold miss must NOT evict freshly rebalanced hot tier-1 experts (spills to scratch).
    cold_miss = torch.tensor([25], dtype=torch.int32, device=dev)
    fp_cold = cache_plan_fetch_(
        cold_miss, new_dir, max_promote=2, decay=0.98, hysteresis=1.05, record_evictions=True
    )
    assert fp_cold.evict_items is not None
    assert fp_cold.dst_slots is not None
    assert int(fp_cold.num_ops.item()) == 1
    assert int(fp_cold.dst_slots[0].item()) >= new_dir.num_resident  # scratch slot, not resident!
    assert int(fp_cold.evict_items[0].item()) == -1
    assert torch.equal(new_dir.slot_to_item, snap_s2i)

    # New hot offloaded item accumulates hits at the SAME scale and promotes after overtaking.
    warm_item = torch.tensor([26], dtype=torch.int32, device=dev)
    for _ in range(50):
        cache_plan_fetch_(warm_item, new_dir, max_promote=1, decay=0.98, hysteresis=1.05)
    new_dir.clear_scratch_()
    fp_prom = cache_plan_fetch_(
        warm_item, new_dir, max_promote=1, decay=0.98, hysteresis=1.05, record_evictions=True
    )
    assert fp_prom.dst_slots is not None
    assert fp_prom.evict_items is not None
    assert int(fp_prom.num_ops.item()) == 1
    assert 2 <= int(fp_prom.dst_slots[0].item()) < new_dir.num_resident  # promoted into tier 1!
    assert int(fp_prom.evict_items[0].item()) >= 16


@pytest.mark.gpu
@_GPU
def test_gpu_slot_directory_copy_scores_from_guards() -> None:
    """Verify device, aliasing, autograd, and mutability guards fail without partial mutation."""
    dev = torch.device("cuda:0")
    specs_d = slot_directory_storage_specs(num_items=8, num_resident=2, num_scratch=1)
    st_len = specs_d.tensors["ewma_state"][0][0]

    def _from_overrides(
        *, item_tier: torch.Tensor | None = None, **overrides: torch.Tensor
    ) -> SlotDirectory:
        tensors = {
            k: overrides.get(k, torch.zeros(sh, dtype=dt, device=dev))
            for k, (sh, dt) in specs_d.tensors.items()
        }
        return SlotDirectory.from_tensors(
            tensors=tensors, num_items=8, num_resident=2, num_scratch=1, item_tier=item_tier
        )

    meta_dir = SlotDirectory.empty(num_items=8, num_resident=2, num_scratch=1, device="meta")
    with pytest.raises(ValueError, match="device mismatch"):
        _from_overrides().copy_scores_from_(meta_dir)

    shared_i64 = torch.zeros((64,), dtype=torch.int64, device=dev)
    shared_f32 = torch.zeros((32,), dtype=torch.float32, device=dev)
    alias_pairs = (
        (
            _from_overrides(ewma_state=shared_i64[:st_len]),
            _from_overrides(ewma_state=shared_i64[1 : 1 + st_len]),
        ),
        (_from_overrides(ewma=shared_f32[:8]), _from_overrides(ewma=shared_f32[1:9])),
        (_from_overrides(ewma=shared_f32[:8]), _from_overrides(ewma=shared_f32[:8])),
        (
            _from_overrides(ewma=shared_i64.view(torch.float32)[:8]),
            _from_overrides(ewma_state=shared_i64[:st_len]),
        ),
        (
            _from_overrides(ewma=shared_f32[:8]),
            _from_overrides(item_to_slot=shared_f32[:8].view(torch.int32)),
        ),
        (
            _from_overrides(ewma=shared_f32[:8]),
            _from_overrides(item_tier=shared_f32[:8].view(torch.int32)),
        ),
    )
    for dst_d, src_d in alias_pairs:
        dst_d.ewma.fill_(3.0)
        src_d.directory_tensors()[4][1] = 1234
        snap_ewma = dst_d.ewma.clone()
        snap_state = dst_d.directory_tensors()[4].clone()
        with pytest.raises(ValueError, match="must not alias"):
            dst_d.copy_scores_from_(src_d)
        assert torch.equal(dst_d.ewma, snap_ewma)
        assert torch.equal(dst_d.directory_tensors()[4], snap_state)

    # Autograd guard prevents silent grad tainting of dst.ewma.
    grad_src = SlotDirectory.empty(num_items=8, num_resident=2, num_scratch=1, device=dev)
    grad_dst = SlotDirectory.empty(num_items=8, num_resident=2, num_scratch=1, device=dev)
    grad_src.ewma.fill_(5.0).requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd"):
        grad_dst.copy_scores_from_(grad_src)
    assert not grad_dst.ewma.requires_grad
    assert torch.all(grad_dst.ewma == 0.0)

    # Mutability guard rejects mutating inference-mode directories outside inference_mode().
    with torch.inference_mode():
        inf_dst = SlotDirectory.empty(num_items=8, num_resident=2, num_scratch=1, device=dev)
    norm_src = SlotDirectory.empty(num_items=8, num_resident=2, num_scratch=1, device=dev)
    norm_src.ewma.fill_(4.0)
    with pytest.raises(RuntimeError, match="Cannot mutate inference"):
        inf_dst.copy_scores_from_(norm_src)
    assert torch.all(inf_dst.ewma == 0.0)


@pytest.mark.gpu
@_GPU
def test_gpu_slot_directory_copy_scores_from_compile_parity() -> None:
    """Verify fullgraph torch.compile score transfer under inference_mode matches reference."""
    dev = torch.device("cuda:0")
    old_dir = SlotDirectory.empty(
        num_items=16,
        num_resident=4,
        num_scratch=2,
        device=dev,
        initial_resident_items=[0, 1, 2, 3],
    )
    for _ in range(30):
        cache_plan_fetch_(torch.tensor([0, 1], dtype=torch.int32, device=dev), old_dir, decay=0.95)
    assert int(old_dir.directory_tensors()[4][1].item()) != 0

    new_act, new_ref = _make_dir_pair(
        num_items=16,
        num_resident=6,
        num_scratch=2,
        device=dev,
        initial_resident_items=[0, 1, 2, 3, 4, 5],
    )

    def _compiled_transfer(req: torch.Tensor) -> torch.Tensor:
        new_act.copy_scores_from_(old_dir)
        plan = cache_plan_fetch_(req, new_act, max_promote=1, decay=0.98, hysteresis=1.05)
        assert plan.slot_ids is not None
        return plan.slot_ids

    compiled_fn = torch.compile(_compiled_transfer, fullgraph=True, dynamic=True)
    req = torch.tensor([0, 4, 8], dtype=torch.int32, device=dev)
    with torch.inference_mode():
        out_act = compiled_fn(req)
        new_ref.copy_scores_from_(old_dir)
    fp_ref = cache_plan_fetch_reference_(req, new_ref, max_promote=1, decay=0.98, hysteresis=1.05)
    assert fp_ref.slot_ids is not None
    assert torch.equal(out_act, fp_ref.slot_ids)
    _assert_dir_parity(new_act, new_ref)
