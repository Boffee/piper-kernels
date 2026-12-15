"""Tests for host-less ``SlotDirectory``, directory planners, and ``cache_scatter_slabs_``."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch
from _accelerators import rdna4_available, sm80_plus_available
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.cache import (
    FetchPlan,
    SlotDirectory,
    WavePlan,
    cache_build_wave_map_,
    cache_plan_fetch_,
    cache_plan_waves_,
    cache_scatter_slabs_,
    slot_directory_storage_specs,
)
from piper_kernels.cache._slot_cache.reference import (
    cache_build_wave_map_reference_,
    cache_plan_fetch_reference_,
    cache_plan_waves_reference_,
    cache_scatter_slabs_reference_,
)

_HAS_GPU = sm80_plus_available() or rdna4_available()
_GPU = pytest.mark.skipif(
    not _HAS_GPU, reason="requires NVIDIA SM80+ or AMD RDNA4 (gfx1200/gfx1201) GPU"
)


def _guarded_offsets(
    slot_sizes: list[int], guard_bytes: int
) -> tuple[list[int], list[tuple[int, int]], int]:
    offsets: list[int] = []
    guards: list[tuple[int, int]] = []
    pos = 0
    for sz in slot_sizes:
        guards.append((pos, pos + guard_bytes))
        pos += guard_bytes
        offsets.append(pos)
        pos += sz
    guards.append((pos, pos + guard_bytes))
    return offsets, guards, pos + guard_bytes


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
    """Validate storage_specs, policy checks, meta construction, and FakeTensorMode tracing."""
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
    assert "item_to_host" not in specs.tensors

    with pytest.raises(TypeError, match=r"SlotDirectory\.empty"):
        SlotDirectory()
    with pytest.raises(ValueError, match="currently supports"):
        slot_directory_storage_specs(num_items=16, num_resident=4, policy="s3_fifo")
    with pytest.raises(ValueError, match="policy must be"):
        slot_directory_storage_specs(num_items=16, num_resident=4, policy="lru")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CUDA/ROCm GPU or meta"):
        SlotDirectory.empty(num_items=16, num_resident=4, device="cpu")
    with pytest.raises(ValueError, match="multi-tier SlotDirectory requires item_tier"):
        SlotDirectory.empty(
            num_items=16, num_resident=6, tier_resident_counts=(2, 4), device="meta"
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
    assert isinstance(fp, FetchPlan)
    assert fp.slot_ids.shape == (2, 6)
    assert fp.slot_ids.dtype is torch.int32
    assert fp.miss_items.shape == (6,)
    assert fp.dst_slots.shape == (6,)
    assert fp.num_misses.shape == (1,)

    wp = cache_plan_waves_(meta_req, meta_dir, item_offset=8, item_count=16)
    assert isinstance(wp, WavePlan)
    assert wp.miss_items.shape == (12,)
    assert wp.num_misses.shape == (1,)

    wmap = cache_build_wave_map_(wp, meta_dir, wave=0, double_buffer=True)
    assert wmap.shape == (32,)
    assert wmap.dtype is torch.int32


def test_slot_directory_fake_tensor_mode_tracing() -> None:
    """Validate FakeTensorMode tracing across directory planners and cache_scatter_slabs_."""
    with FakeTensorMode():
        fake_dir = SlotDirectory.empty(num_items=32, num_resident=8, num_scratch=4, device="cuda")
        fake_req = torch.empty((8,), dtype=torch.int32, device="cuda")
        fake_ctrl = torch.empty((9,), dtype=torch.int32, device="cuda")
        fake_ctrl_num = fake_ctrl[:1]
        fake_ctrl_miss = fake_ctrl[1:]
        fake_dst = torch.empty((8,), dtype=torch.int32, device="cuda")
        fake_fp = cache_plan_fetch_(
            fake_req,
            fake_dir,
            out_num_misses=fake_ctrl_num,
            out_miss_items=fake_ctrl_miss,
            out_dst_slots=fake_dst,
        )
        assert fake_fp.slot_ids.shape == (8,)
        assert fake_fp.miss_items is fake_ctrl_miss
        assert fake_fp.num_misses is fake_ctrl_num

        fake_wp = cache_plan_waves_(
            fake_req, fake_dir, out_num_misses=fake_ctrl_num, out_miss_items=fake_ctrl_miss
        )
        assert fake_wp.miss_items is fake_ctrl_miss
        fake_wmap = cache_build_wave_map_(fake_wp, fake_dir, wave=1, double_buffer=True)
        assert fake_wmap.shape == (32,)

        fake_src = torch.empty((4, 256), dtype=torch.uint8, device="cpu")
        fake_dev = torch.empty((12, 256), dtype=torch.uint8, device="cuda")
        fake_ib = torch.empty((32,), dtype=torch.int32, device="cuda")
        cache_scatter_slabs_(
            [fake_src],
            [fake_dev],
            num_items=fake_fp.num_misses,
            item_ids=fake_fp.miss_items,
            item_bytes=[fake_ib],
            dst_slots=fake_fp.dst_slots,
            slice_start=0,
            slice_len=4,
        )
        cache_scatter_slabs_(
            [fake_src],
            [fake_dev],
            num_items=fake_wp.num_misses,
            dst_slot_start=8,
            slice_start=0,
            slice_len=4,
        )


def test_slot_directory_and_scatter_meta_validation_errors() -> None:
    """Validation rejects bad bounds, capacities, aliasing, autograd, and contradictory args."""
    meta_dir = SlotDirectory.empty(num_items=16, num_resident=4, num_scratch=4, device="meta")
    req = torch.empty((8,), dtype=torch.int32, device="meta")

    # item_offset + item_count > num_items
    with pytest.raises(ValueError, match="item_offset \\+ item_count"):
        cache_plan_fetch_(req, meta_dir, item_offset=10, item_count=8)
    with pytest.raises(ValueError, match="item_offset \\+ item_count"):
        cache_plan_waves_(req, meta_dir, item_offset=10, item_count=8)

    # out_miss_items too small for max possible misses
    with pytest.raises(ValueError, match="out_miss_items length"):
        cache_plan_fetch_(
            req,
            meta_dir,
            max_promote=4,
            out_miss_items=torch.empty((3,), dtype=torch.int32, device="meta"),
            out_dst_slots=torch.empty((3,), dtype=torch.int32, device="meta"),
        )
    with pytest.raises(ValueError, match="out_miss_items length"):
        cache_plan_waves_(
            req,
            meta_dir,
            out_miss_items=torch.empty((4,), dtype=torch.int32, device="meta"),
        )

    # build_wave_map requires scratch and even scratch for double_buffer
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

    # scatter validation on meta / CPU
    src = torch.empty((4, 64), dtype=torch.uint8, device="cpu")
    dst_cpu = torch.empty((8, 64), dtype=torch.uint8, device="cpu")
    dst_meta = torch.empty((8, 64), dtype=torch.uint8, device="meta")
    num_meta = torch.empty((1,), dtype=torch.int32, device="meta")
    with pytest.raises(ValueError, match="requires a CUDA or ROCm GPU"):
        cache_scatter_slabs_(
            [src], [dst_cpu], num_items=torch.empty((1,), dtype=torch.int32, device="cpu")
        )
    with pytest.raises(ValueError, match="item_ids is required"):
        cache_scatter_slabs_(
            [src],
            [dst_meta],
            num_items=num_meta,
            item_bytes=[torch.empty((16,), dtype=torch.int32, device="meta")],
        )
    with pytest.raises(ValueError, match="dst_slot_start must be 0"):
        cache_scatter_slabs_(
            [src],
            [dst_meta],
            num_items=num_meta,
            dst_slots=torch.empty((8,), dtype=torch.int32, device="meta"),
            dst_slot_start=2,
        )
    with pytest.raises(ValueError, match="exceeds dst_slabs slot capacity"):
        cache_scatter_slabs_([src], [dst_meta], num_items=num_meta, dst_slot_start=6, slice_len=4)
    with pytest.raises(ValueError, match="exceeds src_slabs capacity"):
        cache_scatter_slabs_([src], [dst_meta], num_items=num_meta, slice_len=5)
    with pytest.raises(ValueError, match="slot_bytes\\[0\\]"):
        cache_scatter_slabs_([src], [dst_meta], num_items=num_meta, slot_bytes=[0])
    with pytest.raises(TypeError, match="slice_len must be an integer"):
        cache_scatter_slabs_([src], [dst_meta], num_items=num_meta, slice_len=True)
    with pytest.raises(ValueError, match="out_dst_slots must be 1-D int32"):
        cache_plan_fetch_(
            req, meta_dir, out_dst_slots=torch.empty((), dtype=torch.int32, device="meta")
        )


# ---------------------------------------------------------------------------
# Live GPU parity, safety, CUDA Graph, and torch.compile tests
# ---------------------------------------------------------------------------


@_GPU
def test_plan_fetch_parity_subrange_scratch_preservation_and_packed_ctrl() -> None:
    """Verify reference parity for fetch planning, subranges, scratch hits, and ctrl packing."""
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
            out_num_misses=ctrl_num,
            out_miss_items=ctrl_miss,
            out_dst_slots=dst_buf,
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
        out_miss_items=torch.empty((16,), dtype=torch.int32, device=dev),
        out_dst_slots=torch.empty((16,), dtype=torch.int32, device=dev),
        out_num_misses=torch.empty((1,), dtype=torch.int32, device=dev),
    )

    assert fp_act.miss_items is ctrl_miss
    assert fp_act.num_misses is ctrl_num
    assert fp_act.dst_slots is dst_buf
    assert torch.equal(fp_act.slot_ids, fp_ref.slot_ids)
    assert torch.equal(fp_act.miss_items, fp_ref.miss_items)
    assert torch.equal(fp_act.dst_slots, fp_ref.dst_slots)
    assert torch.equal(fp_act.num_misses, fp_ref.num_misses)
    _assert_dir_parity(act, ref)

    # Out-of-range positive IDs (16, 25) returned -1 and never touched layer 3 item 48's EWMA!
    assert fp_act.slot_ids[1, 1].item() == -1
    assert fp_act.slot_ids[1, 2].item() == -1
    assert fp_act.slot_ids[1, 3].item() == -1
    assert float(act.ewma[48].item()) == 0.0

    # Trailing entries after num_misses are padded with -1.
    n1 = int(fp_act.num_misses.item())
    assert n1 == 3
    assert torch.all(fp_act.miss_items[n1:] == -1)
    assert torch.all(fp_act.dst_slots[n1:] == -1)

    # Step 2: Re-request the scratch-resident item (global 40) along with new misses.
    # Scratch hit MUST stay in-place with ZERO re-staging (not emitted into miss_items!).
    # First saturate remaining empty resident slots (4 empties left in 12 resident slots).
    req2 = torch.tensor([9, 10, 11, 12, 13, 14], dtype=torch.int32, device=dev)
    fp2_act = cache_plan_fetch_(req2, act, item_offset=32, item_count=16, max_promote=4)
    fp2_ref = cache_plan_fetch_reference_(req2, ref, item_offset=32, item_count=16, max_promote=4)
    assert torch.equal(fp2_act.slot_ids, fp2_ref.slot_ids)
    assert torch.equal(fp2_act.miss_items, fp2_ref.miss_items)
    assert torch.equal(fp2_act.dst_slots, fp2_ref.dst_slots)
    assert torch.equal(fp2_act.num_misses, fp2_ref.num_misses)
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
        req_scr, act, item_offset=32, item_count=16, max_promote=4, hysteresis=0.0
    )
    fp3_ref = cache_plan_fetch_reference_(
        req_scr, ref, item_offset=32, item_count=16, max_promote=4, hysteresis=0.0
    )
    assert int(fp3_act.num_misses.item()) == 0
    assert torch.equal(fp3_act.slot_ids, fp3_ref.slot_ids)
    assert torch.equal(fp3_act.miss_items, fp3_ref.miss_items)
    assert torch.equal(fp3_act.dst_slots, fp3_ref.dst_slots)
    _assert_dir_parity(act, ref)


@_GPU
def test_plan_fetch_multitier_and_unowned_items_parity() -> None:
    """Multi-tier eviction stays strictly within each item's tier and ignores item_tier == -1."""
    dev = torch.device("cuda")
    # Tier 0: 4 resident slots [0..4), Tier 1: 4 resident slots [4..8), plus item_tier=-1 excluded.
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
    # Mark pinned item 24 resident at global slot 0 (outside [slot_base, slot_base+12)).
    for d in (act, ref):
        d.item_to_slot[24] = 0

    gen = torch.Generator(device="cpu").manual_seed(739)
    for step in range(12):
        req = torch.randint(-2, 34, (16,), generator=gen, dtype=torch.int32).to(dev)
        fp_act = cache_plan_fetch_(
            req, act, max_promote=3, decay=0.92, hysteresis=1.05 if step % 2 == 0 else 0.5
        )
        fp_ref = cache_plan_fetch_reference_(
            req, ref, max_promote=3, decay=0.92, hysteresis=1.05 if step % 2 == 0 else 0.5
        )
        assert torch.equal(fp_act.slot_ids, fp_ref.slot_ids)
        assert torch.equal(fp_act.miss_items, fp_ref.miss_items)
        assert torch.equal(fp_act.dst_slots, fp_ref.dst_slots)
        assert torch.equal(fp_act.num_misses, fp_ref.num_misses)
        _assert_dir_parity(act, ref)

        # Tier invariants: every resident slot [0..4) holds tier 0, [4..8) holds tier 1,
        # pinned item 24 stays at slot 0, and unowned absent items 25..31 stay -1.
        s2i = act.slot_to_item.cpu().tolist()
        for s in range(4):
            if s2i[s] >= 0:
                assert item_tier[s2i[s]] == 0
        for s in range(4, 8):
            if s2i[s] >= 0:
                assert item_tier[s2i[s]] == 1
        assert int(act.item_to_slot[24].item()) == 0
        assert torch.all(act.item_to_slot[25:] == -1)


@_GPU
def test_plan_fetch_and_waves_multi_tile_parity() -> None:
    """Verify multi-tile (>512 requests) parity for both cache_plan_fetch_ and cache_plan_waves_."""
    dev = torch.device("cuda")
    num_items = 1024
    item_tier = [0 if i % 2 == 0 else 1 for i in range(num_items)]
    # Mark every 17th item unowned (-1).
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
    fp_act = cache_plan_fetch_(req, act, item_offset=256, item_count=512, max_promote=10)
    fp_ref = cache_plan_fetch_reference_(req, ref, item_offset=256, item_count=512, max_promote=10)
    assert torch.equal(fp_act.slot_ids, fp_ref.slot_ids)
    assert torch.equal(fp_act.miss_items, fp_ref.miss_items)
    assert torch.equal(fp_act.dst_slots, fp_ref.dst_slots)
    assert torch.equal(fp_act.num_misses, fp_ref.num_misses)
    _assert_dir_parity(act, ref)

    # Transition from decode fetch (with persistent scratch populated) to prefill wave plan:
    # cache_plan_waves_ must unconditionally clear stale scratch before scanning!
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
            out_miss_items=out_m_act,
            out_num_misses=out_n_act,
        )
    assert launched == ["slot_cache_directory_plan_waves_kernel"]
    wp_ref = cache_plan_waves_reference_(
        req,
        ref,
        item_offset=256,
        item_count=512,
        update_stats=True,
        decay=0.98,
        out_miss_items=out_m_ref,
        out_num_misses=out_n_ref,
    )
    assert wp_act.miss_items is out_m_act
    assert wp_act.num_misses is out_n_act
    assert torch.equal(wp_act.miss_items, wp_ref.miss_items)
    assert torch.equal(wp_act.num_misses, wp_ref.num_misses)
    _assert_dir_parity(act, ref)

    # Verify cache_build_wave_map_ across waves (including double_buffer=True and past-end waves)
    # without mutating act.item_to_slot!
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
        initial_resident_items=[0, 1, 2],  # slot 3 is empty
    )
    # Put item 10 into scratch via fetch with promote=False.
    fp = cache_plan_fetch_(torch.tensor([10, 11], dtype=torch.int32, device=dev), d, promote=False)
    assert int(fp.num_misses.item()) == 2
    assert int(d.item_to_slot[10].item()) >= d.slot_base + d.num_resident

    # Promote scratch item 10 into resident slot 0 (evicting 0) and item 12 into empty slot 3.
    d.commit_resident_([10, 12], [0, 3])
    assert int(d.item_to_slot[0].item()) == -1
    assert int(d.item_to_slot[10].item()) == d.slot_base + 0
    assert int(d.item_to_slot[12].item()) == d.slot_base + 3
    assert d.slot_to_item.cpu().tolist() == [10, 1, 2, 12]
    # Scratch slot previously holding 10 must be cleared!
    scr_items = d.directory_tensors()[2].cpu().tolist()
    assert 10 not in scr_items
    assert 11 in scr_items

    # Swap two resident items via GPU tensor inputs: item 10 (slot 0) <-> item 1 (slot 1).
    d.commit_resident_(
        torch.tensor([10, 1], dtype=torch.int32, device=dev),
        torch.tensor([1, 0], dtype=torch.int32, device=dev),
    )
    assert d.slot_to_item.cpu().tolist() == [1, 10, 2, 12]
    assert int(d.item_to_slot[1].item()) == d.slot_base + 0
    assert int(d.item_to_slot[10].item()) == d.slot_base + 1

    # Move resident item 10 from slot 1 to slot 2 (vacating slot 1 and evicting item 2):
    # empty_cursor must lower so the next fetch fills vacated slot 1 instead of evicting!
    d.commit_resident_([10], [2])
    assert d.slot_to_item.cpu().tolist() == [1, -1, 10, 12]
    assert int(d.item_to_slot[2].item()) == -1
    fp_fill = cache_plan_fetch_(
        torch.tensor([20], dtype=torch.int32, device=dev), d, max_promote=1, hysteresis=1000.0
    )
    assert int(fp_fill.num_misses.item()) == 1
    assert int(fp_fill.dst_slots[0].item()) == 1
    assert d.slot_to_item.cpu().tolist() == [1, 20, 10, 12]

    # Aliasing guard on commit_resident_.
    with pytest.raises(ValueError, match="must not alias"):
        d.commit_resident_(
            d.slot_to_item, torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
        )

    # Lifecycle resets.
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


def _build_five_slab_scatter_fixture(dev: torch.device):
    """Build 5 diverse slabs (fixed, 1-D offset, odd-tail item_bytes, strided, multi-tile)."""
    gen = torch.Generator(device="cpu").manual_seed(9001)
    num_items = 20
    num_dst_slots = 12
    chunk_slots = 4
    guard_bytes = 64

    # 5 slabs (>3 so multi-group fusion 3 + 2 is exercised!):
    # 0: 2-D 16B-aligned fixed slab (4096 B)
    # 1: 1-D byte arena with dst_offsets + 4B-aligned variable item_bytes (up to 6144 B)
    # 2: 1-D byte arena with unaligned odd item_bytes (0..768 B, tests tail bytes + 0-byte!)
    # 3: 2-D fixed slab with non-trivial 4B-aligned row stride (524 B width, 540 B stride)
    # 4: 2-D fixed slab (20480 B > 16384 B, multi-tile)
    src0 = torch.randint(1, 255, (chunk_slots, 4096), generator=gen, dtype=torch.uint8).pin_memory()
    src1 = torch.randint(1, 255, (chunk_slots, 6144), generator=gen, dtype=torch.uint8).pin_memory()
    src2 = torch.randint(1, 255, (chunk_slots, 768), generator=gen, dtype=torch.uint8).pin_memory()
    src3_backing = torch.randint(
        1, 255, (chunk_slots, 540), generator=gen, dtype=torch.uint8
    ).pin_memory()
    src3 = src3_backing[:, :524]
    src4 = torch.randint(
        1, 255, (chunk_slots, 20480), generator=gen, dtype=torch.uint8
    ).pin_memory()

    ib1_vals = [((i * 384 + 128) % 6144) or 256 for i in range(num_items)]
    ib2_vals = [0, 1, 2, 3, 4, 5, 255, 256, 257, 258, 259, 511, 513, 765, 767, 768, 7, 13, 19, 31]
    ib1 = torch.tensor(ib1_vals, dtype=torch.int32, device=dev)
    ib2 = torch.tensor(ib2_vals, dtype=torch.int32, device=dev)

    offs1_list, guards1, total1 = _guarded_offsets([6144] * num_dst_slots, guard_bytes)
    offs2_list, guards2, total2 = _guarded_offsets([768] * num_dst_slots, guard_bytes)
    dst_offs1 = torch.tensor(offs1_list, dtype=torch.int64, device=dev)
    dst_offs2 = torch.tensor(offs2_list, dtype=torch.int64, device=dev)

    def _make_dsts() -> list[torch.Tensor]:
        d3_back = torch.full((num_dst_slots, 540), 0xCD, dtype=torch.uint8, device=dev)
        return [
            torch.full((num_dst_slots, 4096), 0xAB, dtype=torch.uint8, device=dev),
            torch.full((total1,), 0xAB, dtype=torch.uint8, device=dev),
            torch.full((total2,), 0xAB, dtype=torch.uint8, device=dev),
            d3_back[:, :524],
            torch.full((num_dst_slots, 20480), 0xAB, dtype=torch.uint8, device=dev),
        ]

    srcs = [src0, src1, src2, src3, src4]
    do_list: list[torch.Tensor | None] = [None, dst_offs1, dst_offs2, None, None]
    ib_list: list[torch.Tensor | None] = [None, ib1, ib2, None, None]
    return srcs, do_list, ib_list, _make_dsts, guards1, guards2, offs2_list, ib2_vals


@_GPU
def test_scatter_slabs_indexed_parity_guards_and_empty_noop() -> None:
    """Verify indexed scatter parity across 5 slabs, odd item_bytes tails, guards, and no-ops."""
    dev = torch.device("cuda")
    srcs, do_list, ib_list, make_dsts, guards1, guards2, offs2_list, ib2_vals = (
        _build_five_slab_scatter_fixture(dev)
    )
    chunk_slots = 4
    dst_act = make_dsts()
    dst_ref = [t.clone() for t in dst_act]

    # Indexed mode across two chunks (total 6 misses out of plan_cap=10, including tail chunk of 2).
    item_ids = torch.tensor([0, 1, 2, 3, 7, 8, -1, -1, -1, -1], dtype=torch.int32, device=dev)
    dst_slots = torch.tensor([11, 2, 5, 0, 9, 4, -1, -1, -1, -1], dtype=torch.int32, device=dev)
    num_t = torch.tensor([6], dtype=torch.int32, device=dev)

    for slice_start in (0, 4, 8):  # slice_start=8 is empty past num_items=6!
        snap_before = [t.clone() for t in dst_act] if slice_start == 8 else []
        with capture_triton_launches() as launched:
            cache_scatter_slabs_(
                srcs,
                dst_act,
                num_items=num_t,
                dst_offsets=do_list,
                item_ids=item_ids,
                item_bytes=ib_list,
                dst_slots=dst_slots,
                slice_start=slice_start,
                slice_len=chunk_slots,
            )
        # 5 slabs fuse into 2 launches (3 + 2).
        assert launched == [
            "slot_cache_scatter_slabs_u32_kernel",
            "slot_cache_scatter_slabs_u32_kernel",
        ]
        cache_scatter_slabs_reference_(
            srcs,
            dst_ref,
            num_items=num_t,
            dst_offsets=do_list,
            item_ids=item_ids,
            item_bytes=ib_list,
            dst_slots=dst_slots,
            slice_start=slice_start,
            slice_len=chunk_slots,
        )
        if slice_start == 8:
            for a, b in zip(dst_act, snap_before, strict=True):
                assert torch.equal(a, b)

    for a, r in zip(dst_act, dst_ref, strict=True):
        assert torch.equal(a, r)

    # Guard bytes and uncopied padding bytes after item_bytes[e] remain untouched 0xAB!
    for lo, hi in guards1:
        assert torch.all(dst_act[1][lo:hi] == 0xAB)
    for lo, hi in guards2:
        assert torch.all(dst_act[2][lo:hi] == 0xAB)
    for idx, slot in ((0, 11), (1, 2), (2, 5), (3, 0), (4, 9), (5, 4)):
        e = int(item_ids[idx].item())
        off2 = offs2_list[slot]
        nb2 = ib2_vals[e]
        assert torch.all(dst_act[2][off2 + nb2 : off2 + 768] == 0xAB)


@_GPU
def test_scatter_slabs_contiguous_wave_mode_parity() -> None:
    """Verify contiguous wave-mode scatter parity (dst_slots=None, dst_slot_start) across chunks."""
    dev = torch.device("cuda")
    srcs, do_list, ib_list, make_dsts, *_ = _build_five_slab_scatter_fixture(dev)
    dst_w_act = make_dsts()
    dst_w_ref = [t.clone() for t in dst_w_act]
    wave_ids = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32, device=dev)
    wave_num = torch.tensor([6], dtype=torch.int32, device=dev)
    for chunk_i, (s_start, s_len) in enumerate(((0, 4), (4, 2))):
        cache_scatter_slabs_(
            srcs,
            dst_w_act,
            num_items=wave_num,
            dst_offsets=do_list,
            item_ids=wave_ids,
            item_bytes=ib_list,
            dst_slots=None,
            dst_slot_start=6 + chunk_i * 4,
            slice_start=s_start,
            slice_len=s_len,
        )
        cache_scatter_slabs_reference_(
            srcs,
            dst_w_ref,
            num_items=wave_num,
            dst_offsets=do_list,
            item_ids=wave_ids,
            item_bytes=ib_list,
            dst_slots=None,
            dst_slot_start=6 + chunk_i * 4,
            slice_start=s_start,
            slice_len=s_len,
        )
    for a, r in zip(dst_w_act, dst_w_ref, strict=True):
        assert torch.equal(a, r)


@_GPU
def test_directory_and_scatter_opcheck() -> None:
    """Verify torch.library.opcheck across all four directory and slab-scatter custom_ops."""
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
    wmap_buf = torch.empty((64,), dtype=torch.int32, device=dev)
    src = torch.randint(1, 255, (4, 256), dtype=torch.uint8, pin_memory=True)
    dst_slab = torch.zeros((12, 256), dtype=torch.uint8, device=dev)
    ib = torch.full((64,), 192, dtype=torch.int32, device=dev)
    req = torch.tensor([0, 1, 10, 11], dtype=torch.int32, device=dev)

    torch.library.opcheck(
        torch.ops.piper_kernels.cache_plan_fetch_.default,
        (
            req,
            *d_compile.directory_tensors(),
            None,
            None,
            ctrl[1:],
            dst_slots_buf,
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
    torch.library.opcheck(
        torch.ops.piper_kernels.cache_scatter_slabs_.default,
        ([src], [dst_slab], [None], [256], [ib], ctrl[1:], dst_slots_buf, ctrl[:1], 0, 0, 4),
    )


@_GPU
def test_directory_and_scatter_torch_compile_fullgraph() -> None:
    """Verify torch.compile(fullgraph=True, dynamic=True) over decode, wave, and scatter ops."""
    dev = torch.device("cuda")
    src = torch.randint(1, 255, (4, 256), dtype=torch.uint8, pin_memory=True)
    ib = torch.full((64,), 192, dtype=torch.int32, device=dev)
    d_act, d_ref = _make_dir_pair(
        num_items=64,
        num_resident=8,
        num_scratch=4,
        device=dev,
        initial_resident_items=list(range(8)),
    )
    dst_c = torch.zeros((12, 256), dtype=torch.uint8, device=dev)
    dst_r = torch.zeros((12, 256), dtype=torch.uint8, device=dev)

    with torch.inference_mode():
        inf_ctrl = torch.empty((1 + 16,), dtype=torch.int32, device=dev)
        inf_ctrl_num = inf_ctrl[:1]
        inf_ctrl_miss = inf_ctrl[1:]
        inf_dst_slots = torch.empty((16,), dtype=torch.int32, device=dev)
        inf_wmap = torch.empty((64,), dtype=torch.int32, device=dev)

        def _decode_step(ids: torch.Tensor) -> torch.Tensor:
            fp = cache_plan_fetch_(
                ids,
                d_act,
                item_offset=0,
                item_count=32,
                max_promote=2,
                out_num_misses=inf_ctrl_num,
                out_miss_items=inf_ctrl_miss,
                out_dst_slots=inf_dst_slots,
            )
            cache_scatter_slabs_(
                [src],
                [dst_c],
                num_items=fp.num_misses,
                item_ids=fp.miss_items,
                item_bytes=[ib],
                dst_slots=fp.dst_slots,
                slice_start=0,
                slice_len=4,
            )
            return fp.slot_ids

        def _wave_step(ids: torch.Tensor) -> torch.Tensor:
            wp = cache_plan_waves_(
                ids,
                d_act,
                item_offset=0,
                item_count=32,
                out_num_misses=inf_ctrl_num,
                out_miss_items=inf_ctrl_miss,
            )
            wmap = cache_build_wave_map_(wp, d_act, wave=0, out=inf_wmap, double_buffer=True)
            cache_scatter_slabs_(
                [src],
                [dst_c],
                num_items=wp.num_misses,
                item_ids=wp.miss_items,
                item_bytes=[ib],
                dst_slots=None,
                dst_slot_start=d_act.num_resident,
                slice_start=0,
                slice_len=2,
            )
            return wmap

        compiled_decode = torch.compile(_decode_step, fullgraph=True, dynamic=True)
        compiled_wave = torch.compile(_wave_step, fullgraph=True, dynamic=True)
        for ids_list in ([0, 1, 12, 13], [2, 12, 14, 15, 16, 17]):
            ids_t = torch.tensor(ids_list, dtype=torch.int32, device=dev)
            slots_act = compiled_decode(ids_t)
            fp_r = cache_plan_fetch_reference_(
                ids_t, d_ref, item_offset=0, item_count=32, max_promote=2
            )
            cache_scatter_slabs_reference_(
                [src],
                [dst_r],
                num_items=fp_r.num_misses,
                item_ids=fp_r.miss_items,
                item_bytes=[ib],
                dst_slots=fp_r.dst_slots,
                slice_start=0,
                slice_len=4,
            )
            assert torch.equal(slots_act, fp_r.slot_ids)
            assert torch.equal(dst_c, dst_r)
            _assert_dir_parity(d_act, d_ref)

        ids_w = torch.tensor([0, 20, 21, 22, 23], dtype=torch.int32, device=dev)
        wm_c = compiled_wave(ids_w)
        wp_r = cache_plan_waves_reference_(ids_w, d_ref, item_offset=0, item_count=32)
        wm_r = cache_build_wave_map_reference_(wp_r, d_ref, wave=0, double_buffer=True)
        cache_scatter_slabs_reference_(
            [src],
            [dst_r],
            num_items=wp_r.num_misses,
            item_ids=wp_r.miss_items,
            item_bytes=[ib],
            dst_slots=None,
            dst_slot_start=d_ref.num_resident,
            slice_start=0,
            slice_len=2,
        )
        assert torch.equal(wm_c, wm_r)
        assert torch.equal(dst_c, dst_r)
        _assert_dir_parity(d_act, d_ref)


@_GPU
def test_directory_and_scatter_cuda_graph_replay() -> None:
    """Verify CUDA Graph capture and replay with changing inputs and zero host syncs."""
    dev = torch.device("cuda")
    src = torch.randint(1, 255, (4, 256), dtype=torch.uint8, pin_memory=True)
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
        g_dst = torch.zeros((10, 256), dtype=torch.uint8, device=dev)
        g_dst_ref = torch.zeros((10, 256), dtype=torch.uint8, device=dev)
        g_out_slots = torch.empty((4,), dtype=torch.int32, device=dev)

        # Warmup on side stream before graph capture.
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            fp0 = cache_plan_fetch_(
                g_req,
                d_g,
                max_promote=2,
                out_num_misses=g_ctrl_num,
                out_miss_items=g_ctrl_miss,
                out_dst_slots=g_dst_slots,
            )
            cache_scatter_slabs_(
                [src], [g_dst], num_items=fp0.num_misses, dst_slots=fp0.dst_slots, slice_len=4
            )
        torch.cuda.current_stream(dev).wait_stream(s)

        # Sync reference state with warmup step.
        fp0_r = cache_plan_fetch_reference_(g_req, d_gref, max_promote=2)
        cache_scatter_slabs_reference_(
            [src], [g_dst_ref], num_items=fp0_r.num_misses, dst_slots=fp0_r.dst_slots, slice_len=4
        )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fp_g = cache_plan_fetch_(
                g_req,
                d_g,
                max_promote=2,
                out_num_misses=g_ctrl_num,
                out_miss_items=g_ctrl_miss,
                out_dst_slots=g_dst_slots,
            )
            g_out_slots.copy_(fp_g.slot_ids)
            cache_scatter_slabs_(
                [src], [g_dst], num_items=fp_g.num_misses, dst_slots=fp_g.dst_slots, slice_len=4
            )

        for next_ids in ([8, 9, 12, 13], [12, 13, 14, 15], [0, 12, 14, 15]):
            g_req.copy_(torch.tensor(next_ids, dtype=torch.int32, device=dev))
            graph.replay()
            torch.cuda.synchronize()
            fp_r = cache_plan_fetch_reference_(g_req, d_gref, max_promote=2)
            cache_scatter_slabs_reference_(
                [src], [g_dst_ref], num_items=fp_r.num_misses, dst_slots=fp_r.dst_slots, slice_len=4
            )
            assert torch.equal(g_out_slots, fp_r.slot_ids)
            assert torch.equal(g_dst, g_dst_ref)
            _assert_dir_parity(d_g, d_gref)


@_GPU
def test_directory_edge_cases_empty_and_oversized_buffers() -> None:
    """Cover empty requests, zero resident/scratch, and oversized output buffers."""
    dev = torch.device("cuda")

    # Scratch-only (num_resident=0) and resident-only (num_scratch=0) directories + empty requests.
    scr_only, scr_ref = _make_dir_pair(num_items=16, num_resident=0, num_scratch=4, device=dev)
    empty_req = torch.empty((0,), dtype=torch.int32, device=dev)
    out_m = torch.full((32,), 7, dtype=torch.int32, device=dev)
    out_d = torch.full((32,), 7, dtype=torch.int32, device=dev)
    out_n = torch.full((1,), 7, dtype=torch.int32, device=dev)
    fp_empty = cache_plan_fetch_(
        empty_req, scr_only, out_miss_items=out_m, out_dst_slots=out_d, out_num_misses=out_n
    )
    fp_empty_ref = cache_plan_fetch_reference_(
        empty_req,
        scr_ref,
        out_miss_items=torch.empty((32,), dtype=torch.int32, device=dev),
        out_dst_slots=torch.empty((32,), dtype=torch.int32, device=dev),
        out_num_misses=torch.empty((1,), dtype=torch.int32, device=dev),
    )
    assert fp_empty.slot_ids.shape == (0,)
    assert int(fp_empty.num_misses.item()) == 0
    assert torch.all(fp_empty.miss_items == -1)
    assert torch.all(fp_empty.dst_slots == -1)
    assert torch.equal(fp_empty.miss_items, fp_empty_ref.miss_items)
    _assert_dir_parity(scr_only, scr_ref)

    # Oversized out buffer (length 64 > block_q=16) on small request (4 IDs) + item_count=0.
    req4 = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev)
    big_m = torch.full((64,), 99, dtype=torch.int32, device=dev)
    big_d = torch.full((64,), 99, dtype=torch.int32, device=dev)
    fp_zero_cnt = cache_plan_fetch_(
        req4, scr_only, item_offset=4, item_count=0, out_miss_items=big_m, out_dst_slots=big_d
    )
    assert torch.all(fp_zero_cnt.slot_ids == -1)
    assert int(fp_zero_cnt.num_misses.item()) == 0
    assert torch.all(big_m == -1)
    assert torch.all(big_d == -1)

    wp_oversized = cache_plan_waves_(
        req4,
        scr_only,
        out_miss_items=big_m,
        out_num_misses=out_n,
    )
    assert int(wp_oversized.num_misses.item()) == 4
    assert wp_oversized.miss_items[:4].cpu().tolist() == [1, 2, 3, 4]
    assert torch.all(wp_oversized.miss_items[4:] == -1)

    # Resident-only directory (num_scratch=0) with promote=False emits 0 misses cleanly.
    res_only, res_ref = _make_dir_pair(
        num_items=16, num_resident=4, num_scratch=0, device=dev, initial_resident_items=[0, 1, 2, 3]
    )
    fp_ro = cache_plan_fetch_(req4, res_only, promote=False)
    fp_ro_ref = cache_plan_fetch_reference_(req4, res_ref, promote=False)
    assert int(fp_ro.num_misses.item()) == 0
    assert torch.equal(fp_ro.slot_ids, fp_ro_ref.slot_ids)
    _assert_dir_parity(res_only, res_ref)


@_GPU
def test_directory_and_scatter_gpu_safety_guards() -> None:
    """Aliasing, unpinned src_slabs, and autograd fail before mutating GPU state."""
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
            out_miss_items=res_only.item_to_slot[:4],
            out_dst_slots=torch.empty((4,), dtype=torch.int32, device=dev),
        )
    assert torch.equal(res_only.item_to_slot, snap_i2s)

    # Wave planning with update_stats=False must still reject output aliasing with policy state.
    res_only.ewma.fill_(3.25)
    snap_ewma = res_only.ewma.clone()
    snap_state = res_only.directory_tensors()[4].clone()
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_waves_(
            req4,
            res_only,
            update_stats=False,
            out_miss_items=res_only.ewma.view(torch.int32)[:4],
        )
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_waves_(
            req4,
            res_only,
            update_stats=False,
            out_num_misses=res_only.directory_tensors()[4].view(torch.int32)[:1],
        )
    # Wave planning must also reject output aliasing with hidden directory storage (slot_to_item).
    snap_s2i = res_only.slot_to_item.clone()
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_waves_(req4, res_only, out_miss_items=res_only.slot_to_item)
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_waves_(req4, res_only, out_num_misses=res_only.slot_to_item[:1])
    assert torch.equal(res_only.slot_to_item, snap_s2i)
    assert torch.equal(res_only.ewma, snap_ewma)
    assert torch.equal(res_only.directory_tensors()[4], snap_state)

    # cache_build_wave_map_ must reject out overlapping any directory-owned storage.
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

    unpinned = torch.zeros((2, 64), dtype=torch.uint8)
    dst = torch.full((4, 64), 0x55, dtype=torch.uint8, device=dev)
    num = torch.tensor([2], dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="pinned CPU memory"):
        cache_scatter_slabs_([unpinned], [dst], num_items=num)
    assert torch.all(dst == 0x55)

    pinned = torch.zeros((2, 64), dtype=torch.uint8, pin_memory=True)
    with pytest.raises(ValueError, match="must not alias"):
        cache_scatter_slabs_([pinned, pinned], [dst, dst], num_items=num)
    assert torch.all(dst == 0x55)

    # Autograd rejection on directory tensors.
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


@_GPU
def test_directory_ewma_renorm_sampled_large_tier_and_int64_bounds() -> None:
    """Cover EWMA inverse-scale renorm (>2^24), large-tier sampling (>32), and int64 non-wrap."""
    dev = torch.device("cuda")
    # 1. Global inverse-scale renormalization with aggressive decay=0.1 across 10 steps (>10^10).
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
        fp_a = cache_plan_fetch_(req, act, max_promote=2, decay=0.1, hysteresis=0.5)
        fp_r = cache_plan_fetch_reference_(req, ref, max_promote=2, decay=0.1, hysteresis=0.5)
        assert torch.equal(fp_a.slot_ids, fp_r.slot_ids)
        assert fp_a.slot_ids[2].item() == -1  # 1<<32 must not wrap into item 0
        assert fp_a.slot_ids[3].item() == -1
        assert torch.equal(fp_a.miss_items, fp_r.miss_items)
        assert torch.equal(fp_a.dst_slots, fp_r.dst_slots)
        _assert_dir_parity(act, ref)

    # 2. Large resident tier (>32 -> Murmur3-fmix32 sampling) + all-pinned linear fallback.
    big_a, big_r = _make_dir_pair(
        num_items=128,
        num_resident=48,
        num_scratch=4,
        device=dev,
        initial_resident_items=list(range(48)),
    )
    # Request 40 resident slots + 4 offloaded misses -> exercises sampled victims & linear fallback.
    req_big = torch.tensor([*range(40), 50, 51, 52, 53], dtype=torch.int32, device=dev)
    for _ in range(4):
        fp_ba = cache_plan_fetch_(req_big, big_a, max_promote=3, decay=0.95, hysteresis=0.0)
        fp_br = cache_plan_fetch_reference_(
            req_big, big_r, max_promote=3, decay=0.95, hysteresis=0.0
        )
        assert torch.equal(fp_ba.slot_ids, fp_br.slot_ids)
        assert torch.equal(fp_ba.miss_items, fp_br.miss_items)
        assert torch.equal(fp_ba.dst_slots, fp_br.dst_slots)
        _assert_dir_parity(big_a, big_r)
