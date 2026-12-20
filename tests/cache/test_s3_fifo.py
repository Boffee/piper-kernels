"""Unit, parity, compile, and CUDA Graph tests for host-less S3-FIFO ``SlotDirectory`` ops."""

from __future__ import annotations

import pytest
import torch
from _accelerators import rdna4_available, sm80_plus_available
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.cache import (
    ExchangePlan,
    SlotDirectory,
    cache_plan_fetch_,
    cache_plan_put_,
    slot_directory_storage_specs,
)
from piper_kernels.cache._slot_cache.reference import (
    cache_plan_fetch_reference_,
    cache_plan_put_reference_,
)

_HAS_GPU = sm80_plus_available() or rdna4_available()
_GPU = pytest.mark.skipif(
    not _HAS_GPU, reason="requires NVIDIA SM80+ or AMD RDNA4 (gfx1200/gfx1201) GPU"
)


def _make_s3_pair(
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int,
    prepopulate: bool,
    device: torch.device,
    slot_base: int = 0,
) -> tuple[SlotDirectory, SlotDirectory]:
    res_items: list[int] | None = list(range(num_resident)) if prepopulate else None
    dirs = [
        SlotDirectory.empty(
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            policy="s3_fifo",
            device=device,
            slot_base=slot_base,
            initial_resident_items=res_items,
        )
        for _ in range(2)
    ]
    return dirs[0], dirs[1]


def _assert_s3_equal(a: SlotDirectory, b: SlotDirectory) -> None:
    for t_a, t_b in zip(a.directory_tensors(), b.directory_tensors(), strict=True):
        assert torch.equal(t_a, t_b)


def _req_t(t: torch.Tensor | None) -> torch.Tensor:
    assert t is not None
    return t


def _assert_plan_equal(a: ExchangePlan, b: ExchangePlan) -> None:
    assert torch.equal(a.num_ops, b.num_ops)
    for field in ("slot_ids", "fetch_items", "evict_items", "src_indices", "dst_slots"):
        va = getattr(a, field)
        vb = getattr(b, field)
        if va is None:
            assert vb is None, f"field {field} mismatch: None vs Tensor"
        else:
            assert vb is not None, f"field {field} mismatch: Tensor vs None"
            assert torch.equal(va, vb), f"field {field} mismatch"


_assert_fetch_plan_equal = _assert_plan_equal
_assert_put_plan_equal = _assert_plan_equal


def _verify_s3_invariants(directory: SlotDirectory) -> None:
    i2s = directory.item_to_slot.cpu().tolist()
    s2i = directory.slot_to_item.cpu().tolist()
    scr_items = directory.directory_tensors()[2].cpu().tolist()
    meta = directory.directory_tensors()[4][:11].cpu().tolist()
    s_len, m_len, free_top, scr_used = meta[2], meta[5], meta[9], meta[10]
    assert s_len + m_len + free_top == directory.num_resident
    assert 0 <= scr_used <= directory.num_scratch
    assert all(x >= 0 for x in scr_items[:scr_used])
    assert all(x == -1 for x in scr_items[scr_used:])
    sb = directory.slot_base
    for local_s, occ in enumerate(s2i):
        if occ >= 0:
            assert i2s[occ] == sb + local_s
    for s_idx, occ in enumerate(scr_items[:scr_used]):
        assert i2s[occ] == sb + directory.num_resident + s_idx


# ---------------------------------------------------------------------------
# Pure-CPU / meta / FakeTensorMode contract & validation tests
# ---------------------------------------------------------------------------


def test_s3_fifo_storage_specs_and_meta_fake_tracing() -> None:
    """Storage specs, meta, and FakeTensorMode tracing work on CPU without GPU probes."""
    for n_res, exp_rings in ((0, 0), (1, 2), (2, 5), (20, 58)):
        specs = slot_directory_storage_specs(
            num_items=32, num_resident=n_res, num_scratch=2, policy="s3_fifo"
        )
        assert specs.tensors["s3_state"] == ((11 + exp_rings + 32,), torch.int32)
        assert specs.tensors["s3_flags"] == ((32,), torch.uint8)
        assert specs.tensors["s3_stamp"] == ((n_res,), torch.int64)

    meta_dir = SlotDirectory.empty(
        num_items=16, num_resident=8, num_scratch=2, policy="s3_fifo", device="meta"
    )
    req_m = torch.empty((2, 4), dtype=torch.int64, device="meta")
    fp_m = cache_plan_fetch_(req_m, meta_dir, record_evictions=True)
    assert isinstance(fp_m, ExchangePlan)
    assert (_req_t(fp_m.slot_ids).shape, _req_t(fp_m.slot_ids).dtype) == ((2, 4), torch.int32)
    assert (
        _req_t(fp_m.fetch_items).shape,
        _req_t(fp_m.dst_slots).shape,
        _req_t(fp_m.evict_items).shape,
    ) == ((8,), (8,), (8,))
    assert fp_m.num_ops.shape == (1,)

    pp_m = cache_plan_put_(torch.empty((3,), dtype=torch.int32, device="meta"), meta_dir)
    assert isinstance(pp_m, ExchangePlan)
    assert (_req_t(pp_m.slot_ids).shape, _req_t(pp_m.slot_ids).dtype) == ((3,), torch.int32)
    assert (
        _req_t(pp_m.src_indices).shape,
        _req_t(pp_m.dst_slots).shape,
        _req_t(pp_m.evict_items).shape,
    ) == ((3,), (3,), (3,))
    assert pp_m.num_ops.shape == (1,)

    with FakeTensorMode():
        specs = slot_directory_storage_specs(
            num_items=16, num_resident=8, num_scratch=2, policy="s3_fifo"
        )
        tensors = {
            k: torch.empty(sh, dtype=dt, device="cuda:0") for k, (sh, dt) in specs.tensors.items()
        }
        f_dir = SlotDirectory.from_tensors(
            tensors=tensors,
            num_items=16,
            num_resident=8,
            num_scratch=2,
            policy="s3_fifo",
        )
        out_f = cache_plan_fetch_(
            torch.empty((4,), dtype=torch.int32, device="cuda:0"), f_dir, record_evictions=True
        )
        assert out_f.slot_ids is not None
        assert out_f.slot_ids.shape == (4,)
        assert out_f.slot_ids.device.type == "cuda"
        assert out_f.evict_items is not None
        out_p = cache_plan_put_(torch.empty((2,), dtype=torch.int64, device="cuda:0"), f_dir)
        assert out_p.slot_ids is not None
        assert out_p.slot_ids.shape == (2,)
        assert out_p.slot_ids.device.type == "cuda"

        empty_f = SlotDirectory.empty(
            num_items=8192, num_resident=4096, policy="s3_fifo", device="cuda:0"
        )
        empty_f.clear_scratch_()
        empty_f.reset_scores_()
        empty_f.reset_()
        pop_f = SlotDirectory.empty(
            num_items=16,
            num_resident=8,
            num_scratch=2,
            policy="s3_fifo",
            device="cuda:0",
            initial_resident_items=[0, 1, 2],
        )
        assert pop_f.num_resident == 8
        with pytest.raises(ValueError, match="concrete tensor or Python sequence"):
            SlotDirectory.empty(
                num_items=16,
                num_resident=8,
                num_scratch=2,
                policy="s3_fifo",
                device="cuda:0",
                initial_resident_items=torch.empty((4,), dtype=torch.int32, device="cuda:0"),
            )


def test_s3_fifo_validation_on_meta() -> None:
    """Validate slot_base bounds, subrange bounds, and output capacity checks before mutation."""
    with pytest.raises(ValueError, match="fit in signed int32"):
        SlotDirectory.empty(
            num_items=8,
            num_resident=4,
            policy="s3_fifo",
            slot_base=(1 << 31) - 3,
            device="meta",
        )
    s3_dir = SlotDirectory.empty(
        num_items=8, num_resident=4, num_scratch=2, policy="s3_fifo", device="meta"
    )
    ids = torch.empty((4,), dtype=torch.int32, device="meta")
    with pytest.raises(ValueError, match="item_offset \\+ item_count"):
        cache_plan_put_(ids, s3_dir, item_offset=6, item_count=4)
    with pytest.raises(ValueError, match="out_src_indices length"):
        cache_plan_put_(
            ids,
            s3_dir,
            out_src_indices=torch.empty((2,), dtype=torch.int32, device="meta"),
            out_dst_slots=torch.empty((2,), dtype=torch.int32, device="meta"),
            out_evict_items=torch.empty((2,), dtype=torch.int32, device="meta"),
        )


# ---------------------------------------------------------------------------
# Live GPU parity, invariants, compile, and CUDA Graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize(
    ("prepopulate", "num_resident"),
    [
        (False, 0),
        (False, 1),
        (True, 1),
        (True, 2),
        (False, 12),
        (True, 12),
    ],
)
def test_gpu_s3_fifo_plan_fetch_parity_and_invariants(prepopulate: bool, num_resident: int) -> None:
    """Bit-for-bit GPU vs reference parity across warmup/prepop, evictions, and edge capacities."""
    dev = torch.device("cuda:0")
    num_items = 28
    num_scratch = 4
    gpu_d, ref_d = _make_s3_pair(
        num_items=num_items,
        num_resident=num_resident,
        num_scratch=num_scratch,
        prepopulate=prepopulate,
        device=dev,
    )
    gen = torch.Generator(device="cpu").manual_seed(4242 + num_resident)
    for step in range(25):
        hot = torch.randint(0, 4, (2,), generator=gen)
        med = torch.randint(4, 12, (2,), generator=gen)
        noise = torch.randint(12, num_items, (2,), generator=gen)
        req_cpu = torch.cat([hot, med, noise, torch.tensor([-1, num_items + 5], dtype=torch.int64)])
        req = req_cpu.to(device=dev, dtype=torch.int64 if step % 2 == 0 else torch.int32)
        promote = (step % 7) != 0
        max_p = None if step % 3 != 0 else 2
        rec_ev = (step % 2) == 0
        fp_g = cache_plan_fetch_(
            req, gpu_d, promote=promote, max_promote=max_p, record_evictions=rec_ev
        )
        fp_r = cache_plan_fetch_reference_(
            req, ref_d, promote=promote, max_promote=max_p, record_evictions=rec_ev
        )
        _assert_fetch_plan_equal(fp_g, fp_r)
        _assert_s3_equal(gpu_d, ref_d)
        _verify_s3_invariants(gpu_d)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_ghost_promotion_and_scan_resistance() -> None:
    """Verify S3-FIFO Small filters one-hit scans and Ghost promotes recurring blocks into Main."""
    dev = torch.device("cuda:0")
    gpu_d, ref_d = _make_s3_pair(
        num_items=64, num_resident=10, num_scratch=2, prepopulate=False, device=dev
    )
    cache_plan_fetch_(torch.arange(10, dtype=torch.int32, device=dev), gpu_d)
    cache_plan_fetch_reference_(torch.arange(10, dtype=torch.int32, device=dev), ref_d)
    for _ in range(2):
        hot = torch.arange(9, dtype=torch.int32, device=dev)
        cache_plan_fetch_(hot, gpu_d)
        cache_plan_fetch_reference_(hot, ref_d)

    for scan_id in range(20, 40):
        req = torch.tensor([scan_id], dtype=torch.int32, device=dev)
        fp_g = cache_plan_fetch_(req, gpu_d, record_evictions=True)
        fp_r = cache_plan_fetch_reference_(req, ref_d, record_evictions=True)
        _assert_fetch_plan_equal(fp_g, fp_r)
        assert fp_g.evict_items is not None
        # Each one-hit scan evicts the previous Small item, never a hot Main anchor (0..8).
        ev = int(fp_g.evict_items[0].item())
        assert ev not in range(9)
    _assert_s3_equal(gpu_d, ref_d)
    for anchor in range(9):
        assert int(gpu_d.item_to_slot[anchor].item()) >= 0

    assert int(gpu_d.item_to_slot[35].item()) == -1
    req35 = torch.tensor([35], dtype=torch.int32, device=dev)
    fp35_g = cache_plan_fetch_(req35, gpu_d, record_evictions=True)
    fp35_r = cache_plan_fetch_reference_(req35, ref_d, record_evictions=True)
    _assert_fetch_plan_equal(fp35_g, fp35_r)
    assert fp35_g.slot_ids is not None
    assert int(fp35_g.slot_ids[0].item()) >= 0
    cache_plan_fetch_(req35, gpu_d)
    cache_plan_fetch_reference_(req35, ref_d)
    for scan_id in range(40, 45):
        req = torch.tensor([scan_id], dtype=torch.int32, device=dev)
        cache_plan_fetch_(req, gpu_d)
        cache_plan_fetch_reference_(req, ref_d)
    assert int(gpu_d.item_to_slot[35].item()) >= 0
    _assert_s3_equal(gpu_d, ref_d)
    _verify_s3_invariants(gpu_d)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_all_pinned_spills_to_scratch_with_evict_sentinels() -> None:
    """All-pinned resident slots spill misses to scratch with evicted_items == -1."""
    dev = torch.device("cuda:0")
    gpu_d, ref_d = _make_s3_pair(
        num_items=12, num_resident=4, num_scratch=3, prepopulate=True, device=dev
    )
    req = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64, device=dev)
    fp_g = cache_plan_fetch_(req, gpu_d, promote=True, record_evictions=True)
    fp_r = cache_plan_fetch_reference_(req, ref_d, promote=True, record_evictions=True)
    _assert_fetch_plan_equal(fp_g, fp_r)
    assert fp_g.slot_ids is not None
    assert fp_g.slot_ids[:4].cpu().tolist() == [0, 1, 2, 3]
    assert fp_g.slot_ids[4:7].cpu().tolist() == [4, 5, 6]
    assert int(fp_g.slot_ids[7].item()) == -1
    assert int(fp_g.num_ops.item()) == 3
    assert fp_g.evict_items is not None
    assert torch.all(fp_g.evict_items == -1)
    _assert_s3_equal(gpu_d, ref_d)
    _verify_s3_invariants(gpu_d)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_plan_put_parity_dedup_spills_and_subranges() -> None:
    """Test cache_plan_put_ parity: admit=True/False, dedup last-write-wins, victims, subranges."""
    dev = torch.device("cuda:0")
    gpu_d, ref_d = _make_s3_pair(
        num_items=48, num_resident=6, num_scratch=2, prepopulate=False, device=dev
    )

    # 1. Subrange put into partition [16, 32): local IDs 0..4 and 5..9 -> global 16..25.
    for lo, hi in ((0, 5), (5, 10)):
        ids_chunk = torch.arange(lo, hi, dtype=torch.int64, device=dev)
        pp_g = cache_plan_put_(ids_chunk, gpu_d, item_offset=16, item_count=16, admit=True)
        pp_r = cache_plan_put_reference_(
            ids_chunk, ref_d, item_offset=16, item_count=16, admit=True
        )
        _assert_put_plan_equal(pp_g, pp_r)
        _assert_s3_equal(gpu_d, ref_d)
        _verify_s3_invariants(gpu_d)

    # Items outside [16, 32) remain untouched.
    assert torch.all(gpu_d.item_to_slot[:16] == -1)
    assert torch.all(gpu_d.item_to_slot[32:] == -1)

    # 2. Put with duplicates (last-write-wins!), out-of-range int64 sentinels, and admit=False.
    #    Local ID 9 (global 25) is already resident -> dst_slots >= 0, evict_items == -1.
    #    Local IDs 12 (dup rows 0, 1 -> src_index=1!) & 15 are absent with admit=False ->
    #    dst_slots == -1, evict_items == global item ID (direct D2H spill!).
    assert int(gpu_d.item_to_slot[25].item()) >= 0
    ids2 = torch.tensor(
        [12, 12, 9, -1, 16, 1 << 32, -(1 << 32), 15],
        dtype=torch.int64,
        device=dev,
    )
    pp2_g = cache_plan_put_(ids2, gpu_d, item_offset=16, item_count=16, admit=False)
    pp2_r = cache_plan_put_reference_(ids2, ref_d, item_offset=16, item_count=16, admit=False)
    _assert_put_plan_equal(pp2_g, pp2_r)
    assert pp2_g.src_indices is not None
    assert pp2_g.dst_slots is not None
    assert pp2_g.evict_items is not None
    assert int(pp2_g.num_ops.item()) == 3
    assert pp2_g.src_indices[:3].cpu().tolist() == [1, 2, 7]
    assert int(pp2_g.dst_slots[0].item()) == -1
    assert int(pp2_g.evict_items[0].item()) == 16 + 12  # direct D2H spill of global 28!
    assert int(pp2_g.dst_slots[1].item()) >= 0
    assert int(pp2_g.evict_items[1].item()) == -1  # resident overwrite: 0 D2H needed!
    assert int(pp2_g.dst_slots[2].item()) == -1
    assert int(pp2_g.evict_items[2].item()) == 16 + 15  # direct D2H spill of global 31!
    assert torch.all(pp2_g.src_indices[3:] == -1)
    assert torch.all(pp2_g.dst_slots[3:] == -1)
    assert torch.all(pp2_g.evict_items[3:] == -1)
    _assert_s3_equal(gpu_d, ref_d)

    # 3. Subrange fetch verifying out-of-range local ID 16 returns -1 without touching global 32.
    req_sub = torch.tensor([9, 12, 16, -1], dtype=torch.int32, device=dev)
    fp_g = cache_plan_fetch_(req_sub, gpu_d, item_offset=16, item_count=16, record_evictions=True)
    fp_r = cache_plan_fetch_reference_(
        req_sub, ref_d, item_offset=16, item_count=16, record_evictions=True
    )
    _assert_fetch_plan_equal(fp_g, fp_r)
    assert fp_g.slot_ids is not None
    assert fp_g.slot_ids[2].item() == -1
    assert fp_g.slot_ids[3].item() == -1
    _assert_s3_equal(gpu_d, ref_d)

    # 4. Empty item_ids is a clean no-op writing num_ops = 0.
    empty_ids = torch.empty((0,), dtype=torch.int32, device=dev)
    pp_empty = cache_plan_put_(empty_ids, gpu_d)
    assert pp_empty.slot_ids is not None
    assert pp_empty.slot_ids.shape == (0,)
    assert int(pp_empty.num_ops.item()) == 0


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_slot_base_int32_max_and_reset() -> None:
    """Verify INT32_MAX slot_base endpoint and clear_scratch_/reset_scores_/reset_."""
    dev = torch.device("cuda:0")
    int32_max = (1 << 31) - 1
    slot_base = int32_max - 1
    gpu_d, ref_d = _make_s3_pair(
        num_items=6,
        num_resident=2,
        num_scratch=0,
        prepopulate=True,
        device=dev,
        slot_base=slot_base,
    )
    req = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
    _assert_fetch_plan_equal(
        cache_plan_fetch_(req, gpu_d, record_evictions=True),
        cache_plan_fetch_reference_(req, ref_d, record_evictions=True),
    )
    _assert_s3_equal(gpu_d, ref_d)

    ids = torch.tensor([1, 3], dtype=torch.int64, device=dev)
    _assert_put_plan_equal(cache_plan_put_(ids, gpu_d), cache_plan_put_reference_(ids, ref_d))
    _assert_s3_equal(gpu_d, ref_d)

    gpu_d.reset_scores_()
    assert int(gpu_d.item_to_slot[1].item()) == int32_max
    gpu_d.reset_()
    assert (gpu_d.item_to_slot == -1).all()
    assert int(gpu_d.directory_tensors()[4][9].item()) == 2  # free_top restored


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_aliasing_and_autograd_guards() -> None:
    """Reject aliased output buffers and autograd inputs before mutating state."""
    dev = torch.device("cuda:0")
    gpu_d, _ = _make_s3_pair(
        num_items=16, num_resident=4, num_scratch=2, prepopulate=False, device=dev
    )
    ids = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    snap_i2s = gpu_d.item_to_slot.clone()
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_fetch_(
            ids,
            gpu_d,
            out_fetch_items=gpu_d.item_to_slot[:2],
            out_dst_slots=torch.empty((2,), dtype=torch.int32, device=dev),
        )
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_put_(
            ids,
            gpu_d,
            out_src_indices=torch.empty((2,), dtype=torch.int32, device=dev),
            out_dst_slots=torch.empty((2,), dtype=torch.int32, device=dev),
            out_evict_items=gpu_d.slot_to_item[:2],
        )
    assert torch.equal(gpu_d.item_to_slot, snap_i2s)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_opcheck_compile_and_kernel_launches() -> None:
    """Verify torch.library.opcheck, Triton kernel dispatch, and torch.compile fullgraph."""
    dev = torch.device("cuda:0")
    gpu_d, _ = _make_s3_pair(
        num_items=16, num_resident=8, num_scratch=2, prepopulate=False, device=dev
    )
    req = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    put_ids = torch.tensor([4, 5], dtype=torch.int32, device=dev)
    out_a = torch.empty((4,), dtype=torch.int32, device=dev)
    out_b = torch.empty((4,), dtype=torch.int32, device=dev)
    out_c = torch.empty((4,), dtype=torch.int32, device=dev)
    out_n = torch.empty((1,), dtype=torch.int32, device=dev)
    opcheck_tests = ("test_schema", "test_autograd_registration", "test_faketensor")

    for ev_arg in (None, out_c):
        torch.library.opcheck(
            torch.ops.piper_kernels.cache_plan_s3_fifo_fetch_.default,
            (
                req,
                *gpu_d.directory_tensors(),
                out_a,
                out_b,
                ev_arg,
                out_n,
                0,
                0,
                16,
                True,
                -1,
            ),
            test_utils=opcheck_tests,
        )
    torch.library.opcheck(
        torch.ops.piper_kernels.cache_plan_s3_fifo_put_.default,
        (
            put_ids,
            *gpu_d.directory_tensors(),
            out_a[:2],
            out_b[:2],
            out_c[:2],
            out_n,
            0,
            0,
            16,
            True,
        ),
        test_utils=opcheck_tests,
    )

    with capture_triton_launches() as launched:
        cache_plan_put_(put_ids, gpu_d)
        cache_plan_fetch_(
            torch.tensor([0, 4, 7], dtype=torch.int64, device=dev), gpu_d, record_evictions=True
        )
    assert launched == [
        "slot_cache_s3_fifo_plan_put_kernel",
        "slot_cache_s3_fifo_plan_fetch_kernel",
    ]

    @torch.compile(fullgraph=True, dynamic=True)
    def step_fn(p_ids: torch.Tensor, f_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pp = cache_plan_put_(p_ids, gpu_d)
        fp = cache_plan_fetch_(f_ids, gpu_d, record_evictions=True)
        assert pp.evict_items is not None
        assert fp.slot_ids is not None
        assert fp.evict_items is not None
        return pp.evict_items, fp.slot_ids

    with torch.inference_mode():
        ev1, out1 = step_fn(put_ids, req)
        ev2, out2 = step_fn(
            torch.tensor([6, 7, 8], dtype=torch.int32, device=dev),
            torch.tensor([4, 6, 8], dtype=torch.int32, device=dev),
        )
    assert ev1.shape == (2,)
    assert out1.shape == (4,)
    assert ev2.shape == (3,)
    assert out2.shape == (3,)
    assert (out2 >= 0).all()


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_cuda_graph_capture_and_replay_with_noop_commits() -> None:
    """Capture plan_put + plan_fetch into ONE CUDA/HIP Graph alternating [-1] and real commits."""
    dev = torch.device("cuda:0")
    gpu_d, ref_d = _make_s3_pair(
        num_items=32, num_resident=8, num_scratch=2, prepopulate=False, device=dev
    )
    commit_buf = torch.tensor([-1], dtype=torch.int64, device=dev)
    fetch_buf = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev)
    put_src_idx = torch.empty((1,), dtype=torch.int32, device=dev)
    put_dst_buf = torch.empty((1,), dtype=torch.int32, device=dev)
    put_ev_buf = torch.empty((1,), dtype=torch.int32, device=dev)
    put_n_buf = torch.empty((1,), dtype=torch.int32, device=dev)
    f_miss_buf = torch.empty((4,), dtype=torch.int32, device=dev)
    f_dst_buf = torch.empty((4,), dtype=torch.int32, device=dev)
    f_ev_buf = torch.empty((4,), dtype=torch.int32, device=dev)
    f_n_buf = torch.empty((1,), dtype=torch.int32, device=dev)
    out_buf = torch.empty((4,), dtype=torch.int32, device=dev)

    with torch.inference_mode():
        cache_plan_put_(
            commit_buf,
            gpu_d,
            out_src_indices=put_src_idx,
            out_dst_slots=put_dst_buf,
            out_evict_items=put_ev_buf,
            out_num_ops=put_n_buf,
        )
        fp_warm = cache_plan_fetch_(
            fetch_buf,
            gpu_d,
            out_fetch_items=f_miss_buf,
            out_dst_slots=f_dst_buf,
            out_evict_items=f_ev_buf,
            out_num_ops=f_n_buf,
        )
        assert fp_warm.slot_ids is not None
        out_buf.copy_(fp_warm.slot_ids)
        cache_plan_put_reference_(commit_buf, ref_d)
        cache_plan_fetch_reference_(fetch_buf, ref_d, record_evictions=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        cache_plan_put_(
            commit_buf,
            gpu_d,
            out_src_indices=put_src_idx,
            out_dst_slots=put_dst_buf,
            out_evict_items=put_ev_buf,
            out_num_ops=put_n_buf,
        )
        fp_g = cache_plan_fetch_(
            fetch_buf,
            gpu_d,
            out_fetch_items=f_miss_buf,
            out_dst_slots=f_dst_buf,
            out_evict_items=f_ev_buf,
            out_num_ops=f_n_buf,
        )
        assert fp_g.slot_ids is not None
        out_buf.copy_(fp_g.slot_ids)

    gen = torch.Generator(device="cpu").manual_seed(515)
    for step in range(8):
        commit_buf.fill_(10 + step if step % 2 == 0 else -1)
        fetch_buf.copy_(torch.randint(0, 20, (4,), dtype=torch.int64, generator=gen).to(dev))
        graph.replay()
        torch.cuda.synchronize()

        ref_pp = cache_plan_put_reference_(commit_buf, ref_d)
        ref_fp = cache_plan_fetch_reference_(fetch_buf, ref_d, record_evictions=True)
        assert ref_pp.dst_slots is not None
        assert ref_pp.evict_items is not None
        assert ref_fp.slot_ids is not None
        assert ref_fp.evict_items is not None
        assert torch.equal(put_dst_buf, ref_pp.dst_slots)
        assert torch.equal(put_ev_buf, ref_pp.evict_items)
        assert torch.equal(put_n_buf, ref_pp.num_ops)
        assert torch.equal(out_buf, ref_fp.slot_ids)
        assert torch.equal(f_ev_buf, ref_fp.evict_items)
        _assert_s3_equal(gpu_d, ref_d)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_large_scale_64k_items() -> None:
    """Exercise 64K-item host-less S3-FIFO scale with O(K) fetch & put planning."""
    dev = torch.device("cuda:0")
    kv = SlotDirectory.empty(
        num_items=65536, num_resident=2048, num_scratch=64, policy="s3_fifo", device=dev
    )
    ids = torch.tensor([0, 1024, 32768, 65535], dtype=torch.int64, device=dev)
    pp = cache_plan_put_(ids, kv, admit=True)
    assert pp.slot_ids is not None
    assert pp.evict_items is not None
    assert (pp.slot_ids >= 0).all()
    assert int(pp.num_ops.item()) == 4
    assert torch.all(pp.evict_items == -1)
    fp = cache_plan_fetch_(ids, kv, record_evictions=True)
    assert fp.slot_ids is not None
    assert torch.equal(fp.slot_ids, pp.slot_ids)
    assert int(fp.num_ops.item()) == 0


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_all_pinned_main_with_warm_small_short_circuits() -> None:
    """Short-circuit pinned Main / exhausted Small rescans with bit-for-bit parity."""
    dev = torch.device("cuda:0")

    # 1. All-pinned Main (461 slots) + warm Small (51 slots) + 64 misses in one fetch.
    gpu_a, ref_a = _make_s3_pair(
        num_items=640, num_resident=512, num_scratch=8, prepopulate=True, device=dev
    )
    warm_small = torch.arange(461, 512, dtype=torch.int32, device=dev)
    _assert_fetch_plan_equal(
        cache_plan_fetch_(warm_small, gpu_a), cache_plan_fetch_reference_(warm_small, ref_a)
    )
    _assert_s3_equal(gpu_a, ref_a)

    req_all_main = torch.cat(
        [
            torch.arange(0, 461, dtype=torch.int32, device=dev),
            torch.arange(512, 576, dtype=torch.int32, device=dev),
        ]
    )
    fp_ga = cache_plan_fetch_(req_all_main, gpu_a, record_evictions=True)
    fp_ra = cache_plan_fetch_reference_(req_all_main, ref_a, record_evictions=True)
    _assert_fetch_plan_equal(fp_ga, fp_ra)
    _assert_s3_equal(gpu_a, ref_a)
    ga_slots = _req_t(fp_ga.slot_ids)
    assert (ga_slots[:461] < 512).all()
    assert (ga_slots[461:469] >= 512).all()
    assert (ga_slots[469:] == -1).all()

    # 2. All-pinned Main + mostly warm Small with 1 cold Small slot + Ghost hit + normal misses.
    gpu_b, ref_b = _make_s3_pair(
        num_items=128, num_resident=64, num_scratch=4, prepopulate=True, device=dev
    )
    warm_b1 = torch.tensor([59, 61, 62, 63], dtype=torch.int32, device=dev)
    _assert_fetch_plan_equal(
        cache_plan_fetch_(warm_b1, gpu_b), cache_plan_fetch_reference_(warm_b1, ref_b)
    )
    miss_64 = torch.tensor([64], dtype=torch.int32, device=dev)
    _assert_fetch_plan_equal(
        cache_plan_fetch_(miss_64, gpu_b, record_evictions=True),
        cache_plan_fetch_reference_(miss_64, ref_b, record_evictions=True),
    )
    _assert_fetch_plan_equal(
        cache_plan_fetch_(miss_64, gpu_b), cache_plan_fetch_reference_(miss_64, ref_b)
    )
    req_mixed = torch.cat(
        [
            torch.arange(0, 58, dtype=torch.int32, device=dev),
            torch.tensor([65, 58, 66], dtype=torch.int32, device=dev),
        ]
    )
    fp_gb = cache_plan_fetch_(req_mixed, gpu_b, record_evictions=True)
    fp_rb = cache_plan_fetch_reference_(req_mixed, ref_b, record_evictions=True)
    _assert_fetch_plan_equal(fp_gb, fp_rb)
    _assert_s3_equal(gpu_b, ref_b)
    gb_slots = _req_t(fp_gb.slot_ids)
    assert int(gb_slots[58].item()) < 64
    assert int(gb_slots[59].item()) >= 64
    assert int(gb_slots[60].item()) >= 64

    # 3. All-pinned Small (6 slots) + unpinned Main (58 slots) + 70 misses.
    gpu_c, ref_c = _make_s3_pair(
        num_items=160, num_resident=64, num_scratch=4, prepopulate=True, device=dev
    )
    req_pin_small = torch.cat(
        [
            torch.arange(58, 64, dtype=torch.int32, device=dev),
            torch.arange(64, 134, dtype=torch.int32, device=dev),
        ]
    )
    fp_gc = cache_plan_fetch_(req_pin_small, gpu_c, record_evictions=True)
    fp_rc = cache_plan_fetch_reference_(req_pin_small, ref_c, record_evictions=True)
    _assert_fetch_plan_equal(fp_gc, fp_rc)
    _assert_s3_equal(gpu_c, ref_c)
    gc_slots = _req_t(fp_gc.slot_ids)
    assert (gc_slots[:64] < 64).all()
    assert (gc_slots[64:68] >= 64).all()
    assert (gc_slots[68:] == -1).all()


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_oversubscribed_put_direct_d2h_spills() -> None:
    """Oversubscribed cache_plan_put_ emits dst_slots == -1 and evict_items == item_id."""
    dev = torch.device("cuda:0")
    gpu_d, ref_d = _make_s3_pair(
        num_items=400, num_resident=256, num_scratch=0, prepopulate=True, device=dev
    )
    warm_small_d = torch.arange(231, 256, dtype=torch.int32, device=dev)
    _assert_fetch_plan_equal(
        cache_plan_fetch_(warm_small_d, gpu_d), cache_plan_fetch_reference_(warm_small_d, ref_d)
    )
    put_ids = torch.cat(
        [
            torch.arange(0, 231, dtype=torch.int32, device=dev),
            torch.arange(256, 400, dtype=torch.int32, device=dev),
        ]
    )
    pp_gd = cache_plan_put_(put_ids, gpu_d, admit=True)
    pp_rd = cache_plan_put_reference_(put_ids, ref_d, admit=True)
    _assert_put_plan_equal(pp_gd, pp_rd)
    _assert_s3_equal(gpu_d, ref_d)
    gd_slots = _req_t(pp_gd.slot_ids)
    assert (gd_slots[:231] >= 0).all()
    assert (gd_slots[231:] == -1).all()
    assert torch.equal(
        _req_t(pp_gd.evict_items)[231:], torch.arange(256, 400, dtype=torch.int32, device=dev)
    )


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_compiled_reset_restores_full_capacity() -> None:
    """Compiled reset_() and reset_scores_() must match eager S3-FIFO state bit-for-bit."""
    dev = torch.device("cuda:0")
    gpu_d, ref_d = _make_s3_pair(
        num_items=32, num_resident=10, num_scratch=2, prepopulate=True, device=dev
    )
    init_req = torch.tensor([0, 1, 9, 10, 11], dtype=torch.int32, device=dev)
    _assert_fetch_plan_equal(
        cache_plan_fetch_(init_req, gpu_d, record_evictions=True),
        cache_plan_fetch_reference_(init_req, ref_d, record_evictions=True),
    )
    _assert_s3_equal(gpu_d, ref_d)

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_reset_scores() -> None:
        gpu_d.reset_scores_()

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_reset() -> None:
        gpu_d.reset_()

    with torch.inference_mode():
        compiled_reset_scores()
        ref_d.reset_scores_()
        _assert_s3_equal(gpu_d, ref_d)

        compiled_reset()
        ref_d.reset_()
        _assert_s3_equal(gpu_d, ref_d)
        assert int(gpu_d.directory_tensors()[4][9].item()) == 10

        for item_id in range(12, 22):
            req = torch.tensor([item_id], dtype=torch.int32, device=dev)
            _assert_fetch_plan_equal(
                cache_plan_fetch_(req, gpu_d, record_evictions=True),
                cache_plan_fetch_reference_(req, ref_d, record_evictions=True),
            )
        assert (gpu_d.item_to_slot[12:22] >= 0).all()
        _assert_s3_equal(gpu_d, ref_d)
        _verify_s3_invariants(gpu_d)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_multitile_dups_and_ghost_hazards() -> None:
    """Test K > BLOCK multi-tile fetch/put, >256-miss 2-byte dedup, and mid-batch Ghost hazards."""
    dev = torch.device("cuda:0")

    gpu_d, ref_d = _make_s3_pair(
        num_items=1600, num_resident=400, num_scratch=64, prepopulate=True, device=dev
    )
    tile0 = torch.cat(
        [torch.arange(400, 720, dtype=torch.int32), torch.arange(0, 192, dtype=torch.int32)]
    )
    tile1 = torch.cat(
        [
            torch.arange(400, 500, dtype=torch.int32),
            torch.arange(720, 900, dtype=torch.int32),
            torch.arange(720, 760, dtype=torch.int32),
            torch.arange(0, 100, dtype=torch.int32),
            torch.full((92,), -1, dtype=torch.int32),
        ]
    )
    tile2 = torch.cat(
        [
            torch.arange(900, 1020, dtype=torch.int32),
            torch.tensor([720, 720, 1605, -5], dtype=torch.int32),
            torch.arange(10, 62, dtype=torch.int32),
        ]
    )
    req = torch.cat([tile0, tile1, tile2]).to(dev)
    _assert_fetch_plan_equal(
        cache_plan_fetch_(req, gpu_d, record_evictions=True),
        cache_plan_fetch_reference_(req, ref_d, record_evictions=True),
    )
    _assert_s3_equal(gpu_d, ref_d)
    _verify_s3_invariants(gpu_d)

    # Explicit Ghost eviction hazard mid-batch.
    gpu_g, ref_g = _make_s3_pair(
        num_items=128, num_resident=20, num_scratch=8, prepopulate=True, device=dev
    )
    for item_id in range(20, 40):
        r1 = torch.tensor([item_id], dtype=torch.int32, device=dev)
        _assert_fetch_plan_equal(
            cache_plan_fetch_(r1, gpu_g, record_evictions=True),
            cache_plan_fetch_reference_(r1, ref_g, record_evictions=True),
        )
    state_cpu = gpu_g.directory_tensors()[4].cpu().tolist()
    g_head, g_len = state_cpu[6], state_cpu[8]
    assert g_len == 18
    ghost_off = 11 + 2 * 20
    oldest_g = state_cpu[ghost_off + g_head]
    second_g = state_cpu[ghost_off + ((g_head + 1) % 18)]
    req_haz = torch.tensor([50, 51, oldest_g, 52, second_g, 53], dtype=torch.int32, device=dev)
    _assert_fetch_plan_equal(
        cache_plan_fetch_(req_haz, gpu_g, record_evictions=True),
        cache_plan_fetch_reference_(req_haz, ref_g, record_evictions=True),
    )
    _assert_s3_equal(gpu_g, ref_g)
    _verify_s3_invariants(gpu_g)

    # Multi-tile cache_plan_put_ (num_put=1300 > BLOCK=512).
    gpu_p, ref_p = _make_s3_pair(
        num_items=1600, num_resident=300, num_scratch=16, prepopulate=False, device=dev
    )
    warm_ids = torch.arange(0, 100, dtype=torch.int32, device=dev)
    _assert_put_plan_equal(
        cache_plan_put_(warm_ids, gpu_p), cache_plan_put_reference_(warm_ids, ref_p)
    )
    for _ in range(2):
        _assert_fetch_plan_equal(
            cache_plan_fetch_(warm_ids[:40], gpu_p),
            cache_plan_fetch_reference_(warm_ids[:40], ref_p),
        )
    put_ids = torch.cat(
        [
            torch.arange(0, 600, dtype=torch.int32),
            torch.arange(600, 1050, dtype=torch.int32),
            torch.arange(0, 50, dtype=torch.int32),
            torch.tensor([700, 700, -1, 1700, 10, 10], dtype=torch.int32),
            torch.arange(1050, 1244, dtype=torch.int32),
        ]
    ).to(dev)
    _assert_put_plan_equal(
        cache_plan_put_(put_ids, gpu_p, admit=True),
        cache_plan_put_reference_(put_ids, ref_p, admit=True),
    )
    _assert_s3_equal(gpu_p, ref_p)
    s0 = int(gpu_p.item_to_slot[0].item())
    assert s0 >= 0
    assert (int(gpu_p.directory_tensors()[6][s0].item()) & 3) == 2


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_main_fast_forward_and_partial_pin_rollback() -> None:
    """Exercise Main CLOCK min_f fast-forward (freq=1,2,3) and partial-revolution pin rollback."""
    dev = torch.device("cuda:0")

    for target_freq in (1, 2, 3):
        gpu_d, ref_d = _make_s3_pair(
            num_items=200, num_resident=80, num_scratch=16, prepopulate=True, device=dev
        )
        all_res = torch.arange(80, dtype=torch.int32, device=dev)
        for _ in range(target_freq):
            _assert_fetch_plan_equal(
                cache_plan_fetch_(all_res, gpu_d), cache_plan_fetch_reference_(all_res, ref_d)
            )
        misses = torch.arange(80, 105, dtype=torch.int32, device=dev)
        _assert_fetch_plan_equal(
            cache_plan_fetch_(misses, gpu_d, record_evictions=True),
            cache_plan_fetch_reference_(misses, ref_d, record_evictions=True),
        )
        _assert_s3_equal(gpu_d, ref_d)
        _verify_s3_invariants(gpu_d)

    gpu_r, ref_r = _make_s3_pair(
        num_items=32, num_resident=10, num_scratch=4, prepopulate=True, device=dev
    )
    for mid in (10, 11, 12):
        rm = torch.tensor([mid], dtype=torch.int32, device=dev)
        _assert_fetch_plan_equal(
            cache_plan_fetch_(rm, gpu_r, record_evictions=True),
            cache_plan_fetch_reference_(rm, ref_r, record_evictions=True),
        )
    req_rb = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 12, 10, 11], dtype=torch.int32, device=dev)
    _assert_fetch_plan_equal(
        cache_plan_fetch_(req_rb, gpu_r, record_evictions=True),
        cache_plan_fetch_reference_(req_rb, ref_r, record_evictions=True),
    )
    _assert_s3_equal(gpu_r, ref_r)
    _verify_s3_invariants(gpu_r)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_scratch_used_lifecycle_across_hits_put_and_reset() -> None:
    """Verify s3_state[10] (scratch_used) stays exact across spill, 0-miss hit, put([-1]), reset."""
    dev = torch.device("cuda:0")
    gpu_d, ref_d = _make_s3_pair(
        num_items=32, num_resident=8, num_scratch=6, prepopulate=True, device=dev
    )
    req_spill = torch.arange(12, dtype=torch.int32, device=dev)
    _assert_fetch_plan_equal(
        cache_plan_fetch_(req_spill, gpu_d, record_evictions=True),
        cache_plan_fetch_reference_(req_spill, ref_d, record_evictions=True),
    )
    assert int(gpu_d.directory_tensors()[4][10].item()) == 4
    _assert_s3_equal(gpu_d, ref_d)
    _verify_s3_invariants(gpu_d)

    req_hit = torch.arange(8, dtype=torch.int32, device=dev)
    for _ in range(2):
        _assert_fetch_plan_equal(
            cache_plan_fetch_(req_hit, gpu_d), cache_plan_fetch_reference_(req_hit, ref_d)
        )
        assert int(gpu_d.directory_tensors()[4][10].item()) == 0
        _assert_s3_equal(gpu_d, ref_d)
        _verify_s3_invariants(gpu_d)

    _assert_fetch_plan_equal(
        cache_plan_fetch_(req_spill, gpu_d), cache_plan_fetch_reference_(req_spill, ref_d)
    )
    assert int(gpu_d.directory_tensors()[4][10].item()) == 4
    noop_id = torch.tensor([-1], dtype=torch.int32, device=dev)
    _assert_put_plan_equal(
        cache_plan_put_(noop_id, gpu_d), cache_plan_put_reference_(noop_id, ref_d)
    )
    assert int(gpu_d.directory_tensors()[4][10].item()) == 0
    _assert_s3_equal(gpu_d, ref_d)
    _verify_s3_invariants(gpu_d)

    _assert_fetch_plan_equal(
        cache_plan_fetch_(req_spill, gpu_d), cache_plan_fetch_reference_(req_spill, ref_d)
    )
    assert int(gpu_d.directory_tensors()[4][10].item()) == 4
    gpu_d.clear_scratch_()
    ref_d.clear_scratch_()
    assert int(gpu_d.directory_tensors()[4][10].item()) == 0
    _assert_s3_equal(gpu_d, ref_d)

    _assert_fetch_plan_equal(
        cache_plan_fetch_(req_spill, gpu_d), cache_plan_fetch_reference_(req_spill, ref_d)
    )
    gpu_d.reset_()
    ref_d.reset_()
    assert int(gpu_d.directory_tensors()[4][10].item()) == 0
    _assert_s3_equal(gpu_d, ref_d)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("res_frac", [0.18, 0.50, 0.94])
def test_gpu_s3_fifo_large_k512_residency_regimes_parity(res_frac: float) -> None:
    """Bit-for-bit parity at K=512 across 18%/50%/94% residency (small_exhausted + hot Main)."""
    dev = torch.device("cuda:0")
    num_items = 4096
    num_resident = int(num_items * res_frac)
    num_scratch = 513
    gpu_d, ref_d = _make_s3_pair(
        num_items=num_items,
        num_resident=num_resident,
        num_scratch=num_scratch,
        prepopulate=True,
        device=dev,
    )
    gen = torch.Generator(device="cpu").manual_seed(950 + num_resident)
    for step in range(8):
        if step == 4:
            gpu_d.directory_tensors()[6].bitwise_or_(3)
            ref_d.directory_tensors()[6].bitwise_or_(3)
        req = torch.randperm(num_items, generator=gen)[:512].to(device=dev, dtype=torch.int32)
        _assert_fetch_plan_equal(
            cache_plan_fetch_(req, gpu_d, record_evictions=True),
            cache_plan_fetch_reference_(req, ref_d, record_evictions=True),
        )
        _assert_s3_equal(gpu_d, ref_d)
    _verify_s3_invariants(gpu_d)
