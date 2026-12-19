"""Unit, parity, compile, graph, and Trellis KV integration tests for S3-FIFO and cache_put_."""

from __future__ import annotations

import pytest
import torch
from _accelerators import rdna4_available, sm80_plus_available
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention,
    trellis_kv_storage_specs,
)
from piper_kernels.cache import (
    SlotCache,
    TieredSlab,
    cache_fetch_,
    cache_put_,
    slot_cache_storage_specs,
)
from piper_kernels.cache._slot_cache.reference import cache_fetch_reference_, cache_put_reference_

_HAS_GPU = sm80_plus_available() or rdna4_available()
_GPU = pytest.mark.skipif(
    not _HAS_GPU, reason="requires NVIDIA SM80+ or AMD RDNA4 (gfx1200/gfx1201) GPU"
)


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


def _make_payload(num_items: int, slot_bytes: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    data = torch.randint(0, 256, (num_items, slot_bytes), dtype=torch.uint8, generator=gen)
    tags = torch.arange(num_items, dtype=torch.int32).view(num_items, 1).view(torch.uint8)
    data[:, :4].copy_(tags)
    return data


def _make_s3_pair(
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int,
    slot_bytes: int,
    prepopulate: bool,
    device: torch.device,
    slot_base: int = 0,
    seed: int = 0,
) -> tuple[SlotCache, SlotCache, torch.Tensor]:
    truth = _make_payload(num_items, slot_bytes, seed=seed)
    if prepopulate:
        res_items: list[int] | None = list(range(num_resident))
        host_items: list[int] | None = list(range(num_items))
        n_host = len(host_items)
    else:
        res_items = None
        host_items = None
        n_host = num_items

    def _build() -> SlotCache:
        h = torch.zeros((n_host, slot_bytes), dtype=torch.uint8, pin_memory=True)
        d = torch.zeros((num_resident + num_scratch, slot_bytes), dtype=torch.uint8, device=device)
        if prepopulate:
            assert res_items is not None
            assert host_items is not None
            if num_resident > 0:
                d[:num_resident].copy_(truth[:num_resident].to(device))
            h.copy_(truth[host_items])
        else:
            h.copy_(truth)
        return SlotCache.empty(
            slabs=(TieredSlab(host=h, device=d),),
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            policy="s3_fifo",
            slot_base=slot_base,
            initial_resident_items=res_items,
            initial_host_items=host_items,
        )

    return _build(), _build(), truth


def _assert_s3_equal(a: SlotCache, b: SlotCache) -> None:
    for t_a, t_b in zip(a.directory_tensors(), b.directory_tensors(), strict=True):
        assert torch.equal(t_a, t_b)
    for s_a, s_b in zip(a.slabs, b.slabs, strict=True):
        assert torch.equal(s_a.device, s_b.device)
        assert torch.equal(s_a.host, s_b.host)


def _verify_s3_invariants(cache: SlotCache, truth: torch.Tensor) -> None:
    i2s = cache.item_to_slot.cpu().tolist()
    i2h = cache.item_to_host.cpu().tolist()
    s2i = cache.directory_tensors()[2].cpu().tolist()
    meta = cache.directory_tensors()[5][:11].cpu().tolist()
    s_len, m_len, free_top, scr_used = meta[2], meta[5], meta[9], meta[10]
    assert s_len + m_len + free_top == cache.num_resident
    scr_items = cache.directory_tensors()[3].cpu().tolist()
    assert 0 <= scr_used <= cache.num_scratch
    assert all(x >= 0 for x in scr_items[:scr_used])
    assert all(x == -1 for x in scr_items[scr_used:])

    dev = cache.slabs[0].device.cpu()
    host = cache.slabs[0].host.cpu()
    sb = cache.slot_base
    for local_s, occ in enumerate(s2i):
        if occ >= 0:
            assert i2s[occ] == sb + local_s
            assert torch.equal(dev[local_s], truth[occ])
    for e in range(cache.num_items):
        slot = i2s[e]
        h_idx = i2h[e]
        if h_idx >= 0:
            assert torch.equal(host[h_idx], truth[e])
        if slot >= sb:
            assert torch.equal(dev[slot - sb], truth[e])


def test_s3_fifo_storage_specs_and_meta_fake_tracing() -> None:
    """Storage specs, meta, and FakeTensorMode tracing work on CPU without GPU probes."""
    # Check packed state sizing across num_resident = 0, 1, 2, 20.
    for n_res, exp_rings in ((0, 0), (1, 2), (2, 5), (20, 58)):
        specs = slot_cache_storage_specs(
            num_items=32, num_resident=n_res, num_scratch=2, policy="s3_fifo"
        )
        assert specs.tensors["s3_state"] == ((11 + exp_rings + 32,), torch.int32)
        assert specs.tensors["s3_flags"] == ((32,), torch.uint8)
        assert specs.tensors["s3_stamp"] == ((n_res,), torch.int64)

    # Meta-device fetch + put tracing.
    h_m = torch.empty((16, 64), dtype=torch.uint8, device="meta")
    d_m = torch.empty((10, 64), dtype=torch.uint8, device="meta")
    meta_cache = SlotCache.empty(
        slabs=(TieredSlab(host=h_m, device=d_m),),
        num_items=16,
        num_resident=8,
        num_scratch=2,
        policy="s3_fifo",
    )
    req_m = torch.empty((2, 4), dtype=torch.int64, device="meta")
    out_fetch = cache_fetch_(req_m, meta_cache)
    assert out_fetch.shape == (2, 4)
    assert out_fetch.dtype is torch.int32
    src_m = torch.empty((3, 64), dtype=torch.uint8, device="meta")
    out_put = cache_put_(torch.empty((3,), dtype=torch.int32, device="meta"), meta_cache, (src_m,))
    assert out_put.shape == (3,)
    assert out_put.dtype is torch.int32

    # FakeTensorMode CUDA tracing.
    with FakeTensorMode():
        h_f = torch.empty((16, 64), dtype=torch.uint8, device="cpu")
        d_f = torch.empty((10, 64), dtype=torch.uint8, device="cuda:0")
        specs = slot_cache_storage_specs(
            num_items=16, num_resident=8, num_scratch=2, policy="s3_fifo"
        )
        tensors = {
            k: torch.empty(sh, dtype=dt, device="cuda:0") for k, (sh, dt) in specs.tensors.items()
        }
        f_cache = SlotCache.from_tensors(
            slabs=(TieredSlab(host=h_f, device=d_f),),
            tensors=tensors,
            num_items=16,
            num_resident=8,
            num_scratch=2,
            policy="s3_fifo",
        )
        out_f = cache_fetch_(torch.empty((4,), dtype=torch.int32, device="cuda:0"), f_cache)
        assert out_f.shape == (4,)
        assert out_f.device.type == "cuda"
        out_p = cache_put_(
            torch.empty((2,), dtype=torch.int64, device="cuda:0"),
            f_cache,
            (torch.empty((2, 64), dtype=torch.uint8, device="cuda:0"),),
        )
        assert out_p.shape == (2,)
        assert out_p.device.type == "cuda"

        # SlotCache.empty (default + explicit Python sequence) and reset_() under FakeTensorMode.
        h_big = torch.empty((8192, 64), dtype=torch.uint8, device="cpu")
        d_big = torch.empty((4096, 64), dtype=torch.uint8, device="cuda:0")
        empty_f = SlotCache.empty(
            slabs=(TieredSlab(host=h_big, device=d_big),),
            num_items=8192,
            num_resident=4096,
            policy="s3_fifo",
        )
        empty_f.reset_scores_()
        empty_f.reset_()
        pop_f = SlotCache.empty(
            slabs=(TieredSlab(host=h_f, device=d_f),),
            num_items=16,
            num_resident=8,
            num_scratch=2,
            policy="s3_fifo",
            initial_resident_items=[0, 1, 2],
            initial_host_items=list(range(16)),
        )
        assert pop_f.num_resident == 8
        with pytest.raises(ValueError, match="CUDA/ROCm GPU or meta"):
            TieredSlab(host=h_f, device=torch.empty((10, 64), dtype=torch.uint8, device="cpu"))
        with pytest.raises(ValueError, match="concrete tensor or Python sequence"):
            SlotCache.empty(
                slabs=(TieredSlab(host=h_f, device=d_f),),
                num_items=16,
                num_resident=8,
                num_scratch=2,
                policy="s3_fifo",
                initial_resident_items=torch.empty((4,), dtype=torch.int32, device="cuda:0"),
            )


def test_s3_fifo_policy_and_slab_validation_on_meta() -> None:
    """Validate policy checks, slot_base bounds, and source/slab checks before mutation."""
    h_m = torch.empty((8, 16), dtype=torch.uint8, device="meta")
    d_m = torch.empty((4, 16), dtype=torch.uint8, device="meta")
    with pytest.raises(ValueError, match="currently supports"):
        slot_cache_storage_specs(num_items=8, num_resident=4, policy="ewma")
    with pytest.raises(ValueError, match="fit in signed int32"):
        SlotCache.empty(
            slabs=(TieredSlab(host=h_m, device=d_m),),
            num_items=8,
            num_resident=4,
            slot_base=(1 << 31) - 3,
        )
    s3_inc = SlotCache.empty(
        slabs=(TieredSlab(host=h_m, device=d_m),),
        num_items=8,
        num_resident=4,
        policy="s3_fifo",
    )
    ids = torch.empty((2,), dtype=torch.int32, device="meta")
    src = torch.empty((2, 16), dtype=torch.uint8, device="meta")

    with pytest.raises(TypeError, match="sequence"):
        cache_put_(ids, s3_inc, src)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sources length"):
        cache_put_(ids, s3_inc, (src, src))


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("prepopulate", [False, True])
@pytest.mark.parametrize("num_resident", [0, 1, 2, 12])
def test_gpu_s3_fifo_fetch_parity_and_invariants(prepopulate: bool, num_resident: int) -> None:
    """Bit-for-bit GPU vs reference parity across warmup/prepop and edge capacities."""
    dev = torch.device("cuda:0")
    num_items = 28
    num_scratch = 4
    gpu_c, ref_c, truth = _make_s3_pair(
        num_items=num_items,
        num_resident=num_resident,
        num_scratch=num_scratch,
        slot_bytes=128,
        prepopulate=prepopulate,
        device=dev,
        seed=17 + num_resident,
    )
    gen = torch.Generator(device="cpu").manual_seed(4242 + num_resident)
    # Mix hot anchors (0..3), medium reuse (4..11), one-hit noise (12..27), duplicates, & sentinels.
    for step in range(40):
        hot = torch.randint(0, 4, (2,), generator=gen)
        med = torch.randint(4, 12, (2,), generator=gen)
        noise = torch.randint(12, num_items, (2,), generator=gen)
        req_cpu = torch.cat([hot, med, noise, torch.tensor([-1, num_items + 5], dtype=torch.int64)])
        req = req_cpu.to(device=dev, dtype=torch.int64 if step % 2 == 0 else torch.int32)
        promote = (step % 7) != 0
        max_p = None if step % 3 != 0 else 2
        out_g = cache_fetch_(req, gpu_c, promote=promote, max_promote=max_p)
        out_r = cache_fetch_reference_(req, ref_c, promote=promote, max_promote=max_p)
        assert torch.equal(out_g, out_r)
        _assert_s3_equal(gpu_c, ref_c)
        _verify_s3_invariants(gpu_c, truth)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_ghost_promotion_and_scan_resistance() -> None:
    """Verify S3-FIFO Small filters one-hit scans and Ghost promotes recurring blocks into Main."""
    dev = torch.device("cuda:0")
    # R = 10 -> small_cap = 1, main_cap = 9, ghost_cap = 9.
    gpu_c, ref_c, truth = _make_s3_pair(
        num_items=64,
        num_resident=10,
        num_scratch=2,
        slot_bytes=64,
        prepopulate=False,
        device=dev,
        seed=55,
    )
    # 1. Warm up items 0..9 and hit items 0..8 twice so Main holds hot anchors 0..8 with freq >= 2.
    cache_fetch_(torch.arange(10, dtype=torch.int32, device=dev), gpu_c)
    cache_fetch_reference_(torch.arange(10, dtype=torch.int32, device=dev), ref_c)
    for _ in range(2):
        hot = torch.arange(9, dtype=torch.int32, device=dev)
        cache_fetch_(hot, gpu_c)
        cache_fetch_reference_(hot, ref_c)

    # 2. Stream 20 one-hit-wonder scan blocks (20..39) one at a time.
    #    They must pass through Small (size 1) without evicting ANY hot Main block (0..8)!
    for scan_id in range(20, 40):
        req = torch.tensor([scan_id], dtype=torch.int32, device=dev)
        cache_fetch_(req, gpu_c)
        cache_fetch_reference_(req, ref_c)
    _assert_s3_equal(gpu_c, ref_c)
    for anchor in range(9):
        assert int(gpu_c.item_to_slot[anchor].item()) >= 0, f"hot anchor {anchor} evicted by scan!"

    # 3. Item 35 was evicted from Small into Ghost (last 9 evicted from Small = 30..38).
    #    Re-accessing 35 must hit Ghost and promote straight into Main, then survive another scan!
    assert int(gpu_c.item_to_slot[35].item()) == -1
    req35 = torch.tensor([35], dtype=torch.int32, device=dev)
    out35 = cache_fetch_(req35, gpu_c)
    out35_r = cache_fetch_reference_(req35, ref_c)
    assert torch.equal(out35, out35_r)
    assert int(out35[0].item()) >= 0
    # Hit 35 once in Main, then stream 5 more one-hit scan blocks (40..44) -> 35 stays resident!
    cache_fetch_(req35, gpu_c)
    cache_fetch_reference_(req35, ref_c)
    for scan_id in range(40, 45):
        req = torch.tensor([scan_id], dtype=torch.int32, device=dev)
        cache_fetch_(req, gpu_c)
        cache_fetch_reference_(req, ref_c)
    assert int(gpu_c.item_to_slot[35].item()) >= 0
    _assert_s3_equal(gpu_c, ref_c)
    _verify_s3_invariants(gpu_c, truth)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_all_pinned_spills_to_scratch() -> None:
    """When all resident slots are pinned in one request, extra misses spill cleanly to scratch."""
    dev = torch.device("cuda:0")
    gpu_c, ref_c, truth = _make_s3_pair(
        num_items=12,
        num_resident=4,
        num_scratch=3,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=88,
    )
    # Request all 4 resident items (0..3) + 4 misses (4..7) in one call.
    # 0..3 stay pinned; 4,5,6 spill into the 3 scratch slots; 7 returns -1.
    req = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64, device=dev)
    out_g = cache_fetch_(req, gpu_c, promote=True)
    out_r = cache_fetch_reference_(req, ref_c, promote=True)
    assert torch.equal(out_g, out_r)
    assert out_g[:4].cpu().tolist() == [0, 1, 2, 3]
    assert out_g[4:7].cpu().tolist() == [4, 5, 6]
    assert int(out_g[7].item()) == -1
    _assert_s3_equal(gpu_c, ref_c)
    _verify_s3_invariants(gpu_c, truth)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_put_parity_coherence_dedup_and_multi_slab() -> None:
    """Test cache_put_ parity: admit=True/False, duplicate last-write-wins, 2-slab 1-D arena."""
    dev = torch.device("cuda:0")
    num_items, num_res, num_scr = 24, 6, 2
    sb0, sb1 = 64, 96
    h0_off = torch.arange(num_items, dtype=torch.int64, device=dev) * sb1
    d0_off = torch.arange(num_res + num_scr, dtype=torch.int64, device=dev) * sb1

    def _build() -> SlotCache:
        h0 = torch.zeros((num_items, sb0), dtype=torch.uint8, pin_memory=True)
        d0 = torch.zeros((num_res + num_scr, sb0), dtype=torch.uint8, device=dev)
        h1 = torch.zeros((num_items * sb1,), dtype=torch.uint8, pin_memory=True)
        d1 = torch.zeros(((num_res + num_scr) * sb1,), dtype=torch.uint8, device=dev)
        return SlotCache.empty(
            slabs=(
                TieredSlab(host=h0, device=d0),
                TieredSlab(
                    host=h1, device=d1, host_offsets=h0_off, device_offsets=d0_off, slot_bytes=sb1
                ),
            ),
            num_items=num_items,
            num_resident=num_res,
            num_scratch=num_scr,
            policy="s3_fifo",
        )

    gpu_c, ref_c = _build(), _build()
    gen = torch.Generator(device="cpu").manual_seed(777)

    # 1. Batch put items 0..4 then 5..9 with admit=True (triggers Small/Main/Ghost across steps).
    src0 = torch.randint(0, 256, (10, sb0), dtype=torch.uint8, generator=gen).to(dev)
    src1 = torch.randint(0, 256, (10, sb1), dtype=torch.uint8, generator=gen).to(dev)
    for lo, hi in ((0, 5), (5, 10)):
        ids_chunk = torch.arange(lo, hi, dtype=torch.int64, device=dev)
        og = cache_put_(ids_chunk, gpu_c, (src0[lo:hi], src1[lo:hi]), admit=True)
        or_ = cache_put_reference_(ids_chunk, ref_c, (src0[lo:hi], src1[lo:hi]), admit=True)
        assert torch.equal(og, or_)
        _assert_s3_equal(gpu_c, ref_c)

    # 2. Put with duplicates (last-write-wins!), out-of-range int64 sentinels, and admit=False.
    #    Include an already-resident item (item 9) to verify in-place VRAM coherence.
    assert int(gpu_c.item_to_slot[9].item()) >= 0
    ids2 = torch.tensor(
        [12, 12, 9, -1, 1 << 32, -(1 << 32), 15],
        dtype=torch.int64,
        device=dev,
    )
    src0_b = torch.randint(0, 256, (7, sb0), dtype=torch.uint8, generator=gen).to(dev)
    src1_b = torch.randint(0, 256, (7, sb1), dtype=torch.uint8, generator=gen).to(dev)
    og2 = cache_put_(ids2, gpu_c, (src0_b, src1_b), admit=False)
    or2 = cache_put_reference_(ids2, ref_c, (src0_b, src1_b), admit=False)
    assert torch.equal(og2, or2)
    assert int(og2[0].item()) == -1
    assert int(og2[2].item()) >= 0
    assert og2[3:6].cpu().tolist() == [-1, -1, -1]
    # Item 12 must hold row 1 (last write), NOT row 0!
    assert torch.equal(gpu_c.slabs[0].host[12], src0_b[1].cpu())
    # Item 9 (already resident) must be updated coherently in BOTH VRAM and pinned host RAM!
    slot9 = int(gpu_c.item_to_slot[9].item())
    assert torch.equal(gpu_c.slabs[0].device[slot9], src0_b[2])
    assert torch.equal(gpu_c.slabs[0].host[9], src0_b[2].cpu())
    _assert_s3_equal(gpu_c, ref_c)

    # 3. Fetch item 12 (previously written with admit=False) -> pulls fresh bytes into VRAM!
    out_f = cache_fetch_(torch.tensor([12, 15], dtype=torch.int32, device=dev), gpu_c)
    out_fr = cache_fetch_reference_(torch.tensor([12, 15], dtype=torch.int32, device=dev), ref_c)
    assert torch.equal(out_f, out_fr)
    s12 = int(out_f[0].item())
    assert torch.equal(gpu_c.slabs[0].device[s12], src0_b[1])
    assert torch.equal(gpu_c.slabs[1].device[s12 * sb1 : (s12 + 1) * sb1], src1_b[1])
    _assert_s3_equal(gpu_c, ref_c)

    # 4. Empty item_ids is a clean no-op.
    empty_ids = torch.empty((0,), dtype=torch.int32, device=dev)
    empty_src0 = torch.empty((0, sb0), dtype=torch.uint8, device=dev)
    empty_src1 = torch.empty((0, sb1), dtype=torch.uint8, device=dev)
    out_empty = cache_put_(empty_ids, gpu_c, (empty_src0, empty_src1))
    assert out_empty.shape == (0,)
    assert out_empty.dtype is torch.int32


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_slot_base_int32_max_and_reset() -> None:
    """Verify INT32_MAX slot_base endpoint and reset_scores_/reset_ on S3-FIFO caches."""
    dev = torch.device("cuda:0")
    int32_max = (1 << 31) - 1
    slot_base = int32_max - 1
    gpu_c, ref_c, _ = _make_s3_pair(
        num_items=6,
        num_resident=2,
        num_scratch=0,
        slot_bytes=32,
        prepopulate=True,
        device=dev,
        slot_base=slot_base,
        seed=303,
    )
    req = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
    assert torch.equal(cache_fetch_(req, gpu_c), cache_fetch_reference_(req, ref_c))
    _assert_s3_equal(gpu_c, ref_c)

    src = torch.full((2, 32), 77, dtype=torch.uint8, device=dev)
    ids = torch.tensor([1, 3], dtype=torch.int64, device=dev)
    assert torch.equal(cache_put_(ids, gpu_c, (src,)), cache_put_reference_(ids, ref_c, (src,)))
    _assert_s3_equal(gpu_c, ref_c)

    # reset_scores_ preserves residency; reset_ clears resident slots & restores free stack.
    gpu_c.reset_scores_()
    assert int(gpu_c.item_to_slot[1].item()) == int32_max
    gpu_c.reset_()
    assert (gpu_c.item_to_slot == -1).all()
    assert int(gpu_c.directory_tensors()[5][9].item()) == 2  # free_top restored


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_source_aliasing_and_autograd_guards() -> None:
    """Reject aliased source slabs, autograd inputs, and negative/conjugated views."""
    dev = torch.device("cuda:0")
    gpu_c, _, _ = _make_s3_pair(
        num_items=8,
        num_resident=4,
        num_scratch=0,
        slot_bytes=32,
        prepopulate=False,
        device=dev,
        seed=91,
    )
    ids = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    # Source aliasing device slab must raise ValueError.
    with pytest.raises(ValueError, match="must not alias"):
        cache_put_(ids, gpu_c, (gpu_c.slabs[0].device[:2],))
    # Source aliasing directory tensor must raise ValueError.
    with pytest.raises(ValueError, match="must not alias"):
        cache_put_(ids[:1], gpu_c, (gpu_c.item_to_slot.view(torch.uint8).view(1, 32),))

    # Autograd guard on fetch & put.
    src_f = torch.zeros((2, 32), dtype=torch.uint8, device=dev)
    req = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    with torch.enable_grad():
        # Float tensor with requires_grad triggers autograd guard when passed into custom_op.
        bad_slab = torch.zeros((2, 32), dtype=torch.float32, device=dev, requires_grad=True)
        with pytest.raises(RuntimeError, match="autograd"):
            torch.ops.piper_kernels.cache_s3_fifo_put_(
                ids,
                [bad_slab],
                [gpu_c.slabs[0].host],
                [gpu_c.slabs[0].device],
                [None],
                [None],
                [32],
                *gpu_c.directory_tensors(),
                0,
                True,
            )
    assert cache_fetch_(req, gpu_c).shape == (2,)
    assert cache_put_(ids, gpu_c, (src_f,)).shape == (2,)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_opcheck_compile_and_kernel_launches() -> None:
    """Verify torch.library.opcheck, Triton kernel dispatch, and torch.compile fullgraph."""
    dev = torch.device("cuda:0")
    gpu_c, _, _ = _make_s3_pair(
        num_items=16,
        num_resident=8,
        num_scratch=2,
        slot_bytes=64,
        prepopulate=False,
        device=dev,
        seed=123,
    )
    req = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    src = torch.randint(0, 256, (2, 64), dtype=torch.uint8, device=dev)
    put_ids = torch.tensor([4, 5], dtype=torch.int32, device=dev)
    opcheck_tests = ("test_schema", "test_autograd_registration", "test_faketensor")

    torch.library.opcheck(
        torch.ops.piper_kernels.cache_s3_fifo_fetch_,
        (
            req,
            [gpu_c.slabs[0].host],
            [gpu_c.slabs[0].device],
            [None],
            [None],
            [64],
            *gpu_c.directory_tensors(),
            0,
            True,
            -1,
        ),
        test_utils=opcheck_tests,
    )
    torch.library.opcheck(
        torch.ops.piper_kernels.cache_s3_fifo_put_,
        (
            put_ids,
            [src],
            [gpu_c.slabs[0].host],
            [gpu_c.slabs[0].device],
            [None],
            [None],
            [64],
            *gpu_c.directory_tensors(),
            0,
            True,
        ),
        test_utils=opcheck_tests,
    )

    with capture_triton_launches() as launched:
        cache_put_(put_ids, gpu_c, (src,))
        cache_fetch_(torch.tensor([0, 4, 7], dtype=torch.int64, device=dev), gpu_c)
    assert any("slot_cache_s3_fifo_put_kernel" in n for n in launched), launched
    assert any("slot_cache_uva_put_u32_kernel" in n for n in launched), launched
    assert any("slot_cache_s3_fifo_fetch_kernel" in n for n in launched), launched
    assert any("slot_cache_uva_transfer_u32_kernel" in n for n in launched), launched

    # Verify full-graph dynamic torch.compile lowers both cache_put_ and cache_fetch_.
    @torch.compile(fullgraph=True, dynamic=True)
    def step_fn(p_ids: torch.Tensor, p_src: torch.Tensor, f_ids: torch.Tensor) -> torch.Tensor:
        cache_put_(p_ids, gpu_c, (p_src,))
        return cache_fetch_(f_ids, gpu_c)

    with torch.inference_mode():
        out1 = step_fn(put_ids, src, req)
        out2 = step_fn(
            torch.tensor([6, 7, 8], dtype=torch.int32, device=dev),
            torch.randint(0, 256, (3, 64), dtype=torch.uint8, device=dev),
            torch.tensor([4, 6, 8], dtype=torch.int32, device=dev),
        )
    assert out1.shape == (4,)
    assert out2.shape == (3,)
    assert (out2 >= 0).all()


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_cuda_graph_capture_and_replay_with_noop_commits() -> None:
    """Capture fetch + put into ONE CUDA/HIP Graph, alternating commit_id=[-1] and real commits."""
    dev = torch.device("cuda:0")
    gpu_c, ref_c, _ = _make_s3_pair(
        num_items=32,
        num_resident=8,
        num_scratch=2,
        slot_bytes=128,
        prepopulate=False,
        device=dev,
        seed=404,
    )
    commit_buf = torch.tensor([-1], dtype=torch.int64, device=dev)
    src_buf = torch.zeros((1, 128), dtype=torch.uint8, device=dev)
    fetch_buf = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev)
    out_buf = torch.empty((4,), dtype=torch.int32, device=dev)

    # Warm up Triton compilation before graph capture.
    with torch.inference_mode():
        cache_put_(commit_buf, gpu_c, (src_buf,))
        out_buf.copy_(cache_fetch_(fetch_buf, gpu_c))
        cache_put_reference_(commit_buf, ref_c, (src_buf,))
        cache_fetch_reference_(fetch_buf, ref_c)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        cache_put_(commit_buf, gpu_c, (src_buf,))
        out_buf.copy_(cache_fetch_(fetch_buf, gpu_c))

    # Replay 8 steps: odd steps pass commit_id=[-1] (no-op), even steps commit new blocks!
    gen = torch.Generator(device="cpu").manual_seed(515)
    for step in range(8):
        if step % 2 == 0:
            cid = 10 + step
            commit_buf.fill_(cid)
            new_bytes = torch.randint(0, 256, (1, 128), dtype=torch.uint8, generator=gen)
            src_buf.copy_(new_bytes.to(dev))
        else:
            commit_buf.fill_(-1)
        f_ids = torch.randint(0, 20, (4,), dtype=torch.int64, generator=gen)
        fetch_buf.copy_(f_ids.to(dev))

        graph.replay()
        torch.cuda.synchronize()

        cache_put_reference_(commit_buf, ref_c, (src_buf,))
        ref_out = cache_fetch_reference_(fetch_buf, ref_c)
        assert torch.equal(out_buf, ref_out)
        _assert_s3_equal(gpu_c, ref_c)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("page_tokens", [4, 16])
def test_gpu_trellis_kv_page_pool_offload_end_to_end(page_tokens: int) -> None:
    """End-to-end paged TrellisKVPagePool backed by inclusive S3-FIFO SlotCache."""
    dev = torch.device("cuda:0")
    kv_heads, q_heads, head_dim, num_pages, num_res, num_scr = 4, 16, 128, 12, 4, 2
    specs = trellis_kv_storage_specs(
        1, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4
    )
    field_order = tuple(specs.keys())
    offsets: list[int] = []
    page_bytes = 0
    for name in field_order:
        shape, dtype = specs[name]
        offsets.append(page_bytes)
        page_bytes = _align16(
            page_bytes + int(torch.empty(shape, dtype=dtype).numel()) * dtype.itemsize
        )

    def _wrap_pool(slab_2d: torch.Tensor) -> TrellisKVPagePool:
        n_slots = slab_2d.shape[0]
        row_stride_bytes = slab_2d.stride(0)
        views: dict[str, torch.Tensor] = {}
        for name, off in zip(field_order, offsets, strict=True):
            one_shape, dtype = specs[name]
            per_page_shape = one_shape[1:]
            elem_bytes = dtype.itemsize
            # Build outer-strided view [n_slots, *per_page_shape] directly into packed slab.
            inner_strides: list[int] = []
            st = 1
            for dim in reversed(per_page_shape):
                inner_strides.append(st)
                st *= dim
            inner_strides.reverse()
            full_strides = (row_stride_bytes // elem_bytes, *inner_strides)
            typed_base = slab_2d.view(-1)[off:].view(dtype)
            views[name] = typed_base.as_strided((n_slots, *per_page_shape), full_strides)
        return TrellisKVPagePool.from_tensors(**views, head_dim=head_dim)

    h_slab = torch.zeros((num_pages, page_bytes), dtype=torch.uint8, pin_memory=True)
    d_slab = torch.zeros((num_res + num_scr, page_bytes), dtype=torch.uint8, device=dev)
    kv_cache = SlotCache.empty(
        slabs=(TieredSlab(host=h_slab, device=d_slab),),
        num_items=num_pages,
        num_resident=num_res,
        num_scratch=num_scr,
        policy="s3_fifo",
    )
    vram_pool = _wrap_pool(d_slab)
    staging_bytes = torch.zeros((1, page_bytes), dtype=torch.uint8, device=dev)
    staging_pool = _wrap_pool(staging_bytes)
    full_pool = TrellisKVPagePool.empty(
        num_pages=num_pages,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_tokens=page_tokens,
        key_bpw=4,
        value_bpw=4,
        device=dev,
    )

    gen = torch.Generator(device=dev).manual_seed(2026)
    with torch.inference_mode():
        # Freeze all 12 pages one by one (exceeds VRAM resident=4, spills into pinned host RAM).
        for p in range(num_pages):
            k_page = torch.randn(
                (1, page_tokens, kv_heads, head_dim),
                device=dev,
                dtype=torch.bfloat16,
                generator=gen,
            )
            v_page = torch.randn(
                (1, page_tokens, kv_heads, head_dim),
                device=dev,
                dtype=torch.bfloat16,
                generator=gen,
            )
            freeze_trellis_kv_pages_(
                k_page, v_page, full_pool, torch.tensor([p], dtype=torch.int32, device=dev)
            )
            freeze_trellis_kv_pages_(
                k_page, v_page, staging_pool, torch.tensor([0], dtype=torch.int32, device=dev)
            )
            cache_put_(
                torch.tensor([p], dtype=torch.int32, device=dev),
                kv_cache,
                sources=(staging_bytes,),
                admit=True,
            )

        # Decode across several active page subsets (pulling evicted pages back from pinned RAM!).
        cpu_gen = torch.Generator(device="cpu").manual_seed(999)
        for _ in range(8):
            q = torch.randn(
                (1, 1, q_heads, head_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            active_pages = torch.randperm(num_pages, generator=cpu_gen)[:5].to(
                device=dev, dtype=torch.int32
            )
            phys_slots = cache_fetch_(active_pages, kv_cache)
            assert (phys_slots >= 0).all()

            n_active = torch.tensor([5], dtype=torch.int32, device=dev)
            out_cached = trellis_attention(q, vram_pool, phys_slots.unsqueeze(0), n_active)
            out_full = trellis_attention(q, full_pool, active_pages.unsqueeze(0), n_active)
            torch.testing.assert_close(out_cached, out_full, rtol=0.0, atol=0.0)
            if page_tokens == 4:
                torch.testing.assert_close(
                    trellis_attention(
                        q,
                        vram_pool,
                        None,
                        block_indices=phys_slots.view(1, 1, -1),
                        num_blocks=n_active.view(1, 1),
                        block_tokens=4,
                    ),
                    trellis_attention(
                        q,
                        full_pool,
                        None,
                        block_indices=active_pages.view(1, 1, -1),
                        num_blocks=n_active.view(1, 1),
                        block_tokens=4,
                    ),
                    rtol=0.0,
                    atol=0.0,
                )


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_large_kv_scale_64k_blocks() -> None:
    """Exercise 64K-block (256K-token) inclusive S3-FIFO scale with O(K) fetch & put."""
    dev = torch.device("cuda:0")
    num_items, num_res, num_scr, slot_bytes = 65536, 2048, 64, 2176
    h = torch.zeros((num_items, slot_bytes), dtype=torch.uint8, pin_memory=True)
    d = torch.zeros((num_res + num_scr, slot_bytes), dtype=torch.uint8, device=dev)
    kv = SlotCache.empty(
        slabs=(TieredSlab(host=h, device=d),),
        num_items=num_items,
        num_resident=num_res,
        num_scratch=num_scr,
        policy="s3_fifo",
    )
    gen = torch.Generator(device="cpu").manual_seed(64000)
    ids = torch.tensor([0, 1024, 32768, 65535], dtype=torch.int64, device=dev)
    src = torch.randint(0, 256, (4, slot_bytes), dtype=torch.uint8, generator=gen).to(dev)
    put_slots = cache_put_(ids, kv, (src,), admit=True)
    assert (put_slots >= 0).all()
    fetch_slots = cache_fetch_(ids, kv)
    assert torch.equal(fetch_slots, put_slots)
    for row_i, item_id in enumerate((0, 1024, 32768, 65535)):
        slot_i = int(fetch_slots[row_i].item())
        assert torch.equal(d[slot_i], src[row_i])
        assert torch.equal(h[item_id], src[row_i].cpu())


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_all_pinned_main_with_warm_small_short_circuits() -> None:
    """Short-circuit pinned Main / exhausted Small rescans with bit-for-bit parity."""
    dev = torch.device("cuda:0")

    # 1. All-pinned Main (461 slots) + warm Small (51 slots) + 64 misses in one fetch.
    gpu_a, ref_a, _ = _make_s3_pair(
        num_items=640,
        num_resident=512,
        num_scratch=8,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=701,
    )
    warm_small = torch.arange(461, 512, dtype=torch.int32, device=dev)
    assert torch.equal(cache_fetch_(warm_small, gpu_a), cache_fetch_reference_(warm_small, ref_a))
    _assert_s3_equal(gpu_a, ref_a)

    req_all_main_plus_misses = torch.cat(
        [
            torch.arange(0, 461, dtype=torch.int32, device=dev),
            torch.arange(512, 576, dtype=torch.int32, device=dev),
        ]
    )
    out_gpu_a = cache_fetch_(req_all_main_plus_misses, gpu_a)
    out_ref_a = cache_fetch_reference_(req_all_main_plus_misses, ref_a)
    assert torch.equal(out_gpu_a, out_ref_a)
    _assert_s3_equal(gpu_a, ref_a)
    assert (out_gpu_a[:461] < 512).all()
    assert (out_gpu_a[461:469] >= 512).all()
    assert (out_gpu_a[469:] == -1).all()

    # 2. All-pinned Main + mostly warm Small with 1 cold Small slot + Ghost hit + normal misses.
    gpu_b, ref_b, _ = _make_s3_pair(
        num_items=128,
        num_resident=64,
        num_scratch=4,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=702,
    )
    # Main holds 0..57, Small holds 58..63. Keep head 58 & 60 cold; warm 59, 61, 62, 63.
    warm_b1 = torch.tensor([59, 61, 62, 63], dtype=torch.int32, device=dev)
    assert torch.equal(cache_fetch_(warm_b1, gpu_b), cache_fetch_reference_(warm_b1, ref_b))
    # Fetch miss 64 -> evicts cold Small head 58 into Ghost, admits 64 into Small.
    miss_64 = torch.tensor([64], dtype=torch.int32, device=dev)
    assert torch.equal(cache_fetch_(miss_64, gpu_b), cache_fetch_reference_(miss_64, ref_b))
    # Warm 64 -> Small is [59(w), 60(cold), 61(w), 62(w), 63(w), 64(w)], Ghost holds 58.
    assert torch.equal(cache_fetch_(miss_64, gpu_b), cache_fetch_reference_(miss_64, ref_b))
    _assert_s3_equal(gpu_b, ref_b)

    # Pin all 58 Main slots; miss 65 discovers main_all_pinned=1 on warm 59 then evicts cold 60;
    # Ghost hit 58 skips Main via main_all_pinned=1 and exhausts Small; miss 66 spills in O(1).
    req_mixed = torch.cat(
        [
            torch.arange(0, 58, dtype=torch.int32, device=dev),
            torch.tensor([65, 58, 66], dtype=torch.int32, device=dev),
        ]
    )
    out_gpu_b = cache_fetch_(req_mixed, gpu_b)
    out_ref_b = cache_fetch_reference_(req_mixed, ref_b)
    assert torch.equal(out_gpu_b, out_ref_b)
    _assert_s3_equal(gpu_b, ref_b)
    assert int(out_gpu_b[58].item()) < 64  # Miss 65 evicted the single cold Small slot (60)
    assert int(out_gpu_b[59].item()) >= 64  # Ghost hit 58 spilled to scratch
    assert int(out_gpu_b[60].item()) >= 64  # Miss 66 spilled to scratch

    # 3. All-pinned Small (6 slots) + unpinned Main (58 slots) + 70 misses -> skips Small after 1st.
    gpu_c, ref_c, _ = _make_s3_pair(
        num_items=160,
        num_resident=64,
        num_scratch=4,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=703,
    )
    req_pin_small = torch.cat(
        [
            torch.arange(58, 64, dtype=torch.int32, device=dev),
            torch.arange(64, 134, dtype=torch.int32, device=dev),
        ]
    )
    out_gpu_c = cache_fetch_(req_pin_small, gpu_c)
    out_ref_c = cache_fetch_reference_(req_pin_small, ref_c)
    assert torch.equal(out_gpu_c, out_ref_c)
    _assert_s3_equal(gpu_c, ref_c)
    assert (out_gpu_c[:64] < 64).all()  # 6 pinned Small + 58 evicted Main slots
    assert (out_gpu_c[64:68] >= 64).all()  # 4 spilled to scratch
    assert (out_gpu_c[68:] == -1).all()

    # 4. Oversubscribed cache_put_ pinning all Main + warm Small + 144 new items in one batch.
    gpu_d, ref_d, _ = _make_s3_pair(
        num_items=400,
        num_resident=256,
        num_scratch=0,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=704,
    )
    warm_small_d = torch.arange(231, 256, dtype=torch.int32, device=dev)
    assert torch.equal(
        cache_fetch_(warm_small_d, gpu_d), cache_fetch_reference_(warm_small_d, ref_d)
    )
    put_ids = torch.cat(
        [
            torch.arange(0, 231, dtype=torch.int32, device=dev),
            torch.arange(256, 400, dtype=torch.int32, device=dev),
        ]
    )
    gen = torch.Generator(device="cpu").manual_seed(705)
    put_src = torch.randint(0, 256, (put_ids.numel(), 64), dtype=torch.uint8, generator=gen).to(dev)
    put_gpu_d = cache_put_(put_ids, gpu_d, (put_src,), admit=True)
    put_ref_d = cache_put_reference_(put_ids, ref_d, (put_src,), admit=True)
    assert torch.equal(put_gpu_d, put_ref_d)
    _assert_s3_equal(gpu_d, ref_d)
    assert (put_gpu_d[:231] >= 0).all()
    assert (put_gpu_d[231:] == -1).all()


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_compiled_reset_restores_full_capacity() -> None:
    """Compiled reset_() and reset_scores_() must match eager S3-FIFO state bit-for-bit."""
    dev = torch.device("cuda:0")
    gpu_c, ref_c, truth = _make_s3_pair(
        num_items=32,
        num_resident=10,
        num_scratch=2,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=808,
    )
    # Touch items so Small/Main frequencies, stamps, and ghost are all populated.
    init_req = torch.tensor([0, 1, 9, 10, 11], dtype=torch.int32, device=dev)
    assert torch.equal(cache_fetch_(init_req, gpu_c), cache_fetch_reference_(init_req, ref_c))
    _assert_s3_equal(gpu_c, ref_c)

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_reset_scores() -> None:
        gpu_c.reset_scores_()

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_reset() -> None:
        gpu_c.reset_()

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_raw_fetch_inferred_width(req: torch.Tensor) -> torch.Tensor:
        return torch.ops.piper_kernels.cache_s3_fifo_fetch_.default(
            req,
            [gpu_c.slabs[0].host],
            [gpu_c.slabs[0].device],
            [None],
            [None],
            [0],
            *gpu_c.directory_tensors(),
            gpu_c.slot_base,
            True,
            -1,
        )

    with torch.inference_mode():
        compiled_reset_scores()
        ref_c.reset_scores_()
        _assert_s3_equal(gpu_c, ref_c)

        compiled_reset()
        ref_c.reset_()
        _assert_s3_equal(gpu_c, ref_c)
        assert int(gpu_c.directory_tensors()[5][9].item()) == 10  # all 10 slots back in Free

        # 10 sequential single-item cold fetches must fill all 10 resident slots (no stuck Main).
        for item_id in range(12, 22):
            req = torch.tensor([item_id], dtype=torch.int32, device=dev)
            out_g = compiled_raw_fetch_inferred_width(req)
            out_r = cache_fetch_reference_(req, ref_c)
            assert torch.equal(out_g, out_r)
        assert (gpu_c.item_to_slot[12:22] >= 0).all()
        _assert_s3_equal(gpu_c, ref_c)
        _verify_s3_invariants(gpu_c, truth)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_multitile_dups_and_ghost_hazards() -> None:
    """Test K > BLOCK multi-tile fetch/put, >256-miss 2-byte dedup, and mid-batch Ghost hazards."""
    dev = torch.device("cuda:0")

    # 1. Multi-tile fetch (K=1200 > BLOCK=512) with cross-tile duplicates, >256 unique misses in
    #    a single tile (2-byte dedup), and sentinels.
    gpu_c, ref_c, truth = _make_s3_pair(
        num_items=1600,
        num_resident=400,
        num_scratch=64,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=901,
    )
    # Tile 0: 320 unique misses (>256 -> 2-byte dedup) + 192 hits; Tile 1+2: cross-tile dups!
    tile0 = torch.cat(
        [
            torch.arange(400, 720, dtype=torch.int32),
            torch.arange(0, 192, dtype=torch.int32),
        ]
    )
    tile1 = torch.cat(
        [
            torch.arange(400, 500, dtype=torch.int32),  # dup misses from tile 0
            torch.arange(720, 900, dtype=torch.int32),  # new misses
            torch.arange(720, 760, dtype=torch.int32),  # within-tile dup misses
            torch.arange(0, 100, dtype=torch.int32),  # dup hits from tile 0
            torch.full((92,), -1, dtype=torch.int32),  # sentinels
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
    out_g = cache_fetch_(req, gpu_c)
    out_r = cache_fetch_reference_(req, ref_c)
    assert torch.equal(out_g, out_r)
    _assert_s3_equal(gpu_c, ref_c)
    _verify_s3_invariants(gpu_c, truth)

    # 2. Explicit Ghost eviction hazard mid-batch: oldest Ghost entry appears after cold Small
    #    misses in the SAME fetch call, so it gets evicted from Ghost before its turn!
    gpu_g, ref_g, truth_g = _make_s3_pair(
        num_items=128,
        num_resident=20,
        num_scratch=8,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=903,
    )
    # R=20 -> small_cap=2, main_cap=18, ghost_cap=18. Stream 20 cold misses to fill Ghost.
    for item_id in range(20, 40):
        r1 = torch.tensor([item_id], dtype=torch.int32, device=dev)
        assert torch.equal(cache_fetch_(r1, gpu_g), cache_fetch_reference_(r1, ref_g))
    state_cpu = gpu_g.directory_tensors()[5].cpu().tolist()
    g_head, g_len = state_cpu[6], state_cpu[8]
    assert g_len == 18
    ghost_off = 11 + 2 * 20
    oldest_g = state_cpu[ghost_off + g_head]
    second_g = state_cpu[ghost_off + ((g_head + 1) % 18)]
    # Batch: cold misses push into full Ghost first, evicting oldest_g & second_g before they run!
    req_haz = torch.tensor([50, 51, oldest_g, 52, second_g, 53], dtype=torch.int32, device=dev)
    assert torch.equal(cache_fetch_(req_haz, gpu_g), cache_fetch_reference_(req_haz, ref_g))
    _assert_s3_equal(gpu_g, ref_g)
    _verify_s3_invariants(gpu_g, truth_g)

    # 3. Multi-tile cache_put_ (num_put=1300 > BLOCK=512) with warmup->steady transition,
    #    cross-tile last-write-wins duplicates, and packed freq preservation on resident hits.
    gpu_p, ref_p, _ = _make_s3_pair(
        num_items=1600,
        num_resident=300,
        num_scratch=16,
        slot_bytes=64,
        prepopulate=False,
        device=dev,
        seed=904,
    )
    gen = torch.Generator(device="cpu").manual_seed(905)
    # Warm up 100 items and bump their packed freq > 0 before bulk multi-tile put!
    warm_ids = torch.arange(0, 100, dtype=torch.int32, device=dev)
    warm_src = torch.randint(0, 256, (100, 64), dtype=torch.uint8, generator=gen).to(dev)
    assert torch.equal(
        cache_put_(warm_ids, gpu_p, (warm_src,)),
        cache_put_reference_(warm_ids, ref_p, (warm_src,)),
    )
    for _ in range(2):
        assert torch.equal(
            cache_fetch_(warm_ids[:40], gpu_p), cache_fetch_reference_(warm_ids[:40], ref_p)
        )
    # Bulk put crosses free_top->0 boundary, touches already-resident warm items, and has
    # cross-tile + within-tile duplicates (last-write-wins).
    put_ids = torch.cat(
        [
            torch.arange(0, 600, dtype=torch.int32),  # tile 0 + start of tile 1
            torch.arange(600, 1050, dtype=torch.int32),
            torch.arange(0, 50, dtype=torch.int32),  # cross-tile overwrites of tile 0!
            torch.tensor([700, 700, -1, 1700, 10, 10], dtype=torch.int32),  # within-tile dups
            torch.arange(1050, 1244, dtype=torch.int32),
        ]
    ).to(dev)
    put_src = torch.randint(0, 256, (put_ids.numel(), 64), dtype=torch.uint8, generator=gen).to(dev)
    og_p = cache_put_(put_ids, gpu_p, (put_src,), admit=True)
    or_p = cache_put_reference_(put_ids, ref_p, (put_src,), admit=True)
    assert torch.equal(og_p, or_p)
    _assert_s3_equal(gpu_p, ref_p)
    # Verify already-resident warm item 0 preserved non-zero freq (low 2 bits of packed s3_stamp).
    s0 = int(gpu_p.item_to_slot[0].item())
    assert s0 >= 0
    assert (int(gpu_p.directory_tensors()[7][s0].item()) & 3) == 2


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_main_fast_forward_and_partial_pin_rollback() -> None:
    """Exercise Main CLOCK min_f fast-forward (freq=1,2,3) and partial-revolution pin rollback."""
    dev = torch.device("cuda:0")

    # 1. All Main slots saturated at freq = 1, 2, 3 (tests rem_f = 0, 1, 2 fast-forward passes).
    for target_freq in (1, 2, 3):
        gpu_c, ref_c, truth = _make_s3_pair(
            num_items=200,
            num_resident=80,
            num_scratch=16,
            slot_bytes=64,
            prepopulate=True,
            device=dev,
            seed=910 + target_freq,
        )
        # Warm ALL 80 resident slots (Small + Main) to target_freq via target_freq hit steps.
        all_res = torch.arange(80, dtype=torch.int32, device=dev)
        for _ in range(target_freq):
            assert torch.equal(cache_fetch_(all_res, gpu_c), cache_fetch_reference_(all_res, ref_c))
        # Fetch 25 misses (triggers Small warm promotions -> Main CLOCK fast-forward).
        misses = torch.arange(80, 105, dtype=torch.int32, device=dev)
        assert torch.equal(cache_fetch_(misses, gpu_c), cache_fetch_reference_(misses, ref_c))
        _assert_s3_equal(gpu_c, ref_c)
        _verify_s3_invariants(gpu_c, truth)

    # 2. Partial Main revolution followed by main_all_pinned rollback (pending_m_restore).
    #    Main has 9 slots (0..8), Small has 1 slot (9). Put 10 and 11 into Ghost, leave ONLY
    #    Main slot 0 unpinned (freq=0) while pinning Main slots 1..8 and Small slot 9, then
    #    request both Ghost hits [10, 11] in ONE batch: miss 10 takes Main slot 0 (and pins it),
    #    miss 11 discovers all Main pinned and must restore m_head to 1 bit-for-bit!
    gpu_r, ref_r, truth_r = _make_s3_pair(
        num_items=32,
        num_resident=10,
        num_scratch=4,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=920,
    )
    # Push 9, 10 into Ghost by streaming cold misses 10, 11, 12 through Small (cap=1).
    for mid in (10, 11, 12):
        rm = torch.tensor([mid], dtype=torch.int32, device=dev)
        assert torch.equal(cache_fetch_(rm, gpu_r), cache_fetch_reference_(rm, ref_r))
    # Now Small holds 12, Main holds 0..8 (all freq=0), Ghost holds [9, 10, 11].
    # Pin Main 1..8 and Small 12, leaving ONLY Main slot 0 unpinned; request Ghost hits 10 & 11!
    req_rb = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 12, 10, 11], dtype=torch.int32, device=dev)
    assert torch.equal(cache_fetch_(req_rb, gpu_r), cache_fetch_reference_(req_rb, ref_r))
    _assert_s3_equal(gpu_r, ref_r)
    _verify_s3_invariants(gpu_r, truth_r)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_scratch_used_lifecycle_across_hits_put_and_reset() -> None:
    """Verify s3_state[10] (scratch_used) stays exact across spill, 0-miss hit, put([-1]), reset."""
    dev = torch.device("cuda:0")
    gpu_c, ref_c, truth = _make_s3_pair(
        num_items=32,
        num_resident=8,
        num_scratch=6,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=930,
    )
    # 1. Spill 4 items into scratch.
    req_spill = torch.arange(12, dtype=torch.int32, device=dev)
    assert torch.equal(cache_fetch_(req_spill, gpu_c), cache_fetch_reference_(req_spill, ref_c))
    assert int(gpu_c.directory_tensors()[5][10].item()) == 4
    _assert_s3_equal(gpu_c, ref_c)
    _verify_s3_invariants(gpu_c, truth)

    # 2. Consecutive 100% hits: first clears 4 scratch slots on zero-miss fast exit; second skips!
    req_hit = torch.arange(8, dtype=torch.int32, device=dev)
    for _ in range(2):
        assert torch.equal(cache_fetch_(req_hit, gpu_c), cache_fetch_reference_(req_hit, ref_c))
        assert int(gpu_c.directory_tensors()[5][10].item()) == 0
        _assert_s3_equal(gpu_c, ref_c)
        _verify_s3_invariants(gpu_c, truth)

    # 3. Spill again, then cache_put_([-1]) no-op must clear scratch and reset s3_state[10] = 0.
    assert torch.equal(cache_fetch_(req_spill, gpu_c), cache_fetch_reference_(req_spill, ref_c))
    assert int(gpu_c.directory_tensors()[5][10].item()) == 4
    noop_id = torch.tensor([-1], dtype=torch.int32, device=dev)
    noop_src = torch.zeros((1, 64), dtype=torch.uint8, device=dev)
    assert torch.equal(
        cache_put_(noop_id, gpu_c, (noop_src,)),
        cache_put_reference_(noop_id, ref_c, (noop_src,)),
    )
    assert int(gpu_c.directory_tensors()[5][10].item()) == 0
    _assert_s3_equal(gpu_c, ref_c)
    _verify_s3_invariants(gpu_c, truth)

    # 4. Spill to scratch, then reset_() must clear scratch, resident slots, and zero s3_state[10].
    assert torch.equal(cache_fetch_(req_spill, gpu_c), cache_fetch_reference_(req_spill, ref_c))
    assert int(gpu_c.directory_tensors()[5][10].item()) == 4
    gpu_c.reset_()
    ref_c.reset_()
    assert int(gpu_c.directory_tensors()[5][10].item()) == 0
    _assert_s3_equal(gpu_c, ref_c)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("num_slabs", [1, 2, 3, 4])
def test_gpu_s3_fifo_fused_multi_slab_uva_transfer_and_arena_overlap(num_slabs: int) -> None:
    """Multi-slab UVA transfers fuse 3 slabs/launch and support shared 1-D byte arenas."""
    dev = torch.device("cuda:0")
    num_items, num_res, num_scr = 16, 4, 2
    widths = [64, 128, 256, 512][:num_slabs]
    slabs_g: list[TieredSlab] = []
    slabs_r: list[TieredSlab] = []
    for idx, width in enumerate(widths):
        h_data = _make_payload(num_items, width, seed=700 + idx)
        h_g = h_data.clone().pin_memory()
        h_r = h_data.clone().pin_memory()
        d_g = torch.zeros((num_res + num_scr, width), dtype=torch.uint8, device=dev)
        d_r = torch.zeros((num_res + num_scr, width), dtype=torch.uint8, device=dev)
        slabs_g.append(TieredSlab(host=h_g, device=d_g))
        slabs_r.append(TieredSlab(host=h_r, device=d_r))

    gpu_c = SlotCache.empty(
        slabs=slabs_g, num_items=num_items, num_resident=num_res, num_scratch=num_scr
    )
    ref_c = SlotCache.empty(
        slabs=slabs_r, num_items=num_items, num_resident=num_res, num_scratch=num_scr
    )
    req = torch.tensor([0, 3, 7, 11, 12, 15], dtype=torch.int32, device=dev)
    with capture_triton_launches() as launched:
        out_g = cache_fetch_(req, gpu_c)
    out_r = cache_fetch_reference_(req, ref_c)
    assert torch.equal(out_g, out_r)
    _assert_s3_equal(gpu_c, ref_c)
    uva_launches = [n for n in launched if "slot_cache_uva_transfer_u32_kernel" in n]
    assert len(uva_launches) == (num_slabs + 2) // 3

    if num_slabs == 2:
        # Shared indexed 1-D byte arena is allowed; unindexed 2-D overlap is rejected.
        arena_h = torch.zeros((2 * num_items * 64,), dtype=torch.uint8, pin_memory=True)
        arena_d = torch.zeros((2 * (num_res + num_scr) * 64,), dtype=torch.uint8, device=dev)
        h_off0 = torch.arange(0, num_items * 64, 64, dtype=torch.int64, device=dev)
        h_off1 = h_off0 + num_items * 64
        d_off0 = torch.arange(0, (num_res + num_scr) * 64, 64, dtype=torch.int64, device=dev)
        d_off1 = d_off0 + (num_res + num_scr) * 64
        s0 = TieredSlab(arena_h, arena_d, h_off0, d_off0, slot_bytes=64)
        s1 = TieredSlab(arena_h, arena_d, h_off1, d_off1, slot_bytes=64)
        shared_c = SlotCache.empty(
            slabs=(s0, s1), num_items=num_items, num_resident=num_res, num_scratch=num_scr
        )
        assert len(shared_c.slabs) == 2
        with pytest.raises(ValueError, match="must not alias"):
            SlotCache.empty(
                slabs=(slabs_g[0], slabs_g[0]),
                num_items=num_items,
                num_resident=num_res,
                num_scratch=num_scr,
            )


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("res_frac", [0.18, 0.50, 0.94])
def test_gpu_s3_fifo_large_k512_residency_regimes_parity(res_frac: float) -> None:
    """Bit-for-bit parity at K=512 across 18%/50%/94% residency (small_exhausted + hot Main)."""
    dev = torch.device("cuda:0")
    num_items = 4096
    num_resident = int(num_items * res_frac)
    num_scratch = 513
    gpu_c, ref_c, truth = _make_s3_pair(
        num_items=num_items,
        num_resident=num_resident,
        num_scratch=num_scratch,
        slot_bytes=64,
        prepopulate=True,
        device=dev,
        seed=940 + num_resident,
    )
    gen = torch.Generator(device="cpu").manual_seed(950 + num_resident)
    for step in range(8):
        if step == 4:
            # Saturate all packed frequencies to 3 (max) and force a hot-Main CLOCK fast-forward.
            gpu_c.directory_tensors()[7].bitwise_or_(3)
            ref_c.directory_tensors()[7].bitwise_or_(3)
        req = torch.randperm(num_items, generator=gen)[:512].to(device=dev, dtype=torch.int32)
        out_g = cache_fetch_(req, gpu_c)
        out_r = cache_fetch_reference_(req, ref_c)
        assert torch.equal(out_g, out_r)
        _assert_s3_equal(gpu_c, ref_c)
    _verify_s3_invariants(gpu_c, truth)
