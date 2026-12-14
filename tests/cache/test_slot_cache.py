"""Unit, parity, compile, graph, and MoE integration tests for ``piper_kernels.cache``."""

from __future__ import annotations

import pytest
import torch
from _accelerators import mock_cuda_target, rdna4_available, sm80_plus_available
from torch._subclasses.fake_tensor import FakeTensorMode
from triton import knobs as triton_knobs

from piper_kernels.cache import (
    CacheMode,
    SlotCache,
    TieredSlab,
    cache_fetch_,
    cache_rebalance_,
    slot_cache_storage_specs,
)
from piper_kernels.cache._slot_cache.reference import (
    cache_fetch_reference_,
    cache_rebalance_reference_,
)
from piper_kernels.ops import moe_ffn
from piper_kernels.weights import ConvRotTrellisTensor

_HAS_GPU = sm80_plus_available() or rdna4_available()
_GPU = pytest.mark.skipif(
    not _HAS_GPU, reason="requires NVIDIA SM80+ or AMD RDNA4 (gfx1200/gfx1201) GPU"
)


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


def _make_item_payload(num_items: int, slot_bytes: int, *, seed: int = 0) -> torch.Tensor:
    """Create deterministic per-item uint8 payloads with unique item tags in first 4 bytes."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    data = torch.randint(0, 256, (num_items, slot_bytes), dtype=torch.uint8, generator=gen)
    tags = torch.arange(num_items, dtype=torch.int32).view(num_items, 1).view(torch.uint8)
    data[:, :4].copy_(tags)
    return data


def _make_paired_caches(
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int,
    slot_bytes: int,
    mode: CacheMode,
    prepopulate: bool,
    device: torch.device,
    seed: int = 0,
) -> tuple[SlotCache, SlotCache, torch.Tensor]:
    """Create identical GPU and reference ``SlotCache`` pairs plus ground-truth item bytes."""
    truth = _make_item_payload(num_items, slot_bytes, seed=seed)
    if prepopulate:
        res_items: list[int] | None = list(range(num_resident))
        host_items: list[int] | None = (
            list(range(num_resident, num_items)) if mode == "exclusive" else list(range(num_items))
        )
        n_host = len(host_items)
    else:
        res_items = None
        host_items = None
        n_host = num_items

    caches: list[SlotCache] = []
    for _ in range(2):
        h_slab = torch.zeros((n_host, slot_bytes), dtype=torch.uint8, pin_memory=True)
        d_slab = torch.zeros(
            (num_resident + num_scratch, slot_bytes), dtype=torch.uint8, device=device
        )
        if prepopulate:
            assert res_items is not None
            assert host_items is not None
            if num_resident > 0:
                d_slab[:num_resident].copy_(truth[res_items])
            if n_host > 0:
                h_slab.copy_(truth[host_items])
        else:
            h_slab.copy_(truth)
        caches.append(
            SlotCache.empty(
                slabs=(TieredSlab(host=h_slab, device=d_slab),),
                num_items=num_items,
                num_resident=num_resident,
                num_scratch=num_scratch,
                mode=mode,
                policy="ewma",
                initial_resident_items=res_items,
                initial_host_items=host_items,
            )
        )
    return caches[0], caches[1], truth


def _assert_caches_equal(gpu_cache: SlotCache, ref_cache: SlotCache) -> None:
    torch.cuda.synchronize()
    assert torch.equal(gpu_cache.item_to_slot, ref_cache.item_to_slot)
    assert torch.equal(gpu_cache.item_to_host, ref_cache.item_to_host)
    for g_t, r_t in zip(gpu_cache.directory_tensors(), ref_cache.directory_tensors(), strict=True):
        if g_t.is_floating_point():
            torch.testing.assert_close(g_t, r_t, rtol=1e-5, atol=1e-5)
        else:
            assert torch.equal(g_t, r_t)
    for g_s, r_s in zip(gpu_cache.slabs, ref_cache.slabs, strict=True):
        assert torch.equal(g_s.device, r_s.device)
        assert torch.equal(g_s.host, r_s.host)


def _assert_exclusive_1copy_invariant(cache: SlotCache, truth: torch.Tensor) -> None:
    """Verify every item exists in exactly one place (host OR resident device) with intact bytes."""
    torch.cuda.synchronize()
    i2s = cache.item_to_slot.cpu().tolist()
    i2h = cache.item_to_host.cpu().tolist()
    slab = cache.slabs[0]
    dev_cpu = slab.device.cpu()
    n_res = cache.num_resident
    base = cache.slot_base
    seen_dev: set[int] = set()
    seen_scr: set[int] = set()
    seen_host: set[int] = set()
    scr_items = cache.directory_tensors()[3].cpu().tolist()
    for e in range(cache.num_items):
        s = i2s[e]
        h = i2h[e]
        in_res = base <= s < base + n_res
        in_scr = base + n_res <= s < base + n_res + cache.num_scratch
        if in_res:
            assert h < 0, f"item {e} in both resident slot {s} and host slot {h}"
            local_s = s - base
            assert local_s not in seen_dev, f"duplicate resident slot {local_s}"
            seen_dev.add(local_s)
            assert torch.equal(dev_cpu[local_s], truth[e])
        else:
            assert h >= 0, f"item {e} missing from both resident device and host"
            assert h not in seen_host, f"duplicate host slot {h}"
            seen_host.add(h)
            assert torch.equal(slab.host[h], truth[e])
            if in_scr:
                scr_j = s - (base + n_res)
                assert scr_j not in seen_scr, f"duplicate scratch slot {scr_j}"
                seen_scr.add(scr_j)
                assert scr_items[scr_j] == e, f"scratch_items[{scr_j}]={scr_items[scr_j]} != {e}"
                assert torch.equal(dev_cpu[s - base], truth[e])
    for scr_j, occ in enumerate(scr_items):
        if occ >= 0:
            assert scr_j in seen_scr, f"stale scratch_items[{scr_j}]={occ}"


# ---------------------------------------------------------------------------
# Portable CPU / meta / FakeTensor contract & validation tests
# ---------------------------------------------------------------------------


def test_storage_specs_and_meta_tracing() -> None:
    specs = slot_cache_storage_specs(num_items=256, num_resident=64, num_scratch=8)
    assert specs.num_items == 256
    assert specs.num_resident == 64
    assert specs.num_scratch == 8
    assert specs.tensors["item_to_slot"] == ((256,), torch.int32)
    assert specs.tensors["ewma"] == ((256,), torch.float32)
    assert specs.tensors["hit_count"] == ((256,), torch.int64)
    assert specs.tensors["ewma_state"] == ((2 + 64 + 8,), torch.int64)

    h0 = torch.empty((192, 128), dtype=torch.uint8, device="meta")
    d0 = torch.empty((72, 128), dtype=torch.uint8, device="meta")
    h1 = torch.empty((192 * 256,), dtype=torch.uint8, device="meta")
    d1 = torch.empty((72 * 256,), dtype=torch.uint8, device="meta")
    ho1 = torch.empty((192,), dtype=torch.int64, device="meta")
    do1 = torch.empty((72,), dtype=torch.int64, device="meta")
    cache = SlotCache.empty(
        slabs=(
            TieredSlab(host=h0, device=d0),
            TieredSlab(host=h1, device=d1, host_offsets=ho1, device_offsets=do1, slot_bytes=256),
        ),
        num_items=256,
        num_resident=64,
        num_scratch=8,
    )
    req = torch.empty((4, 8), dtype=torch.int32, device="meta")
    out = cache_fetch_(req, cache, promote=True, max_promote=2, decay=0.95, hysteresis=1.1)
    assert out.shape == (4, 8)
    assert out.dtype is torch.int32
    assert out.device.type == "meta"
    cache_rebalance_(cache, max_swaps=16)


def test_fake_tensor_mode_tracing() -> None:
    with FakeTensorMode():
        h = torch.empty((32, 64), dtype=torch.uint8, device="cpu")
        d = torch.empty((12, 64), dtype=torch.uint8, device="cuda")
        slab = TieredSlab(host=h, device=d)
        specs = SlotCache.storage_specs(num_items=32, num_resident=8, num_scratch=4)
        tensors = {
            name: torch.empty(shape, dtype=dtype, device="cuda")
            for name, (shape, dtype) in specs.tensors.items()
        }
        cache = SlotCache.from_tensors(
            slabs=(slab,), tensors=tensors, num_items=32, num_resident=8, num_scratch=4
        )
        req = torch.empty((2, 4), dtype=torch.int64, device="cuda")
        out = cache_fetch_(req, cache)
        assert out.shape == (2, 4)
        assert out.dtype is torch.int32
        cache_rebalance_(cache)


def test_validation_rejects_bad_configs_and_cpu() -> None:
    with pytest.raises(ValueError, match="mode"):
        slot_cache_storage_specs(num_items=8, num_resident=4, mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="policy"):
        slot_cache_storage_specs(num_items=8, num_resident=4, policy="lru")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_resident \\+ num_scratch"):
        slot_cache_storage_specs(num_items=8, num_resident=0, num_scratch=0)

    h_unpinned = torch.zeros((8, 16), dtype=torch.uint8)
    d_cpu = torch.zeros((4, 16), dtype=torch.uint8)
    with pytest.raises(ValueError, match="pinned"):
        TieredSlab(host=h_unpinned, device=d_cpu)

    i2s = torch.full((8,), -1, dtype=torch.int32)
    i2h = torch.arange(8, dtype=torch.int32)
    s2i = torch.full((4,), -1, dtype=torch.int32)
    scr = torch.full((0,), -1, dtype=torch.int32)
    ewma = torch.zeros((8,), dtype=torch.float32)
    hits = torch.zeros((8,), dtype=torch.int64)
    step = torch.zeros((1,), dtype=torch.int64)
    ewma_state = torch.zeros((6,), dtype=torch.int64)
    req = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        torch.ops.piper_kernels.cache_ewma_fetch_.default(
            req,
            [h_unpinned],
            [d_cpu],
            [None],
            [None],
            [16],
            i2s,
            i2h,
            s2i,
            scr,
            ewma,
            hits,
            step,
            ewma_state,
            0,
            True,
            -1,
            0.99,
            1.05,
            True,
        )
    assert int(step.item()) == 0
    assert torch.all(ewma == 0)


# ---------------------------------------------------------------------------
# GPU parity, invariant, multi-tier, rebalance, compile, graph, & MoE tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("mode", ["exclusive", "inclusive"])
@pytest.mark.parametrize("prepopulate", [True, False])
def test_gpu_ewma_fetch_parity_and_invariants(mode: CacheMode, prepopulate: bool) -> None:
    dev = torch.device("cuda:0")
    gpu_cache, ref_cache, truth = _make_paired_caches(
        num_items=64,
        num_resident=16,
        num_scratch=8,
        slot_bytes=2176,
        mode=mode,
        prepopulate=prepopulate,
        device=dev,
        seed=101,
    )
    gen = torch.Generator(device="cpu").manual_seed(2026)

    with torch.inference_mode():
        for step_idx in range(35):
            hot = torch.randint(0, 20, (6,), dtype=torch.int32, generator=gen)
            cold = torch.randint(20, 64, (4,), dtype=torch.int32, generator=gen)
            req_cpu = torch.cat([hot, cold, torch.tensor([-1, 64], dtype=torch.int32)])
            req = req_cpu.view(3, 4).to(dev)
            promote = (step_idx % 5) != 4
            max_p = None if (step_idx % 3 == 0) else 2

            out_gpu = cache_fetch_(
                req, gpu_cache, promote=promote, max_promote=max_p, decay=0.95, hysteresis=1.05
            )
            out_ref = cache_fetch_reference_(
                req, ref_cache, promote=promote, max_promote=max_p, decay=0.95, hysteresis=1.05
            )
            assert torch.equal(out_gpu, out_ref)
            _assert_caches_equal(gpu_cache, ref_cache)
            if mode == "exclusive" and prepopulate:
                _assert_exclusive_1copy_invariant(gpu_cache, truth)
            if mode == "inclusive":
                assert torch.equal(gpu_cache.slabs[0].host, truth)


@pytest.mark.gpu
@_GPU
def test_gpu_active_resident_pinning_and_persistent_scratch() -> None:
    """Active resident hits stay pinned; EWMA scratch persists across steps until evicted/reset."""
    dev = torch.device("cuda:0")
    gpu_cache, ref_cache, truth = _make_paired_caches(
        num_items=4,
        num_resident=2,
        num_scratch=2,
        slot_bytes=256,
        mode="exclusive",
        prepopulate=True,
        device=dev,
        seed=7,
    )
    with torch.inference_mode():
        for _ in range(5):
            req = torch.tensor([2], dtype=torch.int32, device=dev)
            cache_fetch_(req, gpu_cache, promote=False)
            cache_fetch_reference_(req, ref_cache, promote=False)

        req_all = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
        out_g = cache_fetch_(req_all, gpu_cache, promote=True, hysteresis=1.0)
        out_r = cache_fetch_reference_(req_all, ref_cache, promote=True, hysteresis=1.0)
        assert torch.equal(out_g, out_r)
        assert out_g.cpu().tolist() == [0, 1, 2]
        _assert_caches_equal(gpu_cache, ref_cache)
        _assert_exclusive_1copy_invariant(gpu_cache, truth)

        # Item 2 stays warm in inclusive scratch slot 2 on the next fetch of [0].
        req_next = torch.tensor([0], dtype=torch.int32, device=dev)
        out_g2 = cache_fetch_(req_next, gpu_cache, promote=True)
        out_r2 = cache_fetch_reference_(req_next, ref_cache, promote=True)
        assert torch.equal(out_g2, out_r2)
        assert int(gpu_cache.item_to_slot[2].item()) == 2
        _assert_caches_equal(gpu_cache, ref_cache)
        _assert_exclusive_1copy_invariant(gpu_cache, truth)

        # Explicit reset_() clears persistent scratch mappings.
        gpu_cache.reset_()
        assert int(gpu_cache.item_to_slot[2].item()) == -1
        assert gpu_cache.directory_tensors()[3].cpu().tolist() == [-1, -1]


def _build_two_tier_pair(
    dev: torch.device,
    *,
    meta_truth: torch.Tensor,
    bs0_truth: torch.Tensor,
    bs1_truth: torch.Tensor,
    guard_bytes: int,
) -> tuple[SlotCache, SlotCache, torch.Tensor, torch.Tensor]:
    num_items = meta_truth.shape[0]
    meta_bytes = meta_truth.shape[1]
    bs0_bytes = bs0_truth.shape[1]
    bs1_bytes = bs1_truth.shape[1]

    shared_i2s = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
    shared_meta_dev = torch.zeros((10, meta_bytes), dtype=torch.uint8, device=dev)
    t0_base = guard_bytes
    t1_base = t0_base + 5 * bs0_bytes + guard_bytes
    shared_bs_dev = torch.full(
        (t1_base + 5 * bs1_bytes + guard_bytes,), 0xAB, dtype=torch.uint8, device=dev
    )

    def _make_tier(
        res_ids: list[int],
        host_ids: list[int],
        bs_truth: torch.Tensor,
        bs_bytes: int,
        slot_base: int,
        arena_base: int,
    ) -> SlotCache:
        h_meta = torch.zeros((len(host_ids), meta_bytes), dtype=torch.uint8, pin_memory=True)
        h_bs = torch.zeros((len(host_ids) * bs_bytes,), dtype=torch.uint8, pin_memory=True)
        h_off = torch.arange(len(host_ids), dtype=torch.int64, device=dev) * bs_bytes
        d_off = torch.arange(5, dtype=torch.int64, device=dev) * bs_bytes + arena_base
        for s, e in enumerate(res_ids):
            shared_meta_dev[slot_base + s].copy_(meta_truth[e])
            shared_bs_dev[arena_base + s * bs_bytes : arena_base + (s + 1) * bs_bytes].copy_(
                bs_truth[e]
            )
        for i, e in enumerate(host_ids):
            h_meta[i].copy_(meta_truth[e])
            h_bs[i * bs_bytes : (i + 1) * bs_bytes].copy_(bs_truth[e])
        return SlotCache.empty(
            slabs=(
                TieredSlab(host=h_meta, device=shared_meta_dev[slot_base : slot_base + 5]),
                TieredSlab(
                    host=h_bs,
                    device=shared_bs_dev,
                    host_offsets=h_off,
                    device_offsets=d_off,
                    slot_bytes=bs_bytes,
                ),
            ),
            num_items=num_items,
            num_resident=3,
            num_scratch=2,
            mode="exclusive",
            slot_base=slot_base,
            item_to_slot=shared_i2s,
            initial_resident_items=res_ids,
            initial_host_items=host_ids,
        )

    c0 = _make_tier([0, 2, 4], [6, 8, 10, 12, 14], bs0_truth, bs0_bytes, 0, t0_base)
    c1 = _make_tier([1, 3, 5], [7, 9, 11, 13, 15], bs1_truth, bs1_bytes, 5, t1_base)
    return c0, c1, shared_bs_dev, shared_i2s


@pytest.mark.gpu
@_GPU
def test_gpu_mixed_bitrate_two_slab_multi_tier_shared_table() -> None:
    """Two bitrate tiers share one item_to_slot, one meta slab, and one 1-D bitstreams arena."""
    dev = torch.device("cuda:0")
    guard_bytes = 64
    meta_truth = _make_item_payload(16, 128, seed=31)
    bs0_truth = _make_item_payload(16, 512, seed=32)
    bs1_truth = _make_item_payload(16, 1024, seed=33)

    with torch.inference_mode():
        g0, g1, g_arena, g_i2s = _build_two_tier_pair(
            dev,
            meta_truth=meta_truth,
            bs0_truth=bs0_truth,
            bs1_truth=bs1_truth,
            guard_bytes=guard_bytes,
        )
        r0, r1, r_arena, r_i2s = _build_two_tier_pair(
            dev,
            meta_truth=meta_truth,
            bs0_truth=bs0_truth,
            bs1_truth=bs1_truth,
            guard_bytes=guard_bytes,
        )
        gen = torch.Generator(device="cpu").manual_seed(99)
        for _ in range(25):
            req = torch.randint(0, 16, (2, 3), dtype=torch.int32, generator=gen).to(dev)
            cache_fetch_(req, g0, max_promote=1, decay=0.95, hysteresis=1.0)
            out_g = cache_fetch_(req, g1, max_promote=1, decay=0.95, hysteresis=1.0)
            cache_fetch_reference_(req, r0, max_promote=1, decay=0.95, hysteresis=1.0)
            out_r = cache_fetch_reference_(req, r1, max_promote=1, decay=0.95, hysteresis=1.0)
            assert torch.equal(out_g, out_r)
            assert torch.equal(g_i2s, r_i2s)
            assert torch.equal(g_arena, r_arena)
            assert torch.all(g_arena[:guard_bytes] == 0xAB)
            assert torch.all(g_arena[-guard_bytes:] == 0xAB)
            _assert_caches_equal(g0, r0)
            _assert_caches_equal(g1, r1)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("mode", ["exclusive", "inclusive"])
def test_gpu_rebalance_parity_large_global_pool(mode: CacheMode) -> None:
    """Verify ``cache_rebalance_`` on a multi-block (>512) global pool."""
    dev = torch.device("cuda:0")
    gpu_cache, ref_cache, truth = _make_paired_caches(
        num_items=1024,
        num_resident=128,
        num_scratch=8,
        slot_bytes=1024,
        mode=mode,
        prepopulate=True,
        device=dev,
        seed=555,
    )
    gen = torch.Generator(device="cpu").manual_seed(777)
    with torch.inference_mode():
        for _ in range(15):
            hot_offloaded = torch.randint(500, 560, (16,), dtype=torch.int32, generator=gen).to(dev)
            cache_fetch_(hot_offloaded, gpu_cache, promote=False, decay=0.98)
            cache_fetch_reference_(hot_offloaded, ref_cache, promote=False, decay=0.98)

        cache_rebalance_(gpu_cache, max_swaps=32, hysteresis=1.0)
        cache_rebalance_reference_(ref_cache, max_swaps=32, hysteresis=1.0)
        _assert_caches_equal(gpu_cache, ref_cache)
        if mode == "exclusive":
            _assert_exclusive_1copy_invariant(gpu_cache, truth)

        cache_rebalance_(gpu_cache, max_swaps=None, hysteresis=1.0)
        cache_rebalance_reference_(ref_cache, max_swaps=None, hysteresis=1.0)
        _assert_caches_equal(gpu_cache, ref_cache)
        if mode == "exclusive":
            _assert_exclusive_1copy_invariant(gpu_cache, truth)


@pytest.mark.gpu
@_GPU
def test_gpu_moe_ffn_end_to_end_exclusive_cache() -> None:
    """Run real ``moe_ffn`` fed by 1-copy exclusive ``SlotCache`` and verify numerical parity."""
    dev = torch.device("cuda:0")
    num_experts, num_res, num_scr = 32, 8, 4
    hidden, inter = 256, 128
    dtype = torch.bfloat16

    gen = torch.Generator(device=dev).manual_seed(42)
    full_gu = (
        torch.randn((num_experts, 2 * inter, hidden), device=dev, dtype=dtype, generator=gen) * 0.05
    )
    full_dn = (
        torch.randn((num_experts, hidden, inter), device=dev, dtype=dtype, generator=gen) * 0.05
    )
    gu_bytes = 2 * inter * hidden * 2
    dn_bytes = hidden * inter * 2
    slot_bytes = gu_bytes + dn_bytes

    h_slab = torch.zeros((num_experts - num_res, slot_bytes), dtype=torch.uint8, pin_memory=True)
    d_slab = torch.zeros((num_res + num_scr, slot_bytes), dtype=torch.uint8, device=dev)
    for e in range(num_res):
        d_slab[e, :gu_bytes].copy_(full_gu[e].contiguous().view(torch.uint8).view(-1))
        d_slab[e, gu_bytes:].copy_(full_dn[e].contiguous().view(torch.uint8).view(-1))
    for i, e in enumerate(range(num_res, num_experts)):
        h_slab[i, :gu_bytes].copy_(full_gu[e].cpu().contiguous().view(torch.uint8).view(-1))
        h_slab[i, gu_bytes:].copy_(full_dn[e].cpu().contiguous().view(torch.uint8).view(-1))

    slot_elems = slot_bytes // 2
    gu_view = (
        d_slab[:, :gu_bytes]
        .view(dtype)
        .as_strided((num_res + num_scr, 2 * inter, hidden), (slot_elems, hidden, 1))
    )
    dn_view = (
        d_slab[:, gu_bytes:]
        .view(dtype)
        .as_strided((num_res + num_scr, hidden, inter), (slot_elems, inter, 1))
    )

    cache = SlotCache.empty(
        slabs=(TieredSlab(host=h_slab, device=d_slab),),
        num_items=num_experts,
        num_resident=num_res,
        num_scratch=num_scr,
        mode="exclusive",
        initial_resident_items=list(range(num_res)),
        initial_host_items=list(range(num_res, num_experts)),
    )
    cpu_gen = torch.Generator(device="cpu").manual_seed(123)
    with torch.inference_mode():
        for step_idx in range(15):
            x = torch.randn((1, hidden), device=dev, dtype=dtype, generator=gen)
            topk_ids = (
                torch.randperm(num_experts, generator=cpu_gen)[:4]
                .view(1, 4)
                .to(device=dev, dtype=torch.int32)
            )
            topk_w = torch.softmax(
                torch.randn((1, 4), device=dev, dtype=torch.float32, generator=gen), dim=-1
            )
            cache_fetch_(topk_ids, cache, promote=True, max_promote=2, decay=0.95, hysteresis=1.0)
            out_cached = moe_ffn(
                x, gu_view, dn_view, topk_ids, topk_w, expert_to_slot=cache.item_to_slot
            )
            out_dense = moe_ffn(x, full_gu, full_dn, topk_ids, topk_w)
            torch.testing.assert_close(out_cached, out_dense, rtol=1e-2, atol=1e-2)
            if step_idx == 7:
                cache_rebalance_(cache, max_swaps=4)


@pytest.mark.gpu
@_GPU
def test_gpu_opcheck_and_kernel_dispatch() -> None:
    dev = torch.device("cuda:0")
    c_op, _, _ = _make_paired_caches(
        num_items=32,
        num_resident=8,
        num_scratch=4,
        slot_bytes=512,
        mode="exclusive",
        prepopulate=True,
        device=dev,
    )
    req_op = torch.tensor([[0, 8, 9, 10]], dtype=torch.int32, device=dev)
    s0 = c_op.slabs[0]
    i2s, i2h, s2i, scr, ewma, hits, step, ewma_state = c_op.directory_tensors()
    # aot_eager auto_functionalize clones pinned CPU host tensors into unpinned memory;
    # real Inductor torch.compile reinplacing is verified in test_gpu_torch_compile_dynamic_parity.
    opcheck_utils = ("test_schema", "test_autograd_registration", "test_faketensor")
    with torch.inference_mode():
        res_fetch = torch.library.opcheck(
            torch.ops.piper_kernels.cache_ewma_fetch_,
            (
                req_op,
                [s0.host],
                [s0.device],
                [None],
                [None],
                [512],
                i2s,
                i2h,
                s2i,
                scr,
                ewma,
                hits,
                step,
                ewma_state,
                0,
                True,
                2,
                0.99,
                1.05,
                True,
            ),
            test_utils=opcheck_utils,
        )
        assert set(res_fetch.values()) == {"SUCCESS"}
        res_rebal = torch.library.opcheck(
            torch.ops.piper_kernels.cache_ewma_rebalance_,
            (
                [s0.host],
                [s0.device],
                [None],
                [None],
                [512],
                i2s,
                i2h,
                s2i,
                scr,
                ewma,
                hits,
                step,
                ewma_state,
                0,
                4,
                1.0,
                True,
            ),
            test_utils=opcheck_utils,
        )
        assert set(res_rebal.values()) == {"SUCCESS"}

    launched: list[str] = []
    runtime_knobs = triton_knobs.runtime
    prev_hook = runtime_knobs.launch_enter_hook

    def _hook(meta: object) -> None:
        get_fn = getattr(meta, "get", None)
        if callable(get_fn):
            data = get_fn()
            if isinstance(data, dict) and "name" in data:
                launched.append(str(data["name"]))

    runtime_knobs.launch_enter_hook = _hook
    try:
        with torch.inference_mode():
            cache_fetch_(req_op, c_op, promote=True, max_promote=2)
            cache_rebalance_(c_op, max_swaps=2)
            torch.cuda.synchronize()
    finally:
        runtime_knobs.launch_enter_hook = prev_hook

    assert any("slot_cache_ewma_fetch_kernel" in n for n in launched), launched
    assert any("slot_cache_ewma_rebalance_kernel" in n for n in launched), launched
    assert any("slot_cache_uva_transfer_u32_kernel" in n for n in launched), launched


@pytest.mark.gpu
@_GPU
def test_gpu_torch_compile_dynamic_parity() -> None:
    dev = torch.device("cuda:0")
    g_comp, r_comp, truth_c = _make_paired_caches(
        num_items=48,
        num_resident=12,
        num_scratch=8,
        slot_bytes=512,
        mode="exclusive",
        prepopulate=True,
        device=dev,
        seed=88,
    )

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_fetch(req: torch.Tensor) -> torch.Tensor:
        return cache_fetch_(req, g_comp, promote=True, max_promote=2, decay=0.95, hysteresis=1.05)

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_rebalance() -> None:
        cache_rebalance_(g_comp, max_swaps=4, hysteresis=1.0)

    with torch.inference_mode():
        for req_list in ([[0, 12, 13, 14]], [[12, 15], [16, 17]], [[18, 19, 20, 21, 22, 23]]):
            req_t = torch.tensor(req_list, dtype=torch.int32, device=dev)
            out_c = compiled_fetch(req_t)
            out_r = cache_fetch_reference_(
                req_t, r_comp, promote=True, max_promote=2, decay=0.95, hysteresis=1.05
            )
            assert torch.equal(out_c, out_r)
        compiled_rebalance()
        cache_rebalance_reference_(r_comp, max_swaps=4, hysteresis=1.0)
        _assert_caches_equal(g_comp, r_comp)
        _assert_exclusive_1copy_invariant(g_comp, truth_c)


@pytest.mark.gpu
@_GPU
def test_gpu_cudagraph_capture_and_replay() -> None:
    dev = torch.device("cuda:0")
    g_gr, r_gr, truth_g = _make_paired_caches(
        num_items=32,
        num_resident=8,
        num_scratch=4,
        slot_bytes=1024,
        mode="exclusive",
        prepopulate=True,
        device=dev,
        seed=99,
    )
    req_buf = torch.tensor([0, 8, 9, 10], dtype=torch.int32, device=dev)
    with torch.inference_mode():
        g_warm, _, _ = _make_paired_caches(
            num_items=32,
            num_resident=8,
            num_scratch=4,
            slot_bytes=1024,
            mode="exclusive",
            prepopulate=True,
            device=dev,
        )
        cache_fetch_(req_buf, g_warm, promote=True, max_promote=2, decay=0.95, hysteresis=1.0)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_graph = cache_fetch_(
                req_buf, g_gr, promote=True, max_promote=2, decay=0.95, hysteresis=1.0
            )
        torch.cuda.synchronize()

        for vals in (
            [0, 8, 9, 10],
            [8, 9, 11, 12],
            [11, 12, 13, 14],
            [11, 12, 15, 16],
            [15, 16, 17, 18],
        ):
            req_buf.copy_(torch.tensor(vals, dtype=torch.int32, device=dev))
            graph.replay()
            torch.cuda.synchronize()
            out_ref = cache_fetch_reference_(
                req_buf, r_gr, promote=True, max_promote=2, decay=0.95, hysteresis=1.0
            )
            assert torch.equal(out_graph, out_ref)
            _assert_caches_equal(g_gr, r_gr)
            _assert_exclusive_1copy_invariant(g_gr, truth_g)


@pytest.mark.gpu
@_GPU
def test_gpu_edge_cases_and_guardrails() -> None:
    dev = torch.device("cuda:0")
    g_c, r_c, _ = _make_paired_caches(
        num_items=16,
        num_resident=4,
        num_scratch=4,
        slot_bytes=256,
        mode="inclusive",
        prepopulate=False,
        device=dev,
    )
    with torch.inference_mode():
        raw_i64 = torch.tensor([[0, 99, 1, 99], [2, 99, 3, 99]], dtype=torch.int64, device=dev)
        strided_i64 = raw_i64[:, ::2]
        assert not strided_i64.is_contiguous()
        assert torch.equal(cache_fetch_(strided_i64, g_c), cache_fetch_reference_(strided_i64, r_c))
        _assert_caches_equal(g_c, r_c)

        empty_req = torch.empty((0, 4), dtype=torch.int32, device=dev)
        out_eg = cache_fetch_(empty_req, g_c)
        assert out_eg.shape == (0, 4)
        assert torch.equal(out_eg, cache_fetch_reference_(empty_req, r_c))
        _assert_caches_equal(g_c, r_c)

        g_c.reset_()
        torch.cuda.synchronize()
        assert torch.all(g_c.item_to_slot == -1)

    g_ag, _, _ = _make_paired_caches(
        num_items=8,
        num_resident=4,
        num_scratch=2,
        slot_bytes=64,
        mode="inclusive",
        prepopulate=False,
        device=dev,
    )
    g_ag.directory_tensors()[4].requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd"):
        cache_fetch_(torch.tensor([0, 1], dtype=torch.int32, device=dev), g_ag)


def _make_synthetic_trellis_weight(
    *,
    num_experts: int,
    rows: int,
    cols: int,
    dev: torch.device,
    gen: torch.Generator,
) -> ConvRotTrellisTensor:
    blocks = cols // 256
    row_bytes = (4 * 256) // 8
    bit_b = rows * blocks * row_bytes
    bits = torch.randint(
        0, 256, (num_experts * bit_b,), device=dev, dtype=torch.uint8, generator=gen
    )
    scale = (
        torch.rand((num_experts, rows, 1), device=dev, dtype=torch.float32, generator=gen) * 0.05
        + 0.01
    )
    b_scales = torch.randint(
        1, 64, (num_experts, rows, blocks), device=dev, dtype=torch.uint8, generator=gen
    )
    row_off = (
        torch.arange(rows + 1, device=dev, dtype=torch.int32)
        .mul(row_bytes)
        .unsqueeze(0)
        .expand(num_experts, -1)
        .contiguous()
    )
    slot_off = torch.arange(num_experts, device=dev, dtype=torch.int64) * bit_b
    return ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": bits,
            "scale": scale,
            "block_scales": b_scales,
            "row_offsets": row_off,
            "slot_offsets": slot_off,
        },
        {"block_size": 256, "group_size": 256, "dtype": torch.bfloat16},
    )


def _pack_trellis_moe_2slab_cache(
    gu_full: ConvRotTrellisTensor,
    dn_full: ConvRotTrellisTensor,
    *,
    num_res: int,
    num_scr: int,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, SlotCache]:
    gu_st, gu_meta = gu_full.as_storage()
    dn_st, dn_meta = dn_full.as_storage()
    dev = gu_st["bitstreams"].device
    num_experts = int(gu_st["scale"].shape[0])
    num_dev_slots = num_res + num_scr
    n_host = num_experts - num_res

    fields = (
        gu_st["scale"],
        gu_st["block_scales"],
        gu_st["row_offsets"],
        dn_st["scale"],
        dn_st["block_scales"],
        dn_st["row_offsets"],
    )
    offsets: list[int] = []
    sizes: list[int] = []
    cursor = 0
    for f in fields:
        offsets.append(cursor)
        b = int(f[0].numel() * f.element_size())
        sizes.append(b)
        cursor = _align16(cursor + b)
    meta_stride = cursor

    gu_bit_b = int(gu_st["slot_offsets"][1].item() - gu_st["slot_offsets"][0].item())
    dn_bit_b = int(dn_st["slot_offsets"][1].item() - dn_st["slot_offsets"][0].item())
    o_dn_bit = _align16(gu_bit_b)
    bit_stride = _align16(o_dn_bit + dn_bit_b)

    h_meta = torch.zeros((n_host, meta_stride), dtype=torch.uint8, pin_memory=True)
    d_meta = torch.zeros((num_dev_slots, meta_stride), dtype=torch.uint8, device=dev)
    h_bits = torch.zeros((n_host * bit_stride,), dtype=torch.uint8, pin_memory=True)
    d_bits = torch.zeros((num_dev_slots * bit_stride,), dtype=torch.uint8, device=dev)
    h_bit_off = torch.arange(n_host, dtype=torch.int64, device=dev) * bit_stride
    d_bit_off = torch.arange(num_dev_slots, dtype=torch.int64, device=dev) * bit_stride

    def _pack(meta_row: torch.Tensor, bit_slice: torch.Tensor, e: int) -> None:
        for f, off, sz in zip(fields, offsets, sizes, strict=True):
            meta_row[off : off + sz].copy_(f[e].contiguous().view(torch.uint8).view(-1))
        g0 = int(gu_st["slot_offsets"][e].item())
        d0 = int(dn_st["slot_offsets"][e].item())
        bit_slice[:gu_bit_b].copy_(gu_st["bitstreams"][g0 : g0 + gu_bit_b])
        bit_slice[o_dn_bit : o_dn_bit + dn_bit_b].copy_(dn_st["bitstreams"][d0 : d0 + dn_bit_b])

    for s in range(num_res):
        _pack(d_meta[s], d_bits[s * bit_stride : (s + 1) * bit_stride], s)
    for i, e in enumerate(range(num_res, num_experts)):
        _pack(h_meta[i], h_bits[i * bit_stride : (i + 1) * bit_stride], e)

    def _view(idx: int) -> torch.Tensor:
        f = fields[idx]
        off, sz = offsets[idx], sizes[idx]
        dt = f.dtype
        shape = (num_dev_slots, *f.shape[1:])
        elem_stride = meta_stride // dt.itemsize
        strides = (elem_stride, *f.stride()[1:])
        return d_meta[:, off : off + sz].view(dt).as_strided(shape, strides)

    gu_cached = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": d_bits,
            "scale": _view(0),
            "block_scales": _view(1),
            "row_offsets": _view(2),
            "slot_offsets": d_bit_off,
        },
        gu_meta,
    )
    dn_cached = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": d_bits,
            "scale": _view(3),
            "block_scales": _view(4),
            "row_offsets": _view(5),
            "slot_offsets": d_bit_off + o_dn_bit,
        },
        dn_meta,
    )
    cache = SlotCache.empty(
        slabs=(
            TieredSlab(host=h_meta, device=d_meta),
            TieredSlab(
                host=h_bits,
                device=d_bits,
                host_offsets=h_bit_off,
                device_offsets=d_bit_off,
                slot_bytes=bit_stride,
            ),
        ),
        num_items=num_experts,
        num_resident=num_res,
        num_scratch=num_scr,
        mode="exclusive",
        initial_resident_items=list(range(num_res)),
        initial_host_items=list(range(num_res, num_experts)),
    )
    return gu_cached, dn_cached, cache


@pytest.mark.gpu
@_GPU
def test_gpu_convrot_trellis_moe_2slab_exclusive_end_to_end() -> None:
    """Real 3-D ConvRotTrellisTensor MoE backed by 2-slab exclusive SlotCache (meta + 1-D arena)."""
    dev = torch.device("cuda:0")
    num_experts, hidden, inter = 16, 256, 256
    gen = torch.Generator(device=dev).manual_seed(314)
    cpu_gen = torch.Generator(device="cpu").manual_seed(909)

    with torch.inference_mode():
        gu_full = _make_synthetic_trellis_weight(
            num_experts=num_experts, rows=2 * inter, cols=hidden, dev=dev, gen=gen
        )
        dn_full = _make_synthetic_trellis_weight(
            num_experts=num_experts, rows=hidden, cols=inter, dev=dev, gen=gen
        )
        gu_cached, dn_cached, cache = _pack_trellis_moe_2slab_cache(
            gu_full, dn_full, num_res=4, num_scr=4
        )
        for step_idx in range(12):
            x = torch.randn((1, hidden), device=dev, dtype=torch.bfloat16, generator=gen)
            topk_ids = (
                torch.randperm(num_experts, generator=cpu_gen)[:4]
                .view(1, 4)
                .to(device=dev, dtype=torch.int32)
            )
            topk_w = torch.softmax(
                torch.randn((1, 4), device=dev, dtype=torch.float32, generator=gen), dim=-1
            )
            cache_fetch_(topk_ids, cache, promote=True, max_promote=2, decay=0.95, hysteresis=1.0)
            out_c = moe_ffn(
                x, gu_cached, dn_cached, topk_ids, topk_w, expert_to_slot=cache.item_to_slot
            )
            out_f = moe_ffn(x, gu_full, dn_full, topk_ids, topk_w)
            torch.testing.assert_close(out_c, out_f, rtol=1e-2, atol=1e-2)
            if step_idx == 5:
                cache_rebalance_(cache, max_swaps=2)


@pytest.mark.gpu
@_GPU
def test_gpu_empty_validates_both_initial_lists_before_mutating_shared_directory() -> None:
    """Failing initial_host_items validation must not mutate caller-owned item_to_slot."""
    dev = torch.device("cuda:0")
    h = torch.zeros((4, 16), dtype=torch.uint8, pin_memory=True)
    d = torch.zeros((4, 16), dtype=torch.uint8, device=dev)
    shared = torch.tensor([99, -1, -1, -1, -1, -1], dtype=torch.int32, device=dev)
    before = shared.clone()

    # Oversized initial_host_items
    with pytest.raises(ValueError, match="initial_host_items"):
        SlotCache.empty(
            slabs=(TieredSlab(host=h, device=d),),
            num_items=6,
            num_resident=2,
            num_scratch=2,
            mode="exclusive",
            item_to_slot=shared,
            initial_resident_items=[1, 2],
            initial_host_items=[3, 4, 5, 0, -1],
        )
    assert torch.equal(shared, before)

    # Overlapping initial_resident_items and initial_host_items in exclusive mode
    with pytest.raises(ValueError, match="exclusive mode forbids"):
        SlotCache.empty(
            slabs=(TieredSlab(host=h, device=d),),
            num_items=6,
            num_resident=2,
            num_scratch=2,
            mode="exclusive",
            item_to_slot=shared,
            initial_resident_items=[1, 2],
            initial_host_items=[2, 3],
        )
    assert torch.equal(shared, before)


@pytest.mark.gpu
@_GPU
def test_gpu_strided_padded_slab_overlap_detection() -> None:
    """Row-padded 2-D slabs must check full strided byte extents against directory tensors."""
    dev = torch.device("cuda:0")
    raw = torch.zeros((128,), dtype=torch.uint8, device=dev)
    # Rows occupy bytes [0, 16) and [64, 80); numel() alone would only check [0, 32).
    dev_slab = raw.as_strided((2, 16), (64, 1))
    host_slab = torch.zeros((4, 16), dtype=torch.uint8, pin_memory=True)
    specs = slot_cache_storage_specs(num_items=4, num_resident=2, num_scratch=0, mode="inclusive")
    tensors = {
        name: torch.zeros(shape, dtype=dtype, device=dev)
        for name, (shape, dtype) in specs.tensors.items()
    }
    tensors["item_to_slot"] = raw[64:80].view(torch.int32)
    with pytest.raises(ValueError, match="must not alias"):
        SlotCache.from_tensors(
            slabs=(TieredSlab(host=host_slab, device=dev_slab),),
            tensors=tensors,
            num_items=4,
            num_resident=2,
            num_scratch=0,
            mode="inclusive",
        )


@pytest.mark.gpu
@_GPU
def test_gpu_reset_clears_item_zero_with_empty_slots_and_preserves_other_tier() -> None:
    """GPU reset_() must have no duplicate-index write race on item 0 across empty slots."""
    dev = torch.device("cuda:0")
    # 1. Inclusive resident slot 0 = item 0, slots 1..15 empty (-1).
    h_inc = torch.zeros((8, 16), dtype=torch.uint8, pin_memory=True)
    d_inc = torch.zeros((16, 16), dtype=torch.uint8, device=dev)
    inc = SlotCache.empty(
        slabs=(TieredSlab(host=h_inc, device=d_inc),),
        num_items=8,
        num_resident=16,
        num_scratch=0,
        mode="inclusive",
        initial_resident_items=[0],
        initial_host_items=list(range(8)),
    )
    inc.reset_()
    assert int(inc.item_to_slot[0].item()) == -1

    # 2. Exclusive scratch slot 0 = item 0, scratch slots 1..15 empty (-1).
    h_exc = torch.zeros((8, 16), dtype=torch.uint8, pin_memory=True)
    d_exc = torch.zeros((18, 16), dtype=torch.uint8, device=dev)
    exc = SlotCache.empty(
        slabs=(TieredSlab(host=h_exc, device=d_exc),),
        num_items=8,
        num_resident=2,
        num_scratch=16,
        mode="exclusive",
        initial_resident_items=[1, 2],
        initial_host_items=[0, 3, 4, 5, 6, 7],
    )
    out = cache_fetch_(torch.tensor([0], dtype=torch.int64, device=dev), exc, promote=False)
    assert int(out[0].item()) == 2
    assert int(exc.item_to_slot[0].item()) == 2
    exc.reset_()
    assert int(exc.item_to_slot[0].item()) == -1
    assert int(exc.item_to_slot[1].item()) == 0

    # 3. Item 0 owned by another tier stays untouched when all local slots are empty.
    shared = torch.full((8,), -1, dtype=torch.int32, device=dev)
    shared[0] = 99
    tier = SlotCache.empty(
        slabs=(TieredSlab(host=h_inc, device=d_inc),),
        num_items=8,
        num_resident=16,
        num_scratch=0,
        mode="inclusive",
        item_to_slot=shared,
        initial_resident_items=[],
        initial_host_items=list(range(8)),
    )
    tier.reset_()
    assert int(shared[0].item()) == 99


@pytest.mark.gpu
@_GPU
def test_gpu_int64_out_of_range_ids_do_not_wrap_into_int32() -> None:
    """Out-of-range int64 requested_ids must return -1 without wrapping mod 2**32."""
    dev = torch.device("cuda:0")
    gpu_cache, ref_cache, _ = _make_paired_caches(
        num_items=8,
        num_resident=2,
        num_scratch=2,
        slot_bytes=64,
        mode="exclusive",
        prepopulate=False,
        device=dev,
        seed=77,
    )
    req = torch.tensor(
        [1 << 32, -(1 << 32), (1 << 32) + 1, -(1 << 62), (1 << 62), 3],
        dtype=torch.int64,
        device=dev,
    )
    out_gpu = cache_fetch_(req, gpu_cache, promote=True)
    out_ref = cache_fetch_reference_(req, ref_cache, promote=True)
    assert torch.equal(out_gpu, out_ref)
    assert out_gpu[:5].cpu().tolist() == [-1, -1, -1, -1, -1]
    assert int(gpu_cache.item_to_slot[0].item()) == -1
    assert int(gpu_cache.item_to_slot[1].item()) == -1
    assert int(gpu_cache.item_to_slot[3].item()) >= 0
    _assert_caches_equal(gpu_cache, ref_cache)


@pytest.mark.gpu
@_GPU
def test_gpu_empty_rejects_unsupported_gpu_before_mutating_shared_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SlotCache.empty must reject unsupported GPUs before mutating caller-owned mappings."""
    dev = torch.device("cuda:0")
    h = torch.zeros((4, 16), dtype=torch.uint8, pin_memory=True)
    d = torch.zeros((4, 16), dtype=torch.uint8, device=dev)
    shared = torch.tensor([99, -1, -1, -1], dtype=torch.int32, device=dev)
    before = shared.clone()
    mock_cuda_target(monkeypatch, capability=(7, 5))

    with pytest.raises(ValueError, match="unsupported accelerator"):
        SlotCache.empty(
            slabs=(TieredSlab(host=h, device=d),),
            num_items=4,
            num_resident=2,
            num_scratch=2,
            mode="exclusive",
            item_to_slot=shared,
            initial_resident_items=[1],
            initial_host_items=[0, 2, 3],
        )
    assert torch.equal(shared, before)


@pytest.mark.gpu
@_GPU
def test_gpu_indexed_arena_overlap_rejected_and_shared_indexed_arenas_allowed() -> None:
    """1-D indexed arenas must not alias directory storage, but two indexed slabs may share."""
    dev = torch.device("cuda:0")
    raw = torch.zeros((256,), dtype=torch.uint8, device=dev)
    h_arena = torch.zeros((256,), dtype=torch.uint8, pin_memory=True)
    h_off = torch.tensor([0, 32, 64, 96], dtype=torch.int64, device=dev)
    d_off = torch.tensor([0, 32], dtype=torch.int64, device=dev)
    slab = TieredSlab(
        host=h_arena, device=raw, host_offsets=h_off, device_offsets=d_off, slot_bytes=16
    )

    specs = slot_cache_storage_specs(num_items=4, num_resident=2, num_scratch=0, mode="inclusive")
    tensors = {
        name: torch.zeros(shape, dtype=dtype, device=dev)
        for name, (shape, dtype) in specs.tensors.items()
    }
    tensors["item_to_slot"] = raw[128:144].view(torch.int32)
    with pytest.raises(ValueError, match="must not alias"):
        SlotCache.from_tensors(
            slabs=(slab,),
            tensors=tensors,
            num_items=4,
            num_resident=2,
            num_scratch=0,
            mode="inclusive",
        )
    # Direct custom-op call must reject indexed-arena aliasing too.
    with pytest.raises(ValueError, match="must not alias"):
        torch.ops.piper_kernels.cache_ewma_fetch_(
            torch.tensor([0], dtype=torch.int32, device=dev),
            [h_arena],
            [raw],
            [h_off],
            [d_off],
            [16],
            tensors["item_to_slot"],
            tensors["item_to_host"],
            tensors["slot_to_item"],
            tensors["scratch_items"],
            tensors["ewma"],
            tensors["hit_count"],
            tensors["step"],
            tensors["ewma_state"],
            0,
            True,
            1,
            0.95,
            1.0,
            False,
        )

    # Two indexed 1-D slabs sharing the same backing arena with disjoint offsets remain valid.
    h_off2 = torch.tensor([128, 160, 192, 224], dtype=torch.int64, device=dev)
    d_off2 = torch.tensor([64, 96], dtype=torch.int64, device=dev)
    slab2 = TieredSlab(
        host=h_arena, device=raw, host_offsets=h_off2, device_offsets=d_off2, slot_bytes=16
    )
    cache = SlotCache.empty(
        slabs=(slab, slab2),
        num_items=4,
        num_resident=2,
        num_scratch=0,
        mode="exclusive",
        initial_resident_items=[0, 1],
        initial_host_items=[2, 3],
    )
    out = cache_fetch_(torch.tensor([2], dtype=torch.int32, device=dev), cache, promote=True)
    assert int(out[0].item()) >= 0


def test_slot_base_bounded_to_signed_int32_on_meta() -> None:
    """slot_base + num_resident + num_scratch - 1 must fit in signed int32."""
    int32_max = (1 << 31) - 1
    h = torch.empty((4, 16), dtype=torch.uint8, device="meta")
    d = torch.empty((2, 16), dtype=torch.uint8, device="meta")
    slab = TieredSlab(host=h, device=d)
    specs = slot_cache_storage_specs(num_items=4, num_resident=2, num_scratch=0, mode="exclusive")
    tensors = {
        name: torch.empty(shape, dtype=dtype, device="meta")
        for name, (shape, dtype) in specs.tensors.items()
    }
    # Max valid slot_base = INT32_MAX - 1 (slots INT32_MAX-1 and INT32_MAX).
    ok = SlotCache.from_tensors(
        slabs=(slab,),
        tensors=tensors,
        num_items=4,
        num_resident=2,
        num_scratch=0,
        mode="exclusive",
        slot_base=int32_max - 1,
    )
    assert ok.slot_base == int32_max - 1

    # Overflowing int32 by 1 must fail in both from_tensors and custom_op.
    with pytest.raises(ValueError, match="signed int32"):
        SlotCache.from_tensors(
            slabs=(slab,),
            tensors=tensors,
            num_items=4,
            num_resident=2,
            num_scratch=0,
            mode="exclusive",
            slot_base=int32_max,
        )
    with pytest.raises(ValueError, match="signed int32"):
        torch.ops.piper_kernels.cache_ewma_fetch_(
            torch.empty((1,), dtype=torch.int32, device="meta"),
            [h],
            [d],
            [None],
            [None],
            [16],
            tensors["item_to_slot"],
            tensors["item_to_host"],
            tensors["slot_to_item"],
            tensors["scratch_items"],
            tensors["ewma"],
            tensors["hit_count"],
            tensors["step"],
            tensors["ewma_state"],
            int32_max,
            True,
            1,
            0.95,
            1.0,
            True,
        )


@pytest.mark.gpu
@_GPU
def test_gpu_initial_int64_tensor_ids_validate_before_narrowing() -> None:
    """int64 initial ID tensors must not wrap mod 2**32 before bounds checking."""
    dev = torch.device("cuda:0")
    h = torch.zeros((4, 16), dtype=torch.uint8, pin_memory=True)
    d = torch.zeros((4, 16), dtype=torch.uint8, device=dev)
    shared = torch.full((4,), -1, dtype=torch.int32, device=dev)
    before = shared.clone()

    with pytest.raises(ValueError, match="out of"):
        SlotCache.empty(
            slabs=(TieredSlab(host=h, device=d),),
            num_items=4,
            num_resident=2,
            num_scratch=2,
            mode="exclusive",
            item_to_slot=shared,
            initial_resident_items=torch.tensor([1 << 32], dtype=torch.int64),
        )
    assert torch.equal(shared, before)

    with pytest.raises(ValueError, match="out of"):
        SlotCache.empty(
            slabs=(TieredSlab(host=h, device=d),),
            num_items=4,
            num_resident=2,
            num_scratch=2,
            mode="exclusive",
            item_to_slot=shared,
            initial_resident_items=[0],
            initial_host_items=torch.tensor([1 << 32], dtype=torch.int64),
        )
    assert torch.equal(shared, before)

    # Negative int64 sentinel (-(1<<32)) must normalize to empty (-1), never wrap to item 0.
    cache = SlotCache.empty(
        slabs=(TieredSlab(host=h, device=d),),
        num_items=4,
        num_resident=2,
        num_scratch=2,
        mode="exclusive",
        initial_resident_items=torch.tensor([-(1 << 32), 1], dtype=torch.int64),
        initial_host_items=[0, 2, 3],
    )
    assert int(cache.item_to_slot[0].item()) == -1
    assert int(cache.item_to_slot[1].item()) == 1


@pytest.mark.gpu
@_GPU
def test_gpu_slot_base_at_int32_max_endpoint_fetch_and_rebalance() -> None:
    """Resident slots ending at exact INT32_MAX must pin, score, fetch, and rebalance cleanly."""
    dev = torch.device("cuda:0")
    int32_max = (1 << 31) - 1
    slot_base = int32_max - 1  # resident slots are [INT32_MAX - 1, INT32_MAX]
    truth = _make_item_payload(4, 32, seed=202)

    def _build() -> SlotCache:
        h = truth[2:].clone().pin_memory()
        d = truth[:2].clone().to(dev)
        return SlotCache.empty(
            slabs=(TieredSlab(host=h, device=d),),
            num_items=4,
            num_resident=2,
            num_scratch=0,
            mode="exclusive",
            slot_base=slot_base,
            initial_resident_items=[0, 1],
            initial_host_items=[2, 3],
        )

    gpu_cache = _build()
    ref_cache = _build()

    # Step 1: request both resident items (0, 1) and offloaded item 2 in one fetch.
    # Both resident slots must be recognized & pinned so neither is evicted by item 2.
    req1 = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
    out_g1 = cache_fetch_(req1, gpu_cache, promote=True, max_promote=2, decay=0.9, hysteresis=1.0)
    out_r1 = cache_fetch_reference_(
        req1, ref_cache, promote=True, max_promote=2, decay=0.9, hysteresis=1.0
    )
    assert torch.equal(out_g1, out_r1)
    assert out_g1.cpu().tolist() == [slot_base, int32_max, -1]
    _assert_caches_equal(gpu_cache, ref_cache)

    # Step 2: boost item 2 and rebalance; item 1 (at INT32_MAX) must stay recognized as resident
    # and item 2 should swap with the colder resident item.
    req2 = torch.tensor([2, 2, 1], dtype=torch.int64, device=dev)
    out_g2 = cache_fetch_(req2, gpu_cache, promote=False, decay=0.9, hysteresis=1.0)
    out_r2 = cache_fetch_reference_(req2, ref_cache, promote=False, decay=0.9, hysteresis=1.0)
    assert torch.equal(out_g2, out_r2)
    cache_rebalance_(gpu_cache, max_swaps=1, hysteresis=1.0)
    cache_rebalance_reference_(ref_cache, max_swaps=1, hysteresis=1.0)
    _assert_caches_equal(gpu_cache, ref_cache)
    assert int(gpu_cache.item_to_slot[1].item()) == int32_max
    assert int(gpu_cache.item_to_slot[2].item()) == slot_base
    assert torch.equal(gpu_cache.slabs[0].device[0].cpu(), truth[2])
    assert torch.equal(gpu_cache.slabs[0].device[1].cpu(), truth[1])


@pytest.mark.gpu
@_GPU
def test_gpu_ewma_persistent_inclusive_scratch_hits_eviction_and_promotion() -> None:
    """Verify zero-PCIe scratch hits, EWMA eviction/pinning, promotion, rebalance, and R=0."""
    dev = torch.device("cuda:0")
    gpu_c, ref_c, truth = _make_paired_caches(
        num_items=6,
        num_resident=2,
        num_scratch=2,
        slot_bytes=128,
        mode="exclusive",
        prepopulate=True,
        device=dev,
        seed=515,
    )
    with torch.inference_mode():
        # 1. Warm item 2 into scratch slot 0, then hit it again with ZERO PCIe copies.
        req2 = torch.tensor([2], dtype=torch.int32, device=dev)
        assert torch.equal(
            cache_fetch_(req2, gpu_c, promote=False),
            cache_fetch_reference_(req2, ref_c, promote=False),
        )
        assert int(gpu_c.item_to_slot[2].item()) == 2
        # Temporarily poison host bytes of item 2; a true zero-PCIe scratch hit must not copy it!
        h2 = int(gpu_c.item_to_host[2].item())
        saved_h2 = gpu_c.slabs[0].host[h2].clone()
        gpu_c.slabs[0].host[h2].fill_(0xEE)
        try:
            assert torch.equal(
                cache_fetch_(req2, gpu_c, promote=False),
                cache_fetch_reference_(req2, ref_c, promote=False),
            )
            assert torch.equal(gpu_c.slabs[0].device[2].cpu(), truth[2])
        finally:
            gpu_c.slabs[0].host[h2].copy_(saved_h2)
        _assert_caches_equal(gpu_c, ref_c)
        _assert_exclusive_1copy_invariant(gpu_c, truth)

        # 2. Fill scratch slot 1 with colder item 3, then miss item 4 -> evicts colder 3, keeps 2.
        for item_id in (3, 4):
            req = torch.tensor([item_id], dtype=torch.int32, device=dev)
            assert torch.equal(
                cache_fetch_(req, gpu_c, promote=False),
                cache_fetch_reference_(req, ref_c, promote=False),
            )
        assert int(gpu_c.item_to_slot[2].item()) == 2
        assert int(gpu_c.item_to_slot[3].item()) == -1
        assert int(gpu_c.item_to_slot[4].item()) == 3
        _assert_caches_equal(gpu_c, ref_c)
        _assert_exclusive_1copy_invariant(gpu_c, truth)

        # 3. Pin colder scratch hit 4 while missing 5 -> must evict unpinned 2 instead of pinned 4!
        req_45 = torch.tensor([4, 5], dtype=torch.int32, device=dev)
        assert torch.equal(
            cache_fetch_(req_45, gpu_c, promote=False),
            cache_fetch_reference_(req_45, ref_c, promote=False),
        )
        assert int(gpu_c.item_to_slot[4].item()) == 3
        assert int(gpu_c.item_to_slot[5].item()) == 2
        assert int(gpu_c.item_to_slot[2].item()) == -1
        _assert_caches_equal(gpu_c, ref_c)
        _assert_exclusive_1copy_invariant(gpu_c, truth)

        # 4. Promote hot scratch item 4 to resident in fetch AND reuse its freed scratch slot for 2.
        req_42 = torch.tensor([4, 4, 2], dtype=torch.int32, device=dev)
        assert torch.equal(
            cache_fetch_(req_42, gpu_c, promote=True, max_promote=1, hysteresis=1.0),
            cache_fetch_reference_(req_42, ref_c, promote=True, max_promote=1, hysteresis=1.0),
        )
        assert int(gpu_c.item_to_slot[4].item()) < 2  # promoted to resident
        assert int(gpu_c.item_to_slot[2].item()) == 3  # reused freed scratch slot 1!
        assert int(gpu_c.item_to_slot[5].item()) == 2  # scratch slot 0 preserved
        _assert_caches_equal(gpu_c, ref_c)
        _assert_exclusive_1copy_invariant(gpu_c, truth)

        # 5. Rebalance promotes hot scratch item 5 to resident while keeping item 2 in scratch.
        req5_boost = torch.tensor([5, 5, 5], dtype=torch.int32, device=dev)
        cache_fetch_(req5_boost, gpu_c, promote=False)
        cache_fetch_reference_(req5_boost, ref_c, promote=False)
        cache_rebalance_(gpu_c, max_swaps=1, hysteresis=1.0)
        cache_rebalance_reference_(ref_c, max_swaps=1, hysteresis=1.0)
        assert int(gpu_c.item_to_slot[5].item()) < 2  # promoted from scratch slot 0 to resident
        assert int(gpu_c.directory_tensors()[3][0].item()) == -1  # old scratch slot cleared
        assert int(gpu_c.item_to_slot[2].item()) == 3  # untouched scratch slot 1 stays warm!
        _assert_caches_equal(gpu_c, ref_c)
        _assert_exclusive_1copy_invariant(gpu_c, truth)


@pytest.mark.gpu
@_GPU
def test_gpu_ewma_pure_scratch_and_poisoned_allocator() -> None:
    """Verify R=0 pure-scratch EWMA and N=1 fetch under poisoned recycled VRAM."""
    dev = torch.device("cuda:0")
    # Poison the caching allocator with non-zero bytes so any unbarriered scalar store/load
    # lane divergence on N=1 (num_requested=1) triggers immediately.
    poison = torch.full((1024 * 1024,), 0x77, dtype=torch.uint8, device=dev)
    del poison
    torch.cuda.synchronize()

    g0, r0, truth0 = _make_paired_caches(
        num_items=6,
        num_resident=0,
        num_scratch=2,
        slot_bytes=64,
        mode="exclusive",
        prepopulate=False,
        device=dev,
        seed=516,
    )
    with torch.inference_mode():
        for seq in ([0], [0, 1], [0], [2], [0, 3], [3, 3]):
            req = torch.tensor(seq, dtype=torch.int64, device=dev)
            assert torch.equal(cache_fetch_(req, g0), cache_fetch_reference_(req, r0))
            _assert_caches_equal(g0, r0)
            _assert_exclusive_1copy_invariant(g0, truth0)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("mode", ["exclusive", "inclusive"])
@pytest.mark.parametrize("prepopulate", [False, True])
def test_gpu_ewma_sampled_large_tier_warmup_and_parity(mode: CacheMode, prepopulate: bool) -> None:
    """Verify O(K) power-of-32 sampled EWMA (R > 32), empty_cursor warmup, and all BLOCK_Q tiers."""
    dev = torch.device("cuda:0")
    num_items, num_res, num_scr = 512, 128, 16
    gpu_c, ref_c, truth = _make_paired_caches(
        num_items=num_items,
        num_resident=num_res,
        num_scratch=num_scr,
        slot_bytes=256,
        mode=mode,
        prepopulate=prepopulate,
        device=dev,
        seed=615,
    )
    gen = torch.Generator(device="cpu").manual_seed(6150)

    # Prepopulated cache starts with empty_cursor == num_resident; unpopulated starts at 0.
    init_cursor = int(gpu_c.directory_tensors()[7][1].item())
    assert init_cursor == (num_res if prepopulate else 0)

    with torch.inference_mode():
        # Exercise BLOCK_Q=16 (K=9), BLOCK_Q=64 (K=49 w/ duplicates), and BLOCK_Q=512 (K=100).
        for step_idx, k_req in enumerate(
            [9, 49, 100, 49, 49, 49, 49, 9, 49, 100, 49, 49, 9, 49, 100]
        ):
            hot = torch.randint(0, 96, (k_req // 2,), dtype=torch.int32, generator=gen)
            cold = torch.randint(
                96, num_items, (k_req - k_req // 2,), dtype=torch.int32, generator=gen
            )
            req = torch.cat([hot, cold]).to(dev)
            promote = (step_idx % 5) != 4
            max_p = None if (step_idx % 2 == 0) else 8
            out_g = cache_fetch_(
                req, gpu_c, promote=promote, max_promote=max_p, decay=0.99, hysteresis=1.05
            )
            out_r = cache_fetch_reference_(
                req, ref_c, promote=promote, max_promote=max_p, decay=0.99, hysteresis=1.05
            )
            assert torch.equal(out_g, out_r)
            _assert_caches_equal(gpu_c, ref_c)
            if mode == "exclusive" and prepopulate:
                _assert_exclusive_1copy_invariant(gpu_c, truth)

        # Once resident slots fill, empty_cursor must reach num_resident (steady state).
        assert int(gpu_c.directory_tensors()[7][1].item()) == num_res


@pytest.mark.gpu
@_GPU
def test_gpu_ewma_global_scale_renorm_varying_decay_and_reset() -> None:
    """Verify inv_scale renormalization (>2^24), varying decay, textbook equivalence, and resets."""
    dev = torch.device("cuda:0")
    num_items, num_res, num_scr = 64, 16, 4
    gpu_c, ref_c, truth = _make_paired_caches(
        num_items=num_items,
        num_resident=num_res,
        num_scratch=num_scr,
        slot_bytes=128,
        mode="exclusive",
        prepopulate=True,
        device=dev,
        seed=616,
    )
    textbook_ew = torch.zeros((num_items,), dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(6160)

    with torch.inference_mode():
        # 1. Cross 2^24 renorm threshold multiple times with decay=0.5 + varying decay (1.0, 0.99).
        decays = [0.5] * 28 + [1.0] * 5 + [0.99] + [0.5] * 28 + [1e-38, 0.95]
        for step_idx, decay in enumerate(decays):
            req_cpu = torch.randint(0, num_items, (12,), dtype=torch.int32, generator=gen)
            req = req_cpu.to(dev)
            out_g = cache_fetch_(
                req, gpu_c, promote=True, max_promote=2, decay=decay, hysteresis=1.05
            )
            out_r = cache_fetch_reference_(
                req, ref_c, promote=True, max_promote=2, decay=decay, hysteresis=1.05
            )
            assert torch.equal(out_g, out_r)
            _assert_caches_equal(gpu_c, ref_c)
            _assert_exclusive_1copy_invariant(gpu_c, truth)

            # Track textbook unscaled EWMA recurrence and verify scaled_ewma / inv_scale matches!
            d_f32 = float(torch.tensor(decay, dtype=torch.float32).item())
            textbook_ew.mul_(d_f32)
            for e in req_cpu.tolist():
                textbook_ew[e] += 1.0
            if step_idx in (10, 27, 33, 60, len(decays) - 1):
                ew_gpu = gpu_c.directory_tensors()[4].cpu().to(torch.float64)
                inv_sc = float(gpu_c.directory_tensors()[7][:1].view(torch.float64).cpu().item())
                torch.testing.assert_close(ew_gpu / inv_sc, textbook_ew, rtol=1e-4, atol=1e-4)

        # 2. reset_scores_() resets inv_scale & pin_stamp while preserving residency & empty_cursor.
        gpu_c.reset_scores_()
        ref_c.reset_scores_()
        assert int(gpu_c.directory_tensors()[7][0].item()) == 0
        assert int(gpu_c.directory_tensors()[7][1].item()) == num_res
        assert torch.all(gpu_c.directory_tensors()[7][2:] == 0)
        req_after = torch.tensor([0, 1, 20, 21], dtype=torch.int32, device=dev)
        assert torch.equal(
            cache_fetch_(req_after, gpu_c, promote=True),
            cache_fetch_reference_(req_after, ref_c, promote=True),
        )
        _assert_caches_equal(gpu_c, ref_c)

    # 3. Inclusive reset_() also resets empty_cursor to 0 so resident slots refill from slot 0.
    inc_g, inc_r, _ = _make_paired_caches(
        num_items=32,
        num_resident=8,
        num_scratch=2,
        slot_bytes=64,
        mode="inclusive",
        prepopulate=True,
        device=dev,
        seed=617,
    )
    assert int(inc_g.directory_tensors()[7][1].item()) == 8
    inc_g.reset_()
    inc_r.reset_()
    assert int(inc_g.directory_tensors()[7][1].item()) == 0
    req_refill = torch.tensor([10, 11, 12], dtype=torch.int32, device=dev)
    assert torch.equal(
        cache_fetch_(req_refill, inc_g, promote=True),
        cache_fetch_reference_(req_refill, inc_r, promote=True),
    )
    assert int(inc_g.directory_tensors()[7][1].item()) == 3
    _assert_caches_equal(inc_g, inc_r)


@pytest.mark.gpu
@_GPU
def test_gpu_ewma_multitile_and_all_sampled_pinned_fallback() -> None:
    """Verify multi-tile (K > 512, >512 misses, 0-miss) and all-sampled-pinned fallback."""
    dev = torch.device("cuda:0")

    # Part A: Multi-tile K=700 (cross-tile duplicates, sentinels, 0-miss, and >512 unique misses).
    gpu_m, ref_m, truth_m = _make_paired_caches(
        num_items=1024,
        num_resident=128,
        num_scratch=16,
        slot_bytes=128,
        mode="exclusive",
        prepopulate=True,
        device=dev,
        seed=618,
    )
    with torch.inference_mode():
        # A1: Multi-tile 0-miss (700 hits across tiles 0 and 1 with duplicates + sentinels).
        hits_700 = torch.cat(
            [
                torch.arange(128, dtype=torch.int64).repeat(5),
                torch.arange(58, dtype=torch.int64),
                torch.tensor([-1, 1024], dtype=torch.int64),
            ]
        ).to(dev)
        assert hits_700.numel() == 700
        assert torch.equal(
            cache_fetch_(hits_700, gpu_m, promote=True, max_promote=16),
            cache_fetch_reference_(hits_700, ref_m, promote=True, max_promote=16),
        )
        _assert_caches_equal(gpu_m, ref_m)

        # A2: Multi-tile with >512 unique misses (exercises chunked argmax over miss_buf).
        misses_700 = torch.cat(
            [
                torch.arange(128, 728, dtype=torch.int64),  # 600 unique misses (> 512!)
                torch.arange(128, 226, dtype=torch.int64),  # cross-tile duplicates
                torch.tensor([-(1 << 40), 1 << 40], dtype=torch.int64),
            ]
        ).to(dev)
        assert misses_700.numel() == 700
        assert torch.equal(
            cache_fetch_(misses_700, gpu_m, promote=True, max_promote=8, hysteresis=0.0),
            cache_fetch_reference_(misses_700, ref_m, promote=True, max_promote=8, hysteresis=0.0),
        )
        _assert_caches_equal(gpu_m, ref_m)
        _assert_exclusive_1copy_invariant(gpu_m, truth_m)

    # Part B: All-32-sampled-pinned fallback (R=64, 63 resident slots pinned, 1 unpinned left).
    gpu_p, ref_p, truth_p = _make_paired_caches(
        num_items=100,
        num_resident=64,
        num_scratch=4,
        slot_bytes=64,
        mode="exclusive",
        prepopulate=True,
        device=dev,
        seed=619,
    )
    with torch.inference_mode():
        # Pin slots 0..62 (leaving ONLY slot 63 unpinned) + request 2 misses (64, 65).
        # Repeat across several steps to ensure fallback triggers whenever 32 samples all hit 0..62.
        for step_idx in range(6):
            miss_a = 64 + 2 * step_idx
            miss_b = 65 + 2 * step_idx
            pinned_items = gpu_p.directory_tensors()[2][:63].clone()
            req_p = torch.cat(
                [pinned_items, torch.tensor([miss_a, miss_b], dtype=torch.int32, device=dev)]
            )
            out_g = cache_fetch_(req_p, gpu_p, promote=True, max_promote=2, hysteresis=0.0)
            out_r = cache_fetch_reference_(
                req_p, ref_p, promote=True, max_promote=2, hysteresis=0.0
            )
            assert torch.equal(out_g, out_r)
            # Item miss_a must take the sole unpinned resident slot 63; miss_b spills to scratch.
            assert int(gpu_p.item_to_slot[miss_a].item()) == 63
            assert int(gpu_p.item_to_slot[miss_b].item()) >= 64
            _assert_caches_equal(gpu_p, ref_p)
            _assert_exclusive_1copy_invariant(gpu_p, truth_p)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("num_slabs", [1, 2, 3, 4])
def test_gpu_fused_multi_slab_uva_transfer_dispatch_and_parity(num_slabs: int) -> None:
    """Verify 2/3-slab fused single-launch UVA transfer, 4-slab chunking, and byte parity."""
    dev = torch.device("cuda:0")
    num_items, num_res, num_scr = 24, 8, 4
    slab_widths = (128, 256, 512, 192)[:num_slabs]
    truths = [_make_item_payload(num_items, sb, seed=700 + i) for i, sb in enumerate(slab_widths)]

    def _build() -> SlotCache:
        slabs: list[TieredSlab] = []
        for idx, (sb, tr) in enumerate(zip(slab_widths, truths, strict=True)):
            if idx % 2 == 1:
                h_buf = tr[num_res:].reshape(-1).clone().pin_memory()
                d_buf = torch.zeros(((num_res + num_scr) * sb,), dtype=torch.uint8, device=dev)
                d_buf[: num_res * sb].copy_(tr[:num_res].reshape(-1))
                slabs.append(
                    TieredSlab(
                        host=h_buf,
                        device=d_buf,
                        host_offsets=torch.arange(
                            num_items - num_res, dtype=torch.int64, device=dev
                        )
                        * sb,
                        device_offsets=torch.arange(
                            num_res + num_scr, dtype=torch.int64, device=dev
                        )
                        * sb,
                        slot_bytes=sb,
                    )
                )
            else:
                h_buf = tr[num_res:].clone().pin_memory()
                d_buf = torch.zeros((num_res + num_scr, sb), dtype=torch.uint8, device=dev)
                d_buf[:num_res].copy_(tr[:num_res])
                slabs.append(TieredSlab(host=h_buf, device=d_buf))
        return SlotCache.empty(
            slabs=tuple(slabs),
            num_items=num_items,
            num_resident=num_res,
            num_scratch=num_scr,
            mode="exclusive",
            policy="ewma",
            initial_resident_items=list(range(num_res)),
            initial_host_items=list(range(num_res, num_items)),
        )

    gpu_c, ref_c = _build(), _build()
    launched: list[str] = []
    runtime_knobs = triton_knobs.runtime
    prev_hook = runtime_knobs.launch_enter_hook

    def _hook(meta: object) -> None:
        get_fn = getattr(meta, "get", None)
        if callable(get_fn):
            data = get_fn()
            if isinstance(data, dict) and "name" in data:
                launched.append(str(data["name"]))

    with torch.inference_mode():
        req_miss = torch.tensor([0, 8, 9, 10, 11], dtype=torch.int32, device=dev)
        runtime_knobs.launch_enter_hook = _hook
        try:
            out_g = cache_fetch_(req_miss, gpu_c, promote=True, max_promote=2, hysteresis=0.0)
            torch.cuda.synchronize()
        finally:
            runtime_knobs.launch_enter_hook = prev_hook
        out_r = cache_fetch_reference_(req_miss, ref_c, promote=True, max_promote=2, hysteresis=0.0)
        assert torch.equal(out_g, out_r)
        _assert_caches_equal(gpu_c, ref_c)

    xfer_launches = [n for n in launched if "slot_cache_uva_transfer_u32_kernel" in n]
    expected_launches = 1 if num_slabs <= 3 else 2
    assert len(xfer_launches) == expected_launches, launched
