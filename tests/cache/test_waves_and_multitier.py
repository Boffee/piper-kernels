"""Tests for multi-tier SlotCache, shared scratch, and prefill wave streaming."""

from __future__ import annotations

import pytest
import torch
from _accelerators import rdna4_available, sm80_plus_available
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.cache import (
    SlotCache,
    TieredSlab,
    WavePlan,
    cache_fetch_,
    cache_plan_waves_,
    cache_rebalance_,
    cache_stage_wave_,
)
from piper_kernels.cache._slot_cache.reference import (
    cache_fetch_reference_,
    cache_plan_waves_reference_,
    cache_rebalance_reference_,
    cache_stage_wave_reference_,
)
from piper_kernels.ops import moe_ffn, prepare_input
from piper_kernels.weights import ConvRotTrellisTensor

_HAS_GPU = sm80_plus_available() or rdna4_available()
_GPU = pytest.mark.skipif(
    not _HAS_GPU, reason="requires NVIDIA SM80+ or AMD RDNA4 (gfx1200/gfx1201) GPU"
)


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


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


def _make_multitier_pair(
    *,
    tier_res: tuple[int, ...],
    tier_host: tuple[int, ...],
    tier_bs_bytes: tuple[int, ...],
    num_scratch: int,
    meta_bytes: int,
    guard_bytes: int,
    device: torch.device,
    seed: int = 0,
) -> tuple[
    SlotCache,
    SlotCache,
    torch.Tensor,
    list[torch.Tensor],
    list[int],
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    """Build identical GPU and reference multi-tier caches with guard bytes between every slot."""
    num_tiers = len(tier_res)
    num_res, num_host = sum(tier_res), sum(tier_host)
    num_items = num_res + num_host
    max_bs = max(tier_bs_bytes)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    meta_truth = torch.randint(0, 256, (num_items, meta_bytes), dtype=torch.uint8, generator=gen)
    item_tier: list[int] = [0] * num_items
    res_items: list[int] = []
    host_items: list[int] = []
    cursor = 0
    for t in range(num_tiers):
        for _ in range(tier_res[t]):
            item_tier[cursor] = t
            res_items.append(cursor)
            cursor += 1
        for _ in range(tier_host[t]):
            item_tier[cursor] = t
            host_items.append(cursor)
            cursor += 1
    bs_truth: list[torch.Tensor] = []
    for e in range(num_items):
        payload = torch.randint(
            0, 256, (tier_bs_bytes[item_tier[e]],), dtype=torch.uint8, generator=gen
        )
        payload[:4].copy_(torch.tensor([e], dtype=torch.int32).view(torch.uint8))
        bs_truth.append(payload)

    h_offs_list, h_guards, h_total = _guarded_offsets(
        [tier_bs_bytes[t] for t in range(num_tiers) for _ in range(tier_host[t])], guard_bytes
    )
    d_sizes = [tier_bs_bytes[t] for t in range(num_tiers) for _ in range(tier_res[t])] + [
        max_bs
    ] * num_scratch
    d_offs_list, d_guards, d_total = _guarded_offsets(d_sizes, guard_bytes)

    caches: list[SlotCache] = []
    for _ in range(2):
        h_meta = torch.zeros((num_host, meta_bytes), dtype=torch.uint8, pin_memory=True)
        d_meta = torch.zeros((num_res + num_scratch, meta_bytes), dtype=torch.uint8, device=device)
        h_bs = torch.full((h_total,), 0xAB, dtype=torch.uint8, pin_memory=True)
        d_bs = torch.full((d_total,), 0xAB, dtype=torch.uint8, device=device)
        for s, e in enumerate(res_items):
            d_meta[s].copy_(meta_truth[e])
            d_bs[d_offs_list[s] : d_offs_list[s] + len(bs_truth[e])].copy_(bs_truth[e])
        for h, e in enumerate(host_items):
            h_meta[h].copy_(meta_truth[e])
            h_bs[h_offs_list[h] : h_offs_list[h] + len(bs_truth[e])].copy_(bs_truth[e])
        caches.append(
            SlotCache.empty(
                slabs=(
                    TieredSlab(host=h_meta, device=d_meta),
                    TieredSlab(
                        host=h_bs,
                        device=d_bs,
                        host_offsets=torch.tensor(h_offs_list, dtype=torch.int64, device=device),
                        device_offsets=torch.tensor(d_offs_list, dtype=torch.int64, device=device),
                        tier_slot_bytes=tier_bs_bytes,
                    ),
                ),
                num_items=num_items,
                num_resident=num_res,
                num_scratch=num_scratch,
                mode="exclusive",
                policy="ewma",
                initial_resident_items=res_items,
                initial_host_items=host_items,
                tier_resident_counts=tier_res,
                tier_host_counts=tier_host,
            )
        )
    return caches[0], caches[1], meta_truth, bs_truth, item_tier, h_guards, d_guards


def _assert_multitier_caches_equal(gpu_c: SlotCache, ref_c: SlotCache) -> None:
    torch.cuda.synchronize()
    assert torch.equal(gpu_c.item_to_slot, ref_c.item_to_slot)
    assert torch.equal(gpu_c.item_to_host, ref_c.item_to_host)
    for g_t, r_t in zip(gpu_c.directory_tensors(), ref_c.directory_tensors(), strict=True):
        if g_t.is_floating_point():
            torch.testing.assert_close(g_t, r_t, rtol=1e-5, atol=1e-5)
        else:
            assert torch.equal(g_t, r_t)
    for g_s, r_s in zip(gpu_c.slabs, ref_c.slabs, strict=True):
        assert torch.equal(g_s.device, r_s.device)
        assert torch.equal(g_s.host, r_s.host)


def _assert_multitier_invariants(
    cache: SlotCache,
    *,
    meta_truth: torch.Tensor,
    bs_truth: list[torch.Tensor],
    item_tier: list[int],
    h_guards: list[tuple[int, int]],
    d_guards: list[tuple[int, int]],
) -> None:
    """Verify per-tier residency bounds, 1-copy exclusive bytes, and untouched guard regions."""
    torch.cuda.synchronize()
    meta_slab, bs_slab = cache.slabs
    assert bs_slab.host_offsets is not None
    assert bs_slab.device_offsets is not None
    h_offs = bs_slab.host_offsets.cpu().tolist()
    d_offs = bs_slab.device_offsets.cpu().tolist()
    d_meta_cpu = meta_slab.device.cpu()
    d_bs_cpu = bs_slab.device.cpu()
    h_bs_cpu = bs_slab.host

    for lo, hi in h_guards:
        assert torch.all(h_bs_cpu[lo:hi] == 0xAB), f"host guard [{lo}:{hi}] corrupted"
    for lo, hi in d_guards:
        assert torch.all(d_bs_cpu[lo:hi] == 0xAB), f"device guard [{lo}:{hi}] corrupted"

    r_ranges: list[tuple[int, int]] = []
    h_ranges: list[tuple[int, int]] = []
    rc_cur = 0
    hc_cur = 0
    for rc, hc in zip(cache.tier_resident_counts, cache.tier_host_counts, strict=True):
        r_ranges.append((rc_cur, rc_cur + rc))
        h_ranges.append((hc_cur, hc_cur + hc))
        rc_cur += rc
        hc_cur += hc

    i2s = cache.item_to_slot.cpu().tolist()
    i2h = cache.item_to_host.cpu().tolist()
    base = cache.slot_base
    n_res = cache.num_resident
    for e in range(cache.num_items):
        t = item_tier[e]
        s = i2s[e]
        h = i2h[e]
        nbytes = len(bs_truth[e])
        if base <= s < base + n_res:
            local_s = s - base
            r_lo, r_hi = r_ranges[t]
            assert r_lo <= local_s < r_hi, f"item {e} (tier {t}) placed in wrong resident {local_s}"
            assert h < 0, f"exclusive resident item {e} also mapped to host {h}"
            assert torch.equal(d_meta_cpu[local_s], meta_truth[e])
            off = d_offs[local_s]
            assert torch.equal(d_bs_cpu[off : off + nbytes], bs_truth[e])
        else:
            h_lo, h_hi = h_ranges[t]
            assert h_lo <= h < h_hi, f"item {e} (tier {t}) mapped to wrong host slot {h}"
            assert torch.equal(meta_slab.host[h], meta_truth[e])
            h_off = h_offs[h]
            assert torch.equal(h_bs_cpu[h_off : h_off + nbytes], bs_truth[e])
            if base + n_res <= s < base + n_res + cache.num_scratch:
                local_s = s - base
                assert torch.equal(d_meta_cpu[local_s], meta_truth[e])
                d_off = d_offs[local_s]
                assert torch.equal(d_bs_cpu[d_off : d_off + nbytes], bs_truth[e])


def _assert_wave_map_bytes_match(
    cache: SlotCache,
    wave_map: torch.Tensor,
    *,
    meta_truth: torch.Tensor,
    bs_truth: list[torch.Tensor],
    expected_slot_range: tuple[int, int] | None = None,
) -> None:
    """Verify every staged entry in ``wave_map`` points to exact device slab bytes."""
    torch.cuda.synchronize()
    meta_slab, bs_slab = cache.slabs
    assert bs_slab.device_offsets is not None
    d_offs = bs_slab.device_offsets.cpu().tolist()
    d_meta_cpu = meta_slab.device.cpu()
    d_bs_cpu = bs_slab.device.cpu()
    base = cache.slot_base
    lo, hi = (
        expected_slot_range
        if expected_slot_range is not None
        else (base + cache.num_resident, base + cache.num_resident + cache.num_scratch)
    )
    for e, s in enumerate(wave_map.cpu().tolist()):
        if s < 0:
            continue
        assert lo <= s < hi, f"wave_map[{e}]={s} outside expected scratch range [{lo}, {hi})"
        local_s = s - base
        nbytes = len(bs_truth[e])
        assert torch.equal(d_meta_cpu[local_s], meta_truth[e])
        d_off = d_offs[local_s]
        assert torch.equal(d_bs_cpu[d_off : d_off + nbytes], bs_truth[e])


# ---------------------------------------------------------------------------
# Portable meta / FakeTensor / validation tests
# ---------------------------------------------------------------------------


def test_multitier_and_wave_meta_fake_tracing() -> None:
    h_meta = torch.empty((16, 128), dtype=torch.uint8, device="meta")
    d_meta = torch.empty((12, 128), dtype=torch.uint8, device="meta")
    h_bs = torch.empty((8 * 512 + 8 * 1024,), dtype=torch.uint8, device="meta")
    d_bs = torch.empty((4 * 512 + 4 * 1024 + 4 * 1024,), dtype=torch.uint8, device="meta")
    h_off = torch.empty((16,), dtype=torch.int64, device="meta")
    d_off = torch.empty((12,), dtype=torch.int64, device="meta")
    cache = SlotCache.empty(
        slabs=(
            TieredSlab(host=h_meta, device=d_meta),
            TieredSlab(
                host=h_bs,
                device=d_bs,
                host_offsets=h_off,
                device_offsets=d_off,
                tier_slot_bytes=(512, 1024),
            ),
        ),
        num_items=24,
        num_resident=8,
        num_scratch=4,
        tier_resident_counts=(4, 4),
        tier_host_counts=(8, 8),
    )
    assert cache.num_tiers == 2
    assert cache.slabs[1].resolved_slot_bytes == 1024
    req = torch.empty((32, 4), dtype=torch.int32, device="meta")
    assert cache_fetch_(req, cache).shape == (32, 4)
    cache_rebalance_(cache, max_swaps=2)
    plan = cache_plan_waves_(req, cache, update_stats=True)
    assert plan.miss_items.shape == (24,)
    assert plan.miss_items.dtype is torch.int32
    assert plan.num_misses.shape == (1,)
    assert plan.num_misses.dtype is torch.int32
    wave_map = cache_stage_wave_(plan, cache, 0)
    assert wave_map.shape == (24,)
    assert wave_map.dtype is torch.int32
    req_small = torch.empty((2, 4), dtype=torch.int32, device="meta")
    plan_small = cache_plan_waves_(req_small, cache, update_stats=False)
    assert plan_small.miss_items.shape == (8,)
    assert cache_stage_wave_(plan_small, cache, 0).shape == (24,)
    out_buf = torch.empty((24,), dtype=torch.int32, device="meta")
    assert cache_stage_wave_(plan, cache, 1, out=out_buf) is out_buf
    assert cache_stage_wave_(plan, cache, 0, double_buffer=True).shape == (24,)
    assert cache_stage_wave_(plan, cache, 1, out=out_buf, double_buffer=True) is out_buf

    with FakeTensorMode():
        hf = torch.empty((16, 128), dtype=torch.uint8, device="cpu")
        df = torch.empty((12, 128), dtype=torch.uint8, device="cuda")
        hbs_f = torch.empty((16 * 1024,), dtype=torch.uint8, device="cpu")
        dbs_f = torch.empty((12 * 1024,), dtype=torch.uint8, device="cuda")
        hof = torch.empty((16,), dtype=torch.int64, device="cuda")
        dof = torch.empty((12,), dtype=torch.int64, device="cuda")
        fc = SlotCache.empty(
            slabs=(
                TieredSlab(host=hf, device=df),
                TieredSlab(
                    host=hbs_f,
                    device=dbs_f,
                    host_offsets=hof,
                    device_offsets=dof,
                    tier_slot_bytes=(512, 1024),
                ),
            ),
            num_items=24,
            num_resident=8,
            num_scratch=4,
            tier_resident_counts=(4, 4),
            tier_host_counts=(8, 8),
        )
        req_f = torch.empty((16, 4), dtype=torch.int64, device="cuda")
        assert cache_fetch_(req_f, fc).shape == (16, 4)
        cache_rebalance_(fc, max_swaps=2)
        plan_f = cache_plan_waves_(req_f, fc, update_stats=True)
        assert plan_f.miss_items.shape == (24,)
        plan_sf = cache_plan_waves_(
            torch.empty((1, 4), dtype=torch.int64, device="cuda"), fc, update_stats=False
        )
        assert plan_sf.miss_items.shape == (4,)
        assert cache_stage_wave_(plan_sf, fc, 0).shape == (24,)
        assert cache_stage_wave_(plan_f, fc, 0).shape == (24,)
        assert cache_stage_wave_(plan_f, fc, 1, double_buffer=True).shape == (24,)
        fc.clear_scratch_()


def test_multitier_validation() -> None:
    hm = torch.empty((8, 64), dtype=torch.uint8, device="meta")
    dm = torch.empty((6, 64), dtype=torch.uint8, device="meta")
    ho = torch.empty((8,), dtype=torch.int64, device="meta")
    do = torch.empty((6,), dtype=torch.int64, device="meta")
    h1 = torch.empty((8 * 128,), dtype=torch.uint8, device="meta")
    d1 = torch.empty((6 * 128,), dtype=torch.uint8, device="meta")

    with pytest.raises(ValueError, match="non-empty"):
        TieredSlab(host=h1, device=d1, host_offsets=ho, device_offsets=do, tier_slot_bytes=())
    with pytest.raises(ValueError, match="multiple of 4"):
        TieredSlab(host=h1, device=d1, host_offsets=ho, device_offsets=do, tier_slot_bytes=(6, 16))
    with pytest.raises(ValueError, match="exceeds slot_bytes"):
        TieredSlab(
            host=h1,
            device=d1,
            host_offsets=ho,
            device_offsets=do,
            slot_bytes=64,
            tier_slot_bytes=(32, 128),
        )

    slab_mixed_sides = TieredSlab(
        host=h1,
        device=torch.empty((6, 256), dtype=torch.uint8, device="meta")[:, :128],
        host_offsets=ho,
        tier_slot_bytes=(32, 128),
    )
    assert slab_mixed_sides.resolved_slot_bytes == 128

    slab_m = TieredSlab(host=hm, device=dm)
    with pytest.raises(ValueError, match="provided together"):
        SlotCache.empty(
            slabs=(slab_m,),
            num_items=12,
            num_resident=4,
            num_scratch=2,
            tier_resident_counts=(2, 2),
        )
    with pytest.raises(ValueError, match="equal num_resident"):
        SlotCache.empty(
            slabs=(slab_m,),
            num_items=12,
            num_resident=4,
            num_scratch=2,
            tier_resident_counts=(1, 2),
            tier_host_counts=(4, 4),
        )
    with pytest.raises(ValueError, match="policy='ewma'"):
        SlotCache.empty(
            slabs=(slab_m,),
            num_items=12,
            num_resident=4,
            num_scratch=2,
            mode="inclusive",
            policy="s3_fifo",
            tier_resident_counts=(2, 2),
            tier_host_counts=(4, 4),
        )
    with pytest.raises(ValueError, match="policy='ewma'"):
        SlotCache.empty(
            slabs=(
                TieredSlab(
                    host=h1,
                    device=d1,
                    host_offsets=ho,
                    device_offsets=do,
                    slot_bytes=128,
                    tier_slot_bytes=(64,),
                ),
            ),
            num_items=12,
            num_resident=4,
            num_scratch=2,
            mode="inclusive",
            policy="s3_fifo",
        )
    slab_3tier = TieredSlab(
        host=h1, device=d1, host_offsets=ho, device_offsets=do, tier_slot_bytes=(32, 64, 128)
    )
    with pytest.raises(ValueError, match="must match tier count"):
        SlotCache.empty(
            slabs=(slab_3tier,),
            num_items=12,
            num_resident=4,
            num_scratch=2,
            tier_resident_counts=(2, 2),
            tier_host_counts=(4, 4),
        )


def test_wave_validation_and_cpu_guard() -> None:
    hm = torch.empty((8, 64), dtype=torch.uint8, device="meta")
    dm = torch.empty((6, 64), dtype=torch.uint8, device="meta")
    slab_m = TieredSlab(host=hm, device=dm)

    # Zero-scratch cache rejects cache_stage_wave_; s3_fifo rejects both wave ops.
    c_noscr = SlotCache.empty(
        slabs=(TieredSlab(host=hm, device=torch.empty((4, 64), dtype=torch.uint8, device="meta")),),
        num_items=12,
        num_resident=4,
        num_scratch=0,
    )
    req_m = torch.empty((4,), dtype=torch.int32, device="meta")
    plan_m = cache_plan_waves_(req_m, c_noscr)
    with pytest.raises(ValueError, match="num_scratch > 0"):
        cache_stage_wave_(plan_m, c_noscr, 0)
    with pytest.raises(ValueError, match="negated"):
        cache_plan_waves_(req_m._neg_view(), c_noscr)

    c_s3 = SlotCache.empty(
        slabs=(slab_m,),
        num_items=12,
        num_resident=4,
        num_scratch=2,
        mode="inclusive",
        policy="s3_fifo",
    )
    for upd in (True, False):
        with pytest.raises(ValueError, match="policy='ewma'"):
            cache_plan_waves_(req_m, c_s3, update_stats=upd)
    with pytest.raises(ValueError, match="policy='ewma'"):
        cache_stage_wave_(plan_m, c_s3, 0)

    # double_buffer=True rejects non-bool, num_scratch=1, and odd num_scratch (public & custom_op).
    for odd_scr in (1, 3):
        c_odd = SlotCache.empty(
            slabs=(
                TieredSlab(
                    host=hm,
                    device=torch.empty((4 + odd_scr, 64), dtype=torch.uint8, device="meta"),
                ),
            ),
            num_items=12,
            num_resident=4,
            num_scratch=odd_scr,
        )
        p_odd = cache_plan_waves_(req_m, c_odd, update_stats=False)
        with pytest.raises(ValueError, match="even num_scratch >= 2"):
            cache_stage_wave_(p_odd, c_odd, 0, double_buffer=True)
        with pytest.raises(TypeError, match="double_buffer must be a bool"):
            cache_stage_wave_(p_odd, c_odd, 0, double_buffer=1)  # type: ignore[arg-type]
        wm_odd = torch.empty((12,), dtype=torch.int32, device="meta")
        with pytest.raises(ValueError, match="even num_scratch >= 2"):
            torch.ops.piper_kernels.cache_stage_wave_.default(
                p_odd.miss_items,
                p_odd.num_misses,
                [s.host for s in c_odd.slabs],
                [s.device for s in c_odd.slabs],
                [s.host_offsets for s in c_odd.slabs],
                [s.device_offsets for s in c_odd.slabs],
                [s.resolved_slot_bytes for s in c_odd.slabs],
                c_odd.item_to_slot,
                c_odd.item_to_host,
                c_odd._scratch_items,
                wm_odd,
                c_odd.num_resident,
                c_odd.slot_base,
                0,
                [None],
                None,
                True,
            )

    # CPU wave planning and staging calls raise ValueError without mutating caller tensors.
    i2s = torch.full((8,), -1, dtype=torch.int32)
    i2h = torch.arange(8, dtype=torch.int32)
    s2i = torch.full((4,), -1, dtype=torch.int32)
    scr = torch.full((2,), -1, dtype=torch.int32)
    ewma = torch.zeros((8,), dtype=torch.float32)
    hits = torch.zeros((8,), dtype=torch.int64)
    step = torch.zeros((1,), dtype=torch.int64)
    ewma_state = torch.zeros((8,), dtype=torch.int64)
    cpu_cache = SlotCache._create(
        slabs=(),
        num_items=8,
        num_resident=4,
        num_scratch=2,
        num_host_slots=8,
        mode="exclusive",
        policy="ewma",
        slot_base=0,
        item_to_slot=i2s,
        item_to_host=i2h,
        _slot_to_item=s2i,
        _scratch_items=scr,
        _step=step,
        _policy_tensors=(ewma, hits, ewma_state),
    )
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        cache_plan_waves_(torch.tensor([0, 1], dtype=torch.int32), cpu_cache)
    assert int(step.item()) == 0
    assert torch.all(ewma == 0)

    ewma_grad = torch.zeros((8,), dtype=torch.float32, requires_grad=True)
    grad_cache = SlotCache._create(
        slabs=(),
        num_items=8,
        num_resident=4,
        num_scratch=2,
        num_host_slots=8,
        mode="exclusive",
        policy="ewma",
        slot_base=0,
        item_to_slot=i2s,
        item_to_host=i2h,
        _slot_to_item=s2i,
        _scratch_items=scr,
        _step=step,
        _policy_tensors=(ewma_grad, hits, ewma_state),
    )
    with torch.enable_grad(), pytest.raises(RuntimeError, match="autograd"):
        cache_plan_waves_(torch.tensor([0, 1], dtype=torch.int32), grad_cache)

    wm_cpu = torch.full((8,), 99, dtype=torch.int32)
    for db_flag in (False, True):
        with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
            torch.ops.piper_kernels.cache_stage_wave_.default(
                torch.full((8,), -1, dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
                [torch.zeros((8, 16), dtype=torch.uint8)],
                [torch.zeros((6, 16), dtype=torch.uint8)],
                [None],
                [None],
                [16],
                i2s,
                i2h,
                scr,
                wm_cpu,
                4,
                0,
                0,
                [None],
                None,
                db_flag,
            )
    assert torch.all(wm_cpu == 99)


# ---------------------------------------------------------------------------
# GPU multi-tier EWMA, prefill waves, Trellis MoE E2E, compile, and graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU
def test_gpu_multitier_ewma_fetch_and_rebalance_parity() -> None:
    """3-tier mixed-size exclusive cache (including an R=0 pure-offload tier) + guard bytes."""
    dev = torch.device("cuda:0")
    gpu_c, ref_c, meta_truth, bs_truth, item_tier, h_guards, d_guards = _make_multitier_pair(
        tier_res=(4, 0, 4),
        tier_host=(8, 6, 8),
        tier_bs_bytes=(256, 768, 1536),
        num_scratch=4,
        meta_bytes=128,
        guard_bytes=64,
        device=dev,
        seed=701,
    )
    gen = torch.Generator(device="cpu").manual_seed(702)
    num_items = gpu_c.num_items

    with torch.inference_mode():
        # Warm tier 0 resident slots heavily so tier 0 fails hysteresis while tier 2 still promotes.
        hot_t0 = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.int32, device=dev)
        assert torch.equal(cache_fetch_(hot_t0, gpu_c), cache_fetch_reference_(hot_t0, ref_c))

        for step_idx in range(30):
            base_ids = torch.randint(0, num_items, (6,), dtype=torch.int64, generator=gen)
            sentinels = torch.tensor([-1, num_items, (1 << 40) + 1], dtype=torch.int64)
            req = torch.cat([base_ids, sentinels]).view(3, 3).to(dev)
            promote = (step_idx % 5) != 4
            max_p = None if (step_idx % 3 == 0) else 2

            out_g = cache_fetch_(
                req, gpu_c, promote=promote, max_promote=max_p, decay=0.95, hysteresis=1.05
            )
            out_r = cache_fetch_reference_(
                req, ref_c, promote=promote, max_promote=max_p, decay=0.95, hysteresis=1.05
            )
            assert torch.equal(out_g, out_r)
            _assert_multitier_caches_equal(gpu_c, ref_c)
            _assert_multitier_invariants(
                gpu_c,
                meta_truth=meta_truth,
                bs_truth=bs_truth,
                item_tier=item_tier,
                h_guards=h_guards,
                d_guards=d_guards,
            )

        boost = torch.tensor([24, 25, 26, 27] * 3 + [8, 9], dtype=torch.int32, device=dev)
        assert torch.equal(
            cache_fetch_(boost, gpu_c, promote=False),
            cache_fetch_reference_(boost, ref_c, promote=False),
        )
        for max_swaps in (2, None):
            cache_rebalance_(gpu_c, max_swaps=max_swaps, hysteresis=1.0)
            cache_rebalance_reference_(ref_c, max_swaps=max_swaps, hysteresis=1.0)
            _assert_multitier_caches_equal(gpu_c, ref_c)
            _assert_multitier_invariants(
                gpu_c,
                meta_truth=meta_truth,
                bs_truth=bs_truth,
                item_tier=item_tier,
                h_guards=h_guards,
                d_guards=d_guards,
            )


@pytest.mark.gpu
@_GPU
def test_gpu_prefill_waves_parity_and_edge_cases() -> None:
    """Verify wave planning, wave staging, trailing no-op waves, aliasing, and clear_scratch_."""
    dev = torch.device("cuda:0")
    gpu_c, ref_c, meta_truth, bs_truth, item_tier, h_guards, d_guards = _make_multitier_pair(
        tier_res=(4, 4),
        tier_host=(12, 10),
        tier_bs_bytes=(384, 1024),
        num_scratch=4,
        meta_bytes=128,
        guard_bytes=64,
        device=dev,
        seed=801,
    )
    num_items = gpu_c.num_items
    gen = torch.Generator(device="cpu").manual_seed(802)

    with torch.inference_mode():
        warm = torch.tensor([4, 20], dtype=torch.int32, device=dev)
        cache_fetch_(warm, gpu_c, promote=False)
        cache_fetch_reference_(warm, ref_c, promote=False)

        req_valid = torch.randint(0, num_items, (256, 7), dtype=torch.int64, generator=gen)
        bad_col = torch.full((256, 1), -5, dtype=torch.int64)
        bad_col[0, 0] = (1 << 42) + 7
        req = torch.cat([req_valid, bad_col], dim=1).to(dev)

        plan_g = cache_plan_waves_(req, gpu_c, update_stats=True, decay=0.95)
        plan_r = cache_plan_waves_reference_(req, ref_c, update_stats=True, decay=0.95)
        assert torch.equal(plan_g.miss_items, plan_r.miss_items)
        assert torch.equal(plan_g.num_misses, plan_r.num_misses)
        _assert_multitier_caches_equal(gpu_c, ref_c)
        # cache_plan_waves_ unconditionally clears stale persistent scratch mappings up front
        # so Wave 0 stays strictly resident-only and previously-scratched items become misses.
        assert torch.all(gpu_c.directory_tensors()[3] == -1)
        assert torch.all(gpu_c.item_to_slot < gpu_c.num_resident)
        planned_set = set(plan_g.miss_items[: int(plan_g.num_misses.item())].cpu().tolist())
        req_set = set(req.reshape(-1).cpu().tolist())
        for warm_id in (4, 20):
            if warm_id in req_set:
                assert warm_id in planned_set

        res_before = gpu_c.directory_tensors()[2].clone()
        n_misses = int(plan_g.num_misses.item())
        n_waves = (n_misses + gpu_c.num_scratch - 1) // gpu_c.num_scratch
        assert n_waves >= 4

        wave_buf_g = torch.empty((num_items,), dtype=torch.int32, device=dev)
        wave_buf_r = torch.empty((num_items,), dtype=torch.int32, device=dev)
        seen_staged: set[int] = set()
        for w in [*range(n_waves + 2), 10**9, 1 << 60]:
            wm_g = cache_stage_wave_(plan_g, gpu_c, w, out=wave_buf_g)
            wm_r = cache_stage_wave_reference_(plan_r, ref_c, w, out=wave_buf_r)
            assert wm_g is wave_buf_g
            assert torch.equal(wm_g, wm_r)
            _assert_multitier_caches_equal(gpu_c, ref_c)
            _assert_multitier_invariants(
                gpu_c,
                meta_truth=meta_truth,
                bs_truth=bs_truth,
                item_tier=item_tier,
                h_guards=h_guards,
                d_guards=d_guards,
            )
            _assert_wave_map_bytes_match(gpu_c, wm_g, meta_truth=meta_truth, bs_truth=bs_truth)
            # Wave scratch is transient: after wave 0 clears the initial warm fetch entries,
            # item_to_slot holds only resident slots and scratch_items stays all -1.
            assert torch.all(gpu_c.directory_tensors()[3] == -1)
            assert torch.all(gpu_c.item_to_slot < gpu_c.num_resident)
            mapped = [e for e, s in enumerate(wm_g.cpu().tolist()) if s >= 0]
            if w < n_waves:
                assert not (seen_staged & set(mapped))
                seen_staged.update(mapped)
            else:
                assert not mapped
        assert len(seen_staged) == n_misses
        assert torch.equal(gpu_c.directory_tensors()[2], res_before)


@pytest.mark.gpu
@_GPU
def test_gpu_waves_empty_guards_and_clear_scratch() -> None:
    """Verify empty requests, aliasing/wave guards, and clear_scratch_ preservation."""
    dev = torch.device("cuda:0")
    gpu_c, _, _, _, _, _, _ = _make_multitier_pair(
        tier_res=(2, 2),
        tier_host=(4, 4),
        tier_bs_bytes=(128, 256),
        num_scratch=2,
        meta_bytes=64,
        guard_bytes=32,
        device=dev,
        seed=805,
    )
    with torch.inference_mode():
        res_before = gpu_c.directory_tensors()[2].clone()
        # Populate persistent scratch, then verify even empty cache_plan_waves_ clears it.
        cache_fetch_(torch.tensor([2, 3], dtype=torch.int32, device=dev), gpu_c, promote=False)
        assert torch.any(gpu_c.directory_tensors()[3] >= 0)
        assert torch.any(gpu_c.item_to_slot >= gpu_c.num_resident)
        ewma_before = gpu_c.directory_tensors()[4].clone()
        step_before = gpu_c.directory_tensors()[6].clone()
        empty_plan = cache_plan_waves_(
            torch.empty((0, 4), dtype=torch.int32, device=dev), gpu_c, update_stats=False
        )
        assert empty_plan.miss_items.shape == (0,)
        assert int(empty_plan.num_misses.item()) == 0
        assert torch.all(gpu_c.directory_tensors()[3] == -1)
        assert torch.all(gpu_c.item_to_slot < gpu_c.num_resident)
        assert torch.all(cache_stage_wave_(empty_plan, gpu_c, 0) == -1)
        assert torch.equal(gpu_c.directory_tensors()[4], ewma_before)
        assert torch.equal(gpu_c.directory_tensors()[6], step_before)

        # requested_ids must not alias mutated item_to_slot or scratch_items (even when
        # update_stats=False).
        for upd_flag in (False, True):
            with pytest.raises(ValueError, match="alias"):
                cache_plan_waves_(gpu_c.item_to_slot, gpu_c, update_stats=upd_flag)
            with pytest.raises(ValueError, match="alias"):
                cache_plan_waves_(gpu_c.directory_tensors()[3], gpu_c, update_stats=upd_flag)

        # Empty request with update_stats=True still advances step and global inverse-scale.
        empty_upd = cache_plan_waves_(
            torch.empty((0, 4), dtype=torch.int32, device=dev), gpu_c, update_stats=True, decay=0.95
        )
        assert empty_upd.miss_items.shape == (0,)
        assert int(empty_upd.num_misses.item()) == 0
        assert int(gpu_c.directory_tensors()[6].item()) == int(step_before.item()) + 1

        plan = cache_plan_waves_(torch.arange(12, dtype=torch.int32, device=dev), gpu_c)
        with pytest.raises(ValueError, match="alias"):
            cache_stage_wave_(plan, gpu_c, 0, out=gpu_c.item_to_slot)
        with pytest.raises(ValueError, match="alias"):
            cache_stage_wave_(plan, gpu_c, 0, out=plan.miss_items)
        with pytest.raises(ValueError, match="wave must be >= 0"):
            cache_stage_wave_(plan, gpu_c, -1)

        cache_stage_wave_(plan, gpu_c, 0)
        # Wave staging is transient and never populates scratch_items or item_to_slot.
        assert torch.all(gpu_c.directory_tensors()[3] == -1)
        assert torch.all(gpu_c.item_to_slot < gpu_c.num_resident)

        # Populate persistent scratch via cache_fetch_, then verify clear_scratch_ clears only it.
        cache_fetch_(torch.tensor([2, 3], dtype=torch.int32, device=dev), gpu_c, promote=False)
        assert torch.any(gpu_c.directory_tensors()[3] >= 0)
        assert torch.any(gpu_c.item_to_slot >= gpu_c.num_resident)
        ewma_after_fetch = gpu_c.directory_tensors()[4].clone()
        gpu_c.clear_scratch_()
        assert torch.all(gpu_c.directory_tensors()[3] == -1)
        assert torch.equal(gpu_c.directory_tensors()[2], res_before)
        assert torch.equal(gpu_c.directory_tensors()[4], ewma_after_fetch)
        assert torch.all(gpu_c.item_to_slot < gpu_c.num_resident)


def _snapshot_scratch_half(cache: SlotCache, which: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Snapshot device slab bytes for ping-pong scratch half ``which`` (0 or 1)."""
    torch.cuda.synchronize()
    meta_s, bs_s = cache.slabs
    assert bs_s.device_offsets is not None
    d_offs = bs_s.device_offsets.cpu().tolist()
    half = cache.num_scratch // 2
    lo = cache.num_resident + which * half
    hi = lo + half
    meta_snap = meta_s.device[lo:hi].detach().cpu().clone()
    bs_snaps = [
        bs_s.device[d_offs[s] : d_offs[s] + bs_s.resolved_slot_bytes].detach().cpu().clone()
        for s in range(lo, hi)
    ]
    return meta_snap, bs_snaps


def _assert_scratch_cleared(cache: SlotCache) -> None:
    assert torch.all(cache.directory_tensors()[3] == -1)
    assert torch.all(cache.item_to_slot < cache.slot_base + cache.num_resident)


def _assert_half_snap_equal(
    actual: tuple[torch.Tensor, list[torch.Tensor]],
    expected: tuple[torch.Tensor, list[torch.Tensor]],
) -> None:
    assert torch.equal(actual[0], expected[0])
    for a, b in zip(actual[1], expected[1], strict=True):
        assert torch.equal(a, b)


@pytest.mark.gpu
@_GPU
def test_gpu_double_buffered_waves_parity_and_half_isolation() -> None:
    """Verify ping-pong double_buffer=True parity, half isolation, and trailing no-ops."""
    dev = torch.device("cuda:0")
    gpu_c, ref_c, meta_truth, bs_truth, item_tier, h_guards, d_guards = _make_multitier_pair(
        tier_res=(4, 4),
        tier_host=(12, 10),
        tier_bs_bytes=(384, 1024),
        num_scratch=4,
        meta_bytes=128,
        guard_bytes=64,
        device=dev,
        seed=811,
    )
    num_items, num_res, half = gpu_c.num_items, gpu_c.num_resident, gpu_c.num_scratch // 2

    with torch.inference_mode():
        warm_ids = torch.tensor([4, 5, 20, 21], dtype=torch.int32, device=dev)
        cache_fetch_(warm_ids, gpu_c, promote=False)
        cache_fetch_reference_(warm_ids, ref_c, promote=False)
        assert torch.all(gpu_c.directory_tensors()[3] >= 0)

        req = torch.arange(num_items, dtype=torch.int32, device=dev)
        plan_g = cache_plan_waves_(req, gpu_c, update_stats=True, decay=0.95)
        plan_r = cache_plan_waves_reference_(req, ref_c, update_stats=True, decay=0.95)
        assert torch.equal(plan_g.miss_items, plan_r.miss_items)
        assert torch.equal(plan_g.num_misses, plan_r.num_misses)
        _assert_scratch_cleared(gpu_c)
        _assert_multitier_caches_equal(gpu_c, ref_c)
        n_misses = int(plan_g.num_misses.item())
        assert n_misses == gpu_c.num_host_slots
        n_waves = (n_misses + half - 1) // half
        assert n_waves >= 6

        wave_bufs_g = tuple(
            torch.empty((num_items,), dtype=torch.int32, device=dev) for _ in (0, 1)
        )
        wave_bufs_r = tuple(
            torch.empty((num_items,), dtype=torch.int32, device=dev) for _ in (0, 1)
        )
        seen_staged: set[int] = set()
        for w in [*range(n_waves + 2), 10**9, 1 << 60]:
            active, other = w & 1, 1 - (w & 1)
            other_before = _snapshot_scratch_half(gpu_c, other)
            active_before = _snapshot_scratch_half(gpu_c, active)
            scr_other_before = gpu_c.directory_tensors()[3][
                other * half : (other + 1) * half
            ].clone()
            i2s_before = gpu_c.item_to_slot.clone()

            wm_g = cache_stage_wave_(plan_g, gpu_c, w, out=wave_bufs_g[active], double_buffer=True)
            wm_r = cache_stage_wave_reference_(
                plan_r, ref_c, w, out=wave_bufs_r[active], double_buffer=True
            )
            assert wm_g is wave_bufs_g[active]
            assert torch.equal(wm_g, wm_r)
            _assert_multitier_caches_equal(gpu_c, ref_c)
            _assert_multitier_invariants(
                gpu_c,
                meta_truth=meta_truth,
                bs_truth=bs_truth,
                item_tier=item_tier,
                h_guards=h_guards,
                d_guards=d_guards,
            )
            _assert_half_snap_equal(_snapshot_scratch_half(gpu_c, other), other_before)
            assert torch.equal(
                gpu_c.directory_tensors()[3][other * half : (other + 1) * half], scr_other_before
            )

            mapped = [e for e, s in enumerate(wm_g.cpu().tolist()) if s >= 0]
            if w < n_waves:
                lo = gpu_c.slot_base + num_res + active * half
                _assert_wave_map_bytes_match(
                    gpu_c,
                    wm_g,
                    meta_truth=meta_truth,
                    bs_truth=bs_truth,
                    expected_slot_range=(lo, lo + half),
                )
                assert not (seen_staged & set(mapped))
                seen_staged.update(mapped)
                assert torch.all(
                    gpu_c.directory_tensors()[3][active * half : (active + 1) * half] == -1
                )
                assert torch.equal(gpu_c.item_to_slot, i2s_before)
            else:
                assert not mapped
                _assert_half_snap_equal(_snapshot_scratch_half(gpu_c, active), active_before)
                assert torch.equal(gpu_c.item_to_slot, i2s_before)

        assert len(seen_staged) == n_misses
        _assert_scratch_cleared(gpu_c)


@pytest.mark.gpu
@_GPU
def test_gpu_stage_wave_double_buffer_defensive_half_clear() -> None:
    """Verify cache_stage_wave_(double_buffer=True) clears only the active scratch half."""
    dev = torch.device("cuda:0")
    gpu_c, ref_c, _, _, _, _, _ = _make_multitier_pair(
        tier_res=(4, 4),
        tier_host=(12, 10),
        tier_bs_bytes=(384, 1024),
        num_scratch=4,
        meta_bytes=128,
        guard_bytes=64,
        device=dev,
        seed=813,
    )
    num_items, half = gpu_c.num_items, gpu_c.num_scratch // 2
    with torch.inference_mode():
        warm_ids = torch.tensor([4, 5, 20, 21], dtype=torch.int32, device=dev)
        cache_fetch_(warm_ids, gpu_c, promote=False)
        cache_fetch_reference_(warm_ids, ref_c, promote=False)
        assert torch.all(gpu_c.directory_tensors()[3] >= 0)
        synth_items = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
        synth_items[:2] = torch.tensor([6, 7], dtype=torch.int32, device=dev)
        synth_plan = WavePlan(
            miss_items=synth_items, num_misses=torch.tensor([2], dtype=torch.int32, device=dev)
        )
        h1_snap = _snapshot_scratch_half(gpu_c, 1)
        scr_h1 = gpu_c.directory_tensors()[3][half:].clone()
        wm0_g = cache_stage_wave_(synth_plan, gpu_c, 0, double_buffer=True)
        wm0_r = cache_stage_wave_reference_(synth_plan, ref_c, 0, double_buffer=True)
        assert torch.equal(wm0_g, wm0_r)
        _assert_multitier_caches_equal(gpu_c, ref_c)
        assert torch.all(gpu_c.directory_tensors()[3][:half] == -1)
        assert torch.equal(gpu_c.directory_tensors()[3][half:], scr_h1)
        assert torch.all(scr_h1 >= 0)
        _assert_half_snap_equal(_snapshot_scratch_half(gpu_c, 1), h1_snap)


@pytest.mark.gpu
@_GPU
def test_gpu_double_buffered_waves_zero_miss_and_dedup() -> None:
    """Verify 0-miss double_buffer=True no-op preserves both halves and deduplicates IDs."""
    dev = torch.device("cuda:0")
    gpu_c, ref_c, meta_truth, bs_truth, _, _, _ = _make_multitier_pair(
        tier_res=(4, 4),
        tier_host=(8, 8),
        tier_bs_bytes=(256, 512),
        num_scratch=4,
        meta_bytes=64,
        guard_bytes=32,
        device=dev,
        seed=812,
    )
    with torch.inference_mode():
        zero_plan = cache_plan_waves_(
            torch.tensor([0, 1], dtype=torch.int32, device=dev), gpu_c, update_stats=False
        )
        assert int(zero_plan.num_misses.item()) == 0
        h0_before = _snapshot_scratch_half(gpu_c, 0)
        h1_before = _snapshot_scratch_half(gpu_c, 1)
        wm_zero = cache_stage_wave_(zero_plan, gpu_c, 0, double_buffer=True)
        assert torch.all(wm_zero == -1)
        _assert_half_snap_equal(_snapshot_scratch_half(gpu_c, 0), h0_before)
        _assert_half_snap_equal(_snapshot_scratch_half(gpu_c, 1), h1_before)

        dup_items = torch.full((gpu_c.num_items,), -1, dtype=torch.int32, device=dev)
        dup_items[0] = 6
        dup_items[1] = 6
        dup_plan = WavePlan(
            miss_items=dup_items,
            num_misses=torch.tensor([2], dtype=torch.int32, device=dev),
        )
        wm_dup_g = cache_stage_wave_(dup_plan, gpu_c, 0, double_buffer=True)
        wm_dup_r = cache_stage_wave_reference_(dup_plan, ref_c, 0, double_buffer=True)
        assert torch.equal(wm_dup_g, wm_dup_r)
        assert int((wm_dup_g >= 0).sum().item()) == 1
        assert int(wm_dup_g[6].item()) == gpu_c.slot_base + gpu_c.num_resident
        _assert_wave_map_bytes_match(gpu_c, wm_dup_g, meta_truth=meta_truth, bs_truth=bs_truth)


def _make_mixed_bitrate_trellis_pair(
    *,
    tier_counts: tuple[int, int],
    tier_row_bytes: tuple[int, int],
    rows: int,
    cols: int,
    dev: torch.device,
    gen: torch.Generator,
) -> tuple[ConvRotTrellisTensor, list[int]]:
    """Build a mixed-bitrate 3-D ConvRotTrellisTensor with distinct row byte widths per tier."""
    blocks = cols // 256
    num_experts = sum(tier_counts)
    expert_row_bytes: list[int] = []
    expert_bit_bytes: list[int] = []
    for cnt, rb in zip(tier_counts, tier_row_bytes, strict=True):
        expert_row_bytes.extend([rb] * cnt)
        expert_bit_bytes.extend([rows * blocks * rb] * cnt)

    bits = torch.randint(
        0, 256, (sum(expert_bit_bytes),), device=dev, dtype=torch.uint8, generator=gen
    )
    scale = (
        torch.rand((num_experts, rows, 1), device=dev, dtype=torch.float32, generator=gen) * 0.003
        + 0.001
    )
    b_scales = torch.randint(
        1, 64, (num_experts, rows, blocks), device=dev, dtype=torch.uint8, generator=gen
    )
    row_off = torch.empty((num_experts, rows + 1), device=dev, dtype=torch.int32)
    slot_off_list: list[int] = []
    cur = 0
    for e in range(num_experts):
        row_off[e].copy_(
            torch.arange(rows + 1, device=dev, dtype=torch.int32).mul(expert_row_bytes[e])
        )
        slot_off_list.append(cur)
        cur += expert_bit_bytes[e]
    weight = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": bits,
            "scale": scale,
            "block_scales": b_scales,
            "row_offsets": row_off,
            "slot_offsets": torch.tensor(slot_off_list, device=dev, dtype=torch.int64),
        },
        {"block_size": 256, "group_size": 256, "dtype": torch.bfloat16},
    )
    return weight, expert_bit_bytes


def _pack_bit_arena_for_tiers(
    full_bits: torch.Tensor,
    full_slot_off: torch.Tensor,
    *,
    res_ids: list[int],
    host_ids: list[int],
    tier0_count: int,
    tier_b: tuple[int, int],
    num_scr: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    h_offs_l: list[int] = []
    h_pos = 0
    for e in host_ids:
        h_offs_l.append(h_pos)
        h_pos += tier_b[0 if e < tier0_count else 1]
    d_offs_l: list[int] = []
    d_pos = 0
    for e in res_ids:
        d_offs_l.append(d_pos)
        d_pos += tier_b[0 if e < tier0_count else 1]
    for _ in range(num_scr):
        d_offs_l.append(d_pos)
        d_pos += max(tier_b)

    h_buf = torch.zeros((h_pos,), dtype=torch.uint8, pin_memory=True)
    d_buf = torch.zeros((d_pos,), dtype=torch.uint8, device=dev)
    for s, e in enumerate(res_ids):
        nb = tier_b[0 if e < tier0_count else 1]
        src_off = int(full_slot_off[e].item())
        d_buf[d_offs_l[s] : d_offs_l[s] + nb].copy_(full_bits[src_off : src_off + nb])
    for h, e in enumerate(host_ids):
        nb = tier_b[0 if e < tier0_count else 1]
        src_off = int(full_slot_off[e].item())
        h_buf[h_offs_l[h] : h_offs_l[h] + nb].copy_(full_bits[src_off : src_off + nb].cpu())
    return (
        h_buf,
        d_buf,
        torch.tensor(h_offs_l, dtype=torch.int64, device=dev),
        torch.tensor(d_offs_l, dtype=torch.int64, device=dev),
    )


def _pack_mixed_bitrate_trellis_3slab(
    gu_full: ConvRotTrellisTensor,
    dn_full: ConvRotTrellisTensor,
    *,
    gu_tier_b: tuple[int, int],
    dn_tier_b: tuple[int, int],
    tier_res: tuple[int, int],
    tier_host: tuple[int, int],
    num_scr: int,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, SlotCache, list[int]]:
    gu_st, gu_meta = gu_full.as_storage()
    dn_st, dn_meta = dn_full.as_storage()
    dev = gu_st["bitstreams"].device
    tier_total = (tier_res[0] + tier_host[0], tier_res[1] + tier_host[1])
    num_experts = sum(tier_total)
    num_res, num_host = sum(tier_res), sum(tier_host)
    num_dev = num_res + num_scr

    fields = (
        gu_st["scale"],
        gu_st["block_scales"],
        gu_st["row_offsets"],
        dn_st["scale"],
        dn_st["block_scales"],
        dn_st["row_offsets"],
    )
    f_offs: list[int] = []
    f_sizes: list[int] = []
    cursor = 0
    for f in fields:
        f_offs.append(cursor)
        sz = int(f[0].numel() * f.element_size())
        f_sizes.append(sz)
        cursor = _align16(cursor + sz)
    meta_stride = cursor

    res_ids = list(range(tier_res[0])) + list(range(tier_total[0], tier_total[0] + tier_res[1]))
    host_ids = list(range(tier_res[0], tier_total[0])) + list(
        range(tier_total[0] + tier_res[1], num_experts)
    )
    h_meta = torch.zeros((num_host, meta_stride), dtype=torch.uint8, pin_memory=True)
    d_meta = torch.zeros((num_dev, meta_stride), dtype=torch.uint8, device=dev)
    for s, e in enumerate(res_ids):
        for f, off, sz in zip(fields, f_offs, f_sizes, strict=True):
            d_meta[s, off : off + sz].copy_(f[e].contiguous().view(torch.uint8).view(-1))
    for h, e in enumerate(host_ids):
        for f, off, sz in zip(fields, f_offs, f_sizes, strict=True):
            h_meta[h, off : off + sz].copy_(f[e].cpu().contiguous().view(torch.uint8).view(-1))

    h_gu, d_gu, h_gu_off, d_gu_off = _pack_bit_arena_for_tiers(
        gu_st["bitstreams"],
        gu_st["slot_offsets"],
        res_ids=res_ids,
        host_ids=host_ids,
        tier0_count=tier_total[0],
        tier_b=gu_tier_b,
        num_scr=num_scr,
        dev=dev,
    )
    h_dn, d_dn, h_dn_off, d_dn_off = _pack_bit_arena_for_tiers(
        dn_st["bitstreams"],
        dn_st["slot_offsets"],
        res_ids=res_ids,
        host_ids=host_ids,
        tier0_count=tier_total[0],
        tier_b=dn_tier_b,
        num_scr=num_scr,
        dev=dev,
    )

    def _meta_view(idx: int) -> torch.Tensor:
        f = fields[idx]
        off, sz = f_offs[idx], f_sizes[idx]
        dt = f.dtype
        return (
            d_meta[:, off : off + sz]
            .view(dt)
            .as_strided((num_dev, *f.shape[1:]), (meta_stride // dt.itemsize, *f.stride()[1:]))
        )

    gu_cached = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": d_gu,
            "scale": _meta_view(0),
            "block_scales": _meta_view(1),
            "row_offsets": _meta_view(2),
            "slot_offsets": d_gu_off,
        },
        gu_meta,
    )
    dn_cached = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": d_dn,
            "scale": _meta_view(3),
            "block_scales": _meta_view(4),
            "row_offsets": _meta_view(5),
            "slot_offsets": d_dn_off,
        },
        dn_meta,
    )
    cache = SlotCache.empty(
        slabs=(
            TieredSlab(host=h_meta, device=d_meta),
            TieredSlab(
                host=h_gu,
                device=d_gu,
                host_offsets=h_gu_off,
                device_offsets=d_gu_off,
                tier_slot_bytes=gu_tier_b,
            ),
            TieredSlab(
                host=h_dn,
                device=d_dn,
                host_offsets=h_dn_off,
                device_offsets=d_dn_off,
                tier_slot_bytes=dn_tier_b,
            ),
        ),
        num_items=num_experts,
        num_resident=num_res,
        num_scratch=num_scr,
        mode="exclusive",
        policy="ewma",
        initial_resident_items=res_ids,
        initial_host_items=host_ids,
        tier_resident_counts=tier_res,
        tier_host_counts=tier_host,
    )
    return gu_cached, dn_cached, cache, res_ids


@pytest.mark.gpu
@_GPU
def test_gpu_mixed_bitrate_trellis_moe_prefill_and_decode_e2e() -> None:
    """Real 3-slab mixed-bitrate ConvRotTrellisTensor MoE prefill waves + rebalance + decode."""
    dev = torch.device("cuda:0")
    hidden, inter = 256, 256
    tier_res, tier_host, num_scr = (4, 4), (8, 8), 4
    tier_total = (tier_res[0] + tier_host[0], tier_res[1] + tier_host[1])
    num_experts = sum(tier_total)
    gen = torch.Generator(device=dev).manual_seed(901)
    cpu_gen = torch.Generator(device="cpu").manual_seed(902)

    with torch.inference_mode():
        gu_full, gu_eb = _make_mixed_bitrate_trellis_pair(
            tier_counts=tier_total,
            tier_row_bytes=(80, 144),
            rows=2 * inter,
            cols=hidden,
            dev=dev,
            gen=gen,
        )
        dn_full, dn_eb = _make_mixed_bitrate_trellis_pair(
            tier_counts=tier_total,
            tier_row_bytes=(80, 144),
            rows=hidden,
            cols=inter,
            dev=dev,
            gen=gen,
        )
        gu_cached, dn_cached, cache, res_ids = _pack_mixed_bitrate_trellis_3slab(
            gu_full,
            dn_full,
            gu_tier_b=(gu_eb[0], gu_eb[tier_total[0]]),
            dn_tier_b=(dn_eb[0], dn_eb[tier_total[0]]),
            tier_res=tier_res,
            tier_host=tier_host,
            num_scr=num_scr,
        )

        # 1. Prefill (M=64, top_k=4) hitting all 24 experts (> 12 VRAM slots) via waves.
        x_prefill = torch.randn((64, hidden), device=dev, dtype=torch.bfloat16, generator=gen)
        topk_ids = torch.stack(
            [torch.randperm(num_experts, generator=cpu_gen)[:4] for _ in range(64)]
        ).to(device=dev, dtype=torch.int32)
        topk_w = torch.softmax(
            torch.randn((64, 4), device=dev, dtype=torch.float32, generator=gen), dim=-1
        ).to(torch.bfloat16)

        res_before = cache.directory_tensors()[2].clone()
        prepared = prepare_input(x_prefill, gu_cached)
        plan = cache_plan_waves_(topk_ids, cache, update_stats=True, decay=0.99)
        out_prefill = torch.empty_like(x_prefill)
        moe_ffn(
            prepared,
            gu_cached,
            dn_cached,
            topk_ids,
            topk_w,
            expert_to_slot=cache.item_to_slot,
            out=out_prefill,
            accumulate=False,
        )
        n_waves = (int(plan.num_misses.item()) + num_scr - 1) // num_scr
        assert n_waves == 4
        wave_map = torch.empty_like(cache.item_to_slot)
        for w in range(n_waves):
            cache_stage_wave_(plan, cache, w, out=wave_map)
            moe_ffn(
                prepared,
                gu_cached,
                dn_cached,
                topk_ids,
                topk_w,
                expert_to_slot=wave_map,
                out=out_prefill,
                accumulate=True,
            )
        assert torch.equal(cache.directory_tensors()[2], res_before)

        out_waves_ref = torch.empty_like(x_prefill)
        init_map = torch.full((num_experts,), -1, dtype=torch.int32, device=dev)
        for e in res_ids:
            init_map[e] = e
        moe_ffn(
            prepared,
            gu_full,
            dn_full,
            topk_ids,
            topk_w,
            expert_to_slot=init_map,
            out=out_waves_ref,
            accumulate=False,
        )
        miss_list = plan.miss_items[: int(plan.num_misses.item())].cpu().tolist()
        for w in range(n_waves):
            direct_wm = torch.full((num_experts,), -1, dtype=torch.int32, device=dev)
            for e in miss_list[w * num_scr : (w + 1) * num_scr]:
                direct_wm[e] = e
            moe_ffn(
                prepared,
                gu_full,
                dn_full,
                topk_ids,
                topk_w,
                expert_to_slot=direct_wm,
                out=out_waves_ref,
                accumulate=True,
            )
        assert torch.equal(out_prefill, out_waves_ref)
        torch.testing.assert_close(
            out_prefill,
            moe_ffn(x_prefill, gu_full, dn_full, topk_ids, topk_w),
            rtol=2e-2,
            atol=2e-2,
        )

        # 2. Rebalance after prefill, then run 10 decode steps through the same cache.
        cache_rebalance_(cache, max_swaps=4, hysteresis=1.0)
        for _ in range(10):
            x_dec = torch.randn((1, hidden), device=dev, dtype=torch.bfloat16, generator=gen)
            ids_dec = (
                torch.randperm(num_experts, generator=cpu_gen)[:4]
                .view(1, 4)
                .to(device=dev, dtype=torch.int32)
            )
            w_dec = torch.softmax(
                torch.randn((1, 4), device=dev, dtype=torch.float32, generator=gen), dim=-1
            ).to(torch.bfloat16)
            cache_fetch_(ids_dec, cache, promote=True, max_promote=2, decay=0.95, hysteresis=1.0)
            out_dec = moe_ffn(
                x_dec, gu_cached, dn_cached, ids_dec, w_dec, expert_to_slot=cache.item_to_slot
            )
            torch.testing.assert_close(
                out_dec, moe_ffn(x_dec, gu_full, dn_full, ids_dec, w_dec), rtol=1e-2, atol=1e-2
            )


def _run_ping_pong_moe_waves(
    *,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    out: torch.Tensor,
    weights: tuple[ConvRotTrellisTensor, ConvRotTrellisTensor],
    cache: SlotCache,
    fixed_waves: int,
    copy_stream: torch.cuda.Stream,
    wave_maps: tuple[torch.Tensor, torch.Tensor],
    events: tuple[
        torch.cuda.Event,
        tuple[torch.cuda.Event, torch.cuda.Event],
        tuple[torch.cuda.Event, torch.cuda.Event],
        torch.cuda.Event,
    ],
) -> None:
    """Execute 2-stream ping-pong wave overlap (compatible with eager and GPU Graph capture)."""
    gu_cached, dn_cached = weights
    plan_done, stage_done, compute_done, copy_done = events
    compute_stream = torch.cuda.current_stream(x.device)
    prepared = prepare_input(x, gu_cached)
    plan = cache_plan_waves_(topk_ids, cache, update_stats=True, decay=0.99)
    plan_done.record(compute_stream)

    with torch.cuda.stream(copy_stream):
        copy_stream.wait_event(plan_done)
        cache_stage_wave_(plan, cache, 0, out=wave_maps[0], double_buffer=True)
        stage_done[0].record(copy_stream)

    moe_ffn(
        prepared,
        gu_cached,
        dn_cached,
        topk_ids,
        topk_w,
        expert_to_slot=cache.item_to_slot,
        out=out,
        accumulate=False,
    )

    for w in range(fixed_waves):
        cur, nxt = w & 1, 1 - (w & 1)
        if w + 1 < fixed_waves:
            with torch.cuda.stream(copy_stream):
                if w >= 1:
                    copy_stream.wait_event(compute_done[nxt])
                cache_stage_wave_(plan, cache, w + 1, out=wave_maps[nxt], double_buffer=True)
                stage_done[nxt].record(copy_stream)

        compute_stream.wait_event(stage_done[cur])
        moe_ffn(
            prepared,
            gu_cached,
            dn_cached,
            topk_ids,
            topk_w,
            expert_to_slot=wave_maps[cur],
            out=out,
            accumulate=True,
        )
        if w + 2 < fixed_waves:
            compute_done[cur].record(compute_stream)

    copy_done.record(copy_stream)
    compute_stream.wait_event(copy_done)


def _oracle_trellis_wave_sum(
    *,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    gu_full: ConvRotTrellisTensor,
    dn_full: ConvRotTrellisTensor,
    res_ids: list[int],
    num_experts: int,
    half: int,
    fixed_waves: int,
) -> torch.Tensor:
    dev = x.device
    prepared = prepare_input(x, gu_full)
    out_ref = torch.empty_like(x)
    init_map = torch.full((num_experts,), -1, dtype=torch.int32, device=dev)
    for e in res_ids:
        init_map[e] = e
    moe_ffn(
        prepared,
        gu_full,
        dn_full,
        topk_ids,
        topk_w,
        expert_to_slot=init_map,
        out=out_ref,
        accumulate=False,
    )
    res_set = set(res_ids)
    active = sorted({int(e) for e in topk_ids.reshape(-1).cpu().tolist() if int(e) not in res_set})
    for w in range(fixed_waves):
        direct_wm = torch.full((num_experts,), -1, dtype=torch.int32, device=dev)
        for e in active[w * half : (w + 1) * half]:
            direct_wm[e] = e
        moe_ffn(
            prepared,
            gu_full,
            dn_full,
            topk_ids,
            topk_w,
            expert_to_slot=direct_wm,
            out=out_ref,
            accumulate=True,
        )
    return out_ref


@pytest.mark.gpu
@_GPU
def test_gpu_ping_pong_double_buffer_async_overlap_and_graph() -> None:
    """Real 2-stream ping-pong compute/copy overlap (eager + captured GPU Graph) with moe_ffn."""
    dev = torch.device("cuda:0")
    hidden, inter = 256, 256
    tier_res, tier_host, num_scr = (4, 4), (8, 8), 8
    half, fixed_waves = num_scr // 2, sum(tier_host) // (num_scr // 2)
    tier_total = (tier_res[0] + tier_host[0], tier_res[1] + tier_host[1])
    num_experts = sum(tier_total)
    gen = torch.Generator(device=dev).manual_seed(911)
    cpu_gen = torch.Generator(device="cpu").manual_seed(912)

    with torch.inference_mode():
        gu_full, gu_eb = _make_mixed_bitrate_trellis_pair(
            tier_counts=tier_total,
            tier_row_bytes=(80, 144),
            rows=2 * inter,
            cols=hidden,
            dev=dev,
            gen=gen,
        )
        dn_full, dn_eb = _make_mixed_bitrate_trellis_pair(
            tier_counts=tier_total,
            tier_row_bytes=(80, 144),
            rows=hidden,
            cols=inter,
            dev=dev,
            gen=gen,
        )
        gu_cached, dn_cached, cache, res_ids = _pack_mixed_bitrate_trellis_3slab(
            gu_full,
            dn_full,
            gu_tier_b=(gu_eb[0], gu_eb[tier_total[0]]),
            dn_tier_b=(dn_eb[0], dn_eb[tier_total[0]]),
            tier_res=tier_res,
            tier_host=tier_host,
            num_scr=num_scr,
        )

        copy_stream = torch.cuda.Stream(device=dev)
        wave_maps = (torch.empty_like(cache.item_to_slot), torch.empty_like(cache.item_to_slot))
        events = (
            torch.cuda.Event(),
            (torch.cuda.Event(), torch.cuda.Event()),
            (torch.cuda.Event(), torch.cuda.Event()),
            torch.cuda.Event(),
        )
        i2s_initial = cache.item_to_slot.clone()

        # 1. Eager 2-stream overlap on prefill (M=64, 4 waves) and decode (M=1, 3 misses).
        for m_rows, ids_in in (
            (
                64,
                torch.stack(
                    [torch.randperm(num_experts, generator=cpu_gen)[:4] for _ in range(64)]
                ).to(device=dev, dtype=torch.int32),
            ),
            (1, torch.tensor([[res_ids[0], 4, 5, 16]], device=dev, dtype=torch.int32)),
        ):
            x_in = torch.randn((m_rows, hidden), device=dev, dtype=torch.bfloat16, generator=gen)
            w_in = torch.softmax(
                torch.randn((m_rows, 4), device=dev, dtype=torch.float32, generator=gen), dim=-1
            ).to(torch.bfloat16)
            out_in = torch.empty_like(x_in)
            _run_ping_pong_moe_waves(
                x=x_in,
                topk_ids=ids_in,
                topk_w=w_in,
                out=out_in,
                weights=(gu_cached, dn_cached),
                cache=cache,
                fixed_waves=fixed_waves,
                copy_stream=copy_stream,
                wave_maps=wave_maps,
                events=events,
            )
            torch.cuda.synchronize()
            exp = _oracle_trellis_wave_sum(
                x=x_in,
                topk_ids=ids_in,
                topk_w=w_in,
                gu_full=gu_full,
                dn_full=dn_full,
                res_ids=res_ids,
                num_experts=num_experts,
                half=half,
                fixed_waves=fixed_waves,
            )
            assert torch.equal(out_in, exp)
            torch.testing.assert_close(
                out_in, moe_ffn(x_in, gu_full, dn_full, ids_in, w_in), rtol=2e-2, atol=2e-2
            )
            assert torch.equal(cache.item_to_slot, i2s_initial)
            assert torch.all(cache.directory_tensors()[3] == -1)

        # 2. Fixed-wave multi-stream CUDA/HIP Graph capture and replay (0, partial, & full misses).
        x_buf = torch.randn((16, hidden), device=dev, dtype=torch.bfloat16, generator=gen)
        ids_buf = torch.stack(
            [torch.randperm(num_experts, generator=cpu_gen)[:4] for _ in range(16)]
        ).to(device=dev, dtype=torch.int32)
        w_buf = torch.softmax(
            torch.randn((16, 4), device=dev, dtype=torch.float32, generator=gen), dim=-1
        ).to(torch.bfloat16)
        out_buf = torch.empty_like(x_buf)

        _run_ping_pong_moe_waves(
            x=x_buf,
            topk_ids=ids_buf,
            topk_w=w_buf,
            out=out_buf,
            weights=(gu_cached, dn_cached),
            cache=cache,
            fixed_waves=fixed_waves,
            copy_stream=copy_stream,
            wave_maps=wave_maps,
            events=events,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run_ping_pong_moe_waves(
                x=x_buf,
                topk_ids=ids_buf,
                topk_w=w_buf,
                out=out_buf,
                weights=(gu_cached, dn_cached),
                cache=cache,
                fixed_waves=fixed_waves,
                copy_stream=copy_stream,
                wave_maps=wave_maps,
                events=events,
            )
        torch.cuda.synchronize()

        cases = (
            torch.tensor(res_ids[:4], dtype=torch.int32).repeat(16, 1),
            torch.tensor([res_ids[0], 4, 5, 16], dtype=torch.int32).repeat(16, 1),
            torch.stack([torch.randperm(num_experts, generator=cpu_gen)[:4] for _ in range(16)]).to(
                torch.int32
            ),
        )
        # Continuous-batching transitions: interleave cache_fetch_() (populating persistent
        # scratch) before each captured 2-stream Wave 0 || Stage 0 graph replay without calling
        # clear_scratch_(); cache_plan_waves_ clears stale scratch in-kernel so Wave 0 stays
        # strictly resident-only and never races with Stage 0.
        stale_fetch_ids = torch.tensor([4, 5, 16, 17, 18, 19], dtype=torch.int32, device=dev)
        for case_ids in cases:
            cache_fetch_(stale_fetch_ids, cache, promote=False)
            assert torch.any(cache.directory_tensors()[3] >= 0)
            assert torch.any(cache.item_to_slot >= cache.num_resident)
            ids_buf.copy_(case_ids)
            graph.replay()
            torch.cuda.synchronize()
            exp = _oracle_trellis_wave_sum(
                x=x_buf,
                topk_ids=ids_buf,
                topk_w=w_buf,
                gu_full=gu_full,
                dn_full=dn_full,
                res_ids=res_ids,
                num_experts=num_experts,
                half=half,
                fixed_waves=fixed_waves,
            )
            assert torch.equal(out_buf, exp)
            assert torch.equal(cache.item_to_slot, i2s_initial)
            assert torch.all(cache.directory_tensors()[3] == -1)


@pytest.mark.gpu
@_GPU
def test_gpu_two_bucket_caches_compose_waves() -> None:
    """Two bucketed SlotCaches sharing item_to_slot stream independent waves cleanly."""
    dev = torch.device("cuda:0")
    num_items = 16
    gen = torch.Generator(device="cpu").manual_seed(950)
    truth_s = torch.randint(0, 256, (8, 256), dtype=torch.uint8, generator=gen)
    truth_l = torch.randint(0, 256, (8, 512), dtype=torch.uint8, generator=gen)

    shared_i2s = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
    h_s = torch.zeros((6, 256), dtype=torch.uint8, pin_memory=True)
    d_s = torch.zeros((4, 256), dtype=torch.uint8, device=dev)
    d_s[:2].copy_(truth_s[:2])
    h_s.copy_(truth_s[2:])
    h_l = torch.zeros((6, 512), dtype=torch.uint8, pin_memory=True)
    d_l = torch.zeros((4, 512), dtype=torch.uint8, device=dev)
    d_l[:2].copy_(truth_l[:2])
    h_l.copy_(truth_l[2:])

    c_small = SlotCache.empty(
        slabs=(TieredSlab(host=h_s, device=d_s),),
        num_items=num_items,
        num_resident=2,
        num_scratch=2,
        slot_base=0,
        item_to_slot=shared_i2s,
        initial_resident_items=[0, 1],
        initial_host_items=[2, 3, 4, 5, 6, 7],
    )
    c_large = SlotCache.empty(
        slabs=(TieredSlab(host=h_l, device=d_l),),
        num_items=num_items,
        num_resident=2,
        num_scratch=2,
        slot_base=4,
        item_to_slot=shared_i2s,
        initial_resident_items=[8, 9],
        initial_host_items=[10, 11, 12, 13, 14, 15],
    )
    with torch.inference_mode():
        # Populate scratch in both buckets on the shared item_to_slot table; clearing in c_small
        # via cache_plan_waves_ must leave c_large's scratch and resident mappings untouched.
        cache_fetch_(torch.tensor([2, 3], dtype=torch.int32, device=dev), c_small, promote=False)
        cache_fetch_(torch.tensor([10, 11], dtype=torch.int32, device=dev), c_large, promote=False)
        assert torch.all(c_small.directory_tensors()[3] >= 0)
        assert torch.all(c_large.directory_tensors()[3] >= 0)
        large_scr_slots = shared_i2s[10:12].clone()
        assert torch.all(large_scr_slots >= 6)

        req_all = torch.arange(num_items, dtype=torch.int32, device=dev)
        p_s = cache_plan_waves_(req_all, c_small, update_stats=True)
        assert torch.all(c_small.directory_tensors()[3] == -1)
        assert torch.all(shared_i2s[2:4] == -1)
        assert torch.equal(shared_i2s[10:12], large_scr_slots)
        assert torch.all(c_large.directory_tensors()[3] >= 0)

        p_l = cache_plan_waves_(req_all, c_large, update_stats=True)
        assert torch.all(c_large.directory_tensors()[3] == -1)
        assert torch.all(shared_i2s[10:12] == -1)
        assert int(p_s.num_misses.item()) == 6
        assert int(p_l.num_misses.item()) == 6
        exp_large_res = torch.tensor([4, 5], dtype=torch.int32, device=dev)
        exp_small_res = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        for w in range(3):
            wm = cache_stage_wave_(p_s, c_small, w)
            assert int((wm >= 2).sum().item()) == 2
            assert torch.equal(shared_i2s[8:10], exp_large_res)
        for w in range(3):
            wm = cache_stage_wave_(p_l, c_large, w)
            assert int((wm >= 6).sum().item()) == 2
            assert torch.equal(shared_i2s[0:2], exp_small_res)


@pytest.mark.gpu
@_GPU
def test_gpu_shared_cross_layer_scratch_arena() -> None:
    """Two sequential layers share one global 1-D scratch region via device_offsets."""
    dev = torch.device("cuda:0")
    slot_b = 256
    gen = torch.Generator(device="cpu").manual_seed(951)
    global_dev = torch.zeros((6 * slot_b,), dtype=torch.uint8, device=dev)
    l0_truth = torch.randint(0, 256, (6, slot_b), dtype=torch.uint8, generator=gen)
    l1_truth = torch.randint(0, 256, (6, slot_b), dtype=torch.uint8, generator=gen)
    h0 = torch.zeros((4 * slot_b,), dtype=torch.uint8, pin_memory=True)
    h1 = torch.zeros((4 * slot_b,), dtype=torch.uint8, pin_memory=True)
    for i in range(2):
        global_dev[i * slot_b : (i + 1) * slot_b].copy_(l0_truth[i])
        global_dev[(2 + i) * slot_b : (3 + i) * slot_b].copy_(l1_truth[i])
    for i in range(4):
        h0[i * slot_b : (i + 1) * slot_b].copy_(l0_truth[2 + i])
        h1[i * slot_b : (i + 1) * slot_b].copy_(l1_truth[2 + i])
    h_off = torch.arange(4, dtype=torch.int64, device=dev) * slot_b
    d_off_0 = torch.tensor([0, 1, 4, 5], dtype=torch.int64, device=dev) * slot_b
    d_off_1 = torch.tensor([2, 3, 4, 5], dtype=torch.int64, device=dev) * slot_b

    layer0 = SlotCache.empty(
        slabs=(
            TieredSlab(
                host=h0,
                device=global_dev,
                host_offsets=h_off,
                device_offsets=d_off_0,
                slot_bytes=slot_b,
            ),
        ),
        num_items=6,
        num_resident=2,
        num_scratch=2,
        initial_resident_items=[0, 1],
        initial_host_items=[2, 3, 4, 5],
    )
    layer1 = SlotCache.empty(
        slabs=(
            TieredSlab(
                host=h1,
                device=global_dev,
                host_offsets=h_off,
                device_offsets=d_off_1,
                slot_bytes=slot_b,
            ),
        ),
        num_items=6,
        num_resident=2,
        num_scratch=2,
        initial_resident_items=[0, 1],
        initial_host_items=[2, 3, 4, 5],
    )
    with torch.inference_mode():
        req6 = torch.arange(6, dtype=torch.int32, device=dev)
        p0 = cache_plan_waves_(req6, layer0)
        cache_stage_wave_(p0, layer0, 0)
        assert torch.equal(global_dev[4 * slot_b : 5 * slot_b].cpu(), l0_truth[2])
        layer0.clear_scratch_()
        p1 = cache_plan_waves_(req6, layer1)
        cache_stage_wave_(p1, layer1, 0)
        assert torch.equal(global_dev[4 * slot_b : 5 * slot_b].cpu(), l1_truth[2])
        assert torch.equal(global_dev[0:slot_b].cpu(), l0_truth[0])
        assert int(layer0.item_to_slot[2].item()) == -1


@pytest.mark.gpu
@_GPU
def test_gpu_waves_and_multitier_opcheck() -> None:
    """Verify torch.library.opcheck on multi-tier EWMA fetch/rebalance and wave ops."""
    dev = torch.device("cuda:0")
    gpu_c, _, _, _, _, _, _ = _make_multitier_pair(
        tier_res=(3, 3),
        tier_host=(6, 6),
        tier_bs_bytes=(256, 512),
        num_scratch=3,
        meta_bytes=64,
        guard_bytes=32,
        device=dev,
        seed=990,
    )
    opcheck_utils = ("test_schema", "test_autograd_registration", "test_faketensor")
    with torch.inference_mode():
        req_op = torch.tensor([[0, 3, 12, 13]], dtype=torch.int32, device=dev)
        i2s, i2h, s2i, scr, ewma, hits, step, ewma_state = gpu_c.directory_tensors()
        hosts = [s.host for s in gpu_c.slabs]
        devs = [s.device for s in gpu_c.slabs]
        h_offs = [s.host_offsets for s in gpu_c.slabs]
        d_offs = [s.device_offsets for s in gpu_c.slabs]
        sbytes = [s.resolved_slot_bytes for s in gpu_c.slabs]
        tbytes = [s._tier_bytes_gpu for s in gpu_c.slabs]

        res_fetch = torch.library.opcheck(
            torch.ops.piper_kernels.cache_ewma_fetch_,
            (
                req_op,
                hosts,
                devs,
                h_offs,
                d_offs,
                sbytes,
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
                tbytes,
                gpu_c._tier_table,
            ),
            test_utils=opcheck_utils,
        )
        assert set(res_fetch.values()) == {"SUCCESS"}

        res_rebal = torch.library.opcheck(
            torch.ops.piper_kernels.cache_ewma_rebalance_,
            (
                hosts,
                devs,
                h_offs,
                d_offs,
                sbytes,
                i2s,
                i2h,
                s2i,
                scr,
                ewma,
                hits,
                step,
                ewma_state,
                0,
                2,
                1.0,
                True,
                tbytes,
                gpu_c._tier_table,
            ),
            test_utils=opcheck_utils,
        )
        assert set(res_rebal.values()) == {"SUCCESS"}

        for upd_flag in (True, False):
            res_plan = torch.library.opcheck(
                torch.ops.piper_kernels.cache_plan_waves_,
                (
                    req_op,
                    i2s,
                    i2h,
                    scr,
                    ewma,
                    hits,
                    step,
                    ewma_state,
                    gpu_c.num_resident,
                    gpu_c.num_host_slots,
                    gpu_c.slot_base,
                    upd_flag,
                    0.99,
                ),
                test_utils=opcheck_utils,
            )
            assert set(res_plan.values()) == {"SUCCESS"}

        plan_op = cache_plan_waves_(req_op, gpu_c, update_stats=False)
        wm_op = torch.empty((gpu_c.num_items,), dtype=torch.int32, device=dev)
        res_stage = torch.library.opcheck(
            torch.ops.piper_kernels.cache_stage_wave_,
            (
                plan_op.miss_items,
                plan_op.num_misses,
                hosts,
                devs,
                h_offs,
                d_offs,
                sbytes,
                i2s,
                i2h,
                scr,
                wm_op,
                gpu_c.num_resident,
                0,
                0,
                tbytes,
                gpu_c._tier_table,
            ),
            test_utils=opcheck_utils,
        )
        assert set(res_stage.values()) == {"SUCCESS"}

        gpu_c_db, _, _, _, _, _, _ = _make_multitier_pair(
            tier_res=(3, 3),
            tier_host=(6, 6),
            tier_bs_bytes=(256, 512),
            num_scratch=4,
            meta_bytes=64,
            guard_bytes=32,
            device=dev,
            seed=996,
        )
        plan_db = cache_plan_waves_(req_op, gpu_c_db, update_stats=False)
        wm_db = torch.empty((gpu_c_db.num_items,), dtype=torch.int32, device=dev)
        db_i2s, db_i2h, _, db_scr, _, _, _, _ = gpu_c_db.directory_tensors()
        res_stage_db = torch.library.opcheck(
            torch.ops.piper_kernels.cache_stage_wave_,
            (
                plan_db.miss_items,
                plan_db.num_misses,
                [s.host for s in gpu_c_db.slabs],
                [s.device for s in gpu_c_db.slabs],
                [s.host_offsets for s in gpu_c_db.slabs],
                [s.device_offsets for s in gpu_c_db.slabs],
                [s.resolved_slot_bytes for s in gpu_c_db.slabs],
                db_i2s,
                db_i2h,
                db_scr,
                wm_db,
                gpu_c_db.num_resident,
                0,
                1,
                [s._tier_bytes_gpu for s in gpu_c_db.slabs],
                gpu_c_db._tier_table,
                True,
            ),
            test_utils=opcheck_utils,
        )
        assert set(res_stage_db.values()) == {"SUCCESS"}


@pytest.mark.gpu
@_GPU
def test_gpu_waves_and_multitier_compile_and_graph() -> None:
    """Verify fullgraph dynamic torch.compile and CUDA/HIP Graph capture/replay."""
    dev = torch.device("cuda:0")
    g_comp, r_comp, _, _, _, _, _ = _make_multitier_pair(
        tier_res=(3, 3),
        tier_host=(6, 6),
        tier_bs_bytes=(256, 512),
        num_scratch=3,
        meta_bytes=64,
        guard_bytes=32,
        device=dev,
        seed=991,
    )
    with torch.inference_mode():

        @torch.compile(fullgraph=True, dynamic=True)
        def _compiled_step(
            req_dec: torch.Tensor, req_pre: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            s_dec = cache_fetch_(req_dec, g_comp, promote=True, max_promote=2, decay=0.95)
            plan = cache_plan_waves_(req_pre, g_comp, update_stats=True, decay=0.95)
            w0 = cache_stage_wave_(plan, g_comp, 0)
            cache_stage_wave_(plan, g_comp, 1)
            return s_dec, w0

        for n_rows in (4, 8):
            r_dec = torch.tensor([[0, 3, 12]], dtype=torch.int32, device=dev)
            r_pre = (
                torch.arange(n_rows * 2, dtype=torch.int32, device=dev)
                .remainder(18)
                .view(n_rows, 2)
            )
            s_g, w0_g = _compiled_step(r_dec, r_pre)
            s_r = cache_fetch_reference_(r_dec, r_comp, promote=True, max_promote=2, decay=0.95)
            p_r = cache_plan_waves_reference_(r_pre, r_comp, update_stats=True, decay=0.95)
            w0_r = cache_stage_wave_reference_(p_r, r_comp, 0)
            cache_stage_wave_reference_(p_r, r_comp, 1)
            assert torch.equal(s_g, s_r)
            assert torch.equal(w0_g, w0_r)
            _assert_multitier_caches_equal(g_comp, r_comp)

        g_gr, r_gr, _, _, _, _, _ = _make_multitier_pair(
            tier_res=(3, 3),
            tier_host=(6, 6),
            tier_bs_bytes=(256, 512),
            num_scratch=3,
            meta_bytes=64,
            guard_bytes=32,
            device=dev,
            seed=992,
        )
        req_buf = torch.tensor([[3, 4, 12, 13, 14, 15]], dtype=torch.int32, device=dev)
        wave_buf = torch.empty((g_gr.num_items,), dtype=torch.int32, device=dev)
        warmup_p = cache_plan_waves_(req_buf, g_gr, update_stats=False)
        cache_stage_wave_(warmup_p, g_gr, 0, out=wave_buf)
        cache_fetch_(req_buf[:, :3], g_gr, promote=False)
        ref_wp = cache_plan_waves_reference_(req_buf, r_gr, update_stats=False)
        cache_stage_wave_reference_(ref_wp, r_gr, 0)
        cache_fetch_reference_(req_buf[:, :3], r_gr, promote=False)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gp = cache_plan_waves_(req_buf, g_gr, update_stats=True, decay=0.95)
            cache_stage_wave_(gp, g_gr, 0, out=wave_buf)
            cache_stage_wave_(gp, g_gr, 1, out=wave_buf)
        torch.cuda.synchronize()

        for step_ids in ([3, 5, 12, 14, 16, 17], [4, 6, 13, 15, 16, 17]):
            req_buf.copy_(torch.tensor([step_ids], dtype=torch.int32, device=dev))
            graph.replay()
            rp = cache_plan_waves_reference_(req_buf, r_gr, update_stats=True, decay=0.95)
            cache_stage_wave_reference_(rp, r_gr, 0)
            exp_w = cache_stage_wave_reference_(rp, r_gr, 1)
            assert torch.equal(wave_buf, exp_w)
            _assert_multitier_caches_equal(g_gr, r_gr)


@pytest.mark.gpu
@_GPU
def test_gpu_double_buffered_waves_compile() -> None:
    """Verify fullgraph dynamic torch.compile parity with ping-pong double_buffer=True."""
    dev = torch.device("cuda:0")
    g_db, r_db, _, _, _, _, _ = _make_multitier_pair(
        tier_res=(3, 3),
        tier_host=(6, 6),
        tier_bs_bytes=(256, 512),
        num_scratch=4,
        meta_bytes=64,
        guard_bytes=32,
        device=dev,
        seed=993,
    )
    with torch.inference_mode():

        @torch.compile(fullgraph=True, dynamic=True)
        def _compiled_db_waves(req_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            plan = cache_plan_waves_(req_pre, g_db, update_stats=True, decay=0.95)
            w0 = cache_stage_wave_(plan, g_db, 0, double_buffer=True)
            w1 = cache_stage_wave_(plan, g_db, 1, double_buffer=True)
            return w0, w1

        for n_rows in (2, 4, 12):
            r_pre = (
                torch.arange(n_rows * 2, dtype=torch.int32, device=dev)
                .remainder(18)
                .view(n_rows, 2)
            )
            w0_g, w1_g = _compiled_db_waves(r_pre)
            p_r = cache_plan_waves_reference_(r_pre, r_db, update_stats=True, decay=0.95)
            w0_r = cache_stage_wave_reference_(p_r, r_db, 0, double_buffer=True)
            w1_r = cache_stage_wave_reference_(p_r, r_db, 1, double_buffer=True)
            assert torch.equal(w0_g, w0_r)
            assert torch.equal(w1_g, w1_r)
            _assert_multitier_caches_equal(g_db, r_db)


@pytest.mark.gpu
@_GPU
def test_gpu_plan_waves_all_regimes_and_renorm() -> None:
    """Verify O(K) cache_plan_waves_ across all BLOCK_Q regimes, multi-tile, and EWMA renorm."""
    import struct  # noqa: PLC0415

    dev = torch.device("cuda:0")
    gpu_c, ref_c, _, _, _, _, _ = _make_multitier_pair(
        tier_res=(4, 4),
        tier_host=(12, 10),
        tier_bs_bytes=(256, 512),
        num_scratch=4,
        meta_bytes=64,
        guard_bytes=32,
        device=dev,
        seed=997,
    )
    gen = torch.Generator(device="cpu").manual_seed(998)
    with torch.inference_mode():
        regimes = (
            (
                torch.tensor([[0, 1, 2, 3, 16, 17, 18, 19]], dtype=torch.int32, device=dev),
                True,
                0.99,
            ),
            (
                torch.tensor([[0, 4, 4, 20, -1, 999, 5, 21]], dtype=torch.int32, device=dev),
                True,
                0.95,
            ),
            (torch.randint(-2, 34, (6, 8), dtype=torch.int64, generator=gen).to(dev), False, 0.99),
            (
                torch.randint(-2, 34, (32, 10), dtype=torch.int32, generator=gen).to(dev)[:, ::2],
                True,
                1.0,
            ),
            # Multi-tile (>512) with 0 misses exercises lazy seen_miss skip, then misses after.
            (
                torch.tensor([0, 1, 2, 3, 16, 17, 18, 19], dtype=torch.int32, device=dev).repeat(
                    128, 1
                ),
                True,
                0.99,
            ),
            (torch.randint(-2, 34, (128, 8), dtype=torch.int64, generator=gen).to(dev), True, 0.95),
        )
        for req, upd, decay in regimes:
            p_g = cache_plan_waves_(req, gpu_c, update_stats=upd, decay=decay)
            p_r = cache_plan_waves_reference_(req, ref_c, update_stats=upd, decay=decay)
            assert p_g.miss_items.shape == (min(req.numel(), gpu_c.num_items),)
            assert torch.equal(p_g.miss_items, p_r.miss_items)
            assert torch.equal(p_g.num_misses, p_r.num_misses)
            _assert_multitier_caches_equal(gpu_c, ref_c)

        big_bits = int(struct.unpack("<q", struct.pack("<d", float(1 << 25)))[0])
        gpu_c.directory_tensors()[7][:1].fill_(big_bits)
        ref_c.directory_tensors()[7][:1].fill_(big_bits)
        req_rn = torch.tensor([[0, 4, 5, 20, 21, 22]], dtype=torch.int32, device=dev)
        p_g = cache_plan_waves_(req_rn, gpu_c, update_stats=True, decay=0.9)
        p_r = cache_plan_waves_reference_(req_rn, ref_c, update_stats=True, decay=0.9)
        assert torch.equal(p_g.miss_items, p_r.miss_items)
        assert torch.equal(p_g.num_misses, p_r.num_misses)
        _assert_multitier_caches_equal(gpu_c, ref_c)


@pytest.mark.gpu
@_GPU
def test_gpu_plan_waves_global_bank_single_launch_and_graph() -> None:
    """Verify 1-launch slot_cache_plan_waves_kernel dispatch and Graph replay on N=10,240 bank."""
    dev = torch.device("cuda:0")
    n_global, n_res_g, n_scr_g = 10240, 1024, 16
    n_host_g = n_global - n_res_g
    h_g = torch.zeros((n_host_g, 16), dtype=torch.uint8, pin_memory=True)
    d_g = torch.zeros((n_res_g + n_scr_g, 16), dtype=torch.uint8, device=dev)
    global_c = SlotCache.empty(
        slabs=(TieredSlab(host=h_g, device=d_g),),
        num_items=n_global,
        num_resident=n_res_g,
        num_scratch=n_scr_g,
        initial_resident_items=list(range(n_res_g)),
        initial_host_items=list(range(n_res_g, n_global)),
    )
    req_m1 = torch.tensor([[0, 1, 2, 1024, 5000, 10239, 5000, 3]], dtype=torch.int32, device=dev)
    with torch.inference_mode():
        cache_fetch_(
            torch.tensor([1024, 5000], dtype=torch.int32, device=dev), global_c, promote=False
        )
        assert torch.any(global_c.directory_tensors()[3] >= 0)
        with capture_triton_launches() as launched:
            p_m1 = cache_plan_waves_(req_m1, global_c, update_stats=True, decay=0.99)
            torch.cuda.synchronize()
        assert launched == ["slot_cache_plan_waves_kernel"]
        assert torch.all(global_c.directory_tensors()[3] == -1)
        assert p_m1.miss_items.shape == (8,)
        assert int(p_m1.num_misses.item()) == 3
        assert p_m1.miss_items.cpu().tolist() == [1024, 5000, 10239, -1, -1, -1, -1, -1]

        req_buf = req_m1.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gp = cache_plan_waves_(req_buf, global_c, update_stats=True, decay=0.99)
        torch.cuda.synchronize()
        cache_fetch_(
            torch.tensor([2000, 3000], dtype=torch.int32, device=dev), global_c, promote=False
        )
        assert torch.any(global_c.directory_tensors()[3] >= 0)
        req_buf.copy_(torch.tensor([[10, 20, 30, 40, 2000, 3000, 4000, 5000]], dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.all(global_c.directory_tensors()[3] == -1)
        assert int(gp.num_misses.item()) == 4
        assert gp.miss_items.cpu().tolist() == [2000, 3000, 4000, 5000, -1, -1, -1, -1]


@pytest.mark.gpu
@_GPU
def test_gpu_compiled_multitier_constructors_initialize_tier_metadata() -> None:
    """Constructing TieredSlab/SlotCache inside torch.compile initializes tier metadata."""
    dev = torch.device("cuda:0")
    g_src, r_src, meta_truth, bs_truth, item_tier, h_guards, d_guards = _make_multitier_pair(
        tier_res=(2, 2),
        tier_host=(4, 4),
        tier_bs_bytes=(256, 512),
        num_scratch=2,
        meta_bytes=64,
        guard_bytes=32,
        device=dev,
        seed=995,
    )
    meta_s, bs_s = g_src.slabs
    assert bs_s.host_offsets is not None
    assert bs_s.device_offsets is not None
    dir_names = (
        "item_to_slot",
        "item_to_host",
        "slot_to_item",
        "scratch_items",
        "ewma",
        "hit_count",
        "step",
        "ewma_state",
    )
    dirs = dict(zip(dir_names, g_src.directory_tensors(), strict=True))

    with torch.inference_mode():

        @torch.compile(fullgraph=True, dynamic=True)
        def _compiled_from_tensors(
            req: torch.Tensor,
            t_dirs: dict[str, torch.Tensor],
            slabs_t: tuple[torch.Tensor, ...],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            hm, dm, hb, db, ho, do = slabs_t
            s0 = TieredSlab(host=hm, device=dm)
            s1 = TieredSlab(
                host=hb, device=db, host_offsets=ho, device_offsets=do, tier_slot_bytes=(256, 512)
            )
            c = SlotCache.from_tensors(
                slabs=(s0, s1),
                tensors=t_dirs,
                num_items=12,
                num_resident=4,
                num_scratch=2,
                tier_resident_counts=(2, 2),
                tier_host_counts=(4, 4),
            )
            out = cache_fetch_(req, c, promote=True, max_promote=2, decay=0.95, hysteresis=1.0)
            cache_rebalance_(c, max_swaps=2, hysteresis=1.0)
            assert c._tier_table is not None
            assert s1._tier_bytes_gpu is not None
            return out, c._tier_table, s1._tier_bytes_gpu

        @torch.compile(fullgraph=True, dynamic=True)
        def _compiled_empty(
            req: torch.Tensor,
            slabs_t: tuple[torch.Tensor, ...],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            hm, dm, hb, db, ho, do = slabs_t
            s0 = TieredSlab(host=hm, device=dm)
            s1 = TieredSlab(
                host=hb, device=db, host_offsets=ho, device_offsets=do, tier_slot_bytes=(256, 512)
            )
            c = SlotCache.empty(
                slabs=(s0, s1),
                num_items=12,
                num_resident=4,
                num_scratch=2,
                initial_resident_items=[0, 1, 6, 7],
                initial_host_items=[2, 3, 4, 5, 8, 9, 10, 11],
                tier_resident_counts=(2, 2),
                tier_host_counts=(4, 4),
            )
            out = cache_fetch_(req, c, promote=True, max_promote=2, decay=0.95, hysteresis=1.0)
            assert c._tier_table is not None
            assert s1._tier_bytes_gpu is not None
            return out, c._tier_table, s1._tier_bytes_gpu

        exp_table = torch.tensor([[0, 4], [4, 8], [0, 2], [2, 4]], dtype=torch.int32, device=dev)
        exp_bytes = torch.tensor([256, 512], dtype=torch.int32, device=dev)
        slabs_t = (
            meta_s.host,
            meta_s.device,
            bs_s.host,
            bs_s.device,
            bs_s.host_offsets,
            bs_s.device_offsets,
        )

        for req_list in ([2, 3, 8], [4, 9, 10, 11]):
            req = torch.tensor([req_list], dtype=torch.int32, device=dev)
            out_g, tt, tb = _compiled_from_tensors(req, dirs, slabs_t)
            out_r = cache_fetch_reference_(
                req, r_src, promote=True, max_promote=2, decay=0.95, hysteresis=1.0
            )
            cache_rebalance_reference_(r_src, max_swaps=2, hysteresis=1.0)
            assert torch.equal(tt, exp_table)
            assert torch.equal(tb, exp_bytes)
            assert torch.equal(out_g, out_r)
            _assert_multitier_caches_equal(g_src, r_src)
            _assert_multitier_invariants(
                g_src,
                meta_truth=meta_truth,
                bs_truth=bs_truth,
                item_tier=item_tier,
                h_guards=h_guards,
                d_guards=d_guards,
            )

        g_emp, r_emp, _, _, _, _, _ = _make_multitier_pair(
            tier_res=(2, 2),
            tier_host=(4, 4),
            tier_bs_bytes=(256, 512),
            num_scratch=2,
            meta_bytes=64,
            guard_bytes=32,
            device=dev,
            seed=996,
        )
        em0, em1 = g_emp.slabs
        assert em1.host_offsets is not None
        assert em1.device_offsets is not None
        req_emp = torch.tensor([[2, 8]], dtype=torch.int32, device=dev)
        out_e, tt_e, tb_e = _compiled_empty(
            req_emp,
            (em0.host, em0.device, em1.host, em1.device, em1.host_offsets, em1.device_offsets),
        )
        out_er = cache_fetch_reference_(
            req_emp, r_emp, promote=True, max_promote=2, decay=0.95, hysteresis=1.0
        )
        assert torch.equal(tt_e, exp_table)
        assert torch.equal(tb_e, exp_bytes)
        assert torch.equal(out_e, out_er)
        assert torch.equal(em0.device, r_emp.slabs[0].device)
        assert torch.equal(em1.device, r_emp.slabs[1].device)
