"""Unit, parity, compile, and CUDA Graph tests for host-less S3-FIFO ``SlotDirectory`` ops."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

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
from piper_kernels.cache._slot_cache.validation import S3_FIFO_META_LEN, s3_fifo_ring_layout

type _T = torch.Tensor
type _D = SlotDirectory

_GPU = pytest.mark.skipif(
    not (sm80_plus_available() or rdna4_available()),
    reason="requires NVIDIA SM80+ or AMD RDNA4 (gfx1200/gfx1201) GPU",
)


def _i32(vals: Sequence[int], dev: torch.device | str) -> _T:
    return torch.tensor(vals, dtype=torch.int32, device=dev)


def _i64(vals: Sequence[int], dev: torch.device | str) -> _T:
    return torch.tensor(vals, dtype=torch.int64, device=dev)


def _rng(lo: int, hi: int, dev: torch.device | str = "cpu") -> _T:
    return torch.arange(lo, hi, dtype=torch.int32, device=dev)


def _pair(
    items: int, res: int, scr: int, prepop: bool, dev: torch.device, *, base: int = 0
) -> tuple[_D, _D]:
    init = list(range(res)) if prepop else None
    kw: dict[str, Any] = {
        "num_items": items,
        "num_resident": res,
        "num_scratch": scr,
        "policy": "s3_fifo",
        "device": dev,
        "slot_base": base,
        "initial_resident_items": init,
    }
    return SlotDirectory.empty(**kw), SlotDirectory.empty(**kw)


def _req(t: _T | None) -> _T:
    assert t is not None
    return t


def _state(d: _D) -> _T:
    return d.directory_tensors()[4]


def _assert_s3_eq(a: _D, b: _D) -> None:
    for t_a, t_b in zip(a.directory_tensors(), b.directory_tensors(), strict=True):
        assert torch.equal(t_a, t_b)


def _assert_plan_eq(a: ExchangePlan, b: ExchangePlan) -> None:
    assert torch.equal(a.num_ops, b.num_ops)
    for field in ("slot_ids", "fetch_items", "evict_items", "src_indices", "dst_slots"):
        va, vb = getattr(a, field), getattr(b, field)
        if va is None:
            assert vb is None, f"field {field} mismatch: None vs Tensor"
        else:
            assert vb is not None, f"field {field} mismatch: Tensor vs None"
            assert torch.equal(va, vb), f"field {field} mismatch"


def _verify_invariants(d: _D) -> None:
    i2s, s2i = d.item_to_slot.cpu().tolist(), d.slot_to_item.cpu().tolist()
    scr, meta = d.directory_tensors()[2].cpu().tolist(), _state(d)[:11].cpu().tolist()
    s_len, m_len, free_top, scr_used = meta[2], meta[5], meta[9], meta[10]
    assert s_len + m_len + free_top == d.num_resident
    assert 0 <= scr_used <= d.num_scratch
    assert all(x >= 0 for x in scr[:scr_used])
    assert all(x == -1 for x in scr[scr_used:])
    for local_s, occ in enumerate(s2i):
        if occ >= 0:
            assert i2s[occ] == d.slot_base + local_s
    for s_idx, occ in enumerate(scr[:scr_used]):
        assert i2s[occ] == d.slot_base + d.num_resident + s_idx


def _fp(
    req: _T, gd: _D, rd: _D, *, st: bool = True, inv: bool = False, ev: bool = False, **kw: Any
) -> ExchangePlan:
    if ev:
        kw["record_evictions"] = True
    out = cache_plan_fetch_(req, gd, **kw)
    _assert_plan_eq(out, cache_plan_fetch_reference_(req, rd, **kw))
    if st:
        _assert_s3_eq(gd, rd)
    if inv:
        _verify_invariants(gd)
    return out


def _pp(ids: _T, gd: _D, rd: _D, *, st: bool = True, inv: bool = False, **kw: Any) -> ExchangePlan:
    out = cache_plan_put_(ids, gd, **kw)
    _assert_plan_eq(out, cache_plan_put_reference_(ids, rd, **kw))
    if st:
        _assert_s3_eq(gd, rd)
    if inv:
        _verify_invariants(gd)
    return out


# ---------------------------------------------------------------------------
# Pure-CPU / meta / FakeTensorMode contract & validation tests
# ---------------------------------------------------------------------------


def test_s3_fifo_storage_specs_meta_validation_and_fake_tracing() -> None:
    """Storage specs, meta validation, and FakeTensorMode tracing work on CPU without GPU probes."""
    for n_res, exp_rings in ((0, 0), (1, 2), (2, 5), (20, 58)):
        specs = slot_directory_storage_specs(
            num_items=32, num_resident=n_res, num_scratch=2, policy="s3_fifo"
        )
        assert (
            specs.tensors["s3_state"],
            specs.tensors["s3_flags"],
            specs.tensors["s3_stamp"],
        ) == (
            ((11 + exp_rings + 32,), torch.int32),
            ((32,), torch.uint8),
            ((n_res,), torch.int64),
        )

    def _mk(n: int = 16, r: int = 8, s: int = 2, dev: str = "meta", **kw: Any) -> _D:
        return SlotDirectory.empty(
            num_items=n, num_resident=r, num_scratch=s, policy="s3_fifo", device=dev, **kw
        )

    meta_d = _mk()
    fp_m = cache_plan_fetch_(
        torch.empty((2, 4), dtype=torch.int64, device="meta"), meta_d, record_evictions=True
    )
    pp_m = cache_plan_put_(torch.empty((3,), dtype=torch.int32, device="meta"), meta_d)
    for plan, slot_sh, fields, op_sh in (
        (fp_m, (2, 4), ("fetch_items", "dst_slots", "evict_items"), (8,)),
        (pp_m, (3,), ("src_indices", "dst_slots", "evict_items"), (3,)),
    ):
        assert (isinstance(plan, ExchangePlan), plan.num_ops.shape) == (True, (1,))
        assert (_req(plan.slot_ids).shape, _req(plan.slot_ids).dtype) == (slot_sh, torch.int32)
        assert tuple(_req(getattr(plan, f)).shape for f in fields) == (op_sh,) * 3

    with pytest.raises(ValueError, match="fit in signed int32"):
        _mk(8, 4, 0, slot_base=(1 << 31) - 3)
    s3_8 = _mk(8, 4, 2)
    ids4, m2 = (
        torch.empty((4,), dtype=torch.int32, device="meta"),
        torch.empty((2,), dtype=torch.int32, device="meta"),
    )
    with pytest.raises(ValueError, match=r"item_offset \+ item_count"):
        cache_plan_put_(ids4, s3_8, item_offset=6, item_count=4)
    with pytest.raises(ValueError, match="out_src_indices length"):
        cache_plan_put_(ids4, s3_8, out_src_indices=m2, out_dst_slots=m2, out_evict_items=m2)

    with FakeTensorMode():
        specs = slot_directory_storage_specs(
            num_items=16, num_resident=8, num_scratch=2, policy="s3_fifo"
        )
        ts = {
            k: torch.empty(sh, dtype=dt, device="cuda:0") for k, (sh, dt) in specs.tensors.items()
        }
        f_dir = SlotDirectory.from_tensors(
            tensors=ts, num_items=16, num_resident=8, num_scratch=2, policy="s3_fifo"
        )
        out_f = cache_plan_fetch_(
            torch.empty((4,), dtype=torch.int32, device="cuda:0"), f_dir, record_evictions=True
        )
        out_p = cache_plan_put_(torch.empty((2,), dtype=torch.int64, device="cuda:0"), f_dir)
        assert (_req(out_f.slot_ids).shape, _req(out_f.slot_ids).device.type) == ((4,), "cuda")
        assert out_f.evict_items is not None
        assert (_req(out_p.slot_ids).shape, _req(out_p.slot_ids).device.type) == ((2,), "cuda")
        empty_f = _mk(8192, 4096, 0, "cuda:0")
        empty_f.clear_scratch_()
        empty_f.reset_scores_()
        empty_f.reset_()
        assert _mk(dev="cuda:0", initial_resident_items=[0, 1, 2]).num_resident == 8
        with pytest.raises(ValueError, match="concrete tensor or Python sequence"):
            _mk(
                dev="cuda:0",
                initial_resident_items=torch.empty((4,), dtype=torch.int32, device="cuda:0"),
            )


# ---------------------------------------------------------------------------
# Live GPU parity, invariants, compile, and CUDA Graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize(
    ("prepop", "num_resident"),
    [(False, 0), (False, 1), (True, 1), (True, 2), (False, 12), (True, 12)],
)
def test_gpu_s3_fifo_plan_fetch_parity_and_invariants(prepop: bool, num_resident: int) -> None:
    """Bit-for-bit GPU vs reference parity across warmup/prepop, evictions, and edge capacities."""
    dev, n_items = torch.device("cuda:0"), 28
    gd, rd = _pair(n_items, num_resident, 4, prepop, dev)
    gen = torch.Generator(device="cpu").manual_seed(4242 + num_resident)
    for step in range(25):
        parts = [
            torch.randint(lo, hi, (2,), generator=gen)
            for lo, hi in ((0, 4), (4, 12), (12, n_items))
        ]
        req_cpu = torch.cat([*parts, torch.tensor([-1, n_items + 5], dtype=torch.int64)])
        req = req_cpu.to(device=dev, dtype=torch.int64 if step % 2 == 0 else torch.int32)
        _fp(
            req,
            gd,
            rd,
            inv=True,
            ev=(step % 2) == 0,
            promote=(step % 7) != 0,
            max_promote=None if step % 3 else 2,
        )


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_ghost_promotion_and_scan_resistance() -> None:
    """Verify S3-FIFO Small filters one-hit scans and Ghost promotes recurring blocks into Main."""
    dev = torch.device("cuda:0")
    gd, rd = _pair(64, 10, 2, False, dev)
    _fp(_rng(0, 10, dev), gd, rd, st=False)
    for _ in range(2):
        _fp(_rng(0, 9, dev), gd, rd, st=False)
    for scan_id in range(20, 40):
        assert int(
            _req(_fp(_i32([scan_id], dev), gd, rd, st=False, ev=True).evict_items)[0].item()
        ) not in range(9)
    _assert_s3_eq(gd, rd)
    assert (gd.item_to_slot[:9] >= 0).all()
    assert int(gd.item_to_slot[35].item()) == -1

    req35 = _i32([35], dev)
    assert int(_req(_fp(req35, gd, rd, st=False, ev=True).slot_ids)[0].item()) >= 0
    _fp(req35, gd, rd, st=False)
    for scan_id in range(40, 45):
        _fp(_i32([scan_id], dev), gd, rd, st=False)
    assert int(gd.item_to_slot[35].item()) >= 0
    _assert_s3_eq(gd, rd)
    _verify_invariants(gd)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_plan_put_parity_dedup_spills_and_subranges() -> None:
    """Test cache_plan_put_ parity: admit=True/False, dedup last-write-wins, victims, subranges."""
    dev = torch.device("cuda:0")
    gd, rd = _pair(48, 6, 2, False, dev)
    sub: dict[str, Any] = {"item_offset": 16, "item_count": 16}

    for lo, hi in ((0, 5), (5, 10)):
        _pp(
            torch.arange(lo, hi, dtype=torch.int64, device=dev), gd, rd, inv=True, admit=True, **sub
        )
    assert torch.all(gd.item_to_slot[:16] == -1)
    assert torch.all(gd.item_to_slot[32:] == -1)
    assert int(gd.item_to_slot[25].item()) >= 0

    ids2 = _i64([12, 12, 9, -1, 16, 1 << 32, -(1 << 32), 15], dev)
    pp2 = _pp(ids2, gd, rd, admit=False, **sub)
    src_i, dst_s, ev_i = _req(pp2.src_indices), _req(pp2.dst_slots), _req(pp2.evict_items)
    assert (int(pp2.num_ops.item()), src_i[:3].cpu().tolist()) == (3, [1, 2, 7])
    assert (int(dst_s[0].item()), int(ev_i[0].item()), int(ev_i[1].item())) == (-1, 28, -1)
    assert int(dst_s[1].item()) >= 0
    assert (int(dst_s[2].item()), int(ev_i[2].item())) == (-1, 31)
    for tail in (src_i[3:], dst_s[3:], ev_i[3:]):
        assert torch.all(tail == -1)

    fp = _fp(_i32([9, 12, 16, -1], dev), gd, rd, ev=True, **sub)
    assert (_req(fp.slot_ids)[2].item(), _req(fp.slot_ids)[3].item()) == (-1, -1)
    pp_empty = cache_plan_put_(torch.empty((0,), dtype=torch.int32, device=dev), gd)
    assert (_req(pp_empty.slot_ids).shape, int(pp_empty.num_ops.item())) == ((0,), 0)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_slot_base_aliasing_and_64k_scale() -> None:
    """Verify INT32_MAX slot_base, reset, aliasing guards, and 64K-item O(K) planning."""
    dev, int32_max = torch.device("cuda:0"), (1 << 31) - 1
    gd, rd = _pair(6, 2, 0, True, dev, base=int32_max - 1)
    _fp(_i64([0, 1, 2], dev), gd, rd, ev=True)
    _pp(_i64([1, 3], dev), gd, rd)
    gd.reset_scores_()
    assert int(gd.item_to_slot[1].item()) == int32_max
    gd.reset_()
    assert (gd.item_to_slot == -1).all()
    assert int(_state(gd)[9].item()) == 2

    al_d, _ = _pair(16, 4, 2, False, dev)
    ids, snap, z2 = (
        _i32([0, 1], dev),
        al_d.item_to_slot.clone(),
        torch.zeros((2,), dtype=torch.int32, device=dev),
    )
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_fetch_(ids, al_d, out_fetch_items=al_d.item_to_slot[:2], out_dst_slots=z2)
    with pytest.raises(ValueError, match="must not alias"):
        cache_plan_put_(
            ids,
            al_d,
            out_src_indices=z2,
            out_dst_slots=z2.clone(),
            out_evict_items=al_d.slot_to_item[:2],
        )
    assert torch.equal(al_d.item_to_slot, snap)

    kv = SlotDirectory.empty(
        num_items=65536, num_resident=2048, num_scratch=64, policy="s3_fifo", device=dev
    )
    ids_64k = _i64([0, 1024, 32768, 65535], dev)
    pp = cache_plan_put_(ids_64k, kv, admit=True)
    assert (_req(pp.slot_ids) >= 0).all()
    assert int(pp.num_ops.item()) == 4
    assert torch.all(_req(pp.evict_items) == -1)
    fp = cache_plan_fetch_(ids_64k, kv, record_evictions=True)
    assert torch.equal(_req(fp.slot_ids), _req(pp.slot_ids))
    assert int(fp.num_ops.item()) == 0


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_opcheck_compile_launches_and_compiled_reset() -> None:
    """Verify opcheck, Triton kernel launch names, and torch.compile fetch/put/reset."""
    dev = torch.device("cuda:0")
    gd, _ = _pair(16, 8, 2, False, dev)
    req, put_ids = _i32([0, 1, 2, 3], dev), _i32([4, 5], dev)
    oa, ob, oc = (torch.zeros((4,), dtype=torch.int32, device=dev) for _ in range(3))
    on, dt = torch.zeros((1,), dtype=torch.int32, device=dev), gd.directory_tensors()
    op_utils = ("test_schema", "test_autograd_registration", "test_faketensor")
    for ev_arg in (None, oc):
        torch.library.opcheck(
            torch.ops.piper_kernels.cache_plan_s3_fifo_fetch_.default,
            (req, *dt, oa, ob, ev_arg, on, 0, 0, 16, True, -1),
            test_utils=op_utils,
        )
    torch.library.opcheck(
        torch.ops.piper_kernels.cache_plan_s3_fifo_put_.default,
        (put_ids, *dt, oa[:2], ob[:2], oc[:2], on, 0, 0, 16, True),
        test_utils=op_utils,
    )

    with capture_triton_launches() as launched:
        cache_plan_put_(put_ids, gd)
        cache_plan_fetch_(_i64([0, 4, 7], dev), gd, record_evictions=True)
    assert launched == [
        "slot_cache_s3_fifo_plan_put_kernel",
        "slot_cache_s3_fifo_plan_fetch_kernel",
    ]

    rst_g, rst_r = _pair(32, 10, 2, True, dev)
    _fp(_i32([0, 1, 9, 10, 11], dev), rst_g, rst_r, ev=True)
    try:
        torch.compiler.reset()

        @torch.compile(fullgraph=True, dynamic=True)
        def step_fn(p_ids: _T, f_ids: _T) -> tuple[_T, _T]:
            pp = cache_plan_put_(p_ids, gd)
            fp = cache_plan_fetch_(f_ids, gd, record_evictions=True)
            _req(fp.evict_items)
            return _req(pp.evict_items), _req(fp.slot_ids)

        c_rst_scores = torch.compile(rst_g.reset_scores_, fullgraph=True, dynamic=True)
        c_rst = torch.compile(rst_g.reset_, fullgraph=True, dynamic=True)

        with torch.inference_mode():
            ev1, out1 = step_fn(put_ids, req)
            ev2, out2 = step_fn(_i32([6, 7, 8], dev), _i32([4, 6, 8], dev))
            assert (ev1.shape, out1.shape, ev2.shape, out2.shape) == ((2,), (4,), (3,), (3,))
            assert (out2 >= 0).all()

            c_rst_scores()
            rst_r.reset_scores_()
            _assert_s3_eq(rst_g, rst_r)
            c_rst()
            rst_r.reset_()
            _assert_s3_eq(rst_g, rst_r)
            assert int(_state(rst_g)[9].item()) == 10
            for item_id in range(12, 22):
                _fp(_i32([item_id], dev), rst_g, rst_r, st=False, ev=True)
            assert (rst_g.item_to_slot[12:22] >= 0).all()
            _assert_s3_eq(rst_g, rst_r)
            _verify_invariants(rst_g)
    finally:
        torch.compiler.reset()


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_cuda_graph_capture_and_replay_with_noop_commits() -> None:
    """Capture plan_put + plan_fetch into ONE CUDA/HIP Graph alternating [-1] and real commits."""
    dev = torch.device("cuda:0")
    gd, rd = _pair(32, 8, 2, False, dev)
    commit_buf, fetch_buf = _i64([-1], dev), _i64([0, 1, 2, 3], dev)

    def _buf(n: int) -> _T:
        return torch.full((n,), -99, dtype=torch.int32, device=dev)

    put_kw = {
        k: _buf(1) for k in ("out_src_indices", "out_dst_slots", "out_evict_items", "out_num_ops")
    }
    fetch_kw = {
        "out_fetch_items": _buf(4),
        "out_dst_slots": _buf(4),
        "out_evict_items": _buf(4),
        "out_num_ops": _buf(1),
    }
    out_buf = _buf(4)

    def _step() -> None:
        cache_plan_put_(commit_buf, gd, **put_kw)
        out_buf.copy_(_req(cache_plan_fetch_(fetch_buf, gd, **fetch_kw).slot_ids))

    with torch.inference_mode():
        _step()
        cache_plan_put_reference_(commit_buf, rd)
        cache_plan_fetch_reference_(fetch_buf, rd, record_evictions=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        _step()

    gen = torch.Generator(device="cpu").manual_seed(515)
    for step in range(8):
        commit_buf.fill_(10 + step if step % 2 == 0 else -1)
        fetch_buf.copy_(torch.randint(0, 20, (4,), dtype=torch.int64, generator=gen).to(dev))
        graph.replay()
        torch.cuda.synchronize()
        ref_pp = cache_plan_put_reference_(commit_buf, rd)
        ref_fp = cache_plan_fetch_reference_(fetch_buf, rd, record_evictions=True)
        for act, exp in (
            (put_kw["out_dst_slots"], _req(ref_pp.dst_slots)),
            (put_kw["out_evict_items"], _req(ref_pp.evict_items)),
            (put_kw["out_num_ops"], ref_pp.num_ops),
            (out_buf, _req(ref_fp.slot_ids)),
            (fetch_kw["out_evict_items"], _req(ref_fp.evict_items)),
        ):
            assert torch.equal(act, exp)
        _assert_s3_eq(gd, rd)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_pinned_short_circuits_and_oversubscribed_spills() -> None:
    """Verify all-pinned scratch spills, rescan short-circuits, and oversubscribed put spills."""
    dev = torch.device("cuda:0")

    g0, r0 = _pair(12, 4, 3, True, dev)
    fp0 = _fp(_i64(list(range(8)), dev), g0, r0, inv=True, ev=True, promote=True)
    s0 = _req(fp0.slot_ids)
    assert (
        s0[:4].cpu().tolist(),
        s0[4:7].cpu().tolist(),
        int(s0[7].item()),
        int(fp0.num_ops.item()),
    ) == (
        [0, 1, 2, 3],
        [4, 5, 6],
        -1,
        3,
    )
    assert torch.all(_req(fp0.evict_items) == -1)

    ga, ra = _pair(640, 512, 8, True, dev)
    _fp(_rng(461, 512, dev), ga, ra)
    sa = _req(_fp(torch.cat([_rng(0, 461, dev), _rng(512, 576, dev)]), ga, ra, ev=True).slot_ids)
    assert (sa[:461] < 512).all()
    assert (sa[461:469] >= 512).all()
    assert (sa[469:] == -1).all()

    gb, rb = _pair(128, 64, 4, True, dev)
    _fp(_i32([59, 61, 62, 63], dev), gb, rb, st=False)
    for ev in (True, False):
        _fp(_i32([64], dev), gb, rb, st=False, ev=ev)
    sb = _req(_fp(torch.cat([_rng(0, 58, dev), _i32([65, 58, 66], dev)]), gb, rb, ev=True).slot_ids)
    assert int(sb[58].item()) < 64
    assert (sb[59:61] >= 64).all()

    gc, rc = _pair(160, 64, 4, True, dev)
    sc = _req(_fp(torch.cat([_rng(58, 64, dev), _rng(64, 134, dev)]), gc, rc, ev=True).slot_ids)
    assert (sc[:64] < 64).all()
    assert (sc[64:68] >= 64).all()
    assert (sc[68:] == -1).all()

    gd, rd = _pair(400, 256, 0, True, dev)
    _fp(_rng(231, 256, dev), gd, rd, st=False)
    pp = _pp(torch.cat([_rng(0, 231, dev), _rng(256, 400, dev)]), gd, rd, admit=True)
    sd = _req(pp.slot_ids)
    assert (sd[:231] >= 0).all()
    assert (sd[231:] == -1).all()
    assert torch.equal(_req(pp.evict_items)[231:], _rng(256, 400, dev))


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_multitile_dups_and_ghost_hazards() -> None:
    """Test K > BLOCK multi-tile fetch/put, >256-miss 2-byte dedup, and mid-batch Ghost hazards."""
    dev = torch.device("cuda:0")
    gd, rd = _pair(1600, 400, 64, True, dev)
    req_parts = [
        _rng(400, 720),
        _rng(0, 192),
        _rng(400, 500),
        _rng(720, 900),
        _rng(720, 760),
        _rng(0, 100),
        torch.full((92,), -1, dtype=torch.int32),
        _rng(900, 1020),
        _i32([720, 720, 1605, -5], "cpu"),
        _rng(10, 62),
    ]
    _fp(torch.cat(req_parts).to(dev), gd, rd, inv=True, ev=True)

    gg, rg = _pair(128, 20, 8, True, dev)
    for item_id in range(20, 40):
        _fp(_i32([item_id], dev), gg, rg, st=False, ev=True)
    st = _state(gg).cpu().tolist()
    g_head, g_len = st[6], st[8]
    assert g_len == 18
    oldest_g, second_g = st[51 + g_head], st[51 + ((g_head + 1) % 18)]
    _fp(_i32([50, 51, oldest_g, 52, second_g, 53], dev), gg, rg, inv=True, ev=True)

    gp, rp = _pair(1600, 300, 16, False, dev)
    warm = _rng(0, 100, dev)
    _pp(warm, gp, rp, st=False)
    for _ in range(2):
        _fp(warm[:40], gp, rp, st=False)
    put_parts = [
        _rng(0, 600),
        _rng(600, 1050),
        _rng(0, 50),
        _i32([700, 700, -1, 1700, 10, 10], "cpu"),
        _rng(1050, 1244),
    ]
    _pp(torch.cat(put_parts).to(dev), gp, rp, admit=True)
    s0 = int(gp.item_to_slot[0].item())
    assert s0 >= 0
    assert (int(gp.directory_tensors()[6][s0].item()) & 3) == 2


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_clock_fast_forward_rollback_and_scratch_lifecycle() -> None:
    """Exercise Main CLOCK fast-forward, partial pin rollback, and s3_state[10] lifecycle."""
    dev = torch.device("cuda:0")
    for target_freq in (1, 2, 3):
        gd, rd = _pair(200, 80, 16, True, dev)
        for _ in range(target_freq):
            _fp(_rng(0, 80, dev), gd, rd, st=False)
        _fp(_rng(80, 105, dev), gd, rd, inv=True, ev=True)

    gr, rr = _pair(32, 10, 4, True, dev)
    for mid in (10, 11, 12):
        _fp(_i32([mid], dev), gr, rr, st=False, ev=True)
    _fp(_i32([1, 2, 3, 4, 5, 6, 7, 8, 12, 10, 11], dev), gr, rr, inv=True, ev=True)

    gs, rs = _pair(32, 8, 6, True, dev)
    req_spill, req_hit = _rng(0, 12, dev), _rng(0, 8, dev)
    _fp(req_spill, gs, rs, inv=True, ev=True)
    assert int(_state(gs)[10].item()) == 4
    for _ in range(2):
        _fp(req_hit, gs, rs, inv=True)
        assert int(_state(gs)[10].item()) == 0
    _fp(req_spill, gs, rs, st=False)
    assert int(_state(gs)[10].item()) == 4
    _pp(_i32([-1], dev), gs, rs, inv=True)
    assert int(_state(gs)[10].item()) == 0
    for reset_fn in ("clear_scratch_", "reset_"):
        _fp(req_spill, gs, rs, st=False)
        assert int(_state(gs)[10].item()) == 4
        getattr(gs, reset_fn)()
        getattr(rs, reset_fn)()
        assert int(_state(gs)[10].item()) == 0
        _assert_s3_eq(gs, rs)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("res_frac", [0.18, 0.50, 0.94])
def test_gpu_s3_fifo_large_k512_residency_regimes_parity(res_frac: float) -> None:
    """Bit-for-bit parity at K=512 across 18%/50%/94% residency (small_exhausted + hot Main)."""
    dev = torch.device("cuda:0")
    n_items, n_res = 4096, int(4096 * res_frac)
    gd, rd = _pair(n_items, n_res, 513, True, dev)
    gen = torch.Generator(device="cpu").manual_seed(950 + n_res)
    for step in range(8):
        if step == 4:
            gd.directory_tensors()[6].bitwise_or_(3)
            rd.directory_tensors()[6].bitwise_or_(3)
        req = torch.randperm(n_items, generator=gen)[:512].to(device=dev, dtype=torch.int32)
        _fp(req, gd, rd, ev=True)
    _verify_invariants(gd)


def _verify_s3_ghost_invariants(
    directory: SlotDirectory,
    i2s: list[int],
    s3_state: list[int],
    ghost_off: int,
    ghost_cap: int,
    gpos_off: int,
) -> None:
    if ghost_cap <= 0:
        return
    sb, n_res = directory.slot_base, directory.num_resident
    ghost_ring = s3_state[ghost_off : ghost_off + ghost_cap]
    gpos = s3_state[gpos_off : gpos_off + directory.num_items]
    for pos, item in enumerate(ghost_ring):
        if item >= 0:
            assert gpos[item] == pos
            assert not (sb <= i2s[item] < sb + n_res)
    for item, pos in enumerate(gpos):
        if pos >= 0:
            assert 0 <= pos < ghost_cap
            assert ghost_ring[pos] == item


def _verify_s3_full_invariants(directory: SlotDirectory) -> None:
    """Verify full bidirectional tables, ring/free-stack partition, stamps, and ghost mapping."""
    i2s = directory.item_to_slot.cpu().tolist()
    s2i = directory.slot_to_item.cpu().tolist()
    scr_items = directory.directory_tensors()[2].cpu().tolist()
    s3_state = _state(directory).cpu().tolist()
    s3_stamp = directory.directory_tensors()[6].cpu().tolist()
    n_res, sb = directory.num_resident, directory.slot_base
    s_head, s_tail, s_len = s3_state[0], s3_state[1], s3_state[2]
    m_head, m_tail, m_len = s3_state[3], s3_state[4], s3_state[5]
    free_top, scr_used = s3_state[9], s3_state[10]

    assert s_len + m_len + free_top == n_res
    assert 0 <= scr_used <= directory.num_scratch
    assert all(x == -1 for x in scr_items[scr_used:])

    small_cap, main_cap, ghost_cap, rings_len = s3_fifo_ring_layout(n_res)
    free_off = S3_FIFO_META_LEN
    small_off = free_off + n_res
    main_off = small_off + small_cap
    for head, tail, length, cap in (
        (s_head, s_tail, s_len, small_cap),
        (m_head, m_tail, m_len, main_cap),
    ):
        if cap > 0:
            assert 0 <= head < cap
            assert 0 <= tail < cap
            assert (head + length) % cap == tail

    free_slots = s3_state[free_off : free_off + free_top]
    small_slots = [s3_state[small_off + ((s_head + i) % small_cap)] for i in range(s_len)]
    main_slots = [s3_state[main_off + ((m_head + i) % main_cap)] for i in range(m_len)]
    assert sorted(free_slots + small_slots + main_slots) == list(range(n_res))
    assert all(s2i[v] == -1 and s3_stamp[v] == 0 for v in free_slots)
    assert all(0 <= s2i[v] < directory.num_items for v in small_slots + main_slots)
    assert all(i2s[occ] == sb + local_s for local_s, occ in enumerate(s2i) if occ >= 0)
    assert all(
        s_idx < scr_used and i2s[occ] == sb + n_res + s_idx
        for s_idx, occ in enumerate(scr_items)
        if occ >= 0
    )
    _verify_s3_ghost_invariants(
        directory, i2s, s3_state, small_off + n_res, ghost_cap, free_off + rings_len
    )


def _setup_populated_s3_with_ghost_and_scratch(
    dev: torch.device,
) -> tuple[SlotDirectory, SlotDirectory, int]:
    """Create a 10-slot S3-FIFO pair with Main 0..8, Small 23, Ghost 20..22, and Scratch 40..41."""
    gpu_d, ref_d = _pair(64, 10, 3, False, dev)
    _fp(_rng(0, 10, dev), gpu_d, ref_d, st=False)
    for _ in range(2):
        _fp(_rng(0, 9, dev), gpu_d, ref_d, st=False)
    for scan_id in (20, 21, 22, 23):
        _fp(_i32([scan_id], dev), gpu_d, ref_d, st=False, ev=True)
    _fp(_i32([40, 41], dev), gpu_d, ref_d, promote=False)
    _verify_s3_full_invariants(gpu_d)
    _, _, _, rings_len = s3_fifo_ring_layout(10)
    return gpu_d, ref_d, S3_FIFO_META_LEN + rings_len


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_invalidate_reclaims_slots_and_avoids_evictions() -> None:
    """invalidate_() reclaims Small/Main slots to free_stack, clears ghost/scratch, zero evicts."""
    dev = torch.device("cuda:0")
    gpu_d, ref_d, gpos_off = _setup_populated_s3_with_ghost_and_scratch(dev)

    # Sentinel-only GPU tensor must be a bit-for-bit no-op (even with non-zero ring heads).
    snap = [t.clone() for t in gpu_d.directory_tensors()]
    gpu_d.invalidate_(_i64([-1, 64, 1 << 35], dev))
    for cur, before in zip(gpu_d.directory_tensors(), snap, strict=True):
        assert torch.equal(cur, before)

    s3_state = _state(gpu_d)
    assert int(s3_state[gpos_off + 20].item()) >= 0
    assert int(s3_state[gpos_off + 21].item()) >= 0
    assert int(gpu_d.item_to_slot[23].item()) >= 0

    # Invalidate 2 Main (2, 5), 1 Small (23), 1 Ghost (20), 1 Scratch (40), duplicates, sentinels.
    gpu_d.invalidate_(_i64([2, 5, 23, 20, 40, 2, 55, -1, 999], dev))
    ref_d.invalidate_([2, 5, 23, 20, 40, 55])
    _assert_s3_eq(gpu_d, ref_d)
    _verify_s3_full_invariants(gpu_d)

    assert int(s3_state[9].item()) == 3
    assert int(s3_state[gpos_off + 20].item()) == -1
    assert int(s3_state[gpos_off + 21].item()) >= 0
    assert int(gpu_d.item_to_slot[40].item()) == -1
    assert int(gpu_d.item_to_slot[41].item()) == 11

    # Sub-phase A regression (free_top > 0 while g_len > 0): fetch ghosted item 21 + 2 fresh items.
    fp_g = _fp(_i32([21, 50, 51], dev), gpu_d, ref_d, ev=True)
    _verify_s3_full_invariants(gpu_d)
    assert torch.all(_req(fp_g.evict_items) == -1)
    assert int(s3_state[9].item()) == 0
    assert int(s3_state[gpos_off + 21].item()) == -1

    # Invalidate 2 more items and confirm cache_plan_put_ reuses freed slots with zero evictions.
    gpu_d.invalidate_([0, 1])
    ref_d.invalidate_([0, 1])
    _verify_s3_full_invariants(gpu_d)
    assert int(s3_state[9].item()) == 2
    pp_g = _pp(_i32([60, 61], dev), gpu_d, ref_d, admit=True)
    _verify_s3_full_invariants(gpu_d)
    assert torch.all(_req(pp_g.evict_items) == -1)

    # Cleared ghost item 20 must enter Small (not Main) on next fetch without a spurious ghost hit.
    _fp(_i32([20], dev), gpu_d, ref_d)
    _verify_s3_full_invariants(gpu_d)
    small_slot = int(s3_state[S3_FIFO_META_LEN + 10].item())
    assert int(gpu_d.slot_to_item[small_slot].item()) == 20


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_invalidate_subphase_a_to_b_handoff_and_graph_replay() -> None:
    """Verify single-call Sub-phase A->B handoff with ghost hits and CUDA/HIP Graph replay."""
    dev = torch.device("cuda:0")
    gpu_d, ref_d, gpos_off = _setup_populated_s3_with_ghost_and_scratch(dev)
    s3_state = _state(gpu_d)

    # Free 2 resident slots while ghost retains 20, 21, 22; then admit 4 misses in one call
    # spanning Sub-phase A (2 free slots, ghost hit 21) -> Sub-phase B (2 evictions, ghost hit 22).
    gpu_d.invalidate_([2, 23])
    ref_d.invalidate_([2, 23])
    assert int(s3_state[9].item()) == 2
    fp_g = _fp(_i32([21, 50, 22, 51], dev), gpu_d, ref_d, ev=True)
    _verify_s3_full_invariants(gpu_d)
    ev = _req(fp_g.evict_items)
    assert torch.all(ev[:2] == -1)
    assert torch.all(ev[2:4] >= 0)
    assert int(s3_state[gpos_off + 21].item()) == -1
    assert int(s3_state[gpos_off + 22].item()) == -1

    # Capture & replay invalidate_(padded_buf) + cache_plan_fetch_ in a single CUDA/HIP Graph.
    inv_buf, fetch_buf = _i32([-1, -1], dev), _i32([50, 51], dev)
    f_miss, f_dst, f_ev = (torch.empty((2,), dtype=torch.int32, device=dev) for _ in range(3))
    f_n = torch.empty((1,), dtype=torch.int32, device=dev)
    fetch_kw = {
        "out_fetch_items": f_miss,
        "out_dst_slots": f_dst,
        "out_evict_items": f_ev,
        "out_num_ops": f_n,
    }

    with torch.inference_mode():
        gpu_d.invalidate_(inv_buf)
        cache_plan_fetch_(fetch_buf, gpu_d, **fetch_kw)
        ref_d.invalidate_(inv_buf)
        cache_plan_fetch_reference_(fetch_buf, ref_d, record_evictions=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        gpu_d.invalidate_(inv_buf)
        cache_plan_fetch_(fetch_buf, gpu_d, **fetch_kw)

    for inv_vals, req_vals in (([50, -1], [52, 51]), ([51, 52], [53, 54])):
        inv_buf.copy_(_i32(inv_vals, dev))
        fetch_buf.copy_(_i32(req_vals, dev))
        graph.replay()
        torch.cuda.synchronize()
        ref_d.invalidate_(inv_buf)
        fp_ref = cache_plan_fetch_reference_(fetch_buf, ref_d, record_evictions=True)
        assert torch.equal(f_ev, _req(fp_ref.evict_items))
        assert torch.all(f_ev == -1)
        _assert_s3_eq(gpu_d, ref_d)
        _verify_s3_full_invariants(gpu_d)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("num_resident", [0, 1, 2, 12])
def test_gpu_s3_fifo_invalidate_interleaved_randomized_parity(num_resident: int) -> None:
    """Interleaved fetch, put, and invalidate_ maintain exact parity and invariants across sizes."""
    dev, num_items = torch.device("cuda:0"), 32
    gpu_d, ref_d = _pair(num_items, num_resident, 3, num_resident > 0, dev, base=5)
    gen = torch.Generator(device="cpu").manual_seed(8210 + num_resident)
    for step in range(30):
        op = step % 3
        if op == 0:
            req = torch.randint(-1, num_items + 2, (6,), generator=gen, dtype=torch.int32).to(dev)
            _fp(req, gpu_d, ref_d, st=False, ev=True)
        elif op == 1:
            ids = torch.randint(-1, num_items + 2, (4,), generator=gen, dtype=torch.int64).to(dev)
            _pp(ids, gpu_d, ref_d, st=False, admit=(step % 2 == 0))
        else:
            k = int(torch.randint(0, 8, (1,), generator=gen).item())
            if step % 6 == 2:
                inv_list = torch.randint(0, num_items, (k,), generator=gen).tolist()
                gpu_d.invalidate_(inv_list)
                ref_d.invalidate_(inv_list)
            else:
                inv_t = torch.randint(-2, num_items + 3, (k,), generator=gen, dtype=torch.int32).to(
                    dev
                )
                gpu_d.invalidate_(inv_t)
                ref_d.invalidate_(inv_t)
        _assert_s3_eq(gpu_d, ref_d)
        _verify_s3_full_invariants(gpu_d)


@pytest.mark.gpu
@_GPU
def test_gpu_s3_fifo_invalidate_guards_and_compile_parity() -> None:
    """Verify aliasing, autograd, mutability, slot_base isolation, and torch.compile parity."""
    dev = torch.device("cuda:0")
    gpu_d, ref_d = _pair(24, 8, 2, True, dev)
    # Aliasing guards (including non-contiguous slice) reject without mutating.
    snap = [t.clone() for t in gpu_d.directory_tensors()]
    for aliased in (
        gpu_d.slot_to_item,
        gpu_d.slot_to_item[::2],
        gpu_d.item_to_slot[:4],
        _state(gpu_d)[:4],
    ):
        with pytest.raises(ValueError, match="must not alias"):
            gpu_d.invalidate_(aliased)
    for cur, before in zip(gpu_d.directory_tensors(), snap, strict=True):
        assert torch.equal(cur, before)

    # Mutability guard outside inference_mode().
    with torch.inference_mode():
        inf_d = SlotDirectory.empty(
            num_items=16,
            num_resident=4,
            num_scratch=1,
            policy="s3_fifo",
            device=dev,
            initial_resident_items=[0, 1],
        )
    with pytest.raises(RuntimeError, match="Cannot mutate inference"):
        inf_d.invalidate_([0])
    assert int(inf_d.item_to_slot[0].item()) == 0

    # Shared item_to_slot with distinct slot_base isolates directories.
    shared_i2s = torch.full((16,), -1, dtype=torch.int32, device=dev)
    dir_a = SlotDirectory.empty(
        num_items=16,
        num_resident=4,
        num_scratch=0,
        policy="s3_fifo",
        device=dev,
        slot_base=0,
        item_to_slot=shared_i2s,
        initial_resident_items=[0, 1],
    )
    dir_b = SlotDirectory.empty(
        num_items=16,
        num_resident=4,
        num_scratch=0,
        policy="s3_fifo",
        device=dev,
        slot_base=4,
        item_to_slot=shared_i2s,
        initial_resident_items=[8, 9],
    )
    dir_a.invalidate_([0, 8])
    assert int(shared_i2s[0].item()) == -1
    assert int(shared_i2s[8].item()) == 4
    assert int(dir_b.slot_to_item[0].item()) == 8

    # torch.compile(fullgraph=True, dynamic=True) parity for invalidate_() + fetch().
    @torch.compile(fullgraph=True, dynamic=True)
    def inv_and_fetch(inv_ids: _T, req_ids: _T) -> _T:
        gpu_d.invalidate_(inv_ids)
        return _req(cache_plan_fetch_(req_ids, gpu_d, record_evictions=True).evict_items)

    with torch.inference_mode():
        for inv_l, req_l in (([0, 3], [10, 11]), ([1, 2, 7], [12, 13, 14])):
            inv_t, req_t = _i32(inv_l, dev), _i32(req_l, dev)
            ev = inv_and_fetch(inv_t, req_t)
            ref_d.invalidate_(inv_t)
            fp_r = cache_plan_fetch_reference_(req_t, ref_d, record_evictions=True)
            assert torch.equal(ev, _req(fp_r.evict_items))
            assert torch.all(ev == -1)
            _assert_s3_eq(gpu_d, ref_d)
        _verify_s3_full_invariants(gpu_d)
