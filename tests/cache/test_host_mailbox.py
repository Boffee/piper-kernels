"""Unit, parity, fault-safety, compile, CUDA Graph, and end-to-end tests for ``HostMailbox``."""

from __future__ import annotations

import ctypes
import pathlib
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import pytest
import torch
import triton
import triton.language as tl
from _accelerators import (
    forbid_device_probes,
    mock_cuda_target,
    rdna4_available,
    sm12x_available,
    sm80_plus_available,
)
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention,
    trellis_kv_storage_specs,
)
from piper_kernels.cache import (
    ExchangePlan,
    HostMailbox,
    HostMailboxSpecs,
    PendingExchange,
    SlotDirectory,
    cache_build_wave_map_,
    cache_exchange_slabs_,
    cache_plan_fetch_,
    cache_plan_put_,
    cache_plan_waves_,
    host_mailbox_specs,
)
from piper_kernels.cache._slot_cache import dispatch as slot_cache_dispatch
from piper_kernels.cache._slot_cache._amd import backend as amd_slot_cache_backend
from piper_kernels.cache._slot_cache._nvidia import backend as nvidia_slot_cache_backend
from piper_kernels.cache._slot_cache.contracts import (
    EXCHANGE_PHASE_COMPLETE,
    EXCHANGE_PHASE_SUBMIT,
    EXCHANGE_PHASE_SYNC,
    HOST_MAILBOX_FAULT_ACK_TIMEOUT,
    HOST_MAILBOX_FAULT_ACTIVE_IN_FLIGHT,
    HOST_MAILBOX_FAULT_FREE_GEN_TIMEOUT,
    HOST_MAILBOX_FAULT_HOST_STATUS,
    HOST_MAILBOX_FAULT_INVALID_PENDING,
    HOST_MAILBOX_FAULT_SEQ_SHIFT,
    HOST_MAILBOX_MAX_ITEMS,
    ExchangeSlabOperands,
    SlotCacheInputs,
    SlotCacheTransferPlan,
)
from piper_kernels.cache._slot_cache.reference import (
    cache_build_wave_map_reference_,
    cache_exchange_slabs_reference_,
    cache_plan_waves_reference_,
)

_HAS_GPU = sm80_plus_available() or rdna4_available()
_GPU = pytest.mark.skipif(
    not _HAS_GPU, reason="requires NVIDIA SM80+ or AMD RDNA4 (gfx1200/gfx1201) GPU"
)
_DEV = torch.device("cuda:0")
_MAILBOX_ONLY_KWARGS = frozenset({"tag", "flags"})
_DOORBELL_KERNEL = "slot_cache_mailbox_doorbell_kernel"
_EXCHANGE_KERNEL = "slot_cache_exchange_slabs_u32_kernel"


# ---------------------------------------------------------------------------
# Portable mapped-host runtime FFI, polling host worker, and local helpers
# ---------------------------------------------------------------------------


def _load_runtime_ffi() -> tuple[str, ctypes.CDLL]:
    """Load the active CUDA or HIP runtime library across Linux and Windows."""
    torch_root = pathlib.Path(torch.__file__).parent.parent
    is_win = sys.platform == "win32"
    if getattr(torch.version, "hip", None) is not None:
        backend, names = "hip", ("hipHostMalloc", "hipHostFree", "hipHostGetDevicePointer")
        pat, fb = (
            ("amdhip64*.dll", "amdhip64.dll") if is_win else ("libamdhip64.so*", "libamdhip64.so")
        )
    else:
        backend, names = "cuda", ("cudaHostAlloc", "cudaFreeHost", "cudaHostGetDevicePointer")
        pat, fb = (
            ("cudart64_*.dll", "cudart64_12.dll") if is_win else ("libcudart.so*", "libcudart.so")
        )
    candidates = sorted(torch_root.rglob(pat))
    lib = ctypes.CDLL(str(candidates[0]) if candidates else fb)
    vp = ctypes.POINTER(ctypes.c_void_p)
    getattr(lib, names[0]).argtypes = [vp, ctypes.c_size_t, ctypes.c_uint]
    getattr(lib, names[1]).argtypes = [ctypes.c_void_p]
    getattr(lib, names[2]).argtypes = [vp, ctypes.c_void_p, ctypes.c_uint]
    return backend, lib


class _MappedHostBuffer:
    """Zero-copy GPU-mapped host allocation backed by ``cudaHostAlloc`` / ``hipHostMalloc``."""

    def __init__(self, nbytes: int, *, backend: str, rt: ctypes.CDLL) -> None:
        self._backend, self._rt = backend, rt
        n = max(1, int(nbytes))
        self._host_vp, self._dev_vp = ctypes.c_void_p(), ctypes.c_void_p()
        if backend == "hip":
            # Portable | Mapped | Coherent (required on RDNA4 for PCIe polling coherence).
            err = rt.hipHostMalloc(ctypes.byref(self._host_vp), n, 0x01 | 0x02 | 0x40000000)
            assert err == 0, f"hipHostMalloc failed with {err}"
            ptr_err = rt.hipHostGetDevicePointer(ctypes.byref(self._dev_vp), self._host_vp, 0)
        else:
            err = rt.cudaHostAlloc(ctypes.byref(self._host_vp), n, 0x01 | 0x02)
            assert err == 0, f"cudaHostAlloc failed with {err}"
            ptr_err = rt.cudaHostGetDevicePointer(ctypes.byref(self._dev_vp), self._host_vp, 0)
        assert ptr_err == 0, f"{backend} host get device pointer failed with {ptr_err}"
        assert self._host_vp.value is not None
        assert self._dev_vp.value is not None
        self.host_ptr, self.dev_ptr = int(self._host_vp.value), int(self._dev_vp.value)
        ctypes.memset(self.host_ptr, 0, n)
        self._ctype_buf = (ctypes.c_uint8 * n).from_address(self.host_ptr)
        self.tensor: torch.Tensor = torch.frombuffer(self._ctype_buf, dtype=torch.uint8)

    def free(self) -> None:
        if self._host_vp.value:
            self.tensor = torch.empty((0,), dtype=torch.uint8)
            self._ctype_buf = (ctypes.c_uint8 * 0)()
            (self._rt.hipHostFree if self._backend == "hip" else self._rt.cudaFreeHost)(
                self._host_vp
            )
            self._host_vp = ctypes.c_void_p()
            self.host_ptr = self.dev_ptr = 0


class _MailboxHostFixture:
    """In-process polling host worker speaking the exact ``HostMailboxSpecs`` binary ABI."""

    def __init__(
        self,
        *,
        device: torch.device,
        specs: HostMailboxSpecs,
        host_store: list[torch.Tensor],
        mode: str = "pinned",
        item_bytes_cpu: Sequence[list[int] | None] | None = None,
        timeout_ns: int = 2_000_000_000,
        fail_on_seq: int | None = None,
        freeze: bool = False,
        exclusive_live: set[int] | None = None,
        gate: tuple[str, threading.Event, threading.Event] | None = None,
    ) -> None:
        assert mode in ("pinned", "bounce")
        self._backend, self._rt = _load_runtime_ffi()
        self.specs, self.mode, self.fail_on_seq, self.freeze = specs, mode, fail_on_seq, freeze
        self.exclusive_live = None if exclusive_live is None else set(exclusive_live)
        self._gate = gate
        self.reqs_handled, self.error = 0, None
        self.seen_tags, self.seen_flags, self.seen_num_slabs = [], [], []
        self.seen_promoted_flags: list[list[int]] = []
        self._allocs: list[_MappedHostBuffer] = []
        self._item_bytes_cpu = (
            [None] * len(host_store) if item_bytes_cpu is None else list(item_bytes_cpu)
        )

        torch.cuda.set_device(device)
        self._ring = self._alloc(specs.ring_bytes)
        self._slab_bytes = [int(t.shape[1]) for t in host_store]
        self._pinned_bufs: list[_MappedHostBuffer] = []
        self._bounce: list[tuple[list[_MappedHostBuffer], list[_MappedHostBuffer]]] = []
        if mode == "pinned":
            self.host_store = []
            for src in host_store:
                n_items, sb = int(src.shape[0]), int(src.shape[1])
                buf = self._alloc(n_items * sb)
                self._pinned_bufs.append(buf)
                view = buf.tensor[: n_items * sb].view(n_items, sb)
                view.copy_(src)
                self.host_store.append(view)
        else:
            self.host_store = [src.clone() for src in host_store]
            for _ in range(specs.num_slots):
                self._bounce.append(
                    (
                        [self._alloc(specs.max_items * s) for s in self._slab_bytes],
                        [self._alloc(specs.max_items * s) for s in self._slab_bytes],
                    )
                )

        self.mailbox = HostMailbox(
            device=device,
            ring_ptr=torch.tensor([self._ring.dev_ptr], dtype=torch.int64, device=device),
            specs=specs,
            timeout_ns=timeout_ns,
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def __enter__(self) -> _MailboxHostFixture:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def raw_gpu_fault(self) -> int:
        return int(ctypes.c_int64.from_address(self._ring.host_ptr + self.specs.off_fault).value)

    def gpu_fault(self) -> tuple[int, int] | None:
        raw = self.raw_gpu_fault()
        if raw == 0:
            return None
        return raw >> HOST_MAILBOX_FAULT_SEQ_SHIFT, raw & ((1 << HOST_MAILBOX_FAULT_SEQ_SHIFT) - 1)

    def _alloc(self, nbytes: int) -> _MappedHostBuffer:
        buf = _MappedHostBuffer(nbytes, backend=self._backend, rt=self._rt)
        self._allocs.append(buf)
        return buf

    def _populate_slot_ptrs(
        self, addr: int, s_idx: int, num_slabs: int, f_ids: list[int], e_ids: list[int]
    ) -> None:
        sp = self.specs
        total = sp.max_slabs * sp.max_items
        src_arr = (ctypes.c_uint64 * total).from_address(addr + sp.off_src_ptrs)
        dst_arr = (ctypes.c_uint64 * total).from_address(addr + sp.off_dst_ptrs)
        if self.mode == "pinned" and num_slabs > 0:
            n_store0 = int(self.host_store[0].shape[0])
            overlap = {i for i in f_ids if 0 <= i < n_store0} & {
                i for i in e_ids if 0 <= i < n_store0
            }
            if overlap:
                raise AssertionError(
                    f"pinned HostMailbox swap cannot alias fetch and evict host items: "
                    f"{sorted(overlap)[:8]}"
                )
        for s in range(num_slabs):
            sb = self._slab_bytes[s]
            n_store, off = int(self.host_store[s].shape[0]), s * sp.max_items
            for arr, ids, is_fetch in ((src_arr, f_ids, True), (dst_arr, e_ids, False)):
                for i, item_id in enumerate(ids):
                    if not (0 <= item_id < n_store):
                        arr[off + i] = 0
                    elif self.mode == "pinned":
                        arr[off + i] = self._pinned_bufs[s].dev_ptr + item_id * sb
                    elif is_fetch:
                        fb = self._bounce[s_idx][0][s]
                        fb.tensor[i * sb : (i + 1) * sb].copy_(self.host_store[s][item_id])
                        arr[off + i] = fb.dev_ptr + i * sb
                    else:
                        arr[off + i] = self._bounce[s_idx][1][s].dev_ptr + i * sb

    def _drain_bounce_evicts(self, s_idx: int, num_slabs: int, e_ids: list[int]) -> None:
        for s in range(num_slabs):
            sb, n_store = self._slab_bytes[s], int(self.host_store[s].shape[0])
            eb, ib = self._bounce[s_idx][1][s], self._item_bytes_cpu[s]
            for i, ei in enumerate(e_ids):
                if 0 <= ei < n_store:
                    nb = sb if ib is None else min(max(int(ib[ei]), 0), sb)
                    if nb > 0:
                        self.host_store[s][ei, :nb].copy_(eb.tensor[i * sb : i * sb + nb])

    def _apply_exclusive_post_done(self, f_ids: list[int], e_ids: list[int], pf: list[int]) -> None:
        live = self.exclusive_live
        if live is None:
            return
        n_store = int(self.host_store[0].shape[0])
        live.update(ei for ei in e_ids if 0 <= ei < n_store)
        for i, fi in enumerate(f_ids):
            if 0 <= fi < n_store and pf[i] != 0:
                if fi not in live:
                    raise AssertionError(f"exclusive delete of non-live host item {fi}")
                live.remove(fi)
                for h_slab in self.host_store:
                    h_slab[fi].fill_(0xEE)

    def _wait_gate(self, stage: str) -> bool:
        if self._gate is not None and self._gate[0] == stage:
            _, on_reached, release = self._gate
            on_reached.set()
            while not self._stop.is_set() and not release.wait(timeout=0.005):
                pass
            return not self._stop.is_set()
        return True

    def _wait_done_seq(self, done_field: ctypes.c_int64, seq: int) -> bool:
        while not self._stop.is_set() and done_field.value != seq:
            if self.raw_gpu_fault() != 0:
                return done_field.value == seq
        return not self._stop.is_set()

    def _handle_one_slot(self, addr: int, seq: int, s_idx: int, gen: int) -> bool:
        sp = self.specs

        def i32(off: int) -> ctypes.c_int32:
            return ctypes.c_int32.from_address(addr + off)

        def i64(off: int) -> ctypes.c_int64:
            return ctypes.c_int64.from_address(addr + off)

        n_f = i32(sp.off_num_fetch).value
        n_e, n_slabs = i32(sp.off_num_evict).value, i32(sp.off_num_slabs).value
        pf_arr = (ctypes.c_uint8 * sp.max_items).from_address(addr + sp.off_promoted_flags)
        pf = [int(pf_arr[i]) for i in range(n_f)]
        self.seen_tags.append(i32(sp.off_tag).value)
        self.seen_flags.append(i32(sp.off_flags).value)
        self.seen_num_slabs.append(n_slabs)
        self.seen_promoted_flags.append(pf)

        if not self._wait_gate("pre_ack"):
            return False

        if self.fail_on_seq is not None and seq == self.fail_on_seq:
            i32(sp.off_status).value = -7
            i64(sp.off_ack_seq).value = seq
            self.reqs_handled += 1
            return True

        f_arr = (ctypes.c_int32 * sp.max_items).from_address(addr + sp.off_fetch_items)
        e_arr = (ctypes.c_int32 * sp.max_items).from_address(addr + sp.off_evict_items)
        f_ids, e_ids = [int(f_arr[i]) for i in range(n_f)], [int(e_arr[i]) for i in range(n_e)]
        if self.exclusive_live is not None:
            for fi in f_ids:
                if fi >= 0 and fi not in self.exclusive_live:
                    raise AssertionError(f"GPU fetched deleted/missing host item {fi}")
        self._populate_slot_ptrs(addr, s_idx, n_slabs, f_ids, e_ids)

        i32(sp.off_status).value = 0
        i64(sp.off_ack_seq).value = seq
        if not self._wait_gate("post_ack") or not self._wait_done_seq(i64(sp.off_done_seq), seq):
            return False

        if self.mode == "bounce" and n_e > 0:
            self._drain_bounce_evicts(s_idx, n_slabs, e_ids)
        self._apply_exclusive_post_done(f_ids, e_ids, pf)
        i64(sp.off_free_gen).value = gen + 1
        self.reqs_handled += 1
        return True

    @torch.inference_mode()
    def _run(self) -> None:
        sp, base, seq, idle_spins = self.specs, self._ring.host_ptr, 1, 0
        try:
            while not self._stop.is_set():
                if self.freeze:
                    time.sleep(0.001)
                    continue
                if self.raw_gpu_fault() != 0:
                    break
                s_idx, gen = (seq - 1) % sp.num_slots, (seq - 1) // sp.num_slots
                addr = base + s_idx * sp.slot_bytes
                if ctypes.c_int64.from_address(addr + sp.off_req_seq).value != seq:
                    idle_spins += 1
                    if idle_spins > 200:
                        time.sleep(0.00005)
                    continue
                idle_spins = 0
                if self.raw_gpu_fault() != 0:
                    break
                if not self._handle_one_slot(addr, seq, s_idx, gen):
                    break
                seq += 1
        except BaseException as exc:  # pragma: no cover - surfaced in test teardown
            self.error = exc

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        torch.cuda.synchronize()
        for buf in reversed(self._allocs):
            buf.free()
        self._allocs.clear()
        if self.error is not None:
            raise self.error


def _host_mailbox_fixture(
    host_store: list[torch.Tensor],
    *,
    num_slots: int = 2,
    max_items: int = 64,
    max_slabs: int = 3,
    **kw: Any,
) -> _MailboxHostFixture:
    specs = host_mailbox_specs(num_slots=num_slots, max_items=max_items, max_slabs=max_slabs)
    return _MailboxHostFixture(device=_DEV, specs=specs, host_store=host_store, **kw)


def _int32(values: Sequence[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device=_DEV)


def _arange_i32(start: int, stop: int | None = None) -> torch.Tensor:
    return torch.arange(
        *((start,) if stop is None else (start, stop)), dtype=torch.int32, device=_DEV
    )


def _meta(shape: tuple[int, ...], dtype: torch.dtype = torch.int32) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device="meta")


def _rand_bytes(
    shape: tuple[int, ...], gen: torch.Generator, dev: torch.device | None = None, *, hi: int = 255
) -> torch.Tensor:
    out = torch.randint(1, hi, shape, generator=gen, dtype=torch.uint8)
    return out.to(dev) if dev is not None else out


def _make_store_pair(
    widths: Sequence[int], num_items: int, num_slots: int, seed: int, *, hi: int = 255
) -> tuple[
    torch.Generator, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]
]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    host_init = [_rand_bytes((num_items, w), gen, hi=hi) for w in widths]
    dev_act = [_rand_bytes((num_slots, w), gen, _DEV, hi=hi) for w in widths]
    return gen, host_init, dev_act, [t.clone() for t in host_init], [t.clone() for t in dev_act]


def _expect_error(
    match: str, fn: Callable[[], object], exc: type[BaseException] = ValueError
) -> None:
    with pytest.raises(exc, match=match):
        fn()


def _wait_reqs(fix: _MailboxHostFixture, expected: int) -> None:
    deadline = time.monotonic() + 2.0
    while fix.reqs_handled < expected and time.monotonic() < deadline:
        time.sleep(0.001)
    assert fix.reqs_handled == expected


def _wait_fault(fix: _MailboxHostFixture) -> tuple[int, int]:
    deadline = time.monotonic() + 2.0
    while (fault := fix.gpu_fault()) is None and time.monotonic() < deadline:
        time.sleep(0.001)
    assert fault is not None, "timed out waiting for host-visible GPU fault"
    return fault


def _assert_store_parity(
    dev_act: Sequence[torch.Tensor],
    dev_ref: Sequence[torch.Tensor],
    host_act: Sequence[torch.Tensor],
    host_ref: Sequence[torch.Tensor],
) -> None:
    for act, ref in (*zip(dev_act, dev_ref, strict=True), *zip(host_act, host_ref, strict=True)):
        assert torch.equal(act, ref)


def _assert_guards_0xab(pairs: Sequence[tuple[torch.Tensor, Sequence[tuple[int, int]]]]) -> None:
    for slab, guards in pairs:
        for lo, hi in guards:
            assert torch.all(slab[lo:hi] == 0xAB)


def _exchange_with_ref(
    dev_act: list[torch.Tensor],
    dev_ref: list[torch.Tensor],
    fix: _MailboxHostFixture,
    host_ref: list[torch.Tensor],
    **kw: Any,
) -> list[str]:
    with capture_triton_launches() as launched:
        cache_exchange_slabs_(dev_act, fix.mailbox, **kw)
    ref_kw = {k: v for k, v in kw.items() if k not in _MAILBOX_ONLY_KWARGS}
    cache_exchange_slabs_reference_(dev_ref, host_ref, **ref_kw)
    return launched


def _alloc_guarded_1d_slab(
    gen: torch.Generator, num_slots: int, width: int, guard: int, *, hi: int = 250
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    offsets, guards, pos = [], [], 0
    for _ in range(num_slots):
        guards.append((pos, pos + guard))
        pos += guard
        offsets.append(pos)
        pos += width
    guards.append((pos, pos + guard))
    slab = torch.full((pos + guard,), 0xAB, dtype=torch.uint8, device=_DEV)
    for off in offsets:
        slab[off : off + width].copy_(_rand_bytes((width,), gen, _DEV, hi=hi))
    return slab, torch.tensor(offsets, dtype=torch.int64, device=_DEV), guards


def _empty_dir(num_items: int, num_resident: int, num_scratch: int, **kw: Any) -> SlotDirectory:
    return SlotDirectory.empty(
        num_items=num_items, num_resident=num_resident, num_scratch=num_scratch, device=_DEV, **kw
    )


# ---------------------------------------------------------------------------
# Pure-CPU / meta / FakeTensorMode contract & validation tests
# ---------------------------------------------------------------------------


def test_host_mailbox_specs_and_meta_fake_tracing() -> None:
    """Validate HostMailboxSpecs alignment, wide specs, meta tracing, and FakeTensorMode."""
    assert HOST_MAILBOX_MAX_ITEMS == 2048
    specs = host_mailbox_specs(num_slots=2, max_items=64, max_slabs=3)
    assert isinstance(specs, HostMailboxSpecs)
    assert (specs.num_slots, specs.max_items, specs.max_slabs) == (2, 64, 3)
    off_seq = (
        "off_req_seq",
        "off_ack_seq",
        "off_done_seq",
        "off_free_gen",
        "slot_bytes",
        "off_fault",
    )
    off_arr = (
        "off_fetch_items",
        "off_evict_items",
        "off_promoted_flags",
        "off_src_ptrs",
        "off_dst_ptrs",
    )
    assert all(getattr(specs, f) % 64 == 0 for f in (*off_seq, *off_arr))
    assert specs.off_fault == specs.num_slots * specs.slot_bytes
    assert specs.ring_bytes == specs.off_fault + specs.alignment_bytes
    assert specs.off_fetch_items == 256
    assert (
        specs.off_evict_items < specs.off_promoted_flags < specs.off_src_ptrs < specs.off_dst_ptrs
    )
    assert (specs.state_shape, specs.scratch_ptrs_shape) == ((3,), (6, 64))

    for m_items in (16, 32, 256, 2048):
        s = host_mailbox_specs(num_slots=2, max_items=m_items, max_slabs=16)
        assert all(getattr(s, f) % 64 == 0 for f in (*off_seq, *off_arr))
        assert s.off_fault == s.num_slots * s.slot_bytes
        assert s.ring_bytes == s.off_fault + 64
        assert s.off_src_ptrs - s.off_promoted_flags >= m_items
        assert s.scratch_ptrs_shape == (32, m_items)

    mb_meta = HostMailbox(device="meta", ring_ptr=_meta((1,), torch.int64), specs=specs)
    assert (mb_meta.device.type, mb_meta.state.shape) == ("meta", (3,))
    slab, put = _meta((8, 128), torch.uint8), _meta((4, 128), torch.uint8)
    ids, num, big = _meta((4,)), _meta((1,)), _meta((128,))

    cache_exchange_slabs_(
        [slab], mb_meta, ExchangePlan(num_ops=num, fetch_items=ids, evict_items=ids, dst_slots=ids)
    )
    plan = ExchangePlan(num_ops=num, evict_items=ids, src_indices=ids, dst_slots=ids)
    cache_exchange_slabs_([slab], mb_meta, plan=plan, put_sources=[put])
    # Plans and explicit slices exceeding max_items are valid (auto-chunked at launch).
    big_plan = ExchangePlan(num_ops=num, fetch_items=big, dst_slots=big)
    cache_exchange_slabs_([slab], mb_meta, big_plan)
    cache_exchange_slabs_([slab], mb_meta, big_plan, slice_len=96)

    # Non-blocking submit/complete traces cleanly on meta/FakeTensorMode for single-chunk slices.
    pending_meta = cache_exchange_slabs_(
        [slab],
        mb_meta,
        ExchangePlan(num_ops=num, fetch_items=ids, evict_items=ids, dst_slots=ids),
        non_blocking=True,
    )
    assert isinstance(pending_meta, PendingExchange)
    pending_meta.complete_()
    pending_slice = cache_exchange_slabs_(
        [slab], mb_meta, big_plan, slice_start=64, slice_len=64, non_blocking=True
    )
    pending_slice.complete_(timeout_ns=1_000_000)

    with FakeTensorMode():
        mb_f = HostMailbox(
            device="cuda:0",
            ring_ptr=torch.empty((1,), dtype=torch.int64, device="cuda:0"),
            specs=specs,
        )
        f_ids = torch.empty((4,), dtype=torch.int32, device="cuda:0")
        f_plan = ExchangePlan(
            num_ops=torch.empty((1,), dtype=torch.int32, device="cuda:0"),
            fetch_items=f_ids,
            evict_items=f_ids,
            dst_slots=f_ids,
        )
        f_slab = torch.empty((8, 256), dtype=torch.uint8, device="cuda:0")
        cache_exchange_slabs_([f_slab], mb_f, f_plan)
        f_pending = cache_exchange_slabs_([f_slab], mb_f, f_plan, non_blocking=True)
        f_pending.complete_()
        f_big = torch.empty((128,), dtype=torch.int32, device="cuda:0")
        _expect_error(
            "non_blocking exchange requires slice length",
            lambda: cache_exchange_slabs_(
                [f_slab],
                mb_f,
                ExchangePlan(num_ops=f_plan.num_ops, fetch_items=f_big),
                non_blocking=True,
            ),
        )


def test_host_mailbox_validation_errors() -> None:
    """Invalid specs, CPU devices, and contradictory exchange args fail cleanly."""
    specs = host_mailbox_specs(num_slots=2, max_items=64, max_slabs=3)
    for match, exc, kw in (
        ("num_slots", ValueError, {"num_slots": 0}),
        ("power of two", ValueError, {"max_items": 48}),
        ("max_items", ValueError, {"max_items": 4096}),
        ("max_slabs", ValueError, {"max_slabs": 17}),
        ("num_slots", TypeError, {"num_slots": True}),
    ):
        _expect_error(match, lambda kw=kw: host_mailbox_specs(**kw), exc)
    _expect_error(
        "CUDA/ROCm GPU or meta",
        lambda: HostMailbox(
            device="cpu", ring_ptr=torch.zeros((1,), dtype=torch.int64), specs=specs
        ),
    )

    mb = HostMailbox(device="meta", ring_ptr=_meta((1,), torch.int64), specs=specs)
    slab, put = _meta((8, 128), torch.uint8), _meta((4, 128), torch.uint8)
    ids, num, ib = _meta((4,)), _meta((1,)), [_meta((16,))]
    base_plan = ExchangePlan(num_ops=num, fetch_items=ids)

    def _bad(
        match: str,
        plan: object = base_plan,
        *,
        slabs: list[torch.Tensor] | None = None,
        exc: type[BaseException] = ValueError,
        **kw: Any,
    ) -> None:
        _expect_error(
            match,
            lambda: cache_exchange_slabs_(slabs or [slab], mb, plan, **kw),  # type: ignore[arg-type]
            exc,
        )

    _bad("plan must be an ExchangePlan", "bad-plan", exc=TypeError)
    _bad("at least one of", ExchangePlan(num_ops=num))
    _bad("mutually exclusive", put_sources=[put])
    _bad(
        "src_indices requires put_sources",
        ExchangePlan(num_ops=num, fetch_items=ids, src_indices=ids),
    )
    _bad(
        "item_bytes requires fetch_items or evict_items",
        ExchangePlan(num_ops=num),
        put_sources=[put],
        item_bytes=ib,
    )
    _bad(
        "slot_start must be 0",
        ExchangePlan(num_ops=num, fetch_items=ids, dst_slots=ids),
        slot_start=2,
    )
    _bad("exceeds slabs slot capacity", slot_start=6, slice_len=4)
    _bad("slice_len", slice_len=-1)
    _bad("num_resident", ExchangePlan(num_ops=num, fetch_items=ids, num_resident=-1))
    _bad("multiple of 4", slot_bytes=[6])
    _bad("number of slabs", slabs=[slab] * 4)

    big = _meta((128,))
    big_plan = ExchangePlan(num_ops=num, fetch_items=big, dst_slots=big)
    _bad("non_blocking must be a bool", non_blocking=1, exc=TypeError)
    _bad("non_blocking exchange requires slice length", big_plan, non_blocking=True)
    _bad("non_blocking exchange requires slice length", big_plan, slice_len=65, non_blocking=True)
    _expect_error("Construct PendingExchange via", PendingExchange, TypeError)
    pending_ok = cache_exchange_slabs_([slab], mb, base_plan, non_blocking=True)
    _expect_error("timeout_ns", lambda: pending_ok.complete_(timeout_ns=-1))
    pending_ok.complete_()
    _expect_error("already been called", pending_ok.complete_, RuntimeError)
    _expect_error(
        "phase must be <= 2",
        lambda: torch.ops.piper_kernels.cache_exchange_slabs_.default(
            [slab],
            mb.ring_ptr,
            mb.state,
            mb.scratch_ptrs,
            [],
            [None],
            [0],
            [None],
            ids,
            None,
            None,
            None,
            num,
            specs.num_slots,
            specs.max_items,
            specs.max_slabs,
            0,
            0,
            4,
            0,
            0,
            mb.timeout_ns,
            0,
            3,
        ),
    )


# ---------------------------------------------------------------------------
# Live GPU bidirectional exchange, zero-wakeup, and fault-safety tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_zero_work_and_vram_only_put_skip_host_wakeup() -> None:
    """count<=0, all -1 IDs, and non-evicting GPU puts complete on GPU with 0 host wakeups."""
    gen = torch.Generator(device="cpu").manual_seed(111)
    dev_slab = torch.full((8, 256), 0x55, dtype=torch.uint8, device=_DEV)
    put_src = _rand_bytes((4, 256), gen, _DEV)

    with _host_mailbox_fixture([_rand_bytes((16, 256), gen)]) as fix:
        ids, slots = _int32([0, 1, 2, 3]), _int32([0, 1, 2, 3])
        neg = torch.full((4,), -1, dtype=torch.int32, device=_DEV)

        def _send(plan: ExchangePlan, **kw: Any) -> None:
            cache_exchange_slabs_([dev_slab], fix.mailbox, plan, **kw)

        # 1. num_ops==0, 2. slice_start>=num_ops, 3. all -1 IDs -> no-op, 0 wakeups.
        _send(ExchangePlan(num_ops=_int32([0]), fetch_items=ids, evict_items=ids, dst_slots=slots))
        _send(
            ExchangePlan(num_ops=_int32([2]), fetch_items=ids, dst_slots=slots),
            slice_start=2,
            slice_len=2,
        )
        _send(ExchangePlan(num_ops=_int32([4]), fetch_items=neg, evict_items=neg, dst_slots=slots))
        assert torch.all(dev_slab == 0x55)

        # 4. VRAM-only put_sources (evict_items=None AND all -1): 0 CPU wakeups.
        _send(ExchangePlan(num_ops=_int32([2]), dst_slots=slots), put_sources=[put_src])
        _send(
            ExchangePlan(
                num_ops=_int32([2]),
                src_indices=_int32([2, 3, -1, -1]),
                evict_items=neg,
                dst_slots=_int32([4, 5, -1, -1]),
            ),
            put_sources=[put_src],
        )
        torch.cuda.synchronize()
        assert (fix.reqs_handled, fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (0, None, 0)
        assert torch.equal(dev_slab[0:2], put_src[0:2])
        assert torch.equal(dev_slab[4:6], put_src[2:4])
        assert torch.all(dev_slab[2:4] == 0x55)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("mode", ["pinned", "bounce"])
def test_gpu_exchange_full_duplex_swap_3_slabs_guards_tails_and_ring_wrap(mode: str) -> None:
    """Verify 1-RTT full-duplex swap parity across 3 heterogeneous slabs, odd tails, and wrap."""
    gen = torch.Generator(device="cpu").manual_seed(202604)
    num_items, num_slots, widths = 24, 10, (20480, 4096, 768)
    host_init = [_rand_bytes((num_items, w), gen) for w in widths]
    ib1 = [((i * 384 + 128) % 4096) or 256 for i in range(num_items)]
    ib2 = [*range(6), 17, 255, 256, 257, 259, 511, 513, 765, 767, 768]
    ib2.extend((19, 31, 63, 127, 129, 301, 402, 503))
    d1, so1, guards1 = _alloc_guarded_1d_slab(gen, num_slots, widths[1], 64, hi=255)
    d2, so2, guards2 = _alloc_guarded_1d_slab(gen, num_slots, widths[2], 64, hi=255)
    dev_act = [_rand_bytes((num_slots, widths[0]), gen, _DEV), d1, d2]
    dev_ref, host_ref = [t.clone() for t in dev_act], [t.clone() for t in host_init]
    slab_kw = {
        "slot_offsets": [None, so1, so2],
        "slot_bytes": list(widths),
        "item_bytes": [None, _int32(ib1), _int32(ib2)],
    }

    with _host_mailbox_fixture(
        host_init, max_items=16, mode=mode, item_bytes_cpu=[None, ib1, ib2]
    ) as fix:
        # 10 rounds (>5 full ring wraps on num_slots=2) mixing swaps, fetch-only, and evict-only.
        num6 = _int32([6])
        for step in range(10):
            perm = torch.randperm(num_items, generator=gen)
            f_ids, e_ids = perm[:6].to(torch.int32).clone(), perm[6:12].to(torch.int32).clone()
            e_ids[4], f_ids[5] = -1, -1
            step_plan = ExchangePlan(
                num_ops=num6,
                fetch_items=f_ids.to(_DEV),
                evict_items=e_ids.to(_DEV),
                dst_slots=torch.randperm(num_slots, generator=gen)[:6].to(torch.int32).to(_DEV),
            )
            step_kw = {
                "plan": step_plan,
                "tag": 100 + step,
                "flags": step & 7,
                **slab_kw,
            }
            assert _exchange_with_ref(dev_act, dev_ref, fix, host_ref, **step_kw) == [
                _DOORBELL_KERNEL,
                _EXCHANGE_KERNEL,
            ]

        torch.cuda.synchronize()
        _wait_reqs(fix, 10)
        assert (fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (None, 0)
        assert (fix.seen_tags, fix.seen_flags, fix.seen_num_slabs) == (
            list(range(100, 110)),
            [s & 7 for s in range(10)],
            [3] * 10,
        )
        _assert_store_parity(dev_act, dev_ref, fix.host_store, host_ref)
        _assert_guards_0xab(((dev_act[1], guards1), (dev_act[2], guards2)))


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_6_slabs_single_rtt_vec16_odd_tails_and_4b_fallback() -> None:
    """6 slabs resolve in 1 doorbell RTT + 2 copy launches, covering vec16+offsets & 12B 4B."""
    gen = torch.Generator(device="cpu").manual_seed(202605)
    num_items, num_slots = 18, 8
    # 0: 4096B vec16, 1: 256B vec16+item_bytes, 2: 12B 4B, 3: 64B 1D vec16, 4: 512B, 5: 12B 1D 4B.
    widths = (4096, 256, 12, 64, 512, 12)
    host_init = [_rand_bytes((num_items, w), gen, hi=250) for w in widths]
    ib1 = [*range(5), 15, 16, 17, 18, 19, 21, 31, 32, 33, 253, 254, 255, 256]

    d3, so3, guards3 = _alloc_guarded_1d_slab(gen, num_slots, 64, 32)
    d5, so5, guards5 = _alloc_guarded_1d_slab(gen, num_slots, 12, 4)
    d1 = torch.full((num_slots, 256), 0xAB, dtype=torch.uint8, device=_DEV)
    dev_act = [_rand_bytes((num_slots, w), gen, _DEV, hi=250) for w in widths]
    dev_act[1], dev_act[3], dev_act[5] = d1, d3, d5
    dev_ref, host_ref = [t.clone() for t in dev_act], [t.clone() for t in host_init]
    slab_kw = {
        "slot_offsets": [None, None, None, so3, None, so5],
        "slot_bytes": list(widths),
        "item_bytes": [None, _int32(ib1), None, None, None, None],
    }

    with _host_mailbox_fixture(
        host_init, max_items=16, max_slabs=8, mode="bounce", item_bytes_cpu=[None, ib1] + [None] * 4
    ) as fix:
        num6, dst6 = _int32([6]), _arange_i32(6)
        for step in range(3):
            base_f = step * 6
            evict = _int32([(base_f + 7 + i) % num_items for i in range(6)])
            plan = ExchangePlan(
                num6, fetch_items=_arange_i32(base_f, base_f + 6), evict_items=evict, dst_slots=dst6
            )
            launched = _exchange_with_ref(
                dev_act, dev_ref, fix, host_ref, plan=plan, tag=50 + step, **slab_kw
            )
            assert launched == [_DOORBELL_KERNEL, _EXCHANGE_KERNEL, _EXCHANGE_KERNEL]
            if step == 0:
                torch.cuda.synchronize()
                for j in range(6):
                    assert torch.all(dev_act[1][j, ib1[j] :] == 0xAB)

        torch.cuda.synchronize()
        _wait_reqs(fix, 3)
        assert (fix.seen_num_slabs, fix.gpu_fault()) == ([6, 6, 6], None)
        _assert_store_parity(dev_act, dev_ref, fix.host_store, host_ref)
        _assert_guards_0xab(((dev_act[3], guards3), (dev_act[5], guards5)))


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_put_swap_direct_d2h_spill_and_offset_alignments() -> None:
    """Verify put_sources swaps/D2H spills and offset-indexed 16B/4B/strided put alignments."""
    widths = (1024, 384)
    gen, host_init, dev_act, host_ref, dev_ref = _make_store_pair(widths, 16, 6, 3030)
    put_srcs = [_rand_bytes((8, w), gen, _DEV) for w in widths]
    # 4 ops: empty fill, evicting swap, direct D2H spill (slot=-1), and evicting swap.
    put_plan = ExchangePlan(
        num_ops=_int32([4]),
        src_indices=_int32([3, 1, 6, 0, -1, -1]),
        evict_items=_int32([-1, 5, 9, 12, -1, -1]),
        dst_slots=_int32([0, 2, -1, 4, -1, -1]),
    )
    with _host_mailbox_fixture(host_init, max_items=16, mode="bounce") as fix:
        _exchange_with_ref(dev_act, dev_ref, fix, host_ref, plan=put_plan, put_sources=put_srcs)
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)
        assert fix.gpu_fault() is None
        _assert_store_parity(dev_act, dev_ref, fix.host_store, host_ref)

    # Offset-indexed puts: 16B-aligned, 4B-aligned base ptr (raw_base[4:]), 72B put_source stride.
    mb = HostMailbox(
        device=_DEV,
        ring_ptr=torch.zeros((1,), dtype=torch.int64, device=_DEV),
        specs=host_mailbox_specs(num_slots=2, max_items=16, max_slabs=3),
    )
    so = torch.tensor([0, 64, 128, 192], dtype=torch.int64, device=_DEV)
    put_aligned = _rand_bytes((2, 64), gen, _DEV, hi=250)
    put_strided = _rand_bytes((2, 72), gen, _DEV, hi=250)[:, :64]
    raw_base = torch.zeros((260,), dtype=torch.uint8, device=_DEV)
    off_plan = ExchangePlan(num_ops=_int32([2]), dst_slots=_int32([2, 0]))
    for slab, put_src in (
        (torch.zeros((256,), dtype=torch.uint8, device=_DEV), put_aligned),
        (raw_base[4:], put_aligned),
        (torch.zeros((256,), dtype=torch.uint8, device=_DEV), put_strided),
    ):
        cache_exchange_slabs_(
            [slab], mb, off_plan, put_sources=[put_src], slot_bytes=[64], slot_offsets=[so]
        )
        torch.cuda.synchronize()
        assert torch.equal(slab[128:192], put_src[0])
        assert torch.equal(slab[0:64], put_src[1])
        assert torch.all(slab[64:128] == 0)
        assert torch.all(slab[192:256] == 0)


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_auto_chunks_plans_exceeding_max_items() -> None:
    """Plans > max_items auto-chunk cleanly with full parity (slots=Tensor and slots=None)."""
    gen, host_init, dev_act, host_ref, dev_ref = _make_store_pair((256,), 96, 48, 202606, hi=250)
    with _host_mailbox_fixture(host_init, max_items=16, mode="pinned") as fix:
        # 1. 40-entry plan (37 active ops) on max_items=16 -> 3 chunks (16+16+8).
        perm = torch.randperm(96, generator=gen)
        plan40 = ExchangePlan(
            num_ops=_int32([37]),
            fetch_items=perm[:40].to(dtype=torch.int32, device=_DEV),
            evict_items=perm[40:80].to(dtype=torch.int32, device=_DEV),
            dst_slots=torch.randperm(48, generator=gen)[:40].to(dtype=torch.int32, device=_DEV),
        )
        assert _exchange_with_ref(dev_act, dev_ref, fix, host_ref, plan=plan40) == (
            [_DOORBELL_KERNEL, _EXCHANGE_KERNEL] * 3
        )
        torch.cuda.synchronize()
        _wait_reqs(fix, 3)
        _assert_store_parity(dev_act, dev_ref, fix.host_store, host_ref)

        # 2. Contiguous slots=None + slot_start=4 + slice_start=12 (24 active -> 2 chunks).
        f36 = torch.randperm(96, generator=gen)[:36].to(dtype=torch.int32, device=_DEV)
        slice_plan = ExchangePlan(num_ops=_int32([36]), fetch_items=f36)
        _exchange_with_ref(
            dev_act, dev_ref, fix, host_ref, plan=slice_plan, slot_start=4, slice_start=12
        )
        torch.cuda.synchronize()
        assert fix.gpu_fault() is None
        assert torch.equal(dev_act[0], dev_ref[0])


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_auto_chunks_cuda_graph_and_dynamic_compile() -> None:
    """Auto-chunked plans > max_items work under CUDA Graph replay and dynamic torch.compile."""
    _, host_init, dev_act, host_ref, dev_ref = _make_store_pair((256,), 96, 48, 202607, hi=250)
    with _host_mailbox_fixture(host_init, max_items=16, mode="bounce") as fix:
        # 1. CUDA Graph capture of 32-cap plan on max_items=16 alternating num_ops=6, 25, 0.
        g_n = _int32([6])
        g_plan = ExchangePlan(
            g_n,
            fetch_items=_arange_i32(32),
            evict_items=_arange_i32(32, 64),
            dst_slots=_arange_i32(32),
        )
        s = torch.cuda.Stream(device=_DEV)
        with torch.inference_mode(), torch.cuda.stream(s):
            cache_exchange_slabs_(dev_act, fix.mailbox, plan=g_plan)
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)
        cache_exchange_slabs_reference_(dev_ref, host_ref, plan=g_plan)

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, stream=s):
            cache_exchange_slabs_(dev_act, fix.mailbox, plan=g_plan)

        for n_active, exp_delta in ((6, 1), (25, 2), (0, 0)):
            reqs_before = fix.reqs_handled
            g_n.fill_(n_active)
            graph.replay()
            torch.cuda.synchronize()
            _wait_reqs(fix, reqs_before + exp_delta)
            cache_exchange_slabs_reference_(dev_ref, host_ref, plan=g_plan)
            _assert_store_parity(dev_act, dev_ref, fix.host_store, host_ref)

        # 2. torch.compile(fullgraph=True, dynamic=True) crossing max_items (8 -> 24 -> 40).
        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_full_plan(
            fi: torch.Tensor, ei: torch.Tensor, sl: torch.Tensor, n: torch.Tensor
        ) -> None:
            plan = ExchangePlan(num_ops=n, fetch_items=fi, evict_items=ei, dst_slots=sl)
            cache_exchange_slabs_(dev_act, fix.mailbox, plan=plan)

        reqs_before_compile = fix.reqs_handled
        with torch.inference_mode():
            for dyn_len in (8, 24, 40):
                fi, ei = _arange_i32(dyn_len), _arange_i32(48, 48 + dyn_len)
                sl, n = _arange_i32(dyn_len), _int32([dyn_len])
                compiled_full_plan(fi, ei, sl, n)
                plan_r = ExchangePlan(num_ops=n, fetch_items=fi, evict_items=ei, dst_slots=sl)
                cache_exchange_slabs_reference_(dev_ref, host_ref, plan=plan_r)
        torch.cuda.synchronize()
        _wait_reqs(fix, reqs_before_compile + 6)  # 8->1, 24->2, 40->3 chunks
        assert fix.gpu_fault() is None
        _assert_store_parity(dev_act, dev_ref, fix.host_store, host_ref)


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_contiguous_wave_mode_and_ewma_wave_pipeline() -> None:
    """Verify EWMA wave planning + double-buffered contiguous mailbox H2D wave streaming."""
    gen = torch.Generator(device="cpu").manual_seed(4040)
    num_items, num_res, num_scr, sb = 32, 6, 4, 512
    host_data = [_rand_bytes((num_items, sb), gen)]
    d_act, d_ref = [
        _empty_dir(num_items, num_res, num_scr, initial_resident_items=list(range(num_res)))
        for _ in range(2)
    ]
    slab_act = torch.zeros((num_res + num_scr, sb), dtype=torch.uint8, device=_DEV)
    slab_act[:num_res].copy_(host_data[0][:num_res].to(_DEV))
    slab_ref, host_ref = slab_act.clone(), [host_data[0].clone()]

    req = _int32([0, 1, 10, 11, 12, 13, 14])
    wp_act, wp_ref = cache_plan_waves_(req, d_act), cache_plan_waves_reference_(req, d_ref)
    assert wp_act.fetch_items is not None
    assert wp_ref.fetch_items is not None
    assert torch.equal(wp_act.fetch_items, wp_ref.fetch_items)
    assert int(wp_act.num_ops.item()) == 5

    buf_size = num_scr // 2  # double_buffer=True -> 2 slots per wave
    with _host_mailbox_fixture(host_data, max_items=16) as fix:
        for wave in range(3):
            wmap = cache_build_wave_map_(wp_act, d_act, wave=wave, double_buffer=True)
            assert torch.equal(
                wmap, cache_build_wave_map_reference_(wp_ref, d_ref, wave=wave, double_buffer=True)
            )
            w_kw = {
                "slot_start": num_res + (wave & 1) * buf_size,
                "slice_start": wave * buf_size,
                "slice_len": buf_size,
            }
            cache_exchange_slabs_([slab_act], fix.mailbox, plan=wp_act, **w_kw)
            cache_exchange_slabs_reference_([slab_ref], host_ref, plan=wp_ref, **w_kw)
            torch.cuda.synchronize()
            assert torch.equal(slab_act, slab_ref)
            for e in range(num_items):
                if (s_id := int(wmap[e].item())) >= 0:
                    assert torch.equal(slab_act[s_id].cpu(), host_data[0][e])


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_fault_error_sentinel_and_timeout_poison_latch() -> None:
    """Worker error status and frozen timeout poison active_seq=-2 and ring[off_fault]."""
    gen = torch.Generator(device="cpu").manual_seed(5050)
    host_data = [_rand_bytes((8, 512), gen)]
    dev_slab = torch.full((4, 512), 0x33, dtype=torch.uint8, device=_DEV)
    f01, s01, num2 = _int32([0, 1]), _int32([0, 1]), _int32([2])

    # 1. Host error sentinel on seq 2 -> poisons mailbox, protects VRAM, and blocks seq 3.
    p01 = ExchangePlan(num_ops=num2, fetch_items=f01, dst_slots=s01)
    with _host_mailbox_fixture(host_data, fail_on_seq=2) as fix:
        cache_exchange_slabs_([dev_slab], fix.mailbox, p01)
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)
        assert (fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (None, 0)
        assert torch.equal(dev_slab[0:2].cpu(), host_data[0][0:2])

        snap, s23 = dev_slab.clone(), _int32([2, 3])
        for fetch_ids, delta in ((_int32([2, 3]), 1), (_int32([4, 5]), 0)):
            before = fix.reqs_handled
            with capture_triton_launches() as launched:
                cache_exchange_slabs_(
                    [dev_slab],
                    fix.mailbox,
                    ExchangePlan(num_ops=num2, fetch_items=fetch_ids, dst_slots=s23),
                )
            assert launched == [_DOORBELL_KERNEL, _EXCHANGE_KERNEL]
            torch.cuda.synchronize()
            if delta:
                _wait_reqs(fix, before + delta)
            else:
                assert fix.reqs_handled == before
            assert fix.gpu_fault() == (2, HOST_MAILBOX_FAULT_HOST_STATUS)
            assert int(fix.mailbox.state[2].item()) == -2
            assert torch.equal(dev_slab, snap)

        # Sync and non-blocking VRAM-only put_sources also short-circuit once poisoned.
        put_src = torch.full((2, 512), 0x99, dtype=torch.uint8, device=_DEV)
        put_plan = ExchangePlan(num_ops=num2, dst_slots=s23)
        cache_exchange_slabs_([dev_slab], fix.mailbox, put_plan, put_sources=[put_src])
        cache_exchange_slabs_(
            [dev_slab], fix.mailbox, put_plan, put_sources=[put_src], non_blocking=True
        ).complete_()
        torch.cuda.synchronize()
        assert torch.equal(dev_slab, snap)
        assert fix.gpu_fault() == (2, HOST_MAILBOX_FAULT_HOST_STATUS)
        fix._thread.join(timeout=2.0)
        assert not fix._thread.is_alive()

    # 2. Frozen worker with short timeout_ns=20 ms -> exits cleanly and latches poison.
    with _host_mailbox_fixture(host_data, timeout_ns=20_000_000, freeze=True) as fix_t:
        for max_ms in (2000.0, 15.0):
            t0 = time.monotonic()
            cache_exchange_slabs_([dev_slab], fix_t.mailbox, p01)
            torch.cuda.synchronize()
            assert fix_t.gpu_fault() == (1, HOST_MAILBOX_FAULT_ACK_TIMEOUT)
            assert int(fix_t.mailbox.state[2].item()) == -2
            assert (time.monotonic() - t0) * 1000.0 < max_ms


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_opcheck_and_compile() -> None:
    """Verify torch.library.opcheck across phases and torch.compile parity for sync/split."""
    gen = torch.Generator(device="cpu").manual_seed(6060)
    dev_slab, put_src = _rand_bytes((8, 1024), gen, _DEV), _rand_bytes((4, 1024), gen, _DEV)
    f_ids, e_ids = _int32([0, 1, 2, 3]), _int32([4, 5, -1, -1])
    slots, num_t = _int32([0, 1, 2, 3]), _int32([4])
    opcheck_tests = ("test_schema", "test_autograd_registration", "test_faketensor")

    # 1. Isolate each opcheck case on its own fresh mailbox (opcheck clones mb.state per call).
    for put_arg, fetch_arg, src_arg in (([], f_ids, None), ([put_src], None, f_ids)):
        for phase in (EXCHANGE_PHASE_SYNC, EXCHANGE_PHASE_SUBMIT, EXCHANGE_PHASE_COMPLETE):
            with _host_mailbox_fixture([_rand_bytes((16, 1024), gen)], max_items=16) as fix:
                mb, sp = fix.mailbox, fix.specs
                if phase == EXCHANGE_PHASE_COMPLETE:
                    seed_plan = ExchangePlan(
                        num_ops=num_t,
                        fetch_items=fetch_arg,
                        evict_items=e_ids,
                        dst_slots=slots,
                        src_indices=src_arg,
                        num_resident=4,
                    )
                    cache_exchange_slabs_(
                        [dev_slab], mb, seed_plan, put_sources=put_arg or None, non_blocking=True
                    )
                    torch.cuda.synchronize()
                    assert int(mb.state[2].item()) <= -5
                torch.library.opcheck(
                    torch.ops.piper_kernels.cache_exchange_slabs_.default,
                    (
                        [dev_slab],
                        mb.ring_ptr,
                        mb.state,
                        mb.scratch_ptrs,
                        put_arg,
                        [None],
                        [1024],
                        [None],
                        fetch_arg,
                        e_ids,
                        slots,
                        src_arg,
                        num_t,
                        sp.num_slots,
                        sp.max_items,
                        sp.max_slabs,
                        0,
                        0,
                        4,
                        0,
                        0,
                        mb.timeout_ns,
                        4,
                        phase,
                    ),
                    test_utils=opcheck_tests,
                )

    # 2. Verify torch.compile(fullgraph=True, dynamic=True) parity on a fresh mailbox.
    _, host_c, dev_c, host_ref, dev_ref = _make_store_pair((1024,), 16, 8, 6062)
    with _host_mailbox_fixture(host_c, max_items=16, mode="bounce") as fix_c:
        mb_c = fix_c.mailbox

        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_swap(
            fi: torch.Tensor, ei: torch.Tensor, sl: torch.Tensor, n: torch.Tensor
        ) -> None:
            cache_exchange_slabs_(
                dev_c,
                mb_c,
                ExchangePlan(num_ops=n, fetch_items=fi, evict_items=ei, dst_slots=sl),
            )

        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_split_swap(
            x: torch.Tensor,
            fi: torch.Tensor,
            ei: torch.Tensor,
            sl: torch.Tensor,
            n: torch.Tensor,
        ) -> torch.Tensor:
            pending = cache_exchange_slabs_(
                dev_c,
                mb_c,
                ExchangePlan(num_ops=n, fetch_items=fi, evict_items=ei, dst_slots=sl),
                non_blocking=True,
            )
            y = x + 1.0
            pending.complete_()
            return y

        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_submit_only(
            fi: torch.Tensor, ei: torch.Tensor, sl: torch.Tensor, n: torch.Tensor
        ) -> PendingExchange:
            return cache_exchange_slabs_(
                dev_c,
                mb_c,
                ExchangePlan(num_ops=n, fetch_items=fi, evict_items=ei, dst_slots=sl),
                non_blocking=True,
            )

        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_complete_only(p: PendingExchange, timeout_ns: int | None = None) -> None:
            p.complete_(timeout_ns=timeout_ns)

        x = torch.zeros((4,), device=_DEV, dtype=torch.bfloat16)
        p1 = ExchangePlan(num_ops=num_t, fetch_items=f_ids, evict_items=e_ids, dst_slots=slots)
        p2 = ExchangePlan(
            num_ops=_int32([2]),
            fetch_items=_int32([6, 7]),
            evict_items=_int32([8, 9]),
            dst_slots=_int32([4, 5]),
        )
        p3 = ExchangePlan(
            num_ops=_int32([4]),
            fetch_items=_int32([10, 11, 12, 13]),
            evict_items=_int32([14, 15, -1, -1]),
            dst_slots=_int32([0, 1, 2, 3]),
        )
        p4 = ExchangePlan(
            num_ops=_int32([2]),
            fetch_items=_int32([0, 1]),
            evict_items=_int32([2, 3]),
            dst_slots=_int32([6, 7]),
        )
        p5 = ExchangePlan(
            num_ops=_int32([2]),
            fetch_items=_int32([4, 5]),
            evict_items=_int32([10, 11]),
            dst_slots=_int32([2, 3]),
        )
        p6 = ExchangePlan(
            num_ops=_int32([3]),
            fetch_items=_int32([12, 13, 14]),
            evict_items=_int32([-1, -1, 15]),
            dst_slots=_int32([0, 4, 5]),
        )
        with torch.inference_mode():
            compiled_swap(f_ids, e_ids, slots, num_t)
            compiled_swap(p2.fetch_items, p2.evict_items, p2.dst_slots, p2.num_ops)
            y1 = compiled_split_swap(x, p3.fetch_items, p3.evict_items, p3.dst_slots, p3.num_ops)
            y2 = compiled_split_swap(x, p4.fetch_items, p4.evict_items, p4.dst_slots, p4.num_ops)
            # Cross-boundary PendingExchange: eager -> compiled and compiled -> compiled.
            p_eager = cache_exchange_slabs_(dev_c, mb_c, p5, non_blocking=True)
            compiled_complete_only(p_eager)
            p_comp = compiled_submit_only(p6.fetch_items, p6.evict_items, p6.dst_slots, p6.num_ops)
            compiled_complete_only(p_comp, 5_000_000_000)
        for stale in (p_eager, p_comp):
            _expect_error("already been called", stale.complete_, RuntimeError)
        torch.cuda.synchronize()
        _wait_reqs(fix_c, 6)
        for p in (p1, p2, p3, p4, p5, p6):
            cache_exchange_slabs_reference_(dev_ref, host_ref, p)
        assert torch.all(torch.cat((y1, y2)) == 1.0)
        assert (fix_c.gpu_fault(), int(mb_c.state[2].item())) == (None, 0)
        _assert_store_parity(dev_c, dev_ref, fix_c.host_store, host_ref)


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_cuda_graph_2stream_overlap() -> None:
    """Verify 2-stream double-buffered CUDA Graph capture & replay with reference parity."""
    _, host_g, dev_g, host_g_ref, dev_g_ref = _make_store_pair((1024,), 16, 8, 6061)
    with _host_mailbox_fixture(host_g, num_slots=4, max_items=16, mode="bounce") as fix_g:
        g_fi, g_ei, g_sl, g_n = _int32([0, 1]), _int32([8, 9]), _int32([0, 1]), _int32([2])
        comp_a = torch.randn((128, 128), device=_DEV, dtype=torch.bfloat16)
        comp_b = torch.randn((128, 128), device=_DEV, dtype=torch.bfloat16)
        comp_out = torch.zeros((128, 128), device=_DEV, dtype=torch.bfloat16)
        ex_plan = ExchangePlan(num_ops=g_n, fetch_items=g_fi, evict_items=g_ei, dst_slots=g_sl)

        s_comp, s_xfer = torch.cuda.Stream(device=_DEV), torch.cuda.Stream(device=_DEV)
        for st in (s_comp, s_xfer):
            st.wait_stream(torch.cuda.current_stream(_DEV))
        with torch.inference_mode():
            with torch.cuda.stream(s_comp):
                torch.matmul(comp_a, comp_b, out=comp_out)
            with torch.cuda.stream(s_xfer):
                cache_exchange_slabs_(dev_g, fix_g.mailbox, ex_plan)
        torch.cuda.synchronize()
        cache_exchange_slabs_reference_(dev_g_ref, host_g_ref, ex_plan)

        graph, ev_fork, ev_join = torch.cuda.CUDAGraph(), torch.cuda.Event(), torch.cuda.Event()
        with torch.inference_mode(), torch.cuda.graph(graph, stream=s_comp):
            ev_fork.record(s_comp)
            s_xfer.wait_event(ev_fork)
            with torch.cuda.stream(s_xfer):
                cache_exchange_slabs_(dev_g, fix_g.mailbox, ex_plan)
                ev_join.record(s_xfer)
            torch.matmul(comp_a, comp_b, out=comp_out)
            s_comp.wait_event(ev_join)

        for step in range(6):
            g_fi.copy_(_int32([2 + step, 3 + step]))
            g_ei.copy_(_int32([10 + (step % 4), -1]))
            g_sl.copy_(_int32([step % 4, (step + 1) % 4]))
            graph.replay()
            torch.cuda.synchronize()
            cache_exchange_slabs_reference_(dev_g_ref, host_g_ref, ex_plan)

        _wait_reqs(fix_g, 7)
        assert fix_g.gpu_fault() is None
        _assert_store_parity(dev_g, dev_g_ref, fix_g.host_store, host_g_ref)


def _make_packed_trellis_pools(
    num_pages: int, num_slots: int, kv_heads: int, head_dim: int, page_tokens: int
) -> tuple[
    torch.Tensor, torch.Tensor, TrellisKVPagePool, TrellisKVPagePool, TrellisKVPagePool, int
]:
    pool_kw = {
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "page_tokens": page_tokens,
        "key_bpw": 4,
        "value_bpw": 4,
    }
    specs = trellis_kv_storage_specs(1, **pool_kw)
    offsets, page_bytes = [], 0
    for shape, dtype in specs.values():
        offsets.append(page_bytes)
        nbytes = int(torch.empty(shape, dtype=dtype).numel()) * dtype.itemsize
        page_bytes = ((page_bytes + nbytes + 15) // 16) * 16

    def _wrap(slab_2d: torch.Tensor) -> TrellisKVPagePool:
        n_s, row_stride, views = slab_2d.shape[0], slab_2d.stride(0), {}
        for (name, (one_shape, dtype)), off in zip(specs.items(), offsets, strict=True):
            per_page, strides, st = one_shape[1:], [], 1
            for dim in reversed(per_page):
                strides.append(st)
                st *= dim
            full_st = (row_stride // dtype.itemsize, *reversed(strides))
            views[name] = slab_2d.view(-1)[off:].view(dtype).as_strided((n_s, *per_page), full_st)
        return TrellisKVPagePool.from_tensors(**views, head_dim=head_dim)

    d_slab = torch.zeros((num_slots, page_bytes), dtype=torch.uint8, device=_DEV)
    staging = torch.zeros((1, page_bytes), dtype=torch.uint8, device=_DEV)
    full_pool = TrellisKVPagePool.empty(num_pages=num_pages, device=_DEV, **pool_kw)
    return d_slab, staging, _wrap(d_slab), _wrap(staging), full_pool, page_bytes


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize(("page_tokens", "mode"), [(4, "pinned"), (16, "bounce")])
def test_gpu_exclusive_trellis_kv_page_pool_offload_end_to_end(page_tokens: int, mode: str) -> None:
    """End-to-end exclusive TrellisKVPagePool backed by SlotDirectory(s3_fifo) + HostMailbox."""
    kv_heads, q_heads, head_dim, num_pages, num_res, num_scr = 4, 16, 128, 12, 4, 2
    d_slab, staging, vram_pool, staging_pool, full_pool, page_bytes = _make_packed_trellis_pools(
        num_pages, num_res + num_scr, kv_heads, head_dim, page_tokens
    )
    directory = _empty_dir(num_pages, num_res, num_scr, policy="s3_fifo")
    gen = torch.Generator(device=_DEV).manual_seed(2026)
    host_init = [torch.zeros((num_pages, page_bytes), dtype=torch.uint8)]

    with torch.inference_mode(), _host_mailbox_fixture(host_init, max_items=16, mode=mode) as fix:
        # 1. Freeze 12 pages: first 4 stay VRAM-only (0 host traffic), 4..11 evict D2H in 1 RTT.
        kv_shape = (1, page_tokens, kv_heads, head_dim)
        for p in range(num_pages):
            k_p = torch.randn(kv_shape, device=_DEV, dtype=torch.bfloat16, generator=gen)
            v_p = torch.randn(kv_shape, device=_DEV, dtype=torch.bfloat16, generator=gen)
            freeze_trellis_kv_pages_(k_p, v_p, full_pool, _int32([p]))
            freeze_trellis_kv_pages_(k_p, v_p, staging_pool, _int32([0]))
            pp = cache_plan_put_(_int32([p]), directory, admit=True)
            cache_exchange_slabs_([d_slab], fix.mailbox, plan=pp, put_sources=[staging])
            if p == num_res - 1:
                torch.cuda.synchronize()
                assert fix.reqs_handled == 0  # exclusive invariant: 0 D2H until VRAM fills

        # 2. Decode across 8 random active subsets with bit-exact trellis_attention parity.
        cpu_gen, n_active = torch.Generator(device="cpu").manual_seed(999), _int32([5])
        q_shape = (1, 1, q_heads, head_dim)
        b_kw = {"num_blocks": n_active.view(1, 1), "block_tokens": 4}
        for _ in range(8):
            q = torch.randn(q_shape, device=_DEV, dtype=torch.bfloat16, generator=gen)
            active = torch.randperm(num_pages, generator=cpu_gen)[:5].to(torch.int32).to(_DEV)
            fp = cache_plan_fetch_(active, directory, record_evictions=True)
            assert fp.slot_ids is not None
            assert (fp.slot_ids >= 0).all()
            cache_exchange_slabs_([d_slab], fix.mailbox, plan=fp)

            o_c = trellis_attention(q, vram_pool, fp.slot_ids.unsqueeze(0), n_active)
            o_f = trellis_attention(q, full_pool, active.unsqueeze(0), n_active)
            torch.testing.assert_close(o_c, o_f, rtol=0.0, atol=0.0)
            if page_tokens == 4:
                bc = trellis_attention(
                    q, vram_pool, block_indices=fp.slot_ids.view(1, 1, -1), **b_kw
                )
                bf = trellis_attention(q, full_pool, block_indices=active.view(1, 1, -1), **b_kw)
                torch.testing.assert_close(bc, bf, rtol=0.0, atol=0.0)
        torch.cuda.synchronize()
        assert fix.gpu_fault() is None


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_aliasing_and_autograd_guards() -> None:
    """Aliasing, CPU slabs, and autograd inputs fail before mutating GPU slabs or mailbox."""
    specs = host_mailbox_specs(num_slots=2, max_items=16, max_slabs=3)
    ring_ptr = torch.zeros((1,), dtype=torch.int64, device=_DEV)
    mb = HostMailbox(device=_DEV, ring_ptr=ring_ptr, specs=specs)
    slab = torch.full((4, 128), 0x44, dtype=torch.uint8, device=_DEV)
    ids, num_t, snap_state = _int32([0, 1]), _int32([2]), mb.state.clone()
    shared = torch.zeros((6, 16), dtype=torch.int64, device=_DEV)
    cpu_slab = torch.zeros((4, 128), dtype=torch.uint8)

    def _bad(
        match: str,
        slabs: list[torch.Tensor],
        plan: ExchangePlan,
        exc: type[BaseException] = ValueError,
        **kw: Any,
    ) -> None:
        _expect_error(match, lambda: cache_exchange_slabs_(slabs, mb, plan, **kw), exc)

    fetch_plan = ExchangePlan(num_ops=num_t, fetch_items=ids, dst_slots=ids)
    _bad("must not alias", [slab, slab], fetch_plan)
    _bad("must not alias", [slab], ExchangePlan(num_ops=num_t, dst_slots=ids), put_sources=[slab])
    _bad("requires a CUDA or ROCm GPU", [cpu_slab], ExchangePlan(num_ops=num_t, fetch_items=ids))
    _expect_error(
        "must not alias",
        lambda: HostMailbox(
            device=_DEV, ring_ptr=ring_ptr, specs=specs, state=shared[0, :3], scratch_ptrs=shared
        ),
    )
    with torch.enable_grad():
        grad_slab = torch.zeros((4, 32), dtype=torch.float32, device=_DEV, requires_grad=True)
        _bad("autograd", [grad_slab], fetch_plan, RuntimeError)
    assert torch.all(slab == 0x44)
    assert torch.equal(mb.state, snap_state)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("policy", ["ewma", "s3_fifo"])
def test_gpu_exchange_promoted_flags_and_edge_cases(policy: str) -> None:
    """Verify exact promoted_flags across EWMA/S3-FIFO, scratch, slots=None, OOB, and reuse."""
    gen = torch.Generator(device="cpu").manual_seed(8001)
    num_items, num_res, num_scr, sb = 32, 4, 4, 128
    dev_slab = torch.zeros((num_res + num_scr, sb), dtype=torch.uint8, device=_DEV)
    directory = SlotDirectory.empty(
        num_items=num_items, num_resident=num_res, num_scratch=num_scr, policy=policy, device=_DEV
    )

    with _host_mailbox_fixture([_rand_bytes((num_items, sb), gen, hi=250)], max_items=16) as fix:
        # 1. Mixed empty-slot promotions (2) + scratch spills (3) via max_promote=2.
        fp1 = cache_plan_fetch_(
            _int32([0, 1, 2, 3, 4]), directory, max_promote=2, record_evictions=True
        )
        assert fp1.num_resident == num_res
        cache_exchange_slabs_([dev_slab], fix.mailbox, plan=fp1)
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)
        assert fp1.dst_slots is not None
        exp1 = [int(0 <= int(s) < num_res) for s in fp1.dst_slots[:5].cpu().tolist()]
        assert (sum(exp1), fix.seen_promoted_flags[0]) == (2, exp1)

        # 2. promote=False -> scratch; 3. slot-0 evict reuse -> no fetch; 4. contiguous & OOB clamp.
        cases: tuple[dict[str, Any], ...] = (
            {"plan": cache_plan_fetch_(_int32([10, 11, 12]), directory, promote=False)},
            {
                "plan": ExchangePlan(
                    num_ops=_int32([2]),
                    evict_items=_int32([0, 1]),
                    dst_slots=_int32([0, 1]),
                    num_resident=num_res,
                ),
            },
            {
                "plan": ExchangePlan(
                    num_ops=_int32([4]),
                    fetch_items=_int32([20, 21, 22, 23]),
                    num_resident=num_res,
                ),
                "slot_start": 2,
            },
            {
                "plan": ExchangePlan(
                    num_ops=_int32([4]),
                    fetch_items=_int32([24, -1, 25, 26]),
                    dst_slots=_int32([0, 1, 99, 7]),
                    num_resident=100,
                ),
            },
        )
        for kw in cases:
            cache_exchange_slabs_([dev_slab], fix.mailbox, **kw)
        torch.cuda.synchronize()
        _wait_reqs(fix, 5)
        assert fix.seen_promoted_flags[1:3] == [[0, 0, 0], []]
        assert fix.seen_promoted_flags[3] == [1, 1, 0, 0]
        assert fix.seen_promoted_flags[4] == [1, 0, 0, 1]


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_promoted_flags_auto_chunk_and_2048_single_chunk() -> None:
    """Verify auto-chunked promoted_flags and single-chunk 2048-item full-duplex swap parity."""
    gen = torch.Generator(device="cpu").manual_seed(8002)

    # 1. Auto-chunked 40-item plan on max_items=16 (3 chunks: 16 + 16 + 8).
    raw_slots = [(i % 20) if (i % 3 != 1) else (20 + (i % 20)) for i in range(40)]
    exp_bits = [int(s < 20) for s in raw_slots]
    plan40 = ExchangePlan(
        num_ops=_int32([len(raw_slots)]),
        fetch_items=_arange_i32(len(raw_slots)),
        dst_slots=_int32(raw_slots),
        num_resident=20,
    )
    with _host_mailbox_fixture([_rand_bytes((48, 64), gen, hi=250)], max_items=16) as fix:
        slab40 = torch.zeros((48, 64), dtype=torch.uint8, device=_DEV)
        cache_exchange_slabs_([slab40], fix.mailbox, plan=plan40)
        torch.cuda.synchronize()
        _wait_reqs(fix, 3)
        for chunk_i, (lo, hi) in enumerate(((0, 16), (16, 32), (32, 40))):
            assert fix.seen_promoted_flags[chunk_i] == exp_bits[lo:hi]

    # 2. Full 2048-item single-chunk swap (8x256 doorbell tiles) + partial count + 0-miss fast path.
    # Use disjoint host item IDs for fetch (0..2047) and evict (4095..2048): direct-mapped pinned
    # mode executes D2H evicts and H2D fetches concurrently across parallel CTAs.
    n_items, sb = 2048, 64
    host_init = _rand_bytes((2 * n_items, sb), gen, hi=250)
    dev_act = _rand_bytes((n_items, sb), gen, _DEV, hi=250)
    dev_ref, host_ref = dev_act.clone(), host_init.clone()
    # Distinct destination slots: even indices -> 0..1023 (resident), odd -> 1024..2047 (scratch).
    slots_distinct = [(i // 2) if (i % 2 == 0) else (1024 + (i // 2)) for i in range(n_items)]
    plan2048 = ExchangePlan(
        num_ops=_int32([n_items]),
        fetch_items=_arange_i32(n_items),
        evict_items=_arange_i32(n_items, 2 * n_items).flip(0),
        dst_slots=_int32(slots_distinct),
        num_resident=1024,
    )
    with _host_mailbox_fixture([host_init], max_items=2048, max_slabs=1, num_slots=2) as fix:
        launched = _exchange_with_ref([dev_act], [dev_ref], fix, [host_ref], plan=plan2048)
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)
        assert launched == [_DOORBELL_KERNEL, _EXCHANGE_KERNEL]
        _assert_store_parity([dev_act], [dev_ref], fix.host_store, [host_ref])
        exp_flags = [int(s < 1024) for s in slots_distinct]
        assert fix.seen_promoted_flags[0] == exp_flags

        # Partial count (300 items, crossing 1 tile boundary) + 0-miss fast exit (0 wakeups).
        plan300 = ExchangePlan(
            num_ops=_int32([300]),
            fetch_items=plan2048.fetch_items,
            evict_items=plan2048.evict_items,
            dst_slots=plan2048.dst_slots,
            num_resident=1024,
        )
        launched300 = _exchange_with_ref([dev_act], [dev_ref], fix, [host_ref], plan=plan300)
        torch.cuda.synchronize()
        _wait_reqs(fix, 2)
        assert launched300 == [_DOORBELL_KERNEL, _EXCHANGE_KERNEL]
        assert fix.seen_promoted_flags[1] == exp_flags[:300]
        _assert_store_parity([dev_act], [dev_ref], fix.host_store, [host_ref])

        # Sparse 2048-item scan (tiles 0..6 all -1, first active at index 1900) reusing ring slot 0
        # with num_resident=0 to confirm multi-tile scan and stale promoted_flags clearing to 0.
        sparse_f = torch.full((n_items,), -1, dtype=torch.int32, device=_DEV)
        sparse_e = torch.full((n_items,), -1, dtype=torch.int32, device=_DEV)
        sparse_f[1900], sparse_e[1900] = 7, 13
        plan_sparse = ExchangePlan(
            num_ops=_int32([n_items]),
            fetch_items=sparse_f,
            evict_items=sparse_e,
            dst_slots=plan2048.dst_slots,
            num_resident=0,
        )
        launched_sp = _exchange_with_ref([dev_act], [dev_ref], fix, [host_ref], plan=plan_sparse)
        torch.cuda.synchronize()
        _wait_reqs(fix, 3)
        assert launched_sp == [_DOORBELL_KERNEL, _EXCHANGE_KERNEL]
        assert fix.seen_promoted_flags[2] == [0] * n_items
        _assert_store_parity([dev_act], [dev_ref], fix.host_store, [host_ref])

        plan0 = ExchangePlan(
            num_ops=_int32([0]),
            fetch_items=plan2048.fetch_items,
            evict_items=plan2048.evict_items,
            dst_slots=plan2048.dst_slots,
            num_resident=1024,
        )
        launched0 = _exchange_with_ref([dev_act], [dev_ref], fix, [host_ref], plan=plan0)
        torch.cuda.synchronize()
        assert launched0 == [_DOORBELL_KERNEL, _EXCHANGE_KERNEL]
        assert fix.reqs_handled == 3


def _assert_exclusive_invariant(
    fix: _MailboxHostFixture,
    directory: SlotDirectory,
    dev_slab: torch.Tensor,
    truth: torch.Tensor,
    committed: int,
) -> None:
    torch.cuda.synchronize()
    assert fix.exclusive_live is not None
    s2i = directory.slot_to_item.cpu().tolist()
    resident_set = {x for x in s2i if x >= 0}
    assert len(fix.exclusive_live) == committed - len(resident_set)
    assert resident_set.isdisjoint(fix.exclusive_live)
    for slot_i, item_i in enumerate(s2i):
        if item_i >= 0:
            assert torch.equal(dev_slab[slot_i].cpu(), truth[item_i])
    for item_i in fix.exclusive_live:
        assert torch.equal(fix.host_store[0][item_i], truth[item_i])


@pytest.mark.gpu
@_GPU
def test_gpu_exclusive_host_store_deletes_promoted_and_retains_scratch() -> None:
    """True exclusive HostStore frees promoted items on done_seq & retains scratch with 0 leaks."""
    gen = torch.Generator(device="cpu").manual_seed(8003)
    num_items, num_res, num_scr, sb = 24, 8, 6, 256
    truth = _rand_bytes((num_items, sb), gen, hi=240)
    host_init = [torch.full((num_items, sb), 0xEE, dtype=torch.uint8)]
    dev_slab = torch.zeros((num_res + num_scr, sb), dtype=torch.uint8, device=_DEV)
    directory = _empty_dir(num_items, num_res, num_scr, policy="s3_fifo")

    with _host_mailbox_fixture(host_init, max_items=16, mode="bounce", exclusive_live=set()) as fix:

        def _exec_and_check(exp_reqs: int, **kw: Any) -> None:
            cache_exchange_slabs_([dev_slab], fix.mailbox, **kw)
            _wait_reqs(fix, exp_reqs)
            _assert_exclusive_invariant(fix, directory, dev_slab, truth, num_items)

        def _check_fetched(
            plan: ExchangePlan, batch: Sequence[int], *, require_all: bool = False
        ) -> None:
            assert plan.slot_ids is not None
            for idx_i, item_i in enumerate(batch):
                s_id = int(plan.slot_ids[idx_i].item())
                if require_all:
                    assert s_id >= 0
                if s_id >= 0:
                    assert torch.equal(dev_slab[s_id].cpu(), truth[item_i])

        # 1. Commit all 24 items: first 8 fill VRAM, next 16 evict to host across 2 chunks.
        put_all = cache_plan_put_(_arange_i32(num_items), directory, admit=True)
        _exec_and_check(2, plan=put_all, put_sources=[truth.to(_DEV)])

        # 2. Unload all 8 resident pages to host and reset directory -> all 24 live on host.
        unload = ExchangePlan(
            _int32([num_res]),
            evict_items=directory.slot_to_item.clone(),
            dst_slots=_arange_i32(num_res),
            num_resident=num_res,
        )
        cache_exchange_slabs_([dev_slab], fix.mailbox, plan=unload)
        _wait_reqs(fix, 3)
        directory.reset_()
        _assert_exclusive_invariant(fix, directory, dev_slab, truth, num_items)
        assert fix.exclusive_live is not None
        assert len(fix.exclusive_live) == num_items

        # 3. Promote 5 items into empty resident slots -> host deletes those 5 (24 -> 19).
        fp_resume = cache_plan_fetch_(_arange_i32(5), directory, record_evictions=True)
        assert fp_resume.evict_items is not None
        assert torch.all(fp_resume.evict_items == -1)
        _exec_and_check(4, plan=fp_resume)

        # 4. Scratch-only fetch (promote=False) -> host retains all 4 items (len stays 19).
        scr_batch = (10, 11, 12, 13)
        fp_scr = cache_plan_fetch_(
            _int32(scr_batch), directory, promote=False, record_evictions=True
        )
        _exec_and_check(5, plan=fp_scr)
        _check_fetched(fp_scr, scr_batch, require_all=True)

        # 5. Re-fetch scratch items + swaps: proves scratch retained and exclusive invariant holds.
        for req_i, batch in enumerate(
            (
                [*range(8), 10, 11, 12, 13],
                [*range(8), 14, 15, 16, 17],
                [10, 11, 12, 13, *range(18, 24)],
            ),
            start=fix.reqs_handled + 1,
        ):
            fp_b = cache_plan_fetch_(_int32(batch), directory, record_evictions=True)
            _exec_and_check(req_i, plan=fp_b)
            _check_fetched(fp_b, batch)

        # 6. Capped max_ops fetch with duplicate-heavy IDs keeps the exclusive invariant intact.
        cap_bufs = {
            "out_fetch_items": torch.empty((4,), dtype=torch.int32, device=_DEV),
            "out_dst_slots": torch.empty((4,), dtype=torch.int32, device=_DEV),
            "out_evict_items": torch.empty((4,), dtype=torch.int32, device=_DEV),
            "out_num_ops": torch.empty((1,), dtype=torch.int32, device=_DEV),
        }
        dup_batch = [*range(24), *range(24)]
        fp_cap = cache_plan_fetch_(_int32(dup_batch), directory, max_ops=4, **cap_bufs)
        assert int(fp_cap.num_ops.item()) <= 4
        _exec_and_check(fix.reqs_handled + 1, plan=fp_cap)
        _check_fetched(fp_cap, dup_batch)


def test_host_mailbox_mixed_cuda_meta_rejects_without_device_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed cuda+meta tensors in HostMailbox / cache_exchange_slabs_ reject without GPU probes."""
    fake_mode = FakeTensorMode()
    probe = forbid_device_probes(monkeypatch)
    specs = host_mailbox_specs(num_slots=2, max_items=16, max_slabs=2)
    _expect_error(
        "must be on cuda:0, got meta",
        lambda: HostMailbox(device="cuda:0", ring_ptr=_meta((1,), torch.int64), specs=specs),
    )

    with fake_mode:
        fake_ring = torch.empty((1,), dtype=torch.int64, device="cuda:0")
        _expect_error(
            "must be on meta, got cuda:0",
            lambda: HostMailbox(device="meta", ring_ptr=fake_ring, specs=specs),
        )
        _expect_error(
            "must be on cuda:0, got meta",
            lambda: HostMailbox(
                device="cuda:0",
                ring_ptr=fake_ring,
                state=_meta(specs.state_shape, specs.state_dtype),
                specs=specs,
            ),
        )
        mb_cuda = HostMailbox(device="cuda:0", ring_ptr=fake_ring, specs=specs)
        mb_meta = HostMailbox(device="meta", ring_ptr=_meta((1,), torch.int64), specs=specs)
        _expect_error(
            "ring_ptr must be on meta, got cuda:0",
            lambda: cache_exchange_slabs_(
                [_meta((4, 128), torch.uint8)],
                mb_cuda,
                ExchangePlan(num_ops=_meta((1,)), fetch_items=_meta((2,))),
            ),
        )
        _expect_error(
            "ring_ptr must be on cuda:0, got meta",
            lambda: cache_exchange_slabs_(
                [torch.empty((4, 128), dtype=torch.uint8, device="cuda:0")],
                mb_meta,
                ExchangePlan(
                    num_ops=torch.empty((1,), dtype=torch.int32, device="cuda:0"),
                    fetch_items=torch.empty((2,), dtype=torch.int32, device="cuda:0"),
                ),
            ),
        )
    probe.assert_not_called()


@pytest.mark.gpu
@_GPU
def test_host_mailbox_exchange_unsupported_gpu_preserves_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cache_exchange_slabs_ rejects sm75 before bumping ._version or mutating slab/mailbox."""
    specs = host_mailbox_specs(num_slots=2, max_items=16, max_slabs=2)
    mb = HostMailbox(
        device=_DEV, ring_ptr=torch.zeros((1,), dtype=torch.int64, device=_DEV), specs=specs
    )
    slab = torch.full((4, 128), 0x55, dtype=torch.uint8, device=_DEV)
    watched = (slab, mb.state, mb.scratch_ptrs)
    versions = [t._version for t in watched]
    snaps = [t.clone() for t in watched]
    cases = (
        ExchangePlan(num_ops=_int32([2]), fetch_items=_int32([0, 1]), dst_slots=_int32([0, 1])),
        ExchangePlan(
            num_ops=_int32([0]),
            fetch_items=torch.zeros((0,), dtype=torch.int32, device=_DEV),
            dst_slots=torch.zeros((0,), dtype=torch.int32, device=_DEV),
        ),
    )

    mock_cuda_target(monkeypatch, (7, 5))
    for plan in cases:

        def _call(p: ExchangePlan = plan) -> None:
            cache_exchange_slabs_([slab], mb, p)

        _expect_error("unsupported accelerator", _call)
        with torch.inference_mode():
            _expect_error("unsupported accelerator", _call)
        assert [t._version for t in watched] == versions
        for t, snap in zip(watched, snaps, strict=True):
            assert torch.equal(t, snap)

    probe = forbid_device_probes(monkeypatch)
    meta_plan = ExchangePlan(num_ops=_meta((1,)), fetch_items=_meta((2,)))
    mixed_calls: tuple[tuple[str, Callable[[], object]], ...] = (
        (
            f"num_ops must be on {slab.device}, got meta",
            lambda: cache_exchange_slabs_([slab], mb, meta_plan),
        ),
        (
            f"ring_ptr must be on meta, got {mb.device}",
            lambda: cache_exchange_slabs_([_meta((4, 128), torch.uint8)], mb, meta_plan),
        ),
    )
    for pattern, fn in mixed_calls:
        _expect_error(pattern, fn)
        with torch.inference_mode():
            _expect_error(pattern, fn)
        assert [t._version for t in watched] == versions
        for t, snap in zip(watched, snaps, strict=True):
            assert torch.equal(t, snap)
    probe.assert_not_called()

    monkeypatch.undo()
    with torch.inference_mode():
        _expect_error(
            "fetch_items must be a torch.Tensor",
            lambda: cache_exchange_slabs_(
                [slab],
                mb,
                ExchangePlan(
                    num_ops=_int32([1]),
                    fetch_items="bad",  # type: ignore[arg-type]
                ),
            ),
            exc=TypeError,
        )
    assert [t._version for t in watched] == versions
    for t, snap in zip(watched, snaps, strict=True):
        assert torch.equal(t, snap)

    # Non-blocking submit & complete also preserve ._version on unsupported GPUs before mutating.
    pending_zero = cache_exchange_slabs_([slab], mb, cases[1], non_blocking=True)
    versions_nb = [t._version for t in watched]
    mock_cuda_target(monkeypatch, (7, 5))
    for fn in (
        lambda: cache_exchange_slabs_([slab], mb, cases[0], non_blocking=True),
        pending_zero.complete_,
    ):
        _expect_error("unsupported accelerator", fn)
        with torch.inference_mode():
            _expect_error("unsupported accelerator", fn)
    assert [t._version for t in watched] == versions_nb
    for t, snap in zip(watched, snaps, strict=True):
        assert torch.equal(t, snap)


# ---------------------------------------------------------------------------
# Single-stream non-blocking submit / complete overlap, graph, & misuse tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_split_nonblocking_single_stream_overlap_proof() -> None:
    """Prove non_blocking=True returns before ack_seq so GPU compute runs on the same stream."""
    _, host_init, dev_act, host_ref, dev_ref = _make_store_pair((512,), 8, 4, 9001)
    snap_before = dev_act[0].clone()
    on_req_seen, release_ack = threading.Event(), threading.Event()
    a = torch.randn((128, 128), device=_DEV, dtype=torch.bfloat16)
    b = torch.randn((128, 128), device=_DEV, dtype=torch.bfloat16)
    out = torch.zeros((128, 128), device=_DEV, dtype=torch.bfloat16)
    plan = ExchangePlan(
        num_ops=_int32([2]), fetch_items=_int32([0, 1]), dst_slots=_int32([0, 1]), num_resident=2
    )

    with _host_mailbox_fixture(
        host_init, max_items=16, mode="bounce", gate=("pre_ack", on_req_seen, release_ack)
    ) as fix:
        try:
            with capture_triton_launches() as submit_launched:
                pending = cache_exchange_slabs_(
                    dev_act, fix.mailbox, plan, tag=17, flags=3, non_blocking=True
                )
            assert submit_launched == [_DOORBELL_KERNEL]

            # Queue GPU compute on the SAME stream while the host has not written ack_seq yet.
            torch.matmul(a, b, out=out)
            ev_compute = torch.cuda.Event()
            ev_compute.record()

            # Host must observe req_seq AND the same-stream matmul must finish before ack_seq!
            assert on_req_seen.wait(timeout=2.0), "host worker did not observe req_seq from submit"
            ev_compute.synchronize()
            torch.testing.assert_close(out, a @ b)
            assert torch.equal(dev_act[0], snap_before)
            assert int(fix.mailbox.state[2].item()) <= -5

            # Host-less VRAM-only put_sources runs cleanly while a non-blocking host op is pending.
            vram_put_src = torch.full((1, 512), 0x7A, dtype=torch.uint8, device=_DEV)
            cache_exchange_slabs_(
                dev_act,
                fix.mailbox,
                ExchangePlan(num_ops=_int32([1]), dst_slots=_int32([3])),
                put_sources=[vram_put_src],
            )
            torch.cuda.synchronize()
            assert torch.equal(dev_act[0][3:4], vram_put_src)
            assert int(fix.mailbox.state[2].item()) <= -5

            release_ack.set()
            with capture_triton_launches() as complete_launched:
                pending.complete_()
            assert complete_launched == [_DOORBELL_KERNEL, _EXCHANGE_KERNEL]
            torch.cuda.synchronize()
            _wait_reqs(fix, 1)

            cache_exchange_slabs_reference_(dev_ref, host_ref, plan)
            dev_ref[0][3:4].copy_(vram_put_src)
            _assert_store_parity(dev_act, dev_ref, fix.host_store, host_ref)
            assert (fix.seen_tags, fix.seen_flags, fix.seen_promoted_flags) == ([17], [3], [[1, 1]])
            assert (fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (None, 0)
        finally:
            release_ack.set()


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("mode", ["pinned", "bounce"])
def test_gpu_exchange_split_3_slabs_wraps_zero_work_and_sync_interleave(mode: str) -> None:
    """Verify non-blocking parity across 3 slabs, odd tails, wraps, zero-work, and sync."""
    gen = torch.Generator(device="cpu").manual_seed(9002)
    num_items, num_slots, widths = 24, 10, (4096, 1024, 384)
    host_init = [_rand_bytes((num_items, w), gen) for w in widths]
    ib1 = [((i * 192 + 64) % 1024) or 128 for i in range(num_items)]
    ib2 = [((i * 53 + 17) % 383) + 1 for i in range(num_items)]
    d1, so1, guards1 = _alloc_guarded_1d_slab(gen, num_slots, widths[1], 64, hi=255)
    d2, so2, guards2 = _alloc_guarded_1d_slab(gen, num_slots, widths[2], 64, hi=255)
    dev_act = [_rand_bytes((num_slots, widths[0]), gen, _DEV), d1, d2]
    dev_ref, host_ref = [t.clone() for t in dev_act], [t.clone() for t in host_init]
    put_src = [_rand_bytes((4, w), gen, _DEV) for w in widths]
    base_kw: dict[str, Any] = {"slot_offsets": [None, so1, so2], "slot_bytes": list(widths)}
    slab_kw: dict[str, Any] = {**base_kw, "item_bytes": [None, _int32(ib1), _int32(ib2)]}

    with _host_mailbox_fixture(
        host_init, max_items=16, mode=mode, item_bytes_cpu=[None, ib1, ib2]
    ) as fix:
        # 1. Zero-work non-blocking paths (num_ops=0, all -1, VRAM-only put) -> 0 host wakeups.
        neg = torch.full((4,), -1, dtype=torch.int32, device=_DEV)
        for z_plan in (
            ExchangePlan(num_ops=_int32([0]), fetch_items=_arange_i32(4), dst_slots=_arange_i32(4)),
            ExchangePlan(num_ops=_int32([4]), fetch_items=neg, evict_items=neg, dst_slots=neg),
        ):
            cache_exchange_slabs_(
                dev_act, fix.mailbox, z_plan, non_blocking=True, **slab_kw
            ).complete_()
        vram_put = ExchangePlan(num_ops=_int32([2]), dst_slots=_int32([0, 1]))
        with capture_triton_launches() as sub_put:
            p_put = cache_exchange_slabs_(
                dev_act, fix.mailbox, vram_put, put_sources=put_src, non_blocking=True, **base_kw
            )
        with capture_triton_launches() as cmp_put:
            p_put.complete_()
        assert (sub_put, cmp_put) == ([], [_EXCHANGE_KERNEL])
        cache_exchange_slabs_reference_(dev_ref, host_ref, vram_put, put_sources=put_src, **base_kw)
        # Zero-evict put with all--1 evict_items (has_host=True -> _PENDING_NOOP -> VRAM put).
        no_evict_put = ExchangePlan(
            num_ops=_int32([2]),
            src_indices=_int32([2, 3]),
            evict_items=_int32([-1, -1]),
            dst_slots=_int32([2, 3]),
        )
        cache_exchange_slabs_(
            dev_act, fix.mailbox, no_evict_put, put_sources=put_src, non_blocking=True, **base_kw
        ).complete_()
        cache_exchange_slabs_reference_(
            dev_ref, host_ref, no_evict_put, put_sources=put_src, **base_kw
        )
        torch.cuda.synchronize()
        assert fix.reqs_handled == 0
        assert (fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (None, 0)

        # 2. 8 rounds (>4 wraps on num_slots=2) alternating non-blocking and sync exchanges.
        num6 = _int32([6])
        for step in range(8):
            perm = torch.randperm(num_items, generator=gen)
            f_ids, e_ids = perm[:6].to(torch.int32), perm[6:12].to(torch.int32)
            e_ids[4], f_ids[5] = -1, -1
            step_plan = ExchangePlan(
                num_ops=num6,
                fetch_items=f_ids.to(_DEV),
                evict_items=e_ids.to(_DEV),
                dst_slots=_int32([(step + j) % num_slots for j in range(6)]),
                num_resident=4,
            )
            if step % 3 == 2:
                cache_exchange_slabs_(dev_act, fix.mailbox, step_plan, tag=step, **slab_kw)
            else:
                cache_exchange_slabs_(
                    dev_act, fix.mailbox, step_plan, tag=step, non_blocking=True, **slab_kw
                ).complete_()
            cache_exchange_slabs_reference_(dev_ref, host_ref, step_plan, **slab_kw)
            torch.cuda.synchronize()

        _wait_reqs(fix, 8)
        assert (fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (None, 0)
        _assert_store_parity(dev_act, dev_ref, fix.host_store, host_ref)
        _assert_guards_0xab(((dev_act[1], guards1), (dev_act[2], guards2)))


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_split_multi_chunk_slabs_put_evict_and_d2h_only() -> None:
    """Verify non-blocking >3 slabs (2 copy chunks), put+evict swap, and D2H-only parity."""
    gen, host_init, dev_act, host_ref, dev_ref = _make_store_pair((512, 256, 128, 64), 12, 6, 9007)
    put_src = [_rand_bytes((4, w), gen, _DEV) for w in (512, 256, 128, 64)]
    plans: tuple[tuple[ExchangePlan, list[torch.Tensor] | None, dict[str, Any]], ...] = (
        (
            ExchangePlan(
                num_ops=_int32([3]),
                fetch_items=_int32([0, 1, 2]),
                evict_items=_int32([6, 7, -1]),
                dst_slots=_int32([0, 1, 2]),
                num_resident=2,
            ),
            None,
            {},
        ),
        (
            ExchangePlan(
                num_ops=_int32([3]),
                src_indices=_int32([0, 1, 2]),
                evict_items=_int32([8, 9, 10]),
                dst_slots=_int32([3, 4, -1]),
            ),
            put_src,
            {},
        ),
        (
            ExchangePlan(
                num_ops=_int32([2]), evict_items=_int32([11, 5]), dst_slots=_int32([5, 0])
            ),
            None,
            {},
        ),
        (
            ExchangePlan(num_ops=_int32([4]), fetch_items=_int32([0, 1, 3, 4]), num_resident=2),
            None,
            {"slot_start": 2, "slice_start": 2, "slice_len": 2},
        ),
    )

    with _host_mailbox_fixture(host_init, max_items=16, max_slabs=4, mode="bounce") as fix:
        for idx, (p, ps, extra_kw) in enumerate(plans):
            with capture_triton_launches() as sub_l:
                pend = cache_exchange_slabs_(
                    dev_act, fix.mailbox, p, put_sources=ps, non_blocking=True, **extra_kw
                )
            with capture_triton_launches() as cmp_l:
                pend.complete_()
            if idx == 0:
                assert (sub_l, cmp_l) == (
                    [_DOORBELL_KERNEL],
                    [_DOORBELL_KERNEL, _EXCHANGE_KERNEL, _EXCHANGE_KERNEL],
                )
            cache_exchange_slabs_reference_(dev_ref, host_ref, p, put_sources=ps, **extra_kw)

        torch.cuda.synchronize()
        _wait_reqs(fix, len(plans))
        assert (fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (None, 0)
        _assert_store_parity(dev_act, dev_ref, fix.host_store, host_ref)


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_split_single_stream_cuda_graph() -> None:
    """Verify single-stream CUDA Graph capture & replay with submit -> matmul -> complete."""
    _, host_g, dev_g, host_g_ref, dev_g_ref = _make_store_pair((1024,), 16, 8, 9003)
    with _host_mailbox_fixture(host_g, num_slots=2, max_items=16, mode="bounce") as fix_g:
        g_fi, g_ei, g_sl, g_n = _int32([0, 1]), _int32([8, 9]), _int32([0, 1]), _int32([2])
        comp_a = torch.randn((128, 128), device=_DEV, dtype=torch.bfloat16)
        comp_b = torch.randn((128, 128), device=_DEV, dtype=torch.bfloat16)
        comp_out = torch.zeros((128, 128), device=_DEV, dtype=torch.bfloat16)
        ex_plan = ExchangePlan(
            num_ops=g_n, fetch_items=g_fi, evict_items=g_ei, dst_slots=g_sl, num_resident=4
        )

        def _body() -> None:
            pending = cache_exchange_slabs_(dev_g, fix_g.mailbox, ex_plan, non_blocking=True)
            torch.matmul(comp_a, comp_b, out=comp_out)
            pending.complete_()

        s_main = torch.cuda.Stream(device=_DEV)
        s_main.wait_stream(torch.cuda.current_stream(_DEV))
        with torch.inference_mode(), torch.cuda.stream(s_main):
            _body()
        torch.cuda.synchronize()
        cache_exchange_slabs_reference_(dev_g_ref, host_g_ref, ex_plan)

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, stream=s_main):
            _body()

        exp_reqs = 1
        for step in range(6):
            if step == 3:
                g_n.fill_(0)
            else:
                g_n.fill_(2)
                g_fi.copy_(_int32([2 + step, 3 + step]))
                g_ei.copy_(_int32([10 + (step % 4), -1]))
                g_sl.copy_(_int32([step % 4, (step + 1) % 4]))
                exp_reqs += 1
            graph.replay()
            torch.cuda.synchronize()
            cache_exchange_slabs_reference_(dev_g_ref, host_g_ref, ex_plan)

        _wait_reqs(fix_g, exp_reqs)
        torch.testing.assert_close(comp_out, comp_a @ comp_b)
        assert (fix_g.gpu_fault(), int(fix_g.mailbox.state[2].item())) == (None, 0)
        _assert_store_parity(dev_g, dev_g_ref, fix_g.host_store, host_g_ref)


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_split_misuse_and_host_fault_safety() -> None:
    """Verify misuse, corrupted state, host faults, timeouts, and mutated num_ops never hang."""
    gen = torch.Generator(device="cpu").manual_seed(9004)
    host_data = [_rand_bytes((8, 256), gen)]
    plan = ExchangePlan(num_ops=_int32([2]), fetch_items=_int32([0, 1]), dst_slots=_int32([0, 1]))
    zero_plan = ExchangePlan(
        num_ops=_int32([0]), fetch_items=_int32([0, 1]), dst_slots=_int32([0, 1])
    )

    def _check_poison(
        action: Callable[[torch.Tensor, _MailboxHostFixture], object],
        *,
        exp_reqs: int | None = 0,
        exp_fault: tuple[int, int],
        **fix_kw: Any,
    ) -> None:
        with _host_mailbox_fixture(host_data, max_items=16, **fix_kw) as fix:
            slab = torch.full((4, 256), 0x33, dtype=torch.uint8, device=_DEV)
            action(slab, fix)
            torch.cuda.synchronize()
            if exp_reqs is not None and exp_reqs > 0:
                _wait_reqs(fix, exp_reqs)
            elif exp_reqs == 0:
                assert fix.reqs_handled == 0
            assert fix.gpu_fault() == exp_fault
            assert int(fix.mailbox.state[2].item()) == -2
            assert torch.all(slab == 0x33)
            # Worker thread must unblock cleanly on every GPU fault rather than hanging until close.
            fix._thread.join(timeout=2.0)
            assert not fix._thread.is_alive()

    # 1. Double submit, sync-while-pending, zero-work misuse, corrupted state, and host error.
    poison_cases: tuple[
        tuple[
            Callable[[torch.Tensor, _MailboxHostFixture], object],
            int | None,
            tuple[int, int],
            dict[str, Any],
        ],
        ...,
    ] = (
        (
            lambda sl, f: (
                (p1 := cache_exchange_slabs_([sl], f.mailbox, plan, non_blocking=True)),
                cache_exchange_slabs_([sl], f.mailbox, plan, non_blocking=True),
                p1.complete_(),
            ),
            None,
            (2, HOST_MAILBOX_FAULT_ACTIVE_IN_FLIGHT),
            {},
        ),
        (
            lambda sl, f: (
                (p1 := cache_exchange_slabs_([sl], f.mailbox, plan, non_blocking=True)),
                cache_exchange_slabs_([sl], f.mailbox, plan),
                p1.complete_(),
            ),
            None,
            (2, HOST_MAILBOX_FAULT_ACTIVE_IN_FLIGHT),
            {},
        ),
        (
            lambda sl, f: (
                cache_exchange_slabs_([sl], f.mailbox, zero_plan, non_blocking=True),
                cache_exchange_slabs_([sl], f.mailbox, plan, non_blocking=True),
            ),
            0,
            (1, HOST_MAILBOX_FAULT_ACTIVE_IN_FLIGHT),
            {},
        ),
        (
            lambda sl, f: (
                cache_exchange_slabs_([sl], f.mailbox, zero_plan, non_blocking=True),
                cache_exchange_slabs_([sl], f.mailbox, plan),
            ),
            0,
            (1, HOST_MAILBOX_FAULT_ACTIVE_IN_FLIGHT),
            {},
        ),
        (
            lambda sl, f: (
                (p := cache_exchange_slabs_([sl], f.mailbox, zero_plan, non_blocking=True)),
                f.mailbox.state[2].fill_(0),  # unpaired GPU state (0) latches poison
                p.complete_(),
            ),
            0,
            (1, HOST_MAILBOX_FAULT_INVALID_PENDING),
            {},
        ),
        (
            lambda sl, f: (
                (p := cache_exchange_slabs_([sl], f.mailbox, zero_plan, non_blocking=True)),
                f.mailbox.state[2].fill_(-3),  # corrupted pending range (-4..-3)
                p.complete_(),
            ),
            0,
            (1, HOST_MAILBOX_FAULT_INVALID_PENDING),
            {},
        ),
        (
            lambda sl, f: cache_exchange_slabs_(
                [sl], f.mailbox, plan, non_blocking=True
            ).complete_(),
            1,
            (1, HOST_MAILBOX_FAULT_HOST_STATUS),
            {"fail_on_seq": 1},
        ),
    )
    for action, exp_reqs, exp_fault, fix_kw in poison_cases:
        _check_poison(action, exp_reqs=exp_reqs, exp_fault=exp_fault, **fix_kw)

    # 2. Frozen host times out in complete_ (with timeout_ns override), then short-circuits.
    with _host_mailbox_fixture(host_data, max_items=16, freeze=True) as fix:
        slab = torch.full((4, 256), 0x33, dtype=torch.uint8, device=_DEV)
        for max_ms, override in ((2000.0, 20_000_000), (15.0, None)):
            t0 = time.monotonic()
            cache_exchange_slabs_([slab], fix.mailbox, plan, non_blocking=True).complete_(
                timeout_ns=override
            )
            torch.cuda.synchronize()
            assert (
                fix.gpu_fault(),
                int(fix.mailbox.state[2].item()),
                (time.monotonic() - t0) * 1000.0 < max_ms,
            ) == ((1, HOST_MAILBOX_FAULT_ACK_TIMEOUT), -2, True)

    # 3. Mutated num_ops->0 still rings done_seq; stalled free_gen in submit (gen>0) times out.
    with _host_mailbox_fixture(host_data, num_slots=2, max_items=16) as fix:
        slab, mut_n = torch.full((4, 256), 0x33, dtype=torch.uint8, device=_DEV), _int32([2])
        mut_plan = ExchangePlan(num_ops=mut_n, fetch_items=_int32([0, 1]), dst_slots=_int32([0, 1]))
        for exp_seq in (1, 2):
            mut_n.fill_(2)
            p = cache_exchange_slabs_([slab], fix.mailbox, mut_plan, non_blocking=True)
            mut_n.fill_(0)
            p.complete_()
            _wait_reqs(fix, exp_seq)
        assert (fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (None, 0)

        ctypes.c_int64.from_address(fix._ring.host_ptr + fix.specs.off_free_gen).value = 0
        t0 = time.monotonic()
        cache_exchange_slabs_(
            [slab], fix.mailbox, plan, timeout_ns=20_000_000, non_blocking=True
        ).complete_()
        torch.cuda.synchronize()
        assert (
            fix.gpu_fault(),
            int(fix.mailbox.state[2].item()),
            fix.reqs_handled,
            (time.monotonic() - t0) * 1000.0 < 2000.0,
            bool(torch.all(slab == 0x33)),
        ) == ((3, HOST_MAILBOX_FAULT_FREE_GEN_TIMEOUT), -2, 2, True, True)
        fix._thread.join(timeout=2.0)
        assert not fix._thread.is_alive()


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_split_stale_handle_rejected_cleanly() -> None:
    """Stale PendingExchange raises RuntimeError without corrupting or poisoning newer work."""
    gen = torch.Generator(device="cpu").manual_seed(9008)
    host_data = [_rand_bytes((8, 256), gen)]
    p1_plan = ExchangePlan(
        num_ops=_int32([2]), fetch_items=_int32([0, 1]), dst_slots=_int32([0, 1])
    )
    p2_plan = ExchangePlan(
        num_ops=_int32([2]), fetch_items=_int32([2, 3]), dst_slots=_int32([0, 1])
    )

    with _host_mailbox_fixture(host_data, max_items=16, mode="bounce") as fix:
        slab1 = torch.full((4, 256), 0x33, dtype=torch.uint8, device=_DEV)
        slab2 = torch.full((4, 256), 0x44, dtype=torch.uint8, device=_DEV)

        # Complete p1, submit p2, then mistakenly call p1.complete_() -> must not consume p2.
        p1 = cache_exchange_slabs_([slab1], fix.mailbox, p1_plan, non_blocking=True)
        p1.complete_()
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)
        snap1 = slab1.clone()

        p2 = cache_exchange_slabs_([slab2], fix.mailbox, p2_plan, non_blocking=True)
        _expect_error("already been called", p1.complete_, RuntimeError)
        p2.complete_()
        torch.cuda.synchronize()
        _wait_reqs(fix, 2)
        assert (fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (None, 0)
        assert torch.equal(slab1, snap1)
        assert torch.equal(slab2[:2].cpu(), host_data[0][2:4])

        # Host-less VRAM-only put handles also reject double completion cleanly.
        p_vram = cache_exchange_slabs_(
            [slab1],
            fix.mailbox,
            ExchangePlan(num_ops=_int32([1]), dst_slots=_int32([3])),
            put_sources=[torch.full((1, 256), 0x77, dtype=torch.uint8, device=_DEV)],
            non_blocking=True,
        )
        p_vram.complete_()
        _expect_error("already been called", p_vram.complete_, RuntimeError)


@triton.jit
def _pdl_delayed_write_num_ops_kernel(num_ops_ptr, val, delay_ns):
    """Preceding SM120+ PDL primary that signals dependents before finishing its global write."""
    tl.extra.cuda.gdc_launch_dependents()
    tl.inline_asm_elementwise(
        asm="nanosleep.u32 $1;",
        constraints="=r,r",
        args=[delay_ns],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.store(num_ops_ptr, val)


@pytest.mark.gpu
@pytest.mark.skipif(not sm12x_available(), reason="requires NVIDIA SM120+ PDL hardware")
def test_gpu_exchange_doorbell_waits_for_preceding_pdl_producer() -> None:
    """Primary-only mailbox doorbell must not launch early behind a preceding PDL producer."""
    gen = torch.Generator(device="cpu").manual_seed(9006)
    host_data = [_rand_bytes((8, 256), gen)]
    f_ids, dst_slots, num_ops = _int32([3]), _int32([0]), _int32([0])
    plan = ExchangePlan(num_ops=num_ops, fetch_items=f_ids, dst_slots=dst_slots)

    with _host_mailbox_fixture(host_data, max_items=16, mode="bounce") as fix:
        dev_slab = torch.full((4, 256), 0x22, dtype=torch.uint8, device=_DEV)
        _pdl_delayed_write_num_ops_kernel[(1,)](num_ops, 1, 1)
        cache_exchange_slabs_([dev_slab], fix.mailbox, plan)
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)

        # 1. Sync exchange behind a delayed PDL producer writing num_ops=1.
        for step in range(4):
            num_ops.zero_()
            dev_slab.fill_(0x22)
            _pdl_delayed_write_num_ops_kernel[(1,)](num_ops, 1, 500_000)
            cache_exchange_slabs_([dev_slab], fix.mailbox, plan)
            torch.cuda.synchronize()
            assert torch.equal(dev_slab[0].cpu(), host_data[0][3]), f"sync race on step {step}"

        # 2. Non-blocking complete_ behind an intervening delayed PDL compute kernel.
        num_ops.fill_(1)
        for step in range(4):
            dev_slab.fill_(0x22)
            pending = cache_exchange_slabs_([dev_slab], fix.mailbox, plan, non_blocking=True)
            num_ops.zero_()
            _pdl_delayed_write_num_ops_kernel[(1,)](num_ops, 1, 500_000)
            pending.complete_()
            torch.cuda.synchronize()
            assert torch.equal(dev_slab[0].cpu(), host_data[0][3]), f"complete race on step {step}"

        assert (fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (None, 0)


def _record_exchange_grids(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    """Record ``slot_cache_exchange_slabs_u32_kernel`` launch grids via Triton's public ``run``."""
    grids: list[tuple[int, ...]] = []
    orig_run: Any = triton.runtime.JITFunction.run

    def _recording_run(self: object, *args: object, grid: object, **kwargs: object) -> object:
        name = getattr(getattr(self, "fn", None), "__name__", "")
        if name == _EXCHANGE_KERNEL and isinstance(grid, tuple):
            grids.append(tuple(int(g) for g in grid))
        return orig_run(self, *args, grid=grid, **kwargs)

    monkeypatch.setattr(triton.runtime.JITFunction, "run", _recording_run)
    return grids


def _assert_emulated_32mp_dispatch(
    fix: _MailboxHostFixture,
    grids: list[tuple[int, ...]],
    slab: ExchangeSlabOperands,
    *,
    expected_bytes: torch.Tensor,
    ids: torch.Tensor,
    has_host: bool,
    expected_grid: int,
    expected_num_mps: int,
    expected_reqs: int | None = None,
    explicit_target: AcceleratorTarget | None = None,
) -> None:
    """Verify ``launch_exchange_slabs`` MP/host forwarding and execution at a 32-MP grid cap."""
    live_target = AcceleratorTarget.from_device(_DEV)
    real_be: Any = (
        nvidia_slot_cache_backend.BACKEND
        if live_target.is_nvidia_cuda
        else amd_slot_cache_backend.BACKEND
    )
    seen: list[SlotCacheInputs] = []

    class _Probe32MpBackend:
        def plan_ewma(self, target: AcceleratorTarget, inputs: SlotCacheInputs) -> Any:
            return real_be.plan_ewma(target, inputs)

        def plan_s3_fifo(self, target: AcceleratorTarget, inputs: SlotCacheInputs) -> Any:
            return real_be.plan_s3_fifo(target, inputs)

        def plan_transfer(
            self, target: AcceleratorTarget, inputs: SlotCacheInputs
        ) -> SlotCacheTransferPlan:
            seen.append(inputs)
            return real_be.plan_transfer(target, replace(inputs, num_multiprocessors=32))

    n_items = int(ids.shape[0])
    slab.slab.zero_()
    grids.clear()
    slot_cache_dispatch.launch_exchange_slabs(
        (slab,),
        ring_ptr=fix.mailbox.ring_ptr,
        mailbox_state=fix.mailbox.state,
        scratch_ptrs=fix.mailbox.scratch_ptrs,
        fetch_items=ids if has_host else None,
        evict_items=None,
        slots=ids,
        src_indices=None,
        num_ops=_int32([n_items]),
        num_vram_slots=n_items,
        plan_cap=n_items,
        num_item_bytes=0,
        num_put_rows=n_items if slab.put_source is not None else 0,
        num_ring_slots=fix.mailbox.specs.num_slots,
        max_items=fix.mailbox.specs.max_items,
        max_slabs=fix.mailbox.specs.max_slabs,
        slot_start=0,
        slice_start=0,
        slice_len=n_items,
        tag=0,
        flags=0,
        timeout_ns=fix.mailbox.timeout_ns,
        target=explicit_target,
        backend=_Probe32MpBackend(),
    )
    torch.cuda.synchronize()
    if expected_reqs is not None:
        _wait_reqs(fix, expected_reqs)
    assert torch.equal(slab.slab.cpu(), expected_bytes.cpu())
    assert (seen[-1].has_host, seen[-1].num_multiprocessors) == (has_host, expected_num_mps)
    assert grids == [(expected_grid,)]
    assert (fix.gpu_fault(), int(fix.mailbox.state[2].item())) == (None, 0)


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_grid_scales_by_live_mp_count_tile_size_and_host_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slab-exchange grid respects live MP cap, small-tile floor, VRAM width, and 32-MP dispatch."""
    live_target = AcceleratorTarget.from_device(_DEV)
    num_mps = device_multiprocessor_count(_DEV)
    assert num_mps > 0
    mp_quarter = min(32, max(4, num_mps // 4))
    full_cap = min(32, max(4, num_mps))
    exp_kv = min(32, max(4, num_mps // 4, min((64 * 1024 + 2176 - 1) // 2176, num_mps // 2)))
    grids = _record_exchange_grids(monkeypatch)
    gen = torch.Generator(device="cpu").manual_seed(9007)

    # 1. Large host slab (8 x 64 KiB -> 32 tiles) & VRAM-only put_sources.
    host_large = [_rand_bytes((8, 65536), gen)]
    with _host_mailbox_fixture(host_large, max_items=16, mode="pinned") as fix:
        dev_large = torch.zeros((8, 65536), dtype=torch.uint8, device=_DEV)
        large_ids = _int32(list(range(8)))
        grids.clear()
        cache_exchange_slabs_(
            [dev_large],
            fix.mailbox,
            ExchangePlan(num_ops=_int32([8]), fetch_items=large_ids, dst_slots=large_ids),
        )
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)
        assert torch.equal(dev_large.cpu(), host_large[0])
        assert grids == [(mp_quarter,)]

        _assert_emulated_32mp_dispatch(
            fix,
            grids,
            ExchangeSlabOperands(dev_large, None, 65536, 65536),
            expected_bytes=host_large[0],
            ids=large_ids,
            has_host=True,
            expected_grid=8,
            expected_num_mps=num_mps,
            expected_reqs=2,
        )

        put_src = torch.randint(1, 256, (8, 65536), dtype=torch.uint8, device=_DEV)
        dev_large.zero_()
        grids.clear()
        cache_exchange_slabs_(
            [dev_large],
            fix.mailbox,
            ExchangePlan(num_ops=_int32([8]), dst_slots=large_ids),
            put_sources=[put_src],
        )
        torch.cuda.synchronize()
        assert torch.equal(dev_large, put_src)
        assert grids == [(full_cap,)]

        _assert_emulated_32mp_dispatch(
            fix,
            grids,
            ExchangeSlabOperands(
                dev_large, None, 65536, 65536, put_source=put_src, put_stride=65536
            ),
            expected_bytes=put_src,
            ids=large_ids,
            has_host=False,
            expected_grid=32,
            expected_num_mps=0,
            explicit_target=live_target,
        )

    # 2. Small KV pages (64 x 2176 B -> 2.1 KiB/tile): Little's-Law floor up to 50% MPs.
    host_kv = [_rand_bytes((64, 2176), gen)]
    with _host_mailbox_fixture(host_kv, max_items=64, mode="pinned") as fix:
        dev_kv = torch.zeros((64, 2176), dtype=torch.uint8, device=_DEV)
        kv_ids = _int32(list(range(64)))
        grids.clear()
        cache_exchange_slabs_(
            [dev_kv],
            fix.mailbox,
            ExchangePlan(num_ops=_int32([64]), fetch_items=kv_ids, dst_slots=kv_ids),
        )
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)
        assert torch.equal(dev_kv.cpu(), host_kv[0])
        assert grids == [(exp_kv,)]

        _assert_emulated_32mp_dispatch(
            fix,
            grids,
            ExchangeSlabOperands(dev_kv, None, 2176, 2176),
            expected_bytes=host_kv[0],
            ids=kv_ids,
            has_host=True,
            expected_grid=16,
            expected_num_mps=num_mps,
            expected_reqs=2,
        )


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_timeout_publishes_host_fault_and_unblocks_worker() -> None:
    """GPU timeout publishes packed (seq, code) to ring[off_fault] without any GPU sync."""
    gen = torch.Generator(device="cpu").manual_seed(961)
    host_data = [_rand_bytes((8, 256), gen)]
    dev_slab = torch.full((4, 256), 0x33, dtype=torch.uint8, device=_DEV)
    plan = ExchangePlan(
        num_ops=_int32([2]), fetch_items=_int32([0, 1]), dst_slots=_int32([0, 1]), num_resident=2
    )
    on_req_seen, release_ack = threading.Event(), threading.Event()
    live = set(range(8))

    with _host_mailbox_fixture(
        host_data,
        max_items=16,
        timeout_ns=20_000_000,
        gate=("pre_ack", on_req_seen, release_ack),
        exclusive_live=live,
    ) as fix:
        try:
            cache_exchange_slabs_([dev_slab], fix.mailbox, plan)
            assert on_req_seen.wait(timeout=2.0)

            # Even while the worker is still blocked before ack, main thread observes the GPU
            # timeout in mapped host memory with zero GPU synchronizations.
            assert _wait_fault(fix) == (1, HOST_MAILBOX_FAULT_ACK_TIMEOUT)

            # Releasing ack late must unblock the worker cleanly without mutating exclusive_live.
            release_ack.set()
            fix._thread.join(timeout=2.0)
            assert not fix._thread.is_alive(), "worker deadlocked waiting on done_seq after timeout"
            assert fix.exclusive_live == set(range(8))
            assert fix.reqs_handled == 0
            assert int(fix.mailbox.state[2].item()) == -2
            assert torch.all(dev_slab == 0x33)
        finally:
            release_ack.set()


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_completed_seq_commits_before_next_seq_fault_and_null_ring_guard() -> None:
    """Verify seq N done_seq+D2H happen-before seq N+1 fault, and ring_ptr=0 faults safely."""
    # 1. Back-to-back seq 1 (bounce swap + exclusive_live) and immediately-faulting seq 2:
    # pause worker after ack_seq=1 until seq 2 latches ring[off_fault] with zero GPU syncs.
    _, host_init, dev_act, host_ref, dev_ref = _make_store_pair((256,), 8, 4, 962, hi=250)
    plan1 = ExchangePlan(
        num_ops=_int32([2]),
        fetch_items=_int32([0, 1]),
        evict_items=_int32([4, 5]),
        dst_slots=_int32([0, 1]),
        num_resident=2,
    )
    plan2 = ExchangePlan(
        num_ops=_int32([2]),
        fetch_items=_int32([2, 3]),
        dst_slots=_int32([2, 3]),
        num_resident=2,
    )
    on_acked, release_done = threading.Event(), threading.Event()
    live = {0, 1, 2, 3}
    with _host_mailbox_fixture(
        host_init,
        max_items=16,
        mode="bounce",
        exclusive_live=live,
        gate=("post_ack", on_acked, release_done),
    ) as fix:
        try:
            cache_exchange_slabs_(dev_act, fix.mailbox, plan1)
            cache_exchange_slabs_(dev_act, fix.mailbox, plan2, timeout_ns=0)
            assert on_acked.wait(timeout=2.0)

            assert _wait_fault(fix) == (2, HOST_MAILBOX_FAULT_ACK_TIMEOUT)
            # Hardware release-acquire invariant: slot 0's done_seq=1 is already visible.
            done0 = ctypes.c_int64.from_address(fix._ring.host_ptr + fix.specs.off_done_seq).value
            assert done0 == 1

            release_done.set()
            fix._thread.join(timeout=2.0)
            assert not fix._thread.is_alive()
            torch.cuda.synchronize()

            cache_exchange_slabs_reference_(dev_ref, host_ref, plan1)
            assert fix.reqs_handled == 1
            assert fix.exclusive_live == {2, 3, 4, 5}
            assert int(fix.mailbox.state[2].item()) == -2
            assert torch.equal(dev_act[0], dev_ref[0])
            assert torch.equal(fix.host_store[0][4:6], host_ref[0][4:6])
        finally:
            release_done.set()

    # 2. ring_ptr == 0 guard in _latch_doorbell_fault: poisons state[2]=-2 without NULL deref.
    specs = host_mailbox_specs(num_slots=2, max_items=16, max_slabs=1)
    slab = torch.full((4, 256), 0x44, dtype=torch.uint8, device=_DEV)
    zero_plan = ExchangePlan(
        num_ops=_int32([0]), fetch_items=_int32([0, 1]), dst_slots=_int32([0, 1])
    )
    for case in ("active_in_flight", "invalid_pending"):
        mb = HostMailbox(
            device=_DEV, ring_ptr=torch.zeros((1,), dtype=torch.int64, device=_DEV), specs=specs
        )
        p = cache_exchange_slabs_([slab], mb, zero_plan, non_blocking=True)
        if case == "active_in_flight":
            cache_exchange_slabs_([slab], mb, zero_plan, non_blocking=True)
        else:
            mb.state[2].fill_(0)
        p.complete_()
        torch.cuda.synchronize()
        assert int(mb.state[2].item()) == -2
        assert torch.all(slab == 0x44)
