"""Unit, parity, fault-safety, compile, CUDA Graph, and end-to-end tests for ``HostMailbox``."""

from __future__ import annotations

import ctypes
import pathlib
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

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
    ExchangePlan,
    HostMailbox,
    HostMailboxSpecs,
    SlotDirectory,
    cache_build_wave_map_,
    cache_exchange_slabs_,
    cache_plan_fetch_,
    cache_plan_put_,
    cache_plan_waves_,
    host_mailbox_specs,
)
from piper_kernels.cache._slot_cache.contracts import HOST_MAILBOX_MAX_ITEMS
from piper_kernels.cache._slot_cache.reference import (
    cache_build_wave_map_reference_,
    cache_exchange_slabs_reference_,
    cache_plan_waves_reference_,
)

_HAS_GPU = sm80_plus_available() or rdna4_available()
_GPU = pytest.mark.skipif(
    not _HAS_GPU, reason="requires NVIDIA SM80+ or AMD RDNA4 (gfx1200/gfx1201) GPU"
)


# ---------------------------------------------------------------------------
# Portable mapped-host runtime FFI & polling host worker test fixture
# ---------------------------------------------------------------------------


def _load_runtime_ffi() -> tuple[str, ctypes.CDLL]:
    """Load the active CUDA or HIP runtime library across Linux and Windows."""
    torch_root = pathlib.Path(torch.__file__).parent.parent
    is_win = sys.platform == "win32"
    if getattr(torch.version, "hip", None) is not None:
        pattern = "amdhip64*.dll" if is_win else "libamdhip64.so*"
        fallback = "amdhip64.dll" if is_win else "libamdhip64.so"
        candidates = sorted(torch_root.rglob(pattern))
        lib = ctypes.CDLL(str(candidates[0]) if candidates else fallback)
        lib.hipHostMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        lib.hipHostFree.argtypes = [ctypes.c_void_p]
        lib.hipHostGetDevicePointer.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        return "hip", lib

    pattern = "cudart64_*.dll" if is_win else "libcudart.so*"
    fallback = "cudart64_12.dll" if is_win else "libcudart.so"
    candidates = sorted(torch_root.rglob(pattern))
    lib = ctypes.CDLL(str(candidates[0]) if candidates else fallback)
    lib.cudaHostAlloc.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
    lib.cudaHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    return "cuda", lib


class _MappedHostBuffer:
    """Zero-copy GPU-mapped host allocation backed by ``cudaHostAlloc`` / ``hipHostMalloc``."""

    def __init__(self, nbytes: int, *, backend: str, rt: ctypes.CDLL) -> None:
        self._backend = backend
        self._rt = rt
        self._nbytes = max(1, int(nbytes))
        self._host_vp = ctypes.c_void_p()
        self._dev_vp = ctypes.c_void_p()
        if backend == "hip":
            # Portable | Mapped | Coherent (required on RDNA4 for PCIe polling coherence).
            err = rt.hipHostMalloc(
                ctypes.byref(self._host_vp), self._nbytes, 0x01 | 0x02 | 0x40000000
            )
            assert err == 0, f"hipHostMalloc failed with {err}"
            err = rt.hipHostGetDevicePointer(ctypes.byref(self._dev_vp), self._host_vp, 0)
            assert err == 0, f"hipHostGetDevicePointer failed with {err}"
        else:
            err = rt.cudaHostAlloc(ctypes.byref(self._host_vp), self._nbytes, 0x01 | 0x02)
            assert err == 0, f"cudaHostAlloc failed with {err}"
            err = rt.cudaHostGetDevicePointer(ctypes.byref(self._dev_vp), self._host_vp, 0)
            assert err == 0, f"cudaHostGetDevicePointer failed with {err}"
        assert self._host_vp.value is not None
        assert self._dev_vp.value is not None
        self.host_ptr: int = int(self._host_vp.value)
        self.dev_ptr: int = int(self._dev_vp.value)
        ctypes.memset(self.host_ptr, 0, self._nbytes)
        self._ctype_buf = (ctypes.c_uint8 * self._nbytes).from_address(self.host_ptr)
        self.tensor: torch.Tensor = torch.frombuffer(self._ctype_buf, dtype=torch.uint8)

    def free(self) -> None:
        if self._host_vp.value:
            self.tensor = torch.empty((0,), dtype=torch.uint8)
            self._ctype_buf = (ctypes.c_uint8 * 0)()
            if self._backend == "hip":
                self._rt.hipHostFree(self._host_vp)
            else:
                self._rt.cudaFreeHost(self._host_vp)
            self._host_vp = ctypes.c_void_p()
            self.host_ptr = 0
            self.dev_ptr = 0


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
    ) -> None:
        assert mode in ("pinned", "bounce")
        self._backend, self._rt = _load_runtime_ffi()
        self.specs = specs
        self.mode = mode
        self.fail_on_seq = fail_on_seq
        self.freeze = freeze
        self.exclusive_live: set[int] | None = (
            None if exclusive_live is None else set(exclusive_live)
        )
        self.reqs_handled = 0
        self.seen_tags: list[int] = []
        self.seen_flags: list[int] = []
        self.seen_num_slabs: list[int] = []
        self.seen_promoted_masks: list[tuple[int, int, int, int]] = []
        self.error: BaseException | None = None
        self._allocs: list[_MappedHostBuffer] = []
        self._item_bytes_cpu = (
            [None] * len(host_store) if item_bytes_cpu is None else list(item_bytes_cpu)
        )

        # Ensure CUDA context is initialized on the active device before mapped allocations.
        torch.cuda.set_device(device)
        self._ring = _MappedHostBuffer(specs.ring_bytes, backend=self._backend, rt=self._rt)
        self._allocs.append(self._ring)

        self.host_store: list[torch.Tensor] = []
        self._slab_bytes = [int(t.shape[1]) for t in host_store]
        self._pinned_slab_bufs: list[_MappedHostBuffer] = []
        self._bounce_fetch: list[list[_MappedHostBuffer]] = []
        self._bounce_evict: list[list[_MappedHostBuffer]] = []

        if mode == "pinned":
            for src in host_store:
                n_items, sb = int(src.shape[0]), int(src.shape[1])
                buf = _MappedHostBuffer(n_items * sb, backend=self._backend, rt=self._rt)
                self._allocs.append(buf)
                self._pinned_slab_bufs.append(buf)
                view = buf.tensor[: n_items * sb].view(n_items, sb)
                view.copy_(src)
                self.host_store.append(view)
        else:
            for src in host_store:
                self.host_store.append(src.clone())
            for _ in range(specs.num_slots):
                f_slabs: list[_MappedHostBuffer] = []
                e_slabs: list[_MappedHostBuffer] = []
                for sb in self._slab_bytes:
                    fb = _MappedHostBuffer(specs.max_items * sb, backend=self._backend, rt=self._rt)
                    eb = _MappedHostBuffer(specs.max_items * sb, backend=self._backend, rt=self._rt)
                    self._allocs.extend([fb, eb])
                    f_slabs.append(fb)
                    e_slabs.append(eb)
                self._bounce_fetch.append(f_slabs)
                self._bounce_evict.append(e_slabs)

        self.mailbox = HostMailbox(
            device=device,
            ring_ptr=torch.tensor([self._ring.dev_ptr], dtype=torch.int64, device=device),
            specs=specs,
            timeout_ns=timeout_ns,
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _populate_slot_ptrs(
        self,
        slot_addr: int,
        s_idx: int,
        num_slabs: int,
        f_ids: list[int],
        e_ids: list[int],
    ) -> None:
        sp = self.specs
        src_arr = (ctypes.c_uint64 * (sp.max_slabs * sp.max_items)).from_address(
            slot_addr + sp.off_src_ptrs
        )
        dst_arr = (ctypes.c_uint64 * (sp.max_slabs * sp.max_items)).from_address(
            slot_addr + sp.off_dst_ptrs
        )
        for s in range(num_slabs):
            sb = self._slab_bytes[s]
            n_store = int(self.host_store[s].shape[0])
            row_off = s * sp.max_items
            for i, fi in enumerate(f_ids):
                if 0 <= fi < n_store:
                    if self.mode == "pinned":
                        src_arr[row_off + i] = self._pinned_slab_bufs[s].dev_ptr + fi * sb
                    else:
                        fb = self._bounce_fetch[s_idx][s]
                        fb.tensor[i * sb : (i + 1) * sb].copy_(self.host_store[s][fi])
                        src_arr[row_off + i] = fb.dev_ptr + i * sb
                else:
                    src_arr[row_off + i] = 0
            for i, ei in enumerate(e_ids):
                if 0 <= ei < n_store:
                    if self.mode == "pinned":
                        dst_arr[row_off + i] = self._pinned_slab_bufs[s].dev_ptr + ei * sb
                    else:
                        dst_arr[row_off + i] = self._bounce_evict[s_idx][s].dev_ptr + i * sb
                else:
                    dst_arr[row_off + i] = 0

    def _drain_bounce_evicts(self, s_idx: int, num_slabs: int, e_ids: list[int]) -> None:
        for s in range(num_slabs):
            sb = self._slab_bytes[s]
            n_store = int(self.host_store[s].shape[0])
            eb = self._bounce_evict[s_idx][s]
            ib = self._item_bytes_cpu[s]
            for i, ei in enumerate(e_ids):
                if 0 <= ei < n_store:
                    nb = sb if ib is None else min(max(int(ib[ei]), 0), sb)
                    if nb > 0:
                        self.host_store[s][ei, :nb].copy_(eb.tensor[i * sb : i * sb + nb])

    def _apply_exclusive_post_done(
        self, f_ids: list[int], e_ids: list[int], pm: tuple[int, int, int, int]
    ) -> None:
        live = self.exclusive_live
        if live is None:
            return
        n_store = int(self.host_store[0].shape[0])
        for ei in e_ids:
            if 0 <= ei < n_store:
                live.add(ei)
        for i, fi in enumerate(f_ids):
            if 0 <= fi < n_store and ((pm[i >> 6] >> (i & 63)) & 1):
                if fi not in live:
                    raise AssertionError(f"exclusive delete of non-live host item {fi}")
                live.remove(fi)
                for h_slab in self.host_store:
                    h_slab[fi].fill_(0xEE)

    def _handle_one_slot(self, slot_addr: int, next_seq: int, s_idx: int, gen: int) -> bool:
        sp = self.specs
        num_fetch = ctypes.c_int32.from_address(slot_addr + sp.off_num_fetch).value
        num_evict = ctypes.c_int32.from_address(slot_addr + sp.off_num_evict).value
        num_slabs = ctypes.c_int32.from_address(slot_addr + sp.off_num_slabs).value
        pm_arr = (ctypes.c_uint64 * 4).from_address(slot_addr + sp.off_promoted_mask)
        pm = (int(pm_arr[0]), int(pm_arr[1]), int(pm_arr[2]), int(pm_arr[3]))
        self.seen_tags.append(ctypes.c_int32.from_address(slot_addr + sp.off_tag).value)
        self.seen_flags.append(ctypes.c_int32.from_address(slot_addr + sp.off_flags).value)
        self.seen_num_slabs.append(num_slabs)
        self.seen_promoted_masks.append(pm)

        if self.fail_on_seq is not None and next_seq == self.fail_on_seq:
            ctypes.c_int32.from_address(slot_addr + sp.off_status).value = -7
            ctypes.c_int64.from_address(slot_addr + sp.off_ack_seq).value = next_seq
            self.reqs_handled += 1
            return True

        f_arr = (ctypes.c_int32 * sp.max_items).from_address(slot_addr + sp.off_fetch_items)
        e_arr = (ctypes.c_int32 * sp.max_items).from_address(slot_addr + sp.off_evict_items)
        f_ids = [int(f_arr[i]) for i in range(num_fetch)]
        e_ids = [int(e_arr[i]) for i in range(num_evict)]
        if self.exclusive_live is not None:
            for fi in f_ids:
                if fi >= 0 and fi not in self.exclusive_live:
                    raise AssertionError(f"GPU fetched deleted/missing host item {fi}")
        self._populate_slot_ptrs(slot_addr, s_idx, num_slabs, f_ids, e_ids)

        ctypes.c_int32.from_address(slot_addr + sp.off_status).value = 0
        ctypes.c_int64.from_address(slot_addr + sp.off_ack_seq).value = next_seq

        while not self._stop.is_set():
            if ctypes.c_int64.from_address(slot_addr + sp.off_done_seq).value == next_seq:
                break
        if self._stop.is_set():
            return False

        if self.mode == "bounce" and num_evict > 0:
            self._drain_bounce_evicts(s_idx, num_slabs, e_ids)
        self._apply_exclusive_post_done(f_ids, e_ids, pm)
        ctypes.c_int64.from_address(slot_addr + sp.off_free_gen).value = gen + 1
        self.reqs_handled += 1
        return True

    @torch.inference_mode()
    def _run(self) -> None:
        sp = self.specs
        base = self._ring.host_ptr
        next_seq = 1
        idle_spins = 0
        try:
            while not self._stop.is_set():
                if self.freeze:
                    time.sleep(0.001)
                    continue
                s_idx = (next_seq - 1) % sp.num_slots
                gen = (next_seq - 1) // sp.num_slots
                slot_addr = base + s_idx * sp.slot_bytes
                if ctypes.c_int64.from_address(slot_addr + sp.off_req_seq).value != next_seq:
                    idle_spins += 1
                    if idle_spins > 200:
                        time.sleep(0.00005)
                    continue
                idle_spins = 0
                if not self._handle_one_slot(slot_addr, next_seq, s_idx, gen):
                    break
                next_seq += 1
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


@contextmanager
def _host_mailbox_fixture(  # noqa: PLR0913 - test harness fixture options
    *,
    device: torch.device,
    host_store: list[torch.Tensor],
    num_slots: int = 2,
    max_items: int = 64,
    max_slabs: int = 3,
    mode: str = "pinned",
    item_bytes_cpu: Sequence[list[int] | None] | None = None,
    timeout_ns: int = 2_000_000_000,
    fail_on_seq: int | None = None,
    freeze: bool = False,
    exclusive_live: set[int] | None = None,
) -> Iterator[_MailboxHostFixture]:
    specs = host_mailbox_specs(num_slots=num_slots, max_items=max_items, max_slabs=max_slabs)
    fix = _MailboxHostFixture(
        device=device,
        specs=specs,
        host_store=host_store,
        mode=mode,
        item_bytes_cpu=item_bytes_cpu,
        timeout_ns=timeout_ns,
        fail_on_seq=fail_on_seq,
        freeze=freeze,
        exclusive_live=exclusive_live,
    )
    try:
        yield fix
    finally:
        fix.close()


def _wait_reqs(fix: _MailboxHostFixture, expected: int) -> None:
    deadline = time.monotonic() + 2.0
    while fix.reqs_handled < expected and time.monotonic() < deadline:
        time.sleep(0.001)
    assert fix.reqs_handled == expected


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


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


# ---------------------------------------------------------------------------
# Pure-CPU / meta / FakeTensorMode contract & validation tests
# ---------------------------------------------------------------------------


def test_host_mailbox_specs_and_meta_fake_validation() -> None:
    """Validate HostMailboxSpecs layout alignment, meta construction, and error contracts."""
    specs = host_mailbox_specs(num_slots=2, max_items=64, max_slabs=3)
    assert isinstance(specs, HostMailboxSpecs)
    assert specs.num_slots == 2
    assert specs.max_items == 64
    assert specs.max_slabs == 3
    for off in (
        specs.off_req_seq,
        specs.off_ack_seq,
        specs.off_done_seq,
        specs.off_free_gen,
        specs.off_fetch_items,
        specs.off_evict_items,
        specs.off_src_ptrs,
        specs.off_dst_ptrs,
        specs.slot_bytes,
    ):
        assert off % 64 == 0
    assert specs.ring_bytes == specs.num_slots * specs.slot_bytes
    assert specs.off_promoted_mask == 32
    assert HOST_MAILBOX_MAX_ITEMS == 256
    assert specs.off_promoted_mask + (HOST_MAILBOX_MAX_ITEMS // 8) == specs.off_ack_seq
    assert specs.state_shape == (4,)
    assert specs.scratch_ptrs_shape == (6, 64)

    # Wide multi-slab specs up to max_slabs=16 succeed; 17 fails.
    wide_specs = host_mailbox_specs(num_slots=2, max_items=32, max_slabs=16)
    assert wide_specs.max_slabs == 16
    assert wide_specs.scratch_ptrs_shape == (32, 32)
    assert wide_specs.slot_bytes % 64 == 0

    with pytest.raises(ValueError, match="num_slots"):
        host_mailbox_specs(num_slots=0)
    with pytest.raises(ValueError, match="power of two"):
        host_mailbox_specs(max_items=48)
    with pytest.raises(ValueError, match="max_slabs"):
        host_mailbox_specs(max_slabs=17)
    with pytest.raises(TypeError, match="num_slots"):
        host_mailbox_specs(num_slots=True)  # type: ignore[arg-type]

    # CPU device rejected.
    with pytest.raises(ValueError, match="CUDA/ROCm GPU or meta"):
        HostMailbox(
            device="cpu",
            ring_ptr=torch.zeros((1,), dtype=torch.int64, device="cpu"),
            specs=specs,
        )

    # Meta-device construction & cache_exchange_slabs_ tracing (raw and ExchangePlan).
    m_ring = torch.empty((1,), dtype=torch.int64, device="meta")
    mb_meta = HostMailbox(device="meta", ring_ptr=m_ring, specs=specs)
    assert mb_meta.device.type == "meta"
    assert mb_meta.status.shape == (1,)

    slab_m = torch.empty((8, 128), dtype=torch.uint8, device="meta")
    put_m = torch.empty((4, 128), dtype=torch.uint8, device="meta")
    ids_m = torch.empty((4,), dtype=torch.int32, device="meta")
    num_m = torch.empty((1,), dtype=torch.int32, device="meta")
    cache_exchange_slabs_(
        [slab_m], mb_meta, num_ops=num_m, fetch_items=ids_m, evict_items=ids_m, slots=ids_m
    )
    cache_exchange_slabs_(
        [slab_m],
        mb_meta,
        plan=ExchangePlan(num_ops=num_m, evict_items=ids_m, src_indices=ids_m, dst_slots=ids_m),
        put_sources=[put_m],
    )

    with FakeTensorMode():
        f_ring = torch.empty((1,), dtype=torch.int64, device="cuda:0")
        mb_f = HostMailbox(device="cuda:0", ring_ptr=f_ring, specs=specs)
        f_slab = torch.empty((8, 256), dtype=torch.uint8, device="cuda:0")
        f_ids = torch.empty((4,), dtype=torch.int32, device="cuda:0")
        f_num = torch.empty((1,), dtype=torch.int32, device="cuda:0")
        cache_exchange_slabs_(
            [f_slab], mb_f, num_ops=f_num, fetch_items=f_ids, evict_items=f_ids, slots=f_ids
        )


def test_host_mailbox_exchange_meta_validation_errors() -> None:
    """Contradictory and out-of-range exchange arguments fail cleanly on meta tensors."""
    specs = host_mailbox_specs(num_slots=2, max_items=64, max_slabs=3)
    mb_meta = HostMailbox(
        device="meta", ring_ptr=torch.empty((1,), dtype=torch.int64, device="meta"), specs=specs
    )
    slab_m = torch.empty((8, 128), dtype=torch.uint8, device="meta")
    put_m = torch.empty((4, 128), dtype=torch.uint8, device="meta")
    ids_m = torch.empty((4,), dtype=torch.int32, device="meta")
    num_m = torch.empty((1,), dtype=torch.int32, device="meta")

    with pytest.raises(ValueError, match="plan or num_ops is required"):
        cache_exchange_slabs_([slab_m], mb_meta, fetch_items=ids_m)
    with pytest.raises(ValueError, match="at least one of"):
        cache_exchange_slabs_([slab_m], mb_meta, num_ops=num_m)
    with pytest.raises(ValueError, match="mutually exclusive"):
        cache_exchange_slabs_(
            [slab_m], mb_meta, num_ops=num_m, fetch_items=ids_m, put_sources=[put_m]
        )
    with pytest.raises(ValueError, match="src_indices requires put_sources"):
        cache_exchange_slabs_(
            [slab_m], mb_meta, num_ops=num_m, fetch_items=ids_m, src_indices=ids_m
        )
    with pytest.raises(ValueError, match="item_bytes requires fetch_items or evict_items"):
        cache_exchange_slabs_(
            [slab_m],
            mb_meta,
            num_ops=num_m,
            put_sources=[put_m],
            item_bytes=[torch.empty((16,), dtype=torch.int32, device="meta")],
        )
    with pytest.raises(ValueError, match="slot_start must be 0"):
        cache_exchange_slabs_(
            [slab_m], mb_meta, num_ops=num_m, fetch_items=ids_m, slots=ids_m, slot_start=2
        )
    with pytest.raises(ValueError, match="exceeds slabs slot capacity"):
        cache_exchange_slabs_(
            [slab_m], mb_meta, num_ops=num_m, fetch_items=ids_m, slot_start=6, slice_len=4
        )
    with pytest.raises(ValueError, match="slice_len"):
        cache_exchange_slabs_([slab_m], mb_meta, num_ops=num_m, fetch_items=ids_m, slice_len=-1)
    with pytest.raises(ValueError, match="num_resident"):
        cache_exchange_slabs_([slab_m], mb_meta, num_ops=num_m, fetch_items=ids_m, num_resident=-1)
    # Plans and explicit slices exceeding max_items are valid (auto-chunked at launch).
    big_ids_m = torch.empty((128,), dtype=torch.int32, device="meta")
    cache_exchange_slabs_([slab_m], mb_meta, num_ops=num_m, fetch_items=big_ids_m, slots=big_ids_m)
    cache_exchange_slabs_(
        [slab_m], mb_meta, num_ops=num_m, fetch_items=big_ids_m, slots=big_ids_m, slice_len=96
    )
    with pytest.raises(ValueError, match="multiple of 4"):
        cache_exchange_slabs_([slab_m], mb_meta, num_ops=num_m, fetch_items=ids_m, slot_bytes=[6])
    with pytest.raises(ValueError, match="number of slabs"):
        cache_exchange_slabs_(
            [slab_m, slab_m, slab_m, slab_m], mb_meta, num_ops=num_m, fetch_items=ids_m
        )


# ---------------------------------------------------------------------------
# Live GPU bidirectional exchange, zero-wakeup, and fault-safety tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_zero_work_and_vram_only_put_skip_host_wakeup() -> None:
    """count<=0, all -1 IDs, and non-evicting GPU puts complete on GPU with 0 host wakeups."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(111)
    host_data = [torch.randint(1, 255, (16, 256), generator=gen, dtype=torch.uint8)]
    dev_slab = torch.full((8, 256), 0x55, dtype=torch.uint8, device=dev)
    put_src = torch.randint(1, 255, (4, 256), generator=gen, dtype=torch.uint8).to(dev)

    with _host_mailbox_fixture(device=dev, host_store=host_data) as fix:
        # 1. num_ops == 0
        ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
        slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=torch.tensor([0], dtype=torch.int32, device=dev),
            fetch_items=ids,
            evict_items=ids,
            slots=slots,
        )
        # 2. slice_start >= num_ops
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=torch.tensor([2], dtype=torch.int32, device=dev),
            fetch_items=ids,
            slots=slots,
            slice_start=2,
            slice_len=2,
        )
        # 3. All -1 fetch/evict IDs
        neg = torch.full((4,), -1, dtype=torch.int32, device=dev)
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=torch.tensor([4], dtype=torch.int32, device=dev),
            fetch_items=neg,
            evict_items=neg,
            slots=slots,
        )
        assert torch.all(dev_slab == 0x55)

        # 4. VRAM-only put_sources (evict_items=None AND evict_items all -1): 0 CPU wakeups!
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=torch.tensor([2], dtype=torch.int32, device=dev),
            put_sources=[put_src],
            slots=slots,
        )
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=torch.tensor([2], dtype=torch.int32, device=dev),
            put_sources=[put_src],
            src_indices=torch.tensor([2, 3, -1, -1], dtype=torch.int32, device=dev),
            evict_items=neg,
            slots=torch.tensor([4, 5, -1, -1], dtype=torch.int32, device=dev),
        )
        torch.cuda.synchronize()
        assert fix.reqs_handled == 0
        assert int(fix.mailbox.status.item()) == 0
        assert torch.equal(dev_slab[0:2], put_src[0:2])
        assert torch.equal(dev_slab[4:6], put_src[2:4])
        assert torch.all(dev_slab[2:4] == 0x55)


def _build_three_slab_swap_fixture(
    dev: torch.device, gen: torch.Generator
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor | None],
    list[int],
    list[torch.Tensor | None],
    list[list[int] | None],
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    num_items, num_vram_slots, guard_bytes = 24, 10, 64
    h0 = torch.randint(1, 255, (num_items, 20480), generator=gen, dtype=torch.uint8)
    h1 = torch.randint(1, 255, (num_items, 4096), generator=gen, dtype=torch.uint8)
    h2 = torch.randint(1, 255, (num_items, 768), generator=gen, dtype=torch.uint8)

    ib1_vals = [((i * 384 + 128) % 4096) or 256 for i in range(num_items)]
    ib2_vals = [
        0,
        1,
        2,
        3,
        4,
        5,
        17,
        255,
        256,
        257,
        259,
        511,
        513,
        765,
        767,
        768,
        19,
        31,
        63,
        127,
        129,
        301,
        402,
        503,
    ]
    ib1 = torch.tensor(ib1_vals, dtype=torch.int32, device=dev)
    ib2 = torch.tensor(ib2_vals, dtype=torch.int32, device=dev)

    offs1_list, guards1, total1 = _guarded_offsets([4096] * num_vram_slots, guard_bytes)
    offs2_list, guards2, total2 = _guarded_offsets([768] * num_vram_slots, guard_bytes)
    so1 = torch.tensor(offs1_list, dtype=torch.int64, device=dev)
    so2 = torch.tensor(offs2_list, dtype=torch.int64, device=dev)

    d0 = torch.randint(1, 255, (num_vram_slots, 20480), generator=gen, dtype=torch.uint8).to(dev)
    d1 = torch.full((total1,), 0xAB, dtype=torch.uint8, device=dev)
    d2 = torch.full((total2,), 0xAB, dtype=torch.uint8, device=dev)
    for s_i in range(num_vram_slots):
        d1[offs1_list[s_i] : offs1_list[s_i] + 4096].copy_(
            torch.randint(1, 255, (4096,), generator=gen, dtype=torch.uint8).to(dev)
        )
        d2[offs2_list[s_i] : offs2_list[s_i] + 768].copy_(
            torch.randint(1, 255, (768,), generator=gen, dtype=torch.uint8).to(dev)
        )

    return (
        [h0, h1, h2],
        [d0, d1, d2],
        [None, so1, so2],
        [20480, 4096, 768],
        [None, ib1, ib2],
        [None, ib1_vals, ib2_vals],
        guards1,
        guards2,
    )


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("mode", ["pinned", "bounce"])
def test_gpu_exchange_full_duplex_swap_3_slabs_guards_tails_and_ring_wrap(mode: str) -> None:
    """Verify 1-RTT full-duplex swap parity across 3 heterogeneous slabs, odd tails, and wrap."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(202604)
    num_items, num_vram_slots = 24, 10
    host_init, dev_act, so_list, sb_list, ib_list, ib_cpu, guards1, guards2 = (
        _build_three_slab_swap_fixture(dev, gen)
    )
    dev_ref = [t.clone() for t in dev_act]
    host_ref = [t.clone() for t in host_init]

    with _host_mailbox_fixture(
        device=dev,
        host_store=host_init,
        num_slots=2,
        max_items=16,
        max_slabs=3,
        mode=mode,
        item_bytes_cpu=ib_cpu,
    ) as fix:
        # Run 10 rounds (>5 full ring wraps on num_slots=2!) mixing swaps, fetch-only, evict-only.
        for step in range(10):
            perm = torch.randperm(num_items, generator=gen)
            v_perm = torch.randperm(num_vram_slots, generator=gen)[:6]
            f_ids = perm[:6].to(dtype=torch.int32).clone()
            e_ids = perm[6:12].to(dtype=torch.int32).clone()
            # Exercise mixed entries: index 4 is fetch-only, index 5 is evict-only.
            e_ids[4] = -1
            f_ids[5] = -1
            f_t = f_ids.to(dev)
            e_t = e_ids.to(dev)
            v_t = v_perm.to(dtype=torch.int32, device=dev)
            n_t = torch.tensor([6], dtype=torch.int32, device=dev)

            with capture_triton_launches() as launched:
                cache_exchange_slabs_(
                    dev_act,
                    fix.mailbox,
                    num_ops=n_t,
                    fetch_items=f_t,
                    evict_items=e_t,
                    slot_offsets=so_list,
                    slot_bytes=sb_list,
                    item_bytes=ib_list,
                    slots=v_t,
                    tag=100 + step,
                    flags=step & 7,
                )
            assert launched == [
                "slot_cache_mailbox_doorbell_kernel",
                "slot_cache_exchange_slabs_u32_kernel",
            ]
            cache_exchange_slabs_reference_(
                dev_ref,
                host_ref,
                num_ops=n_t,
                fetch_items=f_t,
                evict_items=e_t,
                slot_offsets=so_list,
                slot_bytes=sb_list,
                item_bytes=ib_list,
                slots=v_t,
            )

        torch.cuda.synchronize()
        # Wait briefly for worker to finish final post-done_seq bounce drain & free_gen write.
        deadline = time.monotonic() + 2.0
        while fix.reqs_handled < 10 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert fix.reqs_handled == 10
        assert int(fix.mailbox.status.item()) == 0
        assert fix.seen_tags == [100 + s for s in range(10)]
        assert fix.seen_flags == [s & 7 for s in range(10)]
        assert fix.seen_num_slabs == [3] * 10

        for a, r in zip(dev_act, dev_ref, strict=True):
            assert torch.equal(a, r)
        for ha, hr in zip(fix.host_store, host_ref, strict=True):
            assert torch.equal(ha, hr)

        # Verify guard regions around 1-D byte arenas were never corrupted!
        for lo, hi in guards1:
            assert torch.all(dev_act[1][lo:hi] == 0xAB)
        for lo, hi in guards2:
            assert torch.all(dev_act[2][lo:hi] == 0xAB)


def _alloc_guarded_1d_slab(
    dev: torch.device,
    gen: torch.Generator,
    num_slots: int,
    slot_width: int,
    guard_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    offs, guards, total = _guarded_offsets([slot_width] * num_slots, guard_bytes)
    slab = torch.full((total,), 0xAB, dtype=torch.uint8, device=dev)
    for s_i in range(num_slots):
        slab[offs[s_i] : offs[s_i] + slot_width].copy_(
            torch.randint(1, 250, (slot_width,), generator=gen, dtype=torch.uint8).to(dev)
        )
    return slab, torch.tensor(offs, dtype=torch.int64, device=dev), guards


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("mode", ["pinned", "bounce"])
def test_gpu_exchange_6_slabs_single_rtt_vec16_odd_tails_and_4b_fallback(mode: str) -> None:
    """6 slabs resolve in 1 doorbell RTT + 2 copy launches, covering vec16+offsets & 12B 4B."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(202605)
    num_items, num_vram_slots = 18, 8

    # Slab 0: 2-D 16B-aligned large (4096 B, is_vec16=True)
    # Slab 1: 2-D 16B-aligned WITH odd item_bytes (256 B, is_vec16=True + has_item_bytes=True)
    # Slab 2: 2-D non-16B-aligned 4B fallback (12 B, is_vec16=False)
    # Slab 3: 1-D offset-indexed with 32B guard regions (64 B, has_offsets=True, is_vec16=True)
    # Slab 4: 2-D 16B-aligned medium (512 B, is_vec16=True) — lands in 2nd copy chunk!
    # Slab 5: 1-D offset-indexed 4B fallback (12 B, 4B guards, has_offsets=True, is_vec16=False)
    widths = (4096, 256, 12, 64, 512, 12)
    host_init = [
        torch.randint(1, 250, (num_items, w), generator=gen, dtype=torch.uint8) for w in widths
    ]
    # Exercise 0, 1..3 tail bytes, 16B boundaries +/- 1, and full width on slab 1!
    ib1_vals = [0, 1, 2, 3, 4, 15, 16, 17, 18, 19, 21, 31, 32, 33, 253, 254, 255, 256]
    ib1_dev = torch.tensor(ib1_vals, dtype=torch.int32, device=dev)

    d0 = torch.randint(1, 250, (num_vram_slots, 4096), generator=gen, dtype=torch.uint8).to(dev)
    d1 = torch.full((num_vram_slots, 256), 0xAB, dtype=torch.uint8, device=dev)
    d2 = torch.randint(1, 250, (num_vram_slots, 12), generator=gen, dtype=torch.uint8).to(dev)
    d3, so3, guards3 = _alloc_guarded_1d_slab(dev, gen, num_vram_slots, 64, 32)
    d4 = torch.randint(1, 250, (num_vram_slots, 512), generator=gen, dtype=torch.uint8).to(dev)
    d5, so5, guards5 = _alloc_guarded_1d_slab(dev, gen, num_vram_slots, 12, 4)

    dev_act = [d0, d1, d2, d3, d4, d5]
    dev_ref = [t.clone() for t in dev_act]
    host_ref = [t.clone() for t in host_init]
    so_list: list[torch.Tensor | None] = [None, None, None, so3, None, so5]
    sb_list = list(widths)
    ib_list: list[torch.Tensor | None] = [None, ib1_dev, None, None, None, None]
    ib_cpu: list[list[int] | None] = [None, ib1_vals, None, None, None, None]

    with _host_mailbox_fixture(
        device=dev,
        host_store=host_init,
        num_slots=2,
        max_items=16,
        max_slabs=8,
        mode=mode,
        item_bytes_cpu=ib_cpu,
    ) as fix:
        for step in range(3):
            base_f = step * 6
            f_t = torch.arange(base_f, base_f + 6, dtype=torch.int32, device=dev)
            e_t = torch.tensor(
                [(base_f + 7 + i) % num_items for i in range(6)], dtype=torch.int32, device=dev
            )
            v_t = torch.arange(6, dtype=torch.int32, device=dev)
            n_t = torch.tensor([6], dtype=torch.int32, device=dev)

            # Reset slab 1 to sentinel 0xAB before step 0 so we directly verify untouched padding!
            if step == 0:
                dev_act[1].fill_(0xAB)
                dev_ref[1].fill_(0xAB)

            with capture_triton_launches() as launched:
                cache_exchange_slabs_(
                    dev_act,
                    fix.mailbox,
                    plan=ExchangePlan(num_ops=n_t, fetch_items=f_t, evict_items=e_t, dst_slots=v_t),
                    slot_offsets=so_list,
                    slot_bytes=sb_list,
                    item_bytes=ib_list,
                    tag=50 + step,
                )
            # 1 single doorbell RTT + 2 chunked 3-slab copy launches (slabs 0..2, slabs 3..4)!
            assert launched == [
                "slot_cache_mailbox_doorbell_kernel",
                "slot_cache_exchange_slabs_u32_kernel",
                "slot_cache_exchange_slabs_u32_kernel",
            ]
            cache_exchange_slabs_reference_(
                dev_ref,
                host_ref,
                plan=ExchangePlan(num_ops=n_t, fetch_items=f_t, evict_items=e_t, dst_slots=v_t),
                slot_offsets=so_list,
                slot_bytes=sb_list,
                item_bytes=ib_list,
            )
            if step == 0:
                torch.cuda.synchronize()
                for j in range(6):
                    nb = ib1_vals[j]
                    assert torch.all(dev_act[1][j, nb:] == 0xAB)

        torch.cuda.synchronize()
        deadline = time.monotonic() + 2.0
        while fix.reqs_handled < 3 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert fix.reqs_handled == 3
        assert fix.seen_num_slabs == [6, 6, 6]
        assert int(fix.mailbox.status.item()) == 0
        for a, r in zip(dev_act, dev_ref, strict=True):
            assert torch.equal(a, r)
        for ha, hr in zip(fix.host_store, host_ref, strict=True):
            assert torch.equal(ha, hr)
        for lo, hi in guards3:
            assert torch.all(dev_act[3][lo:hi] == 0xAB)
        for lo, hi in guards5:
            assert torch.all(dev_act[5][lo:hi] == 0xAB)


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_offset_slab_put_vec16_and_4b_alignment_fallbacks() -> None:
    """Verify offset-indexed put parity for 16B vec16, 4B base ptr, and non-16B put stride."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(202606)
    specs = host_mailbox_specs(num_slots=2, max_items=16, max_slabs=3)
    mb = HostMailbox(
        device=dev, ring_ptr=torch.zeros((1,), dtype=torch.int64, device=dev), specs=specs
    )
    so = torch.tensor([0, 64, 128, 192], dtype=torch.int64, device=dev)
    slots = torch.tensor([2, 0], dtype=torch.int32, device=dev)
    num_ops = torch.tensor([2], dtype=torch.int32, device=dev)
    put_aligned = torch.randint(1, 250, (2, 64), generator=gen, dtype=torch.uint8).to(dev)
    put_strided = torch.randint(1, 250, (2, 72), generator=gen, dtype=torch.uint8).to(dev)[:, :64]
    raw_base = torch.zeros((260,), dtype=torch.uint8, device=dev)

    # 1. 16B-aligned offset slab + 16B put_source (vec16=True)
    # 2. 4B-aligned base pointer (raw_base[4:], vec16=False)
    # 3. Non-16B put_source row stride (72B, vec16=False)
    for slab, put_src in (
        (torch.zeros((256,), dtype=torch.uint8, device=dev), put_aligned),
        (raw_base[4:], put_aligned),
        (torch.zeros((256,), dtype=torch.uint8, device=dev), put_strided),
    ):
        cache_exchange_slabs_(
            [slab],
            mb,
            num_ops=num_ops,
            slots=slots,
            put_sources=[put_src],
            slot_offsets=[so],
            slot_bytes=[64],
        )
        torch.cuda.synchronize()
        assert torch.equal(slab[128:192], put_src[0])
        assert torch.equal(slab[0:64], put_src[1])
        assert torch.all(slab[64:128] == 0)
        assert torch.all(slab[192:256] == 0)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("mode", ["pinned", "bounce"])
def test_gpu_exchange_auto_chunks_plans_exceeding_max_items(mode: str) -> None:
    """Plans > max_items auto-chunk cleanly with full parity (slots=Tensor and slots=None)."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(202606)
    num_items, num_vram_slots, sb = 96, 48, 256
    host_init = [torch.randint(1, 250, (num_items, sb), generator=gen, dtype=torch.uint8)]
    dev_act = [
        torch.randint(1, 250, (num_vram_slots, sb), generator=gen, dtype=torch.uint8).to(dev)
    ]
    dev_ref = [dev_act[0].clone()]
    host_ref = [host_init[0].clone()]

    with _host_mailbox_fixture(
        device=dev,
        host_store=host_init,
        num_slots=2,
        max_items=16,
        max_slabs=3,
        mode=mode,
    ) as fix:
        # 1. 40-entry plan (37 active ops) with slice_len=None on max_items=16 -> 3 chunks (16+16+8)
        perm = torch.randperm(num_items, generator=gen)
        f40 = perm[:40].to(dtype=torch.int32, device=dev)
        e40 = perm[40:80].to(dtype=torch.int32, device=dev)
        v40 = torch.randperm(num_vram_slots, generator=gen)[:40].to(dtype=torch.int32, device=dev)
        n37 = torch.tensor([37], dtype=torch.int32, device=dev)
        plan40 = ExchangePlan(num_ops=n37, fetch_items=f40, evict_items=e40, dst_slots=v40)

        with capture_triton_launches() as launched:
            cache_exchange_slabs_(dev_act, fix.mailbox, plan=plan40)
        assert (
            launched
            == [
                "slot_cache_mailbox_doorbell_kernel",
                "slot_cache_exchange_slabs_u32_kernel",
            ]
            * 3
        )
        cache_exchange_slabs_reference_(dev_ref, host_ref, plan=plan40)
        torch.cuda.synchronize()
        deadline = time.monotonic() + 2.0
        while fix.reqs_handled < 3 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert fix.reqs_handled == 3
        assert torch.equal(dev_act[0], dev_ref[0])
        assert torch.equal(fix.host_store[0], host_ref[0])

        # 2. Contiguous slots=None + slot_start=4 + slice_start=12 + slice_len=None (24 -> 2 chunks)
        f36 = torch.randperm(num_items, generator=gen)[:36].to(dtype=torch.int32, device=dev)
        n36 = torch.tensor([36], dtype=torch.int32, device=dev)
        cache_exchange_slabs_(
            dev_act, fix.mailbox, num_ops=n36, fetch_items=f36, slot_start=4, slice_start=12
        )
        cache_exchange_slabs_reference_(
            dev_ref, host_ref, num_ops=n36, fetch_items=f36, slot_start=4, slice_start=12
        )
        torch.cuda.synchronize()
        assert int(fix.mailbox.status.item()) == 0
        assert torch.equal(dev_act[0], dev_ref[0])


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_auto_chunks_cuda_graph_and_dynamic_compile() -> None:
    """Auto-chunked plans > max_items work under CUDA Graph replay and dynamic torch.compile."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(202607)
    num_items, num_vram_slots, sb = 96, 48, 256
    host_init = [torch.randint(1, 250, (num_items, sb), generator=gen, dtype=torch.uint8)]
    dev_act = [
        torch.randint(1, 250, (num_vram_slots, sb), generator=gen, dtype=torch.uint8).to(dev)
    ]
    dev_ref = [dev_act[0].clone()]
    host_ref = [host_init[0].clone()]

    with _host_mailbox_fixture(
        device=dev,
        host_store=host_init,
        num_slots=2,
        max_items=16,
        max_slabs=3,
        mode="bounce",
    ) as fix:
        # 1. CUDA Graph capture of 32-cap plan on max_items=16 alternating num_ops=6, 25, 0.
        g_fi = torch.arange(32, dtype=torch.int32, device=dev)
        g_ei = torch.arange(32, 64, dtype=torch.int32, device=dev)
        g_sl = torch.arange(32, dtype=torch.int32, device=dev)
        g_n = torch.tensor([6], dtype=torch.int32, device=dev)
        g_plan = ExchangePlan(num_ops=g_n, fetch_items=g_fi, evict_items=g_ei, dst_slots=g_sl)

        s = torch.cuda.Stream(device=dev)
        with torch.inference_mode(), torch.cuda.stream(s):
            cache_exchange_slabs_(dev_act, fix.mailbox, plan=g_plan)
        torch.cuda.synchronize()
        cache_exchange_slabs_reference_(dev_ref, host_ref, plan=g_plan)

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, stream=s):
            cache_exchange_slabs_(dev_act, fix.mailbox, plan=g_plan)

        for n_active, exp_reqs_delta in ((6, 1), (25, 2), (0, 0)):
            reqs_before = fix.reqs_handled
            g_n.fill_(n_active)
            graph.replay()
            torch.cuda.synchronize()
            _wait_reqs(fix, reqs_before + exp_reqs_delta)
            cache_exchange_slabs_reference_(dev_ref, host_ref, plan=g_plan)
            assert torch.equal(dev_act[0], dev_ref[0])
            assert torch.equal(fix.host_store[0], host_ref[0])

        # 2. torch.compile(fullgraph=True, dynamic=True) crossing max_items (8 -> 24 -> 40).
        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_full_plan(
            fi: torch.Tensor, ei: torch.Tensor, sl: torch.Tensor, n: torch.Tensor
        ) -> None:
            cache_exchange_slabs_(
                dev_act,
                fix.mailbox,
                plan=ExchangePlan(num_ops=n, fetch_items=fi, evict_items=ei, dst_slots=sl),
            )

        reqs_before_compile = fix.reqs_handled
        with torch.inference_mode():
            for dyn_len in (8, 24, 40):
                d_fi = torch.arange(dyn_len, dtype=torch.int32, device=dev)
                d_ei = torch.arange(48, 48 + dyn_len, dtype=torch.int32, device=dev)
                d_sl = torch.arange(dyn_len, dtype=torch.int32, device=dev)
                d_n = torch.tensor([dyn_len], dtype=torch.int32, device=dev)
                compiled_full_plan(d_fi, d_ei, d_sl, d_n)
                cache_exchange_slabs_reference_(
                    dev_ref,
                    host_ref,
                    plan=ExchangePlan(
                        num_ops=d_n, fetch_items=d_fi, evict_items=d_ei, dst_slots=d_sl
                    ),
                )
        torch.cuda.synchronize()
        # 8 -> 1 chunk, 24 -> 2 chunks, 40 -> 3 chunks (6 host requests total).
        _wait_reqs(fix, reqs_before_compile + 6)
        assert int(fix.mailbox.status.item()) == 0
        assert torch.equal(dev_act[0], dev_ref[0])
        assert torch.equal(fix.host_store[0], host_ref[0])


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("mode", ["pinned", "bounce"])
def test_gpu_exchange_put_swap_and_direct_d2h_spill_parity(mode: str) -> None:
    """Verify put_sources: empty fill, resident overwrite, evicting swap, and direct D2H spill."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(3030)
    num_items = 16
    num_slots = 6
    widths = (1024, 384)
    host_init = [
        torch.randint(1, 255, (num_items, w), generator=gen, dtype=torch.uint8) for w in widths
    ]
    dev_act = [
        torch.randint(1, 255, (num_slots, w), generator=gen, dtype=torch.uint8).to(dev)
        for w in widths
    ]
    dev_ref = [t.clone() for t in dev_act]
    host_ref = [t.clone() for t in host_init]
    put_srcs = [
        torch.randint(1, 255, (8, w), generator=gen, dtype=torch.uint8).to(dev) for w in widths
    ]

    # 4 ops: empty fill, evicting swap, direct D2H spill (slot=-1), and evicting swap.
    src_idx = torch.tensor([3, 1, 6, 0, -1, -1], dtype=torch.int32, device=dev)
    v_slots = torch.tensor([0, 2, -1, 4, -1, -1], dtype=torch.int32, device=dev)
    evicts = torch.tensor([-1, 5, 9, 12, -1, -1], dtype=torch.int32, device=dev)
    num_t = torch.tensor([4], dtype=torch.int32, device=dev)

    with _host_mailbox_fixture(
        device=dev, host_store=host_init, num_slots=2, max_items=16, max_slabs=3, mode=mode
    ) as fix:
        cache_exchange_slabs_(
            dev_act,
            fix.mailbox,
            num_ops=num_t,
            put_sources=put_srcs,
            src_indices=src_idx,
            evict_items=evicts,
            slots=v_slots,
        )
        cache_exchange_slabs_reference_(
            dev_ref,
            host_ref,
            num_ops=num_t,
            put_sources=put_srcs,
            src_indices=src_idx,
            evict_items=evicts,
            slots=v_slots,
        )
        torch.cuda.synchronize()
        deadline = time.monotonic() + 2.0
        while fix.reqs_handled < 1 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert fix.reqs_handled == 1
        assert int(fix.mailbox.status.item()) == 0
        for a, r in zip(dev_act, dev_ref, strict=True):
            assert torch.equal(a, r)
        for ha, hr in zip(fix.host_store, host_ref, strict=True):
            assert torch.equal(ha, hr)


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_contiguous_wave_mode_and_ewma_wave_pipeline() -> None:
    """Verify EWMA wave planning + double-buffered contiguous mailbox H2D wave streaming."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(4040)
    num_items, num_res, num_scr, sb = 32, 6, 4, 512
    host_data = [torch.randint(1, 255, (num_items, sb), generator=gen, dtype=torch.uint8)]
    d_act = SlotDirectory.empty(
        num_items=num_items,
        num_resident=num_res,
        num_scratch=num_scr,
        device=dev,
        initial_resident_items=list(range(num_res)),
    )
    d_ref = SlotDirectory.empty(
        num_items=num_items,
        num_resident=num_res,
        num_scratch=num_scr,
        device=dev,
        initial_resident_items=list(range(num_res)),
    )
    slab_act = torch.zeros((num_res + num_scr, sb), dtype=torch.uint8, device=dev)
    slab_act[:num_res].copy_(host_data[0][:num_res].to(dev))
    slab_ref = slab_act.clone()
    host_ref = [host_data[0].clone()]

    req = torch.tensor([0, 1, 10, 11, 12, 13, 14], dtype=torch.int32, device=dev)
    wp_act = cache_plan_waves_(req, d_act)
    wp_ref = cache_plan_waves_reference_(req, d_ref)
    assert wp_act.fetch_items is not None
    assert wp_ref.fetch_items is not None
    assert torch.equal(wp_act.fetch_items, wp_ref.fetch_items)
    assert int(wp_act.num_ops.item()) == 5

    buf_size = num_scr // 2  # double_buffer=True -> 2 slots per wave
    with _host_mailbox_fixture(device=dev, host_store=host_data, max_items=16) as fix:
        for wave in range(3):
            wmap_a = cache_build_wave_map_(wp_act, d_act, wave=wave, double_buffer=True)
            wmap_r = cache_build_wave_map_reference_(wp_ref, d_ref, wave=wave, double_buffer=True)
            assert torch.equal(wmap_a, wmap_r)
            slot_start = num_res + (wave & 1) * buf_size
            cache_exchange_slabs_(
                [slab_act],
                fix.mailbox,
                plan=wp_act,
                slot_start=slot_start,
                slice_start=wave * buf_size,
                slice_len=buf_size,
            )
            cache_exchange_slabs_reference_(
                [slab_ref],
                host_ref,
                plan=wp_ref,
                slot_start=slot_start,
                slice_start=wave * buf_size,
                slice_len=buf_size,
            )
            torch.cuda.synchronize()
            assert torch.equal(slab_act, slab_ref)
            # Every wave-mapped item resolves to exact host payload bytes!
            for e in range(num_items):
                s_id = int(wmap_a[e].item())
                if s_id >= 0:
                    assert torch.equal(slab_act[s_id].cpu(), host_data[0][e])


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_fault_error_sentinel_and_timeout_poison_latch() -> None:
    """Worker error status and frozen timeout latch mailbox.status != 0 and short-circuit."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(5050)
    host_data = [torch.randint(1, 255, (8, 512), generator=gen, dtype=torch.uint8)]
    dev_slab = torch.full((4, 512), 0x33, dtype=torch.uint8, device=dev)
    f_ids = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    v_slots = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    num_t = torch.tensor([2], dtype=torch.int32, device=dev)

    # 1. Host error sentinel on seq 2 -> poisons mailbox and protects VRAM + blocks seq 3.
    with _host_mailbox_fixture(device=dev, host_store=host_data, fail_on_seq=2) as fix:
        cache_exchange_slabs_(
            [dev_slab], fix.mailbox, num_ops=num_t, fetch_items=f_ids, slots=v_slots
        )
        torch.cuda.synchronize()
        assert int(fix.mailbox.status.item()) == 0
        assert torch.equal(dev_slab[0:2].cpu(), host_data[0][0:2])

        snap = dev_slab.clone()
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=num_t,
            fetch_items=torch.tensor([2, 3], dtype=torch.int32, device=dev),
            slots=torch.tensor([2, 3], dtype=torch.int32, device=dev),
        )
        torch.cuda.synchronize()
        assert int(fix.mailbox.status.item()) == 2
        assert torch.equal(dev_slab, snap)

        # Subsequent call sees poisoned mailbox.status != 0 and returns immediately (no host req).
        reqs_before = fix.reqs_handled
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=num_t,
            fetch_items=torch.tensor([4, 5], dtype=torch.int32, device=dev),
            slots=torch.tensor([2, 3], dtype=torch.int32, device=dev),
        )
        torch.cuda.synchronize()
        assert fix.reqs_handled == reqs_before
        assert torch.equal(dev_slab, snap)

    # 2. Frozen worker with short timeout_ns=20 ms -> exits cleanly and latches poison!
    with _host_mailbox_fixture(
        device=dev, host_store=host_data, timeout_ns=20_000_000, freeze=True
    ) as fix_t:
        t0 = time.monotonic()
        cache_exchange_slabs_(
            [dev_slab],
            fix_t.mailbox,
            num_ops=num_t,
            fetch_items=f_ids,
            slots=v_slots,
        )
        torch.cuda.synchronize()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert int(fix_t.mailbox.status.item()) != 0
        assert elapsed_ms < 2000.0  # bounded by 20ms timeout, never hung!

        # Next call short-circuits instantly without waiting another 20ms!
        t1 = time.monotonic()
        cache_exchange_slabs_(
            [dev_slab],
            fix_t.mailbox,
            num_ops=num_t,
            fetch_items=f_ids,
            slots=v_slots,
        )
        torch.cuda.synchronize()
        assert (time.monotonic() - t1) * 1000.0 < 15.0


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_opcheck_and_compile() -> None:
    """Verify torch.library.opcheck and torch.compile(fullgraph=True, dynamic=True)."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(6060)
    host_data = [torch.randint(1, 255, (16, 1024), generator=gen, dtype=torch.uint8)]
    dev_slab = torch.randint(1, 255, (8, 1024), generator=gen, dtype=torch.uint8).to(dev)
    put_src = torch.randint(1, 255, (4, 1024), generator=gen, dtype=torch.uint8).to(dev)
    f_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    e_ids = torch.tensor([4, 5, -1, -1], dtype=torch.int32, device=dev)
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    num_t = torch.tensor([4], dtype=torch.int32, device=dev)

    with _host_mailbox_fixture(device=dev, host_store=host_data, max_items=16) as fix:
        opcheck_tests = ("test_schema", "test_autograd_registration", "test_faketensor")
        torch.library.opcheck(
            torch.ops.piper_kernels.cache_exchange_slabs_.default,
            (
                [dev_slab],
                fix.mailbox.ring_ptr,
                fix.mailbox.state,
                fix.mailbox.scratch_ptrs,
                [],
                [None],
                [1024],
                [None],
                f_ids,
                e_ids,
                slots,
                None,
                num_t,
                fix.specs.num_slots,
                fix.specs.max_items,
                fix.specs.max_slabs,
                0,
                0,
                4,
                0,
                0,
                fix.mailbox.timeout_ns,
                4,
            ),
            test_utils=opcheck_tests,
        )
        torch.library.opcheck(
            torch.ops.piper_kernels.cache_exchange_slabs_.default,
            (
                [dev_slab],
                fix.mailbox.ring_ptr,
                fix.mailbox.state,
                fix.mailbox.scratch_ptrs,
                [put_src],
                [None],
                [1024],
                [None],
                None,
                e_ids,
                slots,
                torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev),
                num_t,
                fix.specs.num_slots,
                fix.specs.max_items,
                fix.specs.max_slabs,
                0,
                0,
                4,
                0,
                0,
                fix.mailbox.timeout_ns,
                4,
            ),
            test_utils=opcheck_tests,
        )

        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_swap(
            fi: torch.Tensor, ei: torch.Tensor, sl: torch.Tensor, n: torch.Tensor
        ) -> None:
            cache_exchange_slabs_(
                [dev_slab],
                fix.mailbox,
                num_ops=n,
                fetch_items=fi,
                evict_items=ei,
                slots=sl,
            )

        with torch.inference_mode():
            compiled_swap(f_ids, e_ids, slots, num_t)
            compiled_swap(
                torch.tensor([6, 7], dtype=torch.int32, device=dev),
                torch.tensor([8, 9], dtype=torch.int32, device=dev),
                torch.tensor([4, 5], dtype=torch.int32, device=dev),
                torch.tensor([2], dtype=torch.int32, device=dev),
            )
        torch.cuda.synchronize()
        assert int(fix.mailbox.status.item()) == 0


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_cuda_graph_2stream_overlap() -> None:
    """Verify 2-stream double-buffered CUDA Graph capture & replay with reference parity."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(6061)
    host_g = [torch.randint(1, 255, (16, 1024), generator=gen, dtype=torch.uint8)]
    host_g_ref = [host_g[0].clone()]
    slab_g = torch.randint(1, 255, (8, 1024), generator=gen, dtype=torch.uint8).to(dev)
    slab_g_ref = slab_g.clone()

    with _host_mailbox_fixture(
        device=dev, host_store=host_g, num_slots=4, max_items=16, mode="bounce"
    ) as fix_g:
        g_fi = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        g_ei = torch.tensor([8, 9], dtype=torch.int32, device=dev)
        g_sl = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        g_n = torch.tensor([2], dtype=torch.int32, device=dev)
        comp_a = torch.randn((128, 128), device=dev, dtype=torch.bfloat16)
        comp_b = torch.randn((128, 128), device=dev, dtype=torch.bfloat16)
        comp_out = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)

        # Warmup cuBLAS and Triton kernels on side streams before capture.
        s_comp = torch.cuda.Stream(device=dev)
        s_xfer = torch.cuda.Stream(device=dev)
        s_comp.wait_stream(torch.cuda.current_stream(dev))
        s_xfer.wait_stream(torch.cuda.current_stream(dev))
        with torch.inference_mode():
            with torch.cuda.stream(s_comp):
                torch.matmul(comp_a, comp_b, out=comp_out)
            with torch.cuda.stream(s_xfer):
                cache_exchange_slabs_(
                    [slab_g],
                    fix_g.mailbox,
                    num_ops=g_n,
                    fetch_items=g_fi,
                    evict_items=g_ei,
                    slots=g_sl,
                )
        torch.cuda.synchronize()
        cache_exchange_slabs_reference_(
            [slab_g_ref], host_g_ref, num_ops=g_n, fetch_items=g_fi, evict_items=g_ei, slots=g_sl
        )

        graph = torch.cuda.CUDAGraph()
        ev_fork = torch.cuda.Event()
        ev_join = torch.cuda.Event()
        with torch.inference_mode(), torch.cuda.graph(graph, stream=s_comp):
            ev_fork.record(s_comp)
            s_xfer.wait_event(ev_fork)
            with torch.cuda.stream(s_xfer):
                cache_exchange_slabs_(
                    [slab_g],
                    fix_g.mailbox,
                    num_ops=g_n,
                    fetch_items=g_fi,
                    evict_items=g_ei,
                    slots=g_sl,
                )
                ev_join.record(s_xfer)
            torch.matmul(comp_a, comp_b, out=comp_out)
            s_comp.wait_event(ev_join)

        for step in range(6):
            g_fi.copy_(torch.tensor([2 + step, 3 + step], dtype=torch.int32, device=dev))
            g_ei.copy_(torch.tensor([10 + (step % 4), -1], dtype=torch.int32, device=dev))
            g_sl.copy_(torch.tensor([step % 4, (step + 1) % 4], dtype=torch.int32, device=dev))
            graph.replay()
            torch.cuda.synchronize()
            cache_exchange_slabs_reference_(
                [slab_g_ref],
                host_g_ref,
                num_ops=g_n,
                fetch_items=g_fi,
                evict_items=g_ei,
                slots=g_sl,
            )

        deadline = time.monotonic() + 2.0
        while fix_g.reqs_handled < 7 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert int(fix_g.mailbox.status.item()) == 0
        assert torch.equal(slab_g, slab_g_ref)
        assert torch.equal(fix_g.host_store[0], host_g_ref[0])


def _make_packed_trellis_kv_layout(
    *, kv_heads: int, head_dim: int, page_tokens: int
) -> tuple[dict[str, tuple[tuple[int, ...], torch.dtype]], tuple[str, ...], list[int], int]:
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
    return specs, field_order, offsets, page_bytes


def _wrap_packed_trellis_pool(
    slab_2d: torch.Tensor,
    *,
    specs: dict[str, tuple[tuple[int, ...], torch.dtype]],
    field_order: tuple[str, ...],
    offsets: list[int],
    head_dim: int,
) -> TrellisKVPagePool:
    n_slots = slab_2d.shape[0]
    row_stride_bytes = slab_2d.stride(0)
    views: dict[str, torch.Tensor] = {}
    for name, off in zip(field_order, offsets, strict=True):
        one_shape, dtype = specs[name]
        per_page_shape = one_shape[1:]
        elem_bytes = dtype.itemsize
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


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("page_tokens", [4, 16])
@pytest.mark.parametrize("mode", ["pinned", "bounce"])
def test_gpu_exclusive_trellis_kv_page_pool_offload_end_to_end(page_tokens: int, mode: str) -> None:
    """End-to-end exclusive TrellisKVPagePool backed by SlotDirectory(s3_fifo) + HostMailbox."""
    dev = torch.device("cuda:0")
    kv_heads, q_heads, head_dim, num_pages, num_res, num_scr = 4, 16, 128, 12, 4, 2
    specs, field_order, offsets, page_bytes = _make_packed_trellis_kv_layout(
        kv_heads=kv_heads, head_dim=head_dim, page_tokens=page_tokens
    )
    d_slab = torch.zeros((num_res + num_scr, page_bytes), dtype=torch.uint8, device=dev)
    host_init = [torch.zeros((num_pages, page_bytes), dtype=torch.uint8)]
    directory = SlotDirectory.empty(
        num_items=num_pages, num_resident=num_res, num_scratch=num_scr, policy="s3_fifo", device=dev
    )
    vram_pool = _wrap_packed_trellis_pool(
        d_slab, specs=specs, field_order=field_order, offsets=offsets, head_dim=head_dim
    )
    staging_bytes = torch.zeros((1, page_bytes), dtype=torch.uint8, device=dev)
    staging_pool = _wrap_packed_trellis_pool(
        staging_bytes, specs=specs, field_order=field_order, offsets=offsets, head_dim=head_dim
    )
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
    with (
        torch.inference_mode(),
        _host_mailbox_fixture(
            device=dev, host_store=host_init, num_slots=2, max_items=16, mode=mode
        ) as fix,
    ):
        # 1. Freeze all 12 pages one by one: first 4 stay VRAM-only (0 host traffic!),
        #    pages 4..11 evict victims D2H via 1-RTT exclusive put swap!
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
            pp = cache_plan_put_(
                torch.tensor([p], dtype=torch.int32, device=dev), directory, admit=True
            )
            cache_exchange_slabs_(
                [d_slab],
                fix.mailbox,
                plan=pp,
                put_sources=[staging_bytes],
            )
            if p == num_res - 1:
                torch.cuda.synchronize()
                # Exclusive cache invariant: zero D2H traffic until VRAM actually fills!
                assert fix.reqs_handled == 0

        # 2. Decode across 12 random active subsets: 1-RTT full-duplex swaps victims D2H
        #    while pulling missing pages H2D, preserving bit-exact attention outputs!
        cpu_gen = torch.Generator(device="cpu").manual_seed(999)
        for _ in range(12):
            q = torch.randn(
                (1, 1, q_heads, head_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            active_pages = torch.randperm(num_pages, generator=cpu_gen)[:5].to(
                device=dev, dtype=torch.int32
            )
            fp = cache_plan_fetch_(active_pages, directory, record_evictions=True)
            assert fp.slot_ids is not None
            assert (fp.slot_ids >= 0).all()
            cache_exchange_slabs_(
                [d_slab],
                fix.mailbox,
                plan=fp,
            )

            n_active = torch.tensor([5], dtype=torch.int32, device=dev)
            out_cached = trellis_attention(q, vram_pool, fp.slot_ids.unsqueeze(0), n_active)
            out_full = trellis_attention(q, full_pool, active_pages.unsqueeze(0), n_active)
            torch.testing.assert_close(out_cached, out_full, rtol=0.0, atol=0.0)
            if page_tokens == 4:
                torch.testing.assert_close(
                    trellis_attention(
                        q,
                        vram_pool,
                        None,
                        block_indices=fp.slot_ids.view(1, 1, -1),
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
        torch.cuda.synchronize()
        assert int(fix.mailbox.status.item()) == 0


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_aliasing_and_autograd_guards() -> None:
    """Aliasing, CPU slabs, and autograd inputs fail before mutating GPU slabs or mailbox."""
    dev = torch.device("cuda:0")
    specs = host_mailbox_specs(num_slots=2, max_items=16, max_slabs=3)
    ring_ptr = torch.zeros((1,), dtype=torch.int64, device=dev)
    mb = HostMailbox(device=dev, ring_ptr=ring_ptr, specs=specs)
    slab = torch.full((4, 128), 0x44, dtype=torch.uint8, device=dev)
    ids = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    num_t = torch.tensor([2], dtype=torch.int32, device=dev)
    snap_state = mb.state.clone()

    # Two 2-D slabs aliasing the same storage must be rejected.
    with pytest.raises(ValueError, match="must not alias"):
        cache_exchange_slabs_([slab, slab], mb, num_ops=num_t, fetch_items=ids, slots=ids)
    # put_sources aliasing slabs must be rejected.
    with pytest.raises(ValueError, match="must not alias"):
        cache_exchange_slabs_([slab], mb, num_ops=num_t, put_sources=[slab], slots=ids)
    # HostMailbox aliasing state and scratch_ptrs must be rejected.
    shared = torch.zeros((6, 16), dtype=torch.int64, device=dev)
    with pytest.raises(ValueError, match="must not alias"):
        HostMailbox(
            device=dev, ring_ptr=ring_ptr, specs=specs, state=shared[0, :4], scratch_ptrs=shared
        )
    # CPU slab rejected before mutation.
    with pytest.raises(ValueError, match="requires a CUDA or ROCm GPU"):
        cache_exchange_slabs_(
            [torch.zeros((4, 128), dtype=torch.uint8)], mb, num_ops=num_t, fetch_items=ids
        )
    # Autograd guard on custom_op.
    with torch.enable_grad():
        grad_slab = torch.zeros((4, 32), dtype=torch.float32, device=dev, requires_grad=True)
        with pytest.raises(RuntimeError, match="autograd"):
            cache_exchange_slabs_([grad_slab], mb, num_ops=num_t, fetch_items=ids, slots=ids)
    assert torch.all(slab == 0x44)
    assert torch.equal(mb.state, snap_state)


def _pm_bits(pm: tuple[int, int, int, int], count: int) -> list[int]:
    return [((pm[i >> 6] >> (i & 63)) & 1) for i in range(count)]


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("policy", ["ewma", "s3_fifo"])
def test_gpu_exchange_promoted_mask_bits_and_edge_cases(policy: str) -> None:
    """Verify exact promoted_mask bits across EWMA/S3-FIFO, scratch, slots=None, OOB, and reuse."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(8001)
    num_items, num_res, num_scr, sb = 32, 4, 4, 128
    host_data = [torch.randint(1, 250, (num_items, sb), generator=gen, dtype=torch.uint8)]
    dev_slab = torch.zeros((num_res + num_scr, sb), dtype=torch.uint8, device=dev)
    directory = SlotDirectory.empty(
        num_items=num_items, num_resident=num_res, num_scratch=num_scr, policy=policy, device=dev
    )

    with _host_mailbox_fixture(device=dev, host_store=host_data, num_slots=2, max_items=16) as fix:
        # 1. Mixed empty-slot promotions (2) + scratch spills (3) via max_promote=2!
        fp1 = cache_plan_fetch_(
            torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=dev),
            directory,
            max_promote=2,
            record_evictions=True,
        )
        assert fp1.num_resident == num_res
        cache_exchange_slabs_([dev_slab], fix.mailbox, plan=fp1)
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)
        assert fp1.dst_slots is not None
        exp1 = [int(0 <= int(s) < num_res) for s in fp1.dst_slots[:5].cpu().tolist()]
        assert sum(exp1) == 2
        assert _pm_bits(fix.seen_promoted_masks[0], 5) == exp1
        assert fix.seen_promoted_masks[0][1:] == (0, 0, 0)

        # 2. promote=False -> all misses land in scratch -> promoted_mask == 0.
        fp2 = cache_plan_fetch_(
            torch.tensor([10, 11, 12], dtype=torch.int32, device=dev), directory, promote=False
        )
        cache_exchange_slabs_([dev_slab], fix.mailbox, plan=fp2)
        torch.cuda.synchronize()
        _wait_reqs(fix, 2)
        assert fix.seen_promoted_masks[1] == (0, 0, 0, 0)

        # 3. Ring-slot 0 reuse with evict-only -> MUST overwrite prior promoted_mask with 0!
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=torch.tensor([2], dtype=torch.int32, device=dev),
            evict_items=torch.tensor([0, 1], dtype=torch.int32, device=dev),
            slots=torch.tensor([0, 1], dtype=torch.int32, device=dev),
            num_resident=num_res,
        )
        torch.cuda.synchronize()
        _wait_reqs(fix, 3)
        assert fix.seen_promoted_masks[2] == (0, 0, 0, 0)

        # 4. Raw slots=None contiguous (slot_start=2, num_resident=4 -> bits [1, 1, 0, 0])
        #    and raw out-of-bounds slot >= num_vram_slots clamped to 0.
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=torch.tensor([4], dtype=torch.int32, device=dev),
            fetch_items=torch.tensor([20, 21, 22, 23], dtype=torch.int32, device=dev),
            slot_start=2,
            num_resident=num_res,
        )
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=torch.tensor([4], dtype=torch.int32, device=dev),
            fetch_items=torch.tensor([24, -1, 25, 26], dtype=torch.int32, device=dev),
            slots=torch.tensor([0, 1, 99, 7], dtype=torch.int32, device=dev),
            num_resident=100,  # exceeds num_vram_slots=8; slot 99 must NOT set bit 2!
        )
        torch.cuda.synchronize()
        _wait_reqs(fix, 5)
        assert _pm_bits(fix.seen_promoted_masks[3], 4) == [1, 1, 0, 0]
        assert _pm_bits(fix.seen_promoted_masks[4], 4) == [1, 0, 0, 1]


@pytest.mark.gpu
@_GPU
def test_gpu_exchange_promoted_mask_auto_chunk_and_256_bits() -> None:
    """Verify promoted_mask across auto-chunked >max_items plans and all 4 uint64 words (256b)."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(8002)
    sb = 64

    # 1. Auto-chunked 40-item plan on max_items=16 (3 chunks: 16 + 16 + 8).
    host40 = [torch.randint(1, 250, (48, sb), generator=gen, dtype=torch.uint8)]
    slab40 = torch.zeros((48, sb), dtype=torch.uint8, device=dev)
    num_res = 20
    # Alternating resident (<20) and scratch (>=20) destinations across all 3 chunks.
    raw_slots = [(i % num_res) if (i % 3 != 1) else (num_res + (i % 20)) for i in range(40)]
    exp_bits = [int(s < num_res) for s in raw_slots]
    plan40 = ExchangePlan(
        num_ops=torch.tensor([40], dtype=torch.int32, device=dev),
        fetch_items=torch.arange(40, dtype=torch.int32, device=dev),
        dst_slots=torch.tensor(raw_slots, dtype=torch.int32, device=dev),
        num_resident=num_res,
    )
    with _host_mailbox_fixture(device=dev, host_store=host40, num_slots=2, max_items=16) as fix:
        cache_exchange_slabs_([slab40], fix.mailbox, plan=plan40)
        torch.cuda.synchronize()
        _wait_reqs(fix, 3)
        assert _pm_bits(fix.seen_promoted_masks[0], 16) == exp_bits[0:16]
        assert _pm_bits(fix.seen_promoted_masks[1], 16) == exp_bits[16:32]
        assert _pm_bits(fix.seen_promoted_masks[2], 8) == exp_bits[32:40]

    # 2. Full 256-bit promoted_mask exercising all 4 uint64 words (boundary bits 0..255).
    host256 = [torch.randint(1, 250, (256, sb), generator=gen, dtype=torch.uint8)]
    slab256 = torch.zeros((256, sb), dtype=torch.uint8, device=dev)
    prom_indices = {0, 5, 63, 64, 100, 127, 128, 177, 191, 192, 230, 255}
    slots256 = [0 if i in prom_indices else 200 for i in range(256)]
    plan256 = ExchangePlan(
        num_ops=torch.tensor([256], dtype=torch.int32, device=dev),
        fetch_items=torch.arange(256, dtype=torch.int32, device=dev),
        dst_slots=torch.tensor(slots256, dtype=torch.int32, device=dev),
        num_resident=128,
    )
    with _host_mailbox_fixture(device=dev, host_store=host256, num_slots=2, max_items=256) as fix:
        cache_exchange_slabs_([slab256], fix.mailbox, plan=plan256)
        torch.cuda.synchronize()
        _wait_reqs(fix, 1)
        got = _pm_bits(fix.seen_promoted_masks[0], 256)
        assert got == [int(i in prom_indices) for i in range(256)]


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
@pytest.mark.parametrize("mode", ["pinned", "bounce"])
def test_gpu_exclusive_host_store_deletes_promoted_and_retains_scratch(mode: str) -> None:
    """True exclusive HostStore frees promoted items on done_seq & retains scratch with 0 leaks."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(8003)
    num_items, num_res, num_scr, sb = 24, 8, 6, 256
    truth = torch.randint(1, 240, (num_items, sb), generator=gen, dtype=torch.uint8)
    host_init = [torch.full((num_items, sb), 0xEE, dtype=torch.uint8)]
    dev_slab = torch.zeros((num_res + num_scr, sb), dtype=torch.uint8, device=dev)
    directory = SlotDirectory.empty(
        num_items=num_items, num_resident=num_res, num_scratch=num_scr, policy="s3_fifo", device=dev
    )

    with _host_mailbox_fixture(
        device=dev, host_store=host_init, num_slots=2, max_items=16, mode=mode, exclusive_live=set()
    ) as fix:
        # 1. Commit all 24 items: first 8 fill VRAM (0 host traffic), next 16 evict to host.
        put_all = cache_plan_put_(
            torch.arange(num_items, dtype=torch.int32, device=dev), directory, admit=True
        )
        cache_exchange_slabs_([dev_slab], fix.mailbox, plan=put_all, put_sources=[truth.to(dev)])
        _wait_reqs(fix, 2)  # 24 items on max_items=16 -> 2 chunks (both have evicts in chunk 1/2)
        _assert_exclusive_invariant(fix, directory, dev_slab, truth, num_items)

        # 2. Unload all 8 resident pages to host and reset directory -> all 24 live on host!
        res_items = directory.slot_to_item.clone()
        cache_exchange_slabs_(
            [dev_slab],
            fix.mailbox,
            num_ops=torch.tensor([num_res], dtype=torch.int32, device=dev),
            evict_items=res_items,
            slots=torch.arange(num_res, dtype=torch.int32, device=dev),
            num_resident=num_res,
        )
        _wait_reqs(fix, 3)
        directory.reset_()
        _assert_exclusive_invariant(fix, directory, dev_slab, truth, num_items)
        assert fix.exclusive_live is not None
        assert len(fix.exclusive_live) == num_items

        # 3. Resume: promote 5 items into EMPTY resident slots (evict_items == -1, promoted_mask=1)
        #    -> host MUST delete those 5 entries (len(live) drops 24 -> 19)!
        fp_resume = cache_plan_fetch_(
            torch.arange(5, dtype=torch.int32, device=dev), directory, record_evictions=True
        )
        assert fp_resume.evict_items is not None
        assert torch.all(fp_resume.evict_items == -1)
        cache_exchange_slabs_([dev_slab], fix.mailbox, plan=fp_resume)
        _wait_reqs(fix, 4)
        _assert_exclusive_invariant(fix, directory, dev_slab, truth, num_items)

        # 4. Scratch-only fetch (promote=False, evict_items == -1, promoted_mask=0)
        #    -> host MUST retain all 4 scratch-loaded items (len(live) stays 19)!
        fp_scr = cache_plan_fetch_(
            torch.tensor([10, 11, 12, 13], dtype=torch.int32, device=dev),
            directory,
            promote=False,
            record_evictions=True,
        )
        cache_exchange_slabs_([dev_slab], fix.mailbox, plan=fp_scr)
        _wait_reqs(fix, 5)
        _assert_exclusive_invariant(fix, directory, dev_slab, truth, num_items)
        assert fp_scr.slot_ids is not None
        for idx_i, item_i in enumerate((10, 11, 12, 13)):
            assert torch.equal(dev_slab[int(fp_scr.slot_ids[idx_i].item())].cpu(), truth[item_i])

        # 5. Re-fetch those same items + 9 more (all-pinned resident + scratch + swaps) ->
        #    proves scratch items were NEVER deleted and swaps maintain exact exclusive invariant!
        reqs_now = fix.reqs_handled
        for batch in (
            [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13],
            [0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 16, 17],
            [10, 11, 12, 13, 18, 19, 20, 21, 22, 23],
        ):
            fp_b = cache_plan_fetch_(
                torch.tensor(batch, dtype=torch.int32, device=dev), directory, record_evictions=True
            )
            cache_exchange_slabs_([dev_slab], fix.mailbox, plan=fp_b)
            reqs_now += 1
            _wait_reqs(fix, reqs_now)
            _assert_exclusive_invariant(fix, directory, dev_slab, truth, num_items)
            assert fp_b.slot_ids is not None
            for idx_i, item_i in enumerate(batch):
                s_id = int(fp_b.slot_ids[idx_i].item())
                if s_id >= 0:
                    assert torch.equal(dev_slab[s_id].cpu(), truth[item_i])
