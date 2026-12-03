"""Contract, offline ISA/spill, single-GPU, and multi-GPU tests for piper_kernels.collectives."""

from __future__ import annotations

import ctypes
import pathlib
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest
import torch
import triton
from _accelerators import mock_cuda_target, mock_rocm_target
from _nvidia_resources import compile_with_spill_stores
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels.collectives import (
    CollectiveMailbox,
    CollectiveTransport,
    all_reduce,
    barrier,
    collective_capabilities,
    collective_mailbox_specs,
)
from piper_kernels.collectives.reference import all_reduce_reference
from piper_kernels.collectives.triton import all_reduce_kernel, barrier_kernel

_HIP = pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")


def _supported_gpu_indices() -> list[int]:
    if not torch.cuda.is_available():
        return []
    return [
        idx for idx in range(torch.cuda.device_count()) if collective_capabilities(idx).supported
    ]


_SUPPORTED_GPUS = _supported_gpu_indices()
_gpu = pytest.mark.skipif(
    not _SUPPORTED_GPUS,
    reason="requires a GPU supported by piper_kernels.collectives",
)
_multi_gpu = pytest.mark.skipif(
    len(_SUPPORTED_GPUS) < 2,
    reason="requires at least 2 supported physical GPUs",
)


def _tolerance(dtype: torch.dtype) -> tuple[float, float]:
    if dtype is torch.bfloat16:
        return 1e-2, 1e-2
    if dtype is torch.float16:
        return 2e-3, 2e-3
    return 1e-5, 1e-5


def _run_parallel(worker: Callable[[int], None], world_size: int) -> None:
    """Run ``worker(rank)`` concurrently across ``world_size`` threads and re-raise errors."""
    errors: list[BaseException] = []

    def _wrapped(rank: int) -> None:
        try:
            worker(rank)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_wrapped, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


def _create_same_device_mailboxes(
    device: torch.device,
    world_size: int,
    *,
    transport: CollectiveTransport = "p2p_push",
    slot_bytes: int = 256 * 1024,
    num_slots: int = 2,
    max_blocks: int = 4,
    timeout_ns: int = 2_000_000_000,
) -> tuple[list[CollectiveMailbox], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Allocate symmetric mailboxes on one GPU for concurrent-stream multi-rank tests."""
    specs = collective_mailbox_specs(
        world_size,
        transport=transport,
        slot_bytes=slot_bytes,
        num_slots=num_slots,
        max_blocks=max_blocks,
    )
    data_bufs = [
        torch.empty(specs.data_bytes_per_rank, dtype=torch.uint8, device=device)
        for _ in range(world_size)
    ]
    flag_bufs = [
        torch.zeros(specs.flag_shape_per_rank, dtype=torch.int64, device=device)
        for _ in range(world_size)
    ]
    states = [
        torch.zeros(specs.state_shape, dtype=torch.int64, device=device) for _ in range(world_size)
    ]
    dptrs = [buf.data_ptr() for buf in data_bufs]
    fptrs = [buf.data_ptr() for buf in flag_bufs]
    mailboxes = [
        CollectiveMailbox(
            rank=rank,
            device=device,
            data_ptrs=torch.tensor(dptrs, dtype=torch.int64, device=device),
            flag_ptrs=torch.tensor(fptrs, dtype=torch.int64, device=device),
            state=states[rank],
            specs=specs,
            timeout_ns=timeout_ns,
            allow_unvalidated=True,
        )
        for rank in range(world_size)
    ]
    return mailboxes, data_bufs, flag_bufs, states


def _load_runtime_ffi() -> tuple[str, ctypes.CDLL]:
    """Load the active CUDA or HIP runtime library for multi-GPU test fixtures."""
    torch_root = pathlib.Path(torch.__file__).parent.parent
    if getattr(torch.version, "hip", None) is not None:
        candidates = sorted(torch_root.rglob("libamdhip64.so*"))
        lib = ctypes.CDLL(str(candidates[0]) if candidates else "libamdhip64.so")
        lib.hipSetDevice.argtypes = [ctypes.c_int]
        lib.hipDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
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
    candidates = sorted(torch_root.rglob("libcudart.so*"))
    lib = ctypes.CDLL(str(candidates[0]) if candidates else "libcudart.so")
    lib.cudaSetDevice.argtypes = [ctypes.c_int]
    lib.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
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


def _alloc_host_mapped_ptrs(
    devs: list[torch.device],
    backend: str,
    rt: ctypes.CDLL,
    data_bytes: int,
    flag_bytes: int,
) -> tuple[list[list[int]], list[list[int]], list[ctypes.c_void_p]]:
    set_device = rt.hipSetDevice if backend == "hip" else rt.cudaSetDevice
    host_alloc = rt.hipHostMalloc if backend == "hip" else rt.cudaHostAlloc
    get_dev_ptr = rt.hipHostGetDevicePointer if backend == "hip" else rt.cudaHostGetDevicePointer
    alloc_flags = (0x01 | 0x02 | 0x40000000) if backend == "hip" else (0x01 | 0x02)

    d_hosts: list[ctypes.c_void_p] = []
    f_hosts: list[ctypes.c_void_p] = []
    host_allocs: list[ctypes.c_void_p] = []
    for _ in range(len(devs)):
        dp = ctypes.c_void_p()
        fp = ctypes.c_void_p()
        assert host_alloc(ctypes.byref(dp), data_bytes, alloc_flags) == 0
        assert host_alloc(ctypes.byref(fp), flag_bytes, alloc_flags) == 0
        assert dp.value is not None
        assert fp.value is not None
        ctypes.memset(dp.value, 0, data_bytes)
        ctypes.memset(fp.value, 0, flag_bytes)
        d_hosts.append(dp)
        f_hosts.append(fp)
        host_allocs.extend([dp, fp])

    dptrs_per_rank: list[list[int]] = []
    fptrs_per_rank: list[list[int]] = []
    for dev in devs:
        assert dev.index is not None
        set_device(dev.index)
        dp_list: list[int] = []
        fp_list: list[int] = []
        for owner in range(len(devs)):
            d_dev = ctypes.c_void_p()
            f_dev = ctypes.c_void_p()
            assert get_dev_ptr(ctypes.byref(d_dev), d_hosts[owner], 0) == 0
            assert get_dev_ptr(ctypes.byref(f_dev), f_hosts[owner], 0) == 0
            assert d_dev.value is not None
            assert f_dev.value is not None
            dp_list.append(d_dev.value)
            fp_list.append(f_dev.value)
        dptrs_per_rank.append(dp_list)
        fptrs_per_rank.append(fp_list)
    assert devs[0].index is not None
    set_device(devs[0].index)
    return dptrs_per_rank, fptrs_per_rank, host_allocs


@contextmanager
def _multi_gpu_mailboxes(
    devs: list[torch.device],
    transport: CollectiveTransport,
    *,
    num_slots: int = 2,
) -> Iterator[list[CollectiveMailbox]]:
    """Provision real 2-GPU P2P VRAM or mapped pinned host mailboxes and free on exit."""
    backend, rt = _load_runtime_ffi()
    set_device = rt.hipSetDevice if backend == "hip" else rt.cudaSetDevice
    enable_p2p = rt.hipDeviceEnablePeerAccess if backend == "hip" else rt.cudaDeviceEnablePeerAccess
    get_last_error = rt.hipGetLastError if backend == "hip" else rt.cudaGetLastError
    host_free = rt.hipHostFree if backend == "hip" else rt.cudaFreeHost

    dev0, dev1 = devs[0].index, devs[1].index
    assert dev0 is not None
    assert dev1 is not None
    if transport == "p2p_push":
        if not (
            torch.cuda.can_device_access_peer(dev0, dev1)
            and torch.cuda.can_device_access_peer(dev1, dev0)
        ):
            pytest.skip("peer access unavailable between physical GPUs")
        for src, dst in ((dev0, dev1), (dev1, dev0)):
            set_device(src)
            err = enable_p2p(dst, 0)
            assert err in (0, 704)
            if err == 704:
                get_last_error()
        set_device(dev0)

    specs = collective_mailbox_specs(
        2, transport=transport, slot_bytes=256 * 1024, num_slots=num_slots, max_blocks=16
    )
    host_allocs: list[ctypes.c_void_p] = []
    keepalive_bufs: list[torch.Tensor] = []

    if transport == "p2p_push":
        data_bufs = [
            torch.empty(specs.data_bytes_per_rank, dtype=torch.uint8, device=d) for d in devs
        ]
        flag_bufs = [
            torch.zeros(specs.flag_shape_per_rank, dtype=torch.int64, device=d) for d in devs
        ]
        keepalive_bufs.extend(data_bufs)
        keepalive_bufs.extend(flag_bufs)
        dptrs_per_rank = [[b.data_ptr() for b in data_bufs] for _ in range(2)]
        fptrs_per_rank = [[b.data_ptr() for b in flag_bufs] for _ in range(2)]
    else:
        dptrs_per_rank, fptrs_per_rank, host_allocs = _alloc_host_mapped_ptrs(
            devs, backend, rt, specs.data_bytes_per_rank, specs.flag_bytes_per_rank
        )

    try:
        states = [torch.zeros(specs.state_shape, dtype=torch.int64, device=d) for d in devs]
        mailboxes = [
            CollectiveMailbox(
                rank=r,
                device=devs[r],
                data_ptrs=torch.tensor(dptrs_per_rank[r], dtype=torch.int64, device=devs[r]),
                flag_ptrs=torch.tensor(fptrs_per_rank[r], dtype=torch.int64, device=devs[r]),
                state=states[r],
                specs=specs,
                allow_unvalidated=True,
            )
            for r in range(2)
        ]
        yield mailboxes
    finally:
        del keepalive_bufs
        for ptr in host_allocs:
            host_free(ptr)


# ---------------------------------------------------------------------------
# Portable unit tests (capabilities, specs, validation, reference)
# ---------------------------------------------------------------------------


def test_collective_capabilities_cpu_and_meta() -> None:
    for dev in ("cpu", "meta"):
        caps = collective_capabilities(dev)
        assert not caps.supported
        assert not caps.default_enabled
        assert caps.max_world_size == 0
        assert caps.supported_transports == ()
        assert caps.reason is not None


def test_collective_capabilities_nvidia_targets_and_platforms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    mock_cuda_target(monkeypatch, (7, 0))
    caps_sm70 = collective_capabilities("cuda:0")
    assert not caps_sm70.supported
    assert not caps_sm70.default_enabled

    for capability in ((7, 5), (8, 0), (8, 9), (12, 0)):
        mock_cuda_target(monkeypatch, capability)
        caps = collective_capabilities("cuda:0")
        assert caps.supported
        assert caps.default_enabled
        assert caps.supported_transports == ("p2p_push", "host_mapped")
        assert caps.supported_reduce_dtypes == (torch.float16, torch.bfloat16, torch.float32)
        assert caps.max_world_size == 8
        assert caps.default_timeout_ns == 2_000_000_000
        assert not caps.requires_host_stream_flush
        assert caps.reason is None

    monkeypatch.setattr(sys, "platform", "win32")
    mock_cuda_target(monkeypatch, (12, 0))
    caps_win = collective_capabilities("cuda:0")
    assert caps_win.supported
    assert not caps_win.default_enabled
    assert caps_win.default_timeout_ns == 250_000_000
    assert caps_win.requires_host_stream_flush
    assert caps_win.reason is not None

    monkeypatch.setattr(sys, "platform", "darwin")
    caps_mac = collective_capabilities("cuda:0")
    assert not caps_mac.supported


def test_collective_capabilities_amd_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")

    # RDNA4 (gfx1200/gfx1201): supported and default-enabled on Linux.
    for arch in ("gfx1200", "gfx1201"):
        mock_rocm_target(monkeypatch, arch)
        caps = collective_capabilities("cuda:0")
        assert caps.supported
        assert caps.default_enabled
        assert caps.reason is None

    # CDNA3 (gfx942): supported with system-scope fences, opt-in until multi-GPU verified.
    mock_rocm_target(monkeypatch, "gfx942")
    caps_cdna3 = collective_capabilities("cuda:0")
    assert caps_cdna3.supported
    assert not caps_cdna3.default_enabled

    # RDNA3 (gfx1100) and RDNA2 iGPU (gfx1036): rejected (no L2/MALL sys wb/inv).
    for unsupported in ("gfx1100", "gfx1036"):
        mock_rocm_target(monkeypatch, unsupported)
        caps_bad = collective_capabilities("cuda:0")
        assert not caps_bad.supported
        assert not caps_bad.default_enabled

    # AMD Windows WDDM: opt-in with shorter TDR-safe timeout.
    monkeypatch.setattr(sys, "platform", "win32")
    mock_rocm_target(monkeypatch, "gfx1201")
    caps_win_amd = collective_capabilities("cuda:0")
    assert caps_win_amd.supported
    assert not caps_win_amd.default_enabled
    assert caps_win_amd.default_timeout_ns == 250_000_000
    assert caps_win_amd.requires_host_stream_flush


def test_collective_mailbox_specs_layout_and_validation() -> None:
    for world_size in (2, 3, 4, 8):
        host_specs = collective_mailbox_specs(
            world_size,
            transport="host_mapped",
            slot_bytes=4096,
            num_slots=3,
            max_blocks=17,
        )
        assert host_specs.alignment_bytes == 128
        assert host_specs.data_bytes_per_rank == 3 * 4096
        assert host_specs.flag_row_stride == 32  # padded from 17 to 128-byte cacheline multiple
        assert host_specs.flag_shape_per_rank == (3, world_size, 32)
        assert host_specs.flag_bytes_per_rank == 3 * world_size * 32 * 8
        assert host_specs.flag_dtype is torch.int64
        assert host_specs.state_shape == (3,)
        assert host_specs.state_dtype is torch.int64

        p2p_specs = collective_mailbox_specs(
            world_size,
            transport="p2p_push",
            slot_bytes=4096,
            num_slots=2,
            max_blocks=16,
        )
        assert p2p_specs.data_bytes_per_rank == world_size * 2 * 4096
        assert p2p_specs.flag_row_stride == 16
        assert p2p_specs.flag_shape_per_rank == (2, world_size, 16)

    with pytest.raises(ValueError, match="world_size"):
        collective_mailbox_specs(1)
    with pytest.raises(ValueError, match="world_size"):
        collective_mailbox_specs(9)
    with pytest.raises(TypeError, match="world_size"):
        collective_mailbox_specs(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="transport"):
        collective_mailbox_specs(2, transport="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="slot_bytes"):
        collective_mailbox_specs(2, slot_bytes=128)
    with pytest.raises(ValueError, match="multiple of 256"):
        collective_mailbox_specs(2, slot_bytes=300)
    with pytest.raises(ValueError, match="num_slots"):
        collective_mailbox_specs(2, num_slots=1)
    with pytest.raises(ValueError, match="max_blocks"):
        collective_mailbox_specs(2, max_blocks=0)
    with pytest.raises(ValueError, match="max_blocks"):
        collective_mailbox_specs(2, max_blocks=65)


def test_mailbox_and_op_validation_with_fake_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    mock_cuda_target(monkeypatch, (12, 0))
    specs = collective_mailbox_specs(2, transport="p2p_push")

    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        dptrs = torch.empty(2, dtype=torch.int64, device=dev)
        fptrs = torch.empty(2, dtype=torch.int64, device=dev)
        state = torch.empty(3, dtype=torch.int64, device=dev)

        mb = CollectiveMailbox(
            rank=0,
            device=dev,
            data_ptrs=dptrs,
            flag_ptrs=fptrs,
            state=state,
            specs=specs,
        )
        assert mb.rank == 0
        assert mb.world_size == 2
        assert mb.transport == "p2p_push"
        assert mb.status.shape == (1,)
        assert mb.timeout_ns == 2_000_000_000

        with pytest.raises(ValueError, match="rank"):
            CollectiveMailbox(
                rank=2, device=dev, data_ptrs=dptrs, flag_ptrs=fptrs, state=state, specs=specs
            )
        with pytest.raises(ValueError, match="dtype int64"):
            CollectiveMailbox(
                rank=0,
                device=dev,
                data_ptrs=torch.empty(2, dtype=torch.int32, device=dev),
                flag_ptrs=fptrs,
                state=state,
                specs=specs,
            )
        with pytest.raises(ValueError, match="shape"):
            CollectiveMailbox(
                rank=0,
                device=dev,
                data_ptrs=dptrs,
                flag_ptrs=torch.empty(4, dtype=torch.int64, device=dev),
                state=state,
                specs=specs,
            )
        with pytest.raises(ValueError, match="contiguous"):
            CollectiveMailbox(
                rank=0,
                device=dev,
                data_ptrs=torch.empty(4, dtype=torch.int64, device=dev)[::2],
                flag_ptrs=fptrs,
                state=state,
                specs=specs,
            )
        with pytest.raises(ValueError, match="negated or conjugated"):
            CollectiveMailbox(
                rank=0,
                device=dev,
                data_ptrs=torch._neg_view(dptrs),
                flag_ptrs=fptrs,
                state=state,
                specs=specs,
            )
        with pytest.raises(ValueError, match="timeout_ns"):
            CollectiveMailbox(
                rank=0,
                device=dev,
                data_ptrs=dptrs,
                flag_ptrs=fptrs,
                state=state,
                specs=specs,
                timeout_ns=-1,
            )

        monkeypatch.setattr(sys, "platform", "win32")
        with pytest.raises(ValueError, match="allow_unvalidated=True"):
            CollectiveMailbox(
                rank=0, device=dev, data_ptrs=dptrs, flag_ptrs=fptrs, state=state, specs=specs
            )
        mb_win = CollectiveMailbox(
            rank=0,
            device=dev,
            data_ptrs=dptrs,
            flag_ptrs=fptrs,
            state=state,
            specs=specs,
            allow_unvalidated=True,
        )
        assert mb_win.timeout_ns == 250_000_000
        monkeypatch.setattr(sys, "platform", "linux")

        x = torch.empty((1, 2304), dtype=torch.bfloat16, device=dev)
        with pytest.raises(TypeError, match="CollectiveMailbox"):
            all_reduce(x, object())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dtype"):
            all_reduce(torch.empty((1, 64), dtype=torch.int32, device=dev), mb)
        with pytest.raises(ValueError, match="contiguous"):
            all_reduce(torch.empty((1, 128), dtype=torch.bfloat16, device=dev)[:, ::2], mb)
        with pytest.raises(ValueError, match="negated or conjugated"):
            all_reduce(torch._neg_view(x), mb)
        with pytest.raises(ValueError, match="out must have shape"):
            all_reduce(x, mb, out=torch.empty((2, 2304), dtype=torch.bfloat16, device=dev))
        with pytest.raises(ValueError, match="out dtype"):
            all_reduce(x, mb, out=torch.empty((1, 2304), dtype=torch.float32, device=dev))
        grad_x = torch.empty((1, 64), dtype=torch.bfloat16, device=dev, requires_grad=True)
        with pytest.raises(RuntimeError, match="autograd"):
            all_reduce(grad_x, mb)
        with pytest.raises(ValueError, match="timeout_ns"):
            barrier(mb, timeout_ns=-5)


def test_all_reduce_reference_fp32_accumulation() -> None:
    # In BF16, 1.0 + 1e-3 rounds away per step, whereas FP32 accumulation preserves
    # the sum of 8 small terms before final rounding.
    ranks = [
        torch.full((16,), 1.0, dtype=torch.bfloat16),
        *[torch.full((16,), 1e-3, dtype=torch.bfloat16) for _ in range(7)],
    ]
    ref = all_reduce_reference(ranks)
    assert ref.dtype is torch.bfloat16
    torch.testing.assert_close(
        ref,
        torch.full((16,), 1.0078125, dtype=torch.bfloat16),
        rtol=0.0,
        atol=0.0,
    )
    with pytest.raises(ValueError, match="non-empty"):
        all_reduce_reference([])


# ---------------------------------------------------------------------------
# Offline Triton compilation, zero-spill, 128-bit vector, & zero-RMW tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "transport",
        "world_size",
        "rank",
        "poll_n",
        "num_slots",
        "single_tile",
        "is_vec16",
        "dtype_sig",
        "vec_elems",
    ),
    [
        pytest.param("p2p_push", 2, 0, 1, 2, True, True, "*bf16", 8, id="p2p-w2-decode-bf16"),
        pytest.param("p2p_push", 4, 3, 4, 2, True, True, "*fp16", 8, id="p2p-w4-decode-fp16"),
        pytest.param("p2p_push", 2, 1, 1, 2, False, True, "*fp32", 4, id="p2p-w2-chunked-fp32"),
        pytest.param("host_mapped", 2, 1, 1, 2, True, True, "*bf16", 8, id="host-w2-decode-bf16"),
        pytest.param(
            "host_mapped", 8, 7, 8, 3, False, True, "*bf16", 8, id="host-w8-chunked3-bf16"
        ),
        pytest.param(
            "host_mapped", 2, 0, 1, 2, True, False, "*bf16", 8, id="host-w2-unaligned-tail"
        ),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (75, 80, 120)],
        pytest.param(GPUTarget("hip", "gfx942", 64), marks=_HIP),
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_all_reduce_kernel_compiles_zero_spills_and_vectorized(
    target: GPUTarget,
    transport: CollectiveTransport,
    world_size: int,
    rank: int,
    poll_n: int,
    num_slots: int,
    single_tile: bool,
    is_vec16: bool,
    dtype_sig: str,
    vec_elems: int,
) -> None:
    sig = {
        "in_ptr": dtype_sig,
        "out_ptr": dtype_sig,
        "data_ptrs_ptr": "*i64",
        "flag_ptrs_ptr": "*i64",
        "state_ptr": "*i64",
        "n_units": "i32",
        "slot_units": "i32",
        "num_chunks": "i32",
        "num_blocks": "i32",
        "timeout_ns": "i64",
        "rank": "constexpr",
        "world_size": "constexpr",
        "poll_n": "constexpr",
        "num_slots": "constexpr",
        "flag_row_stride": "constexpr",
        "block_elems": "constexpr",
        "vec_elems": "constexpr",
        "is_p2p_push": "constexpr",
        "is_vec16": "constexpr",
        "is_single_tile": "constexpr",
        "single_block": "constexpr",
    }
    constexprs: dict[str, object] = {
        "rank": rank,
        "world_size": world_size,
        "poll_n": poll_n,
        "num_slots": num_slots,
        "flag_row_stride": 16,
        "block_elems": 128 * vec_elems,
        "vec_elems": vec_elems,
        "is_p2p_push": transport == "p2p_push",
        "is_vec16": is_vec16,
        "is_single_tile": single_tile,
        "single_block": False,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(5)}
    source = ASTSource(all_reduce_kernel, sig, constexprs=constexprs, attrs=attrs)

    if target.backend == "hip":
        compiled = triton.compile(source, target=target, options={"num_warps": 4})
        assert compiled.asm["hsaco"]
        amdgcn = compiled.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        # Zero system-scope RMW atomics (only plain stores/loads with system scope).
        assert not re.search(r"atomic_[^\n]*(SCOPE_SYS|sc0 sc1)", amdgcn)
        if target.arch == "gfx1201":
            assert "global_wb scope:SCOPE_SYS" in amdgcn
            assert "global_inv scope:SCOPE_SYS" in amdgcn
            if is_vec16:
                assert "global_load_b128" in amdgcn
                assert "global_store_b128" in amdgcn
        else:
            assert "buffer_wbl2 sc0 sc1" in amdgcn
            assert "buffer_inv sc0 sc1" in amdgcn
            if is_vec16:
                assert "dwordx4" in amdgcn
        return

    compiled, spills = compile_with_spill_stores(source, target=target, options={"num_warps": 4})
    ptx = compiled.asm["ptx"]
    assert ptx
    assert spills == 0
    assert re.search(r"\bfence\.(release|acquire|acq_rel)\.sys\b", ptx)
    assert "st.relaxed.sys.global.b64" in ptx
    assert "ld.relaxed.sys.global.b64" in ptx
    # Zero system-scope PCIe RMW atomics (local CTA arrive counter is .gpu scope only).
    assert not re.search(r"\batom\.[^\n]*\.sys\b", ptx)
    if is_vec16:
        assert "ld.global.v4.b32" in ptx
        assert re.search(r"st\.global(\.cs)?\.v4\.b32", ptx)


@pytest.mark.parametrize(
    "target",
    [
        GPUTarget("cuda", 75, 32),
        GPUTarget("cuda", 120, 32),
        pytest.param(GPUTarget("hip", "gfx942", 64), marks=_HIP),
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_barrier_kernel_compiles_zero_spills(target: GPUTarget) -> None:
    sig = {
        "flag_ptrs_ptr": "*i64",
        "state_ptr": "*i64",
        "timeout_ns": "i64",
        "rank": "constexpr",
        "world_size": "constexpr",
        "poll_n": "constexpr",
        "num_slots": "constexpr",
        "flag_row_stride": "constexpr",
        "is_p2p_push": "constexpr",
    }
    constexprs: dict[str, object] = {
        "rank": 0,
        "world_size": 4,
        "poll_n": 4,
        "num_slots": 2,
        "flag_row_stride": 16,
        "is_p2p_push": True,
    }
    source = ASTSource(
        barrier_kernel,
        sig,
        constexprs=constexprs,
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    if target.backend == "hip":
        compiled = triton.compile(source, target=target, options={"num_warps": 1})
        amdgcn = compiled.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        return
    _, spills = compile_with_spill_stores(source, target=target, options={"num_warps": 1})
    assert spills == 0


# ---------------------------------------------------------------------------
# Live single-GPU concurrent-stream tests (parity, edge cases, timeout, graphs)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_all_reduce_same_device_matches_reference(
    transport: CollectiveTransport,
    world_size: int,
    dtype: torch.dtype,
) -> None:
    device = torch.device("cuda", _SUPPORTED_GPUS[0])
    # Use a small slot_bytes (4 KiB) so both single-chunk and multi-chunk paths run.
    mailboxes, _db, _fb, states = _create_same_device_mailboxes(
        device,
        world_size,
        transport=transport,
        slot_bytes=4096,
        num_slots=2,
        max_blocks=2,
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(world_size)]
    rtol, atol = _tolerance(dtype)

    for idx, shape in enumerate([(1, 2304), (1, 1025), (1, 5120)]):
        torch.manual_seed(900 + idx * 17 + world_size)
        inputs = [torch.randn(shape, dtype=dtype, device=device) for _ in range(world_size)]
        expected = all_reduce_reference(inputs)
        inplace = idx == 2
        outs: list[torch.Tensor | None] = [None] * world_size

        def _run_rank(
            r: int,
            *,
            _inputs: list[torch.Tensor] = inputs,
            _outs: list[torch.Tensor | None] = outs,
            _inplace: bool = inplace,
        ) -> None:
            with (
                torch.cuda.device(device),
                torch.cuda.stream(streams[r]),
                torch.inference_mode(),
            ):
                out_arg = _inputs[r] if _inplace else None
                _outs[r] = all_reduce(_inputs[r], mailboxes[r], out=out_arg)
                barrier(mailboxes[r])
            streams[r].synchronize()

        _run_parallel(_run_rank, world_size)

        for r in range(world_size):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            if inplace:
                assert out_r.data_ptr() == inputs[r].data_ptr()
            torch.testing.assert_close(out_r, expected, rtol=rtol, atol=atol)
        assert all(int(s[0].item()) == int(states[0][0].item()) for s in states)


@pytest.mark.gpu
@_gpu
def test_all_reduce_misaligned_slice_empty_and_mutation_guards() -> None:
    device = torch.device("cuda", _SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, states = _create_same_device_mailboxes(
        device, 2, transport="p2p_push", slot_bytes=16384, max_blocks=2
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]

    # Misaligned storage offset (data_ptr() % 16 == 2) exercises is_vec16=False safely.
    torch.manual_seed(707)
    bases = [torch.randn(1040, dtype=torch.bfloat16, device=device) for _ in range(2)]
    slices = [b[1:1025] for b in bases]
    assert slices[0].data_ptr() % 16 != 0
    expected = all_reduce_reference(slices)
    outs: list[torch.Tensor | None] = [None, None]

    def _run(r: int) -> None:
        with torch.cuda.device(device), torch.cuda.stream(streams[r]), torch.inference_mode():
            outs[r] = all_reduce(slices[r], mailboxes[r])
        streams[r].synchronize()

    _run_parallel(_run, 2)
    for r in range(2):
        assert int(mailboxes[r].status.item()) == 0
        out_r = outs[r]
        assert out_r is not None
        torch.testing.assert_close(out_r, expected, rtol=1e-2, atol=1e-2)

    # Zero-element tensor returns empty output without advancing step or waiting on peers.
    step_before = int(states[0][0].item())
    empty_in = torch.empty((0, 64), dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        empty_out = all_reduce(empty_in, mailboxes[0])
    assert empty_out.shape == (0, 64)
    assert int(states[0][0].item()) == step_before

    # Single-block multi-tile (max_blocks=1) and single-unit payloads (n_elems=1, 8)
    # exercise Triton's ==1 scalar integer auto-specialization safely.
    mb1, _db1, _fb1, _st1 = _create_same_device_mailboxes(
        device, 2, transport="p2p_push", slot_bytes=4096, max_blocks=1
    )
    for tiny_n in (1, 8, 2304):
        xs_tiny = [torch.randn((1, tiny_n), dtype=torch.bfloat16, device=device) for _ in range(2)]
        exp_tiny = all_reduce_reference(xs_tiny)
        outs_tiny: list[torch.Tensor | None] = [None, None]

        def _run_tiny(
            r: int,
            *,
            _xs: list[torch.Tensor] = xs_tiny,
            _outs: list[torch.Tensor | None] = outs_tiny,
        ) -> None:
            with torch.cuda.device(device), torch.cuda.stream(streams[r]), torch.inference_mode():
                _outs[r] = all_reduce(_xs[r], mb1[r])
            streams[r].synchronize()

        _run_parallel(_run_tiny, 2)
        for r in range(2):
            assert int(mb1[r].status.item()) == 0
            out_r = outs_tiny[r]
            assert out_r is not None
            torch.testing.assert_close(out_r, exp_tiny, rtol=1e-2, atol=1e-2)

    # Partial overlap between input and out fails before mutating storage.
    buf = torch.arange(128, dtype=torch.float32, device=device)
    buf_orig = buf.clone()
    with pytest.raises(ValueError, match="disjoint from tensor or match its exact storage span"):
        all_reduce(buf[:64], mailboxes[0], out=buf[1:65])
    torch.testing.assert_close(buf, buf_orig, rtol=0.0, atol=0.0)

    # Mutating an inference tensor outside inference_mode fails before launch.
    with torch.inference_mode():
        inf_out = torch.full((64,), 7.0, dtype=torch.float32, device=device)
    inf_orig = inf_out.clone()
    with pytest.raises(RuntimeError, match="InferenceMode"):
        all_reduce(buf[:64], mailboxes[0], out=inf_out)
    torch.testing.assert_close(inf_out, inf_orig, rtol=0.0, atol=0.0)


@pytest.mark.gpu
@_gpu
def test_all_reduce_out_increments_autograd_version() -> None:
    device = torch.device("cuda", _SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, _states = _create_same_device_mailboxes(
        device, 2, transport="p2p_push", slot_bytes=16384, max_blocks=2
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]

    # Mutating caller-owned out bumps its autograd version counter so a non-grad
    # tensor saved for backward cannot be silently corrupted.
    weight = torch.randn(64, dtype=torch.float32, device=device, requires_grad=True)
    saved_x = torch.randn(64, dtype=torch.float32, device=device)
    peer_x = torch.randn(64, dtype=torch.float32, device=device)
    loss = (weight * saved_x).sum()
    ver_before = saved_x._version
    pair_inputs = [saved_x, peer_x]

    def _run_inplace(r: int) -> None:
        with torch.cuda.device(device), torch.cuda.stream(streams[r]):
            all_reduce(pair_inputs[r], mailboxes[r], out=pair_inputs[r])
        streams[r].synchronize()

    _run_parallel(_run_inplace, 2)
    assert saved_x._version > ver_before
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_all_reduce_canonical_rank_order_exact_for_three_ranks(
    transport: CollectiveTransport,
) -> None:
    device = torch.device("cuda", _SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, _states = _create_same_device_mailboxes(
        device, 3, transport=transport, slot_bytes=4096, num_slots=2, max_blocks=2
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(3)]
    # Non-associative FP32 cancellation: ((2^24 + -2^24) + 1) == 1 in canonical
    # rank order 0..2, whereas ((1 + 2^24) + -2^24) == 0 if rank 2 starts with itself.
    # Test both single-tile decode (64 elems) and multi-chunk streaming (2048 elems).
    for shape in [(1, 64), (1, 2048)]:
        inputs = [
            torch.full(shape, 16777216.0, dtype=torch.float32, device=device),
            torch.full(shape, -16777216.0, dtype=torch.float32, device=device),
            torch.full(shape, 1.0, dtype=torch.float32, device=device),
        ]
        expected = all_reduce_reference(inputs)
        outs: list[torch.Tensor | None] = [None, None, None]

        def _run_rank(
            r: int,
            *,
            _inputs: list[torch.Tensor] = inputs,
            _outs: list[torch.Tensor | None] = outs,
        ) -> None:
            with (
                torch.cuda.device(device),
                torch.cuda.stream(streams[r]),
                torch.inference_mode(),
            ):
                _outs[r] = all_reduce(_inputs[r], mailboxes[r])
            streams[r].synchronize()

        _run_parallel(_run_rank, 3)
        for r in range(3):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            assert torch.equal(out_r, expected), (
                f"rank {r} diverged on {shape}: got {float(out_r.flatten()[0].item())}, "
                f"expected {float(expected.flatten()[0].item())}"
            )


@pytest.mark.gpu
@_gpu
def test_timeout_poison_latch_preserves_out_and_short_circuits_graph() -> None:
    device = torch.device("cuda", _SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, states = _create_same_device_mailboxes(
        device, 2, transport="host_mapped", slot_bytes=65536, max_blocks=2, timeout_ns=15_000_000
    )
    x = torch.randn((1, 2304), dtype=torch.bfloat16, device=device)
    sentinel = torch.full_like(x, 3.25)
    out = sentinel.clone()

    # Warm up compilation with 0-ns timeout, then reset mailbox state.
    with torch.inference_mode():
        all_reduce(x, mailboxes[0], out=out, timeout_ns=0)
    torch.cuda.synchronize(device)
    assert int(mailboxes[0].status.item()) == 1
    torch.testing.assert_close(out, sentinel, rtol=0.0, atol=0.0)

    # Reset state to verify actual timed poll (~15 ms) and untouched out.
    states[0].zero_()
    t0 = time.perf_counter()
    with torch.inference_mode():
        all_reduce(x, mailboxes[0], out=out, timeout_ns=15_000_000)
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert elapsed_ms >= 10.0
    assert int(mailboxes[0].status.item()) == 1
    torch.testing.assert_close(out, sentinel, rtol=0.0, atol=0.0)

    # Once poisoned, a 32-call captured graph must fast-fail (never 32 * 15 ms = 480 ms).
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.device(device), torch.cuda.graph(graph, stream=stream):
        for _ in range(32):
            all_reduce(x, mailboxes[0], out=out, timeout_ns=15_000_000)
    t1 = time.perf_counter()
    with torch.cuda.device(device), torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    poisoned_ms = (time.perf_counter() - t1) * 1e3
    assert poisoned_ms < 50.0
    torch.testing.assert_close(out, sentinel, rtol=0.0, atol=0.0)

    # Barrier timeout also latches status cleanly on a fresh mailbox.
    states[0].zero_()
    with torch.inference_mode():
        barrier(mailboxes[0], timeout_ns=0)
    torch.cuda.synchronize(device)
    assert int(mailboxes[0].status.item()) == 1


@pytest.mark.gpu
@_gpu
def test_all_reduce_cuda_graph_multi_replay_same_device() -> None:
    device = torch.device("cuda", _SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, states = _create_same_device_mailboxes(
        device, 2, transport="p2p_push", slot_bytes=65536, num_slots=2, max_blocks=2
    )
    torch.manual_seed(1024)
    xs = [torch.randn((1, 2304), dtype=torch.bfloat16, device=device) for _ in range(2)]
    outs = [torch.empty_like(xs[r]) for r in range(2)]
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]

    def _warm(r: int) -> None:
        with torch.cuda.device(device), torch.cuda.stream(streams[r]), torch.inference_mode():
            all_reduce(xs[r], mailboxes[r], out=outs[r])
        streams[r].synchronize()

    _run_parallel(_warm, 2)

    graphs = [torch.cuda.CUDAGraph() for _ in range(2)]
    for r in range(2):
        with torch.cuda.device(device), torch.cuda.graph(graphs[r], stream=streams[r]):
            for _ in range(4):
                all_reduce(xs[r], mailboxes[r], out=outs[r])

    expected = all_reduce_reference(xs)
    start_bar = threading.Barrier(2)

    def _replay(r: int) -> None:
        start_bar.wait()
        with torch.cuda.device(device), torch.cuda.stream(streams[r]):
            for _ in range(10):
                graphs[r].replay()
        streams[r].synchronize()

    _run_parallel(_replay, 2)

    for r in range(2):
        assert int(mailboxes[r].status.item()) == 0
        assert int(states[r][0].item()) == 1 + 40
        torch.testing.assert_close(outs[r], expected, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# Live multi-GPU hardware tests (real cross-device P2P & mapped pinned host)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_multi_gpu
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_all_reduce_multi_gpu_hardware_parity_and_graph(
    transport: CollectiveTransport,
) -> None:
    devs = [torch.device("cuda", _SUPPORTED_GPUS[0]), torch.device("cuda", _SUPPORTED_GPUS[1])]

    with _multi_gpu_mailboxes(devs, transport, num_slots=2) as mailboxes:
        for shape, dtype, inplace in (
            ((1, 2304), torch.bfloat16, False),
            ((1, 5120), torch.float16, True),
            ((1, 1025), torch.bfloat16, False),
            ((256, 2048), torch.bfloat16, False),
            ((1, 4096), torch.float32, True),
        ):
            torch.manual_seed(2026)
            xs = [torch.randn(shape, dtype=dtype, device=devs[r]) for r in range(2)]
            expected = all_reduce_reference(xs)
            outs: list[torch.Tensor | None] = [None, None]

            def _eager_rank(
                r: int,
                *,
                _xs: list[torch.Tensor] = xs,
                _outs: list[torch.Tensor | None] = outs,
                _inplace: bool = inplace,
            ) -> None:
                with torch.inference_mode():
                    _outs[r] = all_reduce(_xs[r], mailboxes[r], out=_xs[r] if _inplace else None)
                    barrier(mailboxes[r])
                torch.cuda.synchronize(devs[r])

            _run_parallel(_eager_rank, 2)
            rtol, atol = _tolerance(dtype)
            for r in range(2):
                assert int(mailboxes[r].status.item()) == 0
                out_r = outs[r]
                assert out_r is not None
                torch.testing.assert_close(out_r.cpu(), expected.cpu(), rtol=rtol, atol=atol)

        xs = [torch.randn((1, 2304), dtype=torch.bfloat16, device=devs[r]) for r in range(2)]
        outs = [torch.empty_like(xs[r]) for r in range(2)]
        streams = [torch.cuda.Stream(device=devs[r]) for r in range(2)]

        def _warm_graph(r: int) -> None:
            with torch.cuda.device(devs[r]), torch.cuda.stream(streams[r]), torch.inference_mode():
                all_reduce(xs[r], mailboxes[r], out=outs[r])
            streams[r].synchronize()

        _run_parallel(_warm_graph, 2)

        graphs = [torch.cuda.CUDAGraph() for _ in range(2)]
        for r in range(2):
            with torch.cuda.device(devs[r]), torch.cuda.graph(graphs[r], stream=streams[r]):
                for _ in range(10):
                    all_reduce(xs[r], mailboxes[r], out=outs[r])

        expected = all_reduce_reference(xs)
        start_bar = threading.Barrier(2)

        def _replay_graph(r: int) -> None:
            start_bar.wait()
            with torch.cuda.device(devs[r]), torch.cuda.stream(streams[r]):
                for _ in range(10):
                    graphs[r].replay()
            streams[r].synchronize()

        _run_parallel(_replay_graph, 2)

        for r in range(2):
            assert int(mailboxes[r].status.item()) == 0
            torch.testing.assert_close(outs[r].cpu(), expected.cpu(), rtol=1e-2, atol=1e-2)
