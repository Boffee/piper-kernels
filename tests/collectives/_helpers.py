"""Shared GPU fixtures, target guards, and compile assertion helpers for collective tests."""

from __future__ import annotations

import ctypes
import pathlib
import re
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest
import torch
import triton
from _nvidia_resources import compile_with_spill_stores
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import JITFunction

from piper_kernels.collectives import (
    CollectiveMailbox,
    CollectiveTransport,
    collective_capabilities,
    collective_mailbox_specs,
)
from piper_kernels.collectives._triton import chunked_collective_kernel

HIP_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")


def _supported_gpu_indices() -> list[int]:
    if not torch.cuda.is_available():
        return []
    return [
        idx for idx in range(torch.cuda.device_count()) if collective_capabilities(idx).supported
    ]


SUPPORTED_GPUS = _supported_gpu_indices()
REQUIRES_GPU = pytest.mark.skipif(
    not SUPPORTED_GPUS,
    reason="requires a GPU supported by piper_kernels.collectives",
)
REQUIRES_MULTI_GPU = pytest.mark.skipif(
    len(SUPPORTED_GPUS) < 2,
    reason="requires at least 2 supported physical GPUs",
)


def tolerance(dtype: torch.dtype) -> tuple[float, float]:
    if dtype is torch.bfloat16:
        return 1e-2, 1e-2
    if dtype is torch.float16:
        return 2e-3, 2e-3
    return 1e-5, 1e-5


@contextmanager
def _preload_triton_modules() -> Iterator[None]:
    """Compile and load Triton GPU modules without launching kernels.

    NVIDIA's ``cuModuleLoadData`` synchronizes the entire CUDA context across all
    streams on that device, so loading a cold module on one stream while a peer
    stream on the same device is already spinning in ``tl.atomic_poll`` deadlocks
    until timeout. Pre-loading sequentially eliminates both same-device CUDA
    context deadlocks and cross-GPU cold-compile skew without mutating storage.
    """
    orig_run = JITFunction.run

    def _warmup_and_load(
        self: JITFunction,
        *args: object,
        grid: object,
        warmup: bool,
        **kwargs: object,
    ) -> object:
        kernel = orig_run(self, *args, grid=grid, warmup=True, **kwargs)
        if kernel is not None:
            _ = kernel.run  # Force _init_handles() -> load_binary without launching.
        return kernel

    JITFunction.run = _warmup_and_load  # type: ignore[method-assign]
    try:
        yield
    finally:
        JITFunction.run = orig_run  # type: ignore[method-assign]


def run_parallel(
    worker: Callable[[int], None],
    world_size: int,
    *,
    preload: bool = True,
) -> None:
    """Run ``worker(rank)`` concurrently across ``world_size`` threads and re-raise errors.

    Synchronizes default-stream work on all supported GPUs first so non-default test
    streams observe initialized inputs and mailbox state. When ``preload=True``,
    compiles and loads any cold Triton modules per rank before launching concurrent
    spinning kernels (pass ``preload=False`` for captured graph replays that wait on
    a host ``threading.Barrier``).
    """
    for gpu_idx in SUPPORTED_GPUS:
        torch.cuda.synchronize(gpu_idx)

    if preload:
        with _preload_triton_modules():
            for rank in range(world_size):
                worker(rank)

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


def chunked_collective_ast_source(
    *,
    op_kind: str,
    ptr_sig: str,
    transport: CollectiveTransport,
    world_size: int,
    rank: int,
    poll_n: int,
    block_elems: int,
    vec_elems: int,
    is_vec16: bool,
    **overrides: object,
) -> ASTSource:
    """Build an ``ASTSource`` for ``chunked_collective_kernel`` offline compilation."""
    sig = {
        "in_ptr": ptr_sig,
        "out_ptr": ptr_sig,
        "data_ptrs_ptr": "*i64",
        "flag_ptrs_ptr": "*i64",
        "state_ptr": "*i64",
        "total_units": "i32",
        "inner_elems": "i32",
        "slot_units": "i32",
        "chunk_cap_units": "i32",
        "num_chunks": "i32",
        "num_blocks": "i32",
        "timeout_ns": "i64",
        "op_kind": "constexpr",
        "rank": "constexpr",
        "world_size": "constexpr",
        "poll_n": "constexpr",
        "num_slots": "constexpr",
        "flag_row_stride": "constexpr",
        "block_elems": "constexpr",
        "vec_elems": "constexpr",
        "is_p2p_push": "constexpr",
        "is_vec16": "constexpr",
        "single_block": "constexpr",
        "src_rank": "constexpr",
        "is_outer_1": "constexpr",
        "use_i64_strided": "constexpr",
        "skip_self_copy": "constexpr",
        "is_inplace": "constexpr",
        "is_single_tile": "constexpr",
    }
    constexprs: dict[str, object] = {
        "op_kind": op_kind,
        "rank": rank,
        "world_size": world_size,
        "poll_n": poll_n,
        "num_slots": 2,
        "flag_row_stride": 16,
        "block_elems": block_elems,
        "vec_elems": vec_elems,
        "is_p2p_push": transport == "p2p_push",
        "is_vec16": is_vec16,
        "single_block": False,
        "src_rank": 0,
        "is_outer_1": True,
        "use_i64_strided": False,
        "skip_self_copy": False,
        "is_inplace": False,
        "is_single_tile": False,
        **overrides,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(5)}
    return ASTSource(chunked_collective_kernel, sig, constexprs=constexprs, attrs=attrs)


def assert_compiled_zero_spills_and_isa(
    source: ASTSource,
    target: GPUTarget,
    *,
    num_warps: int = 4,
    expect_vec16: bool = True,
) -> None:
    """Compile a collective kernel offline and assert zero spills, ISA fences, and vectorization."""
    if target.backend == "hip":
        compiled = triton.compile(source, target=target, options={"num_warps": num_warps})
        assert compiled.asm["hsaco"]
        amdgcn = compiled.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        assert not re.search(r"atomic_[^\n]*(SCOPE_SYS|sc0 sc1)", amdgcn)
        if target.arch == "gfx1201":
            assert "global_wb scope:SCOPE_SYS" in amdgcn
            assert "global_inv scope:SCOPE_SYS" in amdgcn
            if expect_vec16:
                assert re.search(r"\b(?:global|buffer)_load_b128\b", amdgcn)
                assert re.search(r"\b(?:global|buffer)_store_b128\b", amdgcn)
        else:
            assert "buffer_wbl2 sc0 sc1" in amdgcn
            assert "buffer_inv sc0 sc1" in amdgcn
            if expect_vec16:
                assert "dwordx4" in amdgcn
        return

    compiled, spills = compile_with_spill_stores(
        source, target=target, options={"num_warps": num_warps}
    )
    ptx = compiled.asm["ptx"]
    assert ptx
    assert spills == 0
    assert re.search(r"\bfence\.(release|acquire|acq_rel)\.sys\b", ptx)
    assert "st.relaxed.sys.global.b64" in ptx
    assert "ld.relaxed.sys.global.b64" in ptx
    assert not re.search(r"\batom\.[^\n]*\.sys\b", ptx)
    if expect_vec16:
        assert "ld.global.v4.b32" in ptx
        assert re.search(r"st\.global(\.cs)?\.v4\.b32", ptx)


def create_same_device_mailboxes(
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
def multi_gpu_mailboxes(
    devs: list[torch.device],
    transport: CollectiveTransport,
    *,
    slot_bytes: int = 256 * 1024,
    num_slots: int = 2,
    max_blocks: int = 16,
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
        2, transport=transport, slot_bytes=slot_bytes, num_slots=num_slots, max_blocks=max_blocks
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
