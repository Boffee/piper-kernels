"""Contract, offline ISA/spill, single-GPU, and multi-GPU tests for piper_kernels.collectives."""

from __future__ import annotations

import re
import sys
import threading
import time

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

from ._helpers import (
    HIP_ONLY,
    REQUIRES_GPU,
    REQUIRES_MULTI_GPU,
    SUPPORTED_GPUS,
    assert_compiled_zero_spills_and_isa,
    create_same_device_mailboxes,
    multi_gpu_mailboxes,
    run_parallel,
    tolerance,
)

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
        pytest.param(GPUTarget("hip", "gfx942", 64), marks=HIP_ONLY),
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=HIP_ONLY),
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
    assert_compiled_zero_spills_and_isa(source, target, num_warps=4, expect_vec16=is_vec16)


@pytest.mark.parametrize(
    "target",
    [
        GPUTarget("cuda", 75, 32),
        GPUTarget("cuda", 120, 32),
        pytest.param(GPUTarget("hip", "gfx942", 64), marks=HIP_ONLY),
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=HIP_ONLY),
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
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_all_reduce_same_device_matches_reference(
    transport: CollectiveTransport,
    world_size: int,
    dtype: torch.dtype,
) -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    # Use a small slot_bytes (4 KiB) so both single-chunk and multi-chunk paths run.
    mailboxes, _db, _fb, states = create_same_device_mailboxes(
        device,
        world_size,
        transport=transport,
        slot_bytes=4096,
        num_slots=2,
        max_blocks=2,
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(world_size)]
    rtol, atol = tolerance(dtype)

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

        run_parallel(_run_rank, world_size)

        for r in range(world_size):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            if inplace:
                assert out_r.data_ptr() == inputs[r].data_ptr()
            torch.testing.assert_close(out_r, expected, rtol=rtol, atol=atol)
        assert all(int(s[0].item()) == int(states[0][0].item()) for s in states)


@pytest.mark.gpu
@REQUIRES_GPU
def test_all_reduce_misaligned_slice_empty_and_mutation_guards() -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, states = create_same_device_mailboxes(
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

    run_parallel(_run, 2)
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
    mb1, _db1, _fb1, _st1 = create_same_device_mailboxes(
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

        run_parallel(_run_tiny, 2)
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
@REQUIRES_GPU
def test_all_reduce_out_increments_autograd_version() -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, _states = create_same_device_mailboxes(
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

    run_parallel(_run_inplace, 2)
    assert saved_x._version > ver_before
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_all_reduce_canonical_rank_order_exact_for_three_ranks(
    transport: CollectiveTransport,
) -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, _states = create_same_device_mailboxes(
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

        run_parallel(_run_rank, 3)
        for r in range(3):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            assert torch.equal(out_r, expected), (
                f"rank {r} diverged on {shape}: got {float(out_r.flatten()[0].item())}, "
                f"expected {float(expected.flatten()[0].item())}"
            )


@pytest.mark.gpu
@REQUIRES_GPU
def test_timeout_poison_latch_preserves_out_and_short_circuits_graph() -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, states = create_same_device_mailboxes(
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
@REQUIRES_GPU
def test_all_reduce_cuda_graph_multi_replay_same_device() -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, states = create_same_device_mailboxes(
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

    run_parallel(_warm, 2)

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

    run_parallel(_replay, 2)

    for r in range(2):
        assert int(mailboxes[r].status.item()) == 0
        assert int(states[r][0].item()) == 1 + 40
        torch.testing.assert_close(outs[r], expected, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# Live multi-GPU hardware tests (real cross-device P2P & mapped pinned host)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRES_MULTI_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_all_reduce_multi_gpu_hardware_parity_and_graph(
    transport: CollectiveTransport,
) -> None:
    devs = [torch.device("cuda", SUPPORTED_GPUS[0]), torch.device("cuda", SUPPORTED_GPUS[1])]

    with multi_gpu_mailboxes(devs, transport, num_slots=2) as mailboxes:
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

            run_parallel(_eager_rank, 2)
            rtol, atol = tolerance(dtype)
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

        run_parallel(_warm_graph, 2)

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

        run_parallel(_replay_graph, 2)

        for r in range(2):
            assert int(mailboxes[r].status.item()) == 0
            torch.testing.assert_close(outs[r].cpu(), expected.cpu(), rtol=1e-2, atol=1e-2)
